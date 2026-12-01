"""Teleoperation episode recording for SO-101 with ZMQ timestamp skew gating."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from so101.zmq_rgbd import LatestZMQRGBD

logger = logging.getLogger(__name__)


@dataclass
class SyncMetrics:
    """Tracks frame synchronization and drop statistics across an episode."""

    total_ticks: int = 0
    recorded_ticks: int = 0
    dropped_ticks: int = 0
    warned_high_drop: bool = False

    @property
    def drop_rate(self) -> float:
        if self.total_ticks == 0:
            return 0.0
        return self.dropped_ticks / self.total_ticks

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_ticks": self.total_ticks,
            "recorded_ticks": self.recorded_ticks,
            "dropped_ticks": self.dropped_ticks,
            "drop_rate": round(self.drop_rate, 4),
        }


@dataclass
class EpisodeData:
    """In-memory buffer for one recorded episode."""

    episode_index: int
    task: str
    fps: int
    timestamps_ms: list[float] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    images: dict[str, list[np.ndarray]] = field(default_factory=dict)
    depths: dict[str, list[np.ndarray]] = field(default_factory=dict)

    def append_step(
        self,
        ts_ms: float,
        state: np.ndarray,
        action: np.ndarray,
        rgb_dict: dict[str, np.ndarray],
        depth_dict: dict[str, np.ndarray],
    ) -> None:
        self.timestamps_ms.append(float(ts_ms))
        self.states.append(np.asarray(state, dtype=np.float32).copy())
        self.actions.append(np.asarray(action, dtype=np.float32).copy())
        for cam_name, rgb in rgb_dict.items():
            self.images.setdefault(cam_name, []).append(rgb)
        for cam_name, depth in depth_dict.items():
            self.depths.setdefault(cam_name, []).append(depth)

    def __len__(self) -> int:
        return len(self.actions)


def save_episode_to_disk(
    dataset_dir: Path,
    episode: EpisodeData,
    sync_metrics: SyncMetrics,
) -> Path:
    """Persist episode arrays, RGB frames, uint16 depth PNGs, and metadata."""
    ep_dir = dataset_dir / f"episode_{episode.episode_index:06d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        ep_dir / "proprio.npz",
        timestamps_ms=np.asarray(episode.timestamps_ms, dtype=np.float64),
        observation_state=np.stack(episode.states, axis=0),
        action=np.stack(episode.actions, axis=0),
    )

    for cam_name, frames in episode.images.items():
        cam_dir = ep_dir / "images" / cam_name
        cam_dir.mkdir(parents=True, exist_ok=True)
        for idx, rgb in enumerate(frames):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(cam_dir / f"{idx:06d}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    for cam_name, frames in episode.depths.items():
        depth_dir = ep_dir / "depths" / cam_name
        depth_dir.mkdir(parents=True, exist_ok=True)
        for idx, depth_u16 in enumerate(frames):
            cv2.imwrite(str(depth_dir / f"{idx:06d}.png"), np.asarray(depth_u16, dtype=np.uint16))

    meta = {
        "episode_index": episode.episode_index,
        "task": episode.task,
        "fps": episode.fps,
        "num_frames": len(episode),
        "rgb_keys": sorted(episode.images.keys()),
        "depth_keys": sorted(episode.depths.keys()),
        "sync": sync_metrics.to_dict(),
    }
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ep_dir


def record_single_episode(
    follower: Any,
    leader: Any,
    zmq_client: LatestZMQRGBD,
    episode_index: int,
    task: str = "so101_bag_clip_bowl",
    rgb_keys: list[str] | None = None,
    depth_keys: list[str] | None = None,
    fps: int = 50,
    max_steps: int = 1500,
    max_skew_ms: float = 25.0,
    max_age_ms: float = 90.0,
    clip_range_mm: tuple[int, int] | None = (70, 500),
    stop_requested: Callable[[], bool] | None = None,
) -> tuple[EpisodeData, SyncMetrics]:
    """Run one teleoperation recording episode gated by ZMQ timestamp alignment.

    Reads leader action -> commands follower -> reads follower proprioception ->
    stamps t_proprio_ms -> queries LatestZMQRGBD.latest_synced_bundle(...).
    Any control tick where RGB or depth streams are missing, older than max_age_ms,
    or skewed by more than max_skew_ms is skipped rather than written misaligned.
    """
    rgb_keys = rgb_keys if rgb_keys is not None else ["overhead", "wrist"]
    depth_keys = depth_keys if depth_keys is not None else ["wrist"]

    dt_s = 1.0 / max(fps, 1)
    episode = EpisodeData(episode_index=episode_index, task=task, fps=fps)
    metrics = SyncMetrics()

    # Ensure depth stream is live before starting episode countdown
    for d_key in depth_keys:
        zmq_client.wait_for_depth(d_key, timeout_s=15.0)

    logger.info(
        "Recording episode %d (task=%r, fps=%d, rgb=%s, depth=%s, max_skew=%.1fms, max_age=%.1fms)",
        episode_index,
        task,
        fps,
        rgb_keys,
        depth_keys,
        max_skew_ms,
        max_age_ms,
    )

    for _ in range(max_steps):
        if stop_requested is not None and stop_requested():
            break

        tick_start = time.monotonic()

        # 1. Read leader joint targets and command follower
        leader_action = np.asarray(leader.read_position(), dtype=np.float32)
        follower.send_action(leader_action)

        # 2. Read follower proprioception and stamp monotonic clock immediately
        follower_state = np.asarray(follower.read_position(), dtype=np.float32)
        t_proprio_ms = time.monotonic() * 1000.0
        metrics.total_ticks += 1

        # 3. Require fresh, mutually aligned RGB + depth frames relative to proprioception
        bundle = zmq_client.latest_synced_bundle(
            rgb_keys=rgb_keys,
            depth_keys=depth_keys,
            ref_mono_ms=t_proprio_ms,
            max_skew_ms=max_skew_ms,
            max_age_ms=max_age_ms,
            clip_range_mm=clip_range_mm,
        )

        if bundle is None:
            metrics.dropped_ticks += 1
            if (
                metrics.total_ticks >= 25
                and metrics.drop_rate > 0.05
                and (not metrics.warned_high_drop or metrics.total_ticks % 100 == 0)
            ):
                metrics.warned_high_drop = True
                logger.warning(
                    "Episode %d: high ZMQ drop rate %.1f%% (%d/%d ticks dropped; "
                    "max_skew=%.1fms, max_age=%.1fms). Verify Omen FPS or Ethernet link.",
                    episode_index,
                    metrics.drop_rate * 100.0,
                    metrics.dropped_ticks,
                    metrics.total_ticks,
                    max_skew_ms,
                    max_age_ms,
                )
        else:
            rgb_dict, depth_dict = bundle
            episode.append_step(
                ts_ms=t_proprio_ms,
                state=follower_state,
                action=leader_action,
                rgb_dict=rgb_dict,
                depth_dict=depth_dict,
            )
            metrics.recorded_ticks += 1

        elapsed = time.monotonic() - tick_start
        sleep_s = dt_s - elapsed
        if sleep_s > 0:
            time.sleep(sleep_s)

    logger.info(
        "Episode %d complete: recorded=%d, dropped=%d (%.1f%% drop rate)",
        episode_index,
        metrics.recorded_ticks,
        metrics.dropped_ticks,
        metrics.drop_rate * 100.0,
    )
    return episode, metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Record synchronized SO-101 demonstrations")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--task", default="so101_bag_clip_bowl")
    p.add_argument("--num-episodes", type=int, default=1)
    p.add_argument("--start-episode", type=int, default=0)
    p.add_argument("--fps", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=1500)
    p.add_argument("--zmq-host", default="192.168.2.2")
    p.add_argument("--zmq-port", type=int, default=5555)
    p.add_argument("--rgb-keys", default="overhead,wrist", help="Comma-separated RGB keys")
    p.add_argument("--depth-keys", default="wrist", help="Comma-separated depth keys")
    p.add_argument(
        "--max-skew-ms",
        type=float,
        default=25.0,
        help="Max allowed timestamp spread across cameras (ms)",
    )
    p.add_argument(
        "--max-age-ms",
        type=float,
        default=90.0,
        help="Max allowed age of frames relative to proprioception read (ms; ~90ms for 15 FPS Omen)",
    )
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()

    rgb_keys = [k.strip() for k in args.rgb_keys.split(",") if k.strip()]
    depth_keys = [k.strip() for k in args.depth_keys.split(",") if k.strip()]

    # Import hardware connectors lazily so library functions remain testable without serial ports
    from so101.hardware import connect_follower, connect_leader

    follower = connect_follower()
    leader = connect_leader()
    zmq_client = LatestZMQRGBD(host=args.zmq_host, port=args.zmq_port)

    try:
        for offset in range(args.num_episodes):
            ep_idx = args.start_episode + offset
            input(f"\nPress Enter to start recording episode {ep_idx} (Ctrl+C to abort)...")
            episode, metrics = record_single_episode(
                follower=follower,
                leader=leader,
                zmq_client=zmq_client,
                episode_index=ep_idx,
                task=args.task,
                rgb_keys=rgb_keys,
                depth_keys=depth_keys,
                fps=args.fps,
                max_steps=args.max_steps,
                max_skew_ms=args.max_skew_ms,
                max_age_ms=args.max_age_ms,
            )
            if len(episode) == 0:
                logger.error("Episode %d recorded 0 valid frames; skipping save.", ep_idx)
                continue
            saved_path = save_episode_to_disk(args.dataset_dir, episode, metrics)
            logger.info("Saved episode %d to %s", ep_idx, saved_path)
    except KeyboardInterrupt:
        logger.info("Recording interrupted by user.")
    finally:
        zmq_client.close()
        follower.disconnect()
        leader.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
