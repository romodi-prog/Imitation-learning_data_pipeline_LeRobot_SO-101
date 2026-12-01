"""Train ACT policy on recorded SO-101 episodes with automated idle-segment trimming,
gripper loss upweighting, and proprioceptive noise/dropout regularization.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from so101.models.act import ACTConfig, ACTPolicy

logger = logging.getLogger(__name__)


def trim_idle_segments(
    actions: np.ndarray,
    observations: dict[str, np.ndarray],
    vel_threshold: float = 0.005,
    max_idle_steps: int = 25,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Collapse stationary pauses longer than ``max_idle_steps`` to prevent ACT stalling."""
    if len(actions) == 0:
        return actions, observations

    deltas = np.linalg.norm(np.diff(actions, axis=0, prepend=actions[:1]), axis=-1)
    is_moving = deltas > vel_threshold

    keep_indices: list[int] = []
    idle_run = 0
    for idx, moving in enumerate(is_moving):
        if moving:
            idle_run = 0
            keep_indices.append(idx)
        else:
            idle_run += 1
            if idle_run <= max_idle_steps:
                keep_indices.append(idx)

    trimmed_actions = actions[keep_indices]
    trimmed_obs = {k: v[keep_indices] for k, v in observations.items()}
    return trimmed_actions, trimmed_obs


class SO101EpisodeChunkDataset(Dataset):
    """Loads recorded SO-101 episodes, trims idle pauses, and yields action chunks."""

    def __init__(
        self,
        dataset_dir: Path,
        camera_names: tuple[str, ...] = ("overhead", "wrist"),
        chunk_size: int = 50,
        image_size: tuple[int, int] = (224, 224),
        trim_idle: bool = True,
        vel_threshold: float = 0.005,
        max_idle_steps: int = 25,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.camera_names = camera_names
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.episodes: list[dict[str, Any]] = []
        self.sample_index: list[tuple[int, int]] = []

        ep_dirs = sorted(p for p in self.dataset_dir.glob("episode_*") if p.is_dir())
        if not ep_dirs:
            raise FileNotFoundError(f"No episode_* directories found under {self.dataset_dir}")

        raw_frames = 0
        kept_frames = 0
        for ep_dir in ep_dirs:
            proprio_path = ep_dir / "proprio.npz"
            if not proprio_path.exists():
                continue
            npz = np.load(proprio_path)
            states = npz["observation_state"].astype(np.float32)
            actions = npz["action"].astype(np.float32)
            num_steps = len(actions)
            raw_frames += num_steps

            obs_dict: dict[str, np.ndarray] = {"state": states}
            for cam in camera_names:
                cam_dir = ep_dir / "images" / cam
                paths = np.array(
                    [str(cam_dir / f"{i:06d}.jpg") for i in range(num_steps)], dtype=object
                )
                obs_dict[f"image_path_{cam}"] = paths

            if trim_idle:
                actions, obs_dict = trim_idle_segments(
                    actions=actions,
                    observations=obs_dict,
                    vel_threshold=vel_threshold,
                    max_idle_steps=max_idle_steps,
                )

            trimmed_len = len(actions)
            if trimmed_len == 0:
                continue

            kept_frames += trimmed_len
            ep_idx = len(self.episodes)
            self.episodes.append({"actions": actions, **obs_dict})
            for t in range(trimmed_len):
                self.sample_index.append((ep_idx, t))

        logger.info(
            "Loaded %d episodes: %d -> %d frames after idle trimming (removed %.1f%% idle frames)",
            len(self.episodes),
            raw_frames,
            kept_frames,
            100.0 * (1.0 - kept_frames / max(raw_frames, 1)),
        )

    def __len__(self) -> int:
        return len(self.sample_index)

    def _load_rgb(self, path_str: str) -> torch.Tensor:
        bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if bgr is None:
            h, w = self.image_size
            return torch.zeros((3, h, w), dtype=torch.float32)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if (rgb.shape[0], rgb.shape[1]) != self.image_size:
            rgb = cv2.resize(rgb, (self.image_size[1], self.image_size[0]), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255.0

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_idx, t = self.sample_index[idx]
        ep = self.episodes[ep_idx]
        actions = ep["actions"]
        state = torch.from_numpy(ep["state"][t])

        # Slice action chunk [t : t + chunk_size] and pad tail with final action
        end = min(t + self.chunk_size, len(actions))
        chunk = actions[t:end]
        valid_len = len(chunk)
        pad_mask = torch.zeros(self.chunk_size, dtype=torch.bool)
        if valid_len < self.chunk_size:
            pad = np.repeat(actions[-1:], self.chunk_size - valid_len, axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
            pad_mask[valid_len:] = True

        images = {cam: self._load_rgb(ep[f"image_path_{cam}"][t]) for cam in self.camera_names}
        return {
            "state": state,
            "images": images,
            "actions": torch.from_numpy(chunk),
            "action_pad_mask": pad_mask,
        }


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train(args: argparse.Namespace) -> Path:
    device = resolve_device()
    camera_names = tuple(c.strip() for c in args.cameras.split(",") if c.strip())

    dataset = SO101EpisodeChunkDataset(
        dataset_dir=args.dataset_dir,
        camera_names=camera_names,
        chunk_size=args.chunk_size,
        trim_idle=not args.no_trim_idle,
        vel_threshold=args.vel_threshold,
        max_idle_steps=args.max_idle_steps,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=len(dataset) >= args.batch_size,
    )

    cfg = ACTConfig(
        state_dim=args.state_dim,
        action_dim=args.action_dim,
        chunk_size=args.chunk_size,
        n_action_steps=args.n_action_steps,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        camera_names=camera_names,
        gripper_loss_weight=args.gripper_loss_weight,
        gripper_snap_threshold=args.gripper_snap_threshold,
        proprio_noise_std=args.proprio_noise_std,
        proprio_dropout_prob=args.proprio_dropout_prob,
    )
    model = ACTPolicy(cfg, pretrained_backbone=not args.no_pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    best_ckpt = args.output_dir / "act_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_l1 = 0.0
        running_kl = 0.0
        steps = 0

        for batch in loader:
            state = batch["state"].to(device)
            actions = batch["actions"].to(device)
            pad_mask = batch["action_pad_mask"].to(device)
            images = {k: v.to(device) for k, v in batch["images"].items()}

            optimizer.zero_grad(set_to_none=True)
            losses = model.compute_loss(
                state=state,
                images=images,
                target_actions=actions,
                action_pad_mask=pad_mask,
            )
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(losses["loss"].item())
            running_l1 += float(losses["l1_loss"].item())
            running_kl += float(losses["kl_loss"].item())
            steps += 1

        scheduler.step()
        avg_loss = running_loss / max(steps, 1)
        avg_l1 = running_l1 / max(steps, 1)
        avg_kl = running_kl / max(steps, 1)

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            logger.info(
                "Epoch %03d/%03d | loss=%.4f (l1=%.4f, kl=%.4f) | lr=%.2e",
                epoch,
                args.epochs,
                avg_loss,
                avg_l1,
                avg_kl,
                scheduler.get_last_lr()[0],
            )

        payload = {
            "epoch": epoch,
            "config": cfg.__dict__,
            "model_state_dict": model.state_dict(),
        }
        torch.save(payload, args.output_dir / "act_last.pt")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(payload, best_ckpt)

    (args.output_dir / "act_config.json").write_text(
        json.dumps(
            {
                **cfg.__dict__,
                "camera_names": list(cfg.camera_names),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return best_ckpt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ACT policy for SO-101")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--cameras", default="overhead,wrist")
    p.add_argument("--state-dim", type=int, default=6)
    p.add_argument("--action-dim", type=int, default=6)
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--n-action-steps", type=int, default=12)
    p.add_argument("--temporal-ensemble-coeff", type=float, default=None)
    p.add_argument("--gripper-loss-weight", type=float, default=2.5)
    p.add_argument("--gripper-snap-threshold", type=float, default=0.20)
    p.add_argument("--proprio-noise-std", type=float, default=0.01)
    p.add_argument("--proprio-dropout-prob", type=float, default=0.15)
    p.add_argument("--no-trim-idle", action="store_true")
    p.add_argument("--vel-threshold", type=float, default=0.005)
    p.add_argument("--max-idle-steps", type=int, default=25)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    ckpt = train(args)
    logger.info("Training complete. Best checkpoint: %s", ckpt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
