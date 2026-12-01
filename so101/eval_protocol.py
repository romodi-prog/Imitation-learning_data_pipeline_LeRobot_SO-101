"""Scored real-robot evaluation under a fixed protocol.

Each trial uses a defined scene condition, the workspace is reset between
trials, and success is judged with a binary yes/no against a written criterion.
Repeating independent trials per condition yields overall and per-condition
success rates (pc_success) that reflect task completion rather than training
loss, support fair policy comparisons, and produce logs suitable for reporting.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from so101.eval import run_eval_loop
from so101.home import interpolate_to_qpos
from so101.keys import KeySource

SCORE_SUCCESS = frozenset({"y", "s"})
SCORE_FAIL = frozenset({"n", "f"})


@dataclass(frozen=True)
class Condition:
    id: str
    pen: str
    lighting: str = "overhead"
    distractors: str = "none"
    split: str = "id"


@dataclass(frozen=True)
class Protocol:
    task: str
    timeout_s: float
    n_trials_per_condition: int
    success_criterion: str
    conditions: list[Condition]
    home_qpos: tuple[float, ...] | None = None
    home_steps: int = 80
    home_dt: float = 0.04

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "timeout_s": self.timeout_s,
            "n_trials_per_condition": self.n_trials_per_condition,
            "success_criterion": self.success_criterion,
            "home_qpos": list(self.home_qpos) if self.home_qpos is not None else None,
            "home_steps": self.home_steps,
            "home_dt": self.home_dt,
            "conditions": [asdict(c) for c in self.conditions],
        }


@dataclass(frozen=True)
class TrialResult:
    trial_index: int
    condition_id: str
    success: bool
    steps: int
    early_stop: bool
    timeout_s: float
    saved_episode: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write JSON atomically via .tmp + fsync + os.replace so crashes never corrupt logs."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(data, indent=2) + "\n"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _load_existing_results(run_dir: Path) -> list[TrialResult]:
    """Load previously completed trial results from ``run_dir/trials/*/result.json``."""
    trials_root = run_dir / "trials"
    if not trials_root.is_dir():
        return []
    loaded: list[TrialResult] = []
    for res_path in sorted(trials_root.glob("*/result.json")):
        try:
            raw = json.loads(res_path.read_text(encoding="utf-8"))
            loaded.append(
                TrialResult(
                    trial_index=int(raw["trial_index"]),
                    condition_id=str(raw["condition_id"]),
                    success=bool(raw["success"]),
                    steps=int(raw["steps"]),
                    early_stop=bool(raw["early_stop"]),
                    timeout_s=float(raw["timeout_s"]),
                    saved_episode=raw.get("saved_episode"),
                )
            )
        except Exception:
            continue
    return loaded


def load_protocol(path: str | Path) -> Protocol:
    path = Path(path)
    text = path.read_text()
    if path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"Protocol {path} must be a mapping")
    conditions = [Condition(**_condition_fields(raw)) for raw in data.get("conditions") or []]
    if not conditions:
        raise ValueError(f"Protocol {path} needs at least one condition")
    criterion = str(data.get("success_criterion") or "").strip()
    raw_home = data.get("home_qpos")
    home_qpos = tuple(float(x) for x in raw_home) if raw_home else None
    return Protocol(
        task=str(data["task"]),
        timeout_s=float(data["timeout_s"]),
        n_trials_per_condition=int(data["n_trials_per_condition"]),
        success_criterion=criterion,
        conditions=conditions,
        home_qpos=home_qpos,
        home_steps=int(data.get("home_steps", 80)),
        home_dt=float(data.get("home_dt", 0.04)),
    )


def _condition_fields(raw: dict[str, Any]) -> dict[str, Any]:
    cid = str(raw.get("id") or f"pen={raw.get('pen', 'unknown')}")
    return {
        "id": cid,
        "pen": str(raw.get("pen", "")),
        "lighting": str(raw.get("lighting", "overhead")),
        "distractors": str(raw.get("distractors", "none")),
        "split": str(raw.get("split", "id")),
    }


def score_from_key(ch: str | None) -> bool | None:
    if ch is None:
        return None
    c = ch.strip().lower()
    if c in SCORE_SUCCESS:
        return True
    if c in SCORE_FAIL:
        return False
    return None


def _pc_success(n_success: int, n: int) -> float:
    if n <= 0:
        return 0.0
    return 100.0 * n_success / n


def _default_reset_confirm(condition: Condition, trial_i: int, n_trials: int) -> None:
    print(
        f"Reset scene for {condition.id}  trial {trial_i + 1}/{n_trials}  "
        f"(pen={condition.pen}, lighting={condition.lighting}, distractors={condition.distractors})",
        flush=True,
    )
    print("Arm is at the demo start pose. Place the pen on the taped mark. Ready the keys zone.", flush=True)
    input("Press Enter when the scene is reset (Ctrl-C to abort) ")


def _wait_for_score(keys: KeySource, sleep: Callable[[float], None]) -> bool:
    print("Score this trial: y=success  n=fail  (s/f aliases)", flush=True)
    while True:
        verdict = score_from_key(keys.poll())
        if verdict is not None:
            return verdict
        sleep(0.05)


def summarize(results: list[TrialResult], condition_ids: list[str]) -> dict[str, Any]:
    n_trials = len(results)
    n_success = sum(1 for r in results if r.success)
    per_condition: dict[str, dict[str, float | int]] = {}
    for cid in condition_ids:
        rows = [r for r in results if r.condition_id == cid]
        n = len(rows)
        ns = sum(1 for r in rows if r.success)
        per_condition[cid] = {"n": n, "n_success": ns, "pc_success": _pc_success(ns, n)}
    return {
        "pc_success": _pc_success(n_success, n_trials),
        "n_trials": n_trials,
        "n_success": n_success,
        "per_condition": per_condition,
    }


def _checkpoint_summary(
    run_dir: Path,
    results: list[TrialResult],
    condition_ids: list[str],
    n_saved: int,
    success_dataset: Any | None,
) -> dict[str, Any]:
    summary = summarize(results, condition_ids)
    summary["n_saved_success"] = n_saved
    if success_dataset is not None:
        summary["success_dataset"] = str(success_dataset.root)
    _write_json_atomic(run_dir / "summary.json", summary)
    return summary


def run_protocol(
    *,
    protocol: Protocol,
    follower: Any,
    policy: Any,
    fps: int,
    run_dir: Path,
    keys: KeySource,
    camera_name: str | None = None,
    camera_names: list[str] | None = None,
    n_trials: int | None = None,
    reset_confirm: Callable[[Condition, int, int], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.perf_counter,
    max_steps: int | None = None,
    depth_source: Any | None = None,
    depth_camera_name: str = "wrist",
    success_dataset: Any | None = None,
    policy_tag: str = "act",
    resume: bool = True,
) -> dict[str, Any]:
    n = protocol.n_trials_per_condition if n_trials is None else int(n_trials)
    if n < 1:
        raise ValueError("n_trials must be >= 1")
    effective = replace(protocol, n_trials_per_condition=n)
    condition_ids = [c.id for c in effective.conditions]
    confirm = reset_confirm if reset_confirm is not None else _default_reset_confirm
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(run_dir / "protocol.json", effective.to_dict())
    print(f"Task: {effective.task}", flush=True)
    print(f"Success: {effective.success_criterion}", flush=True)
    print(f"Timeout {effective.timeout_s}s  {n} trials × {len(effective.conditions)} conditions", flush=True)
    if success_dataset is not None:
        print(
            f"Saving successful trials into {success_dataset.root} "
            f"(resume count={success_dataset.meta.episode_count})",
            flush=True,
        )

    results: list[TrialResult] = _load_existing_results(run_dir) if resume else []
    completed_per_cond: dict[str, int] = {}
    for r in results:
        completed_per_cond[r.condition_id] = completed_per_cond.get(r.condition_id, 0) + 1
    n_saved = sum(1 for r in results if r.saved_episode is not None)
    if results:
        print(
            f"Resuming eval in {run_dir}: skipping {len(results)} already-completed trial(s).",
            flush=True,
        )

    trial_index = 0
    for condition in effective.conditions:
        already_done = completed_per_cond.get(condition.id, 0)
        for trial_i in range(n):
            trial_index += 1
            if trial_i < already_done:
                continue

            if effective.home_qpos is not None:
                print("Returning slowly to demo start pose (keep the workspace clear)…", flush=True)
                interpolate_to_qpos(
                    follower,
                    effective.home_qpos,
                    n_steps=effective.home_steps,
                    dt=effective.home_dt,
                    sleep=sleep,
                )
            confirm(condition, trial_i, n)
            scored: list[bool] = []

            def should_stop() -> bool:
                verdict = score_from_key(keys.poll())
                if verdict is None:
                    return False
                scored.append(verdict)
                return True

            writer = None
            if success_dataset is not None:
                from so101.dataset import EpisodeWriter

                writer = EpisodeWriter(
                    success_dataset,
                    success_dataset.next_episode_index(),
                    source="eval_success",
                    intervention=False,
                    tags=(
                        "eval_success",
                        f"condition={condition.id}",
                        f"policy={policy_tag}",
                    ),
                )

            try:
                steps = run_eval_loop(
                    follower=follower,
                    policy=policy,
                    camera_name=camera_name,
                    camera_names=camera_names,
                    fps=fps,
                    duration_s=effective.timeout_s,
                    max_steps=max_steps,
                    sleep=sleep,
                    now=now,
                    should_stop=should_stop,
                    depth_source=depth_source,
                    depth_camera_name=depth_camera_name,
                    writer=writer,
                )
            except Exception:
                if writer is not None and not writer.is_saved:
                    writer.abort()
                raise

            early_stop = bool(scored)
            success = scored[0] if scored else _wait_for_score(keys, sleep)
            saved_episode: int | None = None
            if writer is not None:
                if success and writer.num_frames > 0:
                    folder = writer.save()
                    saved_episode = writer.index
                    n_saved += 1
                    print(
                        f"Saved success episode {writer.index:06d} → {folder}",
                        flush=True,
                    )
                elif not writer.is_saved:
                    writer.abort()
            result = TrialResult(
                trial_index=trial_index,
                condition_id=condition.id,
                success=success,
                steps=steps,
                early_stop=early_stop,
                timeout_s=effective.timeout_s,
                saved_episode=saved_episode,
            )
            results.append(result)
            trial_dir = run_dir / "trials" / f"{trial_index:04d}"
            trial_dir.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(trial_dir / "condition.json", asdict(condition))
            _write_json_atomic(trial_dir / "result.json", result.to_dict())
            _checkpoint_summary(run_dir, results, condition_ids, n_saved, success_dataset)

            mark = "SUCCESS" if success else "FAIL"
            print(
                f"Trial {trial_index:04d} {condition.id} {mark}  steps={steps} "
                f"early_stop={early_stop}"
                + (f"  saved={saved_episode:06d}" if saved_episode is not None else ""),
                flush=True,
            )

    summary = _checkpoint_summary(run_dir, results, condition_ids, n_saved, success_dataset)
    if success_dataset is not None and n_saved > 0:
        from so101.dataset import compute_stats, write_stats

        write_stats(success_dataset.root, compute_stats(success_dataset))
        print(
            f"Updated {success_dataset.root}/stats.json  "
            f"episodes={success_dataset.meta.episode_count}",
            flush=True,
        )
    print(
        f"pc_success={summary['pc_success']}  {summary['n_success']}/{summary['n_trials']}  "
        f"saved={n_saved}  logs={run_dir}",
        flush=True,
    )
    return summary
