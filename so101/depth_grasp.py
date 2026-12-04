"""Metric wrist-depth grasp assist + blob tracking + gripper stall detect."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from so101.dataset.schema import JOINT_NAMES

_GRIPPER_IDX = JOINT_NAMES.index("gripper")


def format_joint_angles(qpos: np.ndarray, *, precision: int = 1) -> str:
    """Compact ``name=deg`` list for terminal logs."""
    q = np.asarray(qpos, dtype=np.float32).reshape(-1)
    parts: list[str] = []
    for i, name in enumerate(JOINT_NAMES):
        if i >= q.shape[0]:
            break
        parts.append(f"{name}={float(q[i]):.{precision}f}")
    return " ".join(parts)


@dataclass
class DepthGraspConfig:
    """Tune for keys-on-table with D405 wrist cam (mm)."""

    enabled: bool = True
    roi_frac: float = 0.3
    enter_mm: float = 180.0
    target_mm: float = 95.0
    exit_mm: float = 280.0
    tol_mm: float = 15.0
    min_mm: float = 40.0
    max_mm: float = 2000.0
    gain_deg_per_mm: float = 0.08
    vertical_joints: tuple[str, ...] = ("shoulder_lift", "elbow_flex")
    # Positive sign: increase joint when object is farther than target (depth > target).
    joint_signs: dict[str, float] = field(
        default_factory=lambda: {"shoulder_lift": 1.0, "elbow_flex": 1.0}
    )
    max_delta_deg: float = 4.0
    # Per-step pan/oy clamp (keeps lateral tracking from wind-up).
    max_lateral_delta_deg: float = 3.0
    # Max |pan − pan_at_grasp_enter| while centering; 0 disables.
    center_pan_limit_deg: float = 12.0
    close_gripper: bool = True
    gripper_closed: float = 15.0
    hold_close_frames: int = 8
    # Nearest-depth blob tracking (image X → lateral joints).
    track_enabled: bool = True
    track_roi_frac: float = 0.7
    track_band_mm: float = 40.0
    # Percentile used as "nearest" depth. 0 = absolute min (legacy). A small value
    # (e.g. 0.5-1) rejects single flying pixels, but can lock onto the table if the
    # object covers less than that fraction of the ROI.
    near_pct: float = 0.0
    gain_deg_per_norm: float = 8.0
    lateral_joints: tuple[str, ...] = ("shoulder_pan",)
    lateral_signs: dict[str, float] = field(default_factory=lambda: {"shoulder_pan": 1.0})
    # Grasp held? gripper position residual after close (no extra sensor).
    detect_grasp: bool = True
    stall_gap: float = 4.0
    gripper_open: float = 55.0
    retry_on_miss: int = 1
    # Frames to hold the arm still with jaws commanded open before re-trying.
    reopen_frames: int = 12
    # Per-frame lift/elbow nudge away from the object while reopening (miss retry).
    # Without this, retry pinches the same empty pose again.
    reopen_retreat_deg: float = 1.5
    depth_confirm: bool = False
    depth_confirm_tol_mm: float = 25.0
    # While idle with a visible blob (med <= exit_mm), scale base arm deltas
    # toward current state so ACT cannot overshoot before enter_mm. 1.0 = off.
    approach_dampen: float = 1.0
    # Center-first: keep nearest blob near image mid before closing / depth dive.
    # close_ox_max <= 0 disables the gate (legacy depth-only close).
    close_ox_max: float = 0.0
    # Image-X offset where the finger gap sits relative to the wrist-cam center.
    # ox is steered toward this bias (0 = geometric image center).
    close_ox_bias: float = 0.0
    # Drive this many mm closer than target_mm before allowing the pinch (fingertips
    # past the visual depth so the clip is inside the jaws, not just under the cam).
    preclose_push_mm: float = 0.0
    # If True, skip vertical depth servo until |ox| <= close_ox_max (grippers follow).
    center_before_depth: bool = False
    # Optional image-Y → joint (keeps blob mid-frame vertically in the wrist view).
    track_oy: bool = False
    oy_joints: tuple[str, ...] = ("wrist_flex",)
    oy_signs: dict[str, float] = field(default_factory=lambda: {"wrist_flex": 1.0})
    gain_oy_deg_per_norm: float = 10.0
    # Only command fully open OR fully closed (no ACT half-pinch).
    # Joint units on this arm: gripper_open≈100 (wide), gripper_closed≈0 (shut).
    binary_gripper: bool = True
    # Require depth+center OK for this many consecutive frames before closing.
    close_settle_frames: int = 0
    # Optional |oy| gate (0 disables). Keeps blob near mid-height before pinch.
    close_oy_max: float = 0.0
    # While centering, freeze non-servo arm joints at measured state (kill ACT drift).
    freeze_while_centering: bool = False
    # ACT approaches + closes; depth only pans/oy-aligns. Never binary-snap the jaws.
    align_only: bool = False
    # After reset, hold the arm still this many frames so ACT can start before motion.
    warmup_hold_frames: int = 0
    # After warmup: pure ACT for this many frames (approach) before depth may pan.
    act_approach_frames: int = 0
    # Need this many consecutive centered frames before handing the gripper to ACT.
    align_release_frames: int = 3
    # Keep jaws open during approach/align; ACT only closes after release.
    hold_gripper_open_until_aligned: bool = True
    # Continuous ACT+depth fusion (same priority every frame). Overrides align_only.
    fuse_mode: bool = False
    # Weight on ACT target for fused arm joints; depth gets (1 - fuse_act_weight).
    fuse_act_weight: float = 0.5
    # EMA on the fused command (1 = no smooth, ~0.2–0.4 = slow/smooth).
    smooth_alpha: float = 0.3
    # Per-frame |cmd − measured| cap for arm joints (deg) — kills jumps/drift.
    max_step_deg: float = 1.5
    # Per-frame gripper step cap (joint units).
    max_gripper_step: float = 4.0
    # Skip vertical depth blend unless |depth − target| ≥ this (mm). Stops depth
    # from fighting ACT's last reach when the wrist already reads ~target far away.
    fuse_vert_min_err_mm: float = 20.0
    # Extra depth weight on pan when |ox| is large (0–1 added on top of 1−act_w).
    fuse_lateral_boost: float = 0.25
    # Fuse: force jaws open until open_seen (ACT often stays mid-shut from home).
    fuse_force_open: bool = True
    # After open_seen, drive shut once |depth−eff_target| ≤ this (mm). Breaks hover
    # when ACT never pinches; empty→retry / HELD→PLACE still apply.
    fuse_close_err_mm: float = 22.0
    # Fuse empty-pinch: evaluate once measured gripper drops to this (joint units).
    empty_grip_max: float = 25.0
    # Must see jaws this open before empty/HELD detect (avoids false HELD at home).
    open_seen_min: float = 40.0
    # After HELD: pure ACT place; keep shut until ACT commands ≥ this.
    place_release_min: float = 45.0
    # Per-frame arm step during place (transport to bowl).
    place_max_step_deg: float = 8.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DepthGraspConfig:
        fields = cls.__dataclass_fields__
        kwargs: dict[str, Any] = {}
        for k, v in data.items():
            if k not in fields:
                continue
            if k in {"vertical_joints", "lateral_joints", "oy_joints"}:
                kwargs[k] = tuple(str(x) for x in v)
            elif k in {"joint_signs", "lateral_signs", "oy_signs"}:
                kwargs[k] = {str(a): float(b) for a, b in dict(v).items()}
            else:
                kwargs[k] = v
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "roi_frac": self.roi_frac,
            "enter_mm": self.enter_mm,
            "target_mm": self.target_mm,
            "exit_mm": self.exit_mm,
            "tol_mm": self.tol_mm,
            "min_mm": self.min_mm,
            "max_mm": self.max_mm,
            "gain_deg_per_mm": self.gain_deg_per_mm,
            "vertical_joints": list(self.vertical_joints),
            "joint_signs": dict(self.joint_signs),
            "max_delta_deg": self.max_delta_deg,
            "max_lateral_delta_deg": self.max_lateral_delta_deg,
            "center_pan_limit_deg": self.center_pan_limit_deg,
            "close_gripper": self.close_gripper,
            "gripper_closed": self.gripper_closed,
            "hold_close_frames": self.hold_close_frames,
            "track_enabled": self.track_enabled,
            "track_roi_frac": self.track_roi_frac,
            "track_band_mm": self.track_band_mm,
            "near_pct": self.near_pct,
            "gain_deg_per_norm": self.gain_deg_per_norm,
            "lateral_joints": list(self.lateral_joints),
            "lateral_signs": dict(self.lateral_signs),
            "detect_grasp": self.detect_grasp,
            "stall_gap": self.stall_gap,
            "gripper_open": self.gripper_open,
            "retry_on_miss": self.retry_on_miss,
            "reopen_frames": self.reopen_frames,
            "reopen_retreat_deg": self.reopen_retreat_deg,
            "depth_confirm": self.depth_confirm,
            "depth_confirm_tol_mm": self.depth_confirm_tol_mm,
            "approach_dampen": self.approach_dampen,
            "close_ox_max": self.close_ox_max,
            "close_ox_bias": self.close_ox_bias,
            "preclose_push_mm": self.preclose_push_mm,
            "center_before_depth": self.center_before_depth,
            "track_oy": self.track_oy,
            "oy_joints": list(self.oy_joints),
            "oy_signs": dict(self.oy_signs),
            "gain_oy_deg_per_norm": self.gain_oy_deg_per_norm,
            "binary_gripper": self.binary_gripper,
            "close_settle_frames": self.close_settle_frames,
            "close_oy_max": self.close_oy_max,
            "freeze_while_centering": self.freeze_while_centering,
            "align_only": self.align_only,
            "warmup_hold_frames": self.warmup_hold_frames,
            "act_approach_frames": self.act_approach_frames,
            "align_release_frames": self.align_release_frames,
            "hold_gripper_open_until_aligned": self.hold_gripper_open_until_aligned,
            "fuse_mode": self.fuse_mode,
            "fuse_act_weight": self.fuse_act_weight,
            "smooth_alpha": self.smooth_alpha,
            "max_step_deg": self.max_step_deg,
            "max_gripper_step": self.max_gripper_step,
            "fuse_vert_min_err_mm": self.fuse_vert_min_err_mm,
            "fuse_lateral_boost": self.fuse_lateral_boost,
            "fuse_force_open": self.fuse_force_open,
            "fuse_close_err_mm": self.fuse_close_err_mm,
            "empty_grip_max": self.empty_grip_max,
            "open_seen_min": self.open_seen_min,
            "place_release_min": self.place_release_min,
            "place_max_step_deg": self.place_max_step_deg,
        }


def median_roi_depth_mm(
    depth_u16: np.ndarray,
    *,
    roi_frac: float = 0.3,
    min_mm: float = 40.0,
    max_mm: float = 2000.0,
) -> float | None:
    """Median depth (mm) in a centered ROI; None if no valid pixels."""
    z = np.asarray(depth_u16)
    if z.ndim != 2:
        raise ValueError(f"depth must be HxW, got {z.shape}")
    h, w = z.shape
    rf = float(np.clip(roi_frac, 0.05, 1.0))
    rh, rw = max(1, int(h * rf)), max(1, int(w * rf))
    y0 = (h - rh) // 2
    x0 = (w - rw) // 2
    patch = z[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
    valid = patch[(patch >= min_mm) & (patch <= max_mm)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def nearest_depth_blob(
    depth_u16: np.ndarray,
    *,
    roi_frac: float = 0.7,
    min_mm: float = 40.0,
    max_mm: float = 2000.0,
    band_mm: float = 40.0,
    near_pct: float = 0.0,
) -> tuple[float, float, float] | None:
    """Nearest valid depth cluster in a centered ROI.

    Returns ``(offset_x, offset_y, depth_mm)`` where offsets are normalized to
    roughly [-1, 1] relative to the full image center (right/down positive),
    or ``None`` if no valid pixels.
    """
    z = np.asarray(depth_u16)
    if z.ndim != 2:
        raise ValueError(f"depth must be HxW, got {z.shape}")
    h, w = z.shape
    rf = float(np.clip(roi_frac, 0.05, 1.0))
    rh, rw = max(1, int(h * rf)), max(1, int(w * rf))
    y0 = (h - rh) // 2
    x0 = (w - rw) // 2
    patch = z[y0 : y0 + rh, x0 : x0 + rw].astype(np.float32)
    valid = (patch >= min_mm) & (patch <= max_mm)
    if not np.any(valid):
        return None
    vals = patch[valid]
    if near_pct > 0.0:
        z_min = float(np.percentile(vals, float(np.clip(near_pct, 0.0, 50.0))))
    else:
        z_min = float(vals.min())
    blob = valid & (patch <= z_min + max(float(band_mm), 1.0))
    ys, xs = np.nonzero(blob)
    if ys.size == 0:
        return None
    cy = float(ys.mean()) + y0
    cx = float(xs.mean()) + x0
    depth = float(np.median(patch[blob]))
    # Normalize by half-width/height so ±1 ≈ image edge.
    offset_x = (cx - (w - 1) * 0.5) / max(w * 0.5, 1.0)
    offset_y = (cy - (h - 1) * 0.5) / max(h * 0.5, 1.0)
    return float(offset_x), float(offset_y), depth


def gripper_stall_held(
    measured: float,
    commanded_closed: float,
    *,
    stall_gap: float,
) -> bool:
    """True when the jaw stops short of the closed command (object in fingers)."""
    return abs(float(measured) - float(commanded_closed)) >= float(stall_gap)


class DepthGraspController:
    """State machine: idle → grasping → closing → done (until reset).

    A missed grasp with retries left goes closing → reopening → grasping.
    """

    def __init__(self, cfg: DepthGraspConfig | None = None) -> None:
        self.cfg = cfg or DepthGraspConfig()
        self.phase: str = "idle"
        self._last_center_log: str = ""
        self._close_left: int = 0
        self._settle_left: int = 0
        self._reopen_left: int = 0
        self._retries_left: int = max(0, int(self.cfg.retry_on_miss))
        self.last_depth_mm: float | None = None
        self.last_offset_xy: tuple[float, float] | None = None
        self.grasp_held: bool | None = None
        self.last_gripper_residual: float | None = None
        self._lateral_anchor: dict[str, float] = {}
        self._pan_limited: bool = False
        self._frame: int = 0
        self._align_ok_left: int = 0
        self._align_released: bool = False
        self._prev_cmd: np.ndarray | None = None
        self._empty_close_frames: int = 0
        self._empty_open_left: int = 0
        self._saw_gripper_open: bool = False
        self._place_mode: bool = False
        self._retry_left: int = 0

    def reset(self) -> None:
        self.phase = "idle"
        self._close_left = 0
        self._settle_left = 0
        self._reopen_left = 0
        self._retries_left = max(0, int(self.cfg.retry_on_miss))
        self.last_depth_mm = None
        self.last_offset_xy = None
        self.grasp_held = None
        self.last_gripper_residual = None
        self._last_center_log = ""
        self._lateral_anchor = {}
        self._pan_limited = False
        self._frame = 0
        self._align_ok_left = 0
        self._align_released = False
        self._prev_cmd = None
        self._empty_close_frames = 0
        self._empty_open_left = 0
        self._saw_gripper_open = False
        self._place_mode = False
        self._retry_left = 0

    def override(
        self,
        action: np.ndarray,
        state: np.ndarray,
        depth_u16: np.ndarray | None,
    ) -> np.ndarray:
        out = np.asarray(action, dtype=np.float32).copy()
        self._frame += 1
        if not self.cfg.enabled or depth_u16 is None:
            return out

        offset_xy: tuple[float, float] | None = None
        med: float | None
        if self.cfg.track_enabled:
            blob = nearest_depth_blob(
                depth_u16,
                roi_frac=self.cfg.track_roi_frac,
                min_mm=self.cfg.min_mm,
                max_mm=self.cfg.max_mm,
                band_mm=self.cfg.track_band_mm,
                near_pct=self.cfg.near_pct,
            )
            if blob is not None:
                ox, oy, med = blob
                offset_xy = (ox, oy)
            else:
                med = None
        else:
            med = median_roi_depth_mm(
                depth_u16,
                roi_frac=self.cfg.roi_frac,
                min_mm=self.cfg.min_mm,
                max_mm=self.cfg.max_mm,
            )
        self.last_depth_mm = med
        self.last_offset_xy = offset_xy

        # Hold still while ACT loads / first chunk becomes meaningful.
        warmup = max(0, int(self.cfg.warmup_hold_frames))
        if warmup > 0 and self._frame <= warmup:
            self._hold_arm(out, state, keep=())
            out[_GRIPPER_IDX] = float(np.asarray(state, dtype=np.float32).reshape(-1)[_GRIPPER_IDX])
            self._prev_cmd = out.copy()
            if self._last_center_log != "warmup":
                print(
                    f"[depth-grasp] warmup hold {self._frame}/{warmup} "
                    f"(ACT starting) | {format_joint_angles(state)}",
                    flush=True,
                )
                self._last_center_log = "warmup"
            return out

        if self.cfg.fuse_mode:
            return self._override_fuse(out, state, med, offset_xy)

        if self.cfg.align_only:
            return self._override_align_only(out, state, med, offset_xy)

        if self.phase == "done":
            # Held → stay shut; miss → stay wide open. Never leave ACT mid-pinch.
            if self.cfg.binary_gripper:
                return self._snap_gripper(out, closed=bool(self.grasp_held))
            return out

        if self.phase == "closing":
            return self._force_close(out, state)

        if self.phase == "reopening":
            return self._reopen(out, state)

        if med is None:
            return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

        if self.phase == "idle":
            if med <= self.cfg.enter_mm:
                self.phase = "grasping"
                self._capture_lateral_anchor(state)
            else:
                # Dampen ACT's motion first, THEN add the lateral correction so the
                # tracking nudge isn't scaled down by approach_dampen as well.
                if med <= self.cfg.exit_mm:
                    self._dampen_approach(out, state)
                    if offset_xy is not None:
                        self._apply_lateral(out, state, offset_xy[0])
                return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

        if self.phase == "grasping" and med >= self.cfg.exit_mm:
            self.phase = "idle"
            self._settle_left = 0
            return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

        if self.phase != "grasping":
            return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

        if not self._lateral_anchor:
            self._capture_lateral_anchor(state)

        ox_bias = float(self.cfg.close_ox_bias)
        centered = True
        oy_ok = True
        if offset_xy is not None:
            ox_err = float(offset_xy[0]) - ox_bias
            self._apply_lateral(out, state, ox_err)
            if self.cfg.track_oy:
                self._apply_oy(out, state, offset_xy[1])
            if float(self.cfg.close_ox_max) > 0.0:
                centered = abs(ox_err) <= float(self.cfg.close_ox_max)
            if float(self.cfg.close_oy_max) > 0.0:
                oy_ok = abs(float(offset_xy[1])) <= float(self.cfg.close_oy_max)
        elif float(self.cfg.close_ox_max) > 0.0 or float(self.cfg.close_oy_max) > 0.0:
            # Need a blob to know we're mid-frame — wait instead of blind close.
            centered = False
            oy_ok = False

        # Dive past the visual target so fingertips enclose the clip, not just hover.
        eff_target = float(self.cfg.target_mm) - float(self.cfg.preclose_push_mm)
        error = med - eff_target  # >0 → too far
        # If pan hit the engage-anchor limit, stop chasing — push in and close anyway.
        if self._pan_limited and not centered:
            if self._last_center_log != "pan_cap":
                print(
                    f"[depth-grasp] pan limit ±{self.cfg.center_pan_limit_deg:.0f}° "
                    f"— stop chase, push-in/close | {format_joint_angles(state)}",
                    flush=True,
                )
                self._last_center_log = "pan_cap"
            centered = True
        aligned = centered and oy_ok
        # Center first: grippers follow the blob in-frame before diving on depth.
        if self.cfg.center_before_depth and not aligned:
            self._settle_left = 0
            if self.cfg.freeze_while_centering:
                # Keep pan (+ oy) AND vertical depth joints live so we can still
                # push in while sliding over the clip — freezing lift caused empty pinches.
                keep = set(self.cfg.lateral_joints)
                keep.update(self.cfg.vertical_joints)
                if self.cfg.track_oy:
                    keep.update(self.cfg.oy_joints)
                self._hold_arm(out, state, keep=keep)
                if offset_xy is not None:
                    self._apply_lateral(out, state, float(offset_xy[0]) - ox_bias)
                    if self.cfg.track_oy:
                        self._apply_oy(out, state, offset_xy[1])
            self._apply_vertical(out, state, error)
            if self._last_center_log != "wait":
                ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
                oy_s = f"{offset_xy[1]:+.2f}" if offset_xy is not None else "none"
                print(
                    f"[depth-grasp] center first ox={ox_s} oy={oy_s} "
                    f"(need |ox−bias|≤{self.cfg.close_ox_max:.2f} bias={ox_bias:+.2f}"
                    + (
                        f" |oy|≤{self.cfg.close_oy_max:.2f}"
                        if float(self.cfg.close_oy_max) > 0
                        else ""
                    )
                    + f") depth={med:.0f}mm→{eff_target:.0f} | {format_joint_angles(state)}",
                    flush=True,
                )
                self._last_center_log = "wait"
            return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

        self._apply_vertical(out, state, error)

        if abs(error) <= self.cfg.tol_mm and self.cfg.close_gripper:
            if not aligned:
                self._settle_left = 0
                if self._last_center_log != "align":
                    ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
                    print(
                        f"[depth-grasp] wait align ox={ox_s} "
                        f"depth={med:.0f}mm | {format_joint_angles(state)}",
                        flush=True,
                    )
                    self._last_center_log = "align"
                return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

            need = max(0, int(self.cfg.close_settle_frames))
            if need > 0:
                self._settle_left += 1
                if self._settle_left < need:
                    if self._last_center_log != "settle":
                        ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
                        print(
                            f"[depth-grasp] settle {self._settle_left}/{need} "
                            f"depth={med:.0f}mm ox={ox_s} | {format_joint_angles(state)}",
                            flush=True,
                        )
                        self._last_center_log = "settle"
                    return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

            ox_msg = f" ox={offset_xy[0]:+.2f}" if offset_xy is not None else ""
            oy_msg = f" oy={offset_xy[1]:+.2f}" if offset_xy is not None else ""
            print(
                f"[depth-grasp] close at {med:.0f}mm "
                f"(target {eff_target:.0f}±{self.cfg.tol_mm:.0f}"
                f"{'/push' if float(self.cfg.preclose_push_mm) > 0 else ''})"
                f"{ox_msg}{oy_msg} jaws→{self.cfg.gripper_closed:.0f} (binary)"
                + (f" settle={need}" if need else "")
                + f" | {format_joint_angles(state)}",
                flush=True,
            )
            self._last_center_log = "ok"
            self._settle_left = 0
            self.phase = "closing"
            self._close_left = max(1, int(self.cfg.hold_close_frames))
            return self._force_close(out, state)

        self._settle_left = 0
        self._last_center_log = "ok"
        return self._snap_gripper(out, closed=False) if self.cfg.binary_gripper else out

    def _override_fuse(
        self,
        out: np.ndarray,
        state: np.ndarray,
        med: float | None,
        offset_xy: tuple[float, float] | None,
    ) -> np.ndarray:
        """Blend ACT and depth *deltas* every frame, then light rate-limit + EMA.

        Blending absolute poses pinned the arm at home whenever wrist depth was
        already near target. Mixing deltas keeps ACT's approach alive while depth
        still steers pan/lift equally. After HELD → pure ACT place-in-bowl.
        """
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        act = np.asarray(out, dtype=np.float32).reshape(-1)
        n = min(act.shape[0], st.shape[0], len(JOINT_NAMES))

        if _GRIPPER_IDX < st.shape[0] and float(st[_GRIPPER_IDX]) >= float(
            self.cfg.open_seen_min
        ):
            self._saw_gripper_open = True

        # Bad grasp → open jaws, back off a few steps, then fuse again.
        if self._retry_left > 0:
            return self._override_fuse_retry(act, st, n)

        # Clip in hand → stop depth steering so ACT can carry to the bowl + release.
        if self._place_mode or self.grasp_held is True:
            return self._override_fuse_place(act, st, n)

        act_delta = act[:n] - st[:n]
        depth_delta = np.zeros(n, dtype=np.float32)

        lat_cap = float(self.cfg.max_lateral_delta_deg)
        if lat_cap <= 0.0:
            lat_cap = float(self.cfg.max_delta_deg)
        vert_cap = float(self.cfg.max_delta_deg)

        ox_max = float(self.cfg.close_ox_max)
        oy_max = float(self.cfg.close_oy_max)
        centered = True
        oy_ok = True
        ox_err = 0.0

        if offset_xy is not None:
            ox_err = float(offset_xy[0]) - float(self.cfg.close_ox_bias)
            if ox_max > 0.0:
                centered = abs(ox_err) <= ox_max
            if oy_max > 0.0:
                oy_ok = abs(float(offset_xy[1])) <= oy_max

            for name in self.cfg.lateral_joints:
                if name not in JOINT_NAMES:
                    continue
                i = JOINT_NAMES.index(name)
                if i >= n:
                    continue
                sign = float(self.cfg.lateral_signs.get(name, 1.0))
                depth_delta[i] = float(
                    np.clip(sign * self.cfg.gain_deg_per_norm * ox_err, -lat_cap, lat_cap)
                )
            if self.cfg.track_oy:
                for name in self.cfg.oy_joints:
                    if name not in JOINT_NAMES:
                        continue
                    i = JOINT_NAMES.index(name)
                    if i >= n:
                        continue
                    sign = float(self.cfg.oy_signs.get(name, 1.0))
                    depth_delta[i] = float(
                        np.clip(
                            sign * self.cfg.gain_oy_deg_per_norm * float(offset_xy[1]),
                            -vert_cap,
                            vert_cap,
                        )
                    )
        elif ox_max > 0.0 or oy_max > 0.0:
            centered = False
            oy_ok = False

        eff_target = float(self.cfg.target_mm) - float(self.cfg.preclose_push_mm)
        depth_err = None if med is None else float(med) - eff_target
        vert_active = False
        if (
            med is not None
            and med <= float(self.cfg.exit_mm)
            and abs(float(depth_err)) >= float(self.cfg.fuse_vert_min_err_mm)
        ):
            vert_active = True
            for name in self.cfg.vertical_joints:
                if name not in JOINT_NAMES:
                    continue
                i = JOINT_NAMES.index(name)
                if i >= n:
                    continue
                sign = float(self.cfg.joint_signs.get(name, 1.0))
                depth_delta[i] = float(
                    np.clip(
                        sign * self.cfg.gain_deg_per_mm * float(depth_err),
                        -vert_cap,
                        vert_cap,
                    )
                )

        w = float(np.clip(self.cfg.fuse_act_weight, 0.0, 1.0))
        lat_idx = {
            JOINT_NAMES.index(name)
            for name in self.cfg.lateral_joints
            if name in JOINT_NAMES
        }
        oy_idx = (
            {
                JOINT_NAMES.index(name)
                for name in self.cfg.oy_joints
                if name in JOINT_NAMES
            }
            if self.cfg.track_oy
            else set()
        )
        vert_idx = {
            JOINT_NAMES.index(name)
            for name in self.cfg.vertical_joints
            if name in JOINT_NAMES
        }

        # Stronger depth pan when the blob is off-center (finish the last few cm laterally).
        ox_abs = abs(ox_err) if offset_xy is not None else 0.0
        lat_w_act = w
        if ox_abs > 0.05:
            lat_w_act = float(
                np.clip(w - float(self.cfg.fuse_lateral_boost), 0.05, 1.0)
            )

        fused_delta = act_delta.copy()
        for i in lat_idx | oy_idx:
            if i < n and i != _GRIPPER_IDX:
                wi = lat_w_act if i in lat_idx else w
                fused_delta[i] = wi * float(act_delta[i]) + (1.0 - wi) * float(depth_delta[i])
        if vert_active:
            for i in vert_idx:
                if i < n and i != _GRIPPER_IDX:
                    fused_delta[i] = w * float(act_delta[i]) + (1.0 - w) * float(
                        depth_delta[i]
                    )
        # else: vertical stays pure ACT — depth already ~target but fingers may be short.
        grip_mode = "act"
        if _GRIPPER_IDX < n:
            fused_delta[_GRIPPER_IDX] = float(act_delta[_GRIPPER_IDX])
            # Home starts shut; ACT often never opens past ~20 → open_seen never fires.
            if bool(self.cfg.fuse_force_open) and not self._saw_gripper_open:
                fused_delta[_GRIPPER_IDX] = float(self.cfg.gripper_open) - float(
                    st[_GRIPPER_IDX]
                )
                grip_mode = "force_open"
            elif (
                self._saw_gripper_open
                and depth_err is not None
                and abs(float(depth_err)) <= float(self.cfg.fuse_close_err_mm)
                and centered
                and oy_ok
            ):
                # Near contact and aligned: pinch even if ACT stalls mid-open (hover fix).
                fused_delta[_GRIPPER_IDX] = float(self.cfg.gripper_closed) - float(
                    st[_GRIPPER_IDX]
                )
                grip_mode = "force_close"

        arm_step = max(0.1, float(self.cfg.max_step_deg))
        grip_step = max(0.1, float(self.cfg.max_gripper_step))
        fused = st[:n].copy()
        for i, name in enumerate(JOINT_NAMES[:n]):
            step = grip_step if name == "gripper" else arm_step
            fused[i] = float(st[i]) + float(np.clip(float(fused_delta[i]), -step, step))

        alpha = float(np.clip(self.cfg.smooth_alpha, 0.05, 1.0))
        if self._prev_cmd is not None and self._prev_cmd.shape[0] >= n:
            fused = alpha * fused + (1.0 - alpha) * self._prev_cmd[:n]
        out_f = act.copy()
        out_f[:n] = fused
        self._prev_cmd = out_f.astype(np.float32, copy=True)

        self.phase = "fuse"
        log_grip = grip_mode != "act" and self._last_center_log != f"fuse_{grip_mode}"
        if (
            self._frame % 30 == 0
            or log_grip
            or self._last_center_log
            not in {"fuse", "empty_open", "held", "fuse_force_open", "fuse_force_close"}
        ):
            ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
            d = f"{med:.0f}mm" if med is not None else "none"
            verr = f"{depth_err:+.0f}" if depth_err is not None else "n/a"
            gtag = f" grip={grip_mode}" if grip_mode != "act" else ""
            print(
                f"[depth-grasp] fuse Δ act_w={w:.2f} lat_w={lat_w_act:.2f} "
                f"vert={'on' if vert_active else 'ACT'} "
                f"depth={d} err={verr} ox={ox_s} step≤{arm_step:.1f}°{gtag} "
                f"| {format_joint_angles(st)}",
                flush=True,
            )
            self._last_center_log = f"fuse_{grip_mode}" if grip_mode != "act" else "fuse"
        return self._fuse_empty_open(
            out_f.astype(np.float32, copy=False), st, act=act
        )

    def _rate_limit_smooth(
        self,
        target: np.ndarray,
        state: np.ndarray,
        *,
        arm_step: float,
        grip_step: float,
    ) -> np.ndarray:
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        n = min(target.shape[0], st.shape[0], len(JOINT_NAMES))
        out = target.copy()
        for i, name in enumerate(JOINT_NAMES[:n]):
            step = grip_step if name == "gripper" else arm_step
            out[i] = float(st[i]) + float(np.clip(float(target[i]) - float(st[i]), -step, step))
        alpha = float(np.clip(self.cfg.smooth_alpha, 0.05, 1.0))
        if self._prev_cmd is not None and self._prev_cmd.shape[0] >= n:
            out[:n] = alpha * out[:n] + (1.0 - alpha) * self._prev_cmd[:n]
        self._prev_cmd = out.astype(np.float32, copy=True)
        return out.astype(np.float32, copy=False)

    def _override_fuse_place(
        self, act: np.ndarray, st: np.ndarray, n: int
    ) -> np.ndarray:
        """100% ACT after grasp confirm — no depth, no fuse EMA (bowl + release)."""
        if not self._place_mode:
            self._place_mode = True
            # Drop fuse command history so EMA cannot pull back toward depth blend.
            self._prev_cmd = None
            print(
                f"[depth-grasp] PLACE mode — 100% ACT to bowl "
                f"| {format_joint_angles(st)}",
                flush=True,
            )
            self._last_center_log = "place"

        # Arm: pass ACT through unchanged (no rate-limit / smooth toward fuse).
        out = np.asarray(act, dtype=np.float32).copy()
        # Gripper: keep shut while carrying; ACT opens once it commands a release.
        if _GRIPPER_IDX < n:
            act_g = float(act[_GRIPPER_IDX])
            if act_g < float(self.cfg.place_release_min):
                out[_GRIPPER_IDX] = float(self.cfg.gripper_closed)
            else:
                out[_GRIPPER_IDX] = act_g

        self._prev_cmd = out.astype(np.float32, copy=True)
        self.phase = "place"
        if self._frame % 30 == 0 or self._last_center_log != "place":
            g = float(out[_GRIPPER_IDX]) if _GRIPPER_IDX < out.shape[0] else float("nan")
            print(
                f"[depth-grasp] place 100% ACT grip_cmd={g:.1f} "
                f"| {format_joint_angles(st)}",
                flush=True,
            )
            self._last_center_log = "place"
        return out

    def _override_fuse_retry(
        self, act: np.ndarray, st: np.ndarray, n: int
    ) -> np.ndarray:
        """Open jaws and retreat a few degrees, then resume grasp."""
        cmd = np.asarray(st[:n], dtype=np.float32).copy()
        if cmd.shape[0] < act.shape[0]:
            full = act.copy()
            full[:n] = cmd
            cmd = full
        else:
            cmd = cmd.copy()

        retreat = float(self.cfg.reopen_retreat_deg)
        if retreat > 0.0:
            for name in self.cfg.vertical_joints:
                if name not in JOINT_NAMES:
                    continue
                i = JOINT_NAMES.index(name)
                if i >= n:
                    continue
                sign = float(self.cfg.joint_signs.get(name, 1.0))
                # Opposite of "too far → closer": back fingertips off the miss pose.
                delta = float(
                    np.clip(-sign * retreat, -self.cfg.max_delta_deg, self.cfg.max_delta_deg)
                )
                cmd[i] = float(st[i]) + delta

        if _GRIPPER_IDX < cmd.shape[0]:
            cmd[_GRIPPER_IDX] = float(self.cfg.gripper_open)

        arm_step = max(0.1, float(self.cfg.max_step_deg))
        grip_step = max(float(self.cfg.max_gripper_step), 15.0)
        out = self._rate_limit_smooth(cmd, st, arm_step=arm_step, grip_step=grip_step)
        self.phase = "retry"
        self._retry_left -= 1

        if self._last_center_log != "retry":
            print(
                f"[depth-grasp] RETRY retreat {self._retry_left + 1} frames left "
                f"(retries_left={self._retries_left}) | {format_joint_angles(st)}",
                flush=True,
            )
            self._last_center_log = "retry"

        if self._retry_left <= 0:
            self.grasp_held = None
            self._place_mode = False
            self._empty_close_frames = 0
            self._empty_open_left = 0
            self._pan_limited = False
            self._lateral_anchor = {}
            if self.cfg.align_only and not self.cfg.fuse_mode:
                self._align_released = False
                self._align_ok_left = 0
                self.phase = "idle"
                print(
                    f"[depth-grasp] retry done — re-aligning with depth "
                    f"| {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "retry_align"
            else:
                print(
                    f"[depth-grasp] retry done — re-approach with fuse "
                    f"| {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "fuse"
        return out

    def _fuse_empty_open(
        self,
        out: np.ndarray,
        state: np.ndarray,
        *,
        act: np.ndarray | None = None,
    ) -> np.ndarray:
        """If a pinch bottoms out empty, force the jaws open (ACT often stays shut)."""
        if not self.cfg.detect_grasp or _GRIPPER_IDX >= out.shape[0]:
            return out
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        if _GRIPPER_IDX >= st.shape[0]:
            return out
        measured = float(st[_GRIPPER_IDX])
        open_cmd = float(self.cfg.gripper_open)

        if self._empty_open_left > 0:
            out[_GRIPPER_IDX] = open_cmd
            if self._prev_cmd is not None and _GRIPPER_IDX < self._prev_cmd.shape[0]:
                self._prev_cmd[_GRIPPER_IDX] = open_cmd
            self._empty_open_left -= 1
            if self._empty_open_left <= 0 and self._last_center_log == "empty_open":
                print(
                    f"[depth-grasp] empty→open done | {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "fuse"
            return out

        if self.grasp_held is True or self._place_mode:
            return out

        # Ignore home/rest closed jaws until we've opened for approach.
        if not self._saw_gripper_open:
            return out

        if measured > float(self.cfg.empty_grip_max):
            self._empty_close_frames = 0
            return out

        self._empty_close_frames += 1
        need = max(3, int(self.cfg.close_settle_frames) if self.cfg.close_settle_frames else 5)
        if self._empty_close_frames < need:
            return out

        residual = abs(measured - float(self.cfg.gripper_closed))
        self.last_gripper_residual = residual
        held = gripper_stall_held(
            measured, self.cfg.gripper_closed, stall_gap=self.cfg.stall_gap
        )
        if held:
            self.grasp_held = True
            self._place_mode = True
            print(
                f"[depth-grasp] HELD residual={residual:.2f} "
                f"(stall>={self.cfg.stall_gap}) → PLACE | {format_joint_angles(st)}",
                flush=True,
            )
            self._last_center_log = "held"
            act_cmd = np.asarray(act if act is not None else out, dtype=np.float32)
            return self._override_fuse_place(
                act_cmd,
                st,
                min(act_cmd.shape[0], st.shape[0], len(JOINT_NAMES)),
            )

        # Empty pinch — open, retreat, and re-grasp if retries remain.
        self.grasp_held = False
        self._place_mode = False
        self._empty_close_frames = 0
        if self._retries_left > 0:
            self._retries_left -= 1
            self._retry_left = max(1, int(self.cfg.reopen_frames))
            self._empty_open_left = 0
            print(
                f"[depth-grasp] MISS empty residual={residual:.2f} "
                f"(stall>={self.cfg.stall_gap}) — back off + retry "
                f"({self._retries_left} left) | {format_joint_angles(st)}",
                flush=True,
            )
            act_cmd = np.asarray(act if act is not None else out, dtype=np.float32)
            return self._override_fuse_retry(
                act_cmd,
                st,
                min(act_cmd.shape[0], st.shape[0], len(JOINT_NAMES)),
            )

        self._empty_open_left = max(1, int(self.cfg.reopen_frames))
        out[_GRIPPER_IDX] = open_cmd
        if self._prev_cmd is not None and _GRIPPER_IDX < self._prev_cmd.shape[0]:
            self._prev_cmd[_GRIPPER_IDX] = open_cmd
        print(
            f"[depth-grasp] MISS empty residual={residual:.2f} "
            f"(stall>={self.cfg.stall_gap}) — opening jaws (no retries left) "
            f"| {format_joint_angles(st)}",
            flush=True,
        )
        self._last_center_log = "empty_open"
        return out

    def _override_align_only(
        self,
        out: np.ndarray,
        state: np.ndarray,
        med: float | None,
        offset_xy: tuple[float, float] | None,
    ) -> np.ndarray:
        """Phased hybrid: ACT approach → depth pan-align → ACT close (+ optional retry).

        Never freezes pan forever, never binary-snaps jaws.
        """
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        n = min(out.shape[0], st.shape[0], len(JOINT_NAMES))

        if _GRIPPER_IDX < st.shape[0] and float(st[_GRIPPER_IDX]) >= float(
            self.cfg.open_seen_min
        ):
            self._saw_gripper_open = True

        # Retreat & reopen after a missed ACT pinch, then re-align.
        if self._retry_left > 0:
            return self._override_fuse_retry(out, st, n)

        # Clip confirmed held → 100% ACT place-in-bowl.
        if self._place_mode or self.grasp_held is True:
            return self._override_fuse_place(out, st, n)

        act_grip = float(out[_GRIPPER_IDX])
        warmup = max(0, int(self.cfg.warmup_hold_frames))
        approach_end = warmup + max(0, int(self.cfg.act_approach_frames))

        def _keep_open() -> None:
            if self.cfg.hold_gripper_open_until_aligned:
                out[_GRIPPER_IDX] = float(self.cfg.gripper_open)

        # After align release: pure ACT close (+ stall/miss detect if enabled).
        if self._align_released:
            if self._last_center_log != "act_close":
                print(
                    f"[depth-grasp] ACT close (depth hands off) "
                    f"| {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "act_close"
            if self.cfg.detect_grasp:
                return self._fuse_empty_open(out, st, act=out)
            return out

        # Timed ACT-only approach (home is already near, so don't gate only on mm).
        if self._frame <= approach_end:
            self.phase = "idle"
            _keep_open()
            if self._last_center_log != "act_approach":
                print(
                    f"[depth-grasp] ACT approach "
                    f"(frame {self._frame}/{approach_end}, depth only after) "
                    f"| {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "act_approach"
            return out

        # Far / no blob → keep ACT approach.
        if med is None or med > float(self.cfg.enter_mm):
            self.phase = "idle"
            self._align_ok_left = 0
            _keep_open()
            if self._last_center_log != "act_far":
                d = f"{med:.0f}mm" if med is not None else "none"
                print(
                    f"[depth-grasp] ACT approach (depth={d}, enter≤{self.cfg.enter_mm:.0f}) "
                    f"| {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "act_far"
            return out

        if self.phase != "grasping":
            self.phase = "grasping"
            self._capture_lateral_anchor(st)
            self._align_ok_left = 0
            print(
                f"[depth-grasp] depth align ON depth={med:.0f}mm "
                f"(jaws held open until centered) | {format_joint_angles(st)}",
                flush=True,
            )
            self._last_center_log = "align_on"

        if not self._lateral_anchor:
            self._capture_lateral_anchor(st)

        ox_bias = float(self.cfg.close_ox_bias)
        ox_err = 0.0
        if offset_xy is not None:
            ox_err = float(offset_xy[0]) - ox_bias
            centered = (
                abs(ox_err) <= float(self.cfg.close_ox_max)
                if float(self.cfg.close_ox_max) > 0.0
                else True
            )
        else:
            centered = float(self.cfg.close_ox_max) <= 0.0

        # Depth pan only while misaligned and under pan budget.
        # If the budget is spent, leave ACT's pan alone (do NOT freeze to measured).
        if offset_xy is not None and not centered and not self._pan_limited:
            self._apply_lateral(out, st, ox_err)
            if self.cfg.track_oy:
                self._apply_oy(out, st, offset_xy[1])
            if self._pan_limited and self._last_center_log != "pan_cap_align":
                print(
                    f"[depth-grasp] pan limit ±{self.cfg.center_pan_limit_deg:.0f}° "
                    f"— stop depth pan, ACT owns pan | {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "pan_cap_align"

        need = max(1, int(self.cfg.align_release_frames))
        if centered:
            self._align_ok_left += 1
            if self._align_ok_left >= need:
                self._align_released = True
                out[_GRIPPER_IDX] = act_grip  # ACT closes from here on
                ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
                print(
                    f"[depth-grasp] aligned ox={ox_s} depth={med:.0f}mm "
                    f"— ACT owns close | {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "aligned"
                return out
            _keep_open()
            if self._last_center_log != "settle_align":
                ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
                print(
                    f"[depth-grasp] center settle {self._align_ok_left}/{need} "
                    f"ox={ox_s} | {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "settle_align"
        else:
            self._align_ok_left = 0
            _keep_open()
            if self._last_center_log not in {"align_on", "wait_align", "pan_cap_align"}:
                ox_s = f"{offset_xy[0]:+.2f}" if offset_xy is not None else "none"
                print(
                    f"[depth-grasp] aligning ox={ox_s} "
                    f"(need |ox|≤{self.cfg.close_ox_max:.2f}) depth={med:.0f}mm "
                    f"| {format_joint_angles(st)}",
                    flush=True,
                )
                self._last_center_log = "wait_align"

        return out

    # ------------------------------------------------------------------ helpers

    def _hold_arm(
        self,
        out: np.ndarray,
        state: np.ndarray,
        *,
        keep: set[str] | tuple[str, ...] = (),
    ) -> None:
        """Pin every non-gripper joint (except ``keep``) to its measured position."""
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        for i, name in enumerate(JOINT_NAMES):
            if i >= out.shape[0] or i >= st.shape[0]:
                break
            if name == "gripper" or name in keep:
                continue
            out[i] = float(st[i])

    def _dampen_approach(self, out: np.ndarray, state: np.ndarray) -> None:
        """Shrink base arm deltas so ACT cannot race past the object before grasp."""
        scale = float(self.cfg.approach_dampen)
        if scale >= 0.999:
            return
        scale = float(np.clip(scale, 0.05, 1.0))
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        for i, name in enumerate(JOINT_NAMES):  # arm joints only; leave gripper
            if i >= out.shape[0] or i >= st.shape[0]:
                break
            if name == "gripper":
                continue
            out[i] = st[i] + scale * (out[i] - st[i])

    def _apply_vertical(self, out: np.ndarray, state: np.ndarray, error_mm: float) -> None:
        """Servo vertical joints toward the (possibly pushed) depth target."""
        for name in self.cfg.vertical_joints:
            if name not in JOINT_NAMES:
                continue
            i = JOINT_NAMES.index(name)
            sign = float(self.cfg.joint_signs.get(name, 1.0))
            delta = sign * self.cfg.gain_deg_per_mm * float(error_mm)
            delta = float(np.clip(delta, -self.cfg.max_delta_deg, self.cfg.max_delta_deg))
            out[i] = float(state[i]) + delta

    def _capture_lateral_anchor(self, state: np.ndarray) -> None:
        """Remember pan (etc.) at grasp enter so centering cannot wind up forever."""
        st = np.asarray(state, dtype=np.float32).reshape(-1)
        self._lateral_anchor = {}
        self._pan_limited = False
        for name in self.cfg.lateral_joints:
            if name not in JOINT_NAMES:
                continue
            i = JOINT_NAMES.index(name)
            if i < st.shape[0]:
                self._lateral_anchor[name] = float(st[i])

    def _apply_lateral(self, out: np.ndarray, state: np.ndarray, offset_x: float) -> None:
        """Steer so the nearest blob moves toward image center (offset_x → 0)."""
        step_cap = float(self.cfg.max_lateral_delta_deg)
        if step_cap <= 0.0:
            step_cap = float(self.cfg.max_delta_deg)
        pan_limit = float(self.cfg.center_pan_limit_deg)
        for name in self.cfg.lateral_joints:
            if name not in JOINT_NAMES:
                continue
            i = JOINT_NAMES.index(name)
            sign = float(self.cfg.lateral_signs.get(name, 1.0))
            # Object right of center (offset_x > 0) → signed pan toward it.
            delta = sign * self.cfg.gain_deg_per_norm * float(offset_x)
            delta = float(np.clip(delta, -step_cap, step_cap))
            cmd = float(state[i]) + delta
            anchor = self._lateral_anchor.get(name)
            if anchor is not None and pan_limit > 0.0:
                lo, hi = anchor - pan_limit, anchor + pan_limit
                if cmd < lo or cmd > hi:
                    self._pan_limited = True
                cmd = float(np.clip(cmd, lo, hi))
            out[i] = cmd

    def _apply_oy(self, out: np.ndarray, state: np.ndarray, offset_y: float) -> None:
        """Steer so the blob moves toward vertical mid-frame (offset_y → 0)."""
        for name in self.cfg.oy_joints:
            if name not in JOINT_NAMES:
                continue
            i = JOINT_NAMES.index(name)
            sign = float(self.cfg.oy_signs.get(name, 1.0))
            delta = sign * self.cfg.gain_oy_deg_per_norm * float(offset_y)
            delta = float(np.clip(delta, -self.cfg.max_delta_deg, self.cfg.max_delta_deg))
            out[i] = float(state[i]) + delta

    def _snap_gripper(self, action: np.ndarray, *, closed: bool) -> np.ndarray:
        """Binary jaws only: fully shut or fully open (joint degrees, not normalized)."""
        action[_GRIPPER_IDX] = (
            float(self.cfg.gripper_closed) if closed else float(self.cfg.gripper_open)
        )
        return action

    def _reopen(self, action: np.ndarray, state: np.ndarray) -> np.ndarray:
        """After a miss: open jaws and retreat so the next attempt is not the same pose."""
        self._hold_arm(action, state)
        retreat = float(self.cfg.reopen_retreat_deg)
        if retreat > 0.0:
            # Opposite of the "too far → move closer" sign: back the fingertips off.
            for name in self.cfg.vertical_joints:
                if name not in JOINT_NAMES:
                    continue
                i = JOINT_NAMES.index(name)
                sign = float(self.cfg.joint_signs.get(name, 1.0))
                delta = float(np.clip(-sign * retreat, -self.cfg.max_delta_deg, self.cfg.max_delta_deg))
                action[i] = float(state[i]) + delta
        self._snap_gripper(action, closed=False)
        self._reopen_left -= 1
        if self._reopen_left <= 0:
            self._settle_left = 0
            self._last_center_log = ""
            self.phase = "grasping"
            print(
                f"[depth-grasp] reopen done — re-approach "
                f"| {format_joint_angles(state)}",
                flush=True,
            )
        return action

    def _force_close(self, action: np.ndarray, state: np.ndarray) -> np.ndarray:
        # Freeze the arm while the jaws close so ACT chunk targets can't drag the
        # gripper off the object (or knock it away) during the pinch.
        self._hold_arm(action, state)
        action = self._snap_gripper(action, closed=True)
        self._close_left -= 1
        if self._close_left > 0:
            return action

        if not self.cfg.detect_grasp:
            # No detection → assume held, otherwise "done" would snap the jaws open.
            self.grasp_held = True
            self.phase = "done"
            return action

        measured = float(np.asarray(state, dtype=np.float32)[_GRIPPER_IDX])
        residual = abs(measured - float(self.cfg.gripper_closed))
        self.last_gripper_residual = residual
        held_stall = gripper_stall_held(
            measured, self.cfg.gripper_closed, stall_gap=self.cfg.stall_gap
        )
        # Thin objects (keys) often close almost fully — residual stays small.
        # Optional depth confirm: object still near target_mm after close ⇒ held.
        held_depth = False
        d = self.last_depth_mm
        if self.cfg.depth_confirm and d is not None:
            held_depth = abs(d - self.cfg.target_mm) <= self.cfg.depth_confirm_tol_mm
        held = (held_stall or held_depth) if self.cfg.depth_confirm else held_stall
        self.grasp_held = held
        if held:
            why = []
            if held_stall:
                why.append(f"stall residual={residual:.2f}>={self.cfg.stall_gap}")
            if held_depth:
                why.append(f"depth={d:.0f}mm~{self.cfg.target_mm:.0f}")
            print(
                f"[depth-grasp] HELD ({', '.join(why)}) | {format_joint_angles(state)}",
                flush=True,
            )
            self.phase = "done"
            return action

        depth_msg = f" depth={d:.0f}mm" if d is not None else ""
        print(
            f"[depth-grasp] MISS residual={residual:.2f} "
            f"(stall>={self.cfg.stall_gap}){depth_msg} | {format_joint_angles(state)}",
            flush=True,
        )
        if self._retries_left > 0:
            self._retries_left -= 1
            self.grasp_held = None
            self._reopen_left = max(1, int(self.cfg.reopen_frames))
            self.phase = "reopening"
            print(
                f"[depth-grasp] retry ({self._retries_left} left) — reopening jaws "
                f"for {self._reopen_left} frames",
                flush=True,
            )
            return self._snap_gripper(action, closed=False)

        self.phase = "done"
        return self._snap_gripper(action, closed=False)
