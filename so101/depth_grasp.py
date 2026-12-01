"""RealSense D405 depth-assisted grasp controller with pre-grasp standoff
and smooth sigmoid authority blending.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


@dataclass
class HybridGraspConfig:
    camera_key: str = "wrist"
    min_valid_m: float = 0.07
    max_valid_m: float = 0.50
    roi_norm: tuple[float, float, float, float] = (0.35, 0.70, 0.35, 0.65)
    depth_percentile: float = 20.0
    min_valid_pixels: int = 40

    standoff_min_m: float = 0.10
    standoff_max_m: float = 0.14
    engage_dist_m: float = 0.13
    blind_zone_m: float = 0.05

    sigmoid_slope: float = 60.0
    alpha_ema: float = 0.35
    disengage_dist_m: float = 0.20

    shoulder_lift_idx: int = 1
    elbow_flex_idx: int = 2
    wrist_flex_idx: int = 3
    gripper_idx: int = 5

    descent_gain_lift: float = 0.012
    descent_gain_elbow: float = -0.010
    descent_gain_wrist: float = 0.004
    max_joint_delta_rad: float = 0.03

    close_dist_m: float = 0.078
    close_hold_steps: int = 15
    gripper_open_value: float = 1.0
    gripper_closed_value: float = 0.0


def load_hybrid_grasp_config(path: str | Path) -> HybridGraspConfig:
    """Load ``config/hybrid_grasp.yaml`` into a ``HybridGraspConfig``."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    d = raw.get("depth", {})
    s = raw.get("standoff", {})
    b = raw.get("blending", {})
    g = raw.get("grasp_controller", {})

    roi = d.get("roi_norm", [0.35, 0.70, 0.35, 0.65])
    return HybridGraspConfig(
        camera_key=str(d.get("camera_key", "wrist")),
        min_valid_m=float(d.get("min_valid_m", 0.07)),
        max_valid_m=float(d.get("max_valid_m", 0.50)),
        roi_norm=(float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3])),
        depth_percentile=float(d.get("depth_percentile", 20.0)),
        min_valid_pixels=int(d.get("min_valid_pixels", 40)),
        standoff_min_m=float(s.get("min_m", 0.10)),
        standoff_max_m=float(s.get("max_m", 0.14)),
        engage_dist_m=float(s.get("engage_dist_m", 0.13)),
        blind_zone_m=float(s.get("blind_zone_m", 0.05)),
        sigmoid_slope=float(b.get("sigmoid_slope", 60.0)),
        alpha_ema=float(b.get("alpha_ema", 0.35)),
        disengage_dist_m=float(b.get("disengage_dist_m", 0.20)),
        shoulder_lift_idx=int(g.get("shoulder_lift_idx", 1)),
        elbow_flex_idx=int(g.get("elbow_flex_idx", 2)),
        wrist_flex_idx=int(g.get("wrist_flex_idx", 3)),
        gripper_idx=int(g.get("gripper_idx", 5)),
        descent_gain_lift=float(g.get("descent_gain_lift", 0.012)),
        descent_gain_elbow=float(g.get("descent_gain_elbow", -0.010)),
        descent_gain_wrist=float(g.get("descent_gain_wrist", 0.004)),
        max_joint_delta_rad=float(g.get("max_joint_delta_rad", 0.03)),
        close_dist_m=float(g.get("close_dist_m", 0.078)),
        close_hold_steps=int(g.get("close_hold_steps", 15)),
        gripper_open_value=float(g.get("gripper_open_value", 1.0)),
        gripper_closed_value=float(g.get("gripper_closed_value", 0.0)),
    )


def extract_target_depth_m(
    depth_u16: np.ndarray | None,
    cfg: HybridGraspConfig,
) -> tuple[float | None, int]:
    """Return robust target distance in meters from the wrist D405 ROI and valid pixel count."""
    if depth_u16 is None or depth_u16.size == 0:
        return None, 0

    h, w = depth_u16.shape[:2]
    y0 = max(0, min(h - 1, int(round(cfg.roi_norm[0] * h))))
    y1 = max(y0 + 1, min(h, int(round(cfg.roi_norm[1] * h))))
    x0 = max(0, min(w - 1, int(round(cfg.roi_norm[2] * w))))
    x1 = max(x0 + 1, min(w, int(round(cfg.roi_norm[3] * w))))

    roi_m = depth_u16[y0:y1, x0:x1].astype(np.float32) * 1e-3
    valid = roi_m[(roi_m >= cfg.min_valid_m) & (roi_m <= cfg.max_valid_m)]
    if valid.size < cfg.min_valid_pixels:
        return None, int(valid.size)

    return float(np.percentile(valid, cfg.depth_percentile)), int(valid.size)


def compute_sigmoid_alpha(
    wrist_depth_m: float,
    engage_dist_m: float = 0.13,
    slope: float = 60.0,
    blind_zone_m: float = 0.05,
) -> float:
    """Compute smooth sigmoid blend weight alpha(d) in [0, 1]."""
    if wrist_depth_m <= blind_zone_m:
        return 1.0
    z = float(np.clip(slope * (wrist_depth_m - engage_dist_m), -60.0, 60.0))
    return float(1.0 / (1.0 + np.exp(z)))


def blend_hybrid_action(
    policy_action: np.ndarray,
    depth_grasp_action: np.ndarray,
    wrist_depth_m: float,
    engage_dist_m: float = 0.13,
    slope: float = 60.0,
    blind_zone_m: float = 0.05,
) -> np.ndarray:
    """Smoothly transfer control from learned policy to D405 depth controller."""
    alpha = compute_sigmoid_alpha(
        wrist_depth_m=wrist_depth_m,
        engage_dist_m=engage_dist_m,
        slope=slope,
        blind_zone_m=blind_zone_m,
    )
    pol = np.asarray(policy_action, dtype=np.float32)
    dep = np.asarray(depth_grasp_action, dtype=np.float32)
    return (1.0 - alpha) * pol + alpha * dep


class DepthGraspController:
    """Stateful pre-grasp standoff + smooth sigmoid depth-descent controller."""

    def __init__(self, cfg: HybridGraspConfig) -> None:
        self.cfg = cfg
        self._engaged: bool = False
        self._closing: bool = False
        self._close_steps: int = 0
        self._alpha_smooth: float = 0.0
        self._last_valid_depth_m: float | None = None

    def reset(self) -> None:
        self._engaged = False
        self._closing = False
        self._close_steps = 0
        self._alpha_smooth = 0.0
        self._last_valid_depth_m = None

    def _analytic_grasp_action(
        self,
        state: np.ndarray,
        policy_action: np.ndarray,
        depth_m: float,
    ) -> np.ndarray:
        """Compute analytic depth-descent and jaw-closure joint targets."""
        cfg = self.cfg
        target = np.asarray(policy_action, dtype=np.float32).copy()
        cur = np.asarray(state, dtype=np.float32)

        # Hold XY/pan alignment from policy while driving smooth Z descent toward close_dist_m
        dist_err = max(0.0, depth_m - cfg.close_dist_m)
        scale = min(1.0, dist_err / max(cfg.standoff_max_m - cfg.close_dist_m, 1e-3))

        if not self._closing:
            d_lift = np.clip(cfg.descent_gain_lift * scale, -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad)
            d_elbow = np.clip(cfg.descent_gain_elbow * scale, -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad)
            d_wrist = np.clip(cfg.descent_gain_wrist * scale, -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad)

            target[cfg.shoulder_lift_idx] = cur[cfg.shoulder_lift_idx] + d_lift
            target[cfg.elbow_flex_idx] = cur[cfg.elbow_flex_idx] + d_elbow
            target[cfg.wrist_flex_idx] = cur[cfg.wrist_flex_idx] + d_wrist
            target[cfg.gripper_idx] = cfg.gripper_open_value
        else:
            # Hold arm pose steady while jaws close firmly on the bag clip
            target[: cfg.gripper_idx] = cur[: cfg.gripper_idx]
            target[cfg.gripper_idx] = cfg.gripper_closed_value

        return target

    def step(
        self,
        policy_action: np.ndarray,
        state: np.ndarray,
        depth_u16: np.ndarray | None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Blend policy action with depth-assisted grasp control based on wrist D405 depth."""
        cfg = self.cfg
        pol = np.asarray(policy_action, dtype=np.float32)
        depth_m, valid_px = extract_target_depth_m(depth_u16, cfg)

        # 1. Update pre-grasp standoff engagement state
        if depth_m is not None:
            self._last_valid_depth_m = depth_m
            if not self._engaged and (cfg.standoff_min_m <= depth_m <= cfg.standoff_max_m):
                self._engaged = True
            elif self._engaged and not self._closing and depth_m > cfg.disengage_dist_m:
                self._engaged = False

            if self._engaged and depth_m <= cfg.close_dist_m:
                self._closing = True

        # 2. Determine raw blend weight alpha(d)
        if not self._engaged:
            raw_alpha = 0.0
            eff_depth_m = depth_m if depth_m is not None else cfg.max_valid_m
            phase = "policy_approach"
        elif self._closing:
            self._close_steps += 1
            raw_alpha = 1.0
            eff_depth_m = depth_m if depth_m is not None else cfg.blind_zone_m
            phase = "depth_close"
            # Release back to learned policy for lift/transport after firm jaw closure
            if self._close_steps >= cfg.close_hold_steps:
                self._engaged = False
                self._closing = False
                self._close_steps = 0
                raw_alpha = 0.0
                phase = "policy_lift"
        elif depth_m is None:
            # Already engaged inside standoff, now inside D405 <7cm blind zone -> latch depth controller
            if self._last_valid_depth_m is not None and self._last_valid_depth_m <= cfg.standoff_max_m:
                self._closing = True
                raw_alpha = 1.0
                eff_depth_m = cfg.blind_zone_m
                phase = "blind_zone_close"
            else:
                raw_alpha = 0.0
                eff_depth_m = cfg.max_valid_m
                phase = "policy_approach"
        else:
            eff_depth_m = depth_m
            raw_alpha = compute_sigmoid_alpha(
                wrist_depth_m=eff_depth_m,
                engage_dist_m=cfg.engage_dist_m,
                slope=cfg.sigmoid_slope,
                blind_zone_m=cfg.blind_zone_m,
            )
            phase = "standoff_blend"

        # 3. Smooth alpha via EMA to prevent handover jerk from depth noise
        ema = float(np.clip(cfg.alpha_ema, 0.05, 1.0))
        self._alpha_smooth = ema * raw_alpha + (1.0 - ema) * self._alpha_smooth
        alpha = float(np.clip(self._alpha_smooth, 0.0, 1.0))

        # 4. Blend actions
        if alpha <= 1e-4:
            blended = pol
        else:
            depth_act = self._analytic_grasp_action(state=state, policy_action=pol, depth_m=eff_depth_m)
            blended = (1.0 - alpha) * pol + alpha * depth_act

        info = {
            "phase": phase,
            "engaged": self._engaged,
            "closing": self._closing,
            "wrist_depth_m": depth_m,
            "valid_pixels": valid_px,
            "raw_alpha": round(raw_alpha, 4),
            "alpha": round(alpha, 4),
        }
        return blended.astype(np.float32), info
