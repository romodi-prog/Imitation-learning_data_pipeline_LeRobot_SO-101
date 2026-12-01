"""Explicit-state policy runtime (gdm_robotics pattern) with empty-jaw slip detection
and strict raw vs. annotated frame separation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from so101.depth_grasp import (
    HybridGraspConfig,
    compute_sigmoid_alpha,
    extract_target_depth_m,
)


@dataclass(frozen=True)
class ObservationBundle:
    """Strictly separates pristine model frames from any UI/dashboard overlays."""

    state: np.ndarray  # (6,) float32 joint positions
    raw_images: dict[str, np.ndarray]  # Untouched RGB uint8 frames for policy/VLM
    depths_u16: dict[str, np.ndarray]  # uint16 mm depth maps
    ts_ms: float


@dataclass(frozen=True)
class HybridPolicyState:
    """Immutable policy state passed explicitly through step(obs, policy_state)."""

    step_count: int = 0
    engaged: bool = False
    closing: bool = False
    close_steps: int = 0
    alpha_smooth: float = 0.0
    last_valid_depth_m: float | None = None
    grasp_retries: int = 0
    slip_detected: bool = False
    phase: str = "policy_approach"


class ExplicitHybridPolicy:
    """Functional, explicit-state wrapper around ACT/SmolVLA + D405 depth grasp + slip check."""

    def __init__(
        self,
        base_policy: Any,
        grasp_cfg: HybridGraspConfig,
        empty_closed_gripper_rad: float = 0.02,
        slip_margin_rad: float = 0.015,
        max_grasp_retries: int = 2,
    ) -> None:
        self.base_policy = base_policy
        self.cfg = grasp_cfg
        self.empty_closed_gripper_rad = empty_closed_gripper_rad
        self.slip_margin_rad = slip_margin_rad
        self.max_grasp_retries = max_grasp_retries

    def initial_state(self) -> HybridPolicyState:
        if hasattr(self.base_policy, "reset"):
            self.base_policy.reset()
        return HybridPolicyState()

    def _analytic_grasp_action(
        self,
        cur_state: np.ndarray,
        policy_action: np.ndarray,
        depth_m: float,
        closing: bool,
    ) -> np.ndarray:
        cfg = self.cfg
        target = policy_action.copy()
        dist_err = max(0.0, depth_m - cfg.close_dist_m)
        scale = min(1.0, dist_err / max(cfg.standoff_max_m - cfg.close_dist_m, 1e-3))

        if not closing:
            d_lift = np.clip(cfg.descent_gain_lift * scale, -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad)
            d_elbow = np.clip(cfg.descent_gain_elbow * scale, -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad)
            d_wrist = np.clip(cfg.descent_gain_wrist * scale, -cfg.max_joint_delta_rad, cfg.max_joint_delta_rad)
            target[cfg.shoulder_lift_idx] = cur_state[cfg.shoulder_lift_idx] + d_lift
            target[cfg.elbow_flex_idx] = cur_state[cfg.elbow_flex_idx] + d_elbow
            target[cfg.wrist_flex_idx] = cur_state[cfg.wrist_flex_idx] + d_wrist
            target[cfg.gripper_idx] = cfg.gripper_open_value
        else:
            target[: cfg.gripper_idx] = cur_state[: cfg.gripper_idx]
            target[cfg.gripper_idx] = cfg.gripper_closed_value
        return target

    def step(
        self,
        obs: ObservationBundle,
        pstate: HybridPolicyState,
    ) -> tuple[np.ndarray, HybridPolicyState]:
        """Pure-state transition: (obs, policy_state) -> (action, next_policy_state)."""
        cfg = self.cfg
        pol_action = np.asarray(
            self.base_policy.select_action(state=obs.state, images=obs.raw_images),
            dtype=np.float32,
        )
        depth_u16 = obs.depths_u16.get(cfg.camera_key)
        depth_m, _ = extract_target_depth_m(depth_u16, cfg)

        engaged = pstate.engaged
        closing = pstate.closing
        close_steps = pstate.close_steps
        last_valid = depth_m if depth_m is not None else pstate.last_valid_depth_m
        grasp_retries = pstate.grasp_retries
        slip_detected = False

        if depth_m is not None:
            if not engaged and (cfg.standoff_min_m <= depth_m <= cfg.standoff_max_m):
                engaged = True
            elif engaged and not closing and depth_m > cfg.disengage_dist_m:
                engaged = False
            if engaged and depth_m <= cfg.close_dist_m:
                closing = True

        if not engaged:
            raw_alpha = 0.0
            eff_depth_m = depth_m if depth_m is not None else cfg.max_valid_m
            phase = "policy_approach"
        elif closing:
            close_steps += 1
            raw_alpha = 1.0
            eff_depth_m = depth_m if depth_m is not None else cfg.blind_zone_m
            phase = "depth_close"

            if close_steps >= cfg.close_hold_steps:
                # Empty-jaw slip check: did the gripper close all the way onto nothing?
                measured_grip = float(obs.state[cfg.gripper_idx])
                closed_on_air = measured_grip <= (self.empty_closed_gripper_rad + self.slip_margin_rad)
                if closed_on_air and grasp_retries < self.max_grasp_retries:
                    slip_detected = True
                    grasp_retries += 1
                    engaged = False
                    closing = False
                    close_steps = 0
                    raw_alpha = 0.0
                    phase = "slip_retry_open"
                    pol_action[cfg.gripper_idx] = cfg.gripper_open_value
                else:
                    engaged = False
                    closing = False
                    close_steps = 0
                    raw_alpha = 0.0
                    phase = "policy_lift"
        elif depth_m is None and last_valid is not None and last_valid <= cfg.standoff_max_m:
            closing = True
            raw_alpha = 1.0
            eff_depth_m = cfg.blind_zone_m
            phase = "blind_zone_close"
        else:
            eff_depth_m = depth_m if depth_m is not None else cfg.max_valid_m
            raw_alpha = compute_sigmoid_alpha(
                wrist_depth_m=eff_depth_m,
                engage_dist_m=cfg.engage_dist_m,
                slope=cfg.sigmoid_slope,
                blind_zone_m=cfg.blind_zone_m,
            )
            phase = "standoff_blend"

        ema = float(np.clip(cfg.alpha_ema, 0.05, 1.0))
        alpha_smooth = float(np.clip(ema * raw_alpha + (1.0 - ema) * pstate.alpha_smooth, 0.0, 1.0))

        if alpha_smooth <= 1e-4:
            out_action = pol_action
        else:
            depth_act = self._analytic_grasp_action(obs.state, pol_action, eff_depth_m, closing)
            out_action = (1.0 - alpha_smooth) * pol_action + alpha_smooth * depth_act

        next_state = replace(
            pstate,
            step_count=pstate.step_count + 1,
            engaged=engaged,
            closing=closing,
            close_steps=close_steps,
            alpha_smooth=alpha_smooth,
            last_valid_depth_m=last_valid,
            grasp_retries=grasp_retries,
            slip_detected=slip_detected,
            phase=phase,
        )
        return out_action.astype(np.float32), next_state


def render_dashboard_overlay(raw_rgb: np.ndarray, pstate: HybridPolicyState) -> np.ndarray:
    """Copy raw frame and draw HUD telemetry so overlays NEVER mutate model inputs."""
    vis = raw_rgb.copy()
    text = f"phase={pstate.phase} alpha={pstate.alpha_smooth:.2f} retries={pstate.grasp_retries}"
    cv2.putText(vis, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return vis
