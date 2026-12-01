"""Hybrid policy wrapper combining an ACT/SmolVLA base policy with DepthGraspController."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from so101.depth_grasp import (
    DepthGraspController,
    HybridGraspConfig,
    load_hybrid_grasp_config,
)


class HybridDepthPolicy:
    """Wraps any learned policy (ACT or SmolVLA) with D405 pre-grasp standoff & sigmoid blending."""

    def __init__(
        self,
        base_policy: Any,
        grasp_cfg: HybridGraspConfig | str | Path,
    ) -> None:
        self.base_policy = base_policy
        self.cfg = (
            grasp_cfg
            if isinstance(grasp_cfg, HybridGraspConfig)
            else load_hybrid_grasp_config(grasp_cfg)
        )
        self.controller = DepthGraspController(self.cfg)
        self.last_info: dict[str, Any] = {}

    def reset(self) -> None:
        if hasattr(self.base_policy, "reset"):
            self.base_policy.reset()
        self.controller.reset()
        self.last_info = {}

    def select_action(
        self,
        state: np.ndarray,
        images: dict[str, np.ndarray],
        depths: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Query base policy and smoothly blend with D405 depth-assisted grasp control."""
        policy_action = self.base_policy.select_action(state=state, images=images)
        depth_u16 = None
        if depths is not None:
            depth_u16 = depths.get(self.cfg.camera_key)

        blended_action, info = self.controller.step(
            policy_action=policy_action,
            state=state,
            depth_u16=depth_u16,
        )
        self.last_info = info
        return blended_action
