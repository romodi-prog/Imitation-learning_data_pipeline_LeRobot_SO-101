"""Action Chunking with Transformers (ACT) policy for SO-101 with gripper weighting,
proprioception noise/dropout regularization, and closed-loop chunked execution.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


@dataclass
class ACTConfig:
    state_dim: int = 6
    action_dim: int = 6
    gripper_index: int = -1
    chunk_size: int = 50
    n_action_steps: int = 12
    temporal_ensemble_coeff: float | None = None
    camera_names: tuple[str, ...] = ("overhead", "wrist")
    hidden_dim: int = 256
    latent_dim: int = 32
    n_heads: int = 8
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    kl_weight: float = 10.0
    # Gripper precision & regularization hyperparameters
    gripper_loss_weight: float = 2.5
    gripper_snap_threshold: float = 0.20
    gripper_closed_value: float = 0.0
    gripper_open_value: float = 1.0
    proprio_noise_std: float = 0.01
    proprio_dropout_prob: float = 0.15


def build_sinusoidal_pos_embed(seq_len: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(seq_len, dtype=torch.float32, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32, device=device) * (-math.log(10000.0) / dim))
    pe = torch.zeros(seq_len, dim, dtype=torch.float32, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class VisionBackbone(nn.Module):
    """Lightweight ResNet-18 spatial feature extractor projecting to ``hidden_dim``."""

    def __init__(self, hidden_dim: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet18(weights=weights)
        self.stem = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4,
        )
        self.proj = nn.Conv2d(512, hidden_dim, kernel_size=1)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # img: (B, 3, H, W) in [0, 1] float32
        x = (img - self.mean) / self.std
        feat = self.proj(self.stem(x))  # (B, D, Hf, Wf)
        b, d, hf, wf = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)  # (B, Hf*Wf, D)
        pos = build_sinusoidal_pos_embed(hf * wf, d, feat.device)
        return tokens + pos


class ACTPolicy(nn.Module):
    """CVAE + Transformer Action Chunking policy tailored for SO-101."""

    def __init__(self, config: ACTConfig, pretrained_backbone: bool = True) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_dim

        self.backbones = nn.ModuleDict(
            {cam: VisionBackbone(d, pretrained=pretrained_backbone) for cam in config.camera_names}
        )
        self.cam_embed = nn.Parameter(torch.randn(len(config.camera_names), 1, d) * 0.02)

        # Proprioception input projection
        self.proprio_proj = nn.Sequential(
            nn.Linear(config.state_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )

        # CVAE posterior encoder (used only during training when ground-truth actions are present)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.action_proj = nn.Linear(config.action_dim, d)
        cvae_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.cvae_encoder = nn.TransformerEncoder(cvae_layer, num_layers=2)
        self.latent_out = nn.Linear(d, config.latent_dim * 2)
        self.latent_to_hidden = nn.Linear(config.latent_dim, d)

        # Multimodal fusion encoder (latent + proprio + multi-camera tokens)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=config.n_encoder_layers)

        # Action chunk query decoder
        self.query_embed = nn.Parameter(torch.randn(1, config.chunk_size, d) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=config.n_decoder_layers)
        self.action_head = nn.Linear(d, config.action_dim)

    def _corrupt_proprio(self, state: torch.Tensor) -> torch.Tensor:
        """Apply Gaussian noise and random proprioception dropout during training."""
        if not self.training:
            return state
        out = state
        if self.config.proprio_noise_std > 0.0:
            out = out + torch.randn_like(out) * self.config.proprio_noise_std
        if self.config.proprio_dropout_prob > 0.0:
            keep_mask = (
                torch.rand((out.shape[0], 1), device=out.device) >= self.config.proprio_dropout_prob
            ).to(out.dtype)
            out = out * keep_mask
        return out

    def _encode_latent(
        self,
        state: torch.Tensor,
        actions: torch.Tensor | None,
        action_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b = state.shape[0]
        device = state.device
        if actions is None:
            mu = torch.zeros(b, self.config.latent_dim, device=device)
            logvar = torch.zeros(b, self.config.latent_dim, device=device)
            return mu, mu, logvar

        cls_tok = self.cls_token.expand(b, -1, -1)
        state_tok = self.proprio_proj(state).unsqueeze(1)
        act_tok = self.action_proj(actions) + build_sinusoidal_pos_embed(
            actions.shape[1], self.config.hidden_dim, device
        )
        seq = torch.cat([cls_tok, state_tok, act_tok], dim=1)

        src_key_padding_mask = None
        if action_pad_mask is not None:
            prefix_mask = torch.zeros((b, 2), dtype=torch.bool, device=device)
            src_key_padding_mask = torch.cat([prefix_mask, action_pad_mask.bool()], dim=1)

        enc = self.cvae_encoder(seq, src_key_padding_mask=src_key_padding_mask)
        stats = self.latent_out(enc[:, 0])
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -10.0, 4.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar

    def forward(
        self,
        state: torch.Tensor,
        images: dict[str, torch.Tensor],
        actions: torch.Tensor | None = None,
        action_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict action chunk ``(B, chunk_size, action_dim)`` and CVAE ``(mu, logvar)``."""
        b = state.shape[0]
        z, mu, logvar = self._encode_latent(state, actions, action_pad_mask)
        z_tok = self.latent_to_hidden(z).unsqueeze(1)

        noisy_state = self._corrupt_proprio(state)
        proprio_tok = self.proprio_proj(noisy_state).unsqueeze(1)

        cam_tokens: list[torch.Tensor] = []
        for idx, cam in enumerate(self.config.camera_names):
            if cam not in images:
                raise KeyError(f"Missing required camera input {cam!r}; got {sorted(images.keys())}")
            tok = self.backbones[cam](images[cam]) + self.cam_embed[idx : idx + 1]
            cam_tokens.append(tok)

        memory_in = torch.cat([z_tok, proprio_tok, *cam_tokens], dim=1)
        memory = self.encoder(memory_in)

        queries = self.query_embed.expand(b, -1, -1) + build_sinusoidal_pos_embed(
            self.config.chunk_size, self.config.hidden_dim, state.device
        )
        decoded = self.decoder(tgt=queries, memory=memory)
        pred_actions = self.action_head(decoded)
        return pred_actions, mu, logvar

    def compute_loss(
        self,
        state: torch.Tensor,
        images: dict[str, torch.Tensor],
        target_actions: torch.Tensor,
        action_pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute weighted L1 reconstruction loss (upweighting gripper) + KL divergence."""
        pred_actions, mu, logvar = self.forward(
            state=state,
            images=images,
            actions=target_actions,
            action_pad_mask=action_pad_mask,
        )

        # Per-joint loss weighting: emphasize gripper joint closure accuracy
        joint_weights = torch.ones(
            self.config.action_dim, dtype=pred_actions.dtype, device=pred_actions.device
        )
        joint_weights[self.config.gripper_index] = self.config.gripper_loss_weight

        l1_per_elem = F.l1_loss(pred_actions, target_actions, reduction="none") * joint_weights.view(
            1, 1, -1
        )
        if action_pad_mask is not None:
            valid = (~action_pad_mask.bool()).unsqueeze(-1).to(l1_per_elem.dtype)
            l1_loss = (l1_per_elem * valid).sum() / (valid.sum() * self.config.action_dim).clamp_min(1.0)
        else:
            l1_loss = l1_per_elem.mean()

        kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
        total_loss = l1_loss + self.config.kl_weight * kl_loss
        return {
            "loss": total_loss,
            "l1_loss": l1_loss.detach(),
            "kl_loss": kl_loss.detach(),
        }

    def snap_gripper(self, action: np.ndarray) -> np.ndarray:
        """Apply binary closing hysteresis snap when predicted gripper drops below threshold."""
        out = np.asarray(action, dtype=np.float32).copy()
        thresh = self.config.gripper_snap_threshold
        if thresh > 0.0:
            g_idx = self.config.gripper_index
            open_span = max(self.config.gripper_open_value - self.config.gripper_closed_value, 1e-6)
            open_frac = (out[..., g_idx] - self.config.gripper_closed_value) / open_span
            out[..., g_idx] = np.where(
                open_frac < thresh,
                self.config.gripper_closed_value,
                out[..., g_idx],
            )
        return out


class ACTClosedLoopRunner:
    """Closed-loop inference wrapper separating ``chunk_size`` from ``n_action_steps``.

    Supports two closed-loop execution modes:
    1. Receding-horizon chunk execution (default): queries the policy every
       ``n_action_steps`` (e.g., 10-15 steps out of a 50-step chunk).
    2. Temporal ensembling (when ``temporal_ensemble_coeff`` is set, e.g. 0.01):
       queries every step and computes exponentially weighted average across overlapping
       predicted chunks.
    """

    def __init__(self, policy: ACTPolicy, device: torch.device | str = "cpu") -> None:
        self.policy = policy.to(device).eval()
        self.device = torch.device(device)
        self.cfg = policy.config
        self._action_queue: deque[np.ndarray] = deque()
        self._ensemble_history: deque[np.ndarray] = deque(maxlen=self.cfg.chunk_size)

    def reset(self) -> None:
        self._action_queue.clear()
        self._ensemble_history.clear()

    @torch.no_grad()
    def select_action(self, state: np.ndarray, images: dict[str, np.ndarray]) -> np.ndarray:
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        img_t: dict[str, torch.Tensor] = {}
        for cam in self.cfg.camera_names:
            arr = images[cam]
            if arr.dtype == np.uint8:
                ten = torch.from_numpy(arr).to(self.device, dtype=torch.float32) / 255.0
            else:
                ten = torch.as_tensor(arr, dtype=torch.float32, device=self.device)
            if ten.ndim == 3 and ten.shape[-1] == 3:
                ten = ten.permute(2, 0, 1)
            img_t[cam] = ten.unsqueeze(0)

        if self.cfg.temporal_ensemble_coeff is not None:
            pred_chunk, _, _ = self.policy(state_t, img_t, actions=None)
            chunk_np = pred_chunk[0].cpu().numpy()  # (chunk_size, action_dim)
            self._ensemble_history.append(chunk_np)

            # Collect predictions for the current timestep from all active overlapping chunks
            candidates: list[np.ndarray] = []
            for age, hist_chunk in enumerate(reversed(self._ensemble_history)):
                if age < hist_chunk.shape[0]:
                    candidates.append(hist_chunk[age])
            stacked = np.stack(candidates, axis=0)  # (K, action_dim)
            weights = np.exp(-self.cfg.temporal_ensemble_coeff * np.arange(len(candidates)))
            weights /= weights.sum()
            blended = (stacked * weights[:, None]).sum(axis=0)
            return self.policy.snap_gripper(blended)

        # Receding-horizon execution: execute only n_action_steps before re-querying
        if not self._action_queue:
            pred_chunk, _, _ = self.policy(state_t, img_t, actions=None)
            chunk_np = pred_chunk[0].cpu().numpy()
            exec_steps = max(1, min(self.cfg.n_action_steps, chunk_np.shape[0]))
            for step_idx in range(exec_steps):
                self._action_queue.append(chunk_np[step_idx])

        next_action = self._action_queue.popleft()
        return self.policy.snap_gripper(next_action)
