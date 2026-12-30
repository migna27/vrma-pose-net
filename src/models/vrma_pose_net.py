"""Hybrid Transformer neural network for Image/Video landmarks -> VRMA 1.0 pose, hands, expression & gaze."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.vrm_skeleton import forward_kinematics_vrm


class VRMAPoseNet(nn.Module):
    """Temporal/Single-Frame Transformer mapping 2D/3D landmarks + camera metadata to VRMA 1.0."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_vrm_bones: int = 55,
        num_expressions: int = 52,
        gaze_dim: int = 3,
        max_seq_len: int = 128,
    ) -> None:
        super().__init__()
        self.num_vrm_bones = num_vrm_bones
        self.max_seq_len = max_seq_len

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, max_seq_len, hidden_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Multi-task prediction heads
        rot_out = nn.Linear(hidden_dim, num_vrm_bones * 6)
        # Initialize around 6D identity [1,0,0, 0,1,0] to avoid degenerate gradients early on
        with torch.no_grad():
            rot_out.weight.mul_(0.01)
            identity_6d = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=rot_out.bias.dtype)
            rot_out.bias.copy_(identity_6d.repeat(num_vrm_bones))

        self.rot6d_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            rot_out,
        )
        self.root_trans_head = nn.Linear(hidden_dim, 3)
        self.cam_corr_head = nn.Linear(hidden_dim, 3)  # [pitch, yaw, roll] correction
        self.expr_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_expressions),
        )
        self.gaze_head = nn.Linear(hidden_dim, gaze_dim)
        with torch.no_grad():
            self.gaze_head.weight.mul_(0.05)
            self.gaze_head.bias.zero_()
            if gaze_dim >= 3:
                self.gaze_head.bias[2] = 1.0  # neutral forward +Z

    def _get_pos_emb(self, seq_len: int) -> torch.Tensor:
        if seq_len <= self.pos_emb.shape[1]:
            return self.pos_emb[:, :seq_len, :]
        # Dynamically interpolate positional embeddings for long video sequences
        pe = self.pos_emb.transpose(1, 2)  # (1, C, max_seq_len)
        pe_interp = F.interpolate(pe, size=seq_len, mode="linear", align_corners=False)
        return pe_interp.transpose(1, 2)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            features: Tensor of shape ``(B, T, input_dim)``.
        """
        batch_size, seq_len, _ = features.shape
        x = self.input_proj(features) + self._get_pos_emb(seq_len)
        h = self.encoder(x)

        rot6d = self.rot6d_head(h).view(batch_size, seq_len, self.num_vrm_bones, 6)
        root_trans = self.root_trans_head(h)
        cam_corr = self.cam_corr_head(h)
        expressions = torch.sigmoid(self.expr_head(h))
        gaze = F.normalize(self.gaze_head(h), dim=-1, eps=1e-8)

        return {
            "rot6d": rot6d,
            "root_trans": root_trans,
            "cam_corr": cam_corr,
            "expressions": expressions,
            "gaze": gaze,
        }


def compute_vrma_loss(
    preds: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    weights: Dict[str, float],
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Combined 6D rotation, full 55-bone FK 3D, camera, expression, gaze, and velocity loss."""
    loss_rot = F.smooth_l1_loss(preds["rot6d"], batch["target_rot6d"])

    pred_fk = forward_kinematics_vrm(preds["rot6d"])
    tgt_fk = forward_kinematics_vrm(batch["target_rot6d"])
    loss_fk = F.smooth_l1_loss(pred_fk, tgt_fk)

    loss_root = F.smooth_l1_loss(preds["root_trans"], batch["target_root_trans"])
    loss_cam = F.smooth_l1_loss(preds["cam_corr"], batch["target_cam_corr"])
    loss_expr = F.l1_loss(preds["expressions"], batch["target_expressions"])
    loss_gaze = (1.0 - (preds["gaze"] * batch["target_gaze"]).sum(dim=-1)).mean()

    if preds["rot6d"].shape[1] > 1:
        pred_vel = preds["rot6d"][:, 1:] - preds["rot6d"][:, :-1]
        tgt_vel = batch["target_rot6d"][:, 1:] - batch["target_rot6d"][:, :-1]
        loss_temp = F.smooth_l1_loss(pred_vel, tgt_vel)
    else:
        loss_temp = torch.tensor(0.0, device=preds["rot6d"].device)

    total = (
        weights.get("rotation_6d", 1.0) * loss_rot
        + weights.get("forward_kinematics_3d", 2.0) * loss_fk
        + weights.get("root_translation", 0.5) * loss_root
        + weights.get("camera_correction", 0.5) * loss_cam
        + weights.get("expressions", 0.8) * loss_expr
        + weights.get("gaze_direction", 0.6) * loss_gaze
        + weights.get("temporal_smoothness", 0.2) * loss_temp
    )

    metrics = {
        "total": float(total.item()),
        "rot6d": float(loss_rot.item()),
        "fk3d": float(loss_fk.item()),
        "expr": float(loss_expr.item()),
        "gaze": float(loss_gaze.item()),
        "temp": float(loss_temp.item()),
    }
    return total, metrics
