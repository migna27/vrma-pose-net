"""Hybrid Transformer neural network for Image/Video landmarks -> VRMA pose, hands, expression & gaze."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.rotation_utils import rotation_6d_to_matrix

# Simplified parent index table for the first 25 core VRM body bones (0..24)
# Used for differentiable Forward Kinematics (FK) loss so shoulder/hip errors don't drift hands/feet.
CORE_PARENT_IDX = [
    -1,  # 0 hips
    0,   # 1 spine
    1,   # 2 chest
    2,   # 3 upperChest
    3,   # 4 neck
    4,   # 5 head
    5,   # 6 leftEye
    5,   # 7 rightEye
    5,   # 8 jaw
    3,   # 9 leftShoulder
    9,   # 10 leftUpperArm
    10,  # 11 leftLowerArm
    11,  # 12 leftHand
    3,   # 13 rightShoulder
    13,  # 14 rightUpperArm
    14,  # 15 rightLowerArm
    15,  # 16 rightHand
    0,   # 17 leftUpperLeg
    17,  # 18 leftLowerLeg
    18,  # 19 leftFoot
    19,  # 20 leftToes
    0,   # 21 rightUpperLeg
    21,  # 22 rightLowerLeg
    22,  # 23 rightFoot
    23,  # 24 rightToes
]

# Approximate canonical bone offsets (meters, Y-up T-pose) for FK loss
CORE_REST_OFFSETS = [
    [0.0, 0.95, 0.0],    # 0 hips
    [0.0, 0.12, 0.0],    # 1 spine
    [0.0, 0.15, 0.0],    # 2 chest
    [0.0, 0.15, 0.0],    # 3 upperChest
    [0.0, 0.12, 0.0],    # 4 neck
    [0.0, 0.10, 0.0],    # 5 head
    [-0.03, 0.05, 0.08], # 6 leftEye
    [0.03, 0.05, 0.08],  # 7 rightEye
    [0.0, -0.04, 0.06],  # 8 jaw
    [-0.06, 0.10, 0.0],  # 9 leftShoulder
    [-0.12, 0.0, 0.0],   # 10 leftUpperArm
    [-0.26, 0.0, 0.0],   # 11 leftLowerArm
    [-0.24, 0.0, 0.0],   # 12 leftHand
    [0.06, 0.10, 0.0],   # 13 rightShoulder
    [0.12, 0.0, 0.0],    # 14 rightUpperArm
    [0.26, 0.0, 0.0],    # 15 rightLowerArm
    [0.24, 0.0, 0.0],    # 16 rightHand
    [-0.09, -0.05, 0.0], # 17 leftUpperLeg
    [0.0, -0.40, 0.0],   # 18 leftLowerLeg
    [0.0, -0.38, 0.0],   # 19 leftFoot
    [0.0, -0.06, 0.12],  # 20 leftToes
    [0.09, -0.05, 0.0],  # 21 rightUpperLeg
    [0.0, -0.40, 0.0],   # 22 rightLowerLeg
    [0.0, -0.38, 0.0],   # 23 rightFoot
    [0.0, -0.06, 0.12],  # 24 rightToes
]


def forward_kinematics_core(rot_6d: torch.Tensor) -> torch.Tensor:
    """Differentiable Forward Kinematics for the 25 core VRM body joints.

    Args:
        rot_6d: Tensor of shape (B, T, >=25, 6).
    Returns:
        Joint 3D positions of shape (B, T, 25, 3).
    """
    b, t = rot_6d.shape[:2]
    mats = rotation_6d_to_matrix(rot_6d[:, :, :25, :])  # (B, T, 25, 3, 3)
    offsets = torch.tensor(CORE_REST_OFFSETS, device=rot_6d.device, dtype=rot_6d.dtype)

    global_rots = []
    global_pos = []
    for j, parent in enumerate(CORE_PARENT_IDX):
        local_r = mats[:, :, j]  # (B, T, 3, 3)
        off = offsets[j].view(1, 1, 3, 1).expand(b, t, 3, 1)
        if parent == -1:
            global_rots.append(local_r)
            global_pos.append(off.squeeze(-1))
        else:
            p_rot = global_rots[parent]
            p_pos = global_pos[parent]
            g_rot = torch.matmul(p_rot, local_r)
            g_pos = p_pos + torch.matmul(p_rot, off).squeeze(-1)
            global_rots.append(g_rot)
            global_pos.append(g_pos)

    return torch.stack(global_pos, dim=2)


class VRMAPoseNet(nn.Module):
    """Temporal/Single-Frame Transformer mapping 2D/3D landmarks + camera metadata to VRMA."""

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
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Multi-task prediction heads
        self.rot6d_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_vrm_bones * 6),
        )
        self.root_trans_head = nn.Linear(hidden_dim, 3)
        self.cam_corr_head = nn.Linear(hidden_dim, 3)  # [pitch, yaw, roll] correction
        self.expr_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_expressions),
        )
        self.gaze_head = nn.Linear(hidden_dim, gaze_dim)

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            features: Tensor of shape (B, T, input_dim).
        """
        t = features.shape[1]
        x = self.input_proj(features) + self.pos_emb[:, :t, :]
        h = self.encoder(x)

        rot6d = self.rot6d_head(h).view(features.shape[0], t, self.num_vrm_bones, 6)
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
    """Combined rotation, Forward Kinematics 3D, camera, expression, gaze, and temporal loss."""
    loss_rot = F.smooth_l1_loss(preds["rot6d"], batch["target_rot6d"])

    pred_fk = forward_kinematics_core(preds["rot6d"])
    tgt_fk = forward_kinematics_core(batch["target_rot6d"])
    loss_fk = F.smooth_l1_loss(pred_fk, tgt_fk)

    loss_root = F.smooth_l1_loss(preds["root_trans"], batch["target_root_trans"])
    loss_cam = F.smooth_l1_loss(preds["cam_corr"], batch["target_cam_corr"])
    loss_expr = F.l1_loss(preds["expressions"], batch["target_expressions"])
    loss_gaze = (1.0 - (preds["gaze"] * batch["target_gaze"]).sum(dim=-1)).mean()

    if preds["rot6d"].shape[1] > 1:
        loss_temp = F.mse_loss(preds["rot6d"][:, 1:], preds["rot6d"][:, :-1])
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
    }
    return total, metrics
