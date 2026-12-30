"""Canonical VRM 1.0 humanoid skeleton, ARKit-52 mapping, and differentiable FK (55 bones)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from src.utils.rotation_utils import rotation_6d_to_matrix

# 55 VRM 1.0 Humanoid bones (canonical order matching VRM 1.0 / vrma-studio)
VRM_HUMANOID_BONES: List[str] = [
    "hips", "spine", "chest", "upperChest", "neck", "head",
    "leftEye", "rightEye", "jaw",
    "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
    "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes",
    "leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal",
    "leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal",
    "leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal",
    "leftRingProximal", "leftRingIntermediate", "leftRingDistal",
    "leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal",
    "rightThumbMetacarpal", "rightThumbProximal", "rightThumbDistal",
    "rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal",
    "rightMiddleProximal", "rightMiddleIntermediate", "rightMiddleDistal",
    "rightRingProximal", "rightRingIntermediate", "rightRingDistal",
    "rightLittleProximal", "rightLittleIntermediate", "rightLittleDistal",
]

VRM_BONE_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(VRM_HUMANOID_BONES)}

# Per VRMC_vrm_animation 1.0 spec, eyes are exported via `lookAt`, not `humanoid.humanBones`.
VRMA_EXCLUDED_HUMANOID_BONES: frozenset[str] = frozenset({"leftEye", "rightEye"})

# Parent index for all 55 bones (-1 for root hips)
VRM_PARENT_IDX: List[int] = [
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
    # Left hand fingers (parent: leftHand = 12)
    12,  # 25 leftThumbMetacarpal
    25,  # 26 leftThumbProximal
    26,  # 27 leftThumbDistal
    12,  # 28 leftIndexProximal
    28,  # 29 leftIndexIntermediate
    29,  # 30 leftIndexDistal
    12,  # 31 leftMiddleProximal
    31,  # 32 leftMiddleIntermediate
    32,  # 33 leftMiddleDistal
    12,  # 34 leftRingProximal
    34,  # 35 leftRingIntermediate
    35,  # 36 leftRingDistal
    12,  # 37 leftLittleProximal
    37,  # 38 leftLittleIntermediate
    38,  # 39 leftLittleDistal
    # Right hand fingers (parent: rightHand = 16)
    16,  # 40 rightThumbMetacarpal
    40,  # 41 rightThumbProximal
    41,  # 42 rightThumbDistal
    16,  # 43 rightIndexProximal
    43,  # 44 rightIndexIntermediate
    44,  # 45 rightIndexDistal
    16,  # 46 rightMiddleProximal
    46,  # 47 rightMiddleIntermediate
    47,  # 48 rightMiddleDistal
    16,  # 49 rightRingProximal
    49,  # 50 rightRingIntermediate
    50,  # 51 rightRingDistal
    16,  # 52 rightLittleProximal
    52,  # 53 rightLittleIntermediate
    53,  # 54 rightLittleDistal
]

# Canonical bone offsets in meters (VRM 1.0 glTF right-handed Y-up, +Z forward, +X left, -X right)
# Matches migna27/vrma-studio humanoidSchema.ts conventions.
VRM_REST_OFFSETS: List[List[float]] = [
    [0.0, 0.92, 0.0],       # 0 hips
    [0.0, 0.12, 0.0],       # 1 spine
    [0.0, 0.15, 0.0],       # 2 chest
    [0.0, 0.15, 0.0],       # 3 upperChest
    [0.0, 0.12, 0.0],       # 4 neck
    [0.0, 0.10, 0.0],       # 5 head
    [0.03, 0.05, 0.08],     # 6 leftEye (+X)
    [-0.03, 0.05, 0.08],    # 7 rightEye (-X)
    [0.0, -0.04, 0.06],     # 8 jaw
    [0.055, 0.07, 0.0],     # 9 leftShoulder (+X)
    [0.11, 0.0, 0.0],       # 10 leftUpperArm
    [0.25, 0.0, 0.0],       # 11 leftLowerArm
    [0.23, 0.0, 0.0],       # 12 leftHand
    [-0.055, 0.07, 0.0],    # 13 rightShoulder (-X)
    [-0.11, 0.0, 0.0],      # 14 rightUpperArm
    [-0.25, 0.0, 0.0],      # 15 rightLowerArm
    [-0.23, 0.0, 0.0],      # 16 rightHand
    [0.095, -0.04, 0.0],    # 17 leftUpperLeg (+X)
    [0.0, -0.41, 0.0],      # 18 leftLowerLeg
    [0.0, -0.40, 0.0],      # 19 leftFoot
    [0.0, -0.05, 0.11],     # 20 leftToes
    [-0.095, -0.04, 0.0],   # 21 rightUpperLeg (-X)
    [0.0, -0.41, 0.0],      # 22 rightLowerLeg
    [0.0, -0.40, 0.0],      # 23 rightFoot
    [0.0, -0.05, 0.11],     # 24 rightToes
    # Left hand fingers (+X)
    [0.025, -0.01, 0.025],  # 25 leftThumbMetacarpal
    [0.022, 0.0, 0.018],    # 26 leftThumbProximal
    [0.018, 0.0, 0.014],    # 27 leftThumbDistal
    [0.07, 0.0, 0.026],     # 28 leftIndexProximal
    [0.032, 0.0, 0.0],      # 29 leftIndexIntermediate
    [0.022, 0.0, 0.0],      # 30 leftIndexDistal
    [0.074, 0.0, 0.008],    # 31 leftMiddleProximal
    [0.035, 0.0, 0.0],      # 32 leftMiddleIntermediate
    [0.024, 0.0, 0.0],      # 33 leftMiddleDistal
    [0.07, 0.0, -0.01],     # 34 leftRingProximal
    [0.032, 0.0, 0.0],      # 35 leftRingIntermediate
    [0.022, 0.0, 0.0],      # 36 leftRingDistal
    [0.064, 0.0, -0.026],   # 37 leftLittleProximal
    [0.026, 0.0, 0.0],      # 38 leftLittleIntermediate
    [0.018, 0.0, 0.0],      # 39 leftLittleDistal
    # Right hand fingers (-X)
    [-0.025, -0.01, 0.025], # 40 rightThumbMetacarpal
    [-0.022, 0.0, 0.018],   # 41 rightThumbProximal
    [-0.018, 0.0, 0.014],   # 42 rightThumbDistal
    [-0.07, 0.0, 0.026],    # 43 rightIndexProximal
    [-0.032, 0.0, 0.0],     # 44 rightIndexIntermediate
    [-0.022, 0.0, 0.0],     # 45 rightIndexDistal
    [-0.074, 0.0, 0.008],   # 46 rightMiddleProximal
    [-0.035, 0.0, 0.0],     # 47 rightMiddleIntermediate
    [-0.024, 0.0, 0.0],     # 48 rightMiddleDistal
    [-0.07, 0.0, -0.01],    # 49 rightRingProximal
    [-0.032, 0.0, 0.0],     # 50 rightRingIntermediate
    [-0.022, 0.0, 0.0],     # 51 rightRingDistal
    [-0.064, 0.0, -0.026],  # 52 rightLittleProximal
    [-0.026, 0.0, 0.0],     # 53 rightLittleIntermediate
    [-0.018, 0.0, 0.0],     # 54 rightLittleDistal
]

# Canonical ARKit-52 blendshape names (alphabetical order)
ARKIT_52_NAMES: List[str] = [
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
    "tongueOut",
]

ARKIT_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(ARKIT_52_NAMES)}

VRM_EXPRESSION_PRESETS: List[str] = [
    "happy", "angry", "sad", "relaxed", "surprised",
    "aa", "ih", "ou", "ee", "oh",
    "blink", "blinkLeft", "blinkRight", "neutral",
]


def arkit52_to_vrm_presets(arkit: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert (T, 52) ARKit blendshapes into the 14 VRM 1.0 preset expression tracks in [0, 1]."""
    arr = np.asarray(arkit, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[-1] < len(ARKIT_52_NAMES):
        padded = np.zeros((arr.shape[0], len(ARKIT_52_NAMES)), dtype=np.float32)
        padded[:, : arr.shape[-1]] = arr
        arr = padded

    def ch(name: str) -> np.ndarray:
        return np.clip(arr[:, ARKIT_TO_IDX[name]], 0.0, 1.0)

    blink_l = ch("eyeBlinkLeft")
    blink_r = ch("eyeBlinkRight")
    blink = np.minimum(blink_l, blink_r)
    happy = 0.5 * (ch("mouthSmileLeft") + ch("mouthSmileRight"))
    angry = 0.5 * (ch("browDownLeft") + ch("browDownRight"))
    sad = 0.5 * (ch("browInnerUp") + 0.5 * (ch("mouthFrownLeft") + ch("mouthFrownRight")))
    relaxed = 0.5 * (ch("eyeSquintLeft") + ch("eyeSquintRight")) * (1.0 - np.clip(blink * 2.0, 0.0, 1.0))
    surprised = np.clip(
        0.5 * (ch("eyeWideLeft") + ch("eyeWideRight")) + 0.5 * ch("browOuterUpLeft") * 0.5 + 0.5 * ch("browOuterUpRight") * 0.5,
        0.0,
        1.0,
    )
    jaw = ch("jawOpen")
    funnel = ch("mouthFunnel")
    pucker = ch("mouthPucker")
    stretch = 0.5 * (ch("mouthStretchLeft") + ch("mouthStretchRight"))
    upper_up = 0.5 * (ch("mouthUpperUpLeft") + ch("mouthUpperUpRight"))

    aa = np.clip(jaw * (1.0 - 0.5 * pucker), 0.0, 1.0)
    ih = np.clip(0.6 * stretch + 0.4 * upper_up, 0.0, 1.0)
    ou = np.clip(pucker, 0.0, 1.0)
    ee = np.clip(0.5 * stretch + 0.3 * jaw, 0.0, 1.0)
    oh = np.clip(funnel * (0.5 + 0.5 * jaw), 0.0, 1.0)

    emotion_peak = np.maximum.reduce([happy, angry, sad, relaxed, surprised])
    neutral = np.clip(1.0 - emotion_peak, 0.0, 1.0)

    return {
        "happy": happy,
        "angry": angry,
        "sad": sad,
        "relaxed": relaxed,
        "surprised": surprised,
        "aa": aa,
        "ih": ih,
        "ou": ou,
        "ee": ee,
        "oh": oh,
        "blink": blink,
        "blinkLeft": blink_l,
        "blinkRight": blink_r,
        "neutral": neutral,
    }


def forward_kinematics_vrm(
    rot_6d: torch.Tensor,
    root_translation: torch.Tensor | None = None,
    bone_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable Forward Kinematics for all 55 VRM humanoid joints.

    Args:
        rot_6d: Tensor of shape (B, T, N, 6) where N <= 55 (typically 55).
        root_translation: Optional delta translation for hips of shape (B, T, 3).
        bone_scales: Optional per-sample bone scale multiplier of shape (B, 1) or (B, N).
    Returns:
        Global 3D joint positions of shape (B, T, N, 3) in VRM 1.0 glTF space.
    """
    b, t, num_bones, _ = rot_6d.shape
    num_bones = min(num_bones, len(VRM_HUMANOID_BONES))
    mats = rotation_6d_to_matrix(rot_6d[:, :, :num_bones, :])  # (B, T, N, 3, 3)
    offsets = torch.tensor(VRM_REST_OFFSETS[:num_bones], device=rot_6d.device, dtype=rot_6d.dtype)

    if bone_scales is not None:
        if bone_scales.ndim == 2 and bone_scales.shape[1] == 1:
            scale_t = bone_scales.view(b, 1, 1, 1)
            off_all = offsets.view(1, 1, num_bones, 3) * scale_t
        else:
            off_all = offsets.view(1, 1, num_bones, 3) * bone_scales.view(b, 1, num_bones, 1)
    else:
        off_all = offsets.view(1, 1, num_bones, 3).expand(b, t, num_bones, 3)

    global_rots: List[torch.Tensor] = []
    global_pos: List[torch.Tensor] = []
    for j in range(num_bones):
        parent = VRM_PARENT_IDX[j]
        local_r = mats[:, :, j]  # (B, T, 3, 3)
        off = off_all[:, :, j]   # (B, 1 or T, 3)
        if off.shape[1] == 1 and t > 1:
            off = off.expand(b, t, 3)
        if parent == -1:
            global_rots.append(local_r)
            pos = off + root_translation if root_translation is not None else off
            global_pos.append(pos)
        else:
            p_rot = global_rots[parent]
            p_pos = global_pos[parent]
            g_rot = torch.matmul(p_rot, local_r)
            g_pos = p_pos + torch.matmul(p_rot, off.unsqueeze(-1)).squeeze(-1)
            global_rots.append(g_rot)
            global_pos.append(g_pos)

    return torch.stack(global_pos, dim=2)
