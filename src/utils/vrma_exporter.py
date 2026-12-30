"""Export predicted bone rotations, root translation, expressions, and gaze to .vrma (glTF 2.0)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.data.vrma_dataset import VRM_HUMANOID_BONES
from src.utils.rotation_utils import matrix_to_quaternion_xyzw, rotation_6d_to_matrix


def export_to_vrma(
    output_path: str | Path,
    rot_6d: torch.Tensor,
    root_translation: torch.Tensor | None = None,
    fps: float = 30.0,
) -> Path:
    """Write a minimal valid .vrma (GLB + VRMC_vrm_animation) file.

    Args:
        output_path: Destination .vrma file path.
        rot_6d: Tensor of shape (T, 55, 6) local bone rotations.
        root_translation: Optional tensor of shape (T, 3) for hips translation.
        fps: Animation frame rate.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rot_6d = rot_6d.detach().cpu().float()
    if rot_6d.ndim == 2:
        rot_6d = rot_6d.unsqueeze(0)
    num_frames, num_bones, _ = rot_6d.shape

    rot_mats = rotation_6d_to_matrix(rot_6d)
    quats_xyzw = matrix_to_quaternion_xyzw(rot_mats).numpy().astype(np.float32)  # (T, B, 4)

    timestamps = (np.arange(num_frames, dtype=np.float32) / float(fps))
    if root_translation is None:
        root_trans_np = np.zeros((num_frames, 3), dtype=np.float32)
    else:
        root_trans_np = root_translation.detach().cpu().float().numpy().reshape(num_frames, 3)

    bin_chunks: List[bytes] = []
    buffer_views: List[Dict] = []
    accessors: List[Dict] = []
    byte_offset = 0

    def append_buffer(arr: np.ndarray, acc_type: str, include_minmax: bool = False) -> int:
        nonlocal byte_offset
        raw = arr.tobytes()
        pad = (4 - (len(raw) % 4)) % 4
        bin_chunks.append(raw + b"\x00" * pad)

        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw)})
        byte_offset += len(raw) + pad

        acc: Dict = {
            "bufferView": bv_idx,
            "componentType": 5126,  # FLOAT
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax:
            acc["min"] = [float(arr.min())]
            acc["max"] = [float(arr.max())]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    time_acc = append_buffer(timestamps, "SCALAR", include_minmax=True)
    hips_trans_acc = append_buffer(root_trans_np, "VEC3")

    nodes: List[Dict] = []
    human_bones: Dict[str, Dict[str, int]] = {}
    samplers: List[Dict] = []
    channels: List[Dict] = []

    for b_idx in range(min(num_bones, len(VRM_HUMANOID_BONES))):
        bone_name = VRM_HUMANOID_BONES[b_idx]
        node_idx = len(nodes)
        nodes.append({"name": bone_name})
        human_bones[bone_name] = {"node": node_idx}

        rot_acc = append_buffer(np.ascontiguousarray(quats_xyzw[:, b_idx, :]), "VEC4")
        rot_sampler_idx = len(samplers)
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": rot_acc})
        channels.append({"sampler": rot_sampler_idx, "target": {"node": node_idx, "path": "rotation"}})

        if bone_name == "hips":
            trans_sampler_idx = len(samplers)
            samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": hips_trans_acc})
            channels.append({"sampler": trans_sampler_idx, "target": {"node": node_idx, "path": "translation"}})

    bin_bytes = b"".join(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "vrma-pose-net"},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {
            "VRMC_vrm_animation": {
                "specVersion": "1.0",
                "humanoid": {"humanBones": human_bones},
            }
        },
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "animations": [{"name": "predicted_pose", "samplers": samplers, "channels": channels}],
        "buffers": [{"byteLength": len(bin_bytes)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_bytes), 0x004E4942)

    out.write_bytes(header + json_hdr + json_bytes + bin_hdr + bin_bytes)
    return out
