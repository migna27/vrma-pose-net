"""Export predicted bone rotations, root translation, expressions, and gaze to VRMA 1.0 (glTF 2.0)."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.utils.rotation_utils import (
    enforce_quaternion_continuity,
    lookat_vector_to_quaternion_xyzw,
    matrix_to_quaternion_xyzw,
    rotation_6d_to_matrix,
)
from src.utils.vrm_skeleton import (
    ARKIT_52_NAMES,
    VRM_BONE_TO_IDX,
    VRM_HUMANOID_BONES,
    VRM_PARENT_IDX,
    VRM_REST_OFFSETS,
    VRMA_EXCLUDED_HUMANOID_BONES,
    arkit52_to_vrm_presets,
)


def export_to_vrma(
    output_path: str | Path,
    rot_6d: torch.Tensor,
    root_translation: torch.Tensor | None = None,
    expressions: torch.Tensor | None = None,
    gaze: torch.Tensor | None = None,
    fps: float = 30.0,
    include_custom_arkit: bool = False,
) -> Path:
    """Write a spec-compliant VRMC_vrm_animation 1.0 (.vrma / GLB) file.

    Args:
        output_path: Destination ``.vrma`` file path.
        rot_6d: Tensor of shape ``(T, 55, 6)`` (or ``(55, 6)``) local bone rotations.
        root_translation: Optional tensor of shape ``(T, 3)`` delta hips translation in meters.
        expressions: Optional tensor of shape ``(T, 52)`` ARKit blendshape weights in ``[0, 1]``.
        gaze: Optional tensor of shape ``(T, 3)`` unit lookAt direction vectors.
        fps: Animation frame rate.
        include_custom_arkit: If True, also export raw 52 ARKit weights under ``expressions.custom``.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rot_6d = rot_6d.detach().cpu().float()
    if rot_6d.ndim == 2:
        rot_6d = rot_6d.unsqueeze(0)
    num_frames, num_bones, _ = rot_6d.shape
    num_bones = min(num_bones, len(VRM_HUMANOID_BONES))

    rot_mats = rotation_6d_to_matrix(rot_6d[:, :num_bones, :])
    quats_xyzw = matrix_to_quaternion_xyzw(rot_mats).numpy().astype(np.float32)  # (T, B, 4)

    if root_translation is None:
        root_trans_np = np.zeros((num_frames, 3), dtype=np.float32)
    else:
        root_trans_np = root_translation.detach().cpu().float().numpy().reshape(num_frames, 3)

    expr_np = None
    if expressions is not None:
        expr_t = expressions.detach().cpu().float()
        if expr_t.ndim == 1:
            expr_t = expr_t.unsqueeze(0)
        expr_np = np.clip(expr_t.numpy().astype(np.float32), 0.0, 1.0)

    gaze_quats_np = None
    if gaze is not None:
        gaze_t = gaze.detach().cpu().float()
        if gaze_t.ndim == 1:
            gaze_t = gaze_t.unsqueeze(0)
        gaze_quats_np = lookat_vector_to_quaternion_xyzw(gaze_t).numpy().astype(np.float32)

    # Duplicate single-frame poses so glTF/Three.js players get a valid non-zero clip duration.
    if num_frames == 1:
        timestamps = np.array([0.0, 1.0 / float(max(fps, 1.0))], dtype=np.float32)
        quats_xyzw = np.repeat(quats_xyzw, 2, axis=0)
        root_trans_np = np.repeat(root_trans_np, 2, axis=0)
        if expr_np is not None:
            expr_np = np.repeat(expr_np, 2, axis=0)
        if gaze_quats_np is not None:
            gaze_quats_np = np.repeat(gaze_quats_np, 2, axis=0)
        num_frames = 2
    else:
        timestamps = np.arange(num_frames, dtype=np.float32) / float(max(fps, 1.0))

    bin_chunks: List[bytes] = []
    buffer_views: List[Dict] = []
    accessors: List[Dict] = []
    byte_offset = 0

    def append_buffer(arr: np.ndarray, acc_type: str) -> int:
        nonlocal byte_offset
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
        raw = arr_f32.tobytes()
        pad = (4 - (len(raw) % 4)) % 4
        bin_chunks.append(raw + b"\x00" * pad)

        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw)})
        byte_offset += len(raw) + pad

        comps = 1 if acc_type == "SCALAR" else (3 if acc_type == "VEC3" else 4)
        reshaped = arr_f32.reshape(-1, comps)
        acc: Dict = {
            "bufferView": bv_idx,
            "componentType": 5126,  # FLOAT
            "count": int(reshaped.shape[0]),
            "type": acc_type,
            "min": [float(v) for v in reshaped.min(axis=0)],
            "max": [float(v) for v in reshaped.max(axis=0)],
        }
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # Determine exported humanoid bones (exclude leftEye / rightEye per VRMA 1.0 spec)
    exported_indices = [
        b_idx
        for b_idx in range(num_bones)
        if VRM_HUMANOID_BONES[b_idx] not in VRMA_EXCLUDED_HUMANOID_BONES
    ]

    nodes: List[Dict] = []
    bone_to_node: Dict[int, int] = {}
    human_bones: Dict[str, Dict[str, int]] = {}

    for b_idx in exported_indices:
        bone_name = VRM_HUMANOID_BONES[b_idx]
        node_idx = len(nodes)
        bone_to_node[b_idx] = node_idx
        nodes.append(
            {
                "name": bone_name,
                "translation": [float(v) for v in VRM_REST_OFFSETS[b_idx]],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            }
        )
        human_bones[bone_name] = {"node": node_idx}

    # Wire parent -> children hierarchy
    for b_idx in exported_indices:
        parent_idx = VRM_PARENT_IDX[b_idx]
        if parent_idx >= 0 and parent_idx in bone_to_node:
            parent_node = nodes[bone_to_node[parent_idx]]
            parent_node.setdefault("children", []).append(bone_to_node[b_idx])

    hips_idx = VRM_BONE_TO_IDX["hips"]
    root_scene_nodes: List[int] = [bone_to_node[hips_idx]]

    time_acc = append_buffer(timestamps, "SCALAR")
    samplers: List[Dict] = []
    channels: List[Dict] = []

    # Hips translation channel: rest hips offset + predicted delta
    rest_hips = np.array(VRM_REST_OFFSETS[hips_idx], dtype=np.float32)
    hips_trans_abs = root_trans_np + rest_hips[None, :]
    hips_trans_acc = append_buffer(hips_trans_abs, "VEC3")
    samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": hips_trans_acc})
    channels.append({"sampler": len(samplers) - 1, "target": {"node": bone_to_node[hips_idx], "path": "translation"}})

    # Humanoid bone rotation channels with quaternion hemisphere continuity
    for b_idx in exported_indices:
        q_track = enforce_quaternion_continuity(quats_xyzw[:, b_idx, :])
        rot_acc = append_buffer(q_track, "VEC4")
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": rot_acc})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": bone_to_node[b_idx], "path": "rotation"}})

    vrma_ext: Dict = {
        "specVersion": "1.0",
        "humanoid": {"humanBones": human_bones},
    }

    # Optional lookAt node & rotation channel (VRMA 1.0 standard for eyes/gaze)
    if gaze_quats_np is not None:
        lookat_node_idx = len(nodes)
        nodes.append(
            {
                "name": "lookAt",
                "translation": [0.0, 0.0, 0.0],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            }
        )
        root_scene_nodes.append(lookat_node_idx)

        q_lookat = enforce_quaternion_continuity(gaze_quats_np)
        lookat_acc = append_buffer(q_lookat, "VEC4")
        samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": lookat_acc})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": lookat_node_idx, "path": "rotation"}})

        vrma_ext["lookAt"] = {
            "node": lookat_node_idx,
            "offsetFromHeadBone": [0.0, 0.06, 0.0],
        }

    # Optional expression nodes & channels (VRMA 1.0: X translation component = weight in [0, 1])
    if expr_np is not None:
        presets = arkit52_to_vrm_presets(expr_np)
        preset_ext: Dict[str, Dict[str, int]] = {}
        for preset_name, weights in presets.items():
            expr_node_idx = len(nodes)
            nodes.append(
                {
                    "name": f"expr_{preset_name}",
                    "translation": [0.0, 0.0, 0.0],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                }
            )
            root_scene_nodes.append(expr_node_idx)

            vec3 = np.zeros((num_frames, 3), dtype=np.float32)
            vec3[:, 0] = np.clip(weights[:num_frames], 0.0, 1.0)
            expr_acc = append_buffer(vec3, "VEC3")
            samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": expr_acc})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": expr_node_idx, "path": "translation"}})
            preset_ext[preset_name] = {"node": expr_node_idx}

        expressions_ext: Dict = {"preset": preset_ext}

        if include_custom_arkit and expr_np.shape[-1] >= len(ARKIT_52_NAMES):
            custom_ext: Dict[str, Dict[str, int]] = {}
            for ch_idx, ch_name in enumerate(ARKIT_52_NAMES):
                expr_node_idx = len(nodes)
                nodes.append(
                    {
                        "name": f"arkit_{ch_name}",
                        "translation": [0.0, 0.0, 0.0],
                        "rotation": [0.0, 0.0, 0.0, 1.0],
                    }
                )
                root_scene_nodes.append(expr_node_idx)

                vec3 = np.zeros((num_frames, 3), dtype=np.float32)
                vec3[:, 0] = np.clip(expr_np[:num_frames, ch_idx], 0.0, 1.0)
                expr_acc = append_buffer(vec3, "VEC3")
                samplers.append({"input": time_acc, "interpolation": "LINEAR", "output": expr_acc})
                channels.append(
                    {"sampler": len(samplers) - 1, "target": {"node": expr_node_idx, "path": "translation"}}
                )
                custom_ext[ch_name] = {"node": expr_node_idx}
            expressions_ext["custom"] = custom_ext

        vrma_ext["expressions"] = expressions_ext

    bin_bytes = b"".join(bin_chunks)
    gltf = {
        "asset": {"version": "2.0", "generator": "vrma-pose-net"},
        "extensionsUsed": ["VRMC_vrm_animation"],
        "extensions": {"VRMC_vrm_animation": vrma_ext},
        "scene": 0,
        "scenes": [{"name": "VRMA_Scene", "nodes": root_scene_nodes}],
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
