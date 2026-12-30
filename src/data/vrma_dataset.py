"""Unified PyTorch Dataset for VRMA clips with geometric camera 3D->2D projection."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.rotation_utils import (
    euler_yxz_to_matrix,
    matrix_to_rotation_6d,
    quaternion_to_matrix,
)
from src.utils.vrm_skeleton import (
    ARKIT_TO_IDX,
    VRM_BONE_TO_IDX,
    VRM_HUMANOID_BONES,
    VRM_REST_OFFSETS,
    forward_kinematics_vrm,
)

# Re-export canonical bone names/index map for backwards compatibility
BONE_TO_IDX = VRM_BONE_TO_IDX

_GLTF_COMPONENT_DTYPES = {
    5120: (np.int8, 1),
    5121: (np.uint8, 1),
    5122: (np.int16, 2),
    5123: (np.uint16, 2),
    5125: (np.uint32, 4),
    5126: (np.float32, 4),
}

_GLTF_TYPE_COUNTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}

# Mapping from MediaPipe 33 Pose landmarks -> VRM bone indices (0..54)
_MP_POSE_TO_VRM: List[int] = [
    VRM_BONE_TO_IDX["head"],                # 0 nose
    VRM_BONE_TO_IDX["leftEye"],             # 1 left_eye_inner
    VRM_BONE_TO_IDX["leftEye"],             # 2 left_eye
    VRM_BONE_TO_IDX["leftEye"],             # 3 left_eye_outer
    VRM_BONE_TO_IDX["rightEye"],            # 4 right_eye_inner
    VRM_BONE_TO_IDX["rightEye"],            # 5 right_eye
    VRM_BONE_TO_IDX["rightEye"],            # 6 right_eye_outer
    VRM_BONE_TO_IDX["leftEye"],             # 7 left_ear (proxy)
    VRM_BONE_TO_IDX["rightEye"],            # 8 right_ear (proxy)
    VRM_BONE_TO_IDX["jaw"],                 # 9 mouth_left
    VRM_BONE_TO_IDX["jaw"],                 # 10 mouth_right
    VRM_BONE_TO_IDX["leftUpperArm"],        # 11 left_shoulder
    VRM_BONE_TO_IDX["rightUpperArm"],       # 12 right_shoulder
    VRM_BONE_TO_IDX["leftLowerArm"],        # 13 left_elbow
    VRM_BONE_TO_IDX["rightLowerArm"],       # 14 right_elbow
    VRM_BONE_TO_IDX["leftHand"],            # 15 left_wrist
    VRM_BONE_TO_IDX["rightHand"],           # 16 right_wrist
    VRM_BONE_TO_IDX["leftLittleProximal"],  # 17 left_pinky
    VRM_BONE_TO_IDX["rightLittleProximal"], # 18 right_pinky
    VRM_BONE_TO_IDX["leftIndexProximal"],   # 19 left_index
    VRM_BONE_TO_IDX["rightIndexProximal"],  # 20 right_index
    VRM_BONE_TO_IDX["leftThumbProximal"],   # 21 left_thumb
    VRM_BONE_TO_IDX["rightThumbProximal"],  # 22 right_thumb
    VRM_BONE_TO_IDX["leftUpperLeg"],        # 23 left_hip
    VRM_BONE_TO_IDX["rightUpperLeg"],       # 24 right_hip
    VRM_BONE_TO_IDX["leftLowerLeg"],        # 25 left_knee
    VRM_BONE_TO_IDX["rightLowerLeg"],       # 26 right_knee
    VRM_BONE_TO_IDX["leftFoot"],            # 27 left_ankle
    VRM_BONE_TO_IDX["rightFoot"],           # 28 right_ankle
    VRM_BONE_TO_IDX["leftFoot"],            # 29 left_heel
    VRM_BONE_TO_IDX["rightFoot"],           # 30 right_heel
    VRM_BONE_TO_IDX["leftToes"],            # 31 left_foot_index
    VRM_BONE_TO_IDX["rightToes"],           # 32 right_foot_index
]


def _hand_joint_specs(side: str) -> List[tuple[int, int | None]]:
    """Return 21 (bone_idx, tip_prev_idx) entries matching MediaPipe hand landmark order."""
    wrist = VRM_BONE_TO_IDX[f"{side}Hand"]
    t1 = VRM_BONE_TO_IDX[f"{side}ThumbMetacarpal"]
    t2 = VRM_BONE_TO_IDX[f"{side}ThumbProximal"]
    t3 = VRM_BONE_TO_IDX[f"{side}ThumbDistal"]
    i1 = VRM_BONE_TO_IDX[f"{side}IndexProximal"]
    i2 = VRM_BONE_TO_IDX[f"{side}IndexIntermediate"]
    i3 = VRM_BONE_TO_IDX[f"{side}IndexDistal"]
    m1 = VRM_BONE_TO_IDX[f"{side}MiddleProximal"]
    m2 = VRM_BONE_TO_IDX[f"{side}MiddleIntermediate"]
    m3 = VRM_BONE_TO_IDX[f"{side}MiddleDistal"]
    r1 = VRM_BONE_TO_IDX[f"{side}RingProximal"]
    r2 = VRM_BONE_TO_IDX[f"{side}RingIntermediate"]
    r3 = VRM_BONE_TO_IDX[f"{side}RingDistal"]
    p1 = VRM_BONE_TO_IDX[f"{side}LittleProximal"]
    p2 = VRM_BONE_TO_IDX[f"{side}LittleIntermediate"]
    p3 = VRM_BONE_TO_IDX[f"{side}LittleDistal"]
    return [
        (wrist, None),
        (t1, None), (t2, None), (t3, None), (t3, t2),
        (i1, None), (i2, None), (i3, None), (i3, i2),
        (m1, None), (m2, None), (m3, None), (m3, m2),
        (r1, None), (r2, None), (r3, None), (r3, r2),
        (p1, None), (p2, None), (p3, None), (p3, p2),
    ]


_LEFT_HAND_SPECS = _hand_joint_specs("left")
_RIGHT_HAND_SPECS = _hand_joint_specs("right")


def read_vrma_gltf(vrma_path: Path) -> Dict[str, Any] | None:
    """Parse a .vrma (GLB/glTF 2.0 with VRMC_vrm_animation) file into JSON + BIN chunks."""
    try:
        raw = vrma_path.read_bytes()
        if len(raw) < 20 or raw[:4] != b"glTF":
            return None
        _version, total_length = struct.unpack("<II", raw[4:12])
        end = min(len(raw), total_length)
        offset = 12
        json_data = None
        bin_data = b""
        while offset + 8 <= end:
            chunk_len, chunk_type = struct.unpack("<II", raw[offset : offset + 8])
            chunk_bytes = raw[offset + 8 : offset + 8 + chunk_len]
            offset += 8 + chunk_len
            if chunk_type == 0x4E4F534A:  # JSON
                json_data = json.loads(chunk_bytes.decode("utf-8"))
            elif chunk_type == 0x004E4942:  # BIN
                bin_data = chunk_bytes
        if json_data is None:
            return None
        return {"gltf": json_data, "bin": bin_data}
    except Exception:
        return None


def _read_gltf_accessor(gltf: Dict[str, Any], bin_data: bytes, acc_idx: int) -> np.ndarray:
    """Read a glTF accessor respecting bufferView ``byteStride`` and componentType."""
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    base_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = int(acc["count"])
    comp_type = int(acc.get("componentType", 5126))
    dtype, item_size = _GLTF_COMPONENT_DTYPES.get(comp_type, (np.float32, 4))
    n_comp = _GLTF_TYPE_COUNTS.get(acc["type"], 1)
    row_bytes = n_comp * item_size
    stride = int(bv.get("byteStride") or row_bytes)

    if stride == row_bytes:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=base_offset).reshape(count, n_comp)
    else:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=(count - 1) * stride + row_bytes, offset=base_offset)
        arr = np.empty((count, n_comp), dtype=dtype)
        for i in range(count):
            start = i * stride
            arr[i] = np.frombuffer(raw[start : start + row_bytes].tobytes(), dtype=dtype, count=n_comp)

    if acc.get("normalized") and comp_type != 5126:
        if comp_type == 5120:
            arr = np.maximum(arr.astype(np.float32) / 127.0, -1.0)
        elif comp_type == 5121:
            arr = arr.astype(np.float32) / 255.0
        elif comp_type == 5122:
            arr = np.maximum(arr.astype(np.float32) / 32767.0, -1.0)
        elif comp_type == 5123:
            arr = arr.astype(np.float32) / 65535.0
    return arr.astype(np.float32, copy=False)


def _sample_track_by_time(times: np.ndarray, values: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    """Linearly resample a track ``(F, D)`` at ``query_times``."""
    if values.shape[0] == 1 or times.shape[0] <= 1:
        return np.repeat(values[:1], len(query_times), axis=0)
    idx_hi = np.searchsorted(times, query_times, side="right")
    idx_hi = np.clip(idx_hi, 1, len(times) - 1)
    idx_lo = idx_hi - 1
    dt = np.maximum(times[idx_hi] - times[idx_lo], 1e-8)
    alpha = np.clip((query_times - times[idx_lo]) / dt, 0.0, 1.0)[:, None]
    return values[idx_lo] * (1.0 - alpha) + values[idx_hi] * alpha


def _extract_vrma_clip(
    vrma_path: Path,
    seq_len: int,
    num_bones: int,
    fps: float = 30.0,
    random_window: bool = False,
) -> Dict[str, np.ndarray | None] | None:
    """Extract rotations ``(T, B, 6)``, hips delta ``(T, 3)``, and optional gaze ``(T, 3)``."""
    parsed = read_vrma_gltf(vrma_path)
    if parsed is None:
        return None
    gltf = parsed["gltf"]
    bin_data = parsed["bin"]

    ext = gltf.get("extensions", {}).get("VRMC_vrm_animation", {})
    humanoid_bones = ext.get("humanoid", {}).get("humanBones", {})
    node_to_vrm = {info["node"]: bone_name for bone_name, info in humanoid_bones.items() if "node" in info}
    lookat_node = ext.get("lookAt", {}).get("node")

    nodes = gltf.get("nodes", [])
    hips_node_idx = humanoid_bones.get("hips", {}).get("node")
    hips_rest_pos = np.array(VRM_REST_OFFSETS[VRM_BONE_TO_IDX["hips"]], dtype=np.float32)
    if hips_node_idx is not None and 0 <= hips_node_idx < len(nodes):
        hips_t = nodes[hips_node_idx].get("translation")
        if hips_t is not None and len(hips_t) == 3:
            hips_rest_pos = np.asarray(hips_t, dtype=np.float32)

    animations = gltf.get("animations", [])
    if not animations:
        return None
    anim = animations[0]
    samplers = anim.get("samplers", [])

    rot_tracks: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
    hips_trans_track: tuple[np.ndarray, np.ndarray] | None = None
    lookat_track: tuple[np.ndarray, np.ndarray] | None = None
    t_min = float("inf")
    t_max = float("-inf")

    for ch in anim.get("channels", []):
        target = ch.get("target", {})
        path = target.get("path")
        node_idx = target.get("node")
        sampler = samplers[ch["sampler"]]
        times = _read_gltf_accessor(gltf, bin_data, sampler["input"]).reshape(-1)
        if times.size == 0:
            continue
        t_min = min(t_min, float(times[0]))
        t_max = max(t_max, float(times[-1]))

        if path == "rotation":
            quats = _read_gltf_accessor(gltf, bin_data, sampler["output"])
            if quats.shape[1] != 4:
                continue
            if node_idx == lookat_node:
                lookat_track = (times, quats)
            else:
                vrm_name = node_to_vrm.get(node_idx)
                if vrm_name in BONE_TO_IDX and BONE_TO_IDX[vrm_name] < num_bones:
                    rot_tracks[BONE_TO_IDX[vrm_name]] = (times, quats)
        elif path == "translation" and node_idx == hips_node_idx:
            trans = _read_gltf_accessor(gltf, bin_data, sampler["output"])
            if trans.shape[1] == 3:
                hips_trans_track = (times, trans)

    if not rot_tracks or not math.isfinite(t_min):
        return None

    duration = max(t_max - t_min, 0.0)
    win_dur = max(seq_len - 1, 0) / max(fps, 1.0)
    if random_window and seq_len > 1 and duration > win_dur + 1e-4:
        start_t = float(np.random.uniform(t_min, t_max - win_dur))
        query_times = start_t + np.arange(seq_len, dtype=np.float32) / float(max(fps, 1.0))
    else:
        query_times = np.linspace(t_min, t_max, num=seq_len, dtype=np.float32)

    out_rot = np.zeros((seq_len, num_bones, 6), dtype=np.float32)
    out_rot[..., 0] = 1.0
    out_rot[..., 4] = 1.0

    for b_idx, (times, quats_xyzw) in rot_tracks.items():
        q_sel = _sample_track_by_time(times, quats_xyzw, query_times)
        q_norm = np.linalg.norm(q_sel, axis=-1, keepdims=True)
        q_sel = q_sel / np.maximum(q_norm, 1e-8)
        q_wxyz = np.concatenate([q_sel[:, 3:4], q_sel[:, :3]], axis=-1)
        rot_mat = quaternion_to_matrix(torch.from_numpy(q_wxyz).float())
        out_rot[:, b_idx, :] = matrix_to_rotation_6d(rot_mat).numpy()

    if hips_trans_track is not None:
        trans_sel = _sample_track_by_time(hips_trans_track[0], hips_trans_track[1], query_times)
        out_root = (trans_sel - hips_rest_pos[None, :]).astype(np.float32)
    else:
        out_root = np.zeros((seq_len, 3), dtype=np.float32)

    out_gaze: np.ndarray | None = None
    if lookat_track is not None:
        q_sel = _sample_track_by_time(lookat_track[0], lookat_track[1], query_times)
        q_sel = q_sel / np.maximum(np.linalg.norm(q_sel, axis=-1, keepdims=True), 1e-8)
        q_wxyz = np.concatenate([q_sel[:, 3:4], q_sel[:, :3]], axis=-1)
        mats = quaternion_to_matrix(torch.from_numpy(q_wxyz).float()).numpy()
        forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        gaze_vecs = np.einsum("tij,j->ti", mats, forward)
        out_gaze = (gaze_vecs / np.maximum(np.linalg.norm(gaze_vecs, axis=-1, keepdims=True), 1e-8)).astype(
            np.float32
        )

    return {"rot_6d": out_rot, "root_trans": out_root, "gaze": out_gaze}


def _derive_gaze_from_arkit(arkit: np.ndarray) -> np.ndarray:
    """Derive coherent unit 3D gaze vectors (+Z forward, +X left) from ARKit eyeLook channels."""
    def ch(name: str) -> np.ndarray:
        return arkit[:, ARKIT_TO_IDX[name]]

    # +X is left in VRM 1.0 glTF space
    gx = 0.5 * ((ch("eyeLookOutLeft") - ch("eyeLookInLeft")) + (ch("eyeLookInRight") - ch("eyeLookOutRight"))) * 0.6
    gy = 0.5 * ((ch("eyeLookUpLeft") + ch("eyeLookUpRight")) - (ch("eyeLookDownLeft") + ch("eyeLookDownRight"))) * 0.5
    gz = np.ones_like(gx)
    gaze = np.stack([gx, gy, gz], axis=-1).astype(np.float32)
    gaze /= np.maximum(np.linalg.norm(gaze, axis=-1, keepdims=True), 1e-8)
    return gaze


def project_skeleton_to_features(
    rot_6d: np.ndarray,
    root_trans: np.ndarray,
    cam_meta: np.ndarray,
    arkit_clean: np.ndarray,
    aug_cfg: Dict[str, Any],
    is_train: bool = True,
) -> np.ndarray:
    """Project 3D VRM FK skeleton through a virtual pinhole camera into MediaPipe-like features."""
    seq_len = rot_6d.shape[0]
    scale_jitter = float(aug_cfg.get("bone_scale_jitter", 0.08)) if is_train else 0.0
    if scale_jitter > 0.0:
        bone_scale = torch.tensor([[float(np.random.uniform(1.0 - scale_jitter, 1.0 + scale_jitter))]])
    else:
        bone_scale = None

    with torch.no_grad():
        joints_3d = forward_kinematics_vrm(
            torch.from_numpy(rot_6d).unsqueeze(0).float(),
            root_translation=torch.from_numpy(root_trans).unsqueeze(0).float(),
            bone_scales=bone_scale,
        )[0].numpy()  # (T, 55, 3)

    # Virtual camera orbiting character around hips height (0, 0.92, 0)
    fov_norm, pitch, yaw, roll, dist_norm, aspect = [float(v) for v in cam_meta[0]]
    fov_rad = math.radians(max(15.0, min(120.0, fov_norm * 90.0)))
    dist = max(0.6, dist_norm * 5.0)
    aspect = max(0.3, aspect)

    r_cam = euler_yxz_to_matrix(pitch, yaw, roll)
    target = np.array([0.0, 0.92, 0.0], dtype=np.float32)
    cam_pos = target + r_cam @ np.array([0.0, 0.0, dist], dtype=np.float32)

    # Transform to camera coordinates (camera looks along -Z_cam)
    rel_world = joints_3d - cam_pos[None, None, :]
    pts_cam = np.einsum("ij,tbj->tbi", r_cam.T, rel_world)

    depth = np.maximum(-pts_cam[..., 2], 0.05)
    f_y = 1.0 / math.tan(fov_rad * 0.5)
    f_x = f_y / aspect
    u = 0.5 + 0.5 * (f_x * pts_cam[..., 0] / depth)
    v = 0.5 - 0.5 * (f_y * pts_cam[..., 1] / depth)
    z_rel = (depth - dist) / dist

    in_front = (-pts_cam[..., 2]) > 0.05
    in_frame = (u >= -0.25) & (u <= 1.25) & (v >= -0.25) & (v <= 1.25)
    vis = (in_front & in_frame).astype(np.float32)

    # Body 33 x 4 (u, v, z_rel, vis)
    body_lm = np.zeros((seq_len, 33, 4), dtype=np.float32)
    for mp_i, vrm_i in enumerate(_MP_POSE_TO_VRM):
        if vrm_i < joints_3d.shape[1]:
            body_lm[:, mp_i, 0] = u[:, vrm_i]
            body_lm[:, mp_i, 1] = v[:, vrm_i]
            body_lm[:, mp_i, 2] = z_rel[:, vrm_i]
            body_lm[:, mp_i, 3] = vis[:, vrm_i]

    # Hands 42 x 3 (21 left + 21 right), extrapolating distal fingertips
    hand_lm = np.zeros((seq_len, 42, 3), dtype=np.float32)
    for offset, specs in ((0, _LEFT_HAND_SPECS), (21, _RIGHT_HAND_SPECS)):
        for lm_i, (b_idx, prev_idx) in enumerate(specs):
            if b_idx >= joints_3d.shape[1]:
                continue
            if prev_idx is None:
                hand_lm[:, offset + lm_i, 0] = u[:, b_idx]
                hand_lm[:, offset + lm_i, 1] = v[:, b_idx]
                hand_lm[:, offset + lm_i, 2] = z_rel[:, b_idx]
            else:
                tip_u = u[:, b_idx] + 0.8 * (u[:, b_idx] - u[:, prev_idx])
                tip_v = v[:, b_idx] + 0.8 * (v[:, b_idx] - v[:, prev_idx])
                tip_z = z_rel[:, b_idx] + 0.8 * (z_rel[:, b_idx] - z_rel[:, prev_idx])
                hand_lm[:, offset + lm_i, 0] = tip_u
                hand_lm[:, offset + lm_i, 1] = tip_v
                hand_lm[:, offset + lm_i, 2] = tip_z

    # Simulated MediaPipe noise, occlusion dropout, and blink->eyeSquint artifact in training
    arkit_obs = arkit_clean.copy()
    if is_train:
        noise_std = float(aug_cfg.get("landmark_noise_std", 0.008))
        if noise_std > 0.0:
            body_lm[..., :3] += np.random.normal(0.0, noise_std, size=body_lm[..., :3].shape).astype(np.float32)
            hand_lm += np.random.normal(0.0, noise_std, size=hand_lm.shape).astype(np.float32)

        drop_prob = float(aug_cfg.get("occlusion_dropout_prob", 0.10))
        if drop_prob > 0.0:
            drop_mask = np.random.rand(seq_len, 33) < drop_prob
            body_lm[drop_mask] = 0.0

        # Simulate Google MediaPipe issue #5329: eyeSquint over-fires during blinks
        blink_l = arkit_clean[:, ARKIT_TO_IDX["eyeBlinkLeft"]] > 0.3
        blink_r = arkit_clean[:, ARKIT_TO_IDX["eyeBlinkRight"]] > 0.3
        if np.any(blink_l):
            sq_idx = ARKIT_TO_IDX["eyeSquintLeft"]
            arkit_obs[blink_l, sq_idx] = np.clip(
                arkit_obs[blink_l, sq_idx] + np.random.uniform(0.1, 0.5, size=int(blink_l.sum())), 0.0, 1.0
            )
        if np.any(blink_r):
            sq_idx = ARKIT_TO_IDX["eyeSquintRight"]
            arkit_obs[blink_r, sq_idx] = np.clip(
                arkit_obs[blink_r, sq_idx] + np.random.uniform(0.1, 0.5, size=int(blink_r.sum())), 0.0, 1.0
            )

    return np.concatenate(
        [body_lm.reshape(seq_len, -1), hand_lm.reshape(seq_len, -1), arkit_obs, cam_meta],
        axis=-1,
    ).astype(np.float32)


def _generate_synthetic_articulated_pose(seq_len: int, num_bones: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth articulated synthetic pose sequences for dry-run / bootstrap."""
    t = np.linspace(0.0, 2.0 * math.pi, num=seq_len, dtype=np.float32)
    phase = float(np.random.uniform(0.0, 2.0 * math.pi))
    amp = float(np.random.uniform(0.15, 0.65))

    rot_6d = np.zeros((seq_len, num_bones, 6), dtype=np.float32)
    rot_6d[..., 0] = 1.0
    rot_6d[..., 4] = 1.0

    def apply_axis_rot(bone_name: str, axis: str, angles: np.ndarray) -> None:
        b_idx = VRM_BONE_TO_IDX.get(bone_name)
        if b_idx is None or b_idx >= num_bones:
            return
        c, s = np.cos(angles), np.sin(angles)
        if axis == "z":
            r = np.zeros((seq_len, 2, 3), dtype=np.float32)
            r[:, 0, 0], r[:, 0, 1] = c, -s
            r[:, 1, 0], r[:, 1, 1] = s, c
        elif axis == "x":
            r = np.zeros((seq_len, 2, 3), dtype=np.float32)
            r[:, 0, 0] = 1.0
            r[:, 1, 1], r[:, 1, 2] = c, -s
        else:  # y
            r = np.zeros((seq_len, 2, 3), dtype=np.float32)
            r[:, 0, 0], r[:, 0, 2] = c, s
            r[:, 1, 1] = 1.0
        rot_6d[:, b_idx, :] = r.reshape(seq_len, 6)

    apply_axis_rot("hips", "y", amp * 0.4 * np.sin(t + phase))
    apply_axis_rot("spine", "x", amp * 0.25 * np.sin(t + phase * 0.5))
    apply_axis_rot("head", "y", amp * 0.5 * np.cos(t + phase))
    apply_axis_rot("leftUpperArm", "z", -0.35 + amp * 0.6 * np.sin(t + phase))
    apply_axis_rot("rightUpperArm", "z", 0.35 - amp * 0.6 * np.sin(t + phase))
    apply_axis_rot("leftLowerArm", "y", amp * 0.45 * np.sin(t + phase + 0.4))
    apply_axis_rot("rightLowerArm", "y", -amp * 0.45 * np.sin(t + phase + 0.4))
    apply_axis_rot("leftUpperLeg", "x", amp * 0.3 * np.sin(t + phase))
    apply_axis_rot("rightUpperLeg", "x", -amp * 0.3 * np.sin(t + phase))

    root_trans = np.zeros((seq_len, 3), dtype=np.float32)
    root_trans[:, 1] = 0.03 * np.sin(2.0 * (t + phase))
    return rot_6d, root_trans


class VRMAPoseDataset(Dataset):
    """Unified dataset supporting ``.vrma`` clips with geometric camera projection."""

    def __init__(
        self,
        data_root: str | Path,
        config: Dict[str, Any],
        split: str = "train",
        dry_run: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.config = config
        self.split = split
        self.dry_run = dry_run

        data_cfg = config.get("data", {})
        model_cfg = config.get("model", {})
        self.seq_len = int(data_cfg.get("sequence_length", 16))
        self.fps = float(data_cfg.get("fps", 30.0))
        self.num_bones = int(model_cfg.get("num_vrm_bones", 55))
        self.face_arkit_dim = int(model_cfg.get("face_arkit_dim", 52))
        self.aug_cfg = data_cfg.get("camera_aug", {})

        self.samples: List[Path] = []
        if not dry_run and self.data_root.exists():
            all_vrma = sorted(self.data_root.rglob("*.vrma"))
            val_ratio = float(data_cfg.get("val_split", 0.1))
            if all_vrma:
                split_idx = max(1, int(len(all_vrma) * (1.0 - val_ratio)))
                if split == "train":
                    self.samples = all_vrma[:split_idx]
                else:
                    self.samples = all_vrma[split_idx:] if split_idx < len(all_vrma) else all_vrma[:1]
            else:
                print(
                    f"[dataset] AVISO: No se encontraron archivos .vrma en {self.data_root}. "
                    "Usando poses sintéticas articuladas para bootstrap."
                )

        self._len = 64 if (dry_run and split != "train") else (
            256 if (dry_run or len(self.samples) == 0) else len(self.samples)
        )

    def __len__(self) -> int:
        return self._len

    def _sample_camera_meta(self) -> np.ndarray:
        fov_min, fov_max = self.aug_cfg.get("fov_deg_range", [35.0, 75.0])
        yaw_min, yaw_max = self.aug_cfg.get("yaw_deg_range", [-180.0, 180.0])
        pitch_min, pitch_max = self.aug_cfg.get("pitch_deg_range", [-35.0, 35.0])

        fov = np.random.uniform(fov_min, fov_max) / 90.0
        yaw = math.radians(np.random.uniform(yaw_min, yaw_max))
        pitch = math.radians(np.random.uniform(pitch_min, pitch_max))
        roll = math.radians(np.random.uniform(-10.0, 10.0))
        dist = np.random.uniform(1.8, 4.2) / 5.0
        aspect = 16.0 / 9.0
        return np.array([fov, pitch, yaw, roll, dist, aspect], dtype=np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        clip = None
        is_train = self.split == "train"
        if not self.dry_run and idx < len(self.samples):
            clip = _extract_vrma_clip(
                self.samples[idx],
                self.seq_len,
                self.num_bones,
                fps=self.fps,
                random_window=is_train,
            )

        if clip is not None:
            rot_6d = clip["rot_6d"]
            root_trans = clip["root_trans"]
            gaze = clip["gaze"]
        else:
            rot_6d, root_trans = _generate_synthetic_articulated_pose(self.seq_len, self.num_bones)
            gaze = None

        arkit_clean = np.clip(
            np.random.beta(0.8, 3.0, size=(self.seq_len, self.face_arkit_dim)), 0.0, 1.0
        ).astype(np.float32)
        if gaze is None:
            gaze = _derive_gaze_from_arkit(arkit_clean)

        cam_meta = np.repeat(self._sample_camera_meta()[None, :], self.seq_len, axis=0)
        features = project_skeleton_to_features(
            rot_6d=rot_6d,
            root_trans=root_trans,
            cam_meta=cam_meta,
            arkit_clean=arkit_clean,
            aug_cfg=self.aug_cfg,
            is_train=is_train,
        )

        return {
            "features": torch.from_numpy(features),
            "target_rot6d": torch.from_numpy(rot_6d),
            "target_root_trans": torch.from_numpy(root_trans),
            "target_cam_corr": torch.from_numpy(cam_meta[:, 1:4].copy()),
            "target_expressions": torch.from_numpy(arkit_clean),
            "target_gaze": torch.from_numpy(gaze),
        }
