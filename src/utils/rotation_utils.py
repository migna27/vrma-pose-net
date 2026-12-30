"""3D rotation conversion utilities (6D continuous, Rotation Matrix, Quaternion, Euler, LookAt)."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation (Zhou et al.) to 3x3 rotation matrix.

    Args:
        d6: Tensor of shape (..., 6).
    Returns:
        Rotation matrices of shape (..., 3, 3) with rows/basis vectors matching
        ``matrix_to_rotation_6d``.
    """
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrix to 6D continuous representation.

    Args:
        matrix: Tensor of shape (..., 3, 3).
    Returns:
        6D rotation of shape (..., 6).
    """
    return matrix[..., :2, :].clone().reshape(*matrix.shape[:-2], 6)


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert quaternions (w, x, y, z) to 3x3 rotation matrices."""
    q = F.normalize(quaternions, dim=-1, eps=1e-8)
    w, x, y, z = q.unbind(-1)

    two_s = 2.0 / (q * q).sum(dim=-1).clamp(min=1e-8)

    o = torch.stack(
        (
            1 - two_s * (y * y + z * z),
            two_s * (x * y - z * w),
            two_s * (x * z + y * w),
            two_s * (x * y + z * w),
            1 - two_s * (x * x + z * z),
            two_s * (y * z - x * w),
            two_s * (x * z - y * w),
            two_s * (y * z + x * w),
            1 - two_s * (x * x + y * y),
        ),
        dim=-1,
    )
    return o.reshape(*quaternions.shape[:-1], 3, 3)


def matrix_to_quaternion_xyzw(matrix: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrices to glTF-ordered quaternions (x, y, z, w).

    Uses Shepperd's 4-branch method so signs remain accurate for 180-degree
    rotations where off-diagonal differences cancel out.
    """
    m00 = matrix[..., 0, 0]
    m01 = matrix[..., 0, 1]
    m02 = matrix[..., 0, 2]
    m10 = matrix[..., 1, 0]
    m11 = matrix[..., 1, 1]
    m12 = matrix[..., 1, 2]
    m20 = matrix[..., 2, 0]
    m21 = matrix[..., 2, 1]
    m22 = matrix[..., 2, 2]

    trace = m00 + m11 + m22

    # Branch 0: trace > 0
    s0 = torch.sqrt(torch.clamp(trace + 1.0, min=1e-8)) * 2.0
    q0 = torch.stack(
        (
            (m21 - m12) / s0,
            (m02 - m20) / s0,
            (m10 - m01) / s0,
            0.25 * s0,
        ),
        dim=-1,
    )

    # Branch 1: m00 is largest diagonal entry
    s1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-8)) * 2.0
    q1 = torch.stack(
        (
            0.25 * s1,
            (m01 + m10) / s1,
            (m02 + m20) / s1,
            (m21 - m12) / s1,
        ),
        dim=-1,
    )

    # Branch 2: m11 is largest diagonal entry
    s2 = torch.sqrt(torch.clamp(1.0 + m11 - m00 - m22, min=1e-8)) * 2.0
    q2 = torch.stack(
        (
            (m01 + m10) / s2,
            0.25 * s2,
            (m12 + m21) / s2,
            (m02 - m20) / s2,
        ),
        dim=-1,
    )

    # Branch 3: m22 is largest diagonal entry
    s3 = torch.sqrt(torch.clamp(1.0 + m22 - m00 - m11, min=1e-8)) * 2.0
    q3 = torch.stack(
        (
            (m02 + m20) / s3,
            (m12 + m21) / s3,
            0.25 * s3,
            (m10 - m01) / s3,
        ),
        dim=-1,
    )

    cond0 = (trace > 0.0).unsqueeze(-1)
    cond1 = ((m00 > m11) & (m00 > m22)).unsqueeze(-1)
    cond2 = (m11 > m22).unsqueeze(-1)

    q = torch.where(cond0, q0, torch.where(cond1, q1, torch.where(cond2, q2, q3)))
    return F.normalize(q, dim=-1, eps=1e-8)


def enforce_quaternion_continuity(quats_xyzw: np.ndarray) -> np.ndarray:
    """Flip consecutive quaternions so adjacent dot products stay non-negative."""
    out = np.asarray(quats_xyzw, dtype=np.float32).copy()
    if out.ndim < 2 or out.shape[0] < 2:
        return out
    for t in range(1, out.shape[0]):
        if np.dot(out[t], out[t - 1]) < 0.0:
            out[t] = -out[t]
    return out


def lookat_vector_to_quaternion_xyzw(gaze: torch.Tensor) -> torch.Tensor:
    """Compute shortest-arc quaternion (x, y, z, w) rotating +Z ([0,0,1]) to ``gaze``."""
    v = F.normalize(gaze, dim=-1, eps=1e-8)
    vx, vy, vz = v.unbind(-1)

    # For u = (0, 0, 1): dot = vz, cross(u, v) = (-vy, vx, 0)
    dot = vz
    qw = 1.0 + dot
    qx = -vy
    qy = vx
    qz = torch.zeros_like(vx)

    q_regular = torch.stack((qx, qy, qz, qw), dim=-1)
    # Antiparallel case (0, 0, -1): 180-degree rotation around +Y axis -> (0, 1, 0, 0)
    q_anti = torch.zeros_like(q_regular)
    q_anti[..., 1] = 1.0

    is_anti = (dot < -0.999999).unsqueeze(-1)
    q = torch.where(is_anti, q_anti, q_regular)
    return F.normalize(q, dim=-1, eps=1e-8)


def euler_yxz_to_matrix(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Build a 3x3 rotation matrix R = R_y(yaw) @ R_x(pitch) @ R_z(roll) in radians."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)

    ry = np.array(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float32,
    )
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ],
        dtype=np.float32,
    )
    rz = np.array(
        [
            [cr, -sr, 0.0],
            [sr, cr, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return ry @ rx @ rz
