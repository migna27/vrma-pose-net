"""3D rotation conversion utilities (6D continuous, Rotation Matrix, Quaternion)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation (Zhou et al.) to 3x3 rotation matrix.

    Args:
        d6: Tensor of shape (..., 6).
    Returns:
        Rotation matrices of shape (..., 3, 3).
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
    """Convert 3x3 rotation matrices to glTF-ordered quaternions (x, y, z, w)."""
    m00 = matrix[..., 0, 0]
    m11 = matrix[..., 1, 1]
    m22 = matrix[..., 2, 2]
    trace = m00 + m11 + m22

    # Numerically stable Shepperd's method
    qw = torch.sqrt(torch.clamp(1.0 + trace, min=1e-8)) * 0.5
    qx = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=1e-8)) * 0.5
    qy = torch.sqrt(torch.clamp(1.0 - m00 + m11 - m22, min=1e-8)) * 0.5
    qz = torch.sqrt(torch.clamp(1.0 - m00 - m11 + m22, min=1e-8)) * 0.5

    qx = torch.copysign(qx, matrix[..., 2, 1] - matrix[..., 1, 2])
    qy = torch.copysign(qy, matrix[..., 0, 2] - matrix[..., 2, 0])
    qz = torch.copysign(qz, matrix[..., 1, 0] - matrix[..., 0, 1])

    q = torch.stack([qx, qy, qz, qw], dim=-1)
    return F.normalize(q, dim=-1, eps=1e-8)
