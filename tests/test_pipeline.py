"""Comprehensive end-to-end validation suite for vrma-pose-net."""

from __future__ import annotations

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.download_datasets import has_dataset_files
from src.data.vrma_dataset import (
    VRMAPoseDataset,
    _extract_vrma_clip,
    project_skeleton_to_features,
    read_vrma_gltf,
)
from src.models.vrma_pose_net import VRMAPoseNet, compute_vrma_loss
from src.utils.rotation_utils import (
    enforce_quaternion_continuity,
    lookat_vector_to_quaternion_xyzw,
    matrix_to_quaternion_xyzw,
    matrix_to_rotation_6d,
    quaternion_to_matrix,
    rotation_6d_to_matrix,
)
from src.utils.vrm_skeleton import (
    ARKIT_52_NAMES,
    VRM_BONE_TO_IDX,
    VRM_EXPRESSION_PRESETS,
    VRM_HUMANOID_BONES,
    forward_kinematics_vrm,
)
from src.utils.vrma_exporter import export_to_vrma


def _random_rot6d(shape: tuple[int, ...], seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(*shape, 4, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True)
    m = quaternion_to_matrix(q)
    return matrix_to_rotation_6d(m)


def test_rotation_roundtrip_and_180_deg() -> None:
    torch.manual_seed(123)
    # Identity, random, and exact 180-degree rotations around X, Y, Z, and diagonals
    special_wxyz = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # identity
            [0.0, 1.0, 0.0, 0.0],  # 180 X
            [0.0, 0.0, 1.0, 0.0],  # 180 Y
            [0.0, 0.0, 0.0, 1.0],  # 180 Z
            [0.0, 1.0, 1.0, 0.0],  # 180 XY diagonal
            [0.0, 1.0, 0.0, 1.0],  # 180 XZ diagonal
            [0.0, 0.0, 1.0, 1.0],  # 180 YZ diagonal
        ],
        dtype=torch.float32,
    )
    special_wxyz = special_wxyz / special_wxyz.norm(dim=-1, keepdim=True)
    rand_wxyz = torch.randn(200, 4)
    rand_wxyz = rand_wxyz / rand_wxyz.norm(dim=-1, keepdim=True)
    all_wxyz = torch.cat([special_wxyz, rand_wxyz], dim=0)

    mats = quaternion_to_matrix(all_wxyz)
    d6 = matrix_to_rotation_6d(mats)
    mats_from_6d = rotation_6d_to_matrix(d6)
    assert torch.allclose(mats, mats_from_6d, atol=1e-4)

    q_xyzw = matrix_to_quaternion_xyzw(mats)
    q_wxyz_rt = torch.cat([q_xyzw[..., 3:4], q_xyzw[..., :3]], dim=-1)
    mats_rt = quaternion_to_matrix(q_wxyz_rt)
    assert torch.allclose(mats, mats_rt, atol=1e-4)

    # Check double-cover equivalence |dot(q, q_rt)| ~= 1
    dots = torch.abs((all_wxyz * q_wxyz_rt).sum(dim=-1))
    assert torch.all(dots > 1.0 - 1e-4)

    # Check lookAt shortest-arc including exact antiparallel [0, 0, -1]
    gazes = torch.tensor(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.3, -0.4, 0.8],
        ],
        dtype=torch.float32,
    )
    gazes = gazes / gazes.norm(dim=-1, keepdim=True)
    q_gaze_xyzw = lookat_vector_to_quaternion_xyzw(gazes)
    q_gaze_wxyz = torch.cat([q_gaze_xyzw[..., 3:4], q_gaze_xyzw[..., :3]], dim=-1)
    m_gaze = quaternion_to_matrix(q_gaze_wxyz)
    rotated_fwd = torch.matmul(m_gaze, torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(rotated_fwd, gazes, atol=1e-4)

    # Check hemisphere continuity enforcement
    raw_q = np.array(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.1, 0.0, -0.995],
            [0.0, -0.2, 0.0, 0.98],
        ],
        dtype=np.float32,
    )
    raw_q /= np.linalg.norm(raw_q, axis=-1, keepdims=True)
    cont_q = enforce_quaternion_continuity(raw_q)
    for t in range(1, len(cont_q)):
        assert np.dot(cont_q[t], cont_q[t - 1]) >= 0.0


def test_vrm_skeleton_fk_and_gradients() -> None:
    assert len(VRM_HUMANOID_BONES) == 55
    rot_6d = torch.zeros((2, 4, 55, 6), dtype=torch.float32)
    rot_6d[..., 0] = 1.0
    rot_6d[..., 4] = 1.0
    rot_6d.requires_grad_(True)

    pos = forward_kinematics_vrm(rot_6d)
    assert pos.shape == (2, 4, 55, 3)

    # Verify VRM 1.0 glTF handedness: +X is left, -X is right, Y-up
    hips = pos[0, 0, VRM_BONE_TO_IDX["hips"]]
    head = pos[0, 0, VRM_BONE_TO_IDX["head"]]
    left_hand = pos[0, 0, VRM_BONE_TO_IDX["leftHand"]]
    right_hand = pos[0, 0, VRM_BONE_TO_IDX["rightHand"]]
    left_idx_tip = pos[0, 0, VRM_BONE_TO_IDX["leftIndexDistal"]]
    right_idx_tip = pos[0, 0, VRM_BONE_TO_IDX["rightIndexDistal"]]

    assert torch.isclose(hips[1], torch.tensor(0.92), atol=1e-4)
    assert head[1] > hips[1]
    assert left_hand[0] > 0.5
    assert right_hand[0] < -0.5
    assert left_idx_tip[0] > left_hand[0]
    assert right_idx_tip[0] < right_hand[0]

    # Verify finite non-zero gradients flow back to rotations (including fingers)
    target = pos.detach() + 0.05
    loss = ((pos - target) ** 2).sum()
    loss.backward()
    assert rot_6d.grad is not None
    assert torch.isfinite(rot_6d.grad).all()
    assert rot_6d.grad[:, :, VRM_BONE_TO_IDX["leftUpperArm"]].abs().sum() > 0
    assert rot_6d.grad[:, :, VRM_BONE_TO_IDX["leftHand"]].abs().sum() > 0


def test_vrma_export_spec_and_roundtrip(tmp_path: Path) -> None:
    seq_len = 16
    rot_6d = _random_rot6d((seq_len, 55), seed=7)
    # Zero out eye bones since VRMA 1.0 uses lookAt instead of humanBones eyes
    for eye_name in ("leftEye", "rightEye"):
        rot_6d[:, VRM_BONE_TO_IDX[eye_name], :] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    root_trans = torch.linspace(0.0, 0.25, seq_len).unsqueeze(-1).repeat(1, 3)
    expr = torch.rand((seq_len, 52), dtype=torch.float32)
    gaze = torch.randn((seq_len, 3), dtype=torch.float32)
    gaze[:, 2] = 1.5
    gaze = gaze / gaze.norm(dim=-1, keepdim=True)

    out_anim = tmp_path / "anim.vrma"
    export_to_vrma(out_anim, rot_6d, root_translation=root_trans, expressions=expr, gaze=gaze, fps=30.0)
    raw = out_anim.read_bytes()
    assert raw[:4] == b"glTF"
    _ver, total_len = struct.unpack("<II", raw[4:12])
    assert total_len == len(raw)
    assert len(raw) % 4 == 0

    parsed = read_vrma_gltf(out_anim)
    assert parsed is not None
    gltf = parsed["gltf"]
    assert gltf["scene"] == 0
    assert "VRMC_vrm_animation" in gltf["extensionsUsed"]

    vrma_ext = gltf["extensions"]["VRMC_vrm_animation"]
    human_bones = vrma_ext["humanoid"]["humanBones"]
    assert "leftEye" not in human_bones
    assert "rightEye" not in human_bones
    assert "hips" in human_bones
    assert "leftHand" in human_bones
    assert "leftIndexDistal" in human_bones
    assert "lookAt" in vrma_ext
    assert "expressions" in vrma_ext
    assert set(vrma_ext["expressions"]["preset"].keys()) == set(VRM_EXPRESSION_PRESETS)

    # Check hierarchy has children
    hips_node = gltf["nodes"][human_bones["hips"]["node"]]
    assert "children" in hips_node and len(hips_node["children"]) >= 3

    # Check all accessors have min/max
    for acc in gltf["accessors"]:
        assert "min" in acc and "max" in acc

    # Roundtrip extract check
    clip = _extract_vrma_clip(out_anim, seq_len=seq_len, num_bones=55, fps=30.0, random_window=False)
    assert clip is not None
    rt_rot_mats = rotation_6d_to_matrix(torch.from_numpy(clip["rot_6d"]))
    orig_mats = rotation_6d_to_matrix(rot_6d)
    assert torch.allclose(rt_rot_mats, orig_mats, atol=1e-4)
    assert np.allclose(clip["root_trans"], root_trans.numpy(), atol=1e-4)
    assert clip["gaze"] is not None
    assert np.allclose(clip["gaze"], gaze.numpy(), atol=1e-4)

    # Single-frame static pose should duplicate to 2 keyframes (> 0 duration)
    out_pose = tmp_path / "pose.vrma"
    export_to_vrma(out_pose, rot_6d[:1], root_translation=root_trans[:1], expressions=expr[:1], gaze=gaze[:1], fps=30.0)
    parsed_pose = read_vrma_gltf(out_pose)
    assert parsed_pose is not None
    first_input_acc = parsed_pose["gltf"]["accessors"][0]
    assert first_input_acc["count"] == 2
    assert first_input_acc["max"][0] > first_input_acc["min"][0]


def test_dataset_geometric_pairing(tmp_path: Path) -> None:
    rot_a = _random_rot6d((16, 55), seed=11)
    rot_b = _random_rot6d((16, 55), seed=29)
    root_zero = np.zeros((16, 3), dtype=np.float32)
    arkit = np.zeros((16, 52), dtype=np.float32)

    cam_front = np.tile(np.array([[0.6, 0.0, 0.0, 0.0, 0.5, 16.0 / 9.0]], dtype=np.float32), (16, 1))
    cam_side = np.tile(np.array([[0.6, 0.0, 1.1, 0.0, 0.5, 16.0 / 9.0]], dtype=np.float32), (16, 1))

    f_front_a = project_skeleton_to_features(rot_a.numpy(), root_zero, cam_front, arkit, {}, is_train=False)
    f_side_a = project_skeleton_to_features(rot_a.numpy(), root_zero, cam_side, arkit, {}, is_train=False)
    f_front_b = project_skeleton_to_features(rot_b.numpy(), root_zero, cam_front, arkit, {}, is_train=False)

    # Changing camera yaw must move projected body landmarks
    assert np.abs(f_front_a[:, :132] - f_side_a[:, :132]).max() > 0.05
    # Changing pose must move projected body landmarks
    assert np.abs(f_front_a[:, :132] - f_front_b[:, :132]).max() > 0.05

    # Load real .vrma through VRMAPoseDataset
    export_to_vrma(tmp_path / "sample.vrma", rot_a, fps=30.0)
    with open(REPO_ROOT / "configs" / "train_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = VRMAPoseDataset(tmp_path, cfg, split="train", dry_run=False)
    assert len(ds.samples) == 1
    item = ds[0]
    for key, tensor in item.items():
        assert torch.isfinite(tensor).all(), f"Non-finite values in {key}"
    assert item["features"].shape == (16, 33 * 4 + 42 * 3 + 52 + 6)
    assert item["target_rot6d"].shape == (16, 55, 6)


def test_model_learning_and_long_sequence() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    input_dim = 33 * 4 + 42 * 3 + 52 + 6
    model = VRMAPoseNet(
        input_dim=input_dim,
        hidden_dim=128,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        num_vrm_bones=55,
        num_expressions=52,
        gaze_dim=3,
        max_seq_len=128,
    )

    # Verify T=1, T=16, and T=200 (interpolated positional embeddings)
    for t in (1, 16, 200):
        out = model(torch.randn(2, t, input_dim))
        assert out["rot6d"].shape == (2, t, 55, 6)
        assert out["expressions"].shape == (2, t, 52)
        assert out["gaze"].shape == (2, t, 3)

    # Verify overfitting a single fixed batch drops loss strictly
    with open(REPO_ROOT / "configs" / "train_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = VRMAPoseDataset(REPO_ROOT / "data", cfg, split="train", dry_run=True)
    items = [ds[i] for i in range(4)]
    batch = {k: torch.stack([it[k] for it in items], dim=0) for k in items[0]}
    weights = cfg["loss_weights"]

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(25):
        opt.zero_grad()
        preds = model(batch["features"])
        loss, _ = compute_vrma_loss(preds, batch, weights)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0] * 0.5, f"Expected strong decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"


def test_download_datasets_helpers(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert not has_dataset_files(empty_dir)

    docs_only = tmp_path / "docs_only"
    docs_only.mkdir()
    (docs_only / "README.md").write_text("hello", encoding="utf-8")
    (docs_only / "LICENSE.txt").write_text("mit", encoding="utf-8")
    hidden = docs_only / ".cache"
    hidden.mkdir()
    (hidden / "meta.json").write_text("{}", encoding="utf-8")
    assert not has_dataset_files(docs_only)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    (real_dir / "clip.vrma").write_bytes(b"glTF")
    assert has_dataset_files(real_dir)

    parquet_dir = tmp_path / "pq"
    parquet_dir.mkdir()
    (parquet_dir / "train.parquet").write_bytes(b"PAR1")
    assert has_dataset_files(parquet_dir)

    with open(REPO_ROOT / "configs" / "train_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert len(cfg["datasets"]) >= 10
    for name, spec in cfg["datasets"].items():
        assert "/" in spec["repo_id"], name
        assert spec["tier"] in {"light", "medium", "full"}, name


def test_train_dry_run_resume_and_infer_e2e(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    out_vrma = tmp_path / "pred.vrma"

    cfg_path = tmp_path / "tiny_config.yaml"
    with open(REPO_ROOT / "configs" / "train_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["model"]["hidden_dim"] = 64
    cfg["model"]["num_layers"] = 2
    cfg["model"]["num_heads"] = 4
    cfg["training"]["warmup_epochs"] = 1
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)

    # 1. Dry-run training (2 epochs)
    r1 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "train.py"),
            "--config",
            str(cfg_path),
            "--dry-run",
            "--batch-size",
            "32",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert (ckpt_dir / "best.pt").exists(), r1.stdout + r1.stderr
    assert (ckpt_dir / "last.pt").exists()

    ckpt2 = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt2["epoch"] == 2
    assert "scheduler_state_dict" in ckpt2
    assert np.isfinite(ckpt2["best_val_loss"])

    # 2. Resume to epoch 3
    r2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "train.py"),
            "--config",
            str(cfg_path),
            "--dry-run",
            "--resume",
            str(ckpt_dir / "last.pt"),
            "--epochs",
            "3",
            "--batch-size",
            "32",
            "--checkpoint-dir",
            str(ckpt_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Reanudado desde" in r2.stdout
    ckpt3 = torch.load(ckpt_dir / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt3["epoch"] == 3

    # 3. Inference synthetic-test export
    r3 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "infer.py"),
            "--checkpoint",
            str(ckpt_dir / "best.pt"),
            "--output",
            str(out_vrma),
            "--synthetic-test",
            "--fps",
            "30",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_vrma.exists(), r3.stdout + r3.stderr
    parsed = read_vrma_gltf(out_vrma)
    assert parsed is not None
    ext = parsed["gltf"]["extensions"]["VRMC_vrm_animation"]
    assert "lookAt" in ext
    assert "expressions" in ext
    assert len(ARKIT_52_NAMES) == 52
