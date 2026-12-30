"""Inference script: Image or Video -> MediaPipe landmarks -> VRMAPoseNet -> .vrma file."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.models.vrma_pose_net import VRMAPoseNet
from src.utils.vrma_exporter import export_to_vrma


def extract_features_from_media(media_path: Path, seq_len: int = 16) -> torch.Tensor:
    """Placeholder/reference extractor using MediaPipe Holistic + FaceLandmarker.

    If MediaPipe or OpenCV are installed and a valid file is passed, frames are
    sampled; otherwise falls back to a neutral pose tensor for testing export.
    """
    feat_dim = 33 * 4 + 42 * 3 + 52 + 6
    try:
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(str(media_path))
        frames = []
        while cap.isOpened() and len(frames) < seq_len:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

        if not frames:
            img = cv2.imread(str(media_path))
            if img is not None:
                frames = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]

        if frames:
            holistic = mp.solutions.holistic.Holistic(static_image_mode=len(frames) == 1)
            feats = []
            for rgb in frames:
                res = holistic.process(rgb)
                body = np.zeros((33, 4), dtype=np.float32)
                if res.pose_landmarks:
                    for i, lm in enumerate(res.pose_landmarks.landmark[:33]):
                        body[i] = [lm.x, lm.y, lm.z, lm.visibility]
                hands = np.zeros((42, 3), dtype=np.float32)
                if res.left_hand_landmarks:
                    for i, lm in enumerate(res.left_hand_landmarks.landmark[:21]):
                        hands[i] = [lm.x, lm.y, lm.z]
                if res.right_hand_landmarks:
                    for i, lm in enumerate(res.right_hand_landmarks.landmark[:21]):
                        hands[21 + i] = [lm.x, lm.y, lm.z]
                arkit = np.zeros((52,), dtype=np.float32)
                cam = np.array([0.55, 0.0, 0.0, 0.0, 0.4, 16.0 / 9.0], dtype=np.float32)
                feats.append(np.concatenate([body.ravel(), hands.ravel(), arkit, cam]))
            holistic.close()
            return torch.from_numpy(np.stack(feats, axis=0)).unsqueeze(0)
    except Exception:
        pass

    return torch.zeros((1, seq_len, feat_dim), dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export image/video pose to .vrma")
    parser.add_argument("--input", type=str, required=True, help="Input image or video path")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--output", type=str, default="outputs/predicted.vrma")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})

    input_dim = (
        int(model_cfg.get("pose_landmarks", 33)) * 4
        + int(model_cfg.get("hand_landmarks", 42)) * 3
        + int(model_cfg.get("face_arkit_dim", 52))
        + int(model_cfg.get("camera_meta_dim", 6))
    )
    model = VRMAPoseNet(
        input_dim=input_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 512)),
        num_layers=int(model_cfg.get("num_layers", 6)),
        num_heads=int(model_cfg.get("num_heads", 8)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        num_vrm_bones=int(model_cfg.get("num_vrm_bones", 55)),
        num_expressions=int(model_cfg.get("num_expressions", 52)),
        gaze_dim=int(model_cfg.get("gaze_dim", 3)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    feats = extract_features_from_media(Path(args.input)).to(device)
    with torch.no_grad():
        preds = model(feats)

    out_path = export_to_vrma(
        args.output,
        rot_6d=preds["rot6d"][0],
        root_translation=preds["root_trans"][0],
        fps=args.fps,
    )
    print(f"[infer] Archivo .vrma exportado en: {out_path}")


if __name__ == "__main__":
    main()
