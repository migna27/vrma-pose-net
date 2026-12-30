"""Inference script: Image or Video -> MediaPipe landmarks -> VRMAPoseNet -> VRMA 1.0 file."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.models.vrma_pose_net import VRMAPoseNet
from src.utils.vrm_skeleton import ARKIT_52_NAMES
from src.utils.vrma_exporter import export_to_vrma


def _remap_mediapipe_blendshapes_to_arkit52(blendshape_categories: List) -> np.ndarray:
    """Remap MediaPipe FaceLandmarker blendshapes by name to canonical ARKit-52 order."""
    scores = {cat.category_name: float(cat.score) for cat in blendshape_categories}
    out = np.zeros((len(ARKIT_52_NAMES),), dtype=np.float32)
    for i, name in enumerate(ARKIT_52_NAMES):
        out[i] = scores.get(name, 0.0)
    return np.clip(out, 0.0, 1.0)


def extract_features_from_media(
    media_path: Path,
    max_frames: int | None = None,
    face_landmarker_model: Path | None = None,
) -> tuple[torch.Tensor, float]:
    """Extract per-frame features ``(1, T, feat_dim)`` and video FPS using OpenCV + MediaPipe."""
    if not media_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de entrada: {media_path}")

    try:
        import cv2
        import mediapipe as mp
    except ImportError as exc:
        raise RuntimeError(
            "Para inferencia sobre imágenes/videos reales instala `opencv-python` y `mediapipe` "
            "(o ejecuta con `--synthetic-test` para probar la exportación)."
        ) from exc

    frames: List[np.ndarray] = []
    detected_fps = 30.0

    # Try image read first for common still extensions, else VideoCapture
    if media_path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
        img = cv2.imread(str(media_path))
        if img is None:
            raise ValueError(f"No se pudo leer la imagen: {media_path}")
        frames = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB)]
    else:
        cap = cv2.VideoCapture(str(media_path))
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video o imagen: {media_path}")
        cap_fps = cap.get(cv2.CAP_PROP_FPS)
        if cap_fps and cap_fps > 1.0:
            detected_fps = float(cap_fps)
        while cap.isOpened():
            if max_frames is not None and len(frames) >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()

    if not frames:
        raise ValueError(f"El archivo no contiene frames legibles: {media_path}")

    h, w = frames[0].shape[:2]
    aspect = float(w) / float(max(h, 1))

    # Optional FaceLandmarker (Tasks API) for ARKit-52 blendshapes
    face_landmarker = None
    if face_landmarker_model is not None and face_landmarker_model.exists():
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(face_landmarker_model)),
            output_face_blendshapes=True,
            num_faces=1,
        )
        face_landmarker = mp_vision.FaceLandmarker.create_from_options(opts)

    holistic = mp.solutions.holistic.Holistic(static_image_mode=len(frames) == 1)
    feats: List[np.ndarray] = []
    try:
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

            arkit = np.zeros((len(ARKIT_52_NAMES),), dtype=np.float32)
            if face_landmarker is not None:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                f_res = face_landmarker.detect(mp_img)
                if f_res.face_blendshapes:
                    arkit = _remap_mediapipe_blendshapes_to_arkit52(f_res.face_blendshapes[0])

            cam = np.array([0.55, 0.0, 0.0, 0.0, 0.5, aspect], dtype=np.float32)
            feats.append(np.concatenate([body.ravel(), hands.ravel(), arkit, cam]))
    finally:
        holistic.close()
        if face_landmarker is not None:
            face_landmarker.close()

    return torch.from_numpy(np.stack(feats, axis=0)).unsqueeze(0), detected_fps


def predict_sliding_window(
    model: VRMAPoseNet,
    features: torch.Tensor,
    window_size: int = 128,
    stride: int = 64,
) -> Dict[str, torch.Tensor]:
    """Run model over arbitrarily long sequences with overlapping window blending."""
    batch_size, total_t, _ = features.shape
    if total_t <= window_size:
        return model(features)

    device = features.device
    accum: Dict[str, torch.Tensor] = {}
    weights = torch.zeros((1, total_t, 1), device=device, dtype=features.dtype)

    starts = list(range(0, total_t - window_size + 1, max(1, stride)))
    if starts[-1] != total_t - window_size:
        starts.append(total_t - window_size)

    # Smooth triangular blending window (minimum 0.1 at edges)
    ramp = torch.linspace(0.1, 1.0, steps=(window_size + 1) // 2, device=device, dtype=features.dtype)
    if window_size % 2 == 0:
        win_w = torch.cat([ramp, ramp.flip(0)], dim=0)
    else:
        win_w = torch.cat([ramp, ramp[:-1].flip(0)], dim=0)
    win_w = win_w.view(1, window_size, 1)

    for s in starts:
        e = s + window_size
        out = model(features[:, s:e, :])
        for key, val in out.items():
            if key not in accum:
                accum[key] = torch.zeros((batch_size, total_t, *val.shape[2:]), device=device, dtype=val.dtype)
            w_view = win_w.view(1, window_size, *([1] * (val.ndim - 2)))
            accum[key][:, s:e] += val * w_view
        weights[:, s:e] += win_w

    blended: Dict[str, torch.Tensor] = {}
    for key, val in accum.items():
        w_view = weights.view(1, total_t, *([1] * (val.ndim - 2))).clamp(min=1e-8)
        blended[key] = val / w_view

    blended["gaze"] = torch.nn.functional.normalize(blended["gaze"], dim=-1, eps=1e-8)
    return blended


def main() -> None:
    parser = argparse.ArgumentParser(description="Export image/video pose to VRMA 1.0")
    parser.add_argument("--input", type=str, default=None, help="Input image or video path")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pt")
    parser.add_argument("--output", type=str, default="outputs/predicted.vrma")
    parser.add_argument("--fps", type=float, default=None, help="Override output FPS (default: detected or 30)")
    parser.add_argument("--face-model", type=str, default=None, help="Optional MediaPipe face_landmarker.task path")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on decoded video frames")
    parser.add_argument("--synthetic-test", action="store_true", help="Run export test with synthetic input tensor")
    parser.add_argument("--include-custom-arkit", action="store_true", help="Include raw 52 ARKit custom channels")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No se encontró el checkpoint: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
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

    if args.synthetic_test:
        seq_len = int(cfg.get("data", {}).get("sequence_length", 16))
        feats = torch.zeros((1, seq_len, input_dim), dtype=torch.float32, device=device)
        feats[..., -6] = 0.55          # fov_norm
        feats[..., -2] = 0.5           # dist_norm
        feats[..., -1] = 16.0 / 9.0    # aspect
        detected_fps = 30.0
    else:
        if not args.input:
            raise ValueError("Debes indicar `--input <ruta>` o usar `--synthetic-test`.")
        face_model = Path(args.face_model) if args.face_model else None
        feats, detected_fps = extract_features_from_media(
            Path(args.input),
            max_frames=args.max_frames,
            face_landmarker_model=face_model,
        )
        feats = feats.to(device)

    out_fps = float(args.fps) if args.fps is not None else detected_fps
    with torch.no_grad():
        preds = predict_sliding_window(model, feats, window_size=model.max_seq_len)

    out_path = export_to_vrma(
        args.output,
        rot_6d=preds["rot6d"][0],
        root_translation=preds["root_trans"][0],
        expressions=preds["expressions"][0],
        gaze=preds["gaze"][0],
        fps=out_fps,
        include_custom_arkit=args.include_custom_arkit,
    )
    print(f"[infer] Archivo VRMA 1.0 exportado en: {out_path} ({preds['rot6d'].shape[1]} frames @ {out_fps:.1f} fps)")


if __name__ == "__main__":
    main()
