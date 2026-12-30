# VRMA Pose Net

Red neuronal híbrida para convertir **imágenes o videos** en poses y animaciones **`.vrma` (VRMC_vrm_animation 1.0)** listas para tu *game engine*, capturando:

- Pose corporal completa (55 huesos estándar VRM Humanoid en rotación continua 6D, convención glTF Y-up `+X` izquierda / `-X` derecha).
- Manos y dedos articulados (pérdida de *Forward Kinematics* sobre los 55 huesos).
- Expresiones faciales (52 canales ARKit exportados a los 14 presets estándar de VRM 1.0).
- Dirección de la mirada (`lookAt` 3D exportado fuera de `humanoid.humanBones`).
- Corrección de orientación y perspectiva respecto a la cámara (proyección pinhole 3D→2D virtual durante entrenamiento).

## Estructura del proyecto

```text
vrma-pose-net/
├── configs/
│   └── train_config.yaml        # Hiperparámetros, tiers de descarga y pesos de pérdida
├── src/
│   ├── data/
│   │   ├── download_datasets.py # Descarga automática desde Hugging Face si faltan datos
│   │   └── vrma_dataset.py      # Carga de .vrma + proyección cámara 3D→2D y aumentación
│   ├── models/
│   │   └── vrma_pose_net.py     # Transformer + cabezas 6D/ARKit/Gaze + FK Loss (55 huesos)
│   └── utils/
│       ├── vrm_skeleton.py      # Jerarquía VRM 1.0, ARKit-52 -> presets VRM y FK 55 huesos
│       ├── rotation_utils.py    # Shepperd 4-branch, 6D <-> matriz <-> quat, continuidad, lookAt
│       └── vrma_exporter.py     # Exportador VRMC_vrm_animation 1.0 con jerarquía y expresiones
├── tests/
│   └── test_pipeline.py         # Suite de validación end-to-end
├── train.py                     # Entrenamiento (autodescarga + warmup/cosine + checkpoints)
├── infer.py                     # Inferencia imagen/video -> archivo .vrma (ventanas deslizantes)
└── requirements.txt
```

## Uso rápido

```bash
pip install -r requirements.txt

# Entrenar (si ./data está vacío o incompleto, descarga automáticamente el tier configurado)
python train.py --config configs/train_config.yaml

# Cambiar tier de descarga (light | medium | full)
python train.py --config configs/train_config.yaml --tier medium

# Reanudar desde un checkpoint guardado
python train.py --config configs/train_config.yaml --resume checkpoints/last.pt

# Prueba rápida sin descargar datasets grandes
python train.py --config configs/train_config.yaml --dry-run

# Inferencia sobre imagen/video real (o prueba sintética de exportación)
python infer.py --input video.mp4 --checkpoint checkpoints/best.pt --output outputs/pose.vrma
python infer.py --synthetic-test --checkpoint checkpoints/best.pt --output outputs/test.vrma

# Ejecutar tests de validación
pytest -v tests/test_pipeline.py
```
