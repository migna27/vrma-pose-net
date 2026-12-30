# VRMA Pose Net

Red neuronal híbrida para convertir **imágenes o videos** en poses y animaciones **`.vrma` (VRM Animation)** listas para tu *game engine*, capturando:

- Pose corporal completa (55 huesos estándar VRM Humanoid en rotación continua 6D).
- Manos y dedos articulados.
- Expresiones faciales (52 canales ARKit / VRM Expressions).
- Dirección de la mirada (`lookAt` 3D).
- Corrección de orientación y perspectiva respecto a la cámara (para evitar roturas al girar o en ángulos picados/contrapicados).

## Estructura del proyecto

```text
vrma-pose-net/
├── configs/
│   └── train_config.yaml       # Hiperparámetros, tiers de descarga y pesos de pérdida
├── src/
│   ├── data/
│   │   ├── download_datasets.py # Descarga automática desde Hugging Face si faltan datos
│   │   └── vrma_dataset.py      # Carga de .vrma / .bvh / .npz + proyección cámara 2D↔3D
│   ├── models/
│   │   └── vrma_pose_net.py     # Backbone Transformer + cabezas 6D/ARKit/Gaze + FK Loss
│   └── utils/
│       ├── rotation_utils.py    # Rotaciones 6D <-> Matrices <-> Quaternions
│       └── vrma_exporter.py     # Exportador directo a archivo .vrma (glTF VRMC_vrm_animation)
├── train.py                     # Script principal (autodescarga + entrenamiento + checkpoints)
├── infer.py                     # Inferencia imagen/video -> archivo .vrma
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

# Prueba rápida de arquitectura sin descargar datasets grandes
python train.py --config configs/train_config.yaml --dry-run
```
