"""Automatic dataset downloader from Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import yaml
from huggingface_hub import snapshot_download

TIER_ORDER = {"light": 0, "medium": 1, "full": 2}
DATA_EXTENSIONS = frozenset(
    {
        ".vrma",
        ".bvh",
        ".npz",
        ".npy",
        ".parquet",
        ".json",
        ".csv",
        ".fbx",
        ".mp4",
        ".zip",
        ".tar",
        ".gz",
        ".zst",
    }
)


def has_dataset_files(dataset_dir: Path) -> bool:
    """Check whether a dataset directory contains real data files (ignoring docs/hidden dirs)."""
    if not dataset_dir.exists():
        return False
    for p in dataset_dir.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(dataset_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        name_lower = p.name.lower()
        if name_lower.startswith("readme") or name_lower.startswith("license"):
            continue
        if p.suffix.lower() in DATA_EXTENSIONS:
            return True
    return False


def ensure_datasets(
    config: Dict[str, Any],
    tier_override: str | None = None,
    force: bool = False,
) -> Dict[str, Path]:
    """Ensure all configured datasets up to the selected tier exist locally.

    If a dataset directory is missing or contains no data files, it is downloaded
    automatically from Hugging Face Hub using ``snapshot_download``.
    """
    data_cfg = config.get("data", {})
    root_dir = Path(data_cfg.get("root_dir", "./data"))
    root_dir.mkdir(parents=True, exist_ok=True)

    selected_tier = tier_override or data_cfg.get("download_tier", "light")
    max_tier_level = TIER_ORDER.get(selected_tier, 0)

    datasets_cfg = config.get("datasets", {})
    resolved_paths: Dict[str, Path] = {}

    for name, spec in datasets_cfg.items():
        ds_tier = spec.get("tier", "light")
        if TIER_ORDER.get(ds_tier, 0) > max_tier_level:
            continue

        repo_id = spec["repo_id"]
        allow_patterns: List[str] | None = spec.get("allow_patterns")
        target_dir = root_dir / name
        resolved_paths[name] = target_dir

        if not force and has_dataset_files(target_dir):
            print(f"[datasets] '{name}' ya existe en {target_dir}, omitiendo descarga.")
            continue

        print(f"[datasets] Descargando '{name}' ({repo_id}) [tier={ds_tier}] -> {target_dir}")
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                local_dir=str(target_dir),
                allow_patterns=allow_patterns,
            )
            print(f"[datasets] '{name}' descargado correctamente.")
        except Exception as exc:
            print(
                f"[datasets] AVISO: No se pudo descargar '{name}' ({repo_id}): {exc}\n"
                "           Si es un dataset gated/con licencia, inicia sesión con `hf auth login` "
                "y acepta los términos en Hugging Face."
            )

    return resolved_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Descarga automática de datasets para VRMAPoseNet")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--tier", type=str, choices=["light", "medium", "full"], default=None)
    parser.add_argument("--force", action="store_true", help="Forzar re-descarga aunque existan archivos")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    ensure_datasets(config, tier_override=args.tier, force=args.force)


if __name__ == "__main__":
    main()
