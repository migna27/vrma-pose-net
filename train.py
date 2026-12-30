"""Main training script for VRMAPoseNet with auto-download, LR scheduling, and checkpointing."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.download_datasets import ensure_datasets
from src.data.vrma_dataset import VRMAPoseDataset
from src.models.vrma_pose_net import VRMAPoseNet, compute_vrma_loss


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    warmup = max(0, min(warmup_epochs, max(0, total_epochs - 1)))
    if warmup == 0:
        return CosineAnnealingLR(optimizer, T_max=max(1, total_epochs), eta_min=1e-6)
    sched_warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup)
    sched_cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_epochs - warmup), eta_min=1e-6)
    return SequentialLR(optimizer, schedulers=[sched_warmup, sched_cosine], milestones=[warmup])


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    best_val_loss: float,
    config: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "config": config,
        },
        path,
    )


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_weights: Dict[str, float],
    device: torch.device,
) -> float:
    model.eval()
    total_loss = 0.0
    steps = 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            preds = model(batch["features"])
            loss, _ = compute_vrma_loss(preds, batch, loss_weights)
            total_loss += float(loss.item())
            steps += 1
    return total_loss / max(1, steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train VRMAPoseNet (auto-downloads datasets if missing)")
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    parser.add_argument("--tier", type=str, choices=["light", "medium", "full"], default=None)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epoch count")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory")
    parser.add_argument("--dry-run", action="store_true", help="Run 2 synthetic epochs without downloading")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    set_seed(int(config.get("seed", 42)))

    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})
    loss_weights = config.get("loss_weights", {})

    # 1. Auto-download datasets if missing
    if not args.dry_run and data_cfg.get("auto_download", True):
        print("[train] Verificando datasets locales...")
        ensure_datasets(config, tier_override=args.tier)

    # 2. Build Datasets & Loaders
    data_root = data_cfg.get("root_dir", "./data")
    train_ds = VRMAPoseDataset(data_root, config, split="train", dry_run=args.dry_run)
    val_ds = VRMAPoseDataset(data_root, config, split="val", dry_run=args.dry_run)

    batch_size = args.batch_size or int(train_cfg.get("batch_size", 64))
    num_workers = 0 if args.dry_run else int(data_cfg.get("num_workers", 4))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # 3. Build Model
    input_dim = (
        int(model_cfg.get("pose_landmarks", 33)) * 4
        + int(model_cfg.get("hand_landmarks", 42)) * 3
        + int(model_cfg.get("face_arkit_dim", 52))
        + int(model_cfg.get("camera_meta_dim", 6))
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("learning_rate", 3e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )

    epochs = args.epochs if args.epochs is not None else (2 if args.dry_run else int(train_cfg.get("epochs", 100)))
    warmup_epochs = int(train_cfg.get("warmup_epochs", 5))
    scheduler = build_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup_epochs)

    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_amp else None

    start_epoch = 1
    best_val_loss = float("inf")
    resume_path = args.resume or train_cfg.get("resume_from")
    if resume_path and Path(resume_path).exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[train] Reanudado desde {resume_path} (época {start_epoch - 1})")

    ckpt_dir = Path(args.checkpoint_dir or train_cfg.get("checkpoint_dir", "./checkpoints"))
    save_every = int(train_cfg.get("save_every_epochs", 5))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    print(f"[train] Dispositivo: {device} | Muestras train: {len(train_ds)} | val: {len(val_ds)}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                preds = model(batch["features"])
                loss, metrics = compute_vrma_loss(preds, batch, loss_weights)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            running_loss += metrics["total"]
            pbar.set_postfix(loss=f"{metrics['total']:.4f}", fk=f"{metrics['fk3d']:.4f}")

        scheduler.step()
        train_loss = running_loss / max(1, len(train_loader))
        val_loss = evaluate(model, val_loader, loss_weights, device)
        cur_lr = scheduler.get_last_lr()[0]
        print(f"[Epoch {epoch:03d}/{epochs:03d}] lr={cur_lr:.2e} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

        save_checkpoint(ckpt_dir / "last.pt", model, optimizer, scheduler, epoch, best_val_loss, config)
        if is_best:
            save_checkpoint(ckpt_dir / "best.pt", model, optimizer, scheduler, epoch, best_val_loss, config)
            print(f"  -> Nuevo mejor checkpoint guardado en {ckpt_dir / 'best.pt'}")

        if epoch % save_every == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch:03d}.pt", model, optimizer, scheduler, epoch, best_val_loss, config)


if __name__ == "__main__":
    main()
