"""Run a reproducible CNN or EfficientNet-B0 training experiment."""

import argparse
import json
import os
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from paddy_doctor.data import PROJECT_ROOT
from paddy_doctor.models import PaddyClassifier
from paddy_doctor.training_data import IMAGE_SIZE, PaddyDataModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cnn", "efficientnet_b0"), required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs and batch-size must be positive; num-workers >= 0")
    if not 0 < args.val_fraction < 1:
        raise ValueError("val-fraction must be between 0 and 1")
    if args.pretrained and args.model != "efficientnet_b0":
        raise ValueError("--pretrained is only supported for efficientnet_b0")
    if args.learning_rate is not None and args.learning_rate <= 0:
        raise ValueError("learning-rate must be positive")
    if args.weight_decay < 0:
        raise ValueError("weight-decay must be nonnegative")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    L.seed_everything(args.seed, workers=True)
    data = PaddyDataModule(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    data.prepare_data()
    data.setup("fit")
    learning_rate = (
        args.learning_rate
        if args.learning_rate is not None
        else (1e-4 if args.model == "efficientnet_b0" else 1e-3)
    )
    model = PaddyClassifier(
        model_name=args.model,
        classes=data.classes,
        learning_rate=learning_rate,
        weight_decay=args.weight_decay,
        pretrained=args.pretrained,
        initialize_from_weights=args.pretrained,
    )
    run_dir = args.output_dir / args.model
    checkpoint = ModelCheckpoint(
        dirpath=run_dir / "checkpoints",
        filename="epoch{epoch:02d}-acc{val_acc:.4f}",
        monitor="val_acc",
        mode="max",
        save_top_k=1,
        save_last=True,
        auto_insert_metric_name=False,
    )
    trainer = L.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else "32-true",
        deterministic=True,
        logger=CSVLogger(save_dir=run_dir, name="logs"),
        callbacks=[checkpoint],
        default_root_dir=run_dir,
    )
    trainer.fit(model, datamodule=data)
    summary = {
        "model": args.model,
        "pretrained": args.pretrained,
        "seed": args.seed,
        "classes": data.classes,
        "train_samples": len(data.train_set),
        "val_samples": len(data.val_set),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "val_fraction": args.val_fraction,
        "image_size": IMAGE_SIZE,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "learning_rate": learning_rate,
        "weight_decay": args.weight_decay,
        "best_val_acc": float(checkpoint.best_model_score),
        "best_checkpoint": checkpoint.best_model_path,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
