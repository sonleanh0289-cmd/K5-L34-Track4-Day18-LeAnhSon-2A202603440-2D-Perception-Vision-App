"""Fine-tune YOLO on the prepared vehicle detection dataset.

Copies training logs to docs/train-log.csv and best weights to models/final.pt
so they survive outside gitignored runs/.

Usage:
    python src/train.py
    python src/train.py --epochs 15 --imgsz 320 --batch 8
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "runs" / "yolo_config").resolve()))

import torch
from ultralytics import YOLO

DATA_YAML = ROOT / "dataset" / "data.yaml"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def main() -> None:
    has_cuda = torch.cuda.is_available()
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on dataset/data.yaml.")
    parser.add_argument("--model", default="yolo26n.pt", help="Pretrained checkpoint (default: yolo26n.pt)")
    parser.add_argument("--epochs", type=int, default=30 if has_cuda else 10)
    parser.add_argument("--imgsz", type=int, default=640 if has_cuda else 192)
    parser.add_argument("--batch", type=int, default=16 if has_cuda else 8)
    parser.add_argument("--device", default="0" if has_cuda else "cpu")
    parser.add_argument("--workers", type=int, default=2 if has_cuda else 0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", default="vehicle_det")
    args = parser.parse_args()

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing {DATA_YAML}. Run `python src/prepare_dataset.py` first.")

    print(
        f"Starting fine-tune: model={args.model}, device={args.device}, "
        f"epochs={args.epochs}, imgsz={args.imgsz}, batch={args.batch}, seed={args.seed}"
    )
    t0 = time.perf_counter()
    model = YOLO(args.model)
    model.train(
        data=str(DATA_YAML.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        seed=args.seed,
        project=str((ROOT / "runs" / "detect").resolve()),
        name=args.name,
        exist_ok=True,
    )
    elapsed = time.perf_counter() - t0
    save_dir = Path(model.trainer.save_dir)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    best_pt = save_dir / "weights" / "best.pt"
    results_csv = save_dir / "results.csv"
    if not best_pt.exists():
        raise FileNotFoundError(f"Expected best weights at {best_pt}")

    shutil.copy2(best_pt, MODELS_DIR / "final.pt")
    if results_csv.exists():
        shutil.copy2(results_csv, DOCS_DIR / "train-log.csv")

    meta_lines = [
        f"model: {args.model}",
        f"device: {args.device}",
        f"epochs: {args.epochs}",
        f"imgsz: {args.imgsz}",
        f"batch: {args.batch}",
        f"seed: {args.seed}",
        f"elapsed_sec: {elapsed:.1f}",
        f"save_dir: {save_dir}",
        f"weights_mb: {(MODELS_DIR / 'final.pt').stat().st_size / 1e6:.2f}",
    ]
    (MODELS_DIR / "train_config.txt").write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    print("\n=== TRAINING COMPLETE ===")
    print("\n".join(meta_lines))
    print(f"Saved weights -> {MODELS_DIR / 'final.pt'}")
    print(f"Saved log     -> {DOCS_DIR / 'train-log.csv'}")


if __name__ == "__main__":
    main()
