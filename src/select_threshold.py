"""Calibrate confidence threshold on the validation split ONLY.

Runs models/final.pt on dataset/images/val, matches predictions against ground-truth
labels by class and IoU >= 0.5 across a grid of confidence thresholds, writes the
sweep table to docs/val-threshold-sweep.txt, and saves the selected threshold to
models/conf.txt.

Usage:
    python src/select_threshold.py
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "runs" / "yolo_config").resolve()))

from PIL import Image
from ultralytics import YOLO

VAL_IMAGES = ROOT / "dataset" / "images" / "val"
VAL_LABELS = ROOT / "dataset" / "labels" / "val"
MODEL_PATH = ROOT / "models" / "final.pt"
CONF_OUT = ROOT / "models" / "conf.txt"
SWEEP_OUT = ROOT / "docs" / "val-threshold-sweep.txt"

CLASS_NAMES = {0: "Ambulance", 1: "Bus", 2: "Car", 3: "Motorcycle", 4: "Truck"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_gt_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        cx, cy, w, h = (float(v) for v in parts[1:])
        x1 = (cx - w / 2) * width
        y1 = (cy - h / 2) * height
        x2 = (cx + w / 2) * width
        y2 = (cy + h / 2) * height
        boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_image(
    gt_boxes: list[tuple[int, float, float, float, float]],
    pred_boxes: list[tuple[int, float, float, float, float, float]],
    iou_thr: float = 0.5,
) -> tuple[Counter, Counter, Counter]:
    """Greedy class-aware matching sorted by confidence descending."""
    tp_cls: Counter = Counter()
    fp_cls: Counter = Counter()
    fn_cls: Counter = Counter()

    matched_gt: set[int] = set()
    sorted_preds = sorted(pred_boxes, key=lambda x: x[5], reverse=True)

    for p_cls, px1, py1, px2, py2, _conf in sorted_preds:
        best_iou = 0.0
        best_idx = -1
        for idx, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
            if idx in matched_gt or g_cls != p_cls:
                continue
            iou = box_iou((px1, py1, px2, py2), (gx1, gy1, gx2, gy2))
            if iou >= iou_thr and iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx >= 0:
            matched_gt.add(best_idx)
            tp_cls[p_cls] += 1
        else:
            fp_cls[p_cls] += 1

    for idx, (g_cls, *_coords) in enumerate(gt_boxes):
        if idx not in matched_gt:
            fn_cls[g_cls] += 1

    return tp_cls, fp_cls, fn_cls


def read_train_imgsz() -> int:
    cfg = ROOT / "models" / "train_config.txt"
    if cfg.exists():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            if line.startswith("imgsz:"):
                return int(line.split(":", 1)[1].strip())
    return 192


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep confidence thresholds on val split.")
    parser.add_argument("--imgsz", type=int, default=read_train_imgsz())
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}. Run `python src/train.py` first.")

    model = YOLO(str(MODEL_PATH))
    val_imgs = sorted(p for p in VAL_IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)

    # Run inference once at low conf=0.05 then filter in memory for fast, exact threshold sweep
    cached = []
    for img_path in val_imgs:
        with Image.open(img_path) as im:
            w, h = im.size
        gt = load_gt_boxes(VAL_LABELS / f"{img_path.stem}.txt", w, h)
        res = model.predict(str(img_path), conf=0.05, imgsz=args.imgsz, verbose=False)[0]
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            cls_ids = res.boxes.cls.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
                preds.append((int(c), float(x1), float(y1), float(x2), float(y2), float(cf)))
        cached.append((img_path, gt, preds))

    thresholds = [round(0.15 + 0.05 * i, 2) for i in range(12)]  # 0.15 .. 0.70
    rows = []
    best_row = None

    for thr in thresholds:
        tp_all, fp_all, fn_all = Counter(), Counter(), Counter()
        for _img_path, gt, preds in cached:
            kept = [p for p in preds if p[5] >= thr]
            tp_c, fp_c, fn_c = match_image(gt, kept, iou_thr=args.iou)
            tp_all.update(tp_c)
            fp_all.update(fp_c)
            fn_all.update(fn_c)
        tp = sum(tp_all.values())
        fp = sum(fp_all.values())
        fn = sum(fn_all.values())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        amb_tp, amb_fn = tp_all[0], fn_all[0]
        amb_rec = amb_tp / (amb_tp + amb_fn) if (amb_tp + amb_fn) > 0 else 0.0
        row = {
            "conf": thr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "amb_recall": amb_rec,
        }
        rows.append(row)
        # Choose threshold maximizing F1 on val (tie-break: higher recall for safety/counting)
        if best_row is None or (row["f1"], row["recall"]) > (best_row["f1"], best_row["recall"]):
            best_row = row

    assert best_row is not None
    CONF_OUT.parent.mkdir(parents=True, exist_ok=True)
    CONF_OUT.write_text(f"{best_row['conf']:.2f}\n", encoding="utf-8")

    lines = [
        f"=== VALIDATION THRESHOLD SWEEP (n={len(val_imgs)} images, imgsz={args.imgsz}, IoU>={args.iou}) ===",
        f"{'conf':>6} | {'TP':>5} {'FP':>5} {'FN':>5} | {'Precision':>9} {'Recall':>8} {'F1':>8} | {'Amb_Rec':>8}",
        "-" * 72,
    ]
    for r in rows:
        mark = "  <-- SELECTED" if r["conf"] == best_row["conf"] else ""
        lines.append(
            f"{r['conf']:6.2f} | {r['tp']:5d} {r['fp']:5d} {r['fn']:5d} | "
            f"{r['precision']:9.3f} {r['recall']:8.3f} {r['f1']:8.3f} | {r['amb_recall']:8.3f}{mark}"
        )
    lines.append("")
    lines.append(
        f"Selected threshold saved to models/conf.txt: {best_row['conf']:.2f} "
        f"(val Precision={best_row['precision']:.3f}, Recall={best_row['recall']:.3f}, F1={best_row['f1']:.3f})"
    )

    SWEEP_OUT.parent.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines) + "\n"
    SWEEP_OUT.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
