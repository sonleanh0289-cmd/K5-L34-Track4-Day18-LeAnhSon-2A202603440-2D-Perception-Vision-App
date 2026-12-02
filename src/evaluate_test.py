"""Run ONE honest evaluation on the held-out test split and export real error visuals.

Uses the locked model (models/final.pt) and locked validation threshold (models/conf.txt).
Writes full log to docs/test-metrics.txt and side-by-side GT vs Pred error images to docs/errors/.

Usage:
    python src/evaluate_test.py
"""
from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "runs" / "yolo_config").resolve()))

from PIL import Image, ImageDraw
from ultralytics import YOLO

from select_threshold import CLASS_NAMES, IMG_EXTS, box_iou, load_gt_boxes, read_train_imgsz

DATA_YAML = ROOT / "dataset" / "data.yaml"
TEST_IMAGES = ROOT / "dataset" / "images" / "test"
TEST_LABELS = ROOT / "dataset" / "labels" / "test"
MODEL_PATH = ROOT / "models" / "final.pt"
CONF_PATH = ROOT / "models" / "conf.txt"
METRICS_OUT = ROOT / "docs" / "test-metrics.txt"
ERRORS_DIR = ROOT / "docs" / "errors"

COLORS = {
    0: (239, 68, 68),
    1: (245, 158, 11),
    2: (37, 99, 235),
    3: (16, 185, 129),
    4: (139, 92, 246),
}


def analyze_image(
    gt_boxes: list[tuple[int, float, float, float, float]],
    pred_boxes: list[tuple[int, float, float, float, float, float]],
    iou_thr: float = 0.5,
) -> dict:
    tp_cls, fp_cls, fn_cls = Counter(), Counter(), Counter()
    matched_gt: set[int] = set()
    fp_details = []
    fn_details = []
    misclass = []

    sorted_preds = sorted(pred_boxes, key=lambda x: x[5], reverse=True)
    for p_cls, px1, py1, px2, py2, conf in sorted_preds:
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
            # Check if this FP overlaps a GT of a DIFFERENT class (classification confusion)
            wrong_cls_gt = None
            for idx, (g_cls, gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
                if g_cls != p_cls and box_iou((px1, py1, px2, py2), (gx1, gy1, gx2, gy2)) >= iou_thr:
                    wrong_cls_gt = g_cls
                    break
            if wrong_cls_gt is not None:
                misclass.append((CLASS_NAMES[wrong_cls_gt], CLASS_NAMES[p_cls], conf))
            fp_details.append((CLASS_NAMES[p_cls], conf))

    for idx, (g_cls, *_coords) in enumerate(gt_boxes):
        if idx not in matched_gt:
            fn_cls[g_cls] += 1
            fn_details.append(CLASS_NAMES[g_cls])

    return {
        "tp_cls": tp_cls,
        "fp_cls": fp_cls,
        "fn_cls": fn_cls,
        "tp": sum(tp_cls.values()),
        "fp": sum(fp_cls.values()),
        "fn": sum(fn_cls.values()),
        "fp_details": fp_details,
        "fn_details": fn_details,
        "misclass": misclass,
    }


def render_side_by_side(
    img_path: Path,
    gt_boxes: list[tuple[int, float, float, float, float]],
    pred_boxes: list[tuple[int, float, float, float, float, float]],
    out_path: Path,
    footer_text: str,
) -> None:
    base = Image.open(img_path).convert("RGB")
    w, h = base.size
    left = base.copy()
    right = base.copy()

    dl = ImageDraw.Draw(left)
    for cls_id, x1, y1, x2, y2 in gt_boxes:
        c = COLORS.get(cls_id, (255, 255, 255))
        dl.rectangle([x1, y1, x2, y2], outline=c, width=3)
        tag = f"GT:{CLASS_NAMES[cls_id]}"
        dl.rectangle([x1, max(0, y1 - 15), x1 + len(tag) * 7 + 4, y1], fill=c)
        dl.text((x1 + 2, max(0, y1 - 14)), tag, fill=(255, 255, 255))

    dr = ImageDraw.Draw(right)
    for cls_id, x1, y1, x2, y2, conf in pred_boxes:
        c = COLORS.get(cls_id, (255, 255, 255))
        dr.rectangle([x1, y1, x2, y2], outline=c, width=3)
        tag = f"{CLASS_NAMES[cls_id]} {conf:.2f}"
        dr.rectangle([x1, max(0, y1 - 15), x1 + len(tag) * 7 + 4, y1], fill=c)
        dr.text((x1 + 2, max(0, y1 - 14)), tag, fill=(255, 255, 255))

    header_h = 26
    footer_h = 26
    gap = 8
    canvas = Image.new("RGB", (w * 2 + gap, h + header_h + footer_h), (24, 24, 27))
    dc = ImageDraw.Draw(canvas)
    dc.text((8, 6), f"GROUND TRUTH ({len(gt_boxes)} boxes)", fill=(167, 243, 208))
    dc.text((w + gap + 8, 6), f"PREDICTION ({len(pred_boxes)} boxes)", fill=(253, 230, 138))
    canvas.paste(left, (0, header_h))
    canvas.paste(right, (w + gap, header_h))
    dc.text((8, header_h + h + 6), footer_text[:120], fill=(244, 244, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest held-out test evaluation.")
    parser.add_argument("--imgsz", type=int, default=read_train_imgsz())
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--max-errors", type=int, default=4)
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {MODEL_PATH}")
    if not CONF_PATH.exists():
        raise FileNotFoundError(f"Missing {CONF_PATH}. Run `python src/select_threshold.py` first.")

    conf_thr = float(CONF_PATH.read_text(encoding="utf-8").strip())
    model = YOLO(str(MODEL_PATH))

    # 1) Official Ultralytics mAP on held-out test split
    val_metrics = model.val(
        data=str(DATA_YAML.resolve()),
        split="test",
        imgsz=args.imgsz,
        workers=0,
        verbose=False,
    )
    map50 = float(val_metrics.box.map50)
    map50_95 = float(val_metrics.box.map)

    # 2) Operating-point Precision / Recall / F1 at locked conf threshold + latency + error export
    test_imgs = sorted(p for p in TEST_IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    tp_all, fp_all, fn_all = Counter(), Counter(), Counter()
    tp_custom, fp_custom, fn_custom = Counter(), Counter(), Counter()
    custom_img_count = 0
    per_image_records = []
    latencies_ms = []

    for img_path in test_imgs:
        with Image.open(img_path) as im:
            w, h = im.size
        gt = load_gt_boxes(TEST_LABELS / f"{img_path.stem}.txt", w, h)
        t0 = time.perf_counter()
        res = model.predict(str(img_path), conf=conf_thr, imgsz=args.imgsz, verbose=False)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            cls_ids = res.boxes.cls.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
                preds.append((int(c), float(x1), float(y1), float(x2), float(y2), float(cf)))

        info = analyze_image(gt, preds, iou_thr=args.iou)
        tp_all.update(info["tp_cls"])
        fp_all.update(info["fp_cls"])
        fn_all.update(info["fn_cls"])
        if img_path.name.startswith("custom_"):
            custom_img_count += 1
            tp_custom.update(info["tp_cls"])
            fp_custom.update(info["fp_cls"])
            fn_custom.update(info["fn_cls"])
        total_err = info["fp"] + info["fn"]
        if total_err > 0:
            per_image_records.append((total_err, img_path, gt, preds, info))

    tp = sum(tp_all.values())
    fp = sum(fp_all.values())
    fn = sum(fn_all.values())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

    # Pick diverse real error cases: prioritize 1 misclass, 1 FN-heavy, 1 FP-heavy, then worst overall
    per_image_records.sort(key=lambda x: x[0], reverse=True)
    selected_errors = []
    used_names: set[str] = set()

    def pick_first(predicate):
        for rec_item in per_image_records:
            if rec_item[1].name not in used_names and predicate(rec_item):
                selected_errors.append(rec_item)
                used_names.add(rec_item[1].name)
                return

    pick_first(lambda x: len(x[4]["misclass"]) > 0)
    pick_first(lambda x: x[4]["fn"] > 0 and x[4]["fp"] == 0)
    pick_first(lambda x: x[4]["fp"] > 0)
    for rec_item in per_image_records:
        if len(selected_errors) >= args.max_errors:
            break
        if rec_item[1].name not in used_names:
            selected_errors.append(rec_item)
            used_names.add(rec_item[1].name)

    ERRORS_DIR.mkdir(parents=True, exist_ok=True)
    error_summary_lines = []
    for idx, (_err_cnt, img_path, gt, preds, info) in enumerate(selected_errors, start=1):
        out_img = ERRORS_DIR / f"error_{idx}.png"
        footer = (
            f"{img_path.name} | TP={info['tp']} FP={info['fp']} FN={info['fn']} "
            f"| Misclass={info['misclass'][:2]}"
        )
        render_side_by_side(img_path, gt, preds, out_img, footer)
        error_summary_lines.append(
            f"Error {idx} ({out_img.relative_to(ROOT).as_posix()}): file={img_path.name}, "
            f"GT={len(gt)}, Pred={len(preds)}, TP={info['tp']}, FP={info['fp']}, FN={info['fn']}, "
            f"missed={info['fn_details']}, false_pos={[(c, round(s,2)) for c,s in info['fp_details']]}, "
            f"misclass={[(g, p, round(s,2)) for g,p,s in info['misclass']]}"
        )

    lines = [
        f"Kết quả test: mAP50 = {map50:.3f}, mAP50-95 = {map50_95:.3f}, Precision = {prec:.3f}, Recall = {rec:.3f}, F1 = {f1:.3f}",
        "",
        f"Test images     : {len(test_imgs)}",
        f"Total GT boxes  : {tp + fn}",
        f"Locked conf     : {conf_thr:.2f} (from models/conf.txt, selected on val)",
        f"Image size      : {args.imgsz}",
        f"IoU threshold   : {args.iou}",
        f"Overall counts  : TP={tp}, FP={fp}, FN={fn}",
        f"Avg latency     : {avg_ms:.1f} ms/image (CPU/device default)",
        f"Images w/ error : {len(per_image_records)} / {len(test_imgs)}",
        "",
        "=== PER-CLASS OPERATING POINT (conf=" + f"{conf_thr:.2f}" + ", IoU>=0.5) ===",
        f"{'Class':<12} | {'GT':>4} {'TP':>4} {'FP':>4} {'FN':>4} | {'Prec':>6} {'Rec':>6} {'F1':>6}",
        "-" * 58,
    ]
    for cid, cname in CLASS_NAMES.items():
        c_tp, c_fp, c_fn = tp_all[cid], fp_all[cid], fn_all[cid]
        c_gt = c_tp + c_fn
        cp = c_tp / (c_tp + c_fp) if (c_tp + c_fp) > 0 else 0.0
        cr = c_tp / (c_tp + c_fn) if (c_tp + c_fn) > 0 else 0.0
        cf = 2 * cp * cr / (cp + cr) if (cp + cr) > 0 else 0.0
        lines.append(f"{cname:<12} | {c_gt:4d} {c_tp:4d} {c_fp:4d} {c_fn:4d} | {cp:6.3f} {cr:6.3f} {cf:6.3f}")

    if custom_img_count > 0:
        ctp, cfp, cfn = sum(tp_custom.values()), sum(fp_custom.values()), sum(fn_custom.values())
        c_prec = ctp / (ctp + cfp) if (ctp + cfp) > 0 else 0.0
        c_rec = ctp / (ctp + cfn) if (ctp + cfn) > 0 else 0.0
        c_f1 = 2 * c_prec * c_rec / (c_prec + c_rec) if (c_prec + c_rec) > 0 else 0.0
        lines.extend([
            "",
            f"=== CUSTOM TEST SUBSET ONLY ({custom_img_count} images, GT={ctp + cfn} boxes) ===",
            f"Custom test (conf={conf_thr:.2f}): TP={ctp}, FP={cfp}, FN={cfn} | "
            f"Precision={c_prec:.3f}, Recall={c_rec:.3f}, F1={c_f1:.3f}",
        ])

    lines.append("")
    lines.append("=== EXPORTED ERROR CASES ===")
    lines.extend(error_summary_lines if error_summary_lines else ["No errors found on test split."])

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    report = "\n".join(lines) + "\n"
    METRICS_OUT.write_text(report, encoding="utf-8")
    (ERRORS_DIR / "summary.txt").write_text("\n".join(error_summary_lines) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
