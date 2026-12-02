"""Prepare a clean, leak-free YOLO dataset from dataset_kaggle/ (and optional dataset_custom/).

Key hygiene checks performed:
1. Groups images by base source ID (stripping Roboflow `.rf.<hash>` suffixes) so no base image
   leaks across train / val / test.
2. Deduplicates augmented copies in val/test (and optionally train, since YOLO applies online
   augmentation during training).
3. Validates every YOLO label file (class ID in 0..4, normalized coordinates in [0, 1], w/h > 0).
4. Saves dataset/data.yaml, docs/dataset-audit.txt, and a visual sanity check docs/label-check.png.

Usage:
    python src/prepare_dataset.py
"""
from __future__ import annotations

import argparse
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "dataset_kaggle" / "Cars Detection"
CUSTOM_DIR = ROOT / "dataset_custom"
OUT_DIR = ROOT / "dataset"
DOCS_DIR = ROOT / "docs"

CLASS_NAMES = {
    0: "Ambulance",
    1: "Bus",
    2: "Car",
    3: "Motorcycle",
    4: "Truck",
}
COLORS = {
    0: (239, 68, 68),    # Red - Ambulance
    1: (245, 158, 11),   # Amber - Bus
    2: (37, 99, 235),    # Blue - Car
    3: (16, 185, 129),   # Green - Motorcycle
    4: (139, 92, 246),   # Purple - Truck
}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RF_PATTERN = re.compile(r"(_jpg|_png|_jpeg)?\.rf\.[A-Za-z0-9]+$", re.I)


def base_source_id(filename: str) -> str:
    stem = Path(filename).stem
    return RF_PATTERN.sub("", stem)


def validate_and_clean_label(label_path: Path) -> tuple[list[str], Counter, list[str]]:
    """Return valid YOLO lines, per-class box counts, and any warning messages."""
    valid_lines: list[str] = []
    counts: Counter = Counter()
    warnings: list[str] = []

    if not label_path.exists():
        return valid_lines, counts, warnings

    for idx, raw in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            warnings.append(f"{label_path.name}:{idx}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            warnings.append(f"{label_path.name}:{idx}: non-numeric value")
            continue
        if cls_id not in CLASS_NAMES:
            warnings.append(f"{label_path.name}:{idx}: unknown class {cls_id}")
            continue
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            warnings.append(f"{label_path.name}:{idx}: out-of-bounds box ({cx},{cy},{w},{h})")
            continue
        valid_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        counts[cls_id] += 1

    return valid_lines, counts, warnings


def collect_split_items(base_dir: Path, split_map: dict[str, str], origin_tag: str) -> list[dict]:
    items: list[dict] = []
    for raw_split, target_split in split_map.items():
        img_dir = base_dir / raw_split / "images"
        lbl_dir = base_dir / raw_split / "labels"
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMG_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            items.append({
                "img": img_path,
                "lbl": lbl_path,
                "split": target_split,
                "source_id": f"{origin_tag}:{base_source_id(img_path.name)}",
                "origin": origin_tag,
            })
    return items


def draw_label_grid(out_path: Path, samples: list[tuple[Path, Path]], grid_size: int = 3) -> None:
    cell_w, cell_h = 320, 240
    canvas = Image.new("RGB", (cell_w * grid_size, cell_h * grid_size), (24, 24, 27))
    for i, (img_path, lbl_path) in enumerate(samples[: grid_size * grid_size]):
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        img = img.resize((cell_w, cell_h))
        draw = ImageDraw.Draw(img)
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls_id = int(parts[0])
                cx, cy, w, h = (float(v) for v in parts[1:])
                x1 = max(0, int((cx - w / 2) * cell_w))
                y1 = max(0, int((cy - h / 2) * cell_h))
                x2 = min(cell_w - 1, int((cx + w / 2) * cell_w))
                y2 = min(cell_h - 1, int((cy + h / 2) * cell_h))
                color = COLORS.get(cls_id, (255, 255, 255))
                draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                tag = CLASS_NAMES.get(cls_id, str(cls_id))
                draw.rectangle([x1, max(0, y1 - 14), x1 + len(tag) * 7 + 6, y1], fill=color)
                draw.text((x1 + 3, max(0, y1 - 13)), tag, fill=(255, 255, 255))
        draw.rectangle([0, cell_h - 16, cell_w, cell_h], fill=(0, 0, 0))
        draw.text((4, cell_h - 14), img_path.name[:42], fill=(220, 220, 220))
        r, c = divmod(i, grid_size)
        canvas.paste(img, (c * cell_w, r * cell_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a leak-free YOLO dataset in dataset/.")
    parser.add_argument(
        "--keep-train-aug",
        action="store_true",
        help="Keep Roboflow augmented copies inside train (val/test are always deduplicated).",
    )
    args = parser.parse_args()

    if not KAGGLE_DIR.exists():
        raise FileNotFoundError(f"Missing Kaggle base dataset at {KAGGLE_DIR}")

    raw_items = collect_split_items(
        KAGGLE_DIR, {"train": "train", "valid": "val", "test": "test"}, origin_tag="kaggle"
    )
    custom_items = collect_split_items(
        CUSTOM_DIR, {"train": "train", "val": "val", "valid": "val", "test": "test"}, origin_tag="custom"
    )
    all_items = raw_items + custom_items

    # Audit source IDs and cross-split overlaps BEFORE cleaning
    source_to_splits: dict[str, set[str]] = defaultdict(set)
    source_to_items: dict[str, list[dict]] = defaultdict(list)
    for item in all_items:
        source_to_splits[item["source_id"]].add(item["split"])
        source_to_items[item["source_id"]].append(item)

    cross_split_sources = {sid: sorted(sp) for sid, sp in source_to_splits.items() if len(sp) > 1}

    # Resolve any cross-split overlap by assigning priority: test > val > train
    # (so an image in test never leaks into train or val).
    priority = {"test": 0, "val": 1, "train": 2}
    cleaned_splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    duplicates_dropped = Counter()

    for sid, group in sorted(source_to_items.items()):
        chosen_split = min((x["split"] for x in group), key=lambda s: priority[s])
        same_split_items = [x for x in group if x["split"] == chosen_split]
        if chosen_split == "train" and args.keep_train_aug:
            cleaned_splits[chosen_split].extend(same_split_items)
            duplicates_dropped[chosen_split] += len(group) - len(same_split_items)
        else:
            # Keep 1 canonical image per source ID
            cleaned_splits[chosen_split].append(same_split_items[0])
            duplicates_dropped[chosen_split] += len(group) - 1

    # Rebuild dataset/ cleanly
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for split in ("train", "val", "test"):
        (OUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    split_class_counts: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    split_origin_counts: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    all_warnings: list[str] = []
    test_samples_for_grid: list[tuple[Path, Path]] = []

    for split in ("train", "val", "test"):
        for idx, item in enumerate(cleaned_splits[split], start=1):
            clean_stem = f"{item['origin']}_{idx:04d}_{base_source_id(item['img'].name)[:16]}"
            dst_img = OUT_DIR / "images" / split / f"{clean_stem}{item['img'].suffix.lower()}"
            dst_lbl = OUT_DIR / "labels" / split / f"{clean_stem}.txt"

            # Save EXIF-normalized copy to avoid orientation mismatch bugs
            img = ImageOps.exif_transpose(Image.open(item["img"])).convert("RGB")
            img.save(dst_img, quality=95)

            valid_lines, counts, warnings = validate_and_clean_label(item["lbl"])
            all_warnings.extend(warnings)
            dst_lbl.write_text("\n".join(valid_lines) + ("\n" if valid_lines else ""), encoding="utf-8")

            split_class_counts[split].update(counts)
            split_origin_counts[split][item["origin"]] += 1
            if split == "test" and valid_lines:
                test_samples_for_grid.append((dst_img, dst_lbl))

    # Verify zero source-ID overlap after rebuild
    final_sources = {
        s: {item["source_id"] for item in cleaned_splits[s]} for s in ("train", "val", "test")
    }
    leak_tv = final_sources["train"] & final_sources["val"]
    leak_tt = final_sources["train"] & final_sources["test"]
    leak_vt = final_sources["val"] & final_sources["test"]
    assert not (leak_tv or leak_tt or leak_vt), "Source ID leakage detected!"

    # Write dataset/data.yaml (portable relative paths, works on any OS)
    yaml_lines = [
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ] + [f"  {k}: {v}" for k, v in CLASS_NAMES.items()]
    (OUT_DIR / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Visual sanity check grid on 9 test samples
    if test_samples_for_grid:
        draw_label_grid(DOCS_DIR / "label-check.png", test_samples_for_grid, grid_size=3)

    # Write audit summary to docs/dataset-audit.txt
    report_lines = [
        "=== DATASET AUDIT REPORT ===",
        f"Raw Kaggle files found : {len(raw_items)}",
        f"Custom files found     : {len(custom_items)}",
        f"Unique base source IDs : {len(source_to_items)}",
        f"Cross-split overlaps in raw data : {len(cross_split_sources)}",
        f"Duplicate/augmented copies removed: {dict(duplicates_dropped)}",
        f"Post-clean leakage (train∩val / train∩test / val∩test): "
        f"{len(leak_tv)} / {len(leak_tt)} / {len(leak_vt)}",
        f"Label format warnings  : {len(all_warnings)}",
        "",
        "=== CLEAN SPLIT SUMMARY ===",
    ]
    total_imgs = 0
    total_boxes = 0
    for split in ("train", "val", "test"):
        n_imgs = len(cleaned_splits[split])
        n_boxes = sum(split_class_counts[split].values())
        total_imgs += n_imgs
        total_boxes += n_boxes
        per_cls = ", ".join(f"{CLASS_NAMES[k]}={split_class_counts[split][k]}" for k in CLASS_NAMES)
        origins = ", ".join(f"{k}={v}" for k, v in sorted(split_origin_counts[split].items()))
        report_lines.append(f"{split:5s}: {n_imgs:4d} images ({origins}) | {n_boxes:4d} boxes | {per_cls}")
    report_lines.append(f"TOTAL: {total_imgs:4d} images | {total_boxes:4d} boxes")
    if all_warnings:
        report_lines.append("\nSample warnings (first 10):")
        report_lines.extend(all_warnings[:10])

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    audit_text = "\n".join(report_lines) + "\n"
    (DOCS_DIR / "dataset-audit.txt").write_text(audit_text, encoding="utf-8")
    print(audit_text)


if __name__ == "__main__":
    main()
