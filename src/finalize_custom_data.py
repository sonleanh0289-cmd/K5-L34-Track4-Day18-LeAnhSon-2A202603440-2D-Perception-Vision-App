"""Apply manual label corrections and privacy blurring to data_car/ -> dataset_custom/.

Manual review findings fixed on the 14 curated Vietnam/street images:
- 13.jpg: Removed duplicate `Truck` box on the white stretch limousine (kept `Car`).
- 2.jpg : Removed false-positive box #5 (`Car 0.30` on side edge); blurred license plate (`30K-358.02`).
- 3.jpg : Blurred readable license plate (`51H-628.33`) on front Mercedes bumper.
- 4.jpg : Corrected box #2 from `Truck` -> `Car` (rear of sedan under overpass).
- 5.jpg : Corrected box #3 from `Car` -> `Motorcycle` (motorcycle at right edge).
- 7.jpg : Blurred pedestrian faces at far right for privacy compliance.
- 9.jpg : Removed false-positive box #4 (`Car 0.28` between truck and SUV).
- 11.jpg: Added missed parked white `Car` behind the traffic officer on the right; blurred bus plate.
- images.jpg: Blurred front license plate areas on both nighttime cars.

Split by independent scene/image (0 cross-split overlap):
- train (6): 1.jpg, 10.jpg, 12.jpg, 13.jpg, 4.jpg, 9.jpg
- val   (2): 14.jpg, 5.jpg
- test  (6): 11.jpg, 2.jpg, 3.jpg, 7.jpg, 8.jpg, images.jpg
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA_CAR = ROOT / "data_car"
MANIFEST_PATH = ROOT / "runs" / "custom_draft" / "manifest.json"
OUT_CUSTOM = ROOT / "dataset_custom"
OUT_CHECK = ROOT / "docs" / "custom-label-check.png"

CLASS_NAMES = {0: "Ambulance", 1: "Bus", 2: "Car", 3: "Motorcycle", 4: "Truck"}
COLORS = {
    0: (239, 68, 68),
    1: (245, 158, 11),
    2: (37, 99, 235),
    3: (16, 185, 129),
    4: (139, 92, 246),
}

SPLIT_ASSIGNMENT = {
    # train (6 independent scenes)
    "1.jpg": "train",
    "10.jpg": "train",
    "12.jpg": "train",
    "13.jpg": "train",
    "4.jpg": "train",
    "9.jpg": "train",
    # val (2 independent scenes)
    "14.jpg": "val",
    "5.jpg": "val",
    # test (6 independent scenes: Vietnam streets, bus, motorcycles, night scene)
    "11.jpg": "test",
    "2.jpg": "test",
    "3.jpg": "test",
    "7.jpg": "test",
    "8.jpg": "test",
    "images.jpg": "test",
}

# Privacy blur regions in (x1, y1, x2, y2) pixel coordinates on each image
BLUR_REGIONS: dict[str, list[tuple[int, int, int, int]]] = {
    "2.jpg": [(345, 255, 438, 294)],                             # silver VinFast front plate
    "3.jpg": [(92, 224, 178, 256)],                              # black Mercedes front plate
    "7.jpg": [(620, 200, 692, 290)],                             # pedestrian woman & child faces
    "11.jpg": [(310, 344, 368, 376)],                            # blue bus yellow front plate
    "images.jpg": [(122, 316, 245, 358), (475, 316, 558, 358)],  # nighttime front plates
}


def blur_regions(im: Image.Image, regions: list[tuple[int, int, int, int]]) -> Image.Image:
    out = im.copy()
    w, h = out.size
    for x1, y1, x2, y2 in regions:
        bx1, by1 = max(0, x1), max(0, y1)
        bx2, by2 = min(w, x2), min(h, y2)
        if bx2 > bx1 and by2 > by1:
            crop = out.crop((bx1, by1, bx2, by2)).filter(ImageFilter.GaussianBlur(radius=10))
            out.paste(crop, (bx1, by1))
    return out


def xyxy_to_yolo(cls_id: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> list:
    cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
    cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
    bw = max(0.001, min(1.0, (x2 - x1) / w))
    bh = max(0.001, min(1.0, (y2 - y1) / h))
    return [cls_id, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)]


def fix_boxes(filename: str, boxes: list[dict], w: int, h: int) -> tuple[list[dict], list[str]]:
    notes: list[str] = []
    out = [dict(b) for b in boxes]

    if filename == "13.jpg":
        # Remove duplicate Truck box #0 on white stretch limousine
        out = [b for i, b in enumerate(out) if i != 0]
        notes.append("removed duplicate Truck box on limousine")
    elif filename == "2.jpg":
        # Remove FP box #5
        out = [b for i, b in enumerate(out) if i != 5]
        notes.append("removed FP box #5")
    elif filename == "9.jpg":
        # Remove FP box #4
        out = [b for i, b in enumerate(out) if i != 4]
        notes.append("removed FP box #4")
    elif filename == "5.jpg":
        # Fix box #3 Car -> Motorcycle
        if len(out) > 3:
            out[3]["cls"] = 3
            out[3]["name"] = "Motorcycle"
            out[3]["yolo"] = [3] + out[3]["yolo"][1:]
            notes.append("reclassified box #3 Car -> Motorcycle")
    elif filename == "4.jpg":
        # Fix box #2 Truck -> Car
        if len(out) > 2:
            out[2]["cls"] = 2
            out[2]["name"] = "Car"
            out[2]["yolo"] = [2] + out[2]["yolo"][1:]
            notes.append("reclassified box #2 Truck -> Car")
    elif filename == "11.jpg":
        # Add missed white parked Car behind the traffic officer on right
        x1, y1, x2, y2 = 474.0, 260.0, 650.0, 354.0
        out.append({
            "cls": 2,
            "name": "Car",
            "conf": 1.0,
            "xyxy": [x1, y1, x2, y2],
            "yolo": xyxy_to_yolo(2, x1, y1, x2, y2, w, h),
        })
        notes.append("added missed white Car on right")

    return out, notes


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if OUT_CUSTOM.exists():
        shutil.rmtree(OUT_CUSTOM)
    for sp in ("train", "val", "test"):
        (OUT_CUSTOM / sp / "images").mkdir(parents=True, exist_ok=True)
        (OUT_CUSTOM / sp / "labels").mkdir(parents=True, exist_ok=True)

    cells = []
    total_boxes = 0
    for filename, split in sorted(SPLIT_ASSIGNMENT.items()):
        img_path = DATA_CAR / filename
        im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        w, h = im.size

        if filename in BLUR_REGIONS:
            im = blur_regions(im, BLUR_REGIONS[filename])

        fixed_boxes, notes = fix_boxes(filename, manifest[filename]["boxes"], w, h)
        total_boxes += len(fixed_boxes)

        stem = f"vn_{Path(filename).stem}"
        dst_img = OUT_CUSTOM / split / "images" / f"{stem}.jpg"
        dst_lbl = OUT_CUSTOM / split / "labels" / f"{stem}.txt"
        im.save(dst_img, quality=95)

        lines = [
            f"{b['yolo'][0]} {b['yolo'][1]:.6f} {b['yolo'][2]:.6f} {b['yolo'][3]:.6f} {b['yolo'][4]:.6f}"
            for b in fixed_boxes
        ]
        dst_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        # Draw check cell for the 6 test images + modified images
        if split == "test" or notes or filename in BLUR_REGIONS:
            vis = im.copy()
            d = ImageDraw.Draw(vis)
            for b in fixed_boxes:
                x1, y1, x2, y2 = b["xyxy"]
                c = COLORS[b["cls"]]
                d.rectangle([x1, y1, x2, y2], outline=c, width=3)
                tag = b["name"]
                d.rectangle([x1, max(0, y1 - 15), x1 + len(tag) * 7 + 6, y1], fill=c)
                d.text((x1 + 3, max(0, y1 - 14)), tag, fill=(255, 255, 255))
            cell = ImageOps.pad(vis, (360, 260), color=(20, 20, 24))
            cd = ImageDraw.Draw(cell)
            cd.rectangle([0, 0, 360, 20], fill=(0, 0, 0))
            cd.text((6, 3), f"[{split.upper()}] {filename} ({len(fixed_boxes)} boxes)", fill=(167, 243, 208))
            cells.append(cell)

        blur_note = " + privacy blur" if filename in BLUR_REGIONS else ""
        print(f"{split:5s} | {filename:10s} -> {len(fixed_boxes):2d} boxes | {', '.join(notes) or 'verified ok'}{blur_note}")

    # Save visual verification grid of custom reviewed & blurred images
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    grid = Image.new("RGB", (cols * 360, rows * 260), (15, 15, 18))
    for i, cell in enumerate(cells):
        r, c = divmod(i, cols)
        grid.paste(cell, (c * 360, r * 260))
    OUT_CHECK.parent.mkdir(parents=True, exist_ok=True)
    grid.save(OUT_CHECK)
    print(f"\nSaved {len(SPLIT_ASSIGNMENT)} custom images ({total_boxes} boxes) to {OUT_CUSTOM}")
    print(f"Saved custom label & privacy review grid -> {OUT_CHECK}")


if __name__ == "__main__":
    main()
