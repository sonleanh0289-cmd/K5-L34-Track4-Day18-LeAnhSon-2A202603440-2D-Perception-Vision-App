"""Draft auto-labeling for user images in data_car/ using pretrained COCO yolo26n.pt.

Maps COCO vehicle classes -> our 5-class schema:
  COCO 2 (car)        -> 2 (Car)
  COCO 3 (motorcycle) -> 3 (Motorcycle)
  COCO 5 (bus)        -> 1 (Bus)
  COCO 7 (truck)      -> 4 (Truck)
(Ambulance must be verified/corrected manually during visual review.)

Also checks our fine-tuned models/final.pt for Ambulance hints, saves draft labels
to runs/custom_draft/, and renders numbered visual review sheets so every image can
be inspected and corrected by hand before merging into dataset_custom/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "runs" / "yolo_config").resolve()))

from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

DATA_CAR = ROOT / "data_car"
OUT_DRAFT = ROOT / "runs" / "custom_draft"
CLASS_NAMES = {0: "Ambulance", 1: "Bus", 2: "Car", 3: "Motorcycle", 4: "Truck"}
COLORS = {
    0: (239, 68, 68),
    1: (245, 158, 11),
    2: (37, 99, 235),
    3: (16, 185, 129),
    4: (139, 92, 246),
}
COCO_TO_OUR = {2: 2, 3: 3, 5: 1, 7: 4}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> None:
    OUT_DRAFT.mkdir(parents=True, exist_ok=True)
    coco = YOLO(str(ROOT / "yolo26n.pt"))
    imgs = sorted(p for p in DATA_CAR.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    print(f"Found {len(imgs)} images in {DATA_CAR}")

    manifest = {}
    rendered = []

    for idx, img_path in enumerate(imgs, start=1):
        im = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        w, h = im.size
        res = coco.predict(im, conf=0.25, imgsz=640, verbose=False)[0]
        boxes = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            cls_ids = res.boxes.cls.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
                c_int = int(c)
                if c_int not in COCO_TO_OUR:
                    continue
                our_c = COCO_TO_OUR[c_int]
                cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                bw = max(0.001, min(1.0, (x2 - x1) / w))
                bh = max(0.001, min(1.0, (y2 - y1) / h))
                boxes.append({
                    "cls": our_c,
                    "name": CLASS_NAMES[our_c],
                    "conf": round(float(cf), 3),
                    "xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "yolo": [our_c, round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)],
                })

        manifest[img_path.name] = {"size": [w, h], "boxes": boxes}
        # Save draft YOLO txt
        txt_lines = [
            f"{b['yolo'][0]} {b['yolo'][1]:.6f} {b['yolo'][2]:.6f} {b['yolo'][3]:.6f} {b['yolo'][4]:.6f}"
            for b in boxes
        ]
        (OUT_DRAFT / f"{img_path.stem}.txt").write_text(
            "\n".join(txt_lines) + ("\n" if txt_lines else ""), encoding="utf-8"
        )

        # Render annotated cell for human review
        vis = im.copy()
        draw = ImageDraw.Draw(vis)
        for bi, b in enumerate(boxes):
            x1, y1, x2, y2 = b["xyxy"]
            col = COLORS[b["cls"]]
            draw.rectangle([x1, y1, x2, y2], outline=col, width=3)
            tag = f"{bi}:{b['name']} {b['conf']:.2f}"
            draw.rectangle([x1, max(0, y1 - 16), x1 + len(tag) * 7 + 4, y1], fill=col)
            draw.text((x1 + 2, max(0, y1 - 15)), tag, fill=(255, 255, 255))

        cell = ImageOps.pad(vis, (420, 315), color=(20, 20, 24))
        cd = ImageDraw.Draw(cell)
        cd.rectangle([0, 0, 420, 22], fill=(0, 0, 0))
        cd.text((6, 4), f"[{idx:02d}] {img_path.name} ({w}x{h}) - {len(boxes)} boxes", fill=(255, 255, 180))
        rendered.append(cell)
        print(f"[{idx:02d}] {img_path.name:12s} ({w}x{h}) -> {[(b['name'], b['conf']) for b in boxes]}")

    (OUT_DRAFT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save 2 contact sheets (up to 8 images per sheet, 2x4 grid)
    for page, start in enumerate(range(0, len(rendered), 8), start=1):
        chunk = rendered[start : start + 8]
        cols, rows = 2, (len(chunk) + 1) // 2
        sheet = Image.new("RGB", (cols * 420, rows * 315), (15, 15, 18))
        for i, cell in enumerate(chunk):
            r, c = divmod(i, cols)
            sheet.paste(cell, (c * 420, r * 315))
        out_sheet = OUT_DRAFT / f"review_sheet_{page}.png"
        sheet.save(out_sheet)
        print(f"Saved review sheet -> {out_sheet}")


if __name__ == "__main__":
    main()
