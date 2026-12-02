"""Traffic Monitor & Emergency Vehicle Alert Vision App.

Supports 3 modes (zero extra dependencies beyond stdlib + ultralytics + opencv + pillow):
1. Web UI mode (default):
       python src/app.py --port 8000
   Opens a local web dashboard where users upload an image or video to get vehicle counts,
   PCU traffic load, congestion status, priority ambulance alert, and annotated output.
2. CLI mode (image or video):
       python src/app.py --image path/to/img.jpg --out docs/out.jpg
       python src/app.py --video path/to/vid.mp4 --out docs/out.mp4
3. Demo GIF generator (for Lab N18 submission):
       python src/app.py --make-demo
"""
from __future__ import annotations

import argparse
import base64
from email.parser import BytesParser
from email.policy import default as email_default_policy
import io
import json
import os
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str((ROOT / "runs" / "yolo_config").resolve()))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

from select_threshold import CLASS_NAMES, IMG_EXTS, load_gt_boxes, read_train_imgsz
from traffic_logic import (
    Detection,
    VideoTrafficState,
    _load_font,
    evaluate_single_frame,
    render_annotated_image,
)

DEFAULT_MODEL = ROOT / "models" / "final.pt"
DEFAULT_CONF = ROOT / "models" / "conf.txt"
TEST_IMAGES = ROOT / "dataset" / "images" / "test"
TEST_LABELS = ROOT / "dataset" / "labels" / "test"


def load_locked_conf(conf_path: Path = DEFAULT_CONF) -> float:
    if conf_path.exists():
        return float(conf_path.read_text(encoding="utf-8").strip())
    return 0.35


def run_image_inference(
    model: YOLO, image: Image.Image, conf: float, imgsz: int
) -> tuple[list[Detection], float]:
    t0 = time.perf_counter()
    res = model.predict(image, conf=conf, imgsz=imgsz, verbose=False)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    detections: list[Detection] = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy = res.boxes.xyxy.cpu().tolist()
        cls_ids = res.boxes.cls.cpu().tolist()
        confs = res.boxes.conf.cpu().tolist()
        for box, c, cf in zip(xyxy, cls_ids, confs):
            cid = int(c)
            detections.append(
                Detection(
                    cls_id=cid,
                    cls_name=CLASS_NAMES.get(cid, str(cid)),
                    conf=float(cf),
                    xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                )
            )
    return detections, elapsed_ms


def process_image_file(model: YOLO, image_path: Path, out_path: Path, conf: float, imgsz: int) -> dict:
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    detections, ms = run_image_inference(model, img, conf=conf, imgsz=imgsz)
    decision = evaluate_single_frame(detections)
    annotated = render_annotated_image(img, detections, decision)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(out_path)
    return {
        "input": str(image_path),
        "output": str(out_path),
        "latency_ms": round(ms, 1),
        "counts": decision.counts,
        "total_vehicles": decision.total_vehicles,
        "pcu_load": decision.pcu_load,
        "traffic_status": decision.traffic_status,
        "ambulance_alert": decision.ambulance_alert,
        "congestion_alert": decision.congestion_alert,
        "recommendation": decision.recommendation,
    }


def process_video_file(
    model: YOLO,
    video_path: Path,
    out_path: Path,
    conf: float,
    imgsz: int,
    max_frames: int = 300,
) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bar_h = 66

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h + bar_h))

    state = VideoTrafficState()
    frames_done = 0
    amb_alert_frames = 0
    cong_alert_frames = 0
    peak_pcu = 0.0

    while frames_done < max_frames:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = model.track(rgb, conf=conf, imgsz=imgsz, persist=True, verbose=False)[0]
        detections: list[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().tolist()
            cls_ids = res.boxes.cls.cpu().tolist()
            confs = res.boxes.conf.cpu().tolist()
            ids = res.boxes.id.cpu().tolist() if res.boxes.id is not None else [None] * len(xyxy)
            for box, c, cf, tid in zip(xyxy, cls_ids, confs, ids):
                cid = int(c)
                detections.append(
                    Detection(
                        cls_id=cid,
                        cls_name=CLASS_NAMES.get(cid, str(cid)),
                        conf=float(cf),
                        xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        track_id=int(tid) if tid is not None else None,
                    )
                )
        decision = state.step(detections)
        peak_pcu = max(peak_pcu, decision.pcu_load)
        if decision.ambulance_alert:
            amb_alert_frames += 1
        if decision.congestion_alert:
            cong_alert_frames += 1

        annotated = render_annotated_image(
            Image.fromarray(rgb),
            detections,
            decision,
            subtitle=f"Frame {frames_done + 1} | {decision.recommendation}",
        )
        writer.write(cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR))
        frames_done += 1

    cap.release()
    writer.release()

    unique_counts = {k: len(v) for k, v in state.unique_ids_by_class.items()}
    return {
        "frames_processed": frames_done,
        "peak_pcu": round(peak_pcu, 2),
        "ambulance_alert_frames": amb_alert_frames,
        "congestion_alert_frames": cong_alert_frames,
        "unique_tracked_by_class": unique_counts,
        "output": str(out_path),
    }


def _make_title_slide(size: tuple[int, int], title: str, lines: list[str], accent: tuple[int, int, int]) -> Image.Image:
    w, h = size
    img = Image.new("RGB", (w, h), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, w, 10], fill=accent)
    f_title = _load_font(26)
    f_body = _load_font(16)
    draw.text((36, 48), title, fill=(248, 250, 252), font=f_title)
    y = 110
    for line in lines:
        draw.text((36, y), line, fill=(203, 213, 225), font=f_body)
        y += 34
    return img


def generate_demo_gif(model: YOLO, conf: float, imgsz: int, out_gif: Path) -> None:
    """Create a concise demo GIF showing problem, correct cases, hard/congested case, and real test error."""
    canvas_w, canvas_h = 640, 480 + 66
    slides: list[Image.Image] = []
    durations: list[int] = []

    def add_slide(im: Image.Image, ms: int) -> None:
        resized = ImageOps.pad(im.convert("RGB"), (canvas_w, canvas_h), color=(18, 24, 38))
        slides.append(resized)
        durations.append(ms)

    # 1. Intro slide
    add_slide(
        _make_title_slide(
            (canvas_w, canvas_h),
            "Traffic Monitor & Emergency Alert",
            [
                "App giam sat giao thong & canh bao xe cuu thuong (YOLO26n)",
                f"Nguong da chot tren val: conf = {conf:.2f} | imgsz = {imgsz}",
                "Chuc nang: Dem 5 loai xe -> Tinh tai PCU -> Canh bao Un tac & Xe uu tien",
                "Bo loc chong nhap nhay N/M frame cho video",
                "",
                "Demo gom: Ca dung (xe uu tien / dong xe) -> Ca kho -> Ca sai that tren test",
            ],
            accent=(37, 99, 235),
        ),
        3200,
    )

    test_imgs = sorted(p for p in TEST_IMAGES.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    scored = []
    for p in test_imgs:
        im = Image.open(p).convert("RGB")
        gt = load_gt_boxes(TEST_LABELS / f"{p.stem}.txt", im.size[0], im.size[1])
        dets, ms = run_image_inference(model, im, conf=conf, imgsz=imgsz)
        dec = evaluate_single_frame(dets)
        scored.append((p, im, gt, dets, dec, ms))

    # Pick: (a) an Ambulance detected case, (b) a multi-vehicle / busy/congested case, (c) a clean car/bus/truck case
    picked_paths: set[str] = set()
    chosen: list[tuple[str, tuple]] = []

    for item in scored:
        if item[4].ambulance_alert and item[0].name not in picked_paths:
            chosen.append(("CA DUNG - Phat hien Xe Cuu Thuong (uu tien)", item))
            picked_paths.add(item[0].name)
            break

    for item in sorted(scored, key=lambda x: x[4].pcu_load, reverse=True):
        if item[0].name not in picked_paths and item[4].total_vehicles >= 2:
            chosen.append(("CA DUNG / DONG XE - Tinh tai PCU & Canh bao mat do", item))
            picked_paths.add(item[0].name)
            break

    for item in sorted(scored, key=lambda x: len(x[3]), reverse=True):
        if item[0].name not in picked_paths and len(item[3]) >= 1:
            chosen.append(("CA KHO - Nhieu loai phuong tien / goc nhin khac", item))
            picked_paths.add(item[0].name)
            break

    for tag, (p, im, _gt, dets, dec, ms) in chosen:
        fitted = ImageOps.fit(im, (640, 480))
        # Re-run inference on the 640x480 display copy so boxes align cleanly
        dets_disp, ms_disp = run_image_inference(model, fitted, conf=conf, imgsz=imgsz)
        dec_disp = evaluate_single_frame(dets_disp)
        frame = render_annotated_image(
            fitted,
            dets_disp,
            dec_disp,
            subtitle=f"{tag} | {ms_disp:.0f} ms | {dec_disp.recommendation}",
        )
        add_slide(frame, 3000)

    # Include a real error case from docs/errors/error_1.png if available
    err1 = ROOT / "docs" / "errors" / "error_1.png"
    if err1.exists():
        err_im = Image.open(err1).convert("RGB")
        # Add top label explaining this is a real test error
        err_canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 24, 38))
        d = ImageDraw.Draw(err_canvas)
        d.rectangle([0, 0, canvas_w, 42], fill=(153, 27, 27))
        d.text(
            (14, 12),
            "CA SAI THAT TREN TAP TEST (Trai: Nhan that GT | Phai: Du doan Model)",
            fill=(255, 255, 255),
            font=_load_font(14),
        )
        fitted_err = ImageOps.contain(err_im, (canvas_w - 16, canvas_h - 56))
        err_canvas.paste(fitted_err, ((canvas_w - fitted_err.width) // 2, 48))
        add_slide(err_canvas, 3500)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    slides[0].save(
        out_gif,
        save_all=True,
        append_images=slides[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved demo GIF -> {out_gif} ({out_gif.stat().st_size / 1024:.1f} KB, {len(slides)} slides)")


HTML_PAGE = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Traffic Monitor & Emergency Alert</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --line:#334155; --ink:#f8fafc; --muted:#94a3b8; --blue:#3b82f6; --red:#ef4444; --amber:#f59e0b; --green:#22c55e; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--ink); padding:24px; }
  .wrap { max-width:1040px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:26px; }
  .sub { color:var(--muted); margin:0 0 20px; font-size:14px; }
  .grid { display:grid; grid-template-columns:340px 1fr; gap:20px; }
  @media (max-width:820px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px; }
  label { display:block; font-size:13px; color:var(--muted); margin-bottom:6px; }
  input[type=file] { width:100%; padding:10px; background:#0f172a; border:1px dashed var(--line); border-radius:10px; color:var(--ink); margin-bottom:14px; }
  button { width:100%; padding:11px; border:none; border-radius:10px; background:var(--blue); color:#fff; font-weight:700; font-size:15px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:wait; }
  .badge { display:inline-block; padding:6px 12px; border-radius:999px; font-weight:700; font-size:13px; margin-bottom:12px; }
  .ok { background:rgba(34,197,94,.2); color:#86efac; }
  .warn { background:rgba(245,158,11,.2); color:#fde68a; }
  .danger { background:rgba(239,68,68,.25); color:#fca5a5; }
  .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:10px; margin:12px 0; }
  .stat { background:#0f172a; border-radius:10px; padding:10px; text-align:center; }
  .stat b { display:block; font-size:22px; }
  .stat span { font-size:12px; color:var(--muted); }
  .cls-list { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
  .pill { background:#0f172a; border:1px solid var(--line); border-radius:8px; padding:6px 10px; font-size:13px; }
  .rec { margin-top:12px; padding:12px; border-radius:10px; background:#0f172a; font-size:14px; line-height:1.45; }
  .preview img { width:100%; border-radius:10px; border:1px solid var(--line); display:block; }
  .empty { height:360px; display:grid; place-items:center; color:var(--muted); border:1px dashed var(--line); border-radius:10px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Traffic Monitor &amp; Emergency Vehicle Alert</h1>
  <p class="sub">Fine-tuned YOLO26n · Dem 5 loai xe · Quy doi tai giao thong PCU · Canh bao un tac &amp; xe cuu thuong</p>
  <div class="grid">
    <div class="card">
      <form id="f">
        <label for="file">Chon anh giao thong (.jpg / .png)</label>
        <input id="file" name="file" type="file" accept="image/*" required />
        <button id="btn" type="submit">Phan tich giao thong</button>
      </form>
      <div id="res" style="margin-top:18px; display:none;">
        <div id="badge" class="badge ok"></div>
        <div class="stats">
          <div class="stat"><b id="sTot">0</b><span>Tong xe</span></div>
          <div class="stat"><b id="sPcu">0.0</b><span>Tai PCU</span></div>
          <div class="stat"><b id="sMs">0</b><span>ms/anh</span></div>
        </div>
        <div class="cls-list" id="clsList"></div>
        <div class="rec" id="rec"></div>
      </div>
    </div>
    <div class="card preview">
      <div id="empty" class="empty">Tai anh len de xem ket qua nhan dien &amp; quyet dinh canh bao</div>
      <img id="outImg" style="display:none;" alt="Annotated traffic result" />
    </div>
  </div>
</div>
<script>
const f = document.getElementById("f"), btn = document.getElementById("btn");
f.onsubmit = async (e) => {
  e.preventDefault();
  const fd = new FormData(f);
  btn.disabled = true; btn.textContent = "Dang xu ly...";
  try {
    const r = await fetch("/api/predict", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) { alert(d.error || "Loi xu ly"); return; }
    document.getElementById("res").style.display = "block";
    document.getElementById("empty").style.display = "none";
    const img = document.getElementById("outImg");
    img.src = "data:image/jpeg;base64," + d.image_b64;
    img.style.display = "block";
    document.getElementById("sTot").textContent = d.total_vehicles;
    document.getElementById("sPcu").textContent = d.pcu_load.toFixed(1);
    document.getElementById("sMs").textContent = d.latency_ms.toFixed(0);
    const badge = document.getElementById("badge");
    if (d.ambulance_alert) { badge.className = "badge danger"; badge.textContent = "CANH BAO XE CUU THUONG"; }
    else if (d.congestion_alert) { badge.className = "badge danger"; badge.textContent = "CANH BAO UN TAC"; }
    else if (d.traffic_status === "DONG DUC") { badge.className = "badge warn"; badge.textContent = "LUU LUONG DONG"; }
    else { badge.className = "badge ok"; badge.textContent = "THONG THOANG"; }
    document.getElementById("clsList").innerHTML = Object.entries(d.counts)
      .map(([k,v]) => `<div class="pill"><b>${k}:</b> ${v}</div>`).join("");
    document.getElementById("rec").textContent = d.recommendation;
  } finally {
    btn.disabled = false; btn.textContent = "Phan tich giao thong";
  }
};
</script>
</body>
</html>
"""


def start_web_server(model: YOLO, conf: float, imgsz: int, host: str, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                self._send_json({"status": "ok", "conf": conf, "imgsz": imgsz})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/predict":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                content_type = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in content_type:
                    self._send_json({"error": "Expected multipart/form-data"}, 400)
                    return
                content_len = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_len)
                msg = BytesParser(policy=email_default_policy).parsebytes(
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + raw_body
                )
                raw_bytes = None
                for part in msg.iter_parts():
                    if part.get_param("name", header="content-disposition") == "file":
                        raw_bytes = part.get_payload(decode=True)
                        break
                if not raw_bytes:
                    self._send_json({"error": "Missing image file"}, 400)
                    return
                img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
                dets, ms = run_image_inference(model, img, conf=conf, imgsz=imgsz)
                dec = evaluate_single_frame(dets)
                annotated = render_annotated_image(img, dets, dec)
                buf = io.BytesIO()
                annotated.save(buf, format="JPEG", quality=90)
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                self._send_json({
                    "counts": dec.counts,
                    "total_vehicles": dec.total_vehicles,
                    "pcu_load": dec.pcu_load,
                    "traffic_status": dec.traffic_status,
                    "ambulance_alert": dec.ambulance_alert,
                    "congestion_alert": dec.congestion_alert,
                    "recommendation": dec.recommendation,
                    "latency_ms": round(ms, 1),
                    "image_b64": b64,
                })
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, 500)

        def log_message(self, fmt: str, *args) -> None:  # noqa: A002
            print(f"[app] {self.address_string()} - {fmt % args}")

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Traffic Monitor Web App running at http://{host}:{port} (conf={conf:.2f}, imgsz={imgsz})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Traffic Monitor & Emergency Vehicle Alert App.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--conf", type=float, default=None, help="Override models/conf.txt")
    parser.add_argument("--imgsz", type=int, default=read_train_imgsz())
    parser.add_argument("--image", type=Path, default=None, help="Run inference on a single image")
    parser.add_argument("--video", type=Path, default=None, help="Run tracked inference + N/M alert on a video")
    parser.add_argument("--out", type=Path, default=None, help="Output path for --image or --video")
    parser.add_argument("--make-demo", action="store_true", help="Generate docs/demo.gif from test samples")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if not args.model.exists():
        raise FileNotFoundError(f"Missing model weights at {args.model}. Run `python src/train.py` first.")

    conf = args.conf if args.conf is not None else load_locked_conf()
    model = YOLO(str(args.model))

    if args.make_demo:
        generate_demo_gif(model, conf=conf, imgsz=args.imgsz, out_gif=ROOT / "docs" / "demo.gif")
    elif args.image is not None:
        out_path = args.out or (ROOT / "docs" / "demo" / f"pred_{args.image.name}")
        result = process_image_file(model, args.image, out_path, conf=conf, imgsz=args.imgsz)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.video is not None:
        out_path = args.out or (ROOT / "docs" / "demo" / f"pred_{args.video.stem}.mp4")
        result = process_video_file(model, args.video, out_path, conf=conf, imgsz=args.imgsz)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        start_web_server(model, conf=conf, imgsz=args.imgsz, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
