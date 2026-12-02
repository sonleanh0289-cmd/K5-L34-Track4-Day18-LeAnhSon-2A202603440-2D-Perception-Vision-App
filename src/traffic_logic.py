"""Decision logic and temporal smoothing for the Traffic Monitor & Emergency Alert app.

Turns raw YOLO detections into actionable traffic decisions:
1. Per-class vehicle counts.
2. Passenger Car Unit (PCU) traffic load index -> Clear / Busy / Congested.
3. Priority Ambulance alert.
4. N/M-frame hysteresis anti-flicker filter + sliding median smoothing for video streams.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from statistics import median
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont

CLASS_NAMES = {
    0: "Ambulance",
    1: "Bus",
    2: "Car",
    3: "Motorcycle",
    4: "Truck",
}

# Passenger Car Unit (PCU) weights representing road-space load per vehicle type
PCU_WEIGHTS = {
    "Motorcycle": 0.5,
    "Car": 1.0,
    "Ambulance": 1.5,
    "Bus": 2.5,
    "Truck": 2.5,
}

CLASS_COLORS_RGB = {
    "Ambulance": (239, 68, 68),
    "Bus": (245, 158, 11),
    "Car": (37, 99, 235),
    "Motorcycle": (16, 185, 129),
    "Truck": (139, 92, 246),
}


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    xyxy: tuple[float, float, float, float]
    track_id: int | None = None


@dataclass
class FrameDecision:
    counts: dict[str, int]
    total_vehicles: int
    pcu_load: float
    traffic_status: str          # "THONG THOANG" | "DONG DUC" | "UN TAC"
    ambulance_detected: bool
    ambulance_alert: bool
    congestion_alert: bool
    recommendation: str


@dataclass
class HysteresisAlert:
    """Anti-flicker alert: turns ON after n_on consecutive True frames, OFF after m_off False frames."""

    n_on: int = 3
    m_off: int = 5
    on_run: int = 0
    off_run: int = 0
    active: bool = False

    def update(self, seen: bool) -> bool:
        self.on_run = self.on_run + 1 if seen else 0
        self.off_run = 0 if seen else self.off_run + 1
        if self.on_run >= self.n_on:
            self.active = True
        if self.off_run >= self.m_off:
            self.active = False
        return self.active


@dataclass
class VideoTrafficState:
    """Maintains temporal smoothing and unique tracked IDs across a video."""

    ambulance_filter: HysteresisAlert = field(default_factory=lambda: HysteresisAlert(n_on=2, m_off=4))
    congestion_filter: HysteresisAlert = field(default_factory=lambda: HysteresisAlert(n_on=3, m_off=5))
    pcu_window: deque[float] = field(default_factory=lambda: deque(maxlen=7))
    unique_ids_by_class: dict[str, set[int]] = field(
        default_factory=lambda: {name: set() for name in CLASS_NAMES.values()}
    )

    def step(self, detections: Iterable[Detection]) -> FrameDecision:
        raw = evaluate_single_frame(detections)
        for det in detections:
            if det.track_id is not None and det.cls_name in self.unique_ids_by_class:
                self.unique_ids_by_class[det.cls_name].add(det.track_id)

        self.pcu_window.append(raw.pcu_load)
        smooth_pcu = float(median(self.pcu_window))
        amb_alert = self.ambulance_filter.update(raw.ambulance_detected)
        cong_alert = self.congestion_filter.update(smooth_pcu >= 8.0)

        status = classify_pcu(smooth_pcu)
        rec = build_recommendation(status, amb_alert, cong_alert, smooth_pcu)
        return FrameDecision(
            counts=raw.counts,
            total_vehicles=raw.total_vehicles,
            pcu_load=round(smooth_pcu, 2),
            traffic_status=status,
            ambulance_detected=raw.ambulance_detected,
            ambulance_alert=amb_alert,
            congestion_alert=cong_alert,
            recommendation=rec,
        )


def classify_pcu(pcu: float) -> str:
    if pcu >= 8.0:
        return "UN TAC"
    if pcu >= 4.0:
        return "DONG DUC"
    return "THONG THOANG"


def build_recommendation(status: str, amb_alert: bool, cong_alert: bool, pcu: float) -> str:
    if amb_alert and cong_alert:
        return "KHAN CAP: Phat hien xe cuu thuong trong khu vuc un tac! Mo luong uu tien ngay."
    if amb_alert:
        return "UU TIEN: Phat hien xe cuu thuong - nhap nhay den uu tien / nhuong lan."
    if cong_alert or status == "UN TAC":
        return f"CANH BAO UN TAC (PCU={pcu:.1f}): Can phan luong hoac keo dai den xanh."
    if status == "DONG DUC":
        return f"Luu luong dong (PCU={pcu:.1f}): Theo doi them."
    return f"Giao thong thong thoang (PCU={pcu:.1f})."


def evaluate_single_frame(detections: Iterable[Detection]) -> FrameDecision:
    counts = Counter({name: 0 for name in CLASS_NAMES.values()})
    for det in detections:
        counts[det.cls_name] += 1

    pcu = sum(counts[name] * PCU_WEIGHTS.get(name, 1.0) for name in CLASS_NAMES.values())
    status = classify_pcu(pcu)
    amb_seen = counts["Ambulance"] > 0
    cong_seen = pcu >= 8.0
    return FrameDecision(
        counts=dict(counts),
        total_vehicles=sum(counts.values()),
        pcu_load=round(pcu, 2),
        traffic_status=status,
        ambulance_detected=amb_seen,
        ambulance_alert=amb_seen,
        congestion_alert=cong_seen,
        recommendation=build_recommendation(status, amb_seen, cong_seen, pcu),
    )


def _load_font(size: int = 15) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_annotated_image(
    image: Image.Image,
    detections: list[Detection],
    decision: FrameDecision,
    subtitle: str | None = None,
) -> Image.Image:
    """Draw detections plus a clean HUD decision bar at the top of the image."""
    img = image.convert("RGB")
    w, h = img.size
    bar_h = 66
    canvas = Image.new("RGB", (w, h + bar_h), (18, 24, 38))
    canvas.paste(img, (0, bar_h))

    draw = ImageDraw.Draw(canvas)
    font_bold = _load_font(15)
    font_small = _load_font(12)

    # Top banner color reflects alert priority
    if decision.ambulance_alert:
        badge_bg = (220, 38, 38)
        badge_text = "ALERT: AMBULANCE"
    elif decision.congestion_alert or decision.traffic_status == "UN TAC":
        badge_bg = (234, 88, 12)
        badge_text = "ALERT: UN TAC"
    elif decision.traffic_status == "DONG DUC":
        badge_bg = (202, 138, 4)
        badge_text = "DONG DUC"
    else:
        badge_bg = (22, 163, 74)
        badge_text = "THONG THOANG"

    draw.rectangle([10, 8, 170, 34], fill=badge_bg)
    draw.text((18, 12), badge_text, fill=(255, 255, 255), font=font_bold)

    counts_str = " | ".join(
        f"{k}:{v}" for k, v in decision.counts.items() if v > 0
    ) or "Khong co xe"
    header_info = f"Tong: {decision.total_vehicles} xe | PCU: {decision.pcu_load:.1f} | {counts_str}"
    draw.text((180, 12), header_info, fill=(241, 245, 249), font=font_small)

    bottom_line = subtitle if subtitle else decision.recommendation
    draw.text((12, 40), bottom_line, fill=(203, 213, 225), font=font_small)

    # Draw bounding boxes shifted down by bar_h
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        y1_s, y2_s = y1 + bar_h, y2 + bar_h
        color = CLASS_COLORS_RGB.get(det.cls_name, (255, 255, 255))
        draw.rectangle([x1, y1_s, x2, y2_s], outline=color, width=3)
        tid = f"#{det.track_id} " if det.track_id is not None else ""
        label = f"{tid}{det.cls_name} {det.conf:.2f}"
        tw = len(label) * 7 + 8
        draw.rectangle([x1, max(bar_h, y1_s - 18), x1 + tw, y1_s], fill=color)
        draw.text((x1 + 4, max(bar_h, y1_s - 16)), label, fill=(255, 255, 255), font=font_small)

    return canvas
