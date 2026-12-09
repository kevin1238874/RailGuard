"""Single-image inference with the configuration selected on val (docs/RESULTS.md §9).

    image ─► YOLO (people) ─► P: person boxes masked ─► M2 L/E ──┬─► R: drop reflections beyond E
                                                                  └─ M2 abstains ─► F: L only
                                                                                    └─► H: E ≈ L + κ·h
                                                       ─► M4 SAFE / DANGER / UNKNOWN per person and frame

The zone step (:func:`estimate_zone_single`) is the exact code the ablation used, and
:func:`run_on_detections` applies the same filter and the same M4 call as the evaluation,
so the demo reproduces the reported numbers frame by frame (``railguard demo --check``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import cv2
import numpy as np

from .boundaries import estimate_zone
from .detection import Person, YOLODetector
from .geometry import HazardZone
from .pipeline import Decision, FrameDecision, aggregate_frame, analyze, draw
from .single_image import (drop_reflections, drop_reflections_l_only, estimate_safety_line,
                           half_zone)


@dataclass(frozen=True)
class Config:
    name: str
    weights: str = "yolo11m.pt"
    conf: float = 0.50
    imgsz: int = 1280
    nms_iou: float = 0.7
    method: str = "hsv_canny_hough"
    R: bool = True
    F: bool = True
    P: bool = True
    H: bool = True
    margin: float = 0.5
    kappa: float = 0.507
    m2_params: tuple = ()        # (name, value) pairs for boundaries.set_m2_params; () = defaults

    def label(self) -> str:
        parts = [self.weights.removesuffix(".pt").upper()]
        # Line detector thresholds: selected on data (CĐ-chọn) or hand-set (CĐ-tay), as in the report.
        parts.append("CĐ-chọn" if self.m2_params else "CĐ-tay")
        parts += [k for k in ("R", "F", "P", "H") if getattr(self, k)]
        return " + ".join(parts)


# Protocol v2 (docs/PROTOCOL_V2.md): M2 thresholds selected on danger_zone + Stockerau, frozen before G3.
M2_V2 = (("canny_scale", 1.4), ("hough_votes_div", 12), ("hough_minlen_frac", 0.13))
FINAL = Config("final", method="lab_hough_ransac", m2_params=M2_V2)
# Protocol v1: same components, hand-set M2 thresholds (docs/RESULTS.md, F1 0.788 on Fels).
FINAL_V1 = Config("final_v1")
# Baseline of the report (section 4.7): same detector and line detector as FINAL, without P/F/R/H
# (F1 0.601 on Fels), so the side-by-side view isolates what P/F/R/H add.
BASELINE = Config("baseline", method="lab_hough_ransac", m2_params=M2_V2, R=False, F=False, P=False, H=False)
CONFIGS = {c.name: c for c in (FINAL, FINAL_V1, BASELINE)}


def person_box_mask(boxes, shape: tuple[int, int]) -> np.ndarray | None:
    """Mask used by P (same rounding as the ablation run that produced the reported numbers)."""
    if not boxes:
        return None
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        mask[max(0, int(y1)):max(0, int(round(y2))), max(0, int(x1)):max(0, int(round(x2)))] = 1
    return mask


def _valid(zone: HazardZone | None) -> HazardZone | None:
    if zone is None:
        return None
    try:
        zone.polygon()
    except (ValueError, cv2.error):
        return None
    return zone


@dataclass
class ZoneEstimate:
    zone: HazardZone | None          # M2 zone, else the L-only half zone (if F), else None
    source: str                      # "m2" | "l_only_fallback" | "none"
    m2_status: str
    m2_zone: HazardZone | None
    fallback_zone: HazardZone | None


def estimate_zone_single(image: np.ndarray, track_side: str, person_boxes=None,
                         method: str = "hsv_canny_hough", fallback: bool = True,
                         m2_params: dict | None = None) -> ZoneEstimate:
    """M2 with optional person masking; if it abstains, the L-only fallback (F)."""
    from .boundaries import set_m2_params
    h, w = image.shape[:2]
    pmask = person_box_mask(person_boxes, (h, w))
    previous = set_m2_params(**(m2_params or {}))
    try:
        result = estimate_zone(image, method=method, preprocess="raw",
                               stripe_convention="safe_side_edge", person_mask=pmask)
    finally:
        set_m2_params(**previous)
    m2_zone = _valid(result.zone)
    fb_zone = None
    if m2_zone is None:
        L = estimate_safety_line(image, track_side, pmask)
        fb_zone = None if L is None else half_zone(L, w, h, track_side)
    if m2_zone is not None:
        return ZoneEstimate(m2_zone, "m2", result.status, m2_zone, None)
    if fallback and fb_zone is not None:
        return ZoneEstimate(fb_zone, "l_only_fallback", result.status, None, fb_zone)
    return ZoneEstimate(None, "none", result.status, None, fb_zone)


def filter_reflections(people: list[Person], est: ZoneEstimate, cfg: Config) -> list[Person]:
    if est.source == "l_only_fallback":
        return drop_reflections_l_only(people, est.zone, cfg.kappa, cfg.margin) if cfg.H else list(people)
    return drop_reflections(people, est.zone, cfg.margin) if cfg.R else list(people)


@dataclass
class Result:
    config: Config
    detections: list[Person]
    kept: list[Person]
    reflections: list[Person]
    estimate: ZoneEstimate
    decisions: list[Decision]
    zone: HazardZone | None
    frame: FrameDecision
    timings_ms: dict[str, float] = field(default_factory=dict)


def run_on_detections(image: np.ndarray, detections: list[Person], track_side: str, cfg: Config,
                      estimate: ZoneEstimate | None = None) -> Result:
    """Everything after the detector; ``estimate`` may be passed in (e.g. from a cache)."""
    t0 = time.perf_counter()
    if estimate is None:
        boxes = [p.bbox for p in detections] if cfg.P else None
        estimate = estimate_zone_single(image, track_side, boxes, cfg.method, cfg.F, dict(cfg.m2_params))
    t1 = time.perf_counter()
    kept = filter_reflections(detections, estimate, cfg)
    kept_ids = {id(p) for p in kept}
    reflections = [p for p in detections if id(p) not in kept_ids]
    decisions, zone, status = analyze(image, kept, estimate.zone, foot_method="bbox")
    status = estimate.source if zone is not None else estimate.m2_status
    frame = aggregate_frame(decisions,
                            observation_status="detections_complete" if kept else "no_detections",
                            calibration_status=status, calibration_valid=zone is not None)
    t2 = time.perf_counter()
    return Result(cfg, detections, kept, reflections, estimate, decisions, zone, frame,
                  {"zone": (t1 - t0) * 1000, "decide": (t2 - t1) * 1000})


class FinalPipeline:
    """Loads each detector once; ``run`` takes a BGR image and the camera's track side."""

    def __init__(self, device=None):
        self.device = device
        self._detectors: dict[tuple, YOLODetector] = {}

    def detector(self, cfg: Config) -> YOLODetector:
        key = (cfg.weights, cfg.conf, cfg.imgsz, cfg.nms_iou)
        if key not in self._detectors:
            self._detectors[key] = YOLODetector("bbox", cfg.weights, cfg.conf, self.device,
                                                imgsz=cfg.imgsz, iou=cfg.nms_iou)
        return self._detectors[key]

    def run(self, image: np.ndarray, track_side: str, cfg: Config = FINAL) -> Result:
        t0 = time.perf_counter()
        people = self.detector(cfg).predict(image)
        t1 = time.perf_counter()
        res = run_on_detections(image, people, track_side, cfg)
        res.timings_ms = {"detect": (t1 - t0) * 1000, **res.timings_ms}
        return res


# ----------------------------------------------------------------------------- drawing

_GREY = (150, 150, 150)


def _dashed_rect(img, p1, p2, color, thickness=2, dash=12):
    x1, y1 = p1
    x2, y2 = p2
    for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, length, dash * 2):
            t0, t1 = s / max(length, 1), min(s + dash, length) / max(length, 1)
            q0 = (int(a[0] + (b[0] - a[0]) * t0), int(a[1] + (b[1] - a[1]) * t0))
            q1 = (int(a[0] + (b[0] - a[0]) * t1), int(a[1] + (b[1] - a[1]) * t1))
            cv2.line(img, q0, q1, color, thickness)


def render(image: np.ndarray, res: Result) -> np.ndarray:
    """Overlay: zone, people (red DANGER / green SAFE), removed reflections dashed grey."""
    canvas = draw(image, res.decisions, res.zone, "")
    scale = max(1.0, min(image.shape[:2]) / 600)
    for p in res.reflections:
        x1, y1, x2, y2 = map(int, p.bbox)
        _dashed_rect(canvas, (x1, y1), (x2, y2), _GREY, max(2, int(2 * scale)))
        cv2.putText(canvas, "REFLECTION", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55 * scale, _GREY, max(1, int(2 * scale)))
    if res.estimate.source == "l_only_fallback" and res.config.H:
        for p in res.kept:   # where H put E for each person (short tick at the foot)
            x1, y1, x2, y2 = p.bbox
            foot = ((x1 + x2) / 2, y2)
            d_l, _ = res.zone.signed_distances(foot)
            a = np.array(res.zone.safety_line.a, float)
            d = np.subtract(res.zone.safety_line.b, res.zone.safety_line.a).astype(float)
            d /= max(np.linalg.norm(d), 1e-9)
            n = np.array([-d[1], d[0]])
            ref = np.array(res.zone.platform_edge.midpoint)
            if np.dot(ref - a, n) < 0:
                n = -n
            base = np.array(foot) - d_l * n                     # foot projected onto L
            e = base + res.config.kappa * (y2 - y1) * n
            half = 0.5 * (x2 - x1) * d * 0.6
            cv2.line(canvas, tuple((e - half).astype(int)), tuple((e + half).astype(int)),
                     (255, 180, 0), max(2, int(2 * scale)))
    return canvas


def to_dict(res: Result) -> dict[str, Any]:
    p_dict = lambda p: {"bbox": [round(v, 1) for v in p.bbox], "confidence": round(p.confidence, 3)}
    return {
        "config": res.config.name,
        "config_label": res.config.label(),
        "frame": res.frame.as_dict(),
        "zone_source": res.estimate.source,
        "m2_status": res.estimate.m2_status,
        "detections": len(res.detections),
        "reflections": [p_dict(p) for p in res.reflections],
        "people": [{**p_dict(Person(d.bbox, d.confidence)), "status": d.status, "reason": d.reason,
                    "foot": [round(v, 1) for v in d.foot_points[0]] if d.foot_points else None}
                   for d in res.decisions],
        "timings_ms": {k: round(v) for k, v in res.timings_ms.items()},
    }


def with_overrides(cfg: Config, **kw) -> Config:
    return replace(cfg, **kw)
