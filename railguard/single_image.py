"""Single-image add-ons studied in the ablation (see docs and outputs/real_eval/DECISIONS.txt).

F  L-only fallback. M2 pairs L with E and abstains when no E has enough evidence, which
   happens in crowded frames where people hide the platform edge. A violation only needs L
   ("feet beyond the safety line"), so when M2 abstains a separate detector looks for the
   platform-side edge of the painted stripe: a line with *no paint just on the platform side
   and paint just on the track side*. E is then replaced by the image border on the track
   side, so "beyond L" can still be judged; "beyond E" cannot.

R  Reflection filter. The stainless train body and door glass mirror passengers, and YOLO
   detects the mirror images. Their feet lie well beyond E, on the train. A detection whose
   foot is beyond E by more than ``margin_frac`` × its box width is dropped as a reflection.

H  Height-based E prior for R in L-only fallback frames. There E is the image border, so R
   cannot fire, and mirror images on the train body become false alarms. By perspective, the
   L->E distance at a person's foot scales with the person's box height, so E is estimated per
   detection as L + ``kappa`` × box height (kappa measured on val hand labels), and R's rule is
   applied against that estimate.

The track side is a mounting property of the camera, not a calibration: the train is on
the right of RailEye3D's ``front-left`` cameras.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .boundaries import _candidate_segments, paint_mask
from .detection import Person
from .geometry import HazardZone, Segment

WORK_SHORT_SIDE = 600
OFFSET_PX = 2.5          # sampling offset on each side of a candidate edge (work resolution)
MIN_SUPPORT = 0.5        # fraction of samples showing platform-no-paint / track-paint
MIN_SPAN = 0.25          # supported vertical extent as a fraction of image height
NEAR_BEST = 0.8          # candidates within this fraction of the best score compete


def track_side_for(sequence: str) -> str:
    """'right' for front-left cameras (train on the right), 'left' for front-right ones."""
    if sequence.endswith("-left"):
        return "right"
    if sequence.endswith("-right"):
        return "left"
    raise ValueError(f"unknown camera mounting for {sequence!r}")


def boxes_mask(people, shape: tuple[int, int]) -> np.ndarray:
    """Binary mask of detected person boxes (uint8, 0/1)."""
    mask = np.zeros(shape[:2], np.uint8)
    for p in people:
        x1, y1, x2, y2 = (int(round(v)) for v in p.bbox)
        mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 1
    return mask


def _clip_infinite(a: np.ndarray, d: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Endpoints of the line a + t d inside [0, w-1] x [0, h-1]."""
    ts = []
    for axis, limit in ((0, w - 1), (1, h - 1)):
        if abs(d[axis]) > 1e-9:
            for bound in (0.0, float(limit)):
                t = (bound - a[axis]) / d[axis]
                q = a + t * d
                if -1e-6 <= q[0] <= w - 1 + 1e-6 and -1e-6 <= q[1] <= h - 1 + 1e-6:
                    ts.append(t)
    if len(ts) < 2:
        return None
    return a + min(ts) * d, a + max(ts) * d


def estimate_safety_line(image: np.ndarray, track_side: str, person_mask: np.ndarray | None = None,
                         color: str = "both") -> Segment | None:
    """Platform-side edge of the painted safety stripe, without needing E."""
    if track_side not in ("left", "right"):
        raise ValueError("track_side must be 'left' or 'right'")
    oh, ow = image.shape[:2]
    scale = min(1.0, WORK_SHORT_SIDE / float(min(oh, ow)))
    w, h = max(32, int(round(ow * scale))), max(32, int(round(oh * scale)))
    work = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) if scale < 1 else image
    person = None
    if person_mask is not None and np.any(person_mask):
        person = cv2.resize((person_mask > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    paint = paint_mask(work, color) > 0
    segments = _candidate_segments(work, "color", color, False, "hsv", exclude_mask=person)
    sign = 1.0 if track_side == "right" else -1.0
    scored = []
    for seg in segments:
        a = np.array(seg.a, float)
        d = np.subtract(seg.b, seg.a).astype(float)
        d /= max(np.linalg.norm(d), 1e-9)
        if abs(d[1]) < 0.4 * abs(d[0]):          # platform edges run along the view, not across
            continue
        ends = _clip_infinite(a, d, w, h)
        if ends is None:
            continue
        p0, p1 = ends
        n = np.array([-d[1], d[0]])
        if n[0] * sign < 0:                       # normal points to the track side
            n = -n
        count = max(2, int(np.linalg.norm(p1 - p0) / 2))
        pts = p0 + np.linspace(0, 1, count)[:, None] * (p1 - p0)
        track_pts = np.rint(pts + OFFSET_PX * n).astype(int)
        plat_pts = np.rint(pts - OFFSET_PX * n).astype(int)
        inside = ((track_pts[:, 0] >= 0) & (track_pts[:, 0] < w) & (track_pts[:, 1] >= 0) & (track_pts[:, 1] < h)
                  & (plat_pts[:, 0] >= 0) & (plat_pts[:, 0] < w) & (plat_pts[:, 1] >= 0) & (plat_pts[:, 1] < h))
        if person is not None:
            c = np.rint(pts).astype(int)
            ok = (c[:, 0] >= 0) & (c[:, 0] < w) & (c[:, 1] >= 0) & (c[:, 1] < h)
            occluded = np.zeros(len(pts), bool)
            occluded[ok] = person[c[ok, 1], c[ok, 0]] > 0
            inside &= ~occluded
        if inside.sum() < 10:
            continue
        tp, pp = track_pts[inside], plat_pts[inside]
        good = paint[tp[:, 1], tp[:, 0]] & ~paint[pp[:, 1], pp[:, 0]]
        support = float(good.mean())
        if not good.any():
            continue
        ys = pts[inside][good, 1]
        span = float(ys.max() - ys.min()) / h
        if support < MIN_SUPPORT or span < MIN_SPAN:
            continue
        # position of the line at 70% height, used to prefer the platform-most candidate
        x_ref = a[0] + d[0] * ((0.7 * h - a[1]) / d[1])
        scored.append((support * span, x_ref, ys.min(), ys.max(), a, d))
    if not scored:
        return None
    best = max(s[0] for s in scored)
    near = [s for s in scored if s[0] >= NEAR_BEST * best]
    # Mirror images of the stripe on the train lie on the track side of the real stripe.
    pick = min(near, key=lambda s: s[1] * sign)
    _, _, y0, y1, a, d = pick
    q0 = a + d * ((y0 - a[1]) / d[1])
    q1 = a + d * ((y1 - a[1]) / d[1])
    sx, sy = (ow - 1) / max(w - 1, 1), (oh - 1) / max(h - 1, 1)
    return Segment((float(q0[0] * sx), float(q0[1] * sy)), (float(q1[0] * sx), float(q1[1] * sy)))


def half_zone(safety: Segment, width: int, height: int, track_side: str) -> HazardZone | None:
    """Zone from L alone: L extended over the image, E = image border on the track side."""
    a = np.array(safety.a, float)
    d = np.subtract(safety.b, safety.a).astype(float)
    d /= max(np.linalg.norm(d), 1e-9)
    ends = _clip_infinite(a, d, width, height)
    if ends is None:
        return None
    x_border = float(width - 1) if track_side == "right" else 0.0
    zone = HazardZone(Segment(tuple(ends[0]), tuple(ends[1])),
                      Segment((x_border, 0.0), (x_border, float(height - 1))))
    try:
        zone.polygon()
    except (ValueError, cv2.error):
        return None
    return zone


def drop_reflections(people: list[Person], zone: HazardZone | None,
                     margin_frac: float = 0.5) -> list[Person]:
    """Remove detections whose bbox foot lies beyond E by more than margin_frac × box width."""
    if zone is None:
        return list(people)
    kept = []
    for p in people:
        x1, y1, x2, y2 = p.bbox
        _, d_e = zone.signed_distances(((x1 + x2) / 2.0, y2))
        if not (math.isfinite(d_e) and d_e > margin_frac * (x2 - x1)):
            kept.append(p)
    return kept


def drop_reflections_l_only(people: list[Person], zone: HazardZone | None, kappa: float,
                            margin_frac: float = 0.5) -> list[Person]:
    """R against an estimated E: drop if the foot is beyond L by > kappa·h + margin_frac·w.

    Only L of ``zone`` is used, so this works for zones from :func:`half_zone`.
    """
    if zone is None:
        return list(people)
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    kept = []
    for p in people:
        x1, y1, x2, y2 = p.bbox
        d_l, _ = zone.signed_distances(((x1 + x2) / 2.0, y2))
        if not (math.isfinite(d_l) and d_l > kappa * (y2 - y1) + margin_frac * (x2 - x1)):
            kept.append(p)
    return kept
