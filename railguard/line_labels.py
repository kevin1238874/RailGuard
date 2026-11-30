"""Hand-labelled ground truth for the safety line and platform edge (L/E).

RailEye3D has no line coordinates, so M2 can only be scored after drawing them by hand.
One JSON file per sequence holds *keyframes*; the camera is mounted on the train, so the
view drifts slightly while passengers board and a single pair is not enough. Lines between
keyframes are linearly interpolated, and outside the labelled range the nearest keyframe
is used.

Each keyframe can hold three polylines in original-image pixels:

``L_safe``   platform-side edge of the painted safety stripe (code convention for L)
``L_track``  track-side edge of the same stripe
``E``        outer edge of the platform surface (where the platform ends)

Labelling both stripe edges lets the evaluation test which convention the dataset's
``beyond_safety_line`` labels follow, instead of assuming one. Polylines (two or more
points) allow for lens curvature; :func:`fit_segment` reduces them to the straight
segment the pipeline uses.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .geometry import HazardZone, Segment

LINE_NAMES = ("L_safe", "L_track", "E")
FORMAT_VERSION = 1
Points = list[tuple[float, float]]


# ----------------------------------------------------------------------------- geometry

def normalize_order(points) -> Points:
    """Order points along the line so interpolation pairs matching ends.

    Mostly vertical lines run top to bottom (increasing y); mostly horizontal lines run
    left to right. Points are projected on the principal axis, so click order is irrelevant.
    """
    pts = [(float(x), float(y)) for x, y in points]
    if len(pts) < 2:
        return pts
    arr = np.asarray(pts)
    centred = arr - arr.mean(axis=0)
    direction = np.linalg.svd(centred, full_matrices=False)[2][0]
    if abs(direction[1]) >= abs(direction[0]):
        direction = direction if direction[1] > 0 else -direction
    else:
        direction = direction if direction[0] > 0 else -direction
    order = np.argsort(centred @ direction, kind="stable")
    return [pts[i] for i in order]


def resample(points, count: int) -> Points:
    """Resample an ordered polyline to ``count`` points evenly spaced by arc length."""
    pts = np.asarray(points, dtype=float)
    if len(pts) < 2 or count < 2:
        raise ValueError("resample needs at least two points")
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        raise ValueError("polyline has zero length")
    targets = np.linspace(0.0, cum[-1], count)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def interpolate_polyline(a, b, t: float) -> Points:
    """Blend two ordered polylines; ``t=0`` gives ``a`` and ``t=1`` gives ``b``."""
    count = max(len(a), len(b), 2)
    ra, rb = np.asarray(resample(a, count)), np.asarray(resample(b, count))
    out = (1.0 - t) * ra + t * rb
    return [(float(x), float(y)) for x, y in out]


def fit_segment(points) -> Segment:
    """Total-least-squares straight line through the points, clipped to their extent."""
    pts = np.asarray(normalize_order(points), dtype=float)
    if len(pts) < 2:
        raise ValueError("a line needs at least two points")
    if len(pts) == 2:
        return Segment(tuple(pts[0]), tuple(pts[1]))
    centre = pts.mean(axis=0)
    direction = np.linalg.svd(pts - centre, full_matrices=False)[2][0]
    proj = (pts - centre) @ direction
    a, b = centre + proj.min() * direction, centre + proj.max() * direction
    if (b - a) @ (pts[-1] - pts[0]) < 0:
        a, b = b, a
    return Segment((float(a[0]), float(a[1])), (float(b[0]), float(b[1])))


def polyline_x_at_y(points, y: float) -> float:
    """x of the polyline at image row ``y``; NaN outside its vertical extent."""
    pts = normalize_order(points)
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        lo, hi = min(y0, y1), max(y0, y1)
        if lo <= y <= hi:
            if abs(y1 - y0) < 1e-9:
                return (x0 + x1) / 2.0
            return x0 + (x1 - x0) * (y - y0) / (y1 - y0)
    return float("nan")


def distance_to_polyline(point, points) -> float:
    """Unsigned shortest distance from ``point`` to the polyline."""
    p = np.asarray(point, dtype=float)
    pts = np.asarray(normalize_order(points), dtype=float)
    best = math.inf
    for a, b in zip(pts, pts[1:]):
        ab = b - a
        denom = float(ab @ ab)
        t = 0.0 if denom <= 0 else float(np.clip((p - a) @ ab / denom, 0.0, 1.0))
        best = min(best, float(np.linalg.norm(p - (a + t * ab))))
    return best


# ----------------------------------------------------------------------------- model

@dataclass
class Keyframe:
    frame: int
    lines: dict[str, Points] = field(default_factory=dict)
    uncertain: list[str] = field(default_factory=list)
    note: str = ""
    updated: str = ""

    def to_dict(self) -> dict:
        out: dict = {"frame": self.frame}
        for name in LINE_NAMES:
            pts = self.lines.get(name) or []
            out[name] = [[round(x, 2), round(y, 2)] for x, y in pts]
        out["uncertain"] = [n for n in LINE_NAMES if n in self.uncertain]
        out["note"] = self.note
        out["updated"] = self.updated
        return out


@dataclass
class LineLabels:
    sequence: str
    image_size: tuple[int, int]  # (width, height)
    keyframes: list[Keyframe] = field(default_factory=list)
    annotator: str = ""
    # Non-keyframe frames whose interpolated lines were checked by eye and accepted.
    reviewed: list[int] = field(default_factory=list)

    # -- (de)serialisation
    @classmethod
    def from_dict(cls, raw: dict) -> "LineLabels":
        if not isinstance(raw, dict):
            raise ValueError("labels must be a JSON object")
        if raw.get("version", FORMAT_VERSION) != FORMAT_VERSION:
            raise ValueError(f"unsupported label format version {raw.get('version')!r}")
        sequence = str(raw.get("sequence") or "")
        if not sequence:
            raise ValueError("labels need a sequence name")
        size = raw.get("image_size")
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or not all(isinstance(v, (int, float)) and v > 0 for v in size)):
            raise ValueError("image_size must be [width, height]")
        width, height = int(size[0]), int(size[1])
        frames_seen: set[int] = set()
        keyframes = []
        for item in raw.get("keyframes") or []:
            if not isinstance(item, dict):
                raise ValueError("each keyframe must be an object")
            frame = item.get("frame")
            if not isinstance(frame, int) or isinstance(frame, bool) or frame < 0:
                raise ValueError(f"invalid keyframe index {frame!r}")
            if frame in frames_seen:
                raise ValueError(f"duplicate keyframe {frame}")
            frames_seen.add(frame)
            lines = {}
            for name in LINE_NAMES:
                pts = item.get(name) or []
                if not isinstance(pts, list):
                    raise ValueError(f"{name} must be a list of points")
                clean = []
                for p in pts:
                    if (not isinstance(p, (list, tuple)) or len(p) != 2
                            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p)):
                        raise ValueError(f"frame {frame} {name}: bad point {p!r}")
                    x, y = float(p[0]), float(p[1])
                    if not (-1 <= x <= width + 1 and -1 <= y <= height + 1):
                        raise ValueError(f"frame {frame} {name}: point {p!r} outside image")
                    clean.append((min(max(x, 0.0), width - 1.0), min(max(y, 0.0), height - 1.0)))
                if len(clean) == 1:
                    raise ValueError(f"frame {frame} {name}: a line needs at least two points")
                if clean:
                    lines[name] = normalize_order(clean)
            uncertain = [n for n in (item.get("uncertain") or []) if n in LINE_NAMES]
            keyframes.append(Keyframe(frame, lines, uncertain, str(item.get("note") or ""),
                                      str(item.get("updated") or "")))
        keyframes.sort(key=lambda k: k.frame)
        reviewed = raw.get("reviewed") or []
        if not isinstance(reviewed, list) or not all(
                isinstance(f, int) and not isinstance(f, bool) and f >= 0 for f in reviewed):
            raise ValueError("reviewed must be a list of frame indices")
        reviewed = sorted(set(reviewed) - frames_seen)
        return cls(sequence, (width, height), keyframes, str(raw.get("annotator") or ""), reviewed)

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "sequence": self.sequence,
            "image_size": list(self.image_size),
            "coordinates": "pixels",
            "annotator": self.annotator,
            "lines": {
                "L_safe": "platform-side edge of the painted safety stripe",
                "L_track": "track-side edge of the painted safety stripe",
                "E": "outer edge of the platform surface",
            },
            "keyframes": [k.to_dict() for k in sorted(self.keyframes, key=lambda k: k.frame)],
            "reviewed": sorted(self.reviewed),
        }

    def is_checked(self, frame: int) -> bool:
        """True when ``frame`` is a keyframe or its interpolated lines were accepted."""
        return frame in self.reviewed or self.keyframe(frame) is not None

    # -- queries
    def keyframe(self, frame: int) -> Keyframe | None:
        return next((k for k in self.keyframes if k.frame == frame), None)

    def lines_at(self, frame: int) -> dict[str, Points]:
        """Ground-truth polylines at ``frame``, interpolated per line between keyframes.

        Each line is interpolated independently between the nearest keyframes that contain
        it, so a keyframe that skips a line does not break interpolation of the others.
        """
        out: dict[str, Points] = {}
        for name in LINE_NAMES:
            having = [k for k in self.keyframes if k.lines.get(name)]
            if not having:
                continue
            before = [k for k in having if k.frame <= frame]
            after = [k for k in having if k.frame >= frame]
            if before and after:
                a, b = before[-1], after[0]
                if a.frame == b.frame:
                    out[name] = list(a.lines[name])
                else:
                    t = (frame - a.frame) / (b.frame - a.frame)
                    out[name] = interpolate_polyline(a.lines[name], b.lines[name], t)
            else:
                out[name] = list((before[-1] if before else after[0]).lines[name])
        return out

    def zone_at(self, frame: int, safety_line: str = "L_safe") -> HazardZone | None:
        """Pipeline zone (straight L and E) at ``frame``, or None if a line is missing."""
        if safety_line not in ("L_safe", "L_track"):
            raise ValueError("safety_line must be 'L_safe' or 'L_track'")
        lines = self.lines_at(frame)
        if safety_line not in lines or "E" not in lines:
            return None
        zone = HazardZone(fit_segment(lines[safety_line]), fit_segment(lines["E"]))
        zone.polygon()  # validates that L and E form a proper zone
        return zone


# ----------------------------------------------------------------------------- storage

def label_path(labels_dir: str | Path, sequence: str) -> Path:
    return Path(labels_dir) / f"{sequence}.json"


def load_labels(path: str | Path) -> LineLabels:
    with Path(path).open(encoding="utf-8") as stream:
        return LineLabels.from_dict(json.load(stream))


def save_labels(labels: LineLabels, path: str | Path) -> Path:
    """Atomic write, so a crash during autosave never leaves a truncated file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(labels.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
