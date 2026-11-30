"""Score M2 line estimates against hand-labelled L/E (see :mod:`railguard.line_labels`).

Per frame and per line, the ground-truth polyline is resampled to evenly spaced points and
each point's perpendicular distance to the *predicted infinite line* is measured:

``mean_px``  mean absolute distance  (overall placement error)
``max_px``   largest distance        (worst point; catches a wrong slope at one end)
``bias_px``  mean signed distance, positive when the prediction lies on the track side
             (towards and beyond E). A consistent bias shifts every SAFE/DANGER boundary.
``angle``    angle between predicted line and the GT line's straight fit, degrees

Zone overlap: for every image row inside the labelled extent, the interval between L and E
is compared for prediction and ground truth (row-wise IoU). A frame where M2 abstains has
IoU 0 and fails every success threshold, so abstaining is never free.

Only the ``sequence``, ``frame``, ``split``, ``image``, ``object_present`` and ``label``
columns of the manifest are used; ``beyond_safety_line`` is never read here.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import pandas as pd

from .geometry import HazardZone, Segment
from .line_labels import (LINE_NAMES, LineLabels, fit_segment, label_path, load_labels,
                          interpolate_polyline, resample, distance_to_polyline)
from .raileye import PERSON_LABELS
from .splitting import evaluation_subset

THRESHOLDS_PX = (10, 25, 50)
CROWD_BINS = ((0, 2, "0-2"), (3, 5, "3-5"), (6, 10_000, "6+"))
SAMPLES = 50


# ----------------------------------------------------------------------------- geometry

def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 1e-12:
        raise ValueError("degenerate direction")
    return v / n


def track_normal(gt_line, gt_l, gt_e) -> np.ndarray:
    """Unit normal of ``gt_line`` pointing to the track side (from L towards E)."""
    seg = fit_segment(gt_line)
    d = _unit(np.subtract(seg.b, seg.a))
    n = np.array([-d[1], d[0]])
    towards_e = np.mean(np.asarray(gt_e, float), axis=0) - np.mean(np.asarray(gt_l, float), axis=0)
    return n if float(n @ towards_e) >= 0 else -n


def line_errors(pred: Segment, gt_points, normal: np.ndarray, samples: int = SAMPLES) -> dict:
    """Distances from GT samples to the predicted infinite line (see module docstring)."""
    a = np.asarray(pred.a, float)
    d = _unit(np.subtract(pred.b, pred.a))
    pts = np.asarray(resample(gt_points, samples), float)
    rel = pts - a
    foot = a + np.outer(rel @ d, d)                   # projection onto the predicted line
    offset = foot - pts
    dist = np.linalg.norm(offset, axis=1)
    signed = np.sign(offset @ normal) * dist
    gt_seg = fit_segment(gt_points)
    g = _unit(np.subtract(gt_seg.b, gt_seg.a))
    angle = math.degrees(math.acos(min(1.0, abs(float(d @ g)))))
    return {"mean_px": float(dist.mean()), "max_px": float(dist.max()),
            "bias_px": float(signed.mean()), "angle_deg": angle}


def _x_at_y_infinite(seg: Segment, y: float) -> float:
    (ax, ay), (bx, by) = seg.a, seg.b
    if abs(by - ay) < 1e-9:
        return float("nan")
    return ax + (bx - ax) * (y - ay) / (by - ay)


def zone_iou(pred: HazardZone, gt_l, gt_e) -> float:
    """Row-wise IoU of the L-E band inside the rows covered by both GT lines.

    Assumes the lines run mostly top-to-bottom, as in RailEye3D's train-side cameras.
    """
    gl, ge = np.asarray(gt_l, float), np.asarray(gt_e, float)
    y0 = max(gl[:, 1].min(), ge[:, 1].min())
    y1 = min(gl[:, 1].max(), ge[:, 1].max())
    if y1 - y0 < 2:
        return float("nan")
    ys = np.arange(math.ceil(y0), math.floor(y1) + 1, dtype=float)
    g0, g1 = np.sort(np.stack([_poly_x(gl, ys), _poly_x(ge, ys)]), axis=0)
    px = np.stack([_line_x(pred.safety_line, ys), _line_x(pred.platform_edge, ys)])
    if np.isnan(px).any():          # a horizontal predicted line covers no row interval
        return 0.0
    p0, p1 = np.sort(px, axis=0)
    overlap = np.clip(np.minimum(g1, p1) - np.maximum(g0, p0), 0.0, None)
    union = float(((g1 - g0) + (p1 - p0) - overlap).sum())
    return float(overlap.sum()) / union if union > 0 else float("nan")


def _poly_x(poly: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """x of a top-to-bottom polyline at each row (rows inside its vertical extent)."""
    order = np.argsort(poly[:, 1], kind="stable")
    return np.interp(ys, poly[order, 1], poly[order, 0])


def _line_x(seg: Segment, ys: np.ndarray) -> np.ndarray:
    (ax, ay), (bx, by) = seg.a, seg.b
    if abs(by - ay) < 1e-9:
        return np.full_like(ys, np.nan)
    return ax + (bx - ax) * (ys - ay) / (by - ay)


def reference_l(gt: dict, convention: str):
    """GT polyline the predicted L is compared with, matching the estimator's convention."""
    if convention == "safe_side_edge":
        return gt.get("L_safe")
    if convention == "track_side_edge":
        return gt.get("L_track")
    if convention == "stripe_center":
        if gt.get("L_safe") and gt.get("L_track"):
            return interpolate_polyline(gt["L_safe"], gt["L_track"], 0.5)
        return None
    raise ValueError(f"unknown stripe convention {convention!r}")


def evaluate_frame(pred: HazardZone | None, gt: dict, convention: str = "safe_side_edge") -> dict:
    """All metrics for one frame. ``gt`` maps line names to polylines (``lines_at``)."""
    gt_l, gt_e = reference_l(gt, convention), gt.get("E")
    if not gt_l or not gt_e:
        raise ValueError("ground truth needs L and E at this frame")
    out: dict = {"has_zone": pred is not None}
    if pred is None:
        for name in ("L", "E"):
            out.update({f"{name}_{k}": float("nan")
                        for k in ("mean_px", "max_px", "bias_px", "angle_deg")})
        out["zone_iou"] = 0.0
        return out
    for name, pred_seg, gt_line in (("L", pred.safety_line, gt_l), ("E", pred.platform_edge, gt_e)):
        errs = line_errors(pred_seg, gt_line, track_normal(gt_line, gt_l, gt_e))
        out.update({f"{name}_{k}": v for k, v in errs.items()})
    iou = zone_iou(pred, gt_l, gt_e)
    out["zone_iou"] = 0.0 if math.isnan(iou) else iou
    return out


# ----------------------------------------------------------------------------- summary

def crowd_bin(n: int) -> str:
    return next(label for lo, hi, label in CROWD_BINS if lo <= n <= hi)


def summarize(frames: pd.DataFrame, thresholds: Iterable[int] = THRESHOLDS_PX) -> dict:
    """Aggregate per-frame rows. Success rates use *all* frames: abstaining counts as failure."""
    n = len(frames)
    if n == 0:
        return {"frames": 0}
    ok = frames[frames["has_zone"]]
    worst = frames[["L_max_px", "E_max_px"]].max(axis=1, skipna=False)
    out = {
        "frames": int(n),
        "abstain_rate": round(1 - len(ok) / n, 4),
        "zone_iou_mean": round(float(frames["zone_iou"].mean()), 4),
    }
    for t in thresholds:
        out[f"success@{t}px"] = round(float((worst <= t).sum()) / n, 4)
        out[f"L_success@{t}px"] = round(float((frames["L_max_px"] <= t).sum()) / n, 4)
        out[f"E_success@{t}px"] = round(float((frames["E_max_px"] <= t).sum()) / n, 4)
    for name in ("L", "E"):
        if len(ok):
            out[f"{name}_mean_px_median"] = round(float(ok[f"{name}_mean_px"].median()), 2)
            out[f"{name}_mean_px_mean"] = round(float(ok[f"{name}_mean_px"].mean()), 2)
            out[f"{name}_bias_px_median"] = round(float(ok[f"{name}_bias_px"].median()), 2)
            out[f"{name}_angle_deg_median"] = round(float(ok[f"{name}_angle_deg"].median()), 2)
    return out


def summary_table(frames: pd.DataFrame) -> pd.DataFrame:
    """One row per (method, preprocess, convention, split, crowd group incl. 'all')."""
    keys = ["method", "preprocess", "convention", "split"]
    rows = []
    for key, group in frames.groupby(keys, sort=False):
        base = dict(zip(keys, key))
        rows.append({**base, "crowd": "all", **summarize(group)})
        for _, _, label in CROWD_BINS:
            sub = group[group["crowd"] == label]
            if len(sub):
                rows.append({**base, "crowd": label, **summarize(sub)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- data

@dataclass(frozen=True)
class FrameJob:
    sequence: str
    frame: int
    split: str
    image: str
    people: int


def frame_jobs(manifest: str | Path, splits: Iterable[str]) -> list[FrameJob]:
    df = pd.read_csv(manifest, usecols=lambda c: c in {
        "sequence", "frame", "split", "image", "object_present", "label", "calibration_only"})
    jobs = []
    for split in splits:
        sub = evaluation_subset(df, split)
        for (seq, frame), rows in sub.groupby(["sequence", "frame"], sort=True):
            present = rows["object_present"].map(lambda v: str(v).strip().lower() in {"true", "1"})
            people = int((present & rows["label"].astype(str).str.lower().isin(PERSON_LABELS)).sum())
            jobs.append(FrameJob(str(seq), int(frame), split, str(rows.iloc[0]["image"]), people))
    return jobs


def _estimate(args) -> tuple[list | None, str, float]:
    """Worker: run M2 on one image. Top-level so it can run in a process pool."""
    image_path, method, preprocess, convention = args
    from .boundaries import estimate_zone
    cv2.setNumThreads(1)
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    t0 = time.perf_counter()
    result = estimate_zone(image, method=method, preprocess=preprocess,
                           stripe_convention=convention)
    ms = (time.perf_counter() - t0) * 1000
    zone = result.zone
    if zone is not None:
        try:
            zone.polygon()
        except (ValueError, cv2.error):
            zone = None
    pts = None if zone is None else [list(zone.safety_line.a), list(zone.safety_line.b),
                                     list(zone.platform_edge.a), list(zone.platform_edge.b)]
    return pts, result.status, ms


def _zone_from_pts(pts) -> HazardZone | None:
    if pts is None:
        return None
    return HazardZone(Segment(tuple(pts[0]), tuple(pts[1])), Segment(tuple(pts[2]), tuple(pts[3])))


# ----------------------------------------------------------------------------- driver

def evaluate_lines(manifest: str | Path, labels_dir: str | Path, out_dir: str | Path, *,
                   splits=("val", "test"), methods=("hybrid_region_evidence",),
                   preprocesses=("raw",), conventions=("safe_side_edge",),
                   include_unchecked: bool = False, jobs: int = 1, render: int = 0,
                   predictor: Callable[[FrameJob], HazardZone | None] | None = None,
                   predictor_name: str = "custom", log=print) -> dict:
    """Score M2 on every annotated frame whose GT lines were checked.

    ``predictor`` replaces ``estimate_zone`` (for example a temporal-consensus estimator);
    it receives each :class:`FrameJob` in frame order per sequence.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    all_jobs = frame_jobs(manifest, splits)
    labels: dict[str, LineLabels] = {}
    for seq in sorted({j.sequence for j in all_jobs}):
        path = label_path(labels_dir, seq)
        if path.exists():
            labels[seq] = load_labels(path)

    usable, skipped = [], {"no_label_file": 0, "unchecked": 0, "missing_L_or_E": 0}
    gt_cache: dict[tuple[str, int], dict] = {}
    for job in all_jobs:
        lab = labels.get(job.sequence)
        if lab is None:
            skipped["no_label_file"] += 1
            continue
        if not include_unchecked and not lab.is_checked(job.frame):
            skipped["unchecked"] += 1
            continue
        gt = lab.lines_at(job.frame)
        if not gt.get("L_safe") or not gt.get("E"):
            skipped["missing_L_or_E"] += 1
            continue
        kf = lab.keyframe(job.frame)
        gt_cache[(job.sequence, job.frame)] = {
            "lines": gt, "source": "keyframe" if kf else "interpolated",
            "uncertain": sorted(set(kf.uncertain)) if kf else []}
        usable.append(job)
    log(f"{len(usable)} frames with checked GT lines; skipped {skipped}")
    if not usable:
        raise ValueError("no frame has checked ground-truth lines yet")

    configs = ([(predictor_name, "-", c) for c in conventions] if predictor is not None else
               [(m, p, c) for m in methods for p in preprocesses for c in conventions])
    records = []
    for method, preprocess, convention in configs:
        t0 = time.perf_counter()
        if predictor is not None:
            preds = []
            for job in usable:
                s = time.perf_counter()
                zone = predictor(job)
                preds.append((None if zone is None else [list(zone.safety_line.a), list(zone.safety_line.b),
                              list(zone.platform_edge.a), list(zone.platform_edge.b)],
                              "custom", (time.perf_counter() - s) * 1000))
        else:
            work = [(j.image, method, preprocess, convention) for j in usable]
            if jobs > 1:
                with ProcessPoolExecutor(max_workers=jobs) as pool:
                    preds = list(pool.map(_estimate, work, chunksize=4))
            else:
                preds = [_estimate(w) for w in work]
        log(f"{method} / {preprocess} / {convention}: {len(usable)} frames in "
            f"{time.perf_counter() - t0:.0f} s")
        for job, (pts, status, ms) in zip(usable, preds):
            gt = gt_cache[(job.sequence, job.frame)]
            metrics = evaluate_frame(_zone_from_pts(pts), gt["lines"], convention)
            records.append({
                "method": method, "preprocess": preprocess, "convention": convention,
                "split": job.split, "sequence": job.sequence, "frame": job.frame,
                "people": job.people, "crowd": crowd_bin(job.people),
                "gt_source": gt["source"], "gt_uncertain": "|".join(gt["uncertain"]),
                "status": status, "runtime_ms": round(ms, 1), **metrics,
                "pred_L": json.dumps(pts[:2]) if pts else "", "pred_E": json.dumps(pts[2:]) if pts else "",
            })

    frames = pd.DataFrame(records)
    frames.to_csv(out / "frames.csv", index=False)
    table = summary_table(frames)
    table.to_csv(out / "summary.csv", index=False)
    payload = {"manifest": str(manifest), "labels": str(labels_dir), "splits": list(splits),
               "frames_scored": len(usable), "skipped": skipped,
               "thresholds_px": list(THRESHOLDS_PX), "samples_per_line": SAMPLES,
               "summary": table.to_dict(orient="records")}
    (out / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.md").write_text(markdown_summary(table), encoding="utf-8")
    if render:
        render_worst(frames, gt_cache, {j.sequence + "/" + str(j.frame): j.image for j in usable},
                     out / "renders", render)
    return payload


def markdown_summary(table: pd.DataFrame) -> str:
    cols = ["method", "preprocess", "convention", "split", "crowd", "frames", "abstain_rate",
            "success@10px", "success@25px", "success@50px", "zone_iou_mean",
            "L_mean_px_median", "E_mean_px_median", "L_bias_px_median", "E_bias_px_median"]
    cols = [c for c in cols if c in table.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in table[cols].itertuples(index=False):
        lines.append("| " + " | ".join("" if (isinstance(v, float) and math.isnan(v)) else str(v)
                                       for v in row) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- figures

COLORS = {"L_safe": (0, 138, 255), "L_track": (216, 63, 255), "E": (255, 211, 34)}


def render_worst(frames: pd.DataFrame, gt_cache: dict, images: dict, out_dir: Path, limit: int) -> None:
    """Draw GT (thin, coloured) and prediction (thick red L / blue E).

    Per configuration: the ``limit`` frames with the largest error among those with a
    prediction, plus up to ``limit`` frames where M2 abstained.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    worst = frames.assign(_w=frames[["L_max_px", "E_max_px"]].max(axis=1))
    for _, group in worst.groupby(["method", "preprocess", "convention"], sort=False):
        picked = pd.concat([group[group["has_zone"]].sort_values("_w", ascending=False).head(limit),
                            group[~group["has_zone"]].head(limit)])
        for row in picked.itertuples():
            img = cv2.imread(images[f"{row.sequence}/{row.frame}"])
            if img is None:
                continue
            for name, pts in gt_cache[(row.sequence, row.frame)]["lines"].items():
                cv2.polylines(img, [np.int32(pts)], False, COLORS[name], 3, cv2.LINE_AA)
            h = img.shape[0]
            for key, color in (("pred_L", (40, 40, 230)), ("pred_E", (230, 80, 40))):
                if getattr(row, key):
                    a, b = json.loads(getattr(row, key))
                    seg = Segment(tuple(a), tuple(b))
                    p0 = (_x_at_y_infinite(seg, 0), 0)
                    p1 = (_x_at_y_infinite(seg, h - 1), h - 1)
                    if not any(math.isnan(v) for v in p0 + p1):
                        cv2.line(img, (int(p0[0]), 0), (int(p1[0]), h - 1), color, 6, cv2.LINE_AA)
            lines = [f"{row.sequence} {row.frame}  {row.method}",
                     "M2 ABSTAINED" if not row.has_zone else
                     f"L max {row.L_max_px:.0f}px  E max {row.E_max_px:.0f}px  IoU {row.zone_iou:.2f}"]
            cv2.rectangle(img, (0, 0), (img.shape[1], 88), (0, 0, 0), -1)
            for i, text in enumerate(lines):
                cv2.putText(img, text, (12, 36 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                            (255, 255, 255), 2, cv2.LINE_AA)
            small = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            tag = "worst" if row.has_zone else "abstain"
            cv2.imwrite(str(out_dir / f"{row.method}_{tag}_{row.sequence}_{row.frame:05d}.jpg"), small)


# ----------------------------------------------------------------------------- label agreement

def label_agreement(dir_a: str | Path, dir_b: str | Path, out: str | Path | None = None) -> dict:
    """Distance between two labelling passes, on every keyframe of pass B.

    For each line, every point sampled on pass B's polyline is measured against pass A's
    line at the same frame (interpolated if needed). This is the noise floor of the GT.
    """
    rows = []
    for path_b in sorted(Path(dir_b).glob("*.json")):
        b = load_labels(path_b)
        path_a = label_path(dir_a, b.sequence)
        if not path_a.exists():
            continue
        a = load_labels(path_a)
        for kf in b.keyframes:
            lines_a = a.lines_at(kf.frame)
            for name in LINE_NAMES:
                if kf.lines.get(name) and lines_a.get(name):
                    pts = resample(kf.lines[name], SAMPLES)
                    d = [distance_to_polyline(p, lines_a[name]) for p in pts]
                    rows.append({"sequence": b.sequence, "frame": kf.frame, "line": name,
                                 "mean_px": float(np.mean(d)), "max_px": float(np.max(d))})
    df = pd.DataFrame(rows)
    summary = {}
    if len(df):
        for name, g in df.groupby("line"):
            summary[name] = {"keyframes": int(len(g)),
                             "mean_px": round(float(g["mean_px"].mean()), 2),
                             "median_px": round(float(g["mean_px"].median()), 2),
                             "max_px": round(float(g["max_px"].max()), 2)}
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(out) / "agreement.csv", index=False)
        (Path(out) / "agreement.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
