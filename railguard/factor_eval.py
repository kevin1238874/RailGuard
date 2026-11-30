"""2×2 factorial study: which module costs how much F1?

Cells: person boxes {GT boxes, YOLO} × danger-zone lines {hand-labelled, auto (M2)}.

``GT boxes + hand-labelled``  ceiling: only foot point and label convention remain
``GT boxes + auto``           adds M2 errors
``YOLO + hand-labelled``      adds detector errors
``YOLO + auto``               the end-to-end system

All four cells score exactly the same frames (those with checked GT lines), reuse one set
of YOLO detections and one set of M2 estimates, and use the same matching and counting
rules as :func:`railguard.evaluate.evaluate_manifest`. Differences come with a paired
block-bootstrap 95% interval over consecutive annotated frames.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import evaluate_manifest
from .line_eval import _estimate, _zone_from_pts, frame_jobs
from .line_labels import label_path, load_labels

CELLS = (("gt", "manual"), ("gt", "auto"), ("yolo", "manual"), ("yolo", "auto"))
BOX_NAMES = {"gt": "Box GT", "yolo": "YOLO"}
LINE_NAMES = {"manual": "vạch gán tay", "auto": "vạch tự dò (M2)"}
COMPARISONS = (
    ("M2 cost, GT boxes", ("gt", "manual"), ("gt", "auto")),
    ("M2 cost, YOLO", ("yolo", "manual"), ("yolo", "auto")),
    ("Detector cost, hand-labelled lines", ("gt", "manual"), ("yolo", "manual")),
    ("Detector cost, auto lines", ("gt", "auto"), ("yolo", "auto")),
)


def frame_counts(predictions: pd.DataFrame) -> pd.DataFrame:
    """Per-frame TP/FP/FN, following evaluate_manifest's counting rules."""
    truth = predictions["truth"].astype(int)
    positive = predictions["prediction"].astype(str).isin({"1", "1.0", "True"})
    df = pd.DataFrame({"sequence": predictions["sequence"], "frame": predictions["frame"].astype(int),
                       "tp": (truth == 1) & positive, "fn": (truth == 1) & ~positive,
                       "fp": (truth == 0) & positive})
    return df.groupby(["sequence", "frame"], sort=True)[["tp", "fp", "fn"]].sum().astype(int)


def f1_from(tp, fp, fn):
    tp, fp, fn = (np.asarray(v, float) for v in (tp, fp, fn))
    denom = 2 * tp + fp + fn
    return np.divide(2 * tp, denom, out=np.zeros_like(denom), where=denom > 0)


def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, block: int = 10,
                     resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """F1(a) − F1(b) and its 95% interval; blocks of consecutive frames per sequence."""
    idx = a.index.union(b.index)
    a = a.reindex(idx, fill_value=0)
    b = b.reindex(idx, fill_value=0)
    blocks = []
    for _, positions in pd.Series(range(len(idx)), index=idx).groupby(level=0, sort=False):
        pos = positions.to_numpy()
        blocks += [pos[i:i + block] for i in range(0, len(pos), block)]
    va, vb = a.to_numpy(), b.to_numpy()
    point = float(f1_from(*va.sum(0)) - f1_from(*vb.sum(0)))
    rng = np.random.default_rng(seed)
    sums_a = np.stack([va[blk].sum(0) for blk in blocks])
    sums_b = np.stack([vb[blk].sum(0) for blk in blocks])
    picks = rng.integers(0, len(blocks), size=(resamples, len(blocks)))
    ta, tb = sums_a[picks].sum(1), sums_b[picks].sum(1)
    diffs = f1_from(ta[:, 0], ta[:, 1], ta[:, 2]) - f1_from(tb[:, 0], tb[:, 1], tb[:, 2])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return point, float(lo), float(hi)


def run_factorial(manifest: str | Path, labels_dir: str | Path, out_dir: str | Path, *,
                  splits=("val", "test"), safety_line: str = "L_safe",
                  include_unchecked: bool = False, weights: str = "yolo11n.pt",
                  confidence: float = 0.50, imgsz: int = 1280, nms_iou: float = 0.7,
                  boundary_method: str = "hybrid_region_evidence", jobs: int = 4,
                  device=None, block: int = 10, resamples: int = 2000, seed: int = 0,
                  detector_factory=None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Frames with usable hand-labelled zones
    usable, manual, skipped = usable_frames(manifest, labels_dir, splits, safety_line, include_unchecked)
    log(f"{len(usable)} frames with hand-labelled zones; skipped {skipped}")
    if not usable:
        raise ValueError("no frame has a checked hand-labelled zone yet")
    return _run_cells(out, manifest, labels_dir, usable, manual, skipped, splits=splits,
                      safety_line=safety_line, include_unchecked=include_unchecked, weights=weights,
                      confidence=confidence, imgsz=imgsz, nms_iou=nms_iou,
                      boundary_method=boundary_method, jobs=jobs, device=device, block=block,
                      resamples=resamples, seed=seed, detector_factory=detector_factory, log=log)


def usable_frames(manifest, labels_dir, splits, safety_line: str = "L_safe",
                  include_unchecked: bool = False):
    """Annotated frames whose hand-labelled zone is checked and valid, plus skip counts."""
    labels, manual, usable = {}, {}, []
    skipped = {"no_label_file": 0, "unchecked": 0, "missing_L_or_E": 0, "invalid_zone_L_crosses_E": 0}
    for job in frame_jobs(manifest, splits):
        if job.sequence not in labels:
            path = label_path(labels_dir, job.sequence)
            labels[job.sequence] = load_labels(path) if path.exists() else None
        lab = labels[job.sequence]
        if lab is None:
            skipped["no_label_file"] += 1
            continue
        if not include_unchecked and not lab.is_checked(job.frame):
            skipped["unchecked"] += 1
            continue
        try:
            zone = lab.zone_at(job.frame, safety_line)
        except ValueError:
            skipped["invalid_zone_L_crosses_E"] += 1
            continue
        if zone is None:
            skipped["missing_L_or_E"] += 1
            continue
        manual[(job.sequence, job.frame)] = zone
        usable.append(job)
    return usable, manual, skipped


def _run_cells(out, manifest, labels_dir, usable, manual, skipped, *, splits, safety_line,
               include_unchecked, weights, confidence, imgsz, nms_iou, boundary_method, jobs,
               device, block, resamples, seed, detector_factory, log) -> dict:
    # 2. M2 once per frame (same estimator and defaults as the pipeline's --auto-boundary)
    work = [(j.image, boundary_method, "raw", "safe_side_edge") for j in usable]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            estimates = list(pool.map(_estimate, work, chunksize=4))
    else:
        estimates = [_estimate(w) for w in work]
    auto = {(j.sequence, j.frame): (_zone_from_pts(pts), status)
            for j, (pts, status, _) in zip(usable, estimates)}
    log(f"M2 ({boundary_method}) estimated on {len(auto)} frames")

    # 3. YOLO once per frame, cached across cells
    detections: dict[tuple[str, int], list] = {}
    detector = None

    def observe(sequence, frame, image):
        nonlocal detector
        key = (sequence, frame)
        if key not in detections:
            if detector is None:
                if detector_factory is not None:
                    detector = detector_factory()
                else:
                    from .detection import YOLODetector
                    detector = YOLODetector("bbox", weights, confidence, device, imgsz=imgsz, iou=nms_iou)
            detections[key] = detector.predict(image)
        return detections[key]

    providers = {
        "manual": lambda s, f, _img: (manual[(s, f)], "hand_labelled"),
        "auto": lambda s, f, _img: auto[(s, f)],
    }

    # 4. The four cells, per split
    report = {"settings": {"manifest": str(manifest), "labels": str(labels_dir),
                           "safety_line": safety_line, "weights": weights, "conf": confidence,
                           "imgsz": imgsz, "nms_iou": nms_iou, "boundary_method": boundary_method,
                           "include_unchecked": include_unchecked, "bootstrap_block": block,
                           "bootstrap_resamples": resamples},
              "skipped": skipped, "splits": {}}
    for split in splits:
        frames = {(j.sequence, j.frame) for j in usable if j.split == split}
        if not frames:
            continue
        cells, counts = {}, {}
        for boxes, lines in CELLS:
            cell_dir = out / split / f"{boxes}_{lines}"
            metrics = evaluate_manifest(
                manifest, cell_dir, "configs", split=split, detector=boxes, weights=weights,
                confidence=confidence, imgsz=imgsz, nms_iou=nms_iou, sample_visualizations=0,
                zone_provider=providers[lines], observe=observe if boxes == "yolo" else None,
                frames=frames)
            preds = pd.read_csv(cell_dir / "predictions.csv")
            counts[(boxes, lines)] = frame_counts(preds)
            total = counts[(boxes, lines)].sum()
            if (int(total.tp), int(total.fp), int(total.fn)) != (metrics["tp"], metrics["fp"], metrics["fn"]):
                raise AssertionError(f"per-frame counts disagree with metrics.json in {cell_dir}")
            cond = metrics.get("conditional_metrics") or {}
            cells[f"{boxes}_{lines}"] = {
                "boxes": boxes, "lines": lines, "tp": metrics["tp"], "fp": metrics["fp"],
                "fn": metrics["fn"], "precision": metrics["precision"], "recall": metrics["recall"],
                "f1": metrics["f1"], "conditional_f1": cond.get("f1"),
                "det_recall": metrics["det_recall"], "no_zone_frames": metrics["abstained_frames"],
                "frame_f1": (metrics.get("frame_level_alert_metrics") or {}).get("f1")}
            log(f"{split} {boxes}+{lines}: F1 {metrics['f1']:.3f}")
        deltas = []
        for name, a, b in COMPARISONS:
            point, lo, hi = paired_bootstrap(counts[a], counts[b], block, resamples, seed)
            deltas.append({"comparison": name, "a": "_".join(a), "b": "_".join(b),
                           "delta_f1": point, "ci95": [lo, hi]})
        report["splits"][split] = {"frames": len(frames), "cells": cells, "deltas": deltas}

    (out / "factorial.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "factorial.md").write_text(markdown(report), encoding="utf-8")
    return report


def markdown(report: dict) -> str:
    s = report["settings"]
    parts = [f"Thiết lập: YOLO `{s['weights']}` conf {s['conf']} imgsz {s['imgsz']}; "
             f"M2 `{s['boundary_method']}`; L gán tay = `{s['safety_line']}`.\n"]
    for split, data in report["splits"].items():
        c = data["cells"]
        parts.append(f"### {split} ({data['frames']} frame)\n")
        parts.append("| | " + " | ".join(LINE_NAMES[l] for l in ("manual", "auto")) + " |")
        parts.append("|---|---|---|")
        for boxes in ("gt", "yolo"):
            row = [f"{c[f'{boxes}_{l}']['f1']:.3f} (P {c[f'{boxes}_{l}']['precision']:.2f} / "
                   f"R {c[f'{boxes}_{l}']['recall']:.2f})" for l in ("manual", "auto")]
            parts.append(f"| **{BOX_NAMES[boxes]}** | " + " | ".join(row) + " |")
        parts.append("\n| Ô | TP | FP | FN | Precision | Recall | F1 | Conditional F1 | Frame không có vùng |")
        parts.append("|---|---|---|---|---|---|---|---|---|")
        for key, v in c.items():
            cond = "" if v["conditional_f1"] is None else f"{v['conditional_f1']:.3f}"
            parts.append(f"| {BOX_NAMES[v['boxes']]} + {LINE_NAMES[v['lines']]} | {v['tp']} | {v['fp']} | "
                         f"{v['fn']} | {v['precision']:.3f} | {v['recall']:.3f} | **{v['f1']:.3f}** | "
                         f"{cond} | {v['no_zone_frames']} |")
        parts.append("\n| So sánh | Chênh F1 | Khoảng tin cậy 95% |")
        parts.append("|---|---|---|")
        for d in data["deltas"]:
            parts.append(f"| {d['comparison']} | {d['delta_f1']:+.3f} | "
                         f"{d['ci95'][0]:+.3f} đến {d['ci95'][1]:+.3f} |")
        parts.append("")
    return "\n".join(parts) + "\n"
