"""Whole-image preprocessing (M1) check on Stockerau (report only, no configuration change).

    python -m railguard.preprocess_eval          # outputs/real_eval/preprocess_m1/

M1 is applied to the image given to the line detector (main estimator and the L-only fallback F);
YOLO11m keeps the raw image (detections reused from the G3 cache). Thresholds are not re-selected.

Variants: raw, clahe (clip 2.0, 8x8, LAB L), gamma 1.4 (brighten), gamma 0.7 (darken).
Line detectors: v2 = lab_hough_ransac, Canny x1.4, Hough strict (final); v1 = hsv_canny_hough, defaults.
Metrics (Stockerau only): success@2.5% width for L_safe and E, abstain rate;
person F1 of YOLO11m + P + F + R + H. Fels is not evaluated (pre-declared in DECISIONS.txt).
"""
from __future__ import annotations

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

OUT = Path("outputs/real_eval/preprocess_m1")
G3_CACHE = Path("outputs/real_eval/g3/ablation/cache")
VARIANTS = {"raw": None, "clahe": ("clahe", {"clip_limit": 2.0, "tile_grid_size": (8, 8), "color_space": "lab"}),
            "gamma1.4": ("gamma", {"gamma": 1.4}), "gamma0.7": ("gamma", {"gamma": 0.7})}
DETECTORS = {"v2": ("lab_hough_ransac", 1.4, "strict"), "v1": ("hsv_canny_hough", 1.0, "default")}


def _apply(image, variant):
    from .preprocessing import PREPROCESSORS
    spec = VARIANTS[variant]
    if spec is None:
        return image
    name, params = spec
    return PREPROCESSORS[name](image, **params)


def _worker(task):
    """One frame: pure M2 for the line metric, and M2 + P + F for the end-to-end run."""
    from .boundaries import estimate_zone, set_m2_params
    from .final_pipeline import estimate_zone_single
    from .m2_select import params_of
    from .seg_m2 import _eval_one
    path, key, variant, boxes, track_side, gt = task
    method, canny, hough = DETECTORS[key]
    cv2.setNumThreads(1)
    image = _apply(cv2.imread(path, cv2.IMREAD_COLOR), variant)
    params = params_of(canny, hough)
    previous = set_m2_params(**params)
    try:
        zone = estimate_zone(image, method=method, preprocess="raw", stripe_convention="safe_side_edge").zone
    finally:
        set_m2_params(**previous)
    if zone is not None:
        try:
            zone.polygon()
        except (ValueError, cv2.error):
            zone = None
    line = _eval_one(zone, gt, "safe_side_edge", image.shape[1])
    est = estimate_zone_single(image, track_side, boxes, method, fallback=True, m2_params=params)
    pts = lambda z: [list(z.safety_line.a), list(z.safety_line.b), list(z.platform_edge.a), list(z.platform_edge.b)]
    e2e = (None if est.m2_zone is None else pts(est.m2_zone), est.m2_status,
           None if est.fallback_zone is None else pts(est.fallback_zone))
    return line, e2e


def run(out: Path = OUT, manifest="data/processed/splits.csv", labels_dir="labels/lines",
        conf=0.50, imgsz=1280, nms_iou=0.7, margin_frac=0.5, kappa=0.507, jobs=12, log=print) -> pd.DataFrame:
    from .ablation import track_side_for
    from .evaluate import evaluate_manifest
    from .factor_eval import usable_frames
    from .line_eval import _zone_from_pts
    from .line_labels import label_path, load_labels
    from .single_image import drop_reflections, drop_reflections_l_only

    out.mkdir(parents=True, exist_ok=True)
    usable, _manual, skipped = usable_frames(manifest, labels_dir, ("val",))
    labels = load_labels(label_path(labels_dir, usable[0].sequence))
    with (G3_CACHE / "det_yolo11m.pkl").open("rb") as fh:
        dets = pickle.load(fh)
    log(f"Stockerau: {len(usable)} frames; skipped {skipped}")

    rows, frame_rows = [], []
    for key in DETECTORS:
        for variant in VARIANTS:
            tasks = [(j.image, key, variant, [p.bbox for p in dets[(j.sequence, j.frame)]],
                      track_side_for(j.sequence), labels.lines_at(j.frame)) for j in usable]
            t0 = time.perf_counter()
            with ProcessPoolExecutor(jobs) as pool:
                res = list(pool.map(_worker, tasks, chunksize=2))
            table = {(j.sequence, j.frame): r[1] for j, r in zip(usable, res)}
            for j, (line, _e2e) in zip(usable, res):
                frame_rows.append({"detector": key, "variant": variant, "frame": j.frame, **line})

            state = {"fallback": False}

            def provider(seq, frame, _img, t=table):
                main, status, fb = t[(seq, frame)]
                state["fallback"] = main is None and fb is not None
                if main is not None:
                    return _zone_from_pts(main), status
                if fb is not None:
                    return _zone_from_pts(fb), "l_only_fallback"
                return None, status

            def filt(people, zone):
                if state["fallback"]:
                    return drop_reflections_l_only(people, zone, kappa, margin_frac)
                return drop_reflections(people, zone, margin_frac)

            m = evaluate_manifest(manifest, out / key / variant, "configs", split="val", detector="yolo",
                                  weights="yolo11m.pt", confidence=conf, imgsz=imgsz, nms_iou=nms_iou,
                                  sample_visualizations=0, zone_provider=provider,
                                  observe=lambda s, f, _i: dets[(s, f)],
                                  frames={(j.sequence, j.frame) for j in usable}, detection_filter=filt)
            lines = pd.DataFrame([r[0] for r in res])
            fb_frames = sum(1 for v in table.values() if v[0] is None and v[2] is not None)
            rows.append({"detector": key, "variant": variant, "frames": len(usable),
                         "line_success": round(float(lines["ok"].mean()), 4),
                         "line_abstain": round(float((~lines["has_zone"]).mean()), 4),
                         "line_median_worst_px": round(float(lines["worst_px"].median()), 1),
                         "fallback_frames": fb_frames, "no_zone_frames": m["abstained_frames"],
                         "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                         "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
                         "f1": round(m["f1"], 4)})
            log(f"{key} {variant:9s} line {rows[-1]['line_success']:.3f} (abstain {rows[-1]['line_abstain']:.3f})"
                f"  F1 {m['f1']:.3f}  TP/FP/FN {m['tp']}/{m['fp']}/{m['fn']}  {time.perf_counter() - t0:.0f} s")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(out / "frames.csv", index=False)
    (out / "summary.json").write_text(json.dumps({"variants": {k: str(v) for k, v in VARIANTS.items()},
                                                  "detectors": DETECTORS, "rows": rows}, indent=2),
                                      encoding="utf-8")
    return summary


if __name__ == "__main__":
    run()
