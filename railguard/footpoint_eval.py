"""Foot-point comparison on the final v2 pipeline (bbox bottom-centre vs YOLO pose ankles).

    python -m railguard.footpoint_eval

Pipeline fixed to the frozen v2 configuration: M2 lab_hough_ransac with the G2 thresholds,
P (mask person boxes), F (L-only fallback), R (reflection filter), H (E prior in fallback frames),
conf 0.50, imgsz 1280, NMS 0.7, CPU. Variants (pre-declared in DECISIONS.txt):

  bbox            YOLO11m boxes, bottom-centre (= the final configuration of G3)
  pose+bbox       YOLO11m-pose + YOLO11m proposals (incl. pose-only people), bottom-centre (control)
  pose+fallback   ankles (keypoint conf >= 0.35), else bottom-centre
  pose+abstain    ankles, else UNKNOWN

Selection on Stockerau (val) by person F1, ties -> bbox. Fels (test) is reported only.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import cv2
import pandas as pd

from .ablation import _m2_all
from .evaluate import evaluate_manifest
from .factor_eval import frame_counts, paired_bootstrap, usable_frames
from .final_pipeline import M2_V2
from .line_eval import _zone_from_pts
from .single_image import drop_reflections, drop_reflections_l_only

OUT = Path("outputs/real_eval/footpoint_v2")
G3_CACHE = Path("outputs/real_eval/g3/ablation/cache")
METHOD = "lab_hough_ransac"
VARIANTS = (("bbox", "bbox", "bbox"), ("pose+bbox", "pose", "bbox_only"),
            ("pose+fallback", "pose", "bbox"), ("pose+abstain", "pose", "abstain"))
TIE = 1e-9


def _pose_all(usable, conf, imgsz, nms_iou, cache: Path, log):
    if cache.exists():
        with cache.open("rb") as fh:
            return pickle.load(fh)
    from ultralytics import YOLO
    from .detection import YOLODetector
    det = YOLODetector("pose", "yolo11m-pose.pt", conf, None, imgsz=imgsz, iou=nms_iou,
                       det_model=YOLO("yolo11m.pt"))
    out, t0 = {}, time.perf_counter()
    for i, job in enumerate(usable, 1):
        out[(job.sequence, job.frame)] = det.predict(cv2.imread(job.image))
        if i % 50 == 0:
            log(f"pose: {i}/{len(usable)} frames, {time.perf_counter() - t0:.0f} s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as fh:
        pickle.dump(out, fh)
    return out


def _strip_keypoints(people):
    from dataclasses import replace
    return [replace(p, keypoints=None) for p in people]


def run(out: Path = OUT, manifest="data/processed/splits.csv", labels_dir="labels/lines",
        conf=0.50, imgsz=1280, nms_iou=0.7, margin_frac=0.5, kappa=0.507, jobs=12, log=print) -> dict:
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    usable, _manual, skipped = usable_frames(manifest, labels_dir, ("val", "test"))
    params = dict(M2_V2)
    tag = "".join(f"_{k}{v}" for k, v in sorted(params.items()))

    with (G3_CACHE / "det_yolo11m.pkl").open("rb") as fh:
        dets = {"bbox": pickle.load(fh)}
    dets["pose"] = _pose_all(usable, conf, imgsz, nms_iou, cache / "pose_yolo11m-pose.pkl", log)
    m2 = {"bbox": _m2_all(METHOD, usable, None, jobs,
                          G3_CACHE / f"m2_{METHOD}{tag}_mask_yolo11m.pkl", log, params)}
    m2["pose"] = _m2_all(METHOD, usable, dets["pose"], jobs,
                         cache / f"m2_{METHOD}{tag}_mask_pose.pkl", log, params)

    state = {"fallback": False}

    def provider(table):
        def get(seq, frame, _img):
            main, status, fb = table[(seq, frame)]
            state["fallback"] = main is None and fb is not None
            if main is not None:
                return _zone_from_pts(main), status
            if fb is not None:
                return _zone_from_pts(fb), "l_only_fallback"
            return None, status
        return get

    def filt(people, zone):
        if state["fallback"]:
            return drop_reflections_l_only(people, zone, kappa, margin_frac)
        return drop_reflections(people, zone, margin_frac)

    rows, counts = [], {}
    for split in ("val", "test"):
        frames = {(j.sequence, j.frame) for j in usable if j.split == split}
        for name, src, foot in VARIANTS:
            cell = out / split / name
            people = dets[src]
            if foot == "bbox_only":
                obs = lambda s, f, _i, t=people: _strip_keypoints(t[(s, f)])
            else:
                obs = lambda s, f, _i, t=people: t[(s, f)]
            detector = "pose" if (src == "pose" and foot != "bbox_only") else "yolo"
            m = evaluate_manifest(manifest, cell, "configs", split=split, detector=detector,
                                  weights="yolo11m-pose.pt" if src == "pose" else "yolo11m.pt",
                                  pose_fallback="abstain" if foot == "abstain" else "bbox",
                                  confidence=conf, imgsz=imgsz, nms_iou=nms_iou, sample_visualizations=0,
                                  zone_provider=provider(m2[src]), observe=obs, frames=frames,
                                  detection_filter=filt)
            preds = pd.read_csv(cell / "predictions.csv")
            counts[(split, name)] = frame_counts(preds)
            src_counts = preds["foot_source"].value_counts().to_dict()
            rows.append({"split": split, "variant": name, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                         "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
                         "f1": round(m["f1"], 4), "det_recall": round(m["det_recall"], 4),
                         "extra_boxes": m["extra_boxes"], "unknown_pose": m["unknown_pose_instances"],
                         "no_zone_frames": m["abstained_frames"],
                         "frame_f1": round((m["frame_level_alert_metrics"] or {}).get("f1", float("nan")), 4),
                         "foot_sources": json.dumps({str(k): int(v) for k, v in src_counts.items()})})
            log(f"{split:4s} {name:14s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "footpoint.csv", index=False)

    val = table[table.split == "val"].set_index("variant")["f1"]
    best = val.max()
    chosen = next(n for n, _, _ in VARIANTS if val[n] >= best - TIE)   # ties -> earlier (bbox first)
    cmp = {}
    for name, _, _ in VARIANTS[1:]:
        for split in ("val", "test"):
            d, lo, hi = paired_bootstrap(counts[(split, name)], counts[(split, "bbox")])
            cmp[f"{split}:{name}-bbox"] = {"delta_f1": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    report = {"pipeline": f"{METHOD} {params} +P+F+R+H, conf {conf}, imgsz {imgsz}", "skipped": skipped,
              "val_f1": val.to_dict(), "chosen": chosen, "rule": "val F1, ties -> bbox",
              "comparisons": cmp, "table": rows}
    (out / "footpoint.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(json.dumps({"chosen": chosen, "comparisons": cmp}, indent=2))
    return report


if __name__ == "__main__":
    run()
