"""Protocol v2, G2: choose the pipeline's M2 by end-to-end F1 on Stockerau, then rerun the ablation.

    railguard g2            # reads outputs/real_eval/m2_select/selection.json (G1)

Candidates (docs/PROTOCOL_V2.md §6.1): (a) G1-chosen classical M2, (b) classical defaults,
(c) learned M2 (YOLO-seg; frames without a zone go to the L-only fallback F).
Criterion: person-level F1 of YOLO11m + R + F + P + H on the val station only; ties -> (a), (b).
"""
from __future__ import annotations

import inspect
import json
import pickle
import shutil
from pathlib import Path

import cv2

from .ablation import _detect_all, run_ablation
from .factor_eval import usable_frames
from .single_image import estimate_safety_line, half_zone, track_side_for

OUT = Path("outputs/real_eval/g2")
FINAL_CFG = "yolo11m+auto+R+F+P+H"
DET = "yolo11m.pt"
PREV_CACHE = Path("outputs/real_eval/ablation_v3/cache")


def _pts(z):
    return [list(z.safety_line.a), list(z.safety_line.b), list(z.platform_edge.a), list(z.platform_edge.b)]


def learned_caches(cache: Path, weights, manifest, labels_dir, conf: float = 0.25,
                   detectors=(DET,), log=print):
    """M2 cache files for candidate (c): learned zone if any, else the L-only fallback (with/without P)."""
    from .final_pipeline import person_box_mask
    from .seg_m2 import SegM2, shift_to_safe
    usable, _, _ = usable_frames(manifest, labels_dir, ("val",))
    # Reuse the YOLO cache if present; on a clean machine create it exactly as run_ablation would.
    p = {k: v.default for k, v in inspect.signature(run_ablation).parameters.items()}
    dets = {d: _detect_all(d, usable, p["conf"], p["imgsz"], p["nms_iou"], p["device"],
                           cache / f"det_{Path(d).stem}.pkl", log) for d in detectors}
    seg = SegM2(weights, conf, device="cpu")
    tables = {"nomask": {}, **{f"mask_{Path(d).stem}": {} for d in detectors}}
    found = 0
    for j in usable:
        img = cv2.imread(j.image)
        side = track_side_for(j.sequence)
        z = seg.zone(img, side)
        z = None if z is None else shift_to_safe(img, z)
        found += z is not None
        h, w = img.shape[:2]
        for key, table in tables.items():
            boxes = None if key == "nomask" else [p.bbox for p in dets[key[5:] + ".pt"][(j.sequence, j.frame)]]
            if z is not None:
                table[(j.sequence, j.frame)] = (_pts(z), "learned_m2", None)
                continue
            L = estimate_safety_line(img, side, person_box_mask(boxes, (h, w)))
            hz = None if L is None else half_zone(L, w, h, side)
            table[(j.sequence, j.frame)] = (None, "learned_m2_no_zone", None if hz is None else _pts(hz))
    log(f"learned M2 found a zone in {found}/{len(usable)} val frames")
    for name, table in tables.items():
        with (cache / f"m2_learned_seg_{name}.pkl").open("wb") as fh:
            pickle.dump(table, fh)


def _f1(out_dir: Path) -> dict:
    import pandas as pd
    t = pd.read_csv(out_dir / "ablation.csv")
    r = t[(t.split == "val") & (t.config == FINAL_CFG)].iloc[0]
    return {"f1": float(r.f1), "tp": int(r.tp), "fp": int(r.fp), "fn": int(r.fn)}


def run(out: Path = OUT, manifest="data/processed/splits.csv", labels_dir="labels/lines",
        g1: Path = Path("outputs/real_eval/m2_select/selection.json"),
        seg_weights: Path = Path("outputs/real_eval/seg_m2/train/weights/best.pt"),
        jobs: int = 12, log=print) -> dict:
    chosen = json.loads(g1.read_text(encoding="utf-8"))["chosen"]
    cands = {"a": (chosen["method"], chosen["params"]), "b": ("hsv_canny_hough", None),
             "c": ("learned_seg", None)}
    scores = {}
    for name, (method, params) in cands.items():
        d = out / f"cand_{name}"
        cache = d / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        src = PREV_CACHE / f"det_{Path(DET).stem}.pkl"
        # CPU YOLO cache, same as all earlier results; without it run_ablation runs YOLO and writes one
        if src.exists() and not (cache / src.name).exists():
            shutil.copyfile(src, cache / src.name)
        if name == "c":
            learned_caches(cache, seg_weights, manifest, labels_dir, log=log)
        run_ablation(manifest, labels_dir, d, splits=("val",), detectors=(DET,), method=method,
                     m2_params=params, jobs=jobs, log=lambda *_: None)
        scores[name] = {"method": method, "params": params or {}, **_f1(d)}
        log(f"candidate {name}: {scores[name]}")
    order = {"a": 0, "b": 1, "c": 2}
    pick = max(scores, key=lambda k: (scores[k]["f1"], -order[k]))
    method, params = cands[pick]
    log(f"chosen M2 for the pipeline: ({pick}) {method} {params or {}}")

    # D/R/F/P/H on the val station with the chosen M2 (all detectors, CPU caches reused)
    abl = out / "ablation"
    (abl / "cache").mkdir(parents=True, exist_ok=True)
    for f in PREV_CACHE.glob("det_*.pkl"):
        if not (abl / "cache" / f.name).exists():
            shutil.copyfile(f, abl / "cache" / f.name)
    if pick == "c":
        learned_caches(abl / "cache", seg_weights, manifest, labels_dir,
                       detectors=("yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"), log=log)
    rep = run_ablation(manifest, labels_dir, abl, splits=("val",),
                       detectors=("yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt"),
                       method=method, m2_params=params, jobs=jobs, log=lambda *_: None)
    result = {"candidates": scores, "chosen_m2": {"candidate": pick, "method": method, "params": params or {}},
              "val_selection": rep["selection"]}
    (out / "g2.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(f"final (val): {rep['selection']['final']}")
    return result
