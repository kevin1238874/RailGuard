"""Protocol v2, G3: one evaluation on the test station (Fels) with the configuration frozen in G2.

    railguard g3

1. Ablation on val + test with the frozen M2 (selection is recomputed on val and must equal G2).
2. Fels, paired block bootstrap: final vs base yolo11n+auto (same M2, pre-declared), vs the report's
   baseline (same detector and M2, no P/F/R/H) and, when the protocol v1 runs exist
   (outputs/real_eval/ablation_v3), vs the previous final (default M2, 0.788) and its base.
3. M2 geometry on Fels: frozen thresholds vs the hand-set defaults (success@2.5% width, abstain, IoU).
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from .ablation import run_ablation
from .factor_eval import frame_counts, paired_bootstrap

OUT = Path("outputs/real_eval/g3")
PREV = Path("outputs/real_eval/ablation_v3")
DETECTORS = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt", "yolo11x.pt")


def _geometry(method, params, manifest, labels_dir, jobs):
    from .line_eval import frame_jobs
    from .line_labels import label_path, load_labels
    from .m2_select import _worker
    tasks, lab = [], None
    for job in frame_jobs(manifest, ["test"]):
        lab = lab or load_labels(label_path(labels_dir, job.sequence))
        if not lab.is_checked(job.frame):
            continue
        gt = lab.lines_at(job.frame)
        if not gt.get("L_safe") or not gt.get("E"):
            continue
        c = params.get("canny_scale", 1.0)
        h = {(24, .07): "loose", (16, .10): "default", (12, .13): "strict"}[
            (params.get("hough_votes_div", 16), params.get("hough_minlen_frac", .10))]
        tasks.append((job.image, method, [(c, h)], "safe_side_edge", gt, {"frame": job.frame}))
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for rs in pool.map(_worker, tasks, chunksize=2) for r in rs]
    df = pd.DataFrame(rows)
    return {"frames": len(df), "success": round(float(df.ok.mean()), 4),
            "abstain": round(float(1 - df.has_zone.mean()), 4), "zone_iou": round(float(df.zone_iou.mean()), 4),
            "median_worst_px": round(float(df.worst_px.median()), 1)}


def run(out: Path = OUT, manifest="data/processed/splits.csv", labels_dir="labels/lines",
        g2: Path = Path("outputs/real_eval/g2/g2.json"), jobs: int = 12, prev: Path | None = PREV,
        log=print) -> dict:
    frozen = json.loads(g2.read_text(encoding="utf-8"))
    method, params = frozen["chosen_m2"]["method"], frozen["chosen_m2"]["params"]
    if frozen["chosen_m2"]["candidate"] == "c":
        raise NotImplementedError("learned M2 was not chosen in G2; G3 implements the classical path")
    abl = out / "ablation"
    (abl / "cache").mkdir(parents=True, exist_ok=True)
    for f in (PREV / "cache").glob("det_*.pkl"):     # CPU YOLO caches (val + test), reused when present
        if not (abl / "cache" / f.name).exists():
            shutil.copyfile(f, abl / "cache" / f.name)
    rep = run_ablation(manifest, labels_dir, abl, splits=("val", "test"), detectors=DETECTORS,
                       method=method, m2_params=params, jobs=jobs, log=lambda *_: None)
    if rep["selection"]["final"] != frozen["val_selection"]["final"]:
        raise RuntimeError(f"val selection changed: {rep['selection']['final']} vs G2 {frozen['val_selection']['final']}")
    final = rep["selection"]["final"]
    log(f"final (frozen): {final}")

    table = pd.read_csv(abl / "ablation.csv")
    test = table[table.split == "test"].set_index("config")
    pred = lambda d, cfg: pd.read_csv(d / "test" / cfg / "predictions.csv")
    new = frame_counts(pred(abl, final))
    base = final.split("+")[0] + "+auto"      # report baseline: same detector and M2, no P/F/R/H
    refs = [("vs_base_same_M2", frame_counts(pred(abl, "yolo11n+auto"))),       # pre-declared in DECISIONS.txt
            ("vs_base_same_detector_M2", frame_counts(pred(abl, base)))]
    if prev is not None:      # protocol v1 runs exist only for the original direction (test = Fels)
        old = {"vs_old_final_default_M2": prev / "test" / "yolo11m+auto+R+F+P+H" / "predictions.csv",
               "vs_old_base_default_M2": prev / "test" / "yolo11n+auto" / "predictions.csv"}
        if all(p.exists() for p in old.values()):
            refs += [(name, frame_counts(pd.read_csv(p))) for name, p in old.items()]
        else:
            log(f"no protocol v1 results in {prev}: skipping the comparisons with v1 (run `railguard "
                f"ablation --detectors yolo11n.pt yolo11s.pt yolo11m.pt yolo11l.pt yolo11x.pt --out {prev}` first)")
            prev = None
    cmp = {}
    for name, ref in refs:
        d, lo, hi = paired_bootstrap(new, ref)
        cmp[name] = {"delta_f1": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    metrics = json.loads((abl / "test" / final / "metrics.json").read_text(encoding="utf-8"))
    fr = metrics["frame_level_alert_metrics"]
    cells = ["gt+manual", "gt+auto", "gt+auto+F", "yolo11m+manual", "yolo11m+manual+R", "yolo11n+auto", base, final]
    log("computing M2 geometry on Fels (frozen vs default thresholds)...")
    geo = {"frozen": _geometry(method, params, manifest, labels_dir, jobs),
           "default_hsv_canny_hough": _geometry("hsv_canny_hough", {}, manifest, labels_dir, jobs)}
    result = {
        "final": final, "m2": {"method": method, "params": params},
        "test_person": {k: (round(float(test.loc[final, k]), 4) if isinstance(test.loc[final, k], float)
                            else int(test.loc[final, k]))
                        for k in ("precision", "recall", "f1", "tp", "fp", "fn", "no_zone_frames", "fallback_frames")},
        "test_frame": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fr.items()},
        "unknown_frames": metrics["unknown_frames"],
        "comparisons": cmp,
        "cells_test_f1": {c: round(float(test.loc[c, "f1"]), 4) for c in cells if c in test.index},
        "m2_geometry_fels": geo,
        "previous": {"old_final_f1": 0.788, "old_base_f1": 0.649} if prev is not None else None,
    }
    (out / "g3.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log(json.dumps(result, indent=2))
    return result
