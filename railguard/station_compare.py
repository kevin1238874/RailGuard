"""Per-station comparison of three line detectors (report only, no configuration change).

    python -m railguard.station_compare          # outputs/real_eval/station_compare/

(a) classical, thresholds selected on data (final v2): lab_hough_ransac, Canny x1.4, Hough strict
(b) classical, hand-set thresholds (v1): hsv_canny_hough, Canny x1.0, Hough default
(c) learned: YOLO11n-seg trained on danger_zone (conf 0.25); on RailEye3D, L is shifted to L_safe

Stations: danger_zone train/val/test (reliable images) and RailEye3D Stockerau/Fels (checked frames).
Metric: success@2.5% image width for both L and E, abstain rate, zone IoU.
Outputs: frames.csv (per image), summary.csv (per station), splits.csv (danger_zone train/val/test totals).
Train stations are reported for completeness only: (c) was trained on them and (a) was shortlisted on them.
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from .m2_select import _worker

OUT = Path("outputs/real_eval/station_compare")
SEG_WEIGHTS = Path("outputs/real_eval/seg_m2/train/weights/best.pt")
CLASSICAL = {"a": ("lab_hough_ransac", 1.4, "strict"), "b": ("hsv_canny_hough", 1.0, "default")}
STATION_NAME = {"red-00-00-front-left": "Stockerau", "red-04-01-front-left": "Fels"}


def _items(manifest, labels_dir):
    """(path, track_side, convention, gt, meta) for every evaluated image."""
    from .danger_zone import load
    from .line_eval import frame_jobs
    from .line_labels import label_path, load_labels
    items = []
    for d in load():
        gt = {"L_track": [list(d.zone.safety_line.a), list(d.zone.safety_line.b)],
              "E": [list(d.zone.platform_edge.a), list(d.zone.platform_edge.b)]}
        items.append((str(d.file), d.track_side, "track_side_edge", gt,
                      {"dataset": f"danger_zone {d.split}", "station": d.station, "image": d.file.name}))
    labels = {}
    for job in frame_jobs(manifest, ["val", "test"]):
        lab = labels.setdefault(job.sequence, load_labels(label_path(labels_dir, job.sequence)))
        if not lab.is_checked(job.frame):
            continue
        gt = lab.lines_at(job.frame)
        if not gt.get("L_safe") or not gt.get("E"):
            continue
        items.append((job.image, "right", "safe_side_edge", gt,
                      {"dataset": f"RailEye3D {job.split}", "station": STATION_NAME.get(job.sequence, job.sequence),
                       "image": f"{job.frame:05d}"}))
    return items


def run(out: Path = OUT, manifest="data/processed/splits.csv", labels_dir="labels/lines", jobs=12,
        device="cpu", log=print) -> pd.DataFrame:
    from .seg_m2 import SegM2, _eval_one
    out.mkdir(parents=True, exist_ok=True)
    items = _items(manifest, labels_dir)
    log(f"{len(items)} images")

    rows = []
    for key, (method, canny, hough) in CLASSICAL.items():
        tasks = [(p, method, [(canny, hough)], conv, gt, {**meta, "approach": key}) for p, _s, conv, gt, meta in items]
        with ProcessPoolExecutor(jobs) as pool:
            for rs in pool.map(_worker, tasks, chunksize=4):
                rows += [{k: r[k] for k in ("dataset", "station", "image", "approach", "has_zone", "ok", "zone_iou",
                                             "worst_px")} for r in rs]
        log(f"({key}) done")

    seg = SegM2(SEG_WEIGHTS, 0.25, device)
    for p, side, conv, gt, meta in items:
        img = cv2.imread(p)
        z = seg.zone(img, side, safe=(conv == "safe_side_edge"))
        r = _eval_one(z, gt, conv, img.shape[1])
        rows.append({**meta, "approach": "c", "has_zone": r["has_zone"], "ok": r["ok"],
                     "zone_iou": r["zone_iou"], "worst_px": r["worst_px"]})
    log("(c) done")

    df = pd.DataFrame(rows)
    df.to_csv(out / "frames.csv", index=False)
    summary = (df.groupby(["dataset", "station", "approach"])
                 .agg(n=("ok", "size"), success=("ok", "mean"),
                      abstain=("has_zone", lambda s: 1 - s.mean()), zone_iou=("zone_iou", "mean"))
                 .round(3).reset_index())
    summary.to_csv(out / "summary.csv", index=False)
    dz = df[df.dataset.str.startswith("danger_zone")].assign(split=lambda x: x.dataset.str.split().str[1])
    splits = (dz.groupby(["split", "approach"]).agg(n=("ok", "size"), correct=("ok", "sum"), success=("ok", "mean"),
                                                   abstain=("has_zone", lambda s: 1 - s.mean()),
                                                   zone_iou=("zone_iou", "mean"))
                .round(3).reset_index())
    splits.to_csv(out / "splits.csv", index=False)
    log(splits.to_string(index=False))
    piv = summary.pivot_table(index=["dataset", "station", "n"], columns="approach", values="success").reset_index()
    (out / "summary.json").write_text(json.dumps(summary.to_dict(orient="records"), indent=2), encoding="utf-8")
    log(piv.to_string(index=False))
    return summary


if __name__ == "__main__":
    run()
