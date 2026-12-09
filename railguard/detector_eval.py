"""Person detector quality on RailEye3D: AP@0.5, AP@[.5:.95], recall by occlusion (report only).

    python -m railguard.detector_eval      # outputs/real_eval/detector_ap/, docs/figures/detector_pr.png

YOLO11m (COCO weights, imgsz 1280, NMS IoU 0.7, the final configuration's detector) is re-run at
conf 0.001, as is standard for AP: the frozen cache only keeps boxes with conf >= 0.50, which would
cut the precision-recall curve short. Boxes with conf >= 0.50 must reproduce that cache.
AP uses COCO-style matching (detections in decreasing confidence take the best free ground truth
with IoU >= t) and 101-point interpolation. Reflections on the train body are not labelled in
RailEye3D, so they count as false positives and lower the AP.
"""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .evaluate import _gt_instances
from .factor_eval import usable_frames
from .metrics import bbox_iou, greedily_match

OUT = Path("outputs/real_eval/detector_ap")
FIG = Path("docs/figures/detector_pr.png")
FROZEN = Path("outputs/real_eval/g3/ablation/cache/det_yolo11m.pkl")
WEIGHTS, IMGSZ, NMS_IOU, CONF_LOW, CONF_OP = "yolo11m.pt", 1280, 0.7, 0.001, 0.50
STATIONS = {"val": "Stockerau", "test": "Fels"}
IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)


def detect(usable, cache: Path, log=print) -> dict:
    """Raw YOLO11m person boxes [(x1, y1, x2, y2, conf)] per frame, at conf 0.001."""
    if cache.exists():
        with cache.open("rb") as fh:
            return pickle.load(fh)
    from ultralytics import YOLO
    model = YOLO(WEIGHTS)
    out, t0 = {}, time.perf_counter()
    for i, job in enumerate(usable, 1):
        res = model.predict(source=cv2.imread(job.image), conf=CONF_LOW, iou=NMS_IOU, imgsz=IMGSZ,
                            classes=[0], max_det=300, verbose=False)[0]
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        out[(job.sequence, job.frame)] = [(*map(float, b), float(c)) for b, c in zip(xyxy, conf)]
        if i % 50 == 0:
            log(f"  {i}/{len(usable)} frames, {time.perf_counter() - t0:.0f} s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as fh:
        pickle.dump(out, fh)
    log(f"detected {len(out)} frames in {time.perf_counter() - t0:.0f} s")
    return out


class _Box:
    """Minimal object with .bbox, so metrics.greedily_match can be reused."""
    def __init__(self, bbox):
        self.bbox = tuple(bbox)


def _ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO 101-point interpolated AP."""
    if recall.size == 0:
        return 0.0
    prec = np.maximum.accumulate(precision[::-1])[::-1]
    pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(recall, pts, side="left")
    return float(np.mean([prec[i] if i < prec.size else 0.0 for i in idx]))


def pr_curve(frames: list[tuple], t: float):
    """frames: [(gt_bboxes, dets)]. Returns conf, cumulative precision, recall, n_gt."""
    n_gt = sum(len(g) for g, _ in frames)
    scored = []
    for g, dets in frames:
        taken = set()
        for d in sorted(dets, key=lambda x: -x[4]):
            best, bi = t, -1
            for k, gb in enumerate(g):
                if k in taken:
                    continue
                iou = bbox_iou(gb, d[:4])
                if iou >= best:
                    best, bi = iou, k
            if bi >= 0:
                taken.add(bi)
            scored.append((d[4], bi >= 0))
    scored.sort(key=lambda x: -x[0])
    conf = np.array([s[0] for s in scored])
    tp = np.cumsum([s[1] for s in scored])
    fp = np.cumsum([not s[1] for s in scored])
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(n_gt, 1)
    return conf, precision, recall, n_gt


def run(manifest="data/processed/splits.csv", labels_dir="labels/lines", out: Path = OUT, log=print) -> dict:
    usable, _manual, _skipped = usable_frames(manifest, labels_dir, ("val", "test"))
    dets = detect(usable, out / "det_yolo11m_conf0.001.pkl", log)
    df = pd.read_csv(manifest, dtype={"object_id": str})
    frozen = pickle.load(FROZEN.open("rb"))

    result, curves = {}, {}
    for split, station in STATIONS.items():
        jobs = [j for j in usable if j.split == split]
        frames, occl_rows, check = [], [], {"matched": 0, "missed": 0, "extra": 0, "same_boxes": 0, "frames": 0}
        for j in jobs:
            gt, _labels, occ = _gt_instances(df[(df.sequence == j.sequence) & (df.frame == j.frame)])
            d = dets[(j.sequence, j.frame)]
            frames.append(([p.bbox for p in gt], d))
            op = [_Box(x[:4]) for x in d if x[4] >= CONF_OP]
            m, miss, extra = greedily_match(gt, op, threshold=0.5)
            check["matched"] += len(m); check["missed"] += len(miss); check["extra"] += len(extra)
            ref = sorted(round(c.confidence, 3) for c in frozen[(j.sequence, j.frame)])
            check["same_boxes"] += int(ref == sorted(round(x[4], 3) for x in d if x[4] >= CONF_OP))
            check["frames"] += 1
            hit_op = {g for g, _, _ in m}
            hit_low = {g for g, _, _ in greedily_match(gt, [_Box(x[:4]) for x in d], threshold=0.5)[0]}
            for k in range(len(gt)):
                occl_rows.append({"occlusion": occ[k], "op": k in hit_op, "low": k in hit_low})
        aps = {}
        for t in IOU_THRESHOLDS:
            conf, prec, rec, n_gt = pr_curve(frames, float(t))
            aps[float(t)] = _ap(rec, prec)
            if t == 0.5:
                curves[station] = (conf, prec, rec)
                k = int(np.searchsorted(-conf, -CONF_OP, side="right")) - 1
                op_point = {"precision": float(prec[k]), "recall": float(rec[k])}
                max_recall = float(rec[-1])
        occ = pd.DataFrame(occl_rows)
        by_occ = (occ.groupby("occlusion").agg(people=("op", "size"), recall_conf050=("op", "mean"),
                                               recall_conf0001=("low", "mean")).round(3).reset_index())
        result[station] = {"frames": len(jobs), "gt_people": n_gt,
                           "AP50": round(aps[0.5], 4), "AP50_95": round(float(np.mean(list(aps.values()))), 4),
                           "AP75": round(aps[0.75], 4),
                           "operating_point_conf050": {k: round(v, 4) for k, v in op_point.items()},
                           "max_recall_conf0001": round(max_recall, 4),
                           "recall_by_occlusion": by_occ.to_dict(orient="records"),
                           "check_vs_frozen_cache": check}
    out.mkdir(parents=True, exist_ok=True)
    (out / "detector_ap.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    plot(curves, result)
    return result


def plot(curves: dict, result: dict, path: Path = FIG) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"Stockerau": "#257de0", "Fels": "#f47230"}
    ink, grid = "#1c2833", "#d9d9d9"
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
    for station, (conf, prec, rec) in curves.items():
        env = np.maximum.accumulate(prec[::-1])[::-1]
        r = result[station]
        ax.plot(rec, env, color=colors[station], lw=2,
                label=f"{station} ({'val' if station == 'Stockerau' else 'test'}): AP@0.5 = {r['AP50']:.3f}")
        op = r["operating_point_conf050"]
        ax.plot(op["recall"], op["precision"], "o", ms=8, color=colors[station],
                markeredgecolor="white", markeredgewidth=2, zorder=5)
        ax.annotate(f"conf 0.50\nP {op['precision']:.2f} · R {op['recall']:.2f}", (op["recall"], op["precision"]),
                    xytext=(-12, -30), textcoords="offset points", ha="right", fontsize=7.5, color=ink)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall (người có nhãn, IoU ≥ 0.5)", color=ink, fontsize=9)
    ax.set_ylabel("Precision", color=ink, fontsize=9)
    ax.grid(color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("YOLO11m (COCO, không fine-tune): đường precision–recall", fontsize=10, color=ink, loc="left")
    fig.text(0.01, 0.01, "Chấm: điểm làm việc của hệ thống (conf 0.50). Bóng phản chiếu không có nhãn nên bị tính là FP.",
             fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    res = run()
    for st, r in res.items():
        print(st, {k: v for k, v in r.items() if k != "recall_by_occlusion"})
        print(pd.DataFrame(r["recall_by_occlusion"]).to_string(index=False))
