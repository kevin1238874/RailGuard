"""Protocol v2, G4: failure analysis of the frozen configuration on Fels (no method change).

    railguard g4        # outputs/real_eval/g4/{g4.json, frames.csv, renders/}

1. FN / FP of the final configuration, by cause.
2. Where the Moscow-selected M2 fails and the hand-set default does not (per-frame geometry).
3. Example frames: correct, partly wrong, completely wrong (rendered with the frozen pipeline).
"""
from __future__ import annotations

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .evaluate import _gt_instances
from .line_eval import _zone_from_pts
from .metrics import greedily_match

OUT = Path("outputs/real_eval/g4")
G3 = Path("outputs/real_eval/g3")
FINAL = "yolo11m+auto+R+F+P+H"


def _crowd(n: int) -> str:
    return "0-2" if n <= 2 else "3-5" if n <= 5 else "6+"


def causes(manifest, g3: Path = G3) -> tuple[dict, pd.DataFrame]:
    """Split FN/FP of the final run by cause, using the same caches as the evaluation."""
    from .single_image import drop_reflections, drop_reflections_l_only
    pred = pd.read_csv(g3 / "ablation" / "test" / FINAL / "predictions.csv")
    sel = json.loads((g3 / "g3.json").read_text(encoding="utf-8"))
    tag = "".join(f"_{k}{v}" for k, v in sorted(sel["m2"]["params"].items()))
    cache = g3 / "ablation" / "cache"
    dets = pickle.load((cache / "det_yolo11m.pkl").open("rb"))
    m2 = pickle.load((cache / f"m2_{sel['m2']['method']}{tag}_mask_yolo11m.pkl").open("rb"))
    df = pd.read_csv(manifest, dtype={"object_id": str})
    fn, fp = {}, {}
    per_frame = []
    for (seq, frame), rows in pred.groupby(["sequence", "frame"]):
        truth = rows[(rows.truth == 1) & (rows.object_id != "<unmatched_prediction>")]
        miss = truth[truth.prediction.astype(str) != "1"]
        main, status, fb = m2[(seq, int(frame))]
        zone = _zone_from_pts(main) if main is not None else (_zone_from_pts(fb) if fb is not None else None)
        source = "m2" if main is not None else ("fallback" if fb is not None else "none")
        raw = dets[(seq, int(frame))]
        kept = (drop_reflections_l_only(raw, zone, 0.507, 0.5) if source == "fallback"
                else drop_reflections(raw, zone, 0.5) if zone is not None else raw)
        gt, labels, _ = _gt_instances(df[(df.sequence == seq) & (df.frame == frame)])
        raw_matched = {g for g, _, _ in greedily_match(gt, raw, threshold=0.5)[0]}
        kept_matched = {g for g, _, _ in greedily_match(gt, kept, threshold=0.5)[0]}
        ids = [p.object_id for p in gt]
        for _, r in miss.iterrows():
            gi = ids.index(str(r.object_id))
            if r.prediction == "unknown_zone":
                c = "no_zone_frame"
            elif gi not in raw_matched:
                c = "detector_missed"
            elif gi not in kept_matched:
                c = "removed_by_R" if source == "m2" else "removed_by_H"
            elif str(r.prediction) == "0":
                c = "judged_SAFE"
            else:
                c = f"other:{r.reason}"
            fn[c] = fn.get(c, 0) + 1
        for _, r in rows[(rows.truth == 0) & (rows.prediction.astype(str) == "1")].iterrows():
            c = ("extra_box_" + ("fallback" if source == "fallback" else "m2_zone")
                 if r.object_id == "<unmatched_prediction>" else "safe_person_judged_DANGER")
            fp[c] = fp.get(c, 0) + 1
        per_frame.append({"sequence": seq, "frame": int(frame), "zone_source": source,
                          "people": len(gt), "violators": int(sum(labels)),
                          "tp": int((truth.prediction.astype(str) == "1").sum()), "fn": len(miss),
                          "fp": int(((rows.truth == 0) & (rows.prediction.astype(str) == "1")).sum())})
    return {"fn": dict(sorted(fn.items(), key=lambda x: -x[1])),
            "fp": dict(sorted(fp.items(), key=lambda x: -x[1]))}, pd.DataFrame(per_frame)


def geometry_per_frame(manifest, labels_dir, settings, jobs) -> pd.DataFrame:
    from .line_eval import frame_jobs
    from .line_labels import label_path, load_labels
    from .m2_select import _worker
    tasks, lab = [], None
    for job in frame_jobs(manifest, ["test"]):
        lab = lab or load_labels(label_path(labels_dir, job.sequence))
        if not lab.is_checked(job.frame):
            continue
        gt = lab.lines_at(job.frame)
        for name, method, c, h in settings:
            tasks.append((job.image, method, [(c, h)], "safe_side_edge", gt, {"frame": job.frame, "m2": name}))
    with ProcessPoolExecutor(jobs) as pool:
        rows = [r for rs in pool.map(_worker, tasks, chunksize=2) for r in rs]
    return pd.DataFrame(rows)


def render(manifest, frames, out: Path, labels_dir="labels/lines"):
    """Frozen pipeline overlay + hand-labelled L_safe (thin white) for reference."""
    from .final_pipeline import FinalPipeline, render as draw_result
    from .line_labels import label_path, load_labels
    from .single_image import track_side_for
    from .demo_app import _ground_truth  # GT people per frame
    pipe = FinalPipeline()
    gts = _ground_truth()
    df = pd.read_csv(manifest, dtype={"object_id": str})
    out.mkdir(parents=True, exist_ok=True)
    for tag, seq, frame in frames:
        path = df[(df.sequence == seq) & (df.frame == frame)].image.iloc[0]
        img = cv2.imread(path)
        res = pipe.run(img, track_side_for(seq))
        canvas = draw_result(img, res)
        lab = load_labels(label_path(labels_dir, seq)).lines_at(frame)
        for name in ("L_safe", "E"):
            pts = np.asarray(lab.get(name) or [], np.int32)
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)
        for x1, y1, x2, y2, v in gts.get((seq, frame), {}).get("boxes", []):
            if v:   # GT violators: small magenta corner marks
                for cx, cy in ((x1, y1), (x2, y2)):
                    cv2.circle(canvas, (int(cx), int(cy)), 9, (255, 0, 255), 3)
        cv2.putText(canvas, f"{tag} {frame}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
        cv2.imwrite(str(out / f"{tag}_{frame:05d}.jpg"), cv2.resize(canvas, (544, 960)))


def run(out: Path = OUT, manifest="data/processed/splits.csv", labels_dir="labels/lines", jobs=12, log=print):
    from .final_pipeline import FINAL as CFG
    out.mkdir(parents=True, exist_ok=True)
    by_cause, frames = causes(manifest)
    log(f"FN by cause: {by_cause['fn']}")
    log(f"FP by cause: {by_cause['fp']}")
    params = dict(CFG.m2_params)
    hough = {(24, .07): "loose", (16, .10): "default", (12, .13): "strict"}[
        (params.get("hough_votes_div", 16), params.get("hough_minlen_frac", .10))]
    geo = geometry_per_frame(manifest, labels_dir,
                             [("frozen", CFG.method, params.get("canny_scale", 1.0), hough),
                              ("default", "hsv_canny_hough", 1.0, "default")], jobs)
    g = geo.pivot_table(index="frame", columns="m2", values="ok", aggfunc="first")
    zf = geo.pivot_table(index="frame", columns="m2", values="has_zone", aggfunc="first")
    frames = frames.merge(g.rename(columns={"frozen": "ok_frozen", "default": "ok_default"}),
                          left_on="frame", right_index=True)
    frames = frames.merge(zf.rename(columns={"frozen": "zone_frozen", "default": "zone_default"}),
                          left_on="frame", right_index=True)
    frames["crowd"] = frames.people.map(_crowd)
    frames.to_csv(out / "frames.csv", index=False)
    contingency = pd.crosstab(frames.ok_frozen.map({True: "frozen ok", False: "frozen fail"}),
                              frames.ok_default.map({True: "default ok", False: "default fail"}))
    worse = frames[~frames.ok_frozen & frames.ok_default]
    by_crowd = frames.groupby("crowd").agg(frames=("frame", "size"), frozen_ok=("ok_frozen", "mean"),
                                           default_ok=("ok_default", "mean"),
                                           frozen_abstain=("zone_frozen", lambda s: 1 - s.mean()),
                                           default_abstain=("zone_default", lambda s: 1 - s.mean()))
    # example frames (§10): correct, partly wrong, completely wrong
    v = frames[frames.violators > 0]
    correct = v[(v.fn == 0) & (v.fp == 0)].sort_values("violators", ascending=False).head(2)
    partly = v[(v.tp > 0) & (v.fn > 0)].sort_values("fn", ascending=False).head(2)
    wrong = v[(v.tp == 0)].sort_values("violators", ascending=False).head(2)
    worse_ex = worse.sort_values("violators", ascending=False).head(2)
    examples = ([("correct", r.sequence, r.frame) for r in correct.itertuples()]
                + [("partial", r.sequence, r.frame) for r in partly.itertuples()]
                + [("wrong", r.sequence, r.frame) for r in wrong.itertuples()]
                + [("m2_worse", r.sequence, r.frame) for r in worse_ex.itertuples()])
    render(manifest, examples, out / "renders")
    result = {"fn_by_cause": by_cause["fn"], "fp_by_cause": by_cause["fp"],
              "m2_frames_frozen_vs_default": contingency.to_dict(),
              "m2_worse_frames": int(len(worse)),
              "m2_worse_violators": int(worse.violators.sum()),
              "m2_worse_fn": int(worse.fn.sum()),
              "by_crowd": by_crowd.round(3).reset_index().to_dict(orient="records"),
              "examples": [{"kind": k, "frame": int(f)} for k, _, f in examples]}
    (out / "g4.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    log(json.dumps(result, indent=2, default=str))
    return result
