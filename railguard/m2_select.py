"""Protocol v2, G1: select M2 (method + numeric thresholds) on danger_zone train/val + Stockerau.

    railguard m2-select --jobs 12          # writes outputs/real_eval/m2_select/

Train: every grid combination on the danger_zone train split; keep the top 5 by success@tau.
Val:   the top 5 on danger_zone val and on Stockerau (hand-labelled L_safe/E); pick the best mean.
The rule is pre-declared in docs/PROTOCOL_V2.md §6 and outputs/real_eval/DECISIONS.txt.
Fels is never touched here.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from .boundaries import M2_PARAM_DEFAULTS
from .danger_zone import load as load_danger_zone

METHODS = ("hsv_canny_hough", "lab_canny_hough", "hybrid_region_evidence", "hsv_hough_cluster",
           "lab_hough_cluster", "hsv_hough_ransac", "lab_hough_ransac")
CANNY = (0.7, 1.0, 1.4)
HOUGH = {"loose": (24, 0.07), "default": (16, 0.10), "strict": (12, 0.13)}
TAU_FRAC = 0.025
TOP_K = 5
DEFAULT_COMBO = ("hsv_canny_hough", 1.0, "default")   # method used before protocol v2


def _md(df: pd.DataFrame, index: bool = False) -> str:
    """Markdown table without the optional 'tabulate' dependency."""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(lines)


def grid():
    return [(m, c, h) for m in METHODS for c in CANNY for h in HOUGH]


def params_of(canny: float, hough: str) -> dict:
    votes, minlen = HOUGH[hough]
    return {"canny_scale": canny, "hough_votes_div": votes, "hough_minlen_frac": minlen}


def n_non_default(combo) -> int:
    _, c, h = combo
    p = params_of(c, h)
    return sum(p[k] != M2_PARAM_DEFAULTS[k] for k in p)


def _worker(task):
    """One image, one method, several parameter settings (image decoded once)."""
    from .boundaries import estimate_zone, set_m2_params
    from .line_eval import evaluate_frame
    path, method, settings, convention, gt, meta = task
    cv2.setNumThreads(1)
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    width = image.shape[1]
    rows = []
    for canny, hough in settings:
        set_m2_params(**params_of(canny, hough))
        t0 = time.perf_counter()
        res = estimate_zone(image, method=method, preprocess="raw", stripe_convention=convention)
        zone = res.zone
        if zone is not None:
            try:
                zone.polygon()
            except (ValueError, cv2.error):
                zone = None
        m = evaluate_frame(zone, gt, convention)
        worst = max(m["L_max_px"], m["E_max_px"]) if zone is not None else float("nan")
        rows.append({**meta, "method": method, "canny": canny, "hough": hough,
                     "has_zone": zone is not None, "L_max_px": m["L_max_px"], "E_max_px": m["E_max_px"],
                     "worst_px": worst, "tau_px": TAU_FRAC * width,
                     "ok": bool(zone is not None and worst <= TAU_FRAC * width),
                     "zone_iou": m["zone_iou"], "seconds": time.perf_counter() - t0})
    return rows


def _dz_tasks(images, combos):
    by_method: dict[str, list] = {}
    for m, c, h in combos:
        by_method.setdefault(m, []).append((c, h))
    tasks = []
    for d in images:
        gt = {"L_track": [list(d.zone.safety_line.a), list(d.zone.safety_line.b)],
              "E": [list(d.zone.platform_edge.a), list(d.zone.platform_edge.b)]}
        meta = {"set": f"moscow_{d.split}", "station": d.station, "image": d.file.name,
                "boundary_type": d.boundary_type}
        tasks += [(d.file, m, s, "track_side_edge", gt, meta) for m, s in by_method.items()]
    return tasks


def _stockerau_tasks(manifest, labels_dir, combos):
    from .line_eval import frame_jobs
    from .line_labels import label_path, load_labels
    by_method: dict[str, list] = {}
    for m, c, h in combos:
        by_method.setdefault(m, []).append((c, h))
    tasks = []
    labels = {}
    for job in frame_jobs(manifest, ["val"]):
        if job.sequence not in labels:
            labels[job.sequence] = load_labels(label_path(labels_dir, job.sequence))
        lab = labels[job.sequence]
        if not lab.is_checked(job.frame):
            continue
        gt = lab.lines_at(job.frame)
        if not gt.get("L_safe") or not gt.get("E"):
            continue
        meta = {"set": "raileye_val", "station": job.sequence, "image": f"{job.frame:05d}",
                "boundary_type": "vang"}
        tasks += [(job.image, m, s, "safe_side_edge", gt, meta) for m, s in by_method.items()]
    return tasks


def _run(tasks, jobs, log, label):
    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, r in enumerate(pool.map(_worker, tasks, chunksize=2)):
            rows += r
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                log(f"  {label}: {i + 1}/{len(tasks)} tasks, {time.perf_counter() - t0:.0f} s")
    return pd.DataFrame(rows)


def score(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["method", "canny", "hough"], sort=False)
    return pd.DataFrame({"success": g["ok"].mean(), "zone_iou": g["zone_iou"].mean(),
                         "abstain": 1 - g["has_zone"].mean(), "n": g.size()}).reset_index()


def run(out_dir="outputs/real_eval/m2_select", manifest="data/processed/splits.csv",
        labels_dir="labels/lines", danger_root="data/danger_zone", jobs=12,
        reuse_train: Path | None = None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dz = load_danger_zone(danger_root)
    train = [d for d in dz if d.split == "train"]
    val = [d for d in dz if d.split == "val"]
    combos = grid()

    # --- train
    train_csv = out / "train_frames.csv"
    if reuse_train is not None and not train_csv.exists():
        import shutil
        shutil.copyfile(reuse_train, train_csv)      # train scores do not depend on the RailEye3D split
    if train_csv.exists():
        tr = pd.read_csv(train_csv)
        log(f"train: reusing {train_csv}")
    else:
        log(f"train: {len(combos)} combos x {len(train)} images")
        tr = _run(_dz_tasks(train, combos), jobs, log, "train")
        tr.to_csv(train_csv, index=False)
    ts = score(tr).sort_values(["success", "zone_iou"], ascending=False).reset_index(drop=True)
    ts["rank"] = ts.index + 1
    ts.to_csv(out / "train_scores.csv", index=False)
    top = [tuple(r) for r in ts.head(TOP_K)[["method", "canny", "hough"]].itertuples(index=False)]
    log(f"top {TOP_K} on train: {top}")

    # --- val (top-k only)
    val_csv = out / "val_frames.csv"
    va = _run(_dz_tasks(val, top) + _stockerau_tasks(manifest, labels_dir, top), jobs, log, "val")
    va.to_csv(val_csv, index=False)
    parts = {}
    for name, sel in (("moscow_val", va["set"] == "moscow_val"), ("raileye_val", va["set"] == "raileye_val"),
                      ("moscow_val_no_kievskaya", (va["set"] == "moscow_val") & (va["station"] != "Kievskaya"))):
        parts[name] = score(va[sel]).set_index(["method", "canny", "hough"])["success"]
    vs = pd.DataFrame(parts).reset_index()
    vs["val_score"] = (vs["moscow_val"] + vs["raileye_val"]) / 2
    vs = vs.merge(ts[["method", "canny", "hough", "success", "rank"]].rename(
        columns={"success": "train_success", "rank": "train_rank"}), on=["method", "canny", "hough"])
    vs["non_default"] = [n_non_default(tuple(r)) for r in vs[["method", "canny", "hough"]].itertuples(index=False)]
    vs = vs.sort_values(["val_score", "train_success", "non_default"], ascending=[False, False, True])
    vs.to_csv(out / "val_scores.csv", index=False)
    chosen = tuple(vs.iloc[0][["method", "canny", "hough"]])

    # --- report-only extras
    default_rank = int(ts[(ts.method == DEFAULT_COMBO[0]) & (ts.canny == DEFAULT_COMBO[1])
                          & (ts.hough == DEFAULT_COMBO[2])]["rank"].iloc[0])
    by_type = (tr.groupby(["method", "canny", "hough", "boundary_type"])["ok"].mean().unstack()
               .loc[[c for c in top]])
    report = {"rule": "docs/PROTOCOL_V2.md §6", "tau_frac": TAU_FRAC, "grid_size": len(combos),
              "train_images": len(train), "val_images_moscow": len(val),
              "val_frames_raileye": int((va["set"] == "raileye_val").sum() // max(1, len(top))),
              "top_k_train": [list(c) for c in top],
              "chosen": {"method": chosen[0], "params": params_of(chosen[1], chosen[2]),
                         "canny": chosen[1], "hough": chosen[2]},
              "default_combo": list(DEFAULT_COMBO), "default_train_rank": default_rank}
    (out / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = ["# G1: chọn M2 trên danger_zone + Stockerau\n",
          f"τ = {TAU_FRAC:.1%} bề rộng ảnh. Lưới {len(combos)} tổ hợp; {len(train)} ảnh train.\n",
          "## Top 10 trên train\n", _md(ts.head(10)),
          f"\nTổ hợp mặc định `{DEFAULT_COMBO}`: hạng {default_rank}/{len(combos)} trên train.\n",
          "## Val (top 5)\n", _md(vs),
          f"\n**Chọn: {chosen}** → {params_of(chosen[1], chosen[2])}\n",
          "## Train theo loại ranh giới (top 5)\n", _md(by_type, index=True)]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log(f"chosen: {chosen}")
    return report
