"""Ablation of the single-image add-ons, with selection on val only.

Components (pre-declared in outputs/real_eval/DECISIONS.txt):
  D  detector size        yolo11n / yolo11s / yolo11m (conf and imgsz fixed)
  R  reflection filter    drop detections whose foot is beyond E by > 0.5 × box width
  F  L-only fallback      when M2 abstains, judge "beyond L" from a separately detected L
  P  person masking       remove edge pixels inside detected boxes before Hough (M2 and F)
  H  E prior for R        in fallback frames, apply R against E ≈ L + kappa × box height

Every configuration is scored on the same frames, with YOLO and M2 computed once and
cached. Selection follows the declared rule on the val split; the test split is reported
for every configuration as an ablation but never consulted when choosing.
"""
from __future__ import annotations

import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd

from .evaluate import evaluate_manifest
from .factor_eval import frame_counts, paired_bootstrap, usable_frames
from .line_eval import _zone_from_pts
from .single_image import drop_reflections, drop_reflections_l_only, track_side_for

DETECTORS = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt")
TIE = 1e-9


def _m2_worker(args):
    """M2 (optionally with person masking) and, if it abstains, the L-only fallback."""
    image_path, method, boxes, track_side, m2_params = args
    from .final_pipeline import estimate_zone_single
    cv2.setNumThreads(1)
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(image_path)
    est = estimate_zone_single(image, track_side, boxes, method, fallback=True, m2_params=m2_params)
    pts = lambda z: [list(z.safety_line.a), list(z.safety_line.b),
                     list(z.platform_edge.a), list(z.platform_edge.b)]
    main = None if est.m2_zone is None else pts(est.m2_zone)
    fallback = None if est.fallback_zone is None else pts(est.fallback_zone)
    return main, est.m2_status, fallback


def _detect_all(weights, usable, conf, imgsz, nms_iou, device, cache: Path, log):
    if cache.exists():
        with cache.open("rb") as fh:
            return pickle.load(fh)
    from .detection import YOLODetector
    det = YOLODetector("bbox", weights, conf, device, imgsz=imgsz, iou=nms_iou)
    out, t0 = {}, time.perf_counter()
    for job in usable:
        out[(job.sequence, job.frame)] = det.predict(cv2.imread(job.image))
    log(f"{weights}: detected {len(out)} frames in {time.perf_counter() - t0:.0f} s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as fh:
        pickle.dump(out, fh)
    return out


def _m2_all(method, usable, detections, jobs, cache: Path, log, m2_params=None):
    if cache.exists():
        with cache.open("rb") as fh:
            return pickle.load(fh)
    work = [(j.image, method,
             None if detections is None else [p.bbox for p in detections[(j.sequence, j.frame)]],
             track_side_for(j.sequence), m2_params) for j in usable]
    t0 = time.perf_counter()
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            res = list(pool.map(_m2_worker, work, chunksize=4))
    else:
        res = [_m2_worker(w) for w in work]
    out = {(j.sequence, j.frame): r for j, r in zip(usable, res)}
    log(f"M2 {method} ({cache.stem}): {len(out)} frames in {time.perf_counter() - t0:.0f} s")
    with cache.open("wb") as fh:
        pickle.dump(out, fh)
    return out


def run_ablation(manifest, labels_dir, out_dir, *, splits=("val", "test"), detectors=DETECTORS,
                 method: str = "hsv_canny_hough", conf: float = 0.50, imgsz: int = 1280,
                 nms_iou: float = 0.7, margin_frac: float = 0.5, kappa: float = 0.507,
                 jobs: int = 4, device=None, resamples: int = 2000, m2_params: dict | None = None,
                 log=print) -> dict:
    out = Path(out_dir)
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    usable, manual, skipped = usable_frames(manifest, labels_dir, splits)
    log(f"{len(usable)} frames; skipped {skipped}")

    dets = {d: _detect_all(d, usable, conf, imgsz, nms_iou, device,
                           cache / f"det_{Path(d).stem}.pkl", log) for d in detectors}
    # non-default M2 thresholds get their own cache files (protocol v2, G1 selection)
    tag = "".join(f"_{k}{v}" for k, v in sorted((m2_params or {}).items()))
    m2 = {None: _m2_all(method, usable, None, jobs, cache / f"m2_{method}{tag}_nomask.pkl", log, m2_params)}
    for d in detectors:
        m2[d] = _m2_all(method, usable, dets[d], jobs,
                        cache / f"m2_{method}{tag}_mask_{Path(d).stem}.pkl", log, m2_params)

    # evaluate_manifest calls zone_provider and then detection_filter for the same frame,
    # so the provider records whether that frame's zone came from the L-only fallback.
    state = {"fallback": False}

    def provider(mask_from, fallback):
        table = m2[mask_from]

        def get(seq, frame, _img):
            main, status, fb = table[(seq, frame)]
            state["fallback"] = False
            if main is not None:
                return _zone_from_pts(main), status
            if fallback and fb is not None:
                state["fallback"] = True
                return _zone_from_pts(fb), "l_only_fallback"
            return None, status
        return get

    def make_filter(cfg):
        if not cfg["R"] and not cfg["H"]:
            return None

        def filt(people, zone):
            if state["fallback"]:
                return drop_reflections_l_only(people, zone, kappa, margin_frac) if cfg["H"] else list(people)
            return drop_reflections(people, zone, margin_frac) if cfg["R"] else list(people)
        return filt

    base_cfg = {"R": 0, "F": 0, "P": 0, "H": 0}
    configs = [{**base_cfg, "boxes": "gt", "lines": "manual"}]
    for d in detectors:
        configs += [{**base_cfg, "boxes": d, "lines": "manual", "R": r} for r in (0, 1)]
    configs += [{**base_cfg, "boxes": "gt", "lines": "auto", "F": f} for f in (0, 1)]
    for d in detectors:
        configs += [{**base_cfg, "boxes": d, "lines": "auto", "R": r, "F": f, "P": p}
                    for r in (0, 1) for f in (0, 1) for p in (0, 1)]
        # H only acts in fallback frames, so it is only meaningful with F
        configs += [{**base_cfg, "boxes": d, "lines": "auto", "R": r, "F": 1, "P": p, "H": 1}
                    for r in (0, 1) for p in (0, 1)]

    rows, counts = [], {}
    for split in splits:
        frames = {(j.sequence, j.frame) for j in usable if j.split == split}
        if not frames:
            continue
        for cfg in configs:
            name = config_name(cfg)
            cell = out / split / name
            is_gt = cfg["boxes"] == "gt"
            if cfg["lines"] == "manual":
                zp = lambda s, f, _i: (manual[(s, f)], "hand_labelled")
            else:
                zp = provider(None if (is_gt or not cfg["P"]) else cfg["boxes"], bool(cfg["F"]))
            obs = None if is_gt else (lambda s, f, _i, d=cfg["boxes"]: dets[d][(s, f)])
            filt = None if is_gt else make_filter(cfg)
            m = evaluate_manifest(manifest, cell, "configs", split=split,
                                  detector="gt" if is_gt else "yolo", weights=None if is_gt else cfg["boxes"],
                                  confidence=conf, imgsz=imgsz, nms_iou=nms_iou, sample_visualizations=0,
                                  zone_provider=zp, observe=obs, frames=frames, detection_filter=filt)
            preds = pd.read_csv(cell / "predictions.csv")
            counts[(split, name)] = frame_counts(preds)
            fallback_frames = int(preds.loc[preds["zone_status"] == "l_only_fallback",
                                            ["sequence", "frame"]].drop_duplicates().shape[0])
            rows.append({"split": split, "config": name, **cfg, "tp": m["tp"], "fp": m["fp"],
                         "fn": m["fn"], "precision": round(m["precision"], 4),
                         "recall": round(m["recall"], 4), "f1": round(m["f1"], 4),
                         "no_zone_frames": m["abstained_frames"], "fallback_frames": fallback_frames,
                         "extra_boxes": m["extra_boxes"], "det_recall": round(m["det_recall"], 4)})
            log(f"{split:4s} {name:40s} F1 {m['f1']:.3f}")
    table = pd.DataFrame(rows)
    table.to_csv(out / "ablation.csv", index=False)

    selection = select_on_val(table, detectors)
    base = config_name({"boxes": detectors[0], "lines": "auto", "R": 0, "F": 0, "P": 0, "H": 0})
    final = selection["final"]
    comparisons = {}
    for split in splits:
        if (split, final) in counts and (split, base) in counts:
            d, lo, hi = paired_bootstrap(counts[(split, final)], counts[(split, base)], resamples=resamples)
            comparisons[split] = {"final_minus_base_f1": d, "ci95": [lo, hi]}
    report = {"method": method, "m2_params": m2_params or {}, "conf": conf, "imgsz": imgsz, "margin_frac": margin_frac, "kappa": kappa,
              "frames": {s: sum(j.split == s for j in usable) for s in splits},
              "skipped": skipped, "selection": selection, "base": base, "final_vs_base": comparisons}
    (out / "selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "ablation.md").write_text(markdown(table, report), encoding="utf-8")
    return report


def config_name(cfg: dict) -> str:
    boxes = "gt" if cfg["boxes"] == "gt" else Path(cfg["boxes"]).stem
    parts = [boxes, cfg["lines"]]
    parts += [k for k in ("R", "F", "P", "H") if cfg.get(k)]
    return "+".join(parts)


def select_on_val(table: pd.DataFrame, detectors) -> dict:
    """The pre-declared cumulative rule D -> R -> F -> P, on val F1 only."""
    val = table[table["split"] == "val"].set_index("config")["f1"]
    steps = []
    # D: best val F1 with hand-labelled lines, ties -> smaller (earlier in the list)
    scores = [(val[config_name({"boxes": d, "lines": "manual"})], i, d)
              for i, d in enumerate(detectors)]
    best = max(s[0] for s in scores)
    chosen_d = min((s for s in scores if s[0] >= best - TIE), key=lambda s: s[1])[2]
    steps.append({"step": "D", "candidates": {Path(d).stem: float(s) for s, _, d in scores},
                  "chosen": Path(chosen_d).stem})
    cfg = {"boxes": chosen_d, "lines": "auto", "R": 0, "F": 0, "P": 0, "H": 0}
    for comp in ("R", "F", "P", "H"):
        if config_name({**cfg, comp: 1}) not in val.index:   # H needs F
            continue
        without = val[config_name(cfg)]
        with_c = val[config_name({**cfg, comp: 1})]
        keep = with_c >= without - TIE
        steps.append({"step": comp, "val_f1_without": float(without), "val_f1_with": float(with_c),
                      "kept": bool(keep)})
        if keep:
            cfg = {**cfg, comp: 1}
    return {"rule": "val only; D by manual-line F1 (ties->smaller); R,F,P,H kept if val F1 not lower",
            "steps": steps, "final": config_name(cfg), "final_config": cfg}


def markdown(table: pd.DataFrame, report: dict) -> str:
    piv = table.pivot_table(index="config", columns="split", values="f1", sort=False)
    extra = table[table["split"] == "test"].set_index("config")
    lines = [f"M2 `{report['method']}`, conf {report['conf']}, imgsz {report['imgsz']}, "
             f"reflection margin {report['margin_frac']} × box width, "
             f"H kappa {report.get('kappa')} × box height.\n",
             "| Cấu hình | F1 val | F1 test | P test | R test | TP/FP/FN test | Frame không vùng (test) | Frame dùng fallback L (test) |",
             "|---|---|---|---|---|---|---|---|"]
    for name in piv.index:
        e = extra.loc[name] if name in extra.index else None
        tail = ("| | | | | |" if e is None else
                f"| {e['precision']:.3f} | {e['recall']:.3f} | {e['tp']}/{e['fp']}/{e['fn']} | "
                f"{e['no_zone_frames']} | {e['fallback_frames']} |")
        lines.append(f"| {name} | {piv.loc[name].get('val', float('nan')):.3f} | "
                     f"{piv.loc[name].get('test', float('nan')):.3f} " + tail)
    sel = report["selection"]
    lines += ["", "### Chọn trên val (quy tắc đã khai báo trước)", ""]
    for s in sel["steps"]:
        if s["step"] == "D":
            lines.append(f"- D: F1 val với vạch gán tay {s['candidates']} → chọn **{s['chosen']}**")
        else:
            lines.append(f"- {s['step']}: F1 val {s['val_f1_without']:.3f} → {s['val_f1_with']:.3f} → "
                         f"{'giữ' if s['kept'] else 'bỏ'}")
    lines.append(f"\nCấu hình cuối: **{sel['final']}** (so với gốc `{report['base']}`)")
    for split, c in report["final_vs_base"].items():
        lines.append(f"- {split}: chênh F1 {c['final_minus_base_f1']:+.3f} "
                     f"(95% CI {c['ci95'][0]:+.3f} đến {c['ci95'][1]:+.3f})")
    return "\n".join(lines) + "\n"
