"""Learned M2 (protocol v2, G5): YOLO11n-seg trained on danger_zone, mask -> L/E lines.

    python -m railguard seg-m2 export          # data/danger_zone_yolo/ (YOLO-seg format, split by station)
    python -m railguard seg-m2 train           # GPU env: .venv-gpu
    python -m railguard seg-m2 eval            # Moscow val (choose conf) -> Moscow test, Stockerau

The danger_zone polygons stop at the track-side edge of the stripe, so the mask's platform-side
edge is L_track. For RailEye3D (L_safe) the line is moved across the painted stripe with the same
paint-run code M2 uses (``shift_to_safe``); both variants are reported.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from .geometry import HazardZone, Segment

DZ_ROOT = Path("data/danger_zone")
YOLO_ROOT = Path("data/danger_zone_yolo")
OUT = Path("outputs/real_eval/seg_m2")
TRAIN_ARGS = {"model": "yolo11n-seg.pt", "epochs": 100, "imgsz": 640, "batch": 16, "patience": 30,
              "seed": 0, "deterministic": True, "optimizer": "auto", "workers": 4}
CONF_GRID = (0.10, 0.25, 0.50)
ROW_FROM = 0.35          # fit lines on mask rows below this fraction of the image height
MIN_ROWS = 20


# ----------------------------------------------------------------------------- dataset

def export(dz_root: Path = DZ_ROOT, out: Path = YOLO_ROOT) -> dict:
    """Polygons -> YOLO-seg labels; split by station as in nhan/split.json."""
    split = {r["file_name"]: r["split"] for r in
             csv.DictReader((dz_root / "nhan" / "danger_zone_L_E_coordinates.csv").open(encoding="utf-8"))}
    counts = {"train": 0, "val": 0, "test": 0}
    for sub in ("images", "labels"):
        for s in counts:
            (out / sub / s).mkdir(parents=True, exist_ok=True)
    with (dz_root / "nhan" / "danger_zone_labels_by_video.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            s = split[r["file_name"]]
            src = dz_root / "data" / "train" / r["file_name"]
            h, w = cv2.imread(str(src)).shape[:2]
            lines = []
            for poly in json.loads(r["polygons_xy"]):
                if len(poly) < 3:
                    continue
                pts = np.clip(np.asarray(poly, float) / [w, h], 0, 1).ravel()
                lines.append("0 " + " ".join(f"{v:.6f}" for v in pts))
            shutil.copyfile(src, out / "images" / s / r["file_name"])
            (out / "labels" / s / (Path(r["file_name"]).stem + ".txt")).write_text("\n".join(lines) + "\n")
            counts[s] += 1
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: danger-zone\n", encoding="utf-8")
    return counts


def train(data: Path = YOLO_ROOT / "dataset.yaml", out: Path = OUT, device=0, **overrides):
    from ultralytics import YOLO
    args = {**TRAIN_ARGS, **overrides}
    model = YOLO(args.pop("model"))
    return model.train(data=str(data), project=str(out.resolve()), name="train", exist_ok=True,
                       device=device, **args)


# ----------------------------------------------------------------------------- mask -> lines

def _fit_x_of_y(ys: np.ndarray, xs: np.ndarray, rng: np.random.Generator, iters: int = 200,
                tol: float = 3.0) -> tuple[float, float] | None:
    """RANSAC fit of x = a*y + b on the mask edge points."""
    if len(ys) < MIN_ROWS:
        return None
    best, best_in = None, 0
    for _ in range(iters):
        i, j = rng.choice(len(ys), 2, replace=False)
        if ys[i] == ys[j]:
            continue
        a = (xs[i] - xs[j]) / (ys[i] - ys[j])
        b = xs[i] - a * ys[i]
        inl = np.abs(a * ys + b - xs) <= tol
        if inl.sum() > best_in:
            best, best_in = inl, int(inl.sum())
    if best is None or best_in < MIN_ROWS:
        return None
    a, b = np.polyfit(ys[best], xs[best], 1)
    return float(a), float(b)


def mask_to_zone(mask: np.ndarray, track_side: str, seed: int = 0) -> HazardZone | None:
    """Platform-side mask edge -> L (track-side stripe edge), track-side edge -> E."""
    h, w = mask.shape
    ys, left, right = [], [], []
    for y in range(int(ROW_FROM * h), h):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            ys.append(y), left.append(xs[0]), right.append(xs[-1])
    if len(ys) < MIN_ROWS:
        return None
    ys = np.asarray(ys, float)
    rng = np.random.default_rng(seed)
    fl, fr = _fit_x_of_y(ys, np.asarray(left, float), rng), _fit_x_of_y(ys, np.asarray(right, float), rng)
    if fl is None or fr is None:
        return None
    e_fit, l_fit = (fr, fl) if track_side == "right" else (fl, fr)
    y0, y1 = float(ys.min()), float(h - 1)
    seg = lambda f: Segment((f[0] * y0 + f[1], y0), (f[0] * y1 + f[1], y1))
    zone = HazardZone(seg(l_fit), seg(e_fit))
    try:
        zone.polygon()
    except (ValueError, cv2.error):
        return None
    return zone


def shift_to_safe(image: np.ndarray, zone: HazardZone) -> HazardZone:
    """Move L from the stripe's track-side edge to its platform-side edge (paint runs, as in M2)."""
    from .boundaries import _painted_stroke_convention, paint_mask
    mask = paint_mask(image, "both")
    line, meta = _painted_stroke_convention(mask, zone.safety_line, zone.platform_edge, "safe_side_edge")
    return HazardZone(line, zone.platform_edge)


class SegM2:
    """Trained model wrapper: image -> zone (L_track by default, L_safe with ``safe=True``)."""

    def __init__(self, weights, conf: float = 0.25, device=None, imgsz: int = 640):
        from ultralytics import YOLO
        self.model, self.conf, self.device, self.imgsz = YOLO(str(weights)), conf, device, imgsz

    def mask(self, image: np.ndarray) -> np.ndarray | None:
        r = self.model.predict(image, conf=self.conf, imgsz=self.imgsz, device=self.device,
                               retina_masks=True, verbose=False)[0]
        if r.masks is None or len(r.masks) == 0:
            return None
        m = (r.masks.data.cpu().numpy() > 0.5).any(axis=0).astype(np.uint8)
        return cv2.resize(m, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    def zone(self, image: np.ndarray, track_side: str, safe: bool = False) -> HazardZone | None:
        m = self.mask(image)
        z = None if m is None else mask_to_zone(m, track_side)
        return shift_to_safe(image, z) if (z is not None and safe) else z


# ----------------------------------------------------------------------------- evaluation

def _score(rows) -> dict:
    n = len(rows)
    return {"n": n, "success": round(sum(r["ok"] for r in rows) / n, 4) if n else None,
            "abstain": round(sum(not r["has_zone"] for r in rows) / n, 4) if n else None,
            "zone_iou": round(float(np.mean([r["zone_iou"] for r in rows])), 4) if n else None}


def _eval_one(zone, gt, convention, width) -> dict:
    from .line_eval import evaluate_frame
    m = evaluate_frame(zone, gt, convention)
    worst = max(m["L_max_px"], m["E_max_px"]) if zone is not None else float("nan")
    return {"has_zone": zone is not None, "ok": bool(zone is not None and worst <= 0.025 * width),
            "worst_px": worst, "zone_iou": m["zone_iou"], "L_max_px": m["L_max_px"], "E_max_px": m["E_max_px"]}


def evaluate(weights, out: Path = OUT, device=0, manifest="data/processed/splits.csv",
             labels_dir="labels/lines", log=print) -> dict:
    """Choose conf on Moscow val; report Moscow test and Stockerau (L_track and L_safe variants)."""
    from .danger_zone import load
    from .line_eval import frame_jobs
    from .line_labels import label_path, load_labels
    dz = load()
    gt_dz = lambda d: {"L_track": [list(d.zone.safety_line.a), list(d.zone.safety_line.b)],
                       "E": [list(d.zone.platform_edge.a), list(d.zone.platform_edge.b)]}
    report = {"weights": str(weights), "conf_grid": list(CONF_GRID), "val_moscow": {}}
    for conf in CONF_GRID:
        seg = SegM2(weights, conf, device)
        rows = [_eval_one(seg.zone(cv2.imread(str(d.file)), d.track_side), gt_dz(d), "track_side_edge", 720)
                for d in dz if d.split == "val"]
        report["val_moscow"][str(conf)] = _score(rows)
        log(f"conf {conf}: Moscow val {report['val_moscow'][str(conf)]}")
    # highest success, then IoU, then the middle (default) conf
    conf = max(CONF_GRID, key=lambda c: (report["val_moscow"][str(c)]["success"],
                                         report["val_moscow"][str(c)]["zone_iou"], -abs(c - 0.25)))
    report["conf"] = conf
    seg = SegM2(weights, conf, device)
    report["test_moscow"] = _score([_eval_one(seg.zone(cv2.imread(str(d.file)), d.track_side), gt_dz(d),
                                              "track_side_edge", 720) for d in dz if d.split == "test"])
    st_track, st_safe = [], []
    lab = None
    for job in frame_jobs(manifest, ["val"]):
        lab = lab or load_labels(label_path(labels_dir, job.sequence))
        if not lab.is_checked(job.frame):
            continue
        gt = lab.lines_at(job.frame)
        img = cv2.imread(job.image)
        z = seg.zone(img, "right")
        st_track.append(_eval_one(z, gt, "track_side_edge", img.shape[1]))
        st_safe.append(_eval_one(None if z is None else shift_to_safe(img, z), gt, "safe_side_edge", img.shape[1]))
    report["stockerau_L_track"] = _score(st_track)
    report["stockerau_L_safe_shifted"] = _score(st_safe)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(json.dumps(report, indent=2))
    return report
