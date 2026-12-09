"""Figures for docs/BAO_CAO.md.

    python scripts/make_report_figures.py
    python scripts/make_report_figures.py ablation    # only the ablation chart (no RailEye3D images needed)

Writes to docs/figures/:
  danger_zone_examples.jpg     Moscow danger_zone samples with derived L/E (CC BY 4.0, may be shared)
  ablation_f1.png              ablation chart, detector fixed at YOLO11m (numbers from g3 and ablation_v3 ablation.csv)
and to docs/figures/raileye3d/ (git-ignored: RailEye3D images are non-commercial and must not be re-hosted):
  stations.jpg                 Stockerau and Fels frames with person labels and hand-labelled L/E
  pipeline_steps.jpg           input -> YOLO boxes + detected lines -> final decision (Fels 04065)
  failure_cases.jpg            correct / partial / wrong examples from G4
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from railguard.line_labels import label_path, load_labels  # noqa: E402

OUT = ROOT / "docs" / "figures"
OUT_RE = OUT / "raileye3d"
YELLOW, ORANGE, CYAN = (0, 215, 255), (0, 140, 255), (255, 220, 0)
RED, GREEN, WHITE = (40, 40, 230), (60, 180, 60), (255, 255, 255)


def _caption(img, text, scale=1.0):
    h, w = img.shape[:2]
    bar = np.full((int(56 * scale), w, 3), 255, np.uint8)
    cv2.putText(bar, text, (14, int(38 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 1.0 * scale, (30, 30, 30),
                max(1, int(2 * scale)), cv2.LINE_AA)
    return np.vstack([img, bar])


def _fit(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)


def _hstack(imgs, gap=12):
    h = max(i.shape[0] for i in imgs)
    pad = lambda i: np.vstack([i, np.full((h - i.shape[0], i.shape[1], 3), 255, np.uint8)])
    out = []
    for k, i in enumerate(imgs):
        out.append(pad(i))
        if k < len(imgs) - 1:
            out.append(np.full((h, gap, 3), 255, np.uint8))
    return np.hstack(out)


def _poly(img, pts, color, t=4):
    cv2.polylines(img, [np.asarray(pts, np.int32).reshape(-1, 1, 2)], False, color, t, cv2.LINE_AA)


def _image(seq, frame):
    for ext in ("png", "jpg", "jpeg"):
        p = ROOT / "data" / seq / f"{frame:05d}.{ext}"
        if p.exists():
            return cv2.imread(str(p))
    raise FileNotFoundError(f"{seq}/{frame}")


def stations(manifest):
    df = pd.read_csv(manifest, dtype={"object_id": str})
    panels = []
    for seq, frame, name in (("red-00-00-front-left", 30, "Stockerau (val)"),
                             ("red-04-01-front-left", 1785, "Fels (test)")):
        rows = df[(df.sequence == seq) & (df.frame == frame) & df.object_present.astype(bool)]
        if rows.empty:   # fall back to the first labelled frame
            frame = int(df[df.sequence == seq].frame.min())
            rows = df[(df.sequence == seq) & (df.frame == frame) & df.object_present.astype(bool)]
        img = _image(seq, frame)
        lines = load_labels(label_path(ROOT / "labels" / "lines", seq)).lines_at(frame)
        for key, color in (("L_safe", YELLOW), ("L_track", ORANGE), ("E", CYAN)):
            if lines.get(key):
                _poly(img, lines[key], color, 5)
        for r in rows.itertuples():
            unsafe = str(r.beyond_safety_line).strip().lower() in {"true", "1"}
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), RED if unsafe else GREEN, 4)
        n, k = len(rows), sum(str(v).strip().lower() in {"true", "1"} for v in rows.beyond_safety_line)
        panels.append(_caption(_fit(img, 960), f"{name}, frame {frame}: {n} people, {k} beyond the line"))
    legend = _caption(np.full((1, panels[0].shape[1] * 2 + 12, 3), 255, np.uint8),
                      "yellow = L_safe, orange = L_track, cyan = E (hand-labelled); "
                      "red box = beyond_safety_line, green = safe", 0.8)
    cv2.imwrite(str(OUT_RE / "stations.jpg"), np.vstack([_hstack(panels), legend]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def danger_zone():
    from railguard.danger_zone import load
    items = load(ROOT / "data" / "danger_zone")
    picks, seen = [], set()
    for it in items:
        if it.boundary_type not in seen and it.split == "train":
            seen.add(it.boundary_type)
            picks.append(it)
    panels = []
    for it in picks[:3]:
        img = cv2.imread(str(it.file))
        h, w = img.shape[:2]
        for seg, color in ((it.zone.safety_line, YELLOW), (it.zone.platform_edge, CYAN)):
            cv2.line(img, tuple(map(int, seg.a)), tuple(map(int, seg.b)), color, 5, cv2.LINE_AA)
        kind = {"vang": "yellow paint", "trang/sang": "white / light strip", "toi": "dark strip"}.get(
            it.boundary_type, it.boundary_type)
        panels.append(_caption(_fit(img, 420), f"{it.station}: {kind}", 0.6))
    legend = _caption(np.full((1, sum(p.shape[1] for p in panels) + 24, 3), 255, np.uint8),
                      "yellow = L, cyan = E (derived from the danger-zone polygon). Source: Roboflow Metro Detection, CC BY 4.0",
                      0.55)
    cv2.imwrite(str(OUT / "danger_zone_examples.jpg"), np.vstack([_hstack(panels), legend]),
                [cv2.IMWRITE_JPEG_QUALITY, 88])


def pipeline_steps(seq="red-04-01-front-left", frame=4065):
    from railguard.final_pipeline import FINAL, FinalPipeline, render
    img = _image(seq, frame)
    res = FinalPipeline().run(img, "right", FINAL)
    a = img.copy()
    b = img.copy()
    for p in res.detections:
        x1, y1, x2, y2 = map(int, p.bbox)
        cv2.rectangle(b, (x1, y1), (x2, y2), WHITE, 4)
    if res.zone is not None:
        for seg, color in ((res.zone.safety_line, YELLOW), (res.zone.platform_edge, CYAN)):
            cv2.line(b, tuple(map(int, seg.a)), tuple(map(int, seg.b)), color, 6, cv2.LINE_AA)
    c = render(img, res)
    danger = sum(d.status == "DANGER" for d in res.decisions)
    panels = [_caption(_fit(a, 640), "(a) input image", 0.8),
              _caption(_fit(b, 640), f"(b) YOLO11m: {len(res.detections)} boxes; L yellow, E cyan", 0.8),
              _caption(_fit(c, 640), f"(c) R removes {len(res.reflections)} reflection(s); {danger} DANGER", 0.8)]
    cv2.imwrite(str(OUT_RE / "pipeline_steps.jpg"), _hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])


def failure_cases():
    src = ROOT / "outputs" / "real_eval" / "g4" / "renders"
    picks = [("correct_01785.jpg", "Correct (1785)"), ("partial_01590.jpg", "Partly wrong (1590)"),
             ("wrong_03510.jpg", "Wrong: no line found -> UNKNOWN (3510)"),
             ("wrong_03825.jpg", "Wrong: E misplaced, R drops real people (3825)")]
    tiles = [_caption(_fit(cv2.imread(str(src / f)), 800), t, 0.8) for f, t in picks]
    grid = np.vstack([_hstack(tiles[:2]), np.full((12, tiles[0].shape[1] * 2 + 12, 3), 255, np.uint8),
                      _hstack(tiles[2:])])
    cv2.imwrite(str(OUT_RE / "failure_cases.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def ablation():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Detector fixed at YOLO11m for every bar; the first bar is the baseline (no P/F/R/H).
    steps = ["Baseline\nYOLO11m + bộ dò vạch", "+ R", "+ R + F", "+ R + F + P", "+ R + F + P + H\n(đề xuất)"]
    sel = [0.601, 0.621, 0.716, 0.710, 0.752]   # CĐ-chọn: outputs/real_eval/g3/ablation/ablation.csv (test)
    hand = [0.653, 0.705, 0.749, 0.755, 0.788]  # CĐ-tay: outputs/real_eval/ablation_v3 (test, dev-test)
    blue, orange, ink, grid = "#257de0", "#f47230", "#1c2833", "#d9d9d9"
    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=200)
    x = np.arange(len(steps))
    w = 0.36
    for off, vals, color, lab in ((-w / 2 - 0.01, sel, blue, "CĐ-chọn: ngưỡng chọn bằng dữ liệu (hệ thống đề xuất)"),
                                  (w / 2 + 0.01, hand, orange, "CĐ-tay: ngưỡng chỉnh tay (Fels đã xem khi phát triển)")):
        bars = ax.bar(x + off, vals, w, color=color, label=lab, zorder=3)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], padding=3, fontsize=8, color=ink)
    ax.set_xlim(-0.6, len(steps) - 0.4)
    ax.set_xticks(x, steps, fontsize=8.5, color=ink)
    ax.set_ylim(0.5, 0.85)
    ax.set_ylabel("F1 theo người trên Fels (test)", color=ink, fontsize=9)
    ax.grid(axis="y", color=grid, lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("Ablation trên Fels: thêm lần lượt từng bước (detector cố định YOLO11m)",
                 fontsize=10.5, color=ink, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "ablation_f1.png")
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["ablation"]:  # chart only: needs no RailEye3D images
        ablation()
        sys.exit()
    OUT_RE.mkdir(parents=True, exist_ok=True)
    ablation()
    danger_zone()
    stations(ROOT / "data" / "processed" / "splits.csv")
    failure_cases()
    pipeline_steps()
    print("figures written to", OUT)
