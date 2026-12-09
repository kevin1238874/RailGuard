"""Confusion matrix of the final configuration on Fels (report only, no method change).

    python -m railguard.confusion          # outputs/real_eval/confusion/, docs/figures/confusion_matrix.png

Rows are the ground truth of every labelled person (violator / safe), plus a third row for
detector boxes that match no labelled person (mostly reflections on the train body).
Columns follow the pipeline, so each cell says where a person ended up:
DANGER, SAFE, UNKNOWN (no line in the frame or foot outside the observed zone),
missed by the detector, or removed by the geometric filters R/H.
Reads the same caches and predictions as the frozen test run (outputs/real_eval/g3).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd

from .evaluate import _gt_instances
from .line_eval import _zone_from_pts
from .metrics import greedily_match

G3 = Path("outputs/real_eval/g3")
OUT = Path("outputs/real_eval/confusion")
FIG = Path("docs/figures/confusion_matrix.png")
FINAL = "yolo11m+auto+R+F+P+H"
ROWS = ["violator", "safe", "no_person"]
COLS = ["DANGER", "SAFE", "UNKNOWN", "detector_missed", "removed_by_RH"]


def compute(manifest="data/processed/splits.csv", g3: Path = G3, config: str = FINAL) -> dict:
    from .single_image import drop_reflections, drop_reflections_l_only
    pred = pd.read_csv(g3 / "ablation" / "test" / config / "predictions.csv",
                       dtype={"object_id": str, "prediction": str})
    sel = json.loads((g3 / "g3.json").read_text(encoding="utf-8"))
    tag = "".join(f"_{k}{v}" for k, v in sorted(sel["m2"]["params"].items()))
    cache = g3 / "ablation" / "cache"
    dets = pickle.load((cache / "det_yolo11m.pkl").open("rb"))
    m2 = pickle.load((cache / f"m2_{sel['m2']['method']}{tag}_mask_yolo11m.pkl").open("rb"))
    df = pd.read_csv(manifest, dtype={"object_id": str})

    cm = {r: dict.fromkeys(COLS, 0) for r in ROWS}
    removed_split = {"R": 0, "H": 0}
    for (seq, frame), rows in pred.groupby(["sequence", "frame"]):
        main, _status, fb = m2[(seq, int(frame))]
        zone = _zone_from_pts(main) if main is not None else (_zone_from_pts(fb) if fb is not None else None)
        source = "m2" if main is not None else ("fallback" if fb is not None else "none")
        raw = dets[(seq, int(frame))]
        kept = (drop_reflections_l_only(raw, zone, 0.507, 0.5) if source == "fallback"
                else drop_reflections(raw, zone, 0.5) if zone is not None else raw)
        gt, _labels, _ = _gt_instances(df[(df.sequence == seq) & (df.frame == frame)])
        raw_m = greedily_match(gt, raw, threshold=0.5)[0]
        kept_m = greedily_match(gt, kept, threshold=0.5)[0]
        raw_matched = {g for g, _, _ in raw_m}
        ids = [p.object_id for p in gt]

        for _, r in rows[rows.object_id != "<unmatched_prediction>"].iterrows():
            row = "violator" if int(r.truth) == 1 else "safe"
            p = r.prediction
            if p == "1":
                col = "DANGER"
            elif p == "0":
                col = "SAFE"
            elif p in ("unknown", "unknown_zone"):
                col = "UNKNOWN"
            elif ids.index(str(r.object_id)) not in raw_matched:
                col = "detector_missed"
            else:
                col = "removed_by_RH"
                removed_split["R" if source == "m2" else "H"] += 1
            cm[row][col] += 1

        # Boxes that match no labelled person: those kept are in predictions.csv,
        # those dropped by R/H are not, so count them from the raw detections.
        extra = rows[rows.object_id == "<unmatched_prediction>"]
        for p in extra.prediction:
            cm["no_person"]["DANGER" if p == "1" else "SAFE" if p == "0" else "UNKNOWN"] += 1
        raw_extra = len(raw) - len(raw_m)
        if zone is None:
            cm["no_person"]["UNKNOWN"] += raw_extra  # frame without a line: whole frame UNKNOWN
        else:
            cm["no_person"]["removed_by_RH"] += raw_extra - (len(kept) - len(kept_m))

    v, s, x = cm["violator"], cm["safe"], cm["no_person"]
    binary = {"tp": v["DANGER"], "fn": sum(v.values()) - v["DANGER"],
              "fp": s["DANGER"] + x["DANGER"], "tn_detected_safe": s["SAFE"]}
    p = binary["tp"] / (binary["tp"] + binary["fp"])
    rc = binary["tp"] / (binary["tp"] + binary["fn"])
    binary.update(precision=round(p, 4), recall=round(rc, 4), f1=round(2 * p * rc / (p + rc), 4))
    return {"config": config, "matrix": cm, "removed_split": removed_split, "binary": binary}


LABELS_VI = {
    "rows": ["Vi phạm", "An toàn", "Không có người\n(box thừa)"],
    "cols": ["DANGER", "SAFE", "UNKNOWN", "Detector\nbỏ sót", "Bị R/H\nloại"],
}


def plot(res: dict, path: Path = FIG) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # One-hue sequential ramp (light -> dark blue); colour = share of the row.
    cmap = LinearSegmentedColormap.from_list("seq", ["#f7f9fc", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    m = res["matrix"]
    counts = [[m[r][c] for c in COLS] for r in ROWS]
    shares = [[c / max(sum(row), 1) for c in row] for row in counts]

    fig, ax = plt.subplots(figsize=(8.2, 3.9), dpi=200)
    ax.imshow(shares, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(counts):
        for j, n in enumerate(row):
            if i == 2 and j == 3:
                ax.text(j, i, "—", ha="center", va="center", color="#9a9a9a", fontsize=11)
                continue
            ink = "white" if shares[i][j] > 0.55 else "#1f1f1f"
            ax.text(j, i - 0.1, f"{n}", ha="center", va="center", color=ink, fontsize=12, fontweight="bold")
            ax.text(j, i + 0.22, f"{shares[i][j]:.0%}", ha="center", va="center", color=ink, fontsize=8.5)
    totals = [sum(r) for r in counts]
    ax.set_yticks(range(3), [f"{lab}\n(n = {t})" for lab, t in zip(LABELS_VI["rows"], totals)], fontsize=9)
    ax.set_xticks(range(5), LABELS_VI["cols"], fontsize=9)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("Kết quả của hệ thống", fontsize=9.5, color="#444444", labelpad=8)
    ax.set_ylabel("Nhãn", fontsize=9.5, color="#444444")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, 5)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, 3)], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    b = res["binary"]
    fig.text(0.01, 0.015,
             f"Fels (test), YOLO11m + CĐ-chọn + P/F/R/H. Màu = tỉ lệ trong hàng. "
             f"TP {b['tp']} · FN {b['fn']} · FP {b['fp']} → P {b['precision']:.3f}, R {b['recall']:.3f}, F1 {b['f1']:.3f}",
             fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def markdown(res: dict) -> str:
    m = res["matrix"]
    head = "| Nhãn \\ Kết quả | DANGER | SAFE | UNKNOWN | Detector bỏ sót | Bị R/H loại | Tổng |\n|---|---|---|---|---|---|---|\n"
    body = ""
    for r, lab in zip(ROWS, ["Vi phạm", "An toàn", "Không có người (box thừa)"]):
        cells = [str(m[r][c]) if not (r == "no_person" and c == "detector_missed") else "—" for c in COLS]
        body += f"| {lab} | " + " | ".join(cells) + f" | {sum(m[r].values())} |\n"
    b = res["binary"]
    return (head + body + f"\nTP {b['tp']}, FN {b['fn']}, FP {b['fp']}: precision {b['precision']}, "
            f"recall {b['recall']}, F1 {b['f1']}. Người bị loại: R {res['removed_split']['R']}, "
            f"H {res['removed_split']['H']}.\n")


def main() -> None:
    res = compute()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confusion.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    (OUT / "confusion.md").write_text(markdown(res), encoding="utf-8")
    plot(res)
    print(markdown(res))
    print(f"Hình: {FIG}")


if __name__ == "__main__":
    main()
