"""danger_zone (Roboflow "Metro Detection", Moscow Metro): L/E line labels for M2 selection.

Original labels are danger-zone polygons only; ``nhan/danger_zone_L_E_coordinates.csv`` holds L
(platform-side long edge) and E (train-side long edge) fitted to each polygon with RANSAC, as
``x = a·y + b`` in 720×1280 pixels. Rows with ``reliable == 0`` (crowd hides the polygon) are
not used for scoring. Splits are by station (``nhan/split.json``); the two videos of one station
always stay in the same split.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .geometry import HazardZone, Segment

ROOT = Path("data/danger_zone")


@dataclass(frozen=True)
class DZImage:
    file: Path
    video: str
    station: str
    frame_index: int
    split: str
    track_side: str          # side of the image where the train/track is
    boundary_type: str
    reliable: bool
    zone: HazardZone         # L = platform-side edge of the polygon, E = train-side edge


def station_of(video: str) -> str:
    """'Teatralnaya-2.MP4' -> 'Teatralnaya'."""
    return re.sub(r"-\d+$", "", Path(video).stem)


def load(root: str | Path = ROOT, reliable_only: bool = True) -> list[DZImage]:
    root = Path(root)
    split_of = {st: sp for sp, sts in json.loads((root / "nhan" / "split.json").read_text("utf-8")).items()
                for st in sts}
    out = []
    with (root / "nhan" / "danger_zone_L_E_coordinates.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            st = station_of(r["video"])
            if split_of.get(st) != r["split"]:
                raise ValueError(f"split mismatch for {r['file_name']}: {r['split']} vs {split_of.get(st)}")
            reliable = r["reliable"] == "1"
            if reliable_only and not reliable:
                continue
            seg = lambda k: Segment((float(r[f"{k}_x_top"]), float(r[f"{k}_y_top"])),
                                    (float(r[f"{k}_x_bottom"]), float(r[f"{k}_y_bottom"])))
            if r["train_side"] not in ("L", "R"):
                raise ValueError(f"train_side must be L or R: {r['file_name']}")
            out.append(DZImage(root / "data" / "train" / r["file_name"], r["video"], st,
                               int(r["frame_index"]), r["split"],
                               "right" if r["train_side"] == "R" else "left",
                               r["boundary_type"], reliable, HazardZone(seg("L"), seg("E"))))
    return out
