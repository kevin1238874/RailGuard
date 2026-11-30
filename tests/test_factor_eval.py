"""2×2 factorial study: cells, consistency with evaluate_manifest, and paired bootstrap."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from railguard.detection import Person
from railguard.factor_eval import f1_from, frame_counts, paired_bootstrap, run_factorial
from railguard.line_labels import LineLabels, save_labels

FRAMES = list(range(0, 105, 15))          # 7 annotated frames
UNSAFE_BOX = (180.0, 500.0, 220.0, 700.0)  # foot (200, 700): between L (x=100) and E (x=300)
SAFE_BOX = (30.0, 500.0, 70.0, 700.0)      # foot (50, 700): platform side of L


@pytest.fixture()
def dataset(tmp_path):
    rows = []
    for frame in FRAMES:
        img = tmp_path / "img" / f"{frame:05d}.png"
        img.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(img), np.full((1000, 400, 3), 40, np.uint8))   # featureless: M2 abstains
        for oid, box, unsafe in (("1", UNSAFE_BOX, True), ("2", SAFE_BOX, False)):
            rows.append({"sequence": "seq", "station": "s", "frame": frame, "image": str(img),
                         "object_present": True, "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3],
                         "label": "adult", "object_id": oid, "occlusion": 0.0,
                         "beyond_safety_line": unsafe, "split": "val", "calibration_only": False})
    manifest = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    save_labels(LineLabels.from_dict({
        "sequence": "seq", "image_size": [400, 1000], "reviewed": FRAMES[1:],
        "keyframes": [{"frame": 0, "L_safe": [[100, 0], [100, 999]], "E": [[300, 0], [300, 999]]}]}),
        tmp_path / "labels" / "seq.json")
    return manifest, tmp_path


class _FakeYolo:
    """Finds the unsafe person (shifted box) and misses the safe one."""
    calls = 0

    def predict(self, image):
        _FakeYolo.calls += 1
        x1, y1, x2, y2 = UNSAFE_BOX
        return [Person((x1 + 2, y1 + 2, x2 + 2, y2 + 2))]


def test_factorial_cells_and_deltas(dataset):
    manifest, root = dataset
    _FakeYolo.calls = 0
    report = run_factorial(manifest, root / "labels", root / "out", splits=["val"], jobs=1,
                           detector_factory=_FakeYolo, resamples=200, log=lambda *_: None)
    val = report["splits"]["val"]
    assert val["frames"] == len(FRAMES)
    cells = val["cells"]
    assert cells["gt_manual"]["f1"] == pytest.approx(1.0)
    assert cells["gt_manual"]["tp"] == len(FRAMES) and cells["gt_manual"]["fp"] == 0
    assert cells["yolo_manual"]["f1"] == pytest.approx(1.0)
    # M2 abstains on a featureless image: every unsafe person becomes FN
    assert cells["gt_auto"]["f1"] == 0 and cells["gt_auto"]["no_zone_frames"] == len(FRAMES)
    deltas = {d["comparison"]: d for d in val["deltas"]}
    assert deltas["M2 cost, GT boxes"]["delta_f1"] == pytest.approx(1.0)
    assert deltas["Detector cost, hand-labelled lines"]["delta_f1"] == pytest.approx(0.0)
    assert _FakeYolo.calls == len(FRAMES)            # detections cached across both YOLO cells
    md = (root / "out" / "factorial.md").read_text(encoding="utf-8")
    assert "Box GT" in md and "vạch gán tay" in md
    assert json.loads((root / "out" / "factorial.json").read_text(encoding="utf-8"))["splits"]


def test_factorial_needs_checked_labels(dataset):
    manifest, root = dataset
    with pytest.raises(ValueError):
        run_factorial(manifest, root / "missing", root / "out", splits=["val"], jobs=1,
                      detector_factory=_FakeYolo, log=lambda *_: None)


def test_frame_counts_follow_evaluate_rules():
    preds = pd.DataFrame({
        "sequence": ["s"] * 6, "frame": [0, 0, 0, 0, 15, 15],
        "truth": [1, 1, 0, 0, 1, 0],
        "prediction": ["1", "unknown", "1", "0", "missed_detection", "unknown_zone"]})
    c = frame_counts(preds)
    assert c.loc[("s", 0)].tolist() == [1, 1, 1]     # tp, fp, fn
    assert c.loc[("s", 15)].tolist() == [0, 0, 1]


def test_paired_bootstrap_identical_and_shifted():
    idx = pd.MultiIndex.from_tuples([("s", f) for f in range(40)], names=["sequence", "frame"])
    a = pd.DataFrame({"tp": 2, "fp": 0, "fn": 0}, index=idx)
    b = pd.DataFrame({"tp": 1, "fp": 0, "fn": 1}, index=idx)
    point, lo, hi = paired_bootstrap(a, a, resamples=100)
    assert point == 0 and lo == 0 and hi == 0
    point, lo, hi = paired_bootstrap(a, b, resamples=100)
    assert point == pytest.approx(1 - f1_from(40, 0, 40))
    assert lo == pytest.approx(point) and hi == pytest.approx(point)   # constant per frame
