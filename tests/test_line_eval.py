"""M2 geometric evaluation against hand-labelled L/E: metrics with known answers."""
import json
import math

import cv2
import numpy as np
import pandas as pd
import pytest

from railguard.geometry import HazardZone, Segment
from railguard.line_eval import (
    crowd_bin, evaluate_frame, evaluate_lines, label_agreement, line_errors, summarize,
    track_normal, zone_iou)
from railguard.line_labels import LineLabels, save_labels

# Vertical platform: L at x=100, stripe to x=130, E at x=300; track is to the right.
GT = {"L_safe": [(100, 0), (100, 1000)], "L_track": [(130, 0), (130, 1000)],
      "E": [(300, 0), (300, 1000)]}


def zone(lx, ex, y0=0, y1=1000):
    return HazardZone(Segment((lx, y0), (lx, y1)), Segment((ex, y0), (ex, y1)))


def test_perfect_prediction_scores_zero_error_and_full_iou():
    m = evaluate_frame(zone(100, 300), GT)
    assert m["L_mean_px"] == pytest.approx(0) and m["E_max_px"] == pytest.approx(0)
    assert m["L_angle_deg"] == pytest.approx(0) and m["zone_iou"] == pytest.approx(1)


def test_bias_sign_is_positive_towards_the_track():
    m = evaluate_frame(zone(110, 290), GT)
    assert m["L_bias_px"] == pytest.approx(10)       # L moved towards the track
    assert m["E_bias_px"] == pytest.approx(-10)      # E moved towards the platform
    assert m["L_mean_px"] == pytest.approx(10)
    assert m["zone_iou"] == pytest.approx(180 / 200)


def test_bias_sign_follows_geometry_not_image_axes():
    mirrored = {"L_safe": [(300, 0), (300, 1000)], "E": [(100, 0), (100, 1000)]}
    m = evaluate_frame(HazardZone(Segment((290, 0), (290, 1000)), Segment((100, 0), (100, 1000))),
                       mirrored)
    assert m["L_bias_px"] == pytest.approx(10)       # track is now on the left


def test_tilted_prediction_has_max_error_at_one_end_and_angle():
    pred = HazardZone(Segment((100, 0), (150, 1000)), Segment((300, 0), (300, 1000)))
    m = evaluate_frame(pred, GT)
    assert m["L_max_px"] == pytest.approx(50 / math.hypot(1, 0.05), rel=1e-3)
    assert m["L_mean_px"] == pytest.approx(m["L_max_px"] / 2, rel=0.05)
    assert m["L_angle_deg"] == pytest.approx(math.degrees(math.atan(0.05)), rel=1e-3)


def test_line_errors_use_the_infinite_predicted_line():
    short = Segment((100, 400), (100, 600))            # only covers the middle
    errs = line_errors(short, GT["L_safe"], track_normal(GT["L_safe"], GT["L_safe"], GT["E"]))
    assert errs["max_px"] == pytest.approx(0)


def test_zone_iou_disjoint_and_abstain():
    assert zone_iou(zone(400, 500), GT["L_safe"], GT["E"]) == pytest.approx(0)
    m = evaluate_frame(None, GT)
    assert not m["has_zone"] and m["zone_iou"] == 0 and math.isnan(m["L_max_px"])


def test_stripe_center_convention_compares_with_the_stripe_middle():
    m = evaluate_frame(zone(115, 300), GT, convention="stripe_center")
    assert m["L_mean_px"] == pytest.approx(0)
    with pytest.raises(ValueError):
        evaluate_frame(zone(115, 300), {"L_safe": GT["L_safe"], "E": GT["E"]}, "stripe_center")


def test_summary_counts_abstentions_as_failures():
    rows = [evaluate_frame(zone(100, 300), GT), evaluate_frame(zone(120, 300), GT),
            evaluate_frame(None, GT), evaluate_frame(zone(160, 300), GT)]
    s = summarize(pd.DataFrame(rows))
    assert s["frames"] == 4 and s["abstain_rate"] == 0.25
    assert s["success@10px"] == 0.25 and s["success@25px"] == 0.5 and s["success@50px"] == 0.5
    assert s["L_mean_px_median"] == pytest.approx(20)


def test_crowd_bins():
    assert [crowd_bin(n) for n in (0, 2, 3, 5, 6, 40)] == ["0-2", "0-2", "3-5", "3-5", "6+", "6+"]


# ----------------------------------------------------------------------------- end to end

@pytest.fixture()
def dataset(tmp_path):
    rows = []
    for frame, people in ((0, 1), (15, 4), (30, 7)):
        img = tmp_path / f"{frame:05d}.png"
        cv2.imwrite(str(img), np.zeros((1000, 400, 3), np.uint8))
        for k in range(people):
            rows.append({"sequence": "seq", "frame": frame, "split": "val", "image": str(img),
                         "object_present": True, "label": "adult", "calibration_only": False,
                         "beyond_safety_line": "SHOULD_NOT_BE_READ"})
    manifest = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    labels = LineLabels.from_dict({"sequence": "seq", "image_size": [400, 1000], "reviewed": [15],
                                   "keyframes": [{"frame": 0, **{k: [list(p) for p in v] for k, v in GT.items()}}]})
    save_labels(labels, tmp_path / "labels" / "seq.json")
    return manifest, tmp_path


def test_evaluate_lines_scores_only_checked_frames(dataset):
    manifest, root = dataset
    preds = {0: zone(100, 300), 15: zone(105, 300), 30: None}
    res = evaluate_lines(manifest, root / "labels", root / "out", splits=["val"],
                         predictor=lambda job: preds[job.frame], predictor_name="fake", log=lambda *_: None)
    assert res["frames_scored"] == 2 and res["skipped"]["unchecked"] == 1
    frames = pd.read_csv(root / "out" / "frames.csv")
    assert list(frames["frame"]) == [0, 15]
    assert list(frames["crowd"]) == ["0-2", "3-5"]
    assert list(frames["gt_source"]) == ["keyframe", "interpolated"]
    summary = json.loads((root / "out" / "summary.json").read_text(encoding="utf-8"))
    overall = next(r for r in summary["summary"] if r["crowd"] == "all")
    assert overall["success@10px"] == 1.0
    assert (root / "out" / "summary.md").read_text(encoding="utf-8").startswith("| method")


def test_evaluate_lines_include_unchecked_and_render(dataset):
    manifest, root = dataset
    res = evaluate_lines(manifest, root / "labels", root / "out2", splits=["val"],
                         predictor=lambda job: None if job.frame == 30 else zone(100, 300),
                         include_unchecked=True, render=2, log=lambda *_: None)
    assert res["frames_scored"] == 3
    overall = next(r for r in res["summary"] if r["crowd"] == "all")
    assert overall["abstain_rate"] == pytest.approx(1 / 3, abs=1e-3)
    names = sorted(p.name for p in (root / "out2" / "renders").glob("*.jpg"))
    assert len(names) == 3                                   # 2 worst with a zone + 1 abstention
    assert sum("_abstain_" in n for n in names) == 1


def test_label_agreement(tmp_path):
    a = LineLabels.from_dict({"sequence": "seq", "image_size": [400, 1000],
                              "keyframes": [{"frame": 0, "L_safe": [[100, 0], [100, 999]], "E": [[300, 0], [300, 999]]},
                                            {"frame": 100, "L_safe": [[120, 0], [120, 999]], "E": [[300, 0], [300, 999]]}]})
    b = LineLabels.from_dict({"sequence": "seq", "image_size": [400, 1000],
                              "keyframes": [{"frame": 50, "L_safe": [[112, 0], [112, 999]], "E": [[301, 0], [301, 999]]}]})
    save_labels(a, tmp_path / "a" / "seq.json")
    save_labels(b, tmp_path / "b" / "seq.json")
    s = label_agreement(tmp_path / "a", tmp_path / "b", tmp_path / "out")
    assert s["L_safe"]["mean_px"] == pytest.approx(2)     # pass A interpolates to x=110 at frame 50
    assert s["E"]["mean_px"] == pytest.approx(1)
    assert (tmp_path / "out" / "agreement.csv").exists()
