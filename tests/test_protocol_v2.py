"""Protocol v2: track-side stripe convention, tunable M2 thresholds, danger_zone loader."""
import json

import numpy as np
import pytest

from railguard import boundaries
from railguard.boundaries import estimate_zone, get_m2_params, set_m2_params
from railguard.danger_zone import load, station_of
from railguard.line_eval import reference_l


def platform(h=1000, w=600, stripe=(200, 230)):
    """Grey platform on the left, yellow stripe, dark trench (track) on the right."""
    img = np.full((h, w, 3), 120, np.uint8)
    img[:, stripe[0] - 30:stripe[0]] = 40
    img[:, stripe[0]:stripe[1]] = (40, 210, 235)
    img[:, 450:] = 15
    return img


def _x_at(seg, y):
    (ax, ay), (bx, by) = seg.a, seg.b
    return ax + (bx - ax) * (y - ay) / (by - ay)


def test_track_side_edge_is_on_the_track_side_of_safe_side_edge():
    img = platform()
    safe = estimate_zone(img, method="hsv_canny_hough", stripe_convention="safe_side_edge")
    track = estimate_zone(img, method="hsv_canny_hough", stripe_convention="track_side_edge")
    assert safe.zone is not None and track.zone is not None
    xs, xt = _x_at(safe.zone.safety_line, 700), _x_at(track.zone.safety_line, 700)
    assert xt > xs + 10                      # track is on the right; stripe is ~30 px wide
    assert abs(xs - 200) < 8 and abs(xt - 230) < 8


def test_unknown_convention_rejected():
    with pytest.raises(ValueError):
        estimate_zone(platform(), method="hsv_canny_hough", stripe_convention="middle")


def test_reference_l_track_side():
    gt = {"L_safe": [[0, 0], [0, 1]], "L_track": [[5, 0], [5, 1]], "E": [[9, 0], [9, 1]]}
    assert reference_l(gt, "track_side_edge") == gt["L_track"]


def test_m2_params_set_and_restore():
    before = get_m2_params()
    assert before == boundaries.M2_PARAM_DEFAULTS
    prev = set_m2_params(canny_scale=1.4, hough_votes_div=12)
    try:
        assert get_m2_params()["canny_scale"] == 1.4 and prev == before
        with pytest.raises(ValueError):
            set_m2_params(unknown=1)
    finally:
        set_m2_params(**before)
    assert get_m2_params() == before


def test_station_of():
    assert station_of("Teatralnaya-2.MP4") == "Teatralnaya"
    assert station_of("Kievskaya.MP4") == "Kievskaya"


def test_loader_on_tiny_fixture(tmp_path):
    (tmp_path / "nhan").mkdir()
    (tmp_path / "nhan" / "split.json").write_text(json.dumps({"train": ["A"], "val": ["B"], "test": []}))
    cols = ("video,frame_index,file_name,split,train_side,boundary_type,reliable,"
            "L_x_top,L_y_top,L_x_bottom,L_y_bottom,E_x_top,E_y_top,E_x_bottom,E_y_bottom")
    rows = ["A-1.MP4,0,a.jpg,train,R,vang,1,300,300,250,1279,320,300,500,1279",
            "B.MP4,0,b.jpg,val,L,toi,0,400,300,450,1279,380,300,200,1279"]
    (tmp_path / "nhan" / "danger_zone_L_E_coordinates.csv").write_text("\n".join([cols] + rows))
    data = load(tmp_path)
    assert len(data) == 1 and data[0].station == "A" and data[0].track_side == "right"
    assert len(load(tmp_path, reliable_only=False)) == 2
    bad = rows[0].replace(",train,", ",val,")
    (tmp_path / "nhan" / "danger_zone_L_E_coordinates.csv").write_text("\n".join([cols, bad]))
    with pytest.raises(ValueError):
        load(tmp_path)
