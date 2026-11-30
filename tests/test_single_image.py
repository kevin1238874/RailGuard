"""Single-image add-ons: L-only fallback, half zone, reflection filter, person masking, selection."""
import numpy as np
import pandas as pd
import pytest

from railguard.ablation import config_name, select_on_val
from railguard.boundaries import estimate_zone
from railguard.detection import Person
from railguard.geometry import HazardZone, Segment
from railguard.single_image import (boxes_mask, drop_reflections, estimate_safety_line, half_zone,
                                    track_side_for)


def platform(h=1000, w=600, stripe=(200, 230)):
    """Grey platform, dark band left of a yellow stripe, dark trench on the right."""
    img = np.full((h, w, 3), 120, np.uint8)
    img[:, stripe[0] - 30:stripe[0]] = 40                 # dark contrast band (platform side)
    img[:, stripe[0]:stripe[1]] = (40, 210, 235)          # yellow (BGR)
    img[:, 450:] = 15                                     # trench
    return img


def test_track_side_from_camera_name():
    assert track_side_for("red-04-01-front-left") == "right"
    assert track_side_for("x-front-right") == "left"
    with pytest.raises(ValueError):
        track_side_for("red-04-01")


def test_l_only_detector_finds_platform_side_edge():
    L = estimate_safety_line(platform(), "right")
    assert L is not None
    assert abs((L.a[0] + L.b[0]) / 2 - 200) < 4            # left (platform-side) edge, not 230


def test_l_only_detector_respects_track_side():
    L = estimate_safety_line(platform(), "left")            # mirrored meaning: edge at x=230
    assert L is not None and abs((L.a[0] + L.b[0]) / 2 - 230) < 4


def test_l_only_detector_returns_none_without_paint():
    assert estimate_safety_line(np.full((1000, 600, 3), 120, np.uint8), "right") is None


def test_half_zone_judges_beyond_l():
    zone = half_zone(Segment((200, 100), (200, 900)), 600, 1000, "right")
    assert zone is not None
    assert zone.assess_point((300, 800), (1000, 600)).status == "DANGER"
    assert zone.assess_point((100, 800), (1000, 600)).status == "SAFE"


def test_drop_reflections_only_far_beyond_e():
    zone = HazardZone(Segment((200, 0), (200, 999)), Segment((400, 0), (400, 999)))
    near = Person((380.0, 500.0, 420.0, 700.0))     # foot x=400: on the edge -> kept
    edge = Person((395.0, 500.0, 435.0, 700.0))     # foot 15 px beyond E, width 40 -> kept
    mirror = Person((480.0, 500.0, 520.0, 700.0))   # foot 100 px beyond E -> dropped
    kept = drop_reflections([near, edge, mirror], zone, 0.5)
    assert kept == [near, edge]
    assert drop_reflections([mirror], None) == [mirror]


def test_boxes_mask():
    m = boxes_mask([Person((1.0, 2.0, 4.0, 5.0))], (10, 10))
    assert m.sum() == 9 and m[2:5, 1:4].all()


def test_person_mask_is_validated_and_accepted():
    img = platform()
    with pytest.raises(ValueError):
        estimate_zone(img, method="hsv_canny_hough", person_mask=np.zeros((5, 5), np.uint8))
    estimate_zone(img, method="hsv_canny_hough", person_mask=np.zeros(img.shape[:2], np.uint8))


def test_selection_rule_uses_val_only():
    dets = ("yolo11n.pt", "yolo11s.pt")
    rows = []
    def add(split, cfg, f1):
        rows.append({"split": split, "config": config_name(cfg), "f1": f1})
    for split, bonus in (("val", 0.0), ("test", 0.5)):
        add(split, {"boxes": "yolo11n.pt", "lines": "manual", "R": 0, "F": 0, "P": 0}, 0.90)
        add(split, {"boxes": "yolo11s.pt", "lines": "manual", "R": 0, "F": 0, "P": 0}, 0.90 + bonus)  # tie on val
        base = {"boxes": "yolo11n.pt", "lines": "auto", "R": 0, "F": 0, "P": 0}
        add(split, base, 0.70)
        add(split, {**base, "R": 1}, 0.70)            # tie -> kept
        add(split, {**base, "R": 1, "F": 1}, 0.75)    # better -> kept
        add(split, {**base, "R": 1, "F": 1, "P": 1}, 0.74 + bonus)  # worse on val -> dropped
    sel = select_on_val(pd.DataFrame(rows), dets)
    assert sel["steps"][0]["chosen"] == "yolo11n"     # tie on val goes to the smaller model
    assert sel["final"] == "yolo11n+auto+R+F"


def test_l_only_reflection_filter_uses_height_prior():
    from railguard.single_image import drop_reflections_l_only
    # L vertical at x=100, track on the right (border E at x=599)
    zone = half_zone(Segment((100.0, 0.0), (100.0, 999.0)), 600, 1000, "right")
    near = Person((90.0, 400.0, 130.0, 600.0))      # foot 10 px beyond L: kept
    mirror = Person((300.0, 400.0, 340.0, 600.0))   # 220 px > 0.5*200 + 0.5*40 = 120: dropped
    tall = Person((180.0, 0.0, 220.0, 600.0))       # 100 px < 0.5*600 + 20: kept
    kept = drop_reflections_l_only([near, mirror, tall], zone, kappa=0.5)
    assert kept == [near, tall]
    assert drop_reflections_l_only([mirror], None, kappa=0.5) == [mirror]
    with pytest.raises(ValueError):
        drop_reflections_l_only([mirror], zone, kappa=0.0)


def test_selection_appends_h_after_p():
    rows = []
    for split in ("val", "test"):
        base = {"boxes": "yolo11n.pt", "lines": "auto", "R": 1, "F": 1, "P": 1}
        rows += [{"split": split, "config": config_name({"boxes": "yolo11n.pt", "lines": "manual"}), "f1": 0.9},
                 {"split": split, "config": config_name({**base, "R": 0, "F": 0, "P": 0}), "f1": 0.7},
                 {"split": split, "config": config_name({**base, "F": 0, "P": 0}), "f1": 0.7},
                 {"split": split, "config": config_name({**base, "P": 0}), "f1": 0.7},
                 {"split": split, "config": config_name(base), "f1": 0.7},
                 {"split": split, "config": config_name({**base, "H": 1}), "f1": 0.7}]
    sel = select_on_val(pd.DataFrame(rows), ("yolo11n.pt",))
    assert sel["final"] == "yolo11n+auto+R+F+P+H"
