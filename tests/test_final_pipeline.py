"""Final single-image pipeline and the demo server (no YOLO: detectors are stubbed)."""
import base64
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from railguard import demo_app
from railguard.detection import Person
from railguard.final_pipeline import (BASELINE, FINAL, FinalPipeline, ZoneEstimate, person_box_mask,
                                      render, run_on_detections, to_dict, with_overrides)
from railguard.geometry import HazardZone, Segment
from railguard.single_image import half_zone


def zone():  # L at x=100, E at x=300, track on the right
    return HazardZone(Segment((100.0, 0.0), (100.0, 999.0)), Segment((300.0, 0.0), (300.0, 999.0)))


IMG = np.full((1000, 600, 3), 120, np.uint8)
SAFE = Person((20.0, 400.0, 60.0, 600.0), 0.9)        # foot x=40, platform side of L
DANGER = Person((130.0, 400.0, 170.0, 600.0), 0.9)    # foot x=150, between L and E
MIRROR = Person((400.0, 400.0, 440.0, 600.0), 0.8)    # foot x=420, 120 px beyond E


def test_r_drops_mirror_with_m2_zone():
    est = ZoneEstimate(zone(), "m2", "ok", zone(), None)
    res = run_on_detections(IMG, [SAFE, DANGER, MIRROR], "right", FINAL, est)
    assert res.reflections == [MIRROR]
    assert [d.status for d in res.decisions] == ["SAFE", "DANGER"]
    assert res.frame.status == "DANGER"
    base = run_on_detections(IMG, [SAFE, DANGER, MIRROR], "right", BASELINE, est)
    assert base.reflections == [] and base.frame.danger == 2


def test_h_used_in_fallback_frames():
    hz = half_zone(Segment((100.0, 0.0), (100.0, 999.0)), 600, 1000, "right")
    est = ZoneEstimate(hz, "l_only_fallback", "abstain", None, hz)
    # beyond L by 320 > 0.507*200 + 0.5*40 = 121 -> dropped by H
    res = run_on_detections(IMG, [SAFE, DANGER, MIRROR], "right", FINAL, est)
    assert res.reflections == [MIRROR] and res.frame.danger == 1
    no_h = run_on_detections(IMG, [SAFE, DANGER, MIRROR], "right",
                             FINAL.__class__(**{**FINAL.__dict__, "H": False}), est)
    assert no_h.reflections == [] and no_h.frame.danger == 2
    d = to_dict(res)
    assert d["zone_source"] == "l_only_fallback" and len(d["reflections"]) == 1
    assert render(IMG, res).shape == IMG.shape


def test_no_zone_is_unknown_not_safe():
    est = ZoneEstimate(None, "none", "abstain", None, None)
    res = run_on_detections(IMG, [SAFE, DANGER], "right", FINAL, est)
    assert res.frame.status == "UNKNOWN"


def test_person_box_mask_rounding_matches_ablation():
    m = person_box_mask([(1.6, 2.6, 4.4, 5.6)], (10, 10))
    assert m[2:6, 1:4].all() and m.sum() == 12
    assert person_box_mask([], (10, 10)) is None


class FakeDetector:
    def predict(self, image):
        return [SAFE, DANGER, MIRROR]


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setattr(demo_app, "SAMPLE_DIR", tmp_path)
    monkeypatch.setattr(demo_app, "SAMPLES", [])
    demo = demo_app.Demo()
    monkeypatch.setattr(demo.pipe, "detector", lambda cfg: FakeDetector())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), demo_app.make_handler(demo))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, payload):
    req = urllib.request.Request(url + "/api/analyze", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def test_demo_server_end_to_end(server):
    assert b"RailGuard" in urllib.request.urlopen(server + "/").read()
    assert b"RailGuard" in urllib.request.urlopen(server + "/?sample=1").read()
    assert json.load(urllib.request.urlopen(server + "/api/samples")) == []
    _, png = cv2.imencode(".png", IMG)
    data = "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()
    out = post(server, {"image": data, "track_side": "right", "configs": ["final", "baseline"]})
    assert [r["config"] for r in out["results"]] == ["final", "baseline"]
    assert all(r["overlay"].startswith("data:image/jpeg;base64,") for r in out["results"])
    with pytest.raises(urllib.error.HTTPError) as err:
        post(server, {"image": "not-an-image", "track_side": "right"})
    assert err.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as err:
        post(server, {"image": data, "track_side": "up"})
    assert err.value.code == 400


def test_pipeline_loads_each_detector_once(monkeypatch):
    made = []

    class Stub:
        def __init__(self, *a, **k):
            made.append(a)

        def predict(self, image):
            return []
    monkeypatch.setattr("railguard.final_pipeline.YOLODetector", Stub)
    pipe = FinalPipeline()
    pipe.detector(FINAL), pipe.detector(FINAL), pipe.detector(BASELINE)
    # FINAL and BASELINE share YOLO11m with the same settings, so it is loaded once
    assert len(made) == 1 and made[0][1] == "yolo11m.pt"
    pipe.detector(with_overrides(FINAL, weights="yolo11n.pt"))
    assert len(made) == 2 and made[1][1] == "yolo11n.pt"
