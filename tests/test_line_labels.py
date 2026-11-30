"""Ground-truth L/E labels: ordering, interpolation, zone conversion, storage and the labeller API."""
import json
import math
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from railguard.line_labeler import Catalog, _make_handler
from railguard.line_labels import (
    LineLabels, distance_to_polyline, fit_segment, interpolate_polyline, load_labels,
    normalize_order, polyline_x_at_y, resample, save_labels)


def _doc(keyframes, size=(100, 200)):
    return {"version": 1, "sequence": "seq-a", "image_size": list(size), "keyframes": keyframes}


def test_normalize_order_runs_top_to_bottom_for_vertical_lines():
    assert normalize_order([(10, 150), (12, 10), (11, 80)]) == [(12, 10), (11, 80), (10, 150)]


def test_normalize_order_runs_left_to_right_for_horizontal_lines():
    assert normalize_order([(90, 5), (10, 6), (50, 5)]) == [(10, 6), (50, 5), (90, 5)]


def test_resample_keeps_endpoints_and_spacing():
    pts = resample([(0, 0), (0, 10), (0, 30)], 4)
    assert pts[0] == (0, 0) and pts[-1] == (0, 30)
    assert [p[1] for p in pts] == pytest.approx([0, 10, 20, 30])


def test_interpolate_polyline_with_different_point_counts():
    mid = interpolate_polyline([(0, 0), (0, 100)], [(10, 0), (10, 50), (10, 100)], 0.5)
    assert len(mid) == 3
    assert all(p[0] == pytest.approx(5) for p in mid)


def test_fit_segment_is_straight_tls_fit_over_extent():
    seg = fit_segment([(0, 0), (1, 50), (0, 100)])
    assert seg.a[1] < seg.b[1]
    assert seg.a[1] == pytest.approx(0, abs=1) and seg.b[1] == pytest.approx(100, abs=1)
    assert abs(seg.a[0] - seg.b[0]) < 1


def test_polyline_queries():
    line = [(0, 0), (10, 100)]
    assert polyline_x_at_y(line, 50) == pytest.approx(5)
    assert math.isnan(polyline_x_at_y(line, 150))
    assert distance_to_polyline((0, 50), [(10, 0), (10, 100)]) == pytest.approx(10)
    assert distance_to_polyline((10, 130), [(10, 0), (10, 100)]) == pytest.approx(30)


def test_lines_at_interpolates_each_line_between_its_own_keyframes():
    labels = LineLabels.from_dict(_doc([
        {"frame": 0, "L_safe": [[20, 0], [20, 199]], "E": [[60, 0], [60, 199]]},
        {"frame": 10, "L_safe": [[30, 0], [30, 199]]},           # E missing here
        {"frame": 20, "L_safe": [[40, 0], [40, 199]], "E": [[80, 0], [80, 199]]},
    ]))
    at5 = labels.lines_at(5)
    assert at5["L_safe"][0][0] == pytest.approx(25)
    assert at5["E"][0][0] == pytest.approx(65)        # interpolated between frames 0 and 20
    assert "L_track" not in at5
    assert labels.lines_at(-3)["L_safe"][0][0] == pytest.approx(20)   # clamp to nearest
    assert labels.lines_at(99)["E"][0][0] == pytest.approx(80)


def test_zone_at_builds_valid_pipeline_zone():
    labels = LineLabels.from_dict(_doc([
        {"frame": 0, "L_safe": [[20, 0], [21, 100], [20, 199]], "L_track": [[25, 0], [25, 199]],
         "E": [[60, 0], [60, 199]]}]))
    zone = labels.zone_at(0)
    assert zone is not None
    assert zone.platform_edge.midpoint[0] == pytest.approx(60)
    assert labels.zone_at(0, safety_line="L_track").safety_line.midpoint[0] == pytest.approx(25)
    assert LineLabels.from_dict(_doc([{"frame": 0, "L_safe": [[1, 1], [2, 50]]}])).zone_at(0) is None


@pytest.mark.parametrize("bad", [
    {"frame": 0, "L_safe": [[1, 1]]},                    # single point
    {"frame": 0, "E": [[1, 1], [500, 1]]},               # outside the image
    {"frame": -1},
    {"frame": "3"},
])
def test_invalid_keyframes_are_rejected(bad):
    with pytest.raises(ValueError):
        LineLabels.from_dict(_doc([bad]))


def test_duplicate_keyframes_are_rejected():
    with pytest.raises(ValueError):
        LineLabels.from_dict(_doc([{"frame": 1}, {"frame": 1}]))


def test_save_and_load_roundtrip(tmp_path):
    labels = LineLabels.from_dict(_doc([
        {"frame": 7, "E": [[60, 199], [60, 0]], "uncertain": ["E", "bogus"], "note": "crowd"}]))
    path = save_labels(labels, tmp_path / "x" / "seq-a.json")
    back = load_labels(path)
    kf = back.keyframe(7)
    assert kf.lines["E"] == [(60, 0), (60, 199)]     # stored in canonical order
    assert kf.uncertain == ["E"] and kf.note == "crowd"
    assert not list(path.parent.glob("*.tmp"))


# ----------------------------------------------------------------------------- server

@pytest.fixture()
def labeller(tmp_path):
    seq_dir = tmp_path / "images" / "seq-a"
    seq_dir.mkdir(parents=True)
    for frame in (0, 15, 30):
        cv2.imwrite(str(seq_dir / f"{frame:05d}.png"), np.zeros((200, 100, 3), np.uint8))
    (tmp_path / "images" / "not-images").mkdir()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sequence,frame,x1,beyond_safety_line\n"
        "seq-a,15,1,True\nseq-a,15,2,False\nseq-a,30,3,False\n"
        "seq-a,45,4,True\n"          # annotated but no image: dropped
        "seq-b,0,5,True\n", encoding="utf-8")
    catalog = Catalog(tmp_path / "images", tmp_path / "labels", manifest)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(catalog))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", tmp_path / "labels"
    server.shutdown()
    server.server_close()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return r.status, r.headers.get("Content-Type"), r.read()


def _post(url, data):
    req = urllib.request.Request(url, json.dumps(data).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_server_lists_only_image_sequences_and_serves_page(labeller):
    base, _ = labeller
    _, _, body = _get(base + "/api/sequences")
    seqs = json.loads(body)["sequences"]
    assert [s["name"] for s in seqs] == ["seq-a"]
    assert seqs[0]["frames"] == [0, 15, 30]
    assert seqs[0]["eval_frames"] == [15, 30]
    assert set(seqs[0]) == {"name", "frames", "keyframes", "eval_frames"}   # no labels leak
    status, ctype, page = _get(base + "/")
    assert status == 200 and "text/html" in ctype and b"L_safe" in page
    status, ctype, _ = _get(base + "/api/image/seq-a/15")
    assert status == 200 and ctype == "image/png"


def test_server_empty_labels_then_save_and_reload(labeller):
    base, labels_dir = labeller
    _, _, body = _get(base + "/api/labels/seq-a")
    doc = json.loads(body)
    assert doc["image_size"] == [100, 200] and doc["keyframes"] == []
    saved = _post(base + "/api/labels/seq-a", {
        "annotator": "A", "keyframes": [{"frame": 15, "L_safe": [[10, 5], [12, 190]],
                                         "L_track": [], "E": [[50, 0], [55, 199]]}]})
    assert saved["keyframes"] == 1
    first = load_labels(labels_dir / "seq-a.json")
    assert first.annotator == "A" and first.keyframe(15).updated
    stamp = first.keyframe(15).updated
    # resaving identical content keeps the timestamp
    _post(base + "/api/labels/seq-a", json.loads(_get(base + "/api/labels/seq-a")[2]))
    assert load_labels(labels_dir / "seq-a.json").keyframe(15).updated == stamp


def test_server_saves_reviewed_frames(labeller):
    base, labels_dir = labeller
    _post(base + "/api/labels/seq-a", {
        "reviewed": [30, 15, 30],
        "keyframes": [{"frame": 15, "L_safe": [[10, 5], [12, 190]], "E": [[50, 0], [55, 199]]}]})
    labels = load_labels(labels_dir / "seq-a.json")
    assert labels.reviewed == [30]          # deduplicated; keyframe 15 needs no review mark
    assert labels.is_checked(15) and labels.is_checked(30) and not labels.is_checked(0)


@pytest.mark.parametrize("path,payload", [
    ("/api/labels/seq-a", {"keyframes": [{"frame": 16, "E": [[1, 1], [2, 50]]}]}),  # no such image
    ("/api/labels/seq-a", {"keyframes": [{"frame": 15, "E": [[1, 1]]}]}),
    ("/api/labels/seq-a", {"keyframes": [], "reviewed": [16]}),
    ("/api/labels/seq-a", {"keyframes": [], "reviewed": ["15"]}),
])
def test_server_rejects_invalid_saves(labeller, path, payload):
    base, labels_dir = labeller
    with pytest.raises(urllib.error.HTTPError) as err:
        _post(base + path, payload)
    assert err.value.code == 400
    assert not (labels_dir / "seq-a.json").exists()


@pytest.mark.parametrize("path", ["/api/labels/..%2F..%2Fetc", "/api/image/seq-a/99",
                                  "/api/image/other/0", "/api/labels/not-images"])
def test_server_rejects_unknown_paths(labeller, path):
    base, _ = labeller
    with pytest.raises(urllib.error.HTTPError) as err:
        _get(base + path)
    assert err.value.code == 404
