"""RailGuard demo: upload one platform image, get SAFE / DANGER per person.

    railguard demo                 # http://127.0.0.1:8502/
    railguard demo --check         # rerun the demo pipeline on every val/test frame and compare
                                   # with the reported ablation predictions, frame by frame

The page runs the proposed system (YOLO11m + M2 thresholds selected on danger_zone + R + F + P + H,
docs/BAO_CAO.md section 4) and, side by side, either the baseline (same YOLO11m and M2, no P/F/R/H)
or the same system with hand-set M2 thresholds.
"""
from __future__ import annotations

import base64
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import cv2
import numpy as np
import pandas as pd

from .final_pipeline import BASELINE, CONFIGS, FINAL, FINAL_V1, FinalPipeline, render, to_dict
from .raileye import PERSON_LABELS
from .single_image import track_side_for

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent / "studio" / "demo.html"
SAMPLE_DIR = ROOT / "outputs" / "demo_final"
MANIFEST = ROOT / "data" / "processed" / "splits.csv"
FELS, STOCKERAU = "red-04-01-front-left", "red-00-00-front-left"
# (file name, sequence, frame, what it shows)
SAMPLES = [
    ("1_fels_00450.png", FELS, 450, "Chạy đúng: dò được L và E, một người vượt vạch"),
    ("2_fels_02400.png", FELS, 2400, "R: bóng phản chiếu nằm bên kia E bị loại"),
    ("3_fels_03540.png", FELS, 3540, "Đông người che mép: bộ dò vạch bỏ cuộc, F phán theo L, H loại bóng phản chiếu"),
    ("4_fels_04065.png", FELS, 4065, "So với ngưỡng chỉnh tay: hệ thống đề xuất dò được E nên R loại bóng; ngưỡng chỉnh tay phải dùng F, H bỏ sót bóng"),
    ("5_fels_03825.png", FELS, 3825, "Lỗi chính (báo cáo, mục 7.1): E dò sai, R loại nhầm người thật"),
    ("6_fels_03795.png", FELS, 3795, "Ngược lại: ngưỡng chỉnh tay loại nhầm người quỳ ở mép, hệ thống đề xuất dùng F bắt được 2/5"),
    ("7_fels_03510.png", FELS, 3510, "Thất bại: 6 người che kín mép, không dò được vạch → UNKNOWN (không báo SAFE)"),
    ("8_stockerau_00375.png", STOCKERAU, 375, "Ga khác (Stockerau)"),
]


def _ground_truth() -> dict[tuple[str, int], dict]:
    if not MANIFEST.exists():
        return {}
    df = pd.read_csv(MANIFEST, dtype={"object_id": str})
    df = df[df["object_present"].astype(bool) & df["label"].astype(str).str.lower().isin(PERSON_LABELS)]
    out = {}
    for (seq, frame), rows in df.groupby(["sequence", "frame"]):
        v = rows["beyond_safety_line"].astype(str).str.lower().isin({"true", "1"})
        out[(seq, int(frame))] = {"people": int(len(rows)), "violations": int(v.sum()),
                                  "boxes": [[float(r.x1), float(r.y1), float(r.x2), float(r.y2), bool(b)]
                                            for r, b in zip(rows.itertuples(), v)]}
    return out


def prepare_samples() -> list[dict]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    gt = _ground_truth()
    out = []
    for name, seq, frame, note in SAMPLES:
        src = ROOT / "data" / seq / f"{frame:05d}.png"
        dst = SAMPLE_DIR / name
        if not dst.exists():
            if not src.exists():
                continue
            dst.write_bytes(src.read_bytes())
        g = gt.get((seq, frame))
        out.append({"name": name, "note": note, "sequence": seq, "frame": frame,
                    "track_side": track_side_for(seq),
                    "gt": None if g is None else {"people": g["people"], "violations": g["violations"]}})
    return out


def _decode(data: str) -> np.ndarray:
    if "," in data[:100]:
        data = data.split(",", 1)[1]
    try:
        arr = np.frombuffer(base64.b64decode(data), np.uint8)
    except (ValueError, TypeError):
        raise ValueError("Không đọc được ảnh") from None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if img is None:
        raise ValueError("Không đọc được ảnh")
    return img


def _encode(img: np.ndarray, max_side: int = 1400) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class Demo:
    def __init__(self, device=None):
        self.pipe = FinalPipeline(device)
        self.lock = threading.Lock()
        self.samples = prepare_samples()

    def analyze(self, req: dict) -> dict:
        img = _decode(req["image"])
        side = req.get("track_side", "right")
        if side not in ("left", "right"):
            raise ValueError("track_side phải là left hoặc right")
        names = req.get("configs") or ["final"]
        out = {"width": img.shape[1], "height": img.shape[0], "results": []}
        with self.lock:
            for n in names:
                if n not in CONFIGS:
                    raise ValueError(f"cấu hình không hợp lệ: {n}")
                res = self.pipe.run(img, side, CONFIGS[n])
                out["results"].append({**to_dict(res), "overlay": _encode(render(img, res))})
        return out

    def warm_up(self):
        img = np.full((640, 360, 3), 120, np.uint8)
        for cfg in (FINAL, FINAL_V1, BASELINE):
            self.pipe.run(img, "right", cfg)


def make_handler(demo: Demo):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, status: int = 200):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status=200):
            self._send(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", status)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/samples":
                return self._json(demo.samples)
            if path.startswith("/samples/"):
                name = Path(unquote(path[len("/samples/"):])).name
                f = SAMPLE_DIR / name
                if f.suffix.lower() in (".png", ".jpg", ".jpeg") and f.exists():
                    return self._send(f.read_bytes(), "image/png" if f.suffix == ".png" else "image/jpeg")
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            if urlsplit(self.path).path != "/api/analyze":
                return self._send(b"not found", "text/plain", 404)
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                self._json(demo.analyze(req))
            except ValueError as err:
                self._json({"error": str(err)}, 400)
            except Exception as err:  # noqa: BLE001 - surface any failure on the page
                self._json({"error": f"{type(err).__name__}: {err}"}, 500)

        def log_message(self, *args):
            pass
    return Handler


def serve(port: int = 8502, host: str = "127.0.0.1", device=None, open_browser: bool = True):
    demo = Demo(device)
    print("Đang nạp mô hình (YOLO11m)...", flush=True)
    demo.warm_up()
    server = ThreadingHTTPServer((host, port), make_handler(demo))
    url = f"http://{host}:{port}/"
    print(f"Sẵn sàng: {url}\nẢnh mẫu: {SAMPLE_DIR}\nNhấn Ctrl+C để dừng.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


# ----------------------------------------------------------------------------- check

def check(ablation_dir: str | Path = ROOT / "outputs" / "real_eval" / "g3" / "ablation",
          splits=("val", "test"), device=None, log=print) -> int:
    """Rerun the demo pipeline (YOLO included) and compare per-frame decisions with the ablation."""
    from .factor_eval import usable_frames
    usable, _, _ = usable_frames(MANIFEST, ROOT / "labels" / "lines", splits)
    pipe = FinalPipeline(device)
    bad = n = 0
    t0 = time.perf_counter()
    for split in splits:
        pred = pd.read_csv(Path(ablation_dir) / split / "yolo11m+auto+R+F+P+H" / "predictions.csv")
        for job in (j for j in usable if j.split == split):
            rows = pred[(pred.sequence == job.sequence) & (pred.frame == job.frame)]
            decided = rows[rows.foot_source != "none"].prediction.astype(str)
            want = (int((decided == "1").sum()), int((decided == "0").sum()),
                    str(rows.zone_status.iloc[0]) if len(rows) else "?")
            res = pipe.run(cv2.imread(job.image), track_side_for(job.sequence), FINAL)
            src = {"m2": None, "l_only_fallback": "l_only_fallback"}.get(res.estimate.source)
            got = (sum(d.status == "DANGER" for d in res.decisions),
                   sum(d.status == "SAFE" for d in res.decisions),
                   src or ("estimated_review_required" if res.zone is not None else res.estimate.m2_status))
            same = got[:2] == want[:2] and ((got[2] == "l_only_fallback") == (want[2] == "l_only_fallback"))
            n += 1
            if not same:
                bad += 1
                log(f"DIFF {split} {job.sequence} {job.frame}: demo {got} vs ablation {want}")
    log(f"{n - bad}/{n} frames identical ({time.perf_counter() - t0:.0f} s)")
    return 1 if bad else 0
