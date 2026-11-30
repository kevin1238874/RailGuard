"""Local web tool for drawing ground-truth L/E lines (see :mod:`railguard.line_labels`).

    railguard label-lines --images data --labels labels/lines

The page never shows the dataset's person boxes or ``beyond_safety_line`` labels, so the
lines are drawn blind to the evaluation targets.
"""
from __future__ import annotations

import json
import mimetypes
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import pandas as pd

from .line_labels import LineLabels, label_path, load_labels, now_iso, save_labels

PAGE = Path(__file__).parent / "studio" / "line_labeler.html"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_BODY = 5 * 1024 * 1024


def read_eval_frames(manifest: str | Path, sequences: dict[str, dict[int, Path]]) -> dict[str, list[int]]:
    """Frames that carry person annotations, per sequence, restricted to frames with an image.

    Only the ``sequence`` and ``frame`` columns are read: the tool must stay blind to the
    boxes and ``beyond_safety_line`` labels.
    """
    table = pd.read_csv(manifest, usecols=["sequence", "frame"])
    out = {}
    for name, group in table.groupby("sequence"):
        if name in sequences:
            out[str(name)] = sorted(int(f) for f in group["frame"].unique()
                                    if int(f) in sequences[name])
    return out


def _content(keyframe) -> dict:
    """Keyframe fields that count as an edit (everything except the timestamp)."""
    data = keyframe.to_dict()
    data.pop("updated", None)
    return data


class Catalog:
    """Sequences found as ``<images>/<sequence>/<frame>.<ext>`` with numeric frame names."""

    def __init__(self, images_root: str | Path, labels_dir: str | Path,
                 manifest: str | Path | None = None):
        self.images_root = Path(images_root).resolve()
        self.labels_dir = Path(labels_dir)
        self.sequences: dict[str, dict[int, Path]] = {}
        self.eval_frames: dict[str, list[int]] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._lock = threading.Lock()
        if not self.images_root.is_dir():
            raise FileNotFoundError(f"image directory not found: {self.images_root}")
        for sub in sorted(p for p in self.images_root.iterdir() if p.is_dir()):
            frames = {int(f.stem): f for f in sub.iterdir()
                      if f.suffix.lower() in IMAGE_EXTS and f.stem.isdigit()}
            if frames:
                self.sequences[sub.name] = dict(sorted(frames.items()))
        if not self.sequences:
            raise FileNotFoundError(
                f"no <sequence>/<frame>.png folders under {self.images_root}")
        if manifest is not None:
            self.eval_frames = read_eval_frames(manifest, self.sequences)

    def image_size(self, sequence: str) -> tuple[int, int]:
        if sequence not in self._sizes:
            first = next(iter(self.sequences[sequence].values()))
            image = cv2.imread(str(first))
            if image is None:
                raise ValueError(f"cannot read {first}")
            self._sizes[sequence] = (image.shape[1], image.shape[0])
        return self._sizes[sequence]

    def listing(self) -> list[dict]:
        out = []
        for name, frames in self.sequences.items():
            path = label_path(self.labels_dir, name)
            count = 0
            if path.exists():
                try:
                    count = len(load_labels(path).keyframes)
                except (ValueError, OSError, json.JSONDecodeError):
                    count = -1
            out.append({"name": name, "frames": list(frames), "keyframes": count,
                        "eval_frames": self.eval_frames.get(name, [])})
        return out

    def load(self, sequence: str) -> dict:
        path = label_path(self.labels_dir, sequence)
        if path.exists():
            labels = load_labels(path)
        else:
            labels = LineLabels(sequence, self.image_size(sequence))
        return labels.to_dict()

    def save(self, sequence: str, raw: dict) -> dict:
        if not isinstance(raw, dict):
            raise ValueError("labels must be a JSON object")
        raw = dict(raw, sequence=sequence, image_size=list(self.image_size(sequence)))
        labels = LineLabels.from_dict(raw)
        known = self.sequences[sequence]
        unknown = [k.frame for k in labels.keyframes if k.frame not in known]
        unknown += [f for f in labels.reviewed if f not in known]
        if unknown:
            raise ValueError(f"frames without an image: {unknown[:5]}")
        path = label_path(self.labels_dir, sequence)
        with self._lock:
            previous = {}
            if path.exists():
                try:
                    previous = {k.frame: k for k in load_labels(path).keyframes}
                except (ValueError, OSError, json.JSONDecodeError):
                    previous = {}
            stamp = now_iso()
            for k in labels.keyframes:
                old = previous.get(k.frame)
                unchanged = old is not None and _content(old) == _content(k)
                k.updated = old.updated if unchanged and old.updated else stamp
            save_labels(labels, path)
        return {"saved": str(path), "keyframes": len(labels.keyframes)}


def _make_handler(catalog: Catalog):
    seq_re = re.compile(r"^[A-Za-z0-9._-]+$")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the console readable
            if not str(args[0] if args else "").startswith("GET /api/image"):
                super().log_message(fmt, *args)

        def _send(self, status: int, body: bytes, ctype: str, cache: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200):
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")

        def _sequence(self, name: str) -> str:
            name = unquote(name)
            if not seq_re.match(name) or name not in catalog.sequences:
                raise KeyError(name)
            return name

        def do_GET(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                if not parts or parts == ["index.html"]:
                    self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
                elif parts == ["favicon.ico"]:
                    self._send(204, b"", "image/x-icon")
                elif parts == ["api", "sequences"]:
                    self._json({"sequences": catalog.listing()})
                elif len(parts) == 3 and parts[:2] == ["api", "labels"]:
                    self._json(catalog.load(self._sequence(parts[2])))
                elif len(parts) == 4 and parts[:2] == ["api", "image"]:
                    seq = self._sequence(parts[2])
                    path = catalog.sequences[seq][int(parts[3])]
                    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                    self._send(200, path.read_bytes(), ctype, cache=True)
                else:
                    self._json({"error": "not found"}, 404)
            except (KeyError, ValueError):
                self._json({"error": "not found"}, 404)
            except Exception as err:  # pragma: no cover - surfaced to the page
                self._json({"error": str(err)}, 500)

        def do_POST(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            if not (len(parts) == 3 and parts[:2] == ["api", "labels"]):
                self._json({"error": "not found"}, 404)
                return
            try:
                seq = self._sequence(parts[2])
            except KeyError:
                self._json({"error": "unknown sequence"}, 404)
                return
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_BODY:
                self._json({"error": "empty or oversized body"}, 400)
                return
            try:
                raw = json.loads(self.rfile.read(length).decode("utf-8"))
                self._json(catalog.save(seq, raw))
            except (ValueError, json.JSONDecodeError) as err:
                self._json({"error": str(err)}, 400)
            except Exception as err:  # pragma: no cover
                self._json({"error": str(err)}, 500)

    return Handler


def run_line_labeler(images: str, labels: str, port: int = 8503, host: str = "127.0.0.1",
                     open_browser: bool = True, manifest: str | None = None) -> None:
    if manifest is not None and not Path(manifest).is_file():
        print(f"Manifest not found, annotated frames will not be marked: {manifest}")
        manifest = None
    catalog = Catalog(images, labels, manifest)
    server = ThreadingHTTPServer((host, port), _make_handler(catalog))
    url = f"http://{host}:{port}/"
    # ASCII only: a cp1252 Windows console cannot print Vietnamese diacritics.
    names = ", ".join(
        f"{n} ({len(f)} frames, {len(catalog.eval_frames.get(n, []))} annotated)"
        for n, f in catalog.sequences.items())
    print(f"Sequences: {names}")
    print(f"Labels directory: {Path(labels).resolve()}")
    print(f"L/E labelling tool: {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.8, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
