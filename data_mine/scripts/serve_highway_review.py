#!/usr/bin/env python3
"""Serve a scenario review batch locally and through the DSW gateway."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import subprocess
import sys
import time
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock
from urllib.parse import parse_qs, quote, urlsplit

import cv2

from highway_review_pages import TITLES, detail_page, overview
from summarize_highway_review import read_unique

FRAME_FIELDS = ("start_frame", "key_frame", "end_frame")
FORM_SCRIPT = Path(__file__).with_name("highway_review_form.js")
OVERVIEW_PATH = "/html/overview.html"


def _load_jsonl(path, attempts=8, delay=0.1):
    """Read a jsonl file, retrying on torn reads (ossfs2 rename is not atomic)."""
    for _ in range(attempts):
        try:
            text = path.read_text(encoding="utf-8")
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        except (UnicodeDecodeError, json.JSONDecodeError, FileNotFoundError):
            time.sleep(delay)
    text = path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _load_json(path, attempts=8, delay=0.1):
    """Read a json file, retrying on torn reads (ossfs2 rename is not atomic)."""
    for _ in range(attempts):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, FileNotFoundError):
            time.sleep(delay)
    return json.loads(path.read_text(encoding="utf-8"))


class ReviewStore:
    def __init__(self, batch, results, *, scan=None, index_dir=None, workers=1):
        self.batch = batch
        self.candidates = self._read_candidates()
        self.results = results
        self.lock = RLock()
        self.results.parent.mkdir(parents=True, exist_ok=True)
        self.results.touch(exist_ok=True)
        self.scan = scan
        self.index_dir = index_dir
        self.kind_cache = {}
        self.status_states = {}
        self.scene_lookup = None
        self.executor = ThreadPoolExecutor(max_workers=max(1, workers))

    def _read_candidates(self):
        path = self.batch / "batch.jsonl"
        return read_unique(path) if path.is_file() else {}

    def _kind_rows(self, kind):
        if kind not in TITLES:
            raise ValueError(f"Unknown highway scenario {kind!r}")
        if self.scan is None:
            return None
        base = self.scan / kind
        hits_path, summary_path = base / "hits.jsonl", base / "summary.json"
        try:
            revision = (hits_path.stat().st_mtime_ns, hits_path.stat().st_size,
                        summary_path.stat().st_mtime_ns)
        except OSError:
            return None
        cached = self.kind_cache.get(kind)
        if cached is None or cached[0] != revision:
            rows = _load_jsonl(hits_path)
            summary = _load_json(summary_path)
            cached = (revision, rows, summary)
            self.kind_cache[kind] = cached
        return cached

    def kind_rows(self, kind):
        with self.lock:
            payload = self._kind_rows(kind)
        return payload

    def media_ready(self, clip_id):
        video = self.batch / "video" / f"{clip_id}.mp4"
        fast = self.batch / "video_10fps" / f"{clip_id}.mp4"
        return video.is_file() and fast.is_file()

    def status(self, kind, clip_id):
        payload = self.kind_rows(kind)
        if payload is None or clip_id not in {row["clip_id"] for row in payload[1]}:
            raise KeyError(clip_id)
        record = {"state": "ready", "video_url": f"/video/{clip_id}.mp4",
                  "fast_url": f"/video_10fps/{clip_id}.mp4",
                  "trajectory_url": f"/trajectory/{clip_id}.json"}
        if self.media_ready(clip_id):
            return record, True
        if self.index_dir is None:
            record.update(state="error", error="媒体未就绪且未提供场景索引，无法按需渲染。")
            return record, True
        with self.lock:
            state = self.status_states.get((kind, clip_id))
            if state is None:
                self.status_states[(kind, clip_id)] = {"state": "queued"}
                submit = True
            else:
                submit = False
        if submit:
            row = next((r for r in payload[1] if r["clip_id"] == clip_id), None)
            self.executor.submit(self._prepare, kind, row)
            record["state"] = "queued"
            return record, False
        record["state"] = state.get("state", "running")
        if record["state"] == "error":
            record["error"] = state.get("error")
        return record, record["state"] in {"ready", "error"}

    def _scene_entry(self, clip_id):
        """Resolve a clip's (lmdb_dir, scene) from the scene indexes, parsing them once."""
        with self.lock:
            if self.scene_lookup is None:
                lookup = {}
                for path in sorted(self.index_dir.glob("*_scene_index.json")):
                    index = json.loads(path.read_text(encoding="utf-8"))
                    lmdb_dir = index["lmdb_dir"]
                    for scene in index["scenes"]:
                        lookup.setdefault(scene["clip_id"], (lmdb_dir, scene))
                self.scene_lookup = lookup
            return self.scene_lookup.get(clip_id)

    def _prepare(self, kind, row):
        from build_highway_review import _safe_prepare_review
        clip_id = row["clip_id"]
        with self.lock:
            self.status_states[(kind, clip_id)] = {"state": "running"}
        try:
            entry = self._scene_entry(clip_id)
            if entry is None:
                raise ValueError(f"No scene index entry for {clip_id}")
            highway_straight = kind == "highway_go_straight"
            is_roundabout = kind == "roundabout"
            scenario_name = "高速直行" if highway_straight else ("环岛" if is_roundabout else "高速变道")
            result = _safe_prepare_review((row, {}, entry), output=self.batch,
                                          highway_straight=highway_straight,
                                          is_roundabout=is_roundabout, scenario_name=scenario_name,
                                          reuse_from=None)
            if isinstance(result, dict) and "error" in result:
                raise ValueError(result["error"])
            with self.lock:
                self.status_states[(kind, clip_id)] = {"state": "ready"}
        except Exception as error:
            with self.lock:
                self.status_states[(kind, clip_id)] = {"state": "error", "error": f"{type(error).__name__}: {error}"}

    def _reload(self):
        """Pick up clips added to the batch by a live review builder."""
        with self.lock:
            self.candidates = self._read_candidates()

    def candidate(self, clip_id):
        """Resolve a clip from the batch first, then fall back to any scan hit."""
        with self.lock:
            self.candidates = self._read_candidates()
            row = self.candidates.get(clip_id)
        if row is not None or self.scan is None:
            return row
        for kind in TITLES:
            payload = self.kind_rows(kind)
            if payload is None:
                continue
            row = next((r for r in payload[1] if r["clip_id"] == clip_id), None)
            if row is not None:
                return row
        return None

    def get(self, clip_id):
        self._reload()
        with self.lock:
            return read_unique(self.results).get(clip_id)

    def save(self, clip_id, data):
        row = self.candidate(clip_id)
        if row is None:
            raise KeyError(clip_id)
        limit = row.get("total_video_frames") or row.get("num_frames")
        if type(limit) is not int or limit < 1:
            raise ValueError(f"候选 {clip_id} 缺少有效的帧数。")
        frames = [data.get(key) for key in FRAME_FIELDS]
        present = [frame for frame in frames if frame is not None]
        if any(type(frame) is not int or not 0 <= frame < limit for frame in present):
            raise ValueError(f"帧号必须为 0–{limit - 1} 之间的整数。")
        if present != sorted(present):
            raise ValueError("帧号须按起点、关键帧、终点排列。")
        reason = data.get("reason", "")
        if not isinstance(reason, str) or len(reason) > 2000:
            raise ValueError("审核说明最多 2000 个字符。")
        row = dict(clip_id=clip_id, verdict=data["verdict"],
                   **dict(zip(FRAME_FIELDS, frames)), reason=reason.strip())
        with self.lock:
            rows = read_unique(self.results)
            rows[clip_id] = dict(rows.get(clip_id, {}), **row)
            temp_path = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.results.parent,
                                        prefix=".review_results_", delete=False) as stream:
                    temp_path = Path(stream.name)
                    os.fchmod(stream.fileno(), self.results.stat().st_mode & 0o777)
                    for record in rows.values():
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                temp_path.replace(self.results)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)
        return row


class ReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, batch, store, **kwargs):
        self.batch = batch
        self.store = store
        super().__init__(*args, directory=str(batch), **kwargs)

    def send_content(self, body, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=HTTPStatus.OK):
        self.send_content(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                          "application/json; charset=utf-8", status)

    def handle_review(self, clip_id, *, save=False):
        candidate = self.store.candidate(clip_id)
        if candidate is None:
            self.send_json({"error": "当前批次或该场景候选中没有该 Clip。"}, HTTPStatus.NOT_FOUND)
            return
        try:
            if save:
                if self.headers.get_content_type() != "application/json":
                    self.send_json({"error": "需要 JSON 提交。"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
                    return
                if self.headers.get("Sec-Fetch-Site") == "cross-site":
                    self.send_json({"error": "请从审核页提交。"}, HTTPStatus.FORBIDDEN)
                    return
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384:
                    raise ValueError("提交内容大小无效。")
                data = json.loads(self.rfile.read(size))
                review = self.store.save(clip_id, data)
            else:
                review = self.store.get(clip_id)
        except ValueError as error:
            self.send_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
        except (KeyError, OSError):
            self.send_json({"error": "无法读写审核结果。"}, HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            limit = candidate.get("total_video_frames") or candidate.get("num_frames") or 1
            self.send_json({"review": review, "event_frames": candidate.get("event_frames"),
                            "max_frame": limit - 1})

    def send_frame(self, clip_id, frame_text):
        candidate = self.store.candidates.get(clip_id)
        if candidate is None or not frame_text.isascii() or not frame_text.isdecimal() or len(frame_text) > 10:
            self.send_error(HTTPStatus.NOT_FOUND, "Frame not found")
            return
        index = int(frame_text)
        if index >= candidate["total_video_frames"]:
            self.send_error(HTTPStatus.NOT_FOUND, "Frame not found")
            return
        video = self.batch / "video" / f"{clip_id}.mp4"
        decoder = cv2.VideoCapture(str(video))
        try:
            if decoder.set(cv2.CAP_PROP_POS_FRAMES, index):
                ok, frame = decoder.read()
                if ok:
                    encoded, jpeg = cv2.imencode(".jpg", frame)
                    if encoded:
                        self.send_content(jpeg.tobytes(), "image/jpeg")
                        return
        finally:
            decoder.release()
        self.send_error(HTTPStatus.NOT_FOUND, "Frame unavailable")

    def send_video_range(self, path):
        match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", self.headers.get("Range", ""), re.ASCII)
        if not match or not any(match.groups()):
            return False
        try:
            video = Path(self.translate_path(path)).open("rb")
        except OSError:
            return False
        with video:
            size = os.fstat(video.fileno()).st_size
            first, last = match.groups()
            if first:
                start = int(first)
                end = min(int(last), size - 1) if last else size - 1
            else:
                start = max(0, size - int(last))
                end = size - 1
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            remaining = end - start + 1
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(remaining))
            self.end_headers()
            video.seek(start)
            try:
                while remaining:
                    block = video.read(min(remaining, 64 * 1024))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError):
                pass
        return True

    def handle_kind_overview(self, kind, query_string):
        payload = self.store.kind_rows(kind)
        if payload is None:
            self.send_json({"error": "等待该场景的筛选输出。"}, HTTPStatus.NOT_FOUND)
            return
        _, rows, summary = payload
        query = parse_qs(query_string)
        search = (query.get("q") or [""])[0][:128]
        try:
            page = int((query.get("page") or ["1"])[0])
        except ValueError:
            page = 1
        self.send_content(overview(kind, summary, rows, search, page).encode("utf-8"),
                          "text/html; charset=utf-8")

    def handle_kind_clip(self, kind, clip_id):
        payload = self.store.kind_rows(kind)
        if payload is None:
            self.send_json({"error": "等待该场景的筛选输出。"}, HTTPStatus.NOT_FOUND)
            return
        rows = {row["clip_id"]: row for row in payload[1]}
        if clip_id not in rows:
            self.send_json({"error": "该 Clip 不在当前场景候选中。"}, HTTPStatus.NOT_FOUND)
            return
        with self.store.lock:
            batch_row = self.store.candidates.get(clip_id)
        try:
            page = detail_page(kind, rows[clip_id], batch_row)
        except Exception as error:
            self.send_json({"error": f"页面生成失败：{type(error).__name__}: {error}"},
                           HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_content(page.encode("utf-8"), "text/html; charset=utf-8")

    def handle_kind_status(self, kind, clip_id):
        try:
            record, finished = self.store.status(kind, clip_id)
        except KeyError:
            self.send_json({"error": "该 Clip 不在当前场景候选中。"}, HTTPStatus.NOT_FOUND)
            return
        self.send_json({"clips": {clip_id: record}, "finished": finished})

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/review/"):
            remainder = path.removeprefix("/review/")
            first, _, rest = remainder.partition("/")
            if first.endswith(".html"):
                kind = first.removesuffix(".html")
                if kind in TITLES:
                    self.handle_kind_overview(kind, urlsplit(self.path).query)
                    return
            elif first in TITLES:
                clip_id = rest.rstrip("/")
                if clip_id:
                    self.handle_kind_clip(first, clip_id)
                    return
            self.send_json({"error": "未知的复核页面。"}, HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/api/frames/"):
            clip_id, _, frame = path.removeprefix("/api/frames/").partition("/")
            self.send_frame(clip_id, frame)
            return
        if path.startswith("/api/reviews/"):
            self.handle_review(path.removeprefix("/api/reviews/"))
            return
        if path == "/highway-review-form.js":
            self.send_content(FORM_SCRIPT.read_bytes(), "text/javascript; charset=utf-8")
            return
        if path.endswith(".mp4") and self.send_video_range(path):
            return
        if path.endswith("/conclusion.html"):
            page = Path(self.translate_path(path))
            clip_id = page.parent.name.partition("_")[2]
            if page.is_file() and self.batch / "html" in page.parents and clip_id in self.store.candidates:
                text = page.read_text(encoding="utf-8").replace(
                    "</main>",
                    f'<section id="manual-review" data-clip="{clip_id}"></section></main>',
                    1,
                ).replace("</body>", '<script src="../../../../highway-review-form.js" defer></script></body>')
                self.send_content(text.encode("utf-8"), "text/html; charset=utf-8")
                return
        super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path.startswith("/review/") and path.endswith("/status"):
            remainder = path.removeprefix("/review/").removesuffix("/status").rstrip("/")
            kind, _, clip_id = remainder.partition("/")
            if kind in TITLES and clip_id:
                self.handle_kind_status(kind, clip_id)
            else:
                self.send_json({"error": "未知的复核页面。"}, HTTPStatus.NOT_FOUND)
            return
        if path.startswith("/api/reviews/"):
            self.handle_review(path.removeprefix("/api/reviews/"), save=True)
        else:
            self.send_json({"error": "接口不存在。"}, HTTPStatus.NOT_FOUND)


def serve_review(batch, results, port, *, open_vscode=False, scan=None, index_dir=None, workers=1):
    batch = batch.resolve()
    if scan is not None:
        batch.mkdir(parents=True, exist_ok=True)
        (batch / "batch.jsonl").touch(exist_ok=True)
        html_dir = batch / "html"
        html_dir.mkdir(parents=True, exist_ok=True)
        overview = html_dir / "overview.html"
        if not overview.is_file():
            links = "".join(f'<li><a href="/review/{name}.html">{label}</a></li>'
                            for name, label in TITLES.items())
            overview.write_text(
                "<!doctype html><html><head><meta charset=\"utf-8\">"
                "<title>高速场景复核</title></head><body>"
                "<h1>高速场景复核</h1>"
                "<p>扫描与复核可同时进行：以下列表随筛选进度实时增长。</p>"
                f"<ul>{links}</ul></body></html>",
                encoding="utf-8",
            )
    if not (batch / OVERVIEW_PATH.lstrip("/")).is_file():
        raise FileNotFoundError(f"Review overview not found under {batch}")
    store = ReviewStore(batch, results.resolve(), scan=scan, index_dir=index_dir, workers=workers)
    handler = partial(ReviewHandler, batch=batch, store=store)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        port = server.server_port
        local_url = f"http://127.0.0.1:{port}{OVERVIEW_PATH}"
        print(local_url, flush=True)
        region = os.environ.get("dsw_region")
        notebook = os.environ.get("JUPYTER_NAME", "").strip("/")
        if region and notebook:
            gateway = f"https://dsw-gateway-{region}.data.aliyun.com"
            print(f"{gateway}/{quote(notebook, safe='')}/proxy/{port}{OVERVIEW_PATH}", flush=True)
        if open_vscode:
            browser = os.environ.get("BROWSER")
            if browser and os.environ.get("VSCODE_IPC_HOOK_CLI"):
                try:
                    subprocess.run([browser, local_url], check=True, timeout=10)
                except (OSError, subprocess.SubprocessError) as error:
                    print(f"VS Code browser launch failed: {error}", file=sys.stderr, flush=True)
            else:
                print("Open the local URL from a VS Code Remote window to forward the port.",
                      file=sys.stderr, flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--scan", type=Path, help="Screening run root with per-kind hits.jsonl/summary.json.")
    parser.add_argument("--index-dir", type=Path, help="Scene indexes for on-demand media rendering.")
    parser.add_argument("--workers", type=int, default=1, help="On-demand rendering workers.")
    parser.add_argument("--open-vscode", action="store_true", help="Open via the current VS Code Remote session.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    serve_review(args.batch, args.results, args.port, open_vscode=args.open_vscode,
                 scan=args.scan.resolve() if args.scan else None,
                 index_dir=args.index_dir.resolve() if args.index_dir else None,
                 workers=args.workers)


if __name__ == "__main__":
    main()
