"""LMDB scene scanner, multi-layer record decoder, and 3x3 stitched MP4 reader."""

from __future__ import annotations

import atexit
import json
import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import lmdb
import msgpack
import numpy as np
import zstandard as zstd

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"

# Per-process LMDB state used by multiprocessing scene index workers
_WORKER_ENV: Optional[lmdb.Environment] = None
_WORKER_DCTX: Optional[zstd.ZstdDecompressor] = None
_WORKER_LMDB_DIR: Optional[str] = None


def _close_worker_env() -> None:
    global _WORKER_ENV
    if _WORKER_ENV is not None:
        try:
            _WORKER_ENV.close()
        except Exception:
            pass
        _WORKER_ENV = None


def _lmdb_worker_init(lmdb_dir: str) -> None:
    """Initialize an isolated read-only LMDB handle inside each worker process."""
    global _WORKER_ENV, _WORKER_DCTX, _WORKER_LMDB_DIR
    _close_worker_env()
    _WORKER_LMDB_DIR = lmdb_dir
    _WORKER_DCTX = zstd.ZstdDecompressor()
    _WORKER_ENV = lmdb.open(
        lmdb_dir,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=128,
    )
    atexit.register(_close_worker_env)


def _decode_frame_raw(
    txn: lmdb.Transaction,
    dctx: zstd.ZstdDecompressor,
    idx: int,
    lmdb_dir: str,
) -> Dict:
    raw = txn.get(str(idx).encode("ascii"))
    if raw is None:
        raise KeyError(f"LMDB key '{idx}' does not exist in {lmdb_dir}")
    payload = msgpack.unpackb(raw, raw=True)
    if isinstance(payload, (bytes, bytearray)) and payload[:4] == ZSTD_MAGIC:
        payload = dctx.decompressobj().decompress(payload)
    return pickle.loads(payload)


def _span_dict_from_frames(s_idx: int, e_idx: int, fd: Dict, ld: Dict) -> Dict[str, Any]:
    tags = sorted(list((fd.get("tags") or {}).keys()))
    if ld is not fd:
        for tg in (ld.get("tags") or {}).keys():
            if tg not in tags:
                tags.append(tg)
    return {
        "scene_token": fd["tokens"]["scene_token"],
        "clip_id": fd["tokens"].get("clip_id", ""),
        "start_lmdb_idx": s_idx,
        "end_lmdb_idx": e_idx,
        "num_frames": e_idx - s_idx + 1,
        "start_timestamp_ns": int(fd["tokens"]["timestamp"]),
        "end_timestamp_ns": int(ld["tokens"]["timestamp"]),
        "video_path": (fd.get("sensor", {}).get("video_info") or {}).get("video_path", ""),
        "raw_tags": tags,
    }


def _merge_span_dicts(spans: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for sp in spans:
        if merged and merged[-1]["scene_token"] == sp["scene_token"]:
            cur = merged[-1]
            cur["end_lmdb_idx"] = sp["end_lmdb_idx"]
            cur["num_frames"] = cur["end_lmdb_idx"] - cur["start_lmdb_idx"] + 1
            cur["end_timestamp_ns"] = sp["end_timestamp_ns"]
            for tg in sp["raw_tags"]:
                if tg not in cur["raw_tags"]:
                    cur["raw_tags"].append(tg)
        else:
            merged.append(
                {
                    **sp,
                    "raw_tags": list(sp["raw_tags"]),
                }
            )
    return merged


def _scan_linear_in_worker(
    txn: lmdb.Transaction,
    dctx: zstd.ZstdDecompressor,
    lmdb_dir: str,
    start_idx: int,
    end_idx: int,
) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    if start_idx > end_idx:
        return spans
    s_idx = start_idx
    first_d = _decode_frame_raw(txn, dctx, start_idx, lmdb_dir)
    prev_d = first_d
    cur_tk = first_d["tokens"]["scene_token"]
    for idx in range(start_idx + 1, end_idx + 1):
        d = _decode_frame_raw(txn, dctx, idx, lmdb_dir)
        tk = d["tokens"]["scene_token"]
        if tk != cur_tk:
            spans.append(_span_dict_from_frames(s_idx, idx - 1, first_d, prev_d))
            s_idx = idx
            first_d = d
            cur_tk = tk
        prev_d = d
    spans.append(_span_dict_from_frames(s_idx, end_idx, first_d, prev_d))
    return spans


def _lmdb_scan_segments_chunk(
    task: Tuple[int, List[Tuple[int, int]]],
) -> Tuple[int, int, List[Dict[str, Any]]]:
    chunk_idx, segments = task
    assert _WORKER_ENV is not None and _WORKER_DCTX is not None and _WORKER_LMDB_DIR is not None
    raw_spans: List[Dict[str, Any]] = []
    with _WORKER_ENV.begin(write=False) as txn:
        for seg_start, seg_end in segments:
            first_d = _decode_frame_raw(txn, _WORKER_DCTX, seg_start, _WORKER_LMDB_DIR)
            last_d = (
                first_d
                if seg_end == seg_start
                else _decode_frame_raw(txn, _WORKER_DCTX, seg_end, _WORKER_LMDB_DIR)
            )
            if last_d["tokens"]["scene_token"] != first_d["tokens"]["scene_token"]:
                raw_spans.extend(
                    _scan_linear_in_worker(txn, _WORKER_DCTX, _WORKER_LMDB_DIR, seg_start, seg_end)
                )
            else:
                raw_spans.append(_span_dict_from_frames(seg_start, seg_end, first_d, last_d))
    return chunk_idx, len(segments), _merge_span_dicts(raw_spans)


def _lmdb_scan_linear_chunk(
    task: Tuple[int, int, int],
) -> Tuple[int, int, List[Dict[str, Any]]]:
    chunk_idx, start_idx, end_idx = task
    assert _WORKER_ENV is not None and _WORKER_DCTX is not None and _WORKER_LMDB_DIR is not None
    with _WORKER_ENV.begin(write=False) as txn:
        spans = _scan_linear_in_worker(txn, _WORKER_DCTX, _WORKER_LMDB_DIR, start_idx, end_idx)
    return chunk_idx, (end_idx - start_idx + 1), _merge_span_dicts(spans)


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(round(seconds)), 60)
    if mins < 60:
        return f"{mins}m{secs:02d}s"
    hours, mins = divmod(mins, 60)
    return f"{hours}h{mins:02d}m{secs:02d}s"

# Standard 3072x1536 (3 rows x 3 cols, 1024x512 per cell) virtual_camera_2hz.mp4 layout
DEFAULT_CAM_GRID: Dict[str, Tuple[int, int]] = {
    "front_wide_110": (0, 0),
    "front_wide_30": (0, 1),
    "front_narrow_30": (0, 2),
    "left_front_99": (1, 0),
    "right_front_99": (1, 1),
    "back_50": (1, 2),
    "left_back_99": (2, 0),
    "right_back_99": (2, 1),
}


@dataclass
class SceneMeta:
    """Lightweight metadata index for one contiguous scene_token in LMDB."""

    scene_idx: int
    scene_token: str
    clip_id: str
    start_lmdb_idx: int
    end_lmdb_idx: int  # inclusive
    num_frames: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    video_path: str
    raw_tags: List[str]

    @property
    def duration_sec(self) -> float:
        return max(0.0, (self.end_timestamp_ns - self.start_timestamp_ns) / 1e9)

    def to_dict(self) -> Dict:
        return {
            "scene_idx": self.scene_idx,
            "scene_token": self.scene_token,
            "clip_id": self.clip_id,
            "start_lmdb_idx": self.start_lmdb_idx,
            "end_lmdb_idx": self.end_lmdb_idx,
            "num_frames": self.num_frames,
            "start_timestamp_ns": self.start_timestamp_ns,
            "end_timestamp_ns": self.end_timestamp_ns,
            "video_path": self.video_path,
            "raw_tags": self.raw_tags,
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "SceneMeta":
        return cls(**d)


class LMDBClipDataset:
    """Random-access reader for UptMap T68 HQClips LMDB shards."""

    def __init__(
        self,
        lmdb_dir: str,
        cam_grid: Optional[Dict[str, Tuple[int, int]]] = None,
        grid_rows: int = 3,
        grid_cols: int = 3,
        readahead: bool = False,
    ) -> None:
        self.lmdb_dir = str(Path(lmdb_dir).resolve())
        if not os.path.exists(os.path.join(self.lmdb_dir, "data.mdb")):
            raise FileNotFoundError(f"data.mdb not found under {self.lmdb_dir}")

        self.cam_grid = cam_grid or dict(DEFAULT_CAM_GRID)
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.readahead = readahead
        self._dctx = zstd.ZstdDecompressor()
        self._env: Optional[lmdb.Environment] = None

    @property
    def env(self) -> lmdb.Environment:
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_dir,
                readonly=True,
                lock=False,
                readahead=self.readahead,
                meminit=False,
                max_readers=128,
            )
        return self._env

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None

    def __len__(self) -> int:
        with self.env.begin(write=False) as txn:
            raw_len = txn.get(b"__len__")
            if raw_len is not None:
                return int(raw_len.decode("ascii"))
            return max(0, txn.stat()["entries"] - 1)

    def decode_frame(self, idx: int, txn: Optional[lmdb.Transaction] = None) -> Dict:
        """Decode frame `idx` via msgpack -> zstd -> pickle."""
        if txn is None:
            with self.env.begin(write=False) as local_txn:
                return self._decode_with_txn(local_txn, idx)
        return self._decode_with_txn(txn, idx)

    def _decode_with_txn(self, txn: lmdb.Transaction, idx: int) -> Dict:
        raw = txn.get(str(idx).encode("ascii"))
        if raw is None:
            raise KeyError(f"LMDB key '{idx}' does not exist in {self.lmdb_dir}")
        payload = msgpack.unpackb(raw, raw=True)
        if isinstance(payload, (bytes, bytearray)) and payload[:4] == ZSTD_MAGIC:
            payload = self._dctx.decompressobj().decompress(payload)
        return pickle.loads(payload)

    def load_clip_frames(self, scene: SceneMeta) -> List[Tuple[int, Dict]]:
        """Load all `(lmdb_idx, frame_dict)` pairs for one contiguous scene."""
        records: List[Tuple[int, Dict]] = []
        with self.env.begin(write=False) as txn:
            for lmdb_idx in range(scene.start_lmdb_idx, scene.end_lmdb_idx + 1):
                records.append((lmdb_idx, self._decode_with_txn(txn, lmdb_idx)))
        return records

    def _load_boundary_indices(self, limit: int) -> Optional[np.ndarray]:
        seq_flag_path = os.path.join(self.lmdb_dir, "train_sequence_flag.npy")
        if os.path.exists(seq_flag_path):
            flags = np.load(seq_flag_path, mmap_mode="r")[:limit]
            if len(flags) > 0:
                change_pos = np.nonzero(flags[1:] != flags[:-1])[0] + 1
                return np.concatenate(([0], change_pos, [len(flags)]))
        return self._boundary_indices_from_frame_tokens(limit)

    def _boundary_indices_from_frame_tokens(self, limit: int) -> Optional[np.ndarray]:
        """Scene boundaries from ``frame_tokens.txt`` when no sequence-flag file exists.

        Each line is ``lmdb_idx<TAB>frame_token``. The scene token is the prefix before
        the final ``_``; the suffix is the nanosecond timestamp. Indices must be a
        contiguous ``0 .. limit-1`` cover, otherwise this returns None and the caller
        falls back to a full linear decode.
        """
        path = os.path.join(self.lmdb_dir, "frame_tokens.txt")
        if limit <= 0 or not os.path.exists(path):
            return None
        starts = [0]
        expected = 0
        cur_scene: Optional[str] = None
        try:
            with open(path, "r", encoding="utf-8") as handle:
                for raw_line in handle:
                    if expected >= limit:
                        break
                    line = raw_line.rstrip("\n")
                    if not line:
                        continue
                    idx_text, frame_token = line.split("\t", 1)
                    idx = int(idx_text)
                    scene_token, _, timestamp = frame_token.rpartition("_")
                    if idx != expected or not scene_token or not timestamp.isdigit():
                        return None
                    if cur_scene is None:
                        cur_scene = scene_token
                    elif scene_token != cur_scene:
                        starts.append(idx)
                        cur_scene = scene_token
                    expected += 1
        except (OSError, ValueError):
            return None
        if expected != limit or cur_scene is None:
            return None
        starts.append(limit)
        if len(starts) < 2:
            return None
        return np.asarray(starts, dtype=np.int64)

    def iter_scenes(
        self,
        max_scan_frames: Optional[int] = None,
        show_progress: bool = False,
        progress_interval_sec: float = 2.0,
    ) -> Iterable[SceneMeta]:
        """Lazily yield contiguous `SceneMeta` spans (instant startup even without a full-shard cache)."""
        total = len(self)
        limit = min(total, max_scan_frames) if max_scan_frames is not None else total
        if limit <= 0:
            return

        boundary_indices = self._load_boundary_indices(limit)
        scene_counter = 0
        t_start = time.perf_counter()
        last_log_t = t_start

        with self.env.begin(write=False) as txn:
            if boundary_indices is not None and len(boundary_indices) > 1:
                total_segs = len(boundary_indices) - 1
                if show_progress:
                    print(
                        f"[lmdb_index] Scanning LMDB (single-process): {self.lmdb_dir} "
                        f"({limit} frames, {total_segs} segments)",
                        flush=True,
                    )
                cur_meta: Optional[Dict] = None
                for b_idx in range(total_segs):
                    seg_start = int(boundary_indices[b_idx])
                    seg_end = int(boundary_indices[b_idx + 1] - 1)
                    first_d = self._decode_with_txn(txn, seg_start)
                    last_d = first_d if seg_end == seg_start else self._decode_with_txn(txn, seg_end)
                    stoken = first_d["tokens"]["scene_token"]

                    if last_d["tokens"]["scene_token"] != stoken:
                        sub_spans = self._scan_range_linear(txn, seg_start, seg_end)
                    else:
                        sub_spans = [(seg_start, seg_end, first_d, last_d)]

                    for s_idx, e_idx, fd, ld in sub_spans:
                        tk = fd["tokens"]["scene_token"]
                        if cur_meta is not None and cur_meta["scene_token"] == tk:
                            cur_meta["end_lmdb_idx"] = e_idx
                            cur_meta["num_frames"] = e_idx - cur_meta["start_lmdb_idx"] + 1
                            cur_meta["end_timestamp_ns"] = int(ld["tokens"]["timestamp"])
                            for tg in (ld.get("tags") or {}).keys():
                                if tg not in cur_meta["raw_tags"]:
                                    cur_meta["raw_tags"].append(tg)
                        else:
                            if cur_meta is not None:
                                yield SceneMeta(scene_idx=scene_counter, **cur_meta)
                                scene_counter += 1
                            cur_meta = _span_dict_from_frames(s_idx, e_idx, fd, ld)

                    if show_progress:
                        done = b_idx + 1
                        now = time.perf_counter()
                        if done == total_segs or (now - last_log_t) >= progress_interval_sec:
                            elapsed = max(1e-6, now - t_start)
                            rate = done / elapsed
                            eta = (total_segs - done) / max(1e-6, rate)
                            print(
                                f"[lmdb_index] Progress: {done}/{total_segs} segments "
                                f"({done * 100.0 / total_segs:5.1f}%) | scenes={scene_counter} | "
                                f"{rate:6.1f} seg/s | elapsed {_fmt_duration(elapsed)} | ETA {_fmt_duration(eta)}",
                                flush=True,
                            )
                            last_log_t = now

                if cur_meta is not None:
                    yield SceneMeta(scene_idx=scene_counter, **cur_meta)
            else:
                if show_progress:
                    print(
                        f"[lmdb_index] Scanning LMDB linearly (single-process): {self.lmdb_dir} ({limit} frames)",
                        flush=True,
                    )
                for s_idx, e_idx, fd, ld in self._scan_range_linear(txn, 0, limit - 1):
                    yield SceneMeta(
                        scene_idx=scene_counter,
                        **_span_dict_from_frames(s_idx, e_idx, fd, ld),
                    )
                    scene_counter += 1

    def _scan_scenes_parallel(
        self,
        limit: int,
        num_workers: int,
        chunk_size: int = 128,
        show_progress: bool = True,
        progress_interval_sec: float = 1.5,
    ) -> List[SceneMeta]:
        boundary_indices = self._load_boundary_indices(limit)
        use_segments = boundary_indices is not None and len(boundary_indices) > 1

        if use_segments:
            assert boundary_indices is not None
            total_units = len(boundary_indices) - 1
            unit_name = "segments"
            all_segs = [
                (int(boundary_indices[i]), int(boundary_indices[i + 1] - 1))
                for i in range(total_units)
            ]
            eff_chunk = max(16, min(chunk_size, max(16, total_units // (num_workers * 8) or 16)))
            tasks: List[Any] = [
                (c_idx, all_segs[offset : offset + eff_chunk])
                for c_idx, offset in enumerate(range(0, total_units, eff_chunk))
            ]
            worker_fn = _lmdb_scan_segments_chunk
        else:
            total_units = limit
            unit_name = "frames"
            eff_chunk = max(128, chunk_size * 4)
            tasks = [
                (c_idx, offset, min(limit - 1, offset + eff_chunk - 1))
                for c_idx, offset in enumerate(range(0, limit, eff_chunk))
            ]
            worker_fn = _lmdb_scan_linear_chunk

        eff_workers = max(1, min(num_workers, len(tasks)))
        if show_progress:
            print(
                f"[lmdb_index] Scanning LMDB: {self.lmdb_dir} "
                f"({limit} frames, {total_units} {unit_name}, workers={eff_workers}, chunks={len(tasks)})",
                flush=True,
            )

        t_start = time.perf_counter()
        last_log_t = t_start
        done_units = 0
        raw_scene_est = 0
        chunk_results: List[Optional[List[Dict[str, Any]]]] = [None] * len(tasks)

        # Ensure spawned worker processes can import `clip_tagger` regardless of CWD
        pkg_parent = str(Path(__file__).resolve().parents[1])
        old_pypath = os.environ.get("PYTHONPATH")
        pypath_parts = [p for p in (old_pypath or "").split(os.pathsep) if p]
        if pkg_parent not in pypath_parts:
            os.environ["PYTHONPATH"] = os.pathsep.join([pkg_parent] + pypath_parts)

        spawn_ctx = mp.get_context("spawn")
        try:
            with ProcessPoolExecutor(
                max_workers=eff_workers,
                mp_context=spawn_ctx,
                initializer=_lmdb_worker_init,
                initargs=(self.lmdb_dir,),
            ) as executor:
                futures = [executor.submit(worker_fn, task) for task in tasks]
                for fut in as_completed(futures):
                    c_idx, unit_count, spans = fut.result()
                    chunk_results[c_idx] = spans
                    done_units += unit_count
                    raw_scene_est += len(spans)

                    if show_progress:
                        now = time.perf_counter()
                        if done_units >= total_units or (now - last_log_t) >= progress_interval_sec:
                            elapsed = max(1e-6, now - t_start)
                            rate = done_units / elapsed
                            eta = max(0.0, (total_units - done_units) / max(1e-6, rate))
                            print(
                                f"[lmdb_index] Progress: {done_units}/{total_units} {unit_name} "
                                f"({done_units * 100.0 / total_units:5.1f}%) | scenes~{raw_scene_est} | "
                                f"{rate:6.1f} {unit_name[:-1]}/s | elapsed {_fmt_duration(elapsed)} | "
                                f"ETA {_fmt_duration(eta)}",
                                flush=True,
                            )
                            last_log_t = now
        finally:
            if old_pypath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = old_pypath

        ordered_spans: List[Dict[str, Any]] = []
        for spans in chunk_results:
            if spans:
                ordered_spans.extend(spans)
        merged = _merge_span_dicts(ordered_spans)
        return [SceneMeta(scene_idx=idx, **sp) for idx, sp in enumerate(merged)]

    def build_or_load_scene_index(
        self,
        cache_path: Optional[str] = None,
        max_scan_frames: Optional[int] = None,
        num_workers: int = 0,
        show_progress: bool = True,
        chunk_size: int = 128,
    ) -> List[SceneMeta]:
        """Scan contiguous `scene_token` spans across LMDB (with JSON cache).

        Args:
            cache_path: Optional path to load/save JSON scene index cache.
            max_scan_frames: Optional cap on number of LMDB frames to scan.
            num_workers: Worker process count (`0` = auto `min(8, cpu_count)`, `1` = single-process).
            show_progress: Print live scan progress to stdout.
            chunk_size: Max segments per worker task when multiprocessing is enabled.
        """
        total = len(self)
        if cache_path and os.path.exists(cache_path) and max_scan_frames is None:
            with open(cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("lmdb_dir") == self.lmdb_dir and data.get("total_frames") == total:
                scenes = [SceneMeta.from_dict(item) for item in data["scenes"]]
                if show_progress:
                    print(
                        f"[lmdb_index] Cache hit: {cache_path} ({len(scenes)} scenes, {total} frames)",
                        flush=True,
                    )
                return scenes

        limit = min(total, max_scan_frames) if max_scan_frames is not None else total
        if limit <= 0:
            return []

        eff_workers = num_workers if num_workers > 0 else min(8, os.cpu_count() or 1)
        t_start = time.perf_counter()
        if eff_workers > 1:
            scenes = self._scan_scenes_parallel(
                limit=limit,
                num_workers=eff_workers,
                chunk_size=chunk_size,
                show_progress=show_progress,
            )
        else:
            scenes = list(self.iter_scenes(max_scan_frames=max_scan_frames, show_progress=show_progress))

        elapsed = time.perf_counter() - t_start
        if cache_path and max_scan_frames is None:
            abs_cache = os.path.abspath(cache_path)
            os.makedirs(os.path.dirname(abs_cache), exist_ok=True)
            tmp_cache = f"{abs_cache}.tmp.{os.getpid()}"
            with open(tmp_cache, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "lmdb_dir": self.lmdb_dir,
                        "total_frames": total,
                        "num_scenes": len(scenes),
                        "scenes": [s.to_dict() for s in scenes],
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
            os.replace(tmp_cache, abs_cache)
            if show_progress:
                print(
                    f"[lmdb_index] Saved cache: {cache_path} ({len(scenes)} scenes, elapsed {_fmt_duration(elapsed)})",
                    flush=True,
                )
        elif show_progress:
            print(
                f"[lmdb_index] Scan finished: {len(scenes)} scenes (elapsed {_fmt_duration(elapsed)})",
                flush=True,
            )
        return scenes

    def _scan_range_linear(
        self, txn: lmdb.Transaction, start_idx: int, end_idx: int
    ) -> List[Tuple[int, int, Dict, Dict]]:
        spans: List[Tuple[int, int, Dict, Dict]] = []
        if start_idx > end_idx:
            return spans
        s_idx = start_idx
        first_d = self._decode_with_txn(txn, start_idx)
        prev_d = first_d
        cur_tk = first_d["tokens"]["scene_token"]
        for idx in range(start_idx + 1, end_idx + 1):
            d = self._decode_with_txn(txn, idx)
            tk = d["tokens"]["scene_token"]
            if tk != cur_tk:
                spans.append((s_idx, idx - 1, first_d, prev_d))
                s_idx = idx
                first_d = d
                cur_tk = tk
            prev_d = d
        spans.append((s_idx, end_idx, first_d, prev_d))
        return spans

    def read_clip_camera_views(
        self,
        video_path: str,
        video_ids: Sequence[int],
        camera_names: Sequence[str] = ("front_wide_110",),
    ) -> Dict[int, Dict[str, np.ndarray]]:
        """Decode requested `video_ids` from a 3x3 stitched MP4 in one sequential pass.

        Returns:
            Mapping `video_id -> {cam_name: BGR uint8 ndarray (512, 1024, 3)}`.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Stitched MP4 does not exist: {video_path}")

        wanted = sorted(set(int(v) for v in video_ids))
        if not wanted:
            return {}

        for cname in camera_names:
            if cname not in self.cam_grid:
                raise KeyError(f"Unknown camera '{cname}'. Available: {list(self.cam_grid.keys())}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV failed to open video: {video_path}")

        result: Dict[int, Dict[str, np.ndarray]] = {}
        max_vid = wanted[-1]
        wanted_set = set(wanted)
        cur_vid = 0
        try:
            while cur_vid <= max_vid:
                ok, stitched = cap.read()
                if not ok or stitched is None:
                    break
                if cur_vid in wanted_set:
                    cell_h = stitched.shape[0] // self.grid_rows
                    cell_w = stitched.shape[1] // self.grid_cols
                    cams_dict: Dict[str, np.ndarray] = {}
                    for cname in camera_names:
                        r, c = self.cam_grid[cname]
                        crop = stitched[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w].copy()
                        cams_dict[cname] = crop
                    result[cur_vid] = cams_dict
                cur_vid += 1
        finally:
            cap.release()

        missing = [v for v in wanted if v not in result]
        if missing:
            raise RuntimeError(f"Failed to decode video_ids {missing} from {video_path}")
        return result
