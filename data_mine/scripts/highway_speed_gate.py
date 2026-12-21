"""Share the LMDB peak-speed candidate scan between the two highway screens."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
from itertools import zip_longest
import json
import math
from pathlib import Path

from clip_tagger.lmdb_loader import LMDBClipDataset


DEFAULT_SPEED_MPS = 18.0
EXCLUDED_ROAD_TAG = "urban_main_road"
SPEED_BASIS = "Maximum adjacent-frame planar displacement divided by its LMDB timestamp difference."
CACHE_VERSION = 1
BATCH_SIZE = 256


def tag_files(tags_dir):
    return sorted(tags_dir.glob("node*_gpu*/clip_tags.jsonl"))


def read_tag_rows(files):
    rows = {}
    total = 0
    for path in files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                total += 1
                row = json.loads(line)
                if clip_id := row.get("clip_id"):
                    rows.setdefault(clip_id, row)
    return rows, total


def mounted_lmdb_path(directory):
    path = Path(directory)
    prefix = Path("/mnt/cpfs_a800_large/dataset")
    if not (path / "data.mdb").is_file() and path.is_relative_to(prefix):
        path = Path("/mnt/data/dataset/upm_lmdb") / path.relative_to(prefix)
    return path


def peak_speed(dataset, txn, start, end):
    if start >= end:
        return None
    previous = None
    maximum = 0.0
    for index in range(start, end + 1):
        frame = dataset.decode_frame(index, txn)
        try:
            matrix = frame["calibration"]["ego"]["ego2global"]
            x, y = float(matrix[0][3]), float(matrix[1][3])
            timestamp = int(frame["tokens"]["timestamp"])
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if previous is not None:
            px, py, pt = previous
            elapsed = (timestamp - pt) / 1e9
            if elapsed <= 0:
                return None
            maximum = max(maximum, math.hypot(x - px, y - py) / elapsed)
        previous = x, y, timestamp
    return maximum if math.isfinite(maximum) else None


def scan_batch(directory, scenes):
    dataset = LMDBClipDataset(str(directory), readahead=True)
    try:
        with dataset.env.begin() as txn:
            return {cid: peak_speed(dataset, txn, start, end) for cid, start, end in scenes}
    finally:
        dataset.close()


def signature(path):
    metadata = path.stat()
    return [str(path.resolve()), metadata.st_size, metadata.st_mtime_ns]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def speed_candidates(rows, sources, indexes, cache, workers, threshold):
    """Return tagged candidates plus a coverage summary, resuming completed speed batches."""
    statuses = {}
    remaining = set()
    for clip_id, row in rows.items():
        if EXCLUDED_ROAD_TAG in (row.get("road_type") or []):
            statuses[clip_id] = "urban_main_road_excluded"
        else:
            remaining.add(clip_id)

    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        batches_by_index = []
        lmdb_files = []
        for path in indexes:
            index = json.loads(path.read_text(encoding="utf-8"))
            directory = mounted_lmdb_path(index["lmdb_dir"])
            scenes = []
            for scene in index["scenes"]:
                if (cid := scene["clip_id"]) in remaining:
                    remaining.remove(cid)
                    scenes.append((cid, scene["start_lmdb_idx"], scene["end_lmdb_idx"]))
            if not scenes:
                continue
            lmdb_files.append(signature(directory / "data.mdb"))
            scenes.sort(key=lambda entry: entry[1])
            batches_by_index.append([
                (f"{path.stem}.{offset}.json", directory, scenes[offset:offset + BATCH_SIZE])
                for offset in range(0, len(scenes), BATCH_SIZE)
            ])
        jobs = [job for group in zip_longest(*batches_by_index) for job in group if job]
        plan = {"version": CACHE_VERSION, "batch_size": BATCH_SIZE, "labels": [signature(p) for p in sources],
                "indexes": [signature(p) for p in indexes], "lmdb": lmdb_files}
        plan_path = cache / "plan.json"
        if plan_path.is_file():
            if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
                raise ValueError(f"Speed gate inputs changed. Use a fresh cache directory: {cache}")
        else:
            write_json(plan_path, plan)

        speeds = {}
        pending = []
        for name, directory, scenes in jobs:
            path = cache / name
            if path.is_file():
                batch = json.loads(path.read_text(encoding="utf-8"))
                if batch.keys() != {entry[0] for entry in scenes}:
                    raise ValueError(f"Incomplete speed checkpoint: {path}")
                speeds.update(batch)
            else:
                pending.append((path, directory, scenes))
        total = len(rows) - len(statuses) - len(remaining)
        print(f"Peak-speed scan: {len(speeds)}/{total} clips available from cache.", flush=True)
        if pending:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                tasks = {pool.submit(scan_batch, directory, scenes): path for path, directory, scenes in pending}
                for i, task in enumerate(as_completed(tasks), 1):
                    result = task.result()
                    write_json(tasks[task], result)
                    speeds.update(result)
                    if i % 4 == 0 or i == len(tasks):
                        print(f"Peak-speed scan: {len(speeds)}/{total} clips.", flush=True)

        statuses.update((cid, "missing_scene_index") for cid in remaining)
        candidates = {}
        for cid, speed in speeds.items():
            if speed is None:
                statuses[cid] = "invalid_motion"
            elif speed <= threshold:
                statuses[cid] = "not_above_threshold"
            else:
                statuses[cid] = "eligible"
        for cid, row in rows.items():
            if statuses[cid] == "eligible":
                candidates[cid] = dict(row, peak_speed_mps=speeds[cid])
        summary = {"threshold_mps": threshold, "comparison": ">", "excluded_road_type": EXCLUDED_ROAD_TAG,
                   "speed_basis": SPEED_BASIS, "clip_counts": dict(Counter(statuses.values())),
                   "cache_dir": str(cache.resolve())}
        write_json(cache / "summary.json", summary)
    return candidates, summary
