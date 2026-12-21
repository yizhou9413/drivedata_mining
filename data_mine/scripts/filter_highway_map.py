#!/usr/bin/env python3
"""Screen highway clips by peak speed, heading shape and trajectory curvature."""
import argparse
from bisect import bisect_left
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from clip_tagger.lmdb_loader import LMDBClipDataset
from highway_speed_gate import DEFAULT_SPEED_MPS, read_tag_rows, speed_candidates, tag_files

MAP_CATEGORIES = ("lane", "curb")
ROAD_CLASSES = ("straight", "gentle_curve", "sharp_curve")
ROAD_CLASS_LABELS = {"straight": "直道", "gentle_curve": "缓弯", "sharp_curve": "急弯"}
STRAIGHT_LIMIT = 0.0005
SHARP_LIMIT = 0.002
DEFAULT_HEADING_EXCURSION_DEG = 1.4
DEFAULT_HEADING_RECOVERY_RATIO = 0.75
HEADING_MAX_DURATION_S = 12.0
HEADING_MIN_ARM_S = 1.0
HEADING_MIN_DIRECTION_RATIO = 0.75
HEADING_MAX_STEP_SHARE = 0.80
HEADING_MEDIAN_HALF_WINDOW_S = 0.25
EXCLUDED_ROAD_STRUCTURES = {
    "curve_bend", "intersection_crossroads", "lane_split_or_merge",
    "ramp_split_diverge", "roundabout", "t_junction",
}
EXCLUDED_EGO_MANEUVERS = {
    "detour_around_obstacle", "exit_to_ramp", "lane_change_left", "lane_change_right",
    "merge_onto_mainline", "stop_or_creeping", "turn_left", "turn_right",
}
REQUIRED_TAGS = {
    "road_type": "highway_expressway", "road_structure": "straight", "ego_maneuver": "go_straight",
}


def matches_highway_tags(row):
    return (
        row.get("parse_ok") is True
        and all(tag in (row.get(field) or []) for field, tag in REQUIRED_TAGS.items())
        and EXCLUDED_ROAD_STRUCTURES.isdisjoint(row.get("road_structure") or [])
        and EXCLUDED_EGO_MANEUVERS.isdisjoint(row.get("ego_maneuver") or [])
    )


def load_candidates(input_jsonl, tags_dir):
    files = [input_jsonl] if input_jsonl is not None else sorted(tags_dir.glob("node*_gpu*/clip_tags.jsonl"))
    if not files:
        raise ValueError(f"No clip tag shards in {tags_dir}")
    candidates = {}
    scanned = 0
    for path in files:
        with path.open(encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                row = json.loads(line)
                scanned += 1
                if input_jsonl is not None or matches_highway_tags(row):
                    candidates.setdefault(row["clip_id"], row)
    return candidates, files, scanned


def full_video_event_frames(frame_count):
    """Return the inclusive, zero-based boundaries of a full-clip event."""
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("A full-clip event requires a positive total_video_frames")
    return {"start_frame": 0, "end_frame": frame_count - 1}


def video_frame_timestamp(timestamps, video_id):
    """Use LMDB timestamps directly when available and estimate missing video frames."""
    if video_id in timestamps:
        return timestamps[video_id]
    if len(timestamps) < 2:
        return None
    known = sorted(timestamps)
    pos = bisect_left(known, video_id)
    if 0 < pos < len(known):
        left, right = known[pos - 1], known[pos]
        step = (timestamps[right] - timestamps[left]) / (right - left)
        anchor = left
    else:
        step = median((timestamps[b] - timestamps[a]) / (b - a) for a, b in zip(known, known[1:]))
        anchor = known[0] if pos == 0 else known[-1]
    return timestamps[anchor] + round((video_id - anchor) * step)


def event_timestamps(timestamps, start_frame, end_frame):
    return {
        "video_start_timestamp_ns": video_frame_timestamp(timestamps, 0),
        "start_timestamp_ns": video_frame_timestamp(timestamps, start_frame),
        "end_timestamp_ns": video_frame_timestamp(timestamps, end_frame),
    }


def span_record(row, scenario, reason, *, event=None, sub_type=None, sub_type_zh=None, error=None):
    """Add the turn_spans.jsonl fields while retaining the clip's tags and evidence."""
    event = event or {}
    start, end = event.get("start_frame"), event.get("end_frame")
    count = row.get("total_video_frames")
    count = count if type(count) is int and count > 0 else None
    span_ok = type(start) is int and type(end) is int and 0 <= start <= end and (count is None or end < count)
    start_ts = event.get("start_timestamp_ns") if span_ok else None
    end_ts = event.get("end_timestamp_ns") if span_ok else None
    origin = event.get("video_start_timestamp_ns")
    record = {
        "clip_id": row["clip_id"],
        "scene_token": row.get("scene_token") or "",
        "video_path": row.get("video_path") or "",
        "num_frames": count,
        "span_ok": span_ok,
        "start_video_id": start if span_ok else None,
        "end_video_id": end if span_ok else None,
        "cross_video_id": event.get("crossing_frame") if span_ok else None,
        "start_timestamp_ns": start_ts,
        "end_timestamp_ns": end_ts,
        "start_t_sec": round((start_ts - origin) / 1e9, 3) if start_ts is not None and origin is not None else None,
        "end_t_sec": round((end_ts - origin) / 1e9, 3) if end_ts is not None and origin is not None else None,
        "reason": reason,
        "error": error or row.get("error") or None,
        "scenario": scenario,
        "sub_type": sub_type,
        "sub_type_zh": sub_type_zh,
    }
    record.update((key, value) for key, value in row.items() if key not in record)
    return record


def heading_excursion(time, relative_yaw, min_excursion_deg, recovery_ratio):
    """Detect a local rise and return, or its sign-reversed trough."""
    raw = np.rad2deg(relative_yaw)
    offset = HEADING_MEDIAN_HALF_WINDOW_S
    heading = np.median(
        [np.interp(time - offset, time, raw), raw, np.interp(time + offset, time, raw)], axis=0
    )
    steps = np.abs(np.diff(heading))
    variation = np.r_[0.0, np.cumsum(steps)]
    turning = np.flatnonzero(
        ((heading[1:-1] >= heading[:-2]) & (heading[1:-1] >= heading[2:])
         & ((heading[1:-1] > heading[:-2]) | (heading[1:-1] > heading[2:])))
        | ((heading[1:-1] <= heading[:-2]) & (heading[1:-1] <= heading[2:])
           & ((heading[1:-1] < heading[:-2]) | (heading[1:-1] < heading[2:])))
    ) + 1

    for apex in turning:
        apex_time = time[apex]
        left_bound = time.searchsorted(apex_time - HEADING_MAX_DURATION_S + HEADING_MIN_ARM_S)
        right_bound = time.searchsorted(apex_time + HEADING_MAX_DURATION_S - HEADING_MIN_ARM_S, side="right")
        if left_bound >= apex or right_bound <= apex + 1:
            continue
        left = np.arange(left_bound, apex)
        right = np.arange(apex + 1, right_bound)
        sign = 1 if heading[apex] >= heading[apex - 1:apex + 2].max() else -1
        rise = sign * (heading[apex] - heading[left])
        fall = sign * (heading[apex] - heading[right])
        max_left_step = np.maximum.accumulate(steps[left_bound:apex][::-1])[::-1]
        max_right_step = np.maximum.accumulate(steps[apex:right_bound - 1])
        left_ok = (
            (apex_time - time[left] >= HEADING_MIN_ARM_S)
            & (rise >= min_excursion_deg)
            & (rise >= HEADING_MIN_DIRECTION_RATIO * (variation[apex] - variation[left]))
            & (max_left_step <= HEADING_MAX_STEP_SHARE * rise)
        )
        right_ok = (
            (time[right] - apex_time >= HEADING_MIN_ARM_S)
            & (fall >= min_excursion_deg)
            & (fall >= HEADING_MIN_DIRECTION_RATIO * (variation[right] - variation[apex]))
            & (max_right_step <= HEADING_MAX_STEP_SHARE * fall)
        )
        rise, fall = rise[left_ok, None], fall[None, right_ok]
        duration = time[right[right_ok]][None, :] - time[left[left_ok]][:, None]
        recovered = np.minimum(rise, fall) >= recovery_ratio * np.maximum(rise, fall)
        if np.any(recovered & (duration <= HEADING_MAX_DURATION_S)):
            return "heading_single_peak" if sign == 1 else "heading_single_trough"
    return None


def _has_lane_change_trajectory(xy, time, headings):
    """Lazily run the lane-change trajectory detector to keep straight hits disjoint."""
    script_dir = str(Path(__file__).resolve().parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    from filter_highway_straight_lane_change import has_lane_change_trajectory
    return has_lane_change_trajectory(xy, time, headings)


def motion_labels(poses, start, speed_threshold, min_excursion_deg, recovery_ratio):
    """Use actual frame timestamps and adjacent planar ego poses."""
    if len(poses) < 2:
        return "invalid_motion", None
    timestamps, x, y, headings = zip(*poses)
    dt = np.diff(np.asarray(timestamps, dtype=np.int64)) / 1e9
    if np.any(dt <= 0) or not np.all(np.isfinite([x, y, headings])):
        return "invalid_motion", None
    distance = np.hypot(np.diff(x), np.diff(y))
    max_speed = float(np.max(distance / dt))
    if max_speed <= speed_threshold:
        return "below_speed", None

    relative = np.unwrap(headings) - headings[0]
    time = (np.asarray(timestamps, dtype=np.int64) - timestamps[0]) / 1e9
    exclusion = heading_excursion(time, relative, min_excursion_deg, recovery_ratio)
    if exclusion:
        return exclusion, None
    xy = np.column_stack((x, y))
    if _has_lane_change_trajectory(xy, time, np.asarray(headings, dtype=float)):
        return "lane_change_trajectory", None
    moving = distance > 0
    if not moving.any():
        return "invalid_motion", None
    gradient = np.full(len(distance), np.nan)
    np.divide(np.abs(np.diff(relative)), distance, out=gradient, where=moving)
    classes = np.searchsorted([STRAIGHT_LIMIT, SHARP_LIMIT], gradient, side="right")
    classes[~moving] = -1
    segments = []
    distance_by_class = dict.fromkeys(ROAD_CLASSES, 0.0)
    boundaries = np.r_[0, np.flatnonzero(np.diff(classes)) + 1, len(classes)]
    for i, j in zip(boundaries[:-1], boundaries[1:]):
        if classes[i] == -1:
            continue
        label = ROAD_CLASSES[classes[i]]
        length = float(distance[i:j].sum())
        distance_by_class[label] += length
        segments.append({
            "road_class": label, "start_lmdb_frame_index": start + int(i),
            "end_lmdb_frame_index": start + int(j), "distance_m": length,
        })
    dominant = max(reversed(ROAD_CLASSES), key=distance_by_class.get)
    return "matched", {
        "max_speed_mps": max_speed,
        "road_class": dominant,
        "distance_m_by_road_class": distance_by_class,
        "max_heading_gradient_rad_per_m": float(np.max(gradient[moving])),
        "road_segments": segments,
    }


def inspect_motion(dataset, txn, start, end, frame_count, motion_thresholds):
    poses = []
    timestamps = {}
    for index in range(start, end + 1):
        frame = dataset.decode_frame(index, txn)
        try:
            mat = frame["calibration"]["ego"]["ego2global"]
            stamp = int(frame["tokens"]["timestamp"])
            poses.append((stamp, float(mat[0][3]), float(mat[1][3]),
                          math.atan2(mat[1][0], mat[0][0])))
        except (KeyError, IndexError, TypeError, ValueError, OverflowError):
            return "invalid_motion", None
        video = (frame.get("sensor") or {}).get("video_info") or {}
        video_id = video.get("video_id")
        if video_id is None and frame_count == end - start + 1:
            video_id = index - start
        if type(video_id) is int and video_id >= 0:
            timestamps[video_id] = stamp
    outcome, evidence = motion_labels(poses, start, *motion_thresholds)
    if evidence is not None:
        event = full_video_event_frames(frame_count)
        event.update(event_timestamps(timestamps, event["start_frame"], event["end_frame"]))
        evidence["event"] = event
    return outcome, evidence


def map_evidence(dataset, txn, start, end, sample_frames):
    if sample_frames == 1:
        indices = [(start + end + 1) // 2]
    else:
        indices = sorted({round(start + i * (end - start) / (sample_frames - 1))
                          for i in range(sample_frames)})
    for index in indices:
        frame = dataset.decode_frame(index, txn)
        map_gt = (frame.get("ground_truth") or {}).get("map") or {}
        front = (map_gt.get("annos") or {}).get("CAMERA_FRONT_WIDE") or {}
        categories = sorted({
            item["category"] for item in front.get("ego_annos") or []
            if item.get("category") in MAP_CATEGORIES and has_polyline(item)
        })
        if categories:
            return {"categories": categories, "lmdb_frame_index": index,
                    "clip_lmdb_frame_offset": index - start, "gt_valid": map_gt.get("gt_valid")}
    return None


def scan_chunk(lmdb_dir, scenes, sample_frames, motion_thresholds):
    dataset = LMDBClipDataset(str(lmdb_dir), readahead=motion_thresholds is not None)
    hits = {}
    outcomes = Counter()
    try:
        with dataset.env.begin() as txn:
            for clip_id, start, end, frame_count in scenes:
                if motion_thresholds is None:
                    evidence = map_evidence(dataset, txn, start, end, sample_frames)
                    if evidence is None:
                        outcomes["no_map"] += 1
                        continue
                    hits[clip_id] = {"map_evidence": evidence}
                    outcomes["matched"] += 1
                    continue
                outcome, motion = inspect_motion(dataset, txn, start, end, frame_count, motion_thresholds)
                outcomes[outcome] += 1
                if outcome == "matched":
                    hits[clip_id] = {"motion_evidence": motion}
    finally:
        dataset.close()
    return hits, outcomes


def has_polyline(item):
    points = item.get("polyline3d") or []
    try:
        coordinates = {(float(point["x"]), float(point["y"])) for point in points}
    except (KeyError, TypeError, ValueError):
        return False
    return len({(x, y) for x, y in coordinates if math.isfinite(x) and math.isfinite(y)}) >= 2


def _atomic_write_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _atomic_write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(kind=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input-jsonl", type=Path, help="Previously screened candidates.")
    inputs.add_argument("--tags-dir", type=Path, help="Upstream node/gpu shards.")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-frames", type=int, default=1, help="Frames per clip for --map-only. One uses its midpoint.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-peak-speed-mps", type=float, default=DEFAULT_SPEED_MPS,
                        help="Require peak speed strictly above this value.")
    parser.add_argument("--speed-cache-dir", type=Path,
                        help="Resume or share the peak-speed scan with highway lane change.")
    parser.add_argument("--heading-min-excursion-deg", type=float, default=DEFAULT_HEADING_EXCURSION_DEG)
    parser.add_argument("--heading-min-recovery-ratio", type=float, default=DEFAULT_HEADING_RECOVERY_RATIO)
    parser.add_argument("--map-only", action="store_true", help="Run the standalone map utility for other scenarios.")
    args = parser.parse_args()
    if not math.isfinite(args.min_peak_speed_mps) or args.min_peak_speed_mps < 0:
        parser.error("Speed threshold must be finite and nonnegative")
    if not math.isfinite(args.heading_min_excursion_deg) or args.heading_min_excursion_deg <= 0:
        parser.error("Heading excursion must be finite and positive")
    if not 0 < args.heading_min_recovery_ratio <= 1:
        parser.error("Heading recovery ratio must be in (0, 1]")
    motion_thresholds = None if args.map_only else (
        args.min_peak_speed_mps, args.heading_min_excursion_deg, args.heading_min_recovery_ratio,
    )
    target_dir = args.output_dir / "highway_go_straight" if kind and not args.map_only else args.output_dir
    if min(args.sample_frames, args.workers) < 1 or target_dir.exists():
        parser.error("Use positive sample and worker counts and a fresh output directory")
    indexes = sorted(args.index_dir.glob("*_scene_index.json"))
    if not indexes:
        parser.error(f"No scene indexes in {args.index_dir}")
    speed_gate = None
    if args.map_only:
        candidates, input_files, input_rows = load_candidates(args.input_jsonl, args.tags_dir)
    else:
        input_files = [args.input_jsonl] if args.input_jsonl is not None else tag_files(args.tags_dir)
        if not input_files:
            parser.error(f"No clip tag shards in {args.tags_dir}")
        tagged, input_rows = read_tag_rows(input_files)
        candidates, speed_gate = speed_candidates(
            tagged, input_files, indexes, args.speed_cache_dir or (args.output_dir / "highway_speed_gate"),
            args.workers, args.min_peak_speed_mps,
        )
    print(f"Loaded {len(candidates)} candidates from {input_rows} rows in {len(input_files)} files.", flush=True)
    remaining = set(candidates)
    chunks = []
    for path in indexes:
        index = json.loads(path.read_text())
        scenes = []
        for scene in index["scenes"]:
            clip_id = scene["clip_id"]
            if clip_id in remaining:
                remaining.remove(clip_id)
                scenes.append((clip_id, scene["start_lmdb_idx"], scene["end_lmdb_idx"],
                               candidates[clip_id].get("total_video_frames")))
        if not scenes:
            continue
        directory = Path(index["lmdb_dir"])
        if not directory.is_dir():
            directory = Path("/mnt/data/dataset/upm_lmdb") / directory.relative_to("/mnt/cpfs_a800_large/dataset")
        scenes.sort(key=lambda s: s[1])
        chunk_size = 25 if motion_thresholds is not None else 300
        chunks.extend((path.name, directory, scenes[i:i + chunk_size])
                      for i in range(0, len(scenes), chunk_size))
    out_dir = args.output_dir / "highway_go_straight" if kind and not args.map_only else args.output_dir
    hits_name = "hits.jsonl" if out_dir != args.output_dir else "clip_tags.jsonl"
    summary_name = "summary.json" if out_dir != args.output_dir else "filter_summary.json"
    hits = {}
    scanned = 0
    by_index = {}
    outcomes = Counter()
    evidence_key = "map_evidence" if args.map_only else "motion_evidence"

    def publish(status):
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        categories = Counter()
        road_classes = Counter()
        for clip_id, row in candidates.items():
            if clip_id not in hits:
                continue
            evidence = hits[clip_id]
            if args.map_only:
                categories.update(["+".join(evidence["map_evidence"]["categories"])])
                records.append(dict(row, **evidence))
            else:
                motion = evidence["motion_evidence"]
                road_class = motion["road_class"]
                label = ROAD_CLASS_LABELS[road_class]
                road_classes[road_class] += 1
                record = span_record(row, "highway_go_straight", f"通过高速直行筛选，轨迹主标签为{label}。",
                                     event=motion["event"], sub_type=road_class, sub_type_zh=label)
                record["event_frames"] = dict(full_video_event_frames(record["num_frames"]), key_frame=None)
                records.append(dict(record, **evidence))
        _atomic_write_jsonl(out_dir / hits_name, records)
        summary = {"input_source": str(args.input_jsonl or args.tags_dir), "input_files": len(input_files),
                   "input_rows": input_rows, "candidate_clips": len(candidates),
                   "scanned_clips": scanned, "matched_clips": len(hits),
                   "missing_scene_index": sorted(remaining), "by_index": by_index,
                   "outcomes": dict(outcomes)}
        if out_dir != args.output_dir:
            summary.update(status=status, kind="highway_go_straight", hits=len(hits),
                           processed=scanned, eligible=len(candidates))
        if args.map_only:
            summary.update(sample_frames_per_clip=args.sample_frames,
                           map_source="ground_truth.map.annos.CAMERA_FRONT_WIDE.ego_annos",
                           rule="At least one sampled frame has a drawable lane or curb polyline.",
                           matched_categories=dict(categories))
        if args.map_only and args.tags_dir is not None:
            summary["tag_rule"] = {
                "parse_ok": True, "required_tags": REQUIRED_TAGS,
                "exclude_road_structure": sorted(EXCLUDED_ROAD_STRUCTURES),
                "exclude_ego_maneuver": sorted(EXCLUDED_EGO_MANEUVERS),
            }
        if not args.map_only:
            summary["speed_gate"] = speed_gate
            summary["motion_rule"] = {
                "min_peak_speed_mps": args.min_peak_speed_mps,
                "peak_speed_comparison": ">",
                "speed_basis": "Planar displacement / actual timestamp difference for all adjacent LMDB frames.",
                "heading_gradient_basis": "Absolute unwrapped relative heading change / planar step distance.",
                "straight_below_rad_per_m": STRAIGHT_LIMIT, "sharp_at_or_above_rad_per_m": SHARP_LIMIT,
                "clip_road_class": "Largest traveled distance, with tighter class taking ties.",
            }
            summary["heading_exclusion_rule"] = {
                "min_excursion_deg_each_side": args.heading_min_excursion_deg,
                "min_shorter_to_longer_excursion_ratio": args.heading_min_recovery_ratio,
                "max_duration_s": HEADING_MAX_DURATION_S, "min_duration_each_side_s": HEADING_MIN_ARM_S,
                "min_direction_ratio": HEADING_MIN_DIRECTION_RATIO,
                "max_single_step_share": HEADING_MAX_STEP_SHARE,
                "median_half_window_s": HEADING_MEDIAN_HALF_WINDOW_S,
                "exclude_lane_change_trajectory": True,
            }
            summary["event_span"] = "Full video, inclusive zero-based frames 0 through total_video_frames - 1."
            summary["road_classes"] = {key: road_classes[key] for key in ROAD_CLASSES}
        _atomic_write_json(out_dir / summary_name, summary)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(scan_chunk, directory, scenes, args.sample_frames, motion_thresholds): (name, len(scenes))
                 for name, directory, scenes in chunks}
        for task in as_completed(tasks):
            name, count = tasks[task]
            chunk_hits, chunk_outcomes = task.result()
            outcomes.update(chunk_outcomes)
            hits.update(chunk_hits)
            for item in chunk_hits.values():
                item[evidence_key]["scene_index"] = name
            source_stats = by_index.setdefault(name, {"scanned": 0, "matched": 0})
            source_stats["scanned"] += count
            source_stats["matched"] += len(chunk_hits)
            scanned += count
            if scanned % 250 < count or scanned == len(candidates) - len(remaining):
                print(f"Scanned {scanned}/{len(candidates)}; matched {len(hits)}", flush=True)
                if out_dir != args.output_dir and scanned % 1000 < count:
                    publish("running")
    publish("complete")
    print(f"Saved {len(hits)} matched clips to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
