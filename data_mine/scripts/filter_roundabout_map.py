#!/usr/bin/env python3
"""Select roundabout clips using LMDB map geometry and a bounded heading gradient."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import fcntl
from itertools import chain, combinations, zip_longest
import json
import math
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from clip_tagger.lmdb_loader import LMDBClipDataset
from filter_highway_map import _atomic_write_json, _atomic_write_jsonl, event_timestamps, full_video_event_frames, span_record

DEFAULT_MAX_GRADIENT = 0.1
DEFAULT_SMOOTHING_SECONDS = 0.25
EVENT_DEFAULTS = {
    "enter_gradient": 0.007,
    "enter_seconds": 0.5,
    "lead_seconds": 2.5,
    "exit_gradient": 0.007,
    "tail_seconds": 0.5,
    "tail_distance_m": 10.0,
    "min_tail_seconds": 0.5,
    "max_tail_seconds": 2.5,
    "tail_step_seconds": 0.5,
}
SUMMARY_EXCLUSION = "高架桥"
GEOMETRY_RULE = {
    "version": 4,
    "fit_radius_range_m": [2.5, 50.0],
    "max_relative_radial_error": 0.085,
    "max_relative_radial_peak_error": 0.14,
    "max_straight_run_radius_ratio": 0.55,
    "max_straight_length_fraction": 0.35,
    "closed_sweep_deg": 285.0,
    "max_endpoint_gap_m": 1.5,
    "arc_min_sweep_deg": 145.0,
    "pair_long_arc_min_sweep_deg": 175.0,
    "pair_both_open_long_arc_min_sweep_deg": 215.0,
    "pair_min_overlap_deg": 100.0,
    "pair_radius_gap_range_m": [1.5, 13.0],
    "pair_center_gap_base_m": 1.8,
    "pair_center_gap_relative": 0.12,
    "path_max_polyline_distance_m": 8.0,
    "opening_endpoint_tolerance_m": 3.0,
    "opening_min_straight_length_m": 2.0,
    "opening_straight_direction_tolerance_deg": 5.0,
    "opening_straight_max_deviation_m": 0.25,
    "opening_min_turn_deg": 3.0,
    "min_straight_chord_sagitta_m": 0.35,
}
MAP_FIELDS = (
    "ground_truth.map", "ground_truth.map_gt", "ground_truth.gt.map", "ground_truth.gt.map_gt",
    "map_gt", "map_gt.map", "gt.map", "gt.map_gt", "ground_truth.gt", "gt", "map",
)
METHOD_ORDER = {"centerline_cycle": 0, "concentric_arcs": 1}
MAP_METHOD_LABELS = {"centerline_cycle": "中心线拓扑成环", "concentric_arcs": "相邻同心圆弧"}
EVENT_REASONS = {
    "matched": "通过环岛地图几何筛选，已定位进出环岛的区间。",
    "no_entry": "未检测到持续转向，使用视频首帧和末帧作为事件区间。",
    "no_exit": "已定位事件起点，使用视频末帧作为事件终点。",
    "invalid_video": "视频不可读或缺少有效帧数。",
    "invalid_motion": "位姿或视频帧对齐不可用。",
    "missing_motion_index": "缺少用于定位环岛区间的场景索引。",
}


@dataclass
class MapArc:
    category: str
    instance_ids: tuple
    center: np.ndarray
    radius: float
    sweep: float
    radial_error: float
    peak_radial_error: float
    endpoint_gap: float
    angles: tuple
    direction: float
    polylines: tuple


def video_capture_rate(source):
    match = re.search(r"_(\d+)hz\.mp4$", source.name)
    if not match or int(match[1]) == 0:
        raise ValueError(f"Missing capture rate in {source.name}")
    return int(match[1])


def read_heading_motion(dataset, txn, scene, *, smoothing_seconds, count=None, rate=None, video_name=None):
    indices = np.arange(scene["start_lmdb_idx"], scene["end_lmdb_idx"] + 1)
    if len(indices) < 2:
        return None
    poses, timestamps, video_ids = [], [], []
    try:
        for index in indices:
            frame = dataset.decode_frame(int(index), txn)
            poses.append(frame["calibration"]["ego"]["ego2global"])
            timestamps.append(int(frame["tokens"]["timestamp"]))
            video_info = (frame.get("sensor") or {}).get("video_info") or {}
            if video_name is not None and Path(video_info.get("video_path") or "").name != video_name:
                return None
            video_ids.append(video_info.get("video_id"))
        poses = np.asarray(poses, dtype=float)
        time = (np.asarray(timestamps, dtype=np.int64) - timestamps[0]) / 1e9
        if count == len(indices) or (count is None and all(frame is None for frame in video_ids)):
            video_ids = [i if frame is None else frame for i, frame in enumerate(video_ids)]
        video_ids = np.asarray(video_ids, dtype=int)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if poses.shape != (len(indices), 4, 4) or not np.isfinite(poses).all() or np.any(np.diff(time) <= 0):
        return None
    if video_ids[0] < 0 or (count is not None and video_ids[-1] >= count) or np.any(np.diff(video_ids) <= 0):
        return None

    heading = np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0]))
    # Smooth the unwrapped angles in radians on the actual pose timestamps.
    scaled_time = (time[:, None] - time) / smoothing_seconds
    weights = np.where(np.abs(scaled_time) <= 3, np.exp(-0.5 * scaled_time ** 2), 0)
    heading = np.einsum("ij,j->i", weights, heading) / weights.sum(axis=1)
    heading -= heading[0]
    distance = np.linalg.norm(np.diff(poses[:, :2, 3], axis=0), axis=1)
    dt = np.diff(time)
    frame_steps = np.diff(video_ids)
    nominal_dt = 1 / rate if rate else np.median(dt / frame_steps)
    continuous = (frame_steps == 1) & (dt <= 1.5 * nominal_dt)
    speed = np.full(len(distance), np.nan)
    np.divide(distance, dt, out=speed, where=continuous & (dt > 0))
    gradient = np.full(len(distance), np.nan)
    np.divide(np.abs(np.diff(heading)), distance, out=gradient, where=continuous & (distance > 1e-3))
    return {"indices": indices, "poses": poses, "time": time, "video_ids": video_ids,
            "timestamps": timestamps, "speed": speed,
            "heading": heading, "gradient": gradient, "video_rate_fps": rate or float(1 / nominal_dt)}


def gradient_outcome(motion, limit):
    if motion is None or not np.isfinite(motion["gradient"]).any():
        return "invalid_motion", None
    peak_index = int(np.nanargmax(motion["gradient"]))
    peak = float(motion["gradient"][peak_index])
    evidence = {
        "max_heading_gradient_rad_per_m": peak,
        "peak_start_lmdb_frame_index": int(motion["indices"][peak_index]),
        "peak_end_lmdb_frame_index": int(motion["indices"][peak_index + 1]),
    }
    return ("above_max_gradient" if peak > limit else "matched"), evidence


def complete_event_boundaries(event, count, rate=None, timestamps=None):
    for field, boundary in full_video_event_frames(count).items():
        side = field.removesuffix("_frame")
        missing = event.get(field) is None
        event[f"{side}_fallback_to_video"] = missing
        if missing:
            event[field] = boundary
        if rate is not None:
            event[f"{side}_video_time_sec"] = event[field] / rate
    if timestamps is not None:
        event.update(event_timestamps(timestamps, event["start_frame"], event["end_frame"]))
    return event


def estimate_exit_speed_mps(motion, exit_index):
    """Estimate local vehicle speed (m/s) around the roundabout exit."""
    speed = motion.get("speed")
    if speed is None or not len(speed):
        return None
    time = motion["time"]
    exit_t = time[exit_index]
    # Use a +/- 0.5s window around exit_index for a noise-resistant speed estimate.
    mid_t = 0.5 * (time[:-1] + time[1:])
    window = (np.abs(mid_t - exit_t) <= 0.5) & np.isfinite(speed)
    if np.any(window):
        return float(np.median(speed[window]))
    finite = np.flatnonzero(np.isfinite(speed))
    if not len(finite):
        return None
    nearest = finite[int(np.argmin(np.abs(finite - min(exit_index, len(speed) - 1))))]
    return float(speed[nearest])


def quantize_tail_seconds(seconds, step, min_tail, max_tail):
    """Quantize tail duration to a multiple of step (e.g. 0.5s) within [min_tail, max_tail]."""
    if step <= 0:
        return float(np.clip(seconds, min_tail, max_tail))
    min_units = math.ceil(min_tail / step - 1e-9)
    max_units = math.floor(max_tail / step + 1e-9)
    units = round(seconds / step)
    if min_units <= max_units:
        units = max(min_units, min(max_units, units))
    return round(units * step, 6)


def adaptive_tail_seconds(exit_speed_mps, rules):
    """Compute post-exit tail duration from exit speed, quantized to multiples of tail_step_seconds."""
    step = float(rules.get("tail_step_seconds", 0.5))
    min_tail = float(rules["min_tail_seconds"])
    max_tail = float(rules["max_tail_seconds"])
    tail_distance = rules.get("tail_distance_m", 0.0)
    if tail_distance <= 0 or exit_speed_mps is None or not math.isfinite(exit_speed_mps):
        return quantize_tail_seconds(float(rules["tail_seconds"]), step, min_tail, max_tail)
    if exit_speed_mps <= 1e-3:
        return quantize_tail_seconds(max_tail, step, min_tail, max_tail)
    return quantize_tail_seconds(tail_distance / exit_speed_mps, step, min_tail, max_tail)


def detect_roundabout_event(motion, count, rules):
    time, gradient, video_ids = (motion[key] for key in ("time", "gradient", "video_ids"))
    rate = motion["video_rate_fps"]
    count = count if count is not None else int(video_ids[-1]) + 1
    timestamps = dict(zip(map(int, video_ids), motion["timestamps"]))
    # Each gradient value covers the interval between successive pose timestamps.
    turning = gradient >= rules["enter_gradient"]
    boundaries = np.flatnonzero(np.diff(np.r_[False, turning, False]))
    turns = [(int(start), int(end)) for start, end in zip(boundaries[::2], boundaries[1::2])
             if time[end] - time[start] >= rules["enter_seconds"] - 1e-9]
    event = {"status": "no_entry", "start_frame": None, "end_frame": None}
    if not turns:
        return complete_event_boundaries(event, count, rate, timestamps)

    first, first_end = turns[0]
    entry_frame = int(video_ids[first])
    requested_start = math.floor(entry_frame - rules["lead_seconds"] * rate + 1e-9)
    start = max(0, requested_start)
    event.update(status="no_exit", start_frame=start, turn_start_frame=entry_frame,
                 start_clipped_to_video=start != requested_start,
                 turn_start_sec=float(time[first]),
                 turn_duration_sec=float(time[first_end] - time[first]))

    # Ignore earlier short straight sections. Find the decline after the final sustained turn.
    last_start, last_end = turns[-1]
    above_exit = np.flatnonzero(gradient[last_start:last_end] > rules["exit_gradient"])
    search_from = last_start + int(above_exit[-1]) + 1 if len(above_exit) else last_end
    below_exit = np.flatnonzero(gradient[search_from:] <= rules["exit_gradient"])
    if not len(below_exit):
        return complete_event_boundaries(event, count, rate, timestamps)
    exit_index = search_from + int(below_exit[0])
    exit_frame = int(video_ids[exit_index])
    exit_speed = estimate_exit_speed_mps(motion, exit_index)
    tail_sec = adaptive_tail_seconds(exit_speed, rules)
    requested_end = math.floor(exit_frame + tail_sec * rate + 1e-9)
    end = min(count - 1, requested_end)
    event.update(status="matched", end_frame=end,
                 end_clipped_to_video=end != requested_end,
                 gradient_drop_frame=exit_frame, gradient_drop_sec=exit_frame / rate,
                 exit_speed_mps=round(exit_speed, 3) if exit_speed is not None else None,
                 tail_seconds_applied=round(tail_sec, 3))
    return complete_event_boundaries(event, count, rate, timestamps)


def polyline_points(annotation):
    try:
        points = np.asarray([(p["x"], p["y"]) for p in (annotation.get("polyline3d") or [])], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    if len(points) < 2 or not np.isfinite(points).all():
        return None
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0, axis=1)]
    return points[keep] if np.count_nonzero(keep) >= 2 else None


def closest_on_segments(points, starts, ends):
    steps = ends - starts
    offset = points[..., None, :] - starts
    lengths_sq = np.sum(steps ** 2, axis=-1)
    along = np.sum(offset * steps, axis=-1)
    np.divide(along, lengths_sq, out=along, where=lengths_sq > 0)
    return starts + np.clip(along, 0, 1)[..., None] * steps


def cross_xy(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def distance_between_segments(a, b):
    a_start, a_end = a[:, 0], a[:, 1]
    b_start, b_end = b[:, 0], b[:, 1]
    a_step = (a_end - a_start)[:, None, :]
    b_step = b_end - b_start
    delta = b_start - a_start[:, None, :]
    denominator = cross_xy(a_step, b_step)
    a_offset = cross_xy(delta, b_step)
    b_offset = cross_xy(delta, a_step)
    intersects = ((denominator != 0) & (a_offset * denominator >= 0) & (b_offset * denominator >= 0) &
                  (np.abs(a_offset) <= np.abs(denominator)) & (np.abs(b_offset) <= np.abs(denominator)))
    if intersects.any():
        return 0.0
    a_points, b_points = a.reshape(-1, 2), b.reshape(-1, 2)
    a_distance = np.linalg.norm(a_points[:, None, :] - closest_on_segments(a_points, b_start, b_end), axis=-1)
    b_distance = np.linalg.norm(b_points[:, None, :] - closest_on_segments(b_points, a_start, a_end), axis=-1)
    return float(min(a_distance.min(), b_distance.min()))


def straight_runs(points):
    min_length = GEOMETRY_RULE["opening_min_straight_length_m"]
    min_alignment = math.cos(math.radians(GEOMETRY_RULE["opening_straight_direction_tolerance_deg"]))
    steps = np.diff(points, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    directions = steps / np.maximum(lengths[:, None], 1e-12)
    first = 0
    for next_step in range(1, len(points)):
        if next_step < len(steps) and directions[first] @ directions[next_step] >= min_alignment:
            continue
        if np.linalg.norm(points[next_step] - points[first]) >= min_length:
            yield first, next_step
        first = next_step


def opening_straight_runs(points):
    """Extract straight runs using chord deviation so small annotation jitter does not shatter straight roads."""
    min_length = GEOMETRY_RULE["opening_min_straight_length_m"]
    max_dev = GEOMETRY_RULE["opening_straight_max_deviation_m"]
    n = len(points)
    first = 0
    while first < n - 1:
        last = first + 1
        while last + 1 < n:
            cand = last + 1
            chord = points[cand] - points[first]
            chord_len = float(np.linalg.norm(chord))
            if chord_len <= 1e-9 or float(chord @ (points[cand] - points[last])) <= 0:
                break
            mid = points[first + 1:cand] - points[first]
            perp = np.abs(cross_xy(mid, chord)) / chord_len
            if float(perp.max()) > max_dev:
                break
            last = cand
        if float(np.linalg.norm(points[last] - points[first])) >= min_length:
            yield first, last
        first = last


def has_polygon_straight_edges(polylines, radius):
    """Reject square or rounded-square shapes that contain long straight sides."""
    max_run_len = GEOMETRY_RULE["max_straight_run_radius_ratio"] * radius
    sig_run_min = max(GEOMETRY_RULE["opening_min_straight_length_m"], 0.35 * radius)
    total_length = 0.0
    straight_length = 0.0
    for points in polylines:
        total_length += float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        for i, j in straight_runs(points):
            run_len = float(np.linalg.norm(points[j] - points[i]))
            if run_len > max_run_len:
                return True
            if run_len >= sig_run_min:
                straight_length += run_len
    return total_length > 0 and (straight_length / total_length) > GEOMETRY_RULE["max_straight_length_fraction"]


def fit_map_arc(polylines, category, instance_ids):
    points = np.concatenate(polylines) if len(polylines) > 1 else polylines[0]
    if len(points) < 5:
        return None
    origin = points.mean(axis=0)
    shifted = points - origin
    squared_radii = np.sum(shifted ** 2, axis=1)
    solution, _, rank, _ = np.linalg.lstsq(np.column_stack((2 * shifted, np.ones(len(points)))),
                                          squared_radii, rcond=None)
    if rank < 3:
        return None
    relative = shifted - solution[:2]
    radii = np.linalg.norm(relative, axis=1)
    radius = float(radii.mean())
    min_radius, max_radius = GEOMETRY_RULE["fit_radius_range_m"]
    if not min_radius <= radius <= max_radius:
        return None
    error = float(radii.std() / radius)
    if error > GEOMETRY_RULE["max_relative_radial_error"]:
        return None
    peak_error = float(np.max(np.abs(radii - radius)) / radius)
    if peak_error > GEOMETRY_RULE["max_relative_radial_peak_error"]:
        return None
    if has_polygon_straight_edges(polylines, radius):
        return None
    angles = np.unwrap(np.arctan2(relative[:, 1], relative[:, 0]))
    angle_range = tuple(sorted(np.rad2deg(angles[[0, -1]])))
    sweep = float(angle_range[1] - angle_range[0])
    if sweep < GEOMETRY_RULE["arc_min_sweep_deg"] or sweep < .75 * np.rad2deg(np.abs(np.diff(angles)).sum()):
        return None
    return MapArc(category, instance_ids, origin + solution[:2], radius, sweep, error, peak_error,
                  float(np.linalg.norm(points[0] - points[-1])), angle_range,
                  float(np.sign(angles[-1] - angles[0])), polylines)


def is_closed_arc(arc):
    return (arc.sweep >= GEOMETRY_RULE["closed_sweep_deg"] and
            arc.endpoint_gap <= GEOMETRY_RULE["max_endpoint_gap_m"])


def centerline_cycles(centerlines):
    successors = {key: set() for key in centerlines}
    for key, (_, annotation) in centerlines.items():
        for value in annotation.get("successor") or []:
            if str(value) in centerlines:
                successors[key].add(str(value))
        for value in annotation.get("predecessor") or []:
            if str(value) in centerlines:
                successors[str(value)].add(key)
    for key, targets in successors.items():
        end = centerlines[key][0][-1]
        successors[key] = sorted(target for target in targets if
                                 np.linalg.norm(end - centerlines[target][0][0]) <= GEOMETRY_RULE["max_endpoint_gap_m"])

    emitted = set()
    for first in sorted(successors):
        queue = deque([(first,)])
        visited = {first}
        while queue:
            cycle = queue.popleft()
            following = successors[cycle[-1]]
            if first in following:
                key = frozenset(cycle)
                if key not in emitted:
                    emitted.add(key)
                    yield cycle
                break
            for target in following:
                if target not in visited:
                    visited.add(target)
                    queue.append((*cycle, target))


def concentric_pairs(arcs):
    min_gap, max_gap = GEOMETRY_RULE["pair_radius_gap_range_m"]
    for a, b in combinations(sorted(arcs, key=lambda arc: arc.radius), 2):
        if a.category == "centerline" or (a.instance_ids and a.instance_ids == b.instance_ids):
            continue
        if not min_gap <= b.radius - a.radius <= max_gap:
            continue
        min_long_sweep = (
            GEOMETRY_RULE["pair_long_arc_min_sweep_deg"]
            if (is_closed_arc(a) or is_closed_arc(b))
            else GEOMETRY_RULE["pair_both_open_long_arc_min_sweep_deg"]
        )
        if max(a.sweep, b.sweep) < min_long_sweep:
            continue
        gap_limit = max(GEOMETRY_RULE["pair_center_gap_base_m"], GEOMETRY_RULE["pair_center_gap_relative"] * b.radius)
        if np.linalg.norm(a.center - b.center) > gap_limit:
            continue
        a_start, a_end = a.angles
        b_start, b_end = b.angles
        overlap = max(min(a_end, b_end + shift) - max(a_start, b_start + shift)
                      for shift in (-360, 0, 360))
        if overlap >= GEOMETRY_RULE["pair_min_overlap_deg"]:
            yield a, b


def has_straight_chord(arc, runs_by_polyline=None):
    # A straight closing edge can be part of any polyline in the fitted arc/cycle.
    min_sagitta = GEOMETRY_RULE["min_straight_chord_sagitta_m"]
    radial_tolerance = max(min_sagitta, 2 * arc.radius * arc.radial_error)
    for points in arc.polylines:
        runs = runs_by_polyline[id(points)] if runs_by_polyline is not None and id(points) in runs_by_polyline else list(straight_runs(points))
        typical_step = np.median(np.linalg.norm(np.diff(points, axis=0), axis=1))
        for i, j in runs:
            start, end = points[[i, j]] - arc.center
            if j == i + 1 and np.linalg.norm(end - start) < 2 * typical_step:
                continue
            radii = np.linalg.norm((start, end), axis=1)
            if (np.all(np.abs(radii - arc.radius) <= radial_tolerance) and
                    radii.min() - np.linalg.norm((start + end) / 2) >= min_sagitta):
                return True
    return False


def has_straight_opening(pair, segments):
    open_arcs = [arc for arc in pair if not is_closed_arc(arc)]
    if not open_arcs or not len(segments):
        return False
    starts, ends = segments[:, 0], segments[:, 1]
    tolerance = GEOMETRY_RULE["opening_endpoint_tolerance_m"]
    probe_length = GEOMETRY_RULE["opening_min_straight_length_m"]
    min_turn = GEOMETRY_RULE["opening_min_turn_deg"]
    endpoints = np.array([point for arc in open_arcs for point in arc.polylines[0][[0, -1]]])
    projections = closest_on_segments(endpoints, starts, ends)
    nearby = np.linalg.norm(projections - endpoints[:, None, :], axis=-1) <= tolerance

    # A straight connector across an opening may be a chord or a link between the inner and outer arcs.
    for first, second in combinations(range(len(endpoints)), 2):
        overlap = nearby[first] & nearby[second]
        if np.any(np.linalg.norm(projections[first, overlap] - projections[second, overlap], axis=-1) >= probe_length):
            return True

    # A straight line can also continue from one end into the unmarked angular sector.
    for i, arc in enumerate(open_arcs):
        missing_angle = 360 - arc.sweep
        for end_index, turn in enumerate((-arc.direction, arc.direction)):
            j = 2 * i + end_index
            origin = projections[j, nearby[j]]
            radial = endpoints[j] - arc.center
            for tips in (starts[nearby[j]], ends[nearby[j]]):
                steps = tips - origin
                lengths = np.linalg.norm(steps, axis=-1)
                can_probe = lengths >= probe_length - 1e-9
                if not np.any(can_probe):
                    continue
                origin_offset = np.linalg.norm(origin[can_probe] - endpoints[j], axis=-1)
                target_probe = np.minimum(lengths[can_probe], max(probe_length, 0.35 * arc.radius) + origin_offset)
                trial = origin[can_probe] + steps[can_probe] * (target_probe / lengths[can_probe])[:, None]
                next_radial = trial - arc.center
                start_radial = origin[can_probe] - arc.center
                angle = turn * np.rad2deg(np.arctan2(cross_xy(radial, next_radial), next_radial @ radial))
                change = turn * np.rad2deg(np.arctan2(cross_xy(start_radial, next_radial),
                                                    np.sum(start_radial * next_radial, axis=-1)))
                if np.any((change >= min_turn) & (angle >= min_turn) & (angle <= missing_angle)):
                    return True
    return False


def roundabout_map_candidates(annotations):
    lines = []
    centerlines = {}
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        category = annotation.get("category")
        if category not in {"curb", "lane", "centerline"}:
            continue
        points = polyline_points(annotation)
        if points is None:
            continue
        instance = annotation.get("instance")
        ids = (str(instance),) if instance is not None else ()
        lines.append((points, category, ids))
        if category == "centerline" and ids:
            centerlines[ids[0]] = (points, annotation)

    runs = {id(points): list(straight_runs(points)) for points, _, _ in lines}

    for cycle in centerline_cycles(centerlines):
        polylines = tuple(centerlines[key][0] for key in cycle)
        arc = fit_map_arc(polylines, "centerline", cycle)
        if arc and is_closed_arc(arc) and not has_straight_chord(arc, runs):
            yield "centerline_cycle", (arc,)

    arcs = [arc for points, category, ids in lines if (arc := fit_map_arc((points,), category, ids))]
    pairs = sorted(concentric_pairs(arcs), key=lambda pair: sum(arc.radial_error for arc in pair))
    if pairs:
        opening_segs = [points[[i, j]] for points, _, _ in lines for i, j in opening_straight_runs(points)]
        segments = np.asarray(opening_segs) if opening_segs else np.empty((0, 2, 2), dtype=float)
        for pair in pairs:
            if (not any(has_straight_chord(arc, runs) for arc in pair) and
                    not has_straight_opening(pair, segments)):
                yield "concentric_arcs", pair


def match_roundabout_path(candidates, path):
    path_segments = np.stack((path[:-1], path[1:]), axis=1)
    path_segments = path_segments[np.isfinite(path_segments).all(axis=(1, 2))]
    if not len(path_segments):
        return None
    for method, arcs in candidates:
        distances = []
        for arc in arcs:
            line_segments = np.concatenate([np.stack((line[:-1], line[1:]), axis=1) for line in arc.polylines])
            distances.append(distance_between_segments(path_segments, line_segments))
        if min(distances) < GEOMETRY_RULE["path_max_polyline_distance_m"]:
            return method, arcs, distances
    return None


def roundabout_map_geometry(annotations, path):
    return match_roundabout_path(roundabout_map_candidates(annotations), path)


def map_sources(frame):
    seen = set()
    for field in MAP_FIELDS:
        payload = frame
        for key in field.split("."):
            payload = payload.get(key) if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or id(payload) in seen:
            continue
        seen.add(id(payload))
        if payload.get("gt_valid") is not None and not payload["gt_valid"]:
            continue
        annos = payload.get("annos") or payload
        if not isinstance(annos, dict):
            continue
        front = annos.get("CAMERA_FRONT_WIDE") or annos
        if not isinstance(front, dict):
            continue
        features = front.get("ego_annos")
        if not isinstance(features, (tuple, list)) or not features:
            continue
        yield field, payload, features


def map_geometry_evidence(hit, index, offset, source, gt):
    method, arcs, distances = hit
    return {
        "method": method, "lmdb_frame_index": int(index), "clip_lmdb_frame_offset": int(offset),
        "map_source": source, "gt_version": gt.get("gt_version"),
        "geometry_rule_version": GEOMETRY_RULE["version"],
        "min_ego_path_to_arc_m": min(distances),
        "arcs": [{"category": arc.category, "instance_ids": arc.instance_ids,
                  "center_ego_xy_m": arc.center.round(3).tolist(), "radius_m": round(arc.radius, 3),
                  "sweep_deg": round(arc.sweep, 2), "ego_path_distance_m": distance,
                  "relative_radial_error": round(arc.radial_error, 4),
                  "peak_relative_radial_error": round(arc.peak_radial_error, 4)}
                 for arc, distance in zip(arcs, distances)],
    }


def inspect_geometry(dataset, txn, row, motion, sample_frames):
    indices = motion["indices"]
    offsets = set(np.rint(np.linspace(0, len(indices) - 1, sample_frames)).astype(int))
    offsets.add(row["map_evidence"]["clip_lmdb_frame_offset"])
    poses = motion["poses"]
    best = None
    for offset in sorted(offsets):
        frame_index = int(indices[offset])
        frame = dataset.decode_frame(frame_index, txn)
        reference = poses[offset]
        path = ((poses[:, :3, 3] - reference[:3, 3]) @ reference[:3, :3])[:, :2]
        for field, gt, annotations in map_sources(frame):
            hit = roundabout_map_geometry(annotations, path)
            if hit is None or (best and METHOD_ORDER[hit[0]] >= METHOD_ORDER[best["method"]]):
                continue
            best = map_geometry_evidence(hit, frame_index, offset, field, gt)
            if hit[0] == "centerline_cycle":
                return best
    return best


def scan_map_batch(job):
    directory, scenes, limit, smoothing_seconds, geometry_frames, event_rules = job
    dataset = LMDBClipDataset(str(directory), readahead=True)
    results = {}
    try:
        with dataset.env.begin() as txn:
            for row, scene in scenes:
                video = row.get("video_path") or scene.get("video_path")
                try:
                    rate = video_capture_rate(Path(video)) if video else None
                except ValueError:
                    rate = None
                count = row.get("total_video_frames")
                count = count if type(count) is int and count > 0 else None
                motion = read_heading_motion(dataset, txn, scene, smoothing_seconds=smoothing_seconds,
                                             count=count, rate=rate)
                outcome, evidence = gradient_outcome(motion, limit)
                geometry = inspect_geometry(dataset, txn, row, motion, geometry_frames) if outcome == "matched" else None
                event = detect_roundabout_event(motion, count, event_rules) if geometry else None
                results[row["clip_id"]] = outcome, evidence, geometry, event
    finally:
        dataset.close()
    return results


def mounted_dataset_path(path):
    path = Path(path)
    original_root = Path("/mnt/cpfs_a800_large/dataset")
    if not path.exists() and path.is_relative_to(original_root):
        return Path("/mnt/data/dataset/upm_lmdb") / path.relative_to(original_root)
    return path


def map_match_batches(rows, index_dir, evidence_key):
    by_index = defaultdict(dict)
    for row in rows:
        by_index[row[evidence_key]["scene_index"]][row["clip_id"]] = row
    for name, candidates in sorted(by_index.items()):
        index = json.loads((index_dir / name).read_text(encoding="utf-8"))
        directory = mounted_dataset_path(index["lmdb_dir"])
        scenes = []
        for scene in index["scenes"]:
            row = candidates.get(scene["clip_id"])
            if row is None:
                continue
            map_hit = row[evidence_key]
            if scene["start_lmdb_idx"] == map_hit["lmdb_frame_index"] - map_hit["clip_lmdb_frame_offset"]:
                scenes.append((row, scene))
        scenes.sort(key=lambda item: item[1]["start_lmdb_idx"])
        for i in range(0, len(scenes), 8):
            yield directory, scenes[i:i + 8]


def filter_map_matches(rows, index_dir, limit, smoothing_seconds, geometry_frames, event_rules, workers):
    jobs = [(directory, scenes, limit, smoothing_seconds, geometry_frames, event_rules)
            for directory, scenes in map_match_batches(rows, index_dir, "map_evidence")]
    outcomes = {}
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(scan_map_batch, jobs):
                outcomes.update(result)
    return outcomes


def scan_map_event_batch(job):
    import av

    directory, scenes, rules = job
    events = {}
    dataset = LMDBClipDataset(str(directory), readahead=True)
    try:
        with dataset.env.begin() as txn:
            for row, scene in scenes:
                clip_id = row["clip_id"]
                events[clip_id] = {"status": "invalid_video", "start_frame": None, "end_frame": None}
                video = scene.get("video_path")
                if not video:
                    continue
                labelled_video = row.get("video_path")
                if labelled_video and Path(labelled_video).name == Path(video).name:
                    if mounted_dataset_path(labelled_video).is_file():
                        video = labelled_video
                source = mounted_dataset_path(video)
                try:
                    rate = video_capture_rate(source)
                    with av.open(str(source)) as container:
                        stream = next(iter(container.streams.video), None)
                        count = stream.frames if stream is not None else 0
                except (OSError, ValueError, av.error.FFmpegError):
                    continue
                if count < 1:
                    continue
                motion = read_heading_motion(dataset, txn, scene, smoothing_seconds=rules["smoothing_seconds"],
                                             count=count, rate=rate, video_name=source.name)
                event = events[clip_id]
                event.update(status="invalid_motion", video_path=video, total_video_frames=count, video_rate_fps=rate)
                if motion is not None and np.isfinite(motion["gradient"]).any():
                    event.update(detect_roundabout_event(motion, count, rules))
    finally:
        dataset.close()
    return events


def map_first_events(rows, index_dir, rules, workers):
    jobs = [(directory, scenes, rules)
            for directory, scenes in map_match_batches(rows, index_dir, "roundabout_map_evidence")]
    events = {}
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(scan_map_event_batch, jobs):
                events.update(result)
    return events


def sample_indices(start, end, count):
    if count == 1:
        return ((start + end + 1) // 2,)
    return sorted({round(start + (end - start) * i / (count - 1)) for i in range(count)})


def read_ego_pose(frame):
    ego = (frame.get("calibration") or {}).get("ego") or {}
    try:
        pose = np.asarray(ego.get("ego2global"), dtype=float)
    except (TypeError, ValueError):
        return None
    return pose if pose.shape == (4, 4) and np.isfinite(pose).all() else None


def scan_map_first_chunk(job):
    name, directory, scenes, sample_frames = job
    coverage, sources, versions = Counter(), Counter(), Counter()
    hits = {}
    dataset = LMDBClipDataset(str(directory), readahead=True)
    try:
        with dataset.env.begin() as txn:
            for clip_id, start, end in scenes:
                samples, sampled_poses, available = [], {}, set()
                for index in sample_indices(start, end, sample_frames):
                    frame = dataset.decode_frame(index, txn)
                    pose = read_ego_pose(frame)
                    sampled_poses[index] = pose
                    frame_sources = list(map_sources(frame))
                    if frame_sources:
                        samples.append((index, pose, frame_sources))
                        available.update((field, str(gt.get("gt_version") or "unspecified"))
                                         for field, gt, _ in frame_sources)
                if not samples:
                    coverage["no_usable_map"] += 1
                    continue
                sources.update({field for field, _ in available})
                versions.update({version for _, version in available})
                trajectory = None
                best = None
                for index, pose, frame_sources in samples:
                    if pose is None:
                        continue
                    for field, gt, annotations in frame_sources:
                        geometries = roundabout_map_candidates(annotations)
                        first = next(geometries, None)
                        if first is None:
                            continue
                        if trajectory is None:
                            # Load measured ego positions only when there is plausible map geometry.
                            trajectory = np.full((end - start + 1, 3), np.nan)
                            for i in range(start, end + 1):
                                if i not in sampled_poses:
                                    sampled_poses[i] = read_ego_pose(dataset.decode_frame(i, txn))
                                if sampled_poses[i] is not None:
                                    trajectory[i - start] = sampled_poses[i][:3, 3]
                        path = ((trajectory - pose[:3, 3]) @ pose[:3, :3])[:, :2]
                        hit = match_roundabout_path(chain((first,), geometries), path)
                        if hit and (best is None or METHOD_ORDER[hit[0]] < METHOD_ORDER[best["method"]]):
                            best = map_geometry_evidence(hit, index, index - start, field, gt)
                            best["scene_index"] = name
                        if best and best["method"] == "centerline_cycle":
                            break
                    if best and best["method"] == "centerline_cycle":
                        break
                if best:
                    hits[clip_id] = best
                    coverage["with_roundabout_geometry"] += 1
                else:
                    coverage["map_without_roundabout_geometry"] += 1
    finally:
        dataset.close()
    return {"index": name, "coverage": dict(coverage), "map_sources": dict(sources),
            "map_versions": dict(versions), "hits": hits}


def scan_plan(tag_files, index_files, label_ids, sample_frames):
    jobs_by_index, indexed, missing_datasets = [], set(), {}
    for index_path in index_files:
        index = json.loads(index_path.read_text(encoding="utf-8"))
        directory = Path(index["lmdb_dir"])
        if not directory.is_dir() and directory.is_relative_to("/mnt/cpfs_a800_large/dataset"):
            directory = Path("/mnt/data/dataset/upm_lmdb") / directory.relative_to("/mnt/cpfs_a800_large/dataset")
        scenes = sorted({(row["clip_id"], row["start_lmdb_idx"], row["end_lmdb_idx"])
                         for row in index["scenes"] if row["clip_id"] in label_ids}, key=lambda item: (item[1], item[0]))
        if not (directory / "data.mdb").is_file():
            missing_datasets[index_path.name] = len(scenes)
            continue
        indexed.update(clip_id for clip_id, _, _ in scenes)
        jobs_by_index.append([(f"{index_path.stem}.{start}", (index_path.name, directory, scenes[start:start + 512],
                                                               sample_frames)) for start in range(0, len(scenes), 512)])
    sources = [str(path.resolve()) for path in tag_files]
    jobs = [job for group in zip_longest(*jobs_by_index) for job in group if job is not None]
    plan = {"sources": sources, "sample_frames": sample_frames, "geometry_rule": GEOMETRY_RULE,
            "map_fields": list(MAP_FIELDS), "job_count": len(jobs), "files": [
                [str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns] for path in [*tag_files, *index_files]]}
    return jobs, indexed, missing_datasets, plan


def write_json_atomically(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_roundabout_events(path, rules, events):
    write_json_atomically(path, {"schema_version": 1, "frame_index_base": 0, "scenario": "roundabout",
                                 "rule": rules, "clips": events})


def roundabout_span_record(row, event=None):
    if event is None:
        return span_record(row, "roundabout", "视觉标签命中环岛，尚未定位事件区间。")
    method = row["roundabout_map_evidence"]["method"]
    status = event["status"]
    error = status if status in {"invalid_video", "invalid_motion", "missing_motion_index"} else None
    return span_record(row, "roundabout", EVENT_REASONS[status], event=event,
                       sub_type=method, sub_type_zh=MAP_METHOD_LABELS[method], error=error)


def excluded_by_summary(row):
    summary = row.get("summary_zh")
    return isinstance(summary, str) and SUMMARY_EXCLUSION in summary


def run_map_first(args, tag_files, index_files, label_ids, labelled_roundabouts, summary_exclusions,
                  scanned_records, event_rules, kind=None):
    out = args.output_dir / "roundabout" if kind else args.output_dir
    layout_names = ("hits.jsonl", "summary.json") if out != args.output_dir else ("clip_tags.jsonl", "filter_summary.json")
    cache = out / ".map_scan"
    if not cache.is_dir() and any((out / name).exists() for name in layout_names):
        raise FileExistsError("Use a fresh output directory for the map-first scan.")
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs, indexed, missing_datasets, plan = scan_plan(tag_files, index_files, label_ids,
                                                          args.geometry_sample_frames)
        plan_file = cache / "plan.json"
        if plan_file.exists() and json.loads(plan_file.read_text(encoding="utf-8")) != plan:
            raise ValueError("Input or map scan settings changed. Use a fresh output directory.")
        if not plan_file.exists():
            write_json_atomically(plan_file, plan)
        hits = {}
        coverage, source_counts, version_counts = Counter(), Counter(), Counter()
        by_index = defaultdict(Counter)

        def collect(result):
            coverage.update(result["coverage"])
            source_counts.update(result["map_sources"])
            version_counts.update(result["map_versions"])
            by_index[result["index"]].update(result["coverage"])
            for clip_id, evidence in result["hits"].items():
                previous = hits.get(clip_id)
                rank = (METHOD_ORDER[evidence["method"]], evidence["scene_index"], evidence["lmdb_frame_index"])
                if previous is None or rank < (METHOD_ORDER[previous["method"]], previous["scene_index"],
                                               previous["lmdb_frame_index"]):
                    hits[clip_id] = evidence

        total = sum(len(job[2]) for _, job in jobs)
        pending = []
        for key, job in jobs:
            path = cache / f"{key}.json"
            if path.exists():
                collect(json.loads(path.read_text(encoding="utf-8")))
            else:
                pending.append((path, job))

        tag_row_by_clip = {}
        for path in tag_files:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if clip_id := row.get("clip_id"):
                        tag_row_by_clip.setdefault(clip_id, row)

        def publish(status):
            records = []
            for clip_id, evidence in sorted(hits.items()):
                if clip_id in summary_exclusions:
                    continue
                row = dict(tag_row_by_clip.get(clip_id) or {}, clip_id=clip_id,
                           roundabout_map_evidence=evidence,
                           has_visual_roundabout_tag=clip_id in labelled_roundabouts)
                method = evidence.get("method")
                records.append(span_record(row, "roundabout", "环岛地图证据已命中，正在定位事件区间。",
                                           sub_type=method, sub_type_zh=MAP_METHOD_LABELS.get(method, method)))
            _atomic_write_jsonl(out / layout_names[0], records)
            processed = sum(coverage.values())
            _atomic_write_json(out / layout_names[1], {
                "scenario": "roundabout", "mode": "map_first",
                "scanned_scene_occurrences": processed, "total_scene_occurrences": total,
                "matched_clips": len(records), "hits": len(records),
                "processed": processed, "eligible": total,
                "status": status, "kind": "roundabout",
            })

        def progress():
            done = sum(coverage.values())
            data = {"scanned_scene_occurrences": done, "total_scene_occurrences": total,
                    "matched_clips": len(hits), "without_visual_roundabout_tag": len(hits.keys() - labelled_roundabouts),
                    "coverage": dict(coverage)}
            write_json_atomically(out / "progress.json", data)
            publish("running")
            print(f"Scanned {done}/{total} scene occurrences, matched {len(hits)} clips", flush=True)

        progress()
        if pending:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                tasks = {pool.submit(scan_map_first_chunk, job): path for path, job in pending}
                for completed, task in enumerate(as_completed(tasks), 1):
                    result = task.result()
                    write_json_atomically(tasks[task], result)
                    collect(result)
                    if completed % 4 == 0 or completed == len(pending):
                        progress()

        sampled_matches = set(hits)
        for path in args.verified_map_jsonl:
            summary_path = path.with_name("summary.json")
            if not summary_path.is_file():
                summary_path = path.with_name("filter_summary.json")
            previous_source = None
            if summary_path.is_file():
                previous_source = json.loads(summary_path.read_text(encoding="utf-8")).get("map_source")
                if isinstance(previous_source, str):
                    previous_source = previous_source.partition(".annos.")[0]
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    clip_id = row.get("clip_id")
                    evidence = row.get("roundabout_map_evidence") or {}
                    if (clip_id not in indexed or clip_id in hits or evidence.get("method") not in METHOD_ORDER
                            or evidence.get("geometry_rule_version") != GEOMETRY_RULE["version"]
                            or not evidence.get("arcs") or type(evidence.get("lmdb_frame_index")) is not int):
                        continue
                    map_coverage = row.get("map_evidence") or {}
                    hits[clip_id] = dict(evidence, evidence_origin="previous_verified_map",
                                         evidence_file=str(path.resolve()),
                                         scene_index=evidence.get("scene_index") or map_coverage.get("scene_index"),
                                         map_source=evidence.get("map_source") or previous_source or "unspecified")
        selected = {}
        for path in tag_files:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    clip_id = row.get("clip_id")
                    if clip_id in hits and clip_id not in summary_exclusions and clip_id not in selected:
                        row["roundabout_map_evidence"] = hits[clip_id]
                        row["has_visual_roundabout_tag"] = clip_id in labelled_roundabouts
                        selected[clip_id] = row

        excluded_count = len(hits.keys() & summary_exclusions)
        print(f"Excluded {excluded_count} map matches by summary. Extracting roundabout event frames for "
              f"{len(selected)} clips", flush=True)
        detected_events = map_first_events(selected.values(), args.index_dir, event_rules, args.workers)
        events = {}
        temporary = out / "clip_tags.tmp"
        with temporary.open("w", encoding="utf-8") as stream:
            for clip_id, row in selected.items():
                event = detected_events.get(clip_id, {"status": "missing_motion_index", "start_frame": None,
                                                       "end_frame": None})
                events[clip_id] = event
                if "video_path" in event:
                    count, rate = event["total_video_frames"], event["video_rate_fps"]
                    row.update(video_path=event["video_path"], total_video_frames=count, approx_duration_sec=count / rate)
                count = row.get("total_video_frames")
                if (event.get("start_frame") is None or event.get("end_frame") is None) and type(count) is int and count > 0:
                    complete_event_boundaries(event, count, event.get("video_rate_fps"))
                row["roundabout_evidence"] = dict(event, rule=event_rules)
                record = roundabout_span_record(row, event)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(out / layout_names[0])
        events_path = out / "roundabout_events.json"
        write_roundabout_events(events_path, event_rules, events)
        emitted = set(selected)
        write_json_atomically(out / layout_names[1], {
            "scenario": "roundabout", "mode": "map_first", "source_files": plan["sources"],
            "scanned_label_records": scanned_records, "unique_labelled_clips": len(label_ids),
            "indexed_clips_in_available_lmdb": len(indexed), "unavailable_or_unindexed_clips": len(label_ids - indexed),
            "unavailable_datasets": missing_datasets, "sample_frames_per_clip": args.geometry_sample_frames,
            "scanned_scene_occurrences": sum(coverage.values()), "matched_clips": len(emitted),
            "map_geometry_matched_clips": len(hits),
            "excluded_by_summary": excluded_count, "summary_exclusion_keyword": SUMMARY_EXCLUSION,
            "matched_in_current_samples": len(emitted & sampled_matches),
            "added_previous_verified_map_matches": len(emitted - sampled_matches),
            "previous_verified_map_files": [str(path.resolve()) for path in args.verified_map_jsonl],
            "with_visual_roundabout_tag": len(emitted & labelled_roundabouts),
            "without_visual_roundabout_tag": len(emitted - labelled_roundabouts),
            "evidence_methods": dict(Counter(hits[clip_id]["method"] for clip_id in selected)),
            "map_source_coverage": dict(source_counts), "map_version_coverage": dict(version_counts),
            "matched_map_sources": dict(Counter(hits[clip_id].get("map_source", "unspecified") for clip_id in selected)),
            "map_fields_checked": MAP_FIELDS, "coverage": dict(coverage), "by_index": by_index,
            "geometry_rule": GEOMETRY_RULE,
            "event_file": events_path.name, "event_outcomes": dict(Counter(event["status"] for event in events.values())),
            **({"status": "complete", "kind": "roundabout", "hits": len(emitted),
                "processed": sum(coverage.values()), "eligible": total} if out != args.output_dir else {}),
        })


def main(kind=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--tags-dir", type=Path, help="Directory with node*_gpu*/clip_tags.jsonl shards.")
    sources.add_argument("--input-jsonl", type=Path, help="Single clip tag file.")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--map-first", action=argparse.BooleanOptionalAction, default=True,
                        help="Search all indexed tag records for map evidence, regardless of visual tags or gradient.")
    parser.add_argument("--verified-map-jsonl", type=Path, action="append", default=[],
                        help="In map-first mode, carry forward evidence from the current geometry rule version.")
    parser.add_argument("--sample-frames", type=int, default=5)
    parser.add_argument("--geometry-sample-frames", type=int, default=3,
                        help="Number of evenly spaced frames for the ring geometry check.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-gradient", type=float, default=DEFAULT_MAX_GRADIENT,
                        help="Reject a clip if its peak absolute heading gradient exceeds this value in rad/m.")
    parser.add_argument("--smoothing-seconds", type=float, default=DEFAULT_SMOOTHING_SECONDS,
                        help="Standard deviation of Gaussian heading smoothing in seconds.")
    for key, default in EVENT_DEFAULTS.items():
        if key.endswith("gradient"):
            unit = "rad/m"
        elif key.endswith("_m"):
            unit = "meters"
        else:
            unit = "seconds"
        parser.add_argument(f"--roundabout-{key.replace('_', '-')}", type=float, default=default,
                            help=f"Roundabout {key.replace('_', ' ')} in {unit} (default: {default}).")
    args = parser.parse_args()
    if args.verified_map_jsonl and not args.map_first:
        parser.error("--verified-map-jsonl requires --map-first")
    event_rules = {key: getattr(args, f"roundabout_{key}") for key in EVENT_DEFAULTS}
    event_rules["smoothing_seconds"] = args.smoothing_seconds

    if min(args.sample_frames, args.geometry_sample_frames, args.workers) < 1:
        parser.error("Sample and worker counts must be positive")
    if not math.isfinite(args.max_gradient) or args.max_gradient < 0:
        parser.error("Maximum heading gradient must be finite and nonnegative")
    if not math.isfinite(args.smoothing_seconds) or args.smoothing_seconds <= 0:
        parser.error("Smoothing must be finite and positive")
    if (not all(math.isfinite(value) and value >= 0 for value in event_rules.values())
            or min(event_rules["enter_gradient"], event_rules["enter_seconds"]) <= 0
            or event_rules["exit_gradient"] > event_rules["enter_gradient"]
            or event_rules["min_tail_seconds"] > event_rules["max_tail_seconds"]):
        parser.error("Use finite event rules, a positive entry threshold and duration, exit <= entry, and min_tail <= max_tail")
    if args.tags_dir is not None:
        tag_files = sorted(args.tags_dir.glob("node*_gpu*/clip_tags.jsonl"))
        if not tag_files:
            parser.error(f"No clip tag shards under {args.tags_dir}")
    else:
        if not args.input_jsonl.is_file():
            parser.error(f"Clip tag file does not exist: {args.input_jsonl}")
        tag_files = [args.input_jsonl]
    index_files = sorted(args.index_dir.glob("*_scene_index.json"))
    if not index_files:
        parser.error(f"No scene indexes under {args.index_dir}")

    if args.map_first:
        label_ids, labelled_roundabouts, summary_exclusions = set(), set(), set()
        scanned_records = 0
        for path in tag_files:
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        row = json.loads(line)
                        scanned_records += 1
                        if clip_id := row.get("clip_id"):
                            label_ids.add(clip_id)
                            if excluded_by_summary(row):
                                summary_exclusions.add(clip_id)
                            if row.get("parse_ok") is True and "roundabout" in (row.get("road_structure") or []):
                                labelled_roundabouts.add(clip_id)
        run_map_first(args, tag_files, index_files, label_ids, labelled_roundabouts, summary_exclusions,
                      scanned_records, event_rules, kind)
        return

    if kind:
        root = args.output_dir / "roundabout"
        if root.exists():
            parser.error("Use an output directory without existing filter results")
        output = root / "coarse" / "hits.jsonl"
        summary_path = root / "coarse" / "summary.json"
        map_output = root
    else:
        output = args.output_dir / "clip_tags.jsonl"
        summary_path = args.output_dir / "filter_summary.json"
        map_output = args.output_dir / "coarse_with_map"
        if any(path.exists() for path in (output, summary_path, map_output)):
            parser.error("Use an output directory without existing filter results")

    candidates = {}
    summary_exclusions = set()
    scanned = 0
    for path in tag_files:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                scanned += 1
                row = json.loads(line)
                clip_id = row.get("clip_id")
                if clip_id and excluded_by_summary(row):
                    summary_exclusions.add(clip_id)
                if row.get("parse_ok") is True and clip_id and "roundabout" in (row.get("road_structure") or []):
                    candidates.setdefault(clip_id, row)
    excluded_candidates = candidates.keys() & summary_exclusions
    for clip_id in excluded_candidates:
        del candidates[clip_id]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        for row in candidates.values():
            stream.write(json.dumps(roundabout_span_record(row), ensure_ascii=False) + "\n")
    summary = {
        "scenario": "roundabout",
        "source": str(args.tags_dir or args.input_jsonl),
        "source_file_count": len(tag_files),
        "scanned_records": scanned,
        "matched_clips": len(candidates),
        "excluded_by_summary": len(excluded_candidates),
        "rule": {"parse_ok": True, "require": ["road_structure:roundabout"],
                 "summary_exclusion_keyword": SUMMARY_EXCLUSION},
    }
    if kind:
        summary.update(status="complete", kind="roundabout")
    with summary_path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"Saved {len(candidates)} candidates from {scanned} tag records to {output}", flush=True)

    with TemporaryDirectory(prefix="roundabout-map-") as temp:
        map_only = Path(temp) / "map_only"
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("filter_highway_map.py")), "--map-only",
            "--input-jsonl", str(output), "--index-dir", str(args.index_dir),
            "--output-dir", str(map_only), "--sample-frames", str(args.sample_frames),
            "--workers", str(args.workers),
        ], check=True)
        with (map_only / "clip_tags.jsonl").open(encoding="utf-8") as stream:
            map_rows = list(map(json.loads, stream))
        map_summary = json.loads((map_only / "filter_summary.json").read_text(encoding="utf-8"))

    results = filter_map_matches(map_rows, args.index_dir, args.max_gradient, args.smoothing_seconds,
                                 args.geometry_sample_frames, event_rules, args.workers)
    counts = Counter()
    gradient_counts = Counter()
    geometry_counts = Counter()
    event_counts = Counter()
    events = {}
    categories = Counter()
    gradient_rejections = {}
    geometry_rejections = []
    geometry_rejection_evidence = {}
    map_output.mkdir(exist_ok=True)
    map_hits = map_output / ("hits.jsonl" if kind else "clip_tags.jsonl")
    for stats in map_summary["by_index"].values():
        stats["map_matched"] = stats["matched"]
        stats["matched"] = 0
    with map_hits.open("x", encoding="utf-8") as stream:
        for row in map_rows:
            clip_id = row["clip_id"]
            outcome, evidence, geometry, event = results.get(clip_id, ("missing_motion_index", None, None, None))
            gradient_counts[outcome] += 1
            if outcome != "matched":
                counts[outcome] += 1
                gradient_rejections[clip_id] = {"status": outcome, **(evidence or {})}
                continue
            if geometry is None:
                counts["no_roundabout_geometry"] += 1
                geometry_counts["no_roundabout_geometry"] += 1
                geometry_rejections.append(clip_id)
                geometry_rejection_evidence[clip_id] = {"status": "no_roundabout_geometry", **evidence}
                continue
            counts["matched"] += 1
            geometry_counts[geometry["method"]] += 1
            categories["+".join(row["map_evidence"]["categories"])] += 1
            map_summary["by_index"][row["map_evidence"]["scene_index"]]["matched"] += 1
            row["roundabout_filter_evidence"] = evidence
            row["roundabout_map_evidence"] = geometry
            row["roundabout_screening"] = {"status": "passed", "max_gradient_rad_per_m": args.max_gradient}
            event_counts[event["status"]] += 1
            events[clip_id] = event
            row["roundabout_evidence"] = dict(event, rule=event_rules)
            record = roundabout_span_record(row, event)
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    events_path = map_output / "roundabout_events.json"
    write_roundabout_events(events_path, event_rules, events)
    map_summary.update(
        map_matched_clips=len(map_rows), matched_clips=counts["matched"], matched_categories=dict(categories),
        gradient_rule={"max_gradient_rad_per_m": args.max_gradient, "smoothing_seconds": args.smoothing_seconds,
                       "rule": "Reject the entire clip if any usable smoothed heading gradient exceeds the limit."},
        gradient_outcomes=dict(gradient_counts), gradient_rejections=gradient_rejections,
        geometry_rule={"sample_frames_per_clip": args.geometry_sample_frames,
                       "rule": "Require a nearby circular centerline cycle or overlapping concentric arcs without straight sides or openings.",
                       **GEOMETRY_RULE},
        geometry_outcomes=dict(geometry_counts), geometry_rejections=geometry_rejections,
        geometry_rejection_evidence=geometry_rejection_evidence,
        retention_rule="Require both a passing clip-wide gradient check and roundabout-specific map geometry.",
        event_outcomes=dict(event_counts), event_file=events_path.name,
    )
    map_summary["outcomes"].pop("matched", None)
    map_summary["outcomes"].update(counts)
    if kind:
        map_summary.update(status="complete", kind="roundabout", hits=counts["matched"])
    map_summary_name = "summary.json" if kind else "filter_summary.json"
    (map_output / map_summary_name).write_text(json.dumps(map_summary, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"Saved {counts['matched']} clips after gradient and geometry screening "
          f"({len(gradient_rejections)} gradient exclusions, {len(geometry_rejections)} geometry exclusions)", flush=True)


if __name__ == "__main__":
    main()