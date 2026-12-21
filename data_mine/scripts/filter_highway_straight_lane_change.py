#!/usr/bin/env python3
"""Classify highway straight lane changes from ego trajectories."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from itertools import zip_longest
import json
import math
from pathlib import Path

import numpy as np

from filter_highway_map import LMDBClipDataset, _atomic_write_json, _atomic_write_jsonl, span_record, video_frame_timestamp
from highway_speed_gate import DEFAULT_SPEED_MPS, read_tag_rows, speed_candidates, tag_files

LANE_CHANGE_LABELS = {
    "single_left_lane_change": "单次左变道",
    "single_right_lane_change": "单次右变道",
    "same_direction_lane_change": "同向连续变道",
    "return_lane_change": "往返变道",
}
MIN_LATERAL_M = 2.4
MAX_LATERAL_M = 5.0
MAX_ENDPOINT_HEADING_DEG = 2.0
MAX_CONTEXT_CURVE_DEG = 3.0
MIN_MANEUVER_HEADING_DEG = 1.5
MIN_PEAK_PROMINENCE_DEG = 1.0
MIN_AVG_LATERAL_SPEED_MPS = 0.32
MIN_MULTI_AVG_LATERAL_SPEED_MPS = 0.45
MIN_PEAK_LATERAL_SPEED_MPS = 0.50
MAX_EDGE_LATERAL_SPEED_MPS = 0.45
MIN_WINDOW_SEC = 4
MAX_WINDOW_SEC = 10
MIN_MULTI_LATERAL_M = 5.4
MAX_MULTI_LATERAL_M = 10.8
MAX_MULTI_WINDOW_SEC = 13
MAX_SEQUENCE_GAP_SEC = 5
MAX_SEQUENCE_HEADING_DEG = 2.5
MAX_RETURN_OFFSET_M = 1.8
EVENT_PROGRESS = (0.10, 0.90)
PREVIOUS_PADDING_SEC = 1.5
EXTRA_PADDING_SEC = 1.0
EVENT_PADDING_SEC = PREVIOUS_PADDING_SEC + EXTRA_PADDING_SEC

# Full-rate (2 Hz) fallback thresholds for early/late or narrower straight-road lane changes.
FINE_TANGENT_SEC = 1.0
FINE_MIN_WINDOW_SEC = 3.5
FINE_MAX_WINDOW_SEC = 10.5
FINE_MAX_ENDPOINT_HEADING_DEG = 1.5
SMALL_MIN_LATERAL_M = 1.15
SMALL_MAX_WINDOW_SEC = 7.0
SMALL_MAX_ENDPOINT_HEADING_DEG = 0.6
SMALL_MIN_PEAK_PROMINENCE_DEG = 1.4
SMALL_MIN_HEADING_EXCURSION_DEG = 1.45
SMALL_MIN_AVG_LATERAL_SPEED_MPS = 0.38
SMALL_MAX_EDGE_LATERAL_SPEED_MPS = 0.15
SMALL_MAX_BACKTRACK_M = 0.15

# Steady-baseline curvature-pulse fallback for lane changes on gently curving or clip-boundary highways.
CURVE_PULSE_WINDOW_SEC = 2.0
CURVE_PULSE_MIN_SPEED_MPS = 15.0
CURVE_PULSE_MAX_BASELINE_CURVATURE = 0.00028
CURVE_PULSE_MAX_BASELINE_STD = 0.00010
CURVE_PULSE_MIN_PEAK_CURVATURE = 0.00065
CURVE_PULSE_MIN_PROMINENCE = 0.00048
CURVE_PULSE_MIN_REBOUND = 0.00005
CURVE_PULSE_MIN_DURATION_SEC = 3.0
CURVE_PULSE_MAX_DURATION_SEC = 6.0
CURVE_PULSE_MIN_EXCESS_HEADING_DEG = 2.0
CURVE_PULSE_MIN_PEAK_HEADING_DEG = 1.8
CURVE_PULSE_MIN_LATERAL_M = 1.5
CURVE_PULSE_MAX_LATERAL_M = 4.2
CURVE_PULSE_MAX_BACKTRACK_M = 0.5


@dataclass(frozen=True)
class Maneuver:
    """One continuous lateral transition and the window used to measure it."""

    first: int
    last: int
    start: int
    end: int
    peak: int
    lateral_m: float
    axis_angle: float
    endpoint_heading_deg: float
    peak_heading_deg: float
    avg_lateral_speed_mps: float
    peak_lateral_speed_mps: float
    lane_count: int
    score: float

    @property
    def direction(self):
        return "left" if self.lateral_m > 0 else "right"


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def scene_chunks(index_paths, candidates):
    remaining = set(candidates)
    chunks_by_source = []
    for path in sorted(index_paths):
        index = json.loads(path.read_text(encoding="utf-8"))
        directory = Path(index["lmdb_dir"])
        if not directory.is_dir():
            prefix = Path("/mnt/cpfs_a800_large/dataset")
            if directory.is_relative_to(prefix):
                directory = Path("/mnt/data/dataset/upm_lmdb") / directory.relative_to(prefix)
        scenes = []
        for scene in index["scenes"]:
            clip_id = scene["clip_id"]
            if clip_id in remaining:
                remaining.remove(clip_id)
                scenes.append((clip_id, scene["start_lmdb_idx"], scene["end_lmdb_idx"]))
        scenes.sort(key=lambda scene: scene[1])
        chunks_by_source.append([(path.name, directory, scenes[i:i + 150])
                                 for i in range(0, len(scenes), 150)])
    # Give each LMDB an initial worker before queueing all chunks of the largest one.
    chunks = [chunk for batch in zip_longest(*chunks_by_source) for chunk in batch if chunk]
    return chunks, remaining


@lru_cache(maxsize=64)
def window_indices(count, stride):
    starts = np.arange(count)[:, None]
    max_steps = int(2 * MAX_MULTI_WINDOW_SEC + 1) // stride
    ends = starts + np.arange(max(4, 8 // stride), max_steps + 1)
    valid = ends < count
    return np.broadcast_to(starts, ends.shape)[valid], ends[valid]


def trajectory_windows(xy, time, stride, reject_stats=None):
    """Measure one-lane and continuous multi-lane lateral transitions on straight roads."""
    starts, ends = window_indices(len(xy), stride)
    if not len(starts):
        return []
    dt = np.diff(time)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.maximum(dt, 0.001)
    breaks = np.r_[0, np.cumsum((dt <= 0) | (dt > 0.75 * stride) | (speed < 5) | (speed > 55))]
    duration = time[ends] - time[starts]
    tangent_steps = max(1, round(4 / stride))
    approach = xy[starts + tangent_steps] - xy[starts]
    departure = xy[ends] - xy[ends - tangent_steps]
    headings = np.arctan2(approach[:, 1], approach[:, 0])
    exit_headings = np.arctan2(departure[:, 1], departure[:, 0])
    heading_delta = wrap_angle(exit_headings - headings)
    axis_angle = headings + heading_delta / 2
    x_axis = np.column_stack((np.cos(axis_angle), np.sin(axis_angle)))
    y_axis = np.column_stack((-x_axis[:, 1], x_axis[:, 0]))
    displacement = xy[ends] - xy[starts]
    lateral = (displacement * y_axis).sum(axis=1)
    forward = (displacement * x_axis).sum(axis=1)
    magnitude = np.abs(lateral)
    single = (duration <= MAX_WINDOW_SEC) & (magnitude >= MIN_LATERAL_M) & (magnitude <= MAX_LATERAL_M)
    multi = (duration <= MAX_MULTI_WINDOW_SEC) & (magnitude >= MIN_MULTI_LATERAL_M) & (magnitude <= MAX_MULTI_LATERAL_M)
    keep = (
        (duration >= MIN_WINDOW_SEC) & (single | multi)
        & (breaks[starts] == breaks[ends]) & (forward >= 35)
        & (np.abs(heading_delta) <= np.deg2rad(MAX_ENDPOINT_HEADING_DEG))
    )
    n_pts = len(xy)
    windows = []
    for k in np.flatnonzero(keep):
        first, last = int(starts[k]), int(ends[k])
        sign = float(np.sign(lateral[k]))
        local = xy[first:last + 1] - xy[first]
        progress = (local @ y_axis[k]) * sign
        forward_steps = np.diff(local @ x_axis[k])
        lateral_steps = np.diff(progress)
        dt_steps = np.diff(time[first:last + 1])
        if lateral_steps[lateral_steps < 0].sum() < -0.7 or np.any(forward_steps <= 0) or np.any(dt_steps <= 0):
            if reject_stats is not None:
                reject_stats["non_monotonic"] += 1
            continue

        # 1. Local context curve check: reject windows sitting inside a monotonic curved road,
        # without discarding clips that curve far away from the lane change.
        pre_turn = None
        if first >= tangent_steps and breaks[first - tangent_steps] == breaks[first]:
            pre_vec = xy[first] - xy[first - tangent_steps]
            pre_turn = float(np.degrees(wrap_angle(headings[k] - np.arctan2(pre_vec[1], pre_vec[0]))))
        post_turn = None
        if last + tangent_steps < n_pts and breaks[last] == breaks[last + tangent_steps]:
            post_vec = xy[last + tangent_steps] - xy[last]
            post_turn = float(np.degrees(wrap_angle(np.arctan2(post_vec[1], post_vec[0]) - exit_headings[k])))
        mid_turn = float(np.degrees(heading_delta[k]))
        if pre_turn is not None and post_turn is not None:
            same_sign = (pre_turn * post_turn > 0) and (pre_turn * mid_turn >= 0)
            if same_sign and abs(pre_turn + mid_turn + post_turn) > MAX_CONTEXT_CURVE_DEG:
                if reject_stats is not None:
                    reject_stats["context_curve"] += 1
                continue

        # 2. Trajectory heading profile must have a real peak above both window edges.
        heading = np.degrees(np.arctan2(lateral_steps, forward_steps))
        peak = int(np.argmax(heading))
        if heading[peak] < MIN_MANEUVER_HEADING_DEG:
            if reject_stats is not None:
                reject_stats["low_peak_heading"] += 1
            continue
        if (
            (heading[peak] - heading[0]) < MIN_PEAK_PROMINENCE_DEG
            or (heading[peak] - heading[-1]) < MIN_PEAK_PROMINENCE_DEG
        ):
            if reject_stats is not None:
                reject_stats["low_peak_prominence"] += 1
            continue

        # 3. Lateral speed profile: filter slow road-curvature drift while keeping smooth lane changes.
        lateral_speeds = lateral_steps / dt_steps
        peak_lat_speed = float(np.max(lateral_speeds))
        if peak_lat_speed < MIN_PEAK_LATERAL_SPEED_MPS:
            if reject_stats is not None:
                reject_stats["low_peak_lat_speed"] += 1
            continue
        if (
            abs(float(lateral_speeds[0])) > MAX_EDGE_LATERAL_SPEED_MPS
            or abs(float(lateral_speeds[-1])) > MAX_EDGE_LATERAL_SPEED_MPS
        ):
            if reject_stats is not None:
                reject_stats["high_edge_lat_speed"] += 1
            continue

        start, end = np.searchsorted(np.maximum.accumulate(progress),
                                     progress[-1] * np.asarray(EVENT_PROGRESS))
        start = first + max(0, int(start) - 1)
        end = first + min(len(progress) - 1, int(end))
        active_dur = float(time[end] - time[start])
        if active_dur <= 0:
            continue
        active_lat = float(progress[end - first] - progress[start - first])
        avg_lat_speed = active_lat / active_dur
        min_avg_speed = MIN_MULTI_AVG_LATERAL_SPEED_MPS if multi[k] else MIN_AVG_LATERAL_SPEED_MPS
        if avg_lat_speed < min_avg_speed:
            if reject_stats is not None:
                reject_stats["low_avg_lat_speed"] += 1
            continue

        lanes = max(2, int(round(magnitude[k] / 3.6))) if multi[k] else 1
        endpoint_deg = float(np.degrees(heading_delta[k]))
        edge_heading_err = float(abs(heading[0]) + abs(heading[-1]))
        score = (
            abs(magnitude[k] - lanes * 3.6) / lanes
            + 0.30 * abs(endpoint_deg)
            + 0.15 * edge_heading_err
        )
        windows.append(Maneuver(
            first, last, start, end, min(end, max(start, first + peak + 1)),
            float(lateral[k]), float(axis_angle[k]), endpoint_deg,
            float(heading[peak]), avg_lat_speed, peak_lat_speed, lanes, float(score),
        ))
    return windows


def compatible_sequence(first, second, time):
    gap = time[second.start] - time[first.end]
    alignment = wrap_angle(second.axis_angle - first.axis_angle)
    return 0 <= gap <= MAX_SEQUENCE_GAP_SEC and abs(np.degrees(alignment)) <= MAX_SEQUENCE_HEADING_DEG


def select_maneuvers(windows, xy, time):
    # Search all single-lane windows for a return pair before choosing a representative
    # window. Greedy deduplication could discard the window that closes the return.
    singles = sorted((w for w in windows if w.lane_count == 1),
                     key=lambda w: (w.start, w.end, w.score))
    returns = []
    for i, first in enumerate(singles):
        for second in singles[i + 1:]:
            if time[second.start] - time[first.end] > MAX_SEQUENCE_GAP_SEC:
                break
            if first.direction == second.direction or not compatible_sequence(first, second, time):
                continue
            normal = np.array([-np.sin(first.axis_angle), np.cos(first.axis_angle)])
            residual = abs(float((xy[second.last] - xy[first.first]) @ normal))
            if residual <= MAX_RETURN_OFFSET_M:
                returns.append((first.score + second.score + residual, first, second))
    if returns:
        _, first, second = min(returns, key=lambda item: item[0])
        return "return_lane_change", [first, second]

    # Prefer higher-quality aligned windows rather than unconditionally favoring multi-lane sweeps.
    distinct = []
    for window in sorted(windows, key=lambda w: (w.score, -w.lane_count, w.start, w.end)):
        if all(window.end <= prior.start or window.start >= prior.end for prior in distinct):
            distinct.append(window)
    sequences = []
    for window in sorted(distinct, key=lambda w: w.start):
        if sequences:
            anchor = sequences[-1][0]
            previous = sequences[-1][-1]
            anchor_align_deg = abs(np.degrees(wrap_angle(window.axis_angle - anchor.axis_angle)))
            if (
                previous.direction == window.direction
                and compatible_sequence(previous, window, time)
                and anchor_align_deg <= MAX_SEQUENCE_HEADING_DEG
            ):
                sequences[-1].append(window)
                continue
        sequences.append([window])
    continuous = [
        group for group in sequences
        if sum(w.lane_count for w in group) >= 2
        and sum(abs(w.lateral_m) for w in group) >= MIN_MULTI_LATERAL_M
    ]
    if continuous:
        best = min(continuous, key=lambda g: (sum(w.score for w in g) / len(g), -sum(w.lane_count for w in g)))
        return "same_direction_lane_change", best
    if singles:
        best = min(singles, key=lambda w: (w.score, w.start, w.end))
        return f"single_{best.direction}_lane_change", [best]
    return None, []


def fine_trajectory_windows(xy, time, yaw):
    """Detect single straight-road lane changes at full frame rate, including crisp narrower shifts."""
    n_pts = len(xy)
    if n_pts < 9:
        return []
    dt = np.diff(time)
    if np.any(dt <= 0):
        return []
    med_dt = float(np.median(dt))
    if med_dt <= 0:
        return []
    max_dt = max(0.75, 1.5 * med_dt)
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / dt
    breaks = np.r_[0, np.cumsum((dt > max_dt) | (speed < 5.0) | (speed > 55.0))]
    ts = max(1, round(FINE_TANGENT_SEC / med_dt))
    min_steps = max(2 * ts + 1, int(round(FINE_MIN_WINDOW_SEC / med_dt)))
    max_steps = max(min_steps, int(round(FINE_MAX_WINDOW_SEC / med_dt)))
    if min_steps >= n_pts:
        return []
    starts = np.arange(n_pts)[:, None]
    ends = starts + np.arange(min_steps, max_steps + 1)
    valid = ends < n_pts
    starts, ends = np.broadcast_to(starts, ends.shape)[valid], ends[valid]
    if not len(starts):
        return []
    duration = time[ends] - time[starts]
    approach = xy[starts + ts] - xy[starts]
    departure = xy[ends] - xy[ends - ts]
    headings = np.arctan2(approach[:, 1], approach[:, 0])
    exit_headings = np.arctan2(departure[:, 1], departure[:, 0])
    heading_delta = wrap_angle(exit_headings - headings)
    hd_deg_all = np.abs(np.degrees(heading_delta))
    axis_angle = headings + heading_delta / 2
    x_axis = np.column_stack((np.cos(axis_angle), np.sin(axis_angle)))
    y_axis = np.column_stack((-x_axis[:, 1], x_axis[:, 0]))
    displacement = xy[ends] - xy[starts]
    lateral = (displacement * y_axis).sum(axis=1)
    forward = (displacement * x_axis).sum(axis=1)
    magnitude = np.abs(lateral)
    full_band = (magnitude >= MIN_LATERAL_M) & (magnitude <= MAX_LATERAL_M)
    small_band = (
        (magnitude >= SMALL_MIN_LATERAL_M)
        & (magnitude < MIN_LATERAL_M)
        & (hd_deg_all <= SMALL_MAX_ENDPOINT_HEADING_DEG)
        & (duration <= SMALL_MAX_WINDOW_SEC)
    )
    keep = (
        (duration >= FINE_MIN_WINDOW_SEC)
        & (duration <= FINE_MAX_WINDOW_SEC)
        & (full_band | small_band)
        & (breaks[starts] == breaks[ends])
        & (forward >= 35.0)
        & (hd_deg_all <= FINE_MAX_ENDPOINT_HEADING_DEG)
    )
    yaw_deg = np.rad2deg(np.unwrap(yaw) - yaw[0])
    windows = []
    for k in np.flatnonzero(keep):
        first, last = int(starts[k]), int(ends[k])
        mag = float(magnitude[k])
        is_small = mag < MIN_LATERAL_M
        sign = float(np.sign(lateral[k]))
        local = xy[first:last + 1] - xy[first]
        progress = (local @ y_axis[k]) * sign
        forward_steps = np.diff(local @ x_axis[k])
        lateral_steps = np.diff(progress)
        dt_steps = dt[first:last]
        neg_limit = -SMALL_MAX_BACKTRACK_M if is_small else -0.7
        if lateral_steps[lateral_steps < 0].sum() < neg_limit or np.any(forward_steps <= 0):
            continue

        pre_turn = None
        if first >= ts and breaks[first - ts] == breaks[first]:
            pre_vec = xy[first] - xy[first - ts]
            pre_turn = float(np.degrees(wrap_angle(headings[k] - np.arctan2(pre_vec[1], pre_vec[0]))))
        post_turn = None
        if last + ts < n_pts and breaks[last] == breaks[last + ts]:
            post_vec = xy[last + ts] - xy[last]
            post_turn = float(np.degrees(wrap_angle(np.arctan2(post_vec[1], post_vec[0]) - exit_headings[k])))
        mid_turn = float(np.degrees(heading_delta[k]))
        if pre_turn is not None and post_turn is not None:
            same_sign = (pre_turn * post_turn > 0) and (pre_turn * mid_turn >= 0)
            if same_sign and abs(pre_turn + mid_turn + post_turn) > MAX_CONTEXT_CURVE_DEG:
                continue

        heading = np.degrees(np.arctan2(lateral_steps, forward_steps))
        peak = int(np.argmax(heading))
        if heading[peak] < MIN_MANEUVER_HEADING_DEG:
            continue
        min_prom = SMALL_MIN_PEAK_PROMINENCE_DEG if is_small else MIN_PEAK_PROMINENCE_DEG
        if (heading[peak] - heading[0]) < min_prom or (heading[peak] - heading[-1]) < min_prom:
            continue

        lateral_speeds = lateral_steps / dt_steps
        peak_lat_speed = float(np.max(lateral_speeds))
        if peak_lat_speed < MIN_PEAK_LATERAL_SPEED_MPS:
            continue
        max_edge = SMALL_MAX_EDGE_LATERAL_SPEED_MPS if is_small else MAX_EDGE_LATERAL_SPEED_MPS
        if abs(float(lateral_speeds[0])) > max_edge or abs(float(lateral_speeds[-1])) > max_edge:
            continue

        start, end = np.searchsorted(np.maximum.accumulate(progress),
                                     progress[-1] * np.asarray(EVENT_PROGRESS))
        start = first + max(0, int(start) - 1)
        end = first + min(len(progress) - 1, int(end))
        active_dur = float(time[end] - time[start])
        if active_dur <= 0:
            continue
        active_lat = float(progress[end - first] - progress[start - first])
        avg_lat_speed = active_lat / active_dur
        min_avg = SMALL_MIN_AVG_LATERAL_SPEED_MPS if is_small else MIN_AVG_LATERAL_SPEED_MPS
        if avg_lat_speed < min_avg:
            continue

        if is_small:
            seg_yaw = yaw_deg[first:last + 1] * sign
            ypk = int(np.argmax(seg_yaw))
            y_rise = float(seg_yaw[ypk] - seg_yaw[:ypk + 1].min()) if ypk > 0 else 0.0
            y_fall = float(seg_yaw[ypk] - seg_yaw[ypk:].min()) if ypk < len(seg_yaw) - 1 else 0.0
            if min(y_rise, y_fall) < SMALL_MIN_HEADING_EXCURSION_DEG:
                continue

        edge_heading_err = float(abs(heading[0]) + abs(heading[-1]))
        score = abs(mag - 3.6) + 0.30 * abs(mid_turn) + 0.15 * edge_heading_err
        windows.append(Maneuver(
            first, last, start, end, min(end, max(start, first + peak + 1)),
            float(lateral[k]), float(axis_angle[k]), mid_turn,
            float(heading[peak]), avg_lat_speed, peak_lat_speed, 1, float(score),
        ))
    return windows


def curvature_pulse_maneuver(xy, time, yaw):
    """Detect a single lane change on a gently curving or clip-boundary highway via curvature pulse."""
    n_pts = len(xy)
    if n_pts < 16:
        return None
    dt = np.diff(time)
    if np.any(dt <= 0):
        return None
    med_dt = float(np.median(dt))
    if med_dt <= 0:
        return None
    max_dt = max(0.75, 1.5 * med_dt)
    step_dist = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    speed = step_dist / dt
    breaks = np.r_[0, np.cumsum((dt > max_dt) | (speed < 5.0) | (speed > 55.0))]
    arc = np.r_[0.0, np.cumsum(step_dist)]
    yaw_u = np.unwrap(yaw)
    win = max(2, int(round(CURVE_PULSE_WINDOW_SEC / med_dt)))
    if n_pts <= win + 9:
        return None
    span_s = arc[win:] - arc[:-win]
    kappa = (yaw_u[win:] - yaw_u[:-win]) / np.maximum(span_s, 1.0)
    tk = 0.5 * (time[win:] + time[:-win])
    sk = 0.5 * (arc[win:] + arc[:-win])
    nk = len(kappa)
    half_win = win // 2
    best = None

    for ip in range(4, nk - 2):
        for sign in (1.0, -1.0):
            kp = float(sign * kappa[ip])
            if kp < CURVE_PULSE_MIN_PEAK_CURVATURE:
                continue
            pre_idx = [j for j in range(max(0, ip - 3 * win), ip - 1)
                       if 2.0 <= tk[ip] - tk[j] <= 6.0]
            post_idx = [j for j in range(ip + 2, min(nk, ip + 3 * win + 1))
                        if 1.5 <= tk[j] - tk[ip] <= 6.0]
            if len(pre_idx) < 4 or not post_idx:
                continue
            k_pre_vals = sign * kappa[pre_idx]
            k_pre_med = float(np.median(k_pre_vals))
            k_pre_std = float(np.std(k_pre_vals))
            if abs(k_pre_med) > CURVE_PULSE_MAX_BASELINE_CURVATURE or k_pre_std > CURVE_PULSE_MAX_BASELINE_STD:
                continue
            jr = min(post_idx, key=lambda j: float(sign * kappa[j]))
            kr = float(sign * kappa[jr])
            prom = min(kp - k_pre_med, kp - kr)
            rebound = k_pre_med - kr
            if prom < CURVE_PULSE_MIN_PROMINENCE or rebound < CURVE_PULSE_MIN_REBOUND:
                continue
            jl = pre_idx[-1]
            dur_pulse = float(tk[jr] - tk[jl])
            if not (CURVE_PULSE_MIN_DURATION_SEC <= dur_pulse <= CURVE_PULSE_MAX_DURATION_SEC):
                continue
            f_pre0 = max(0, pre_idx[0])
            f_pre1 = min(n_pts - 1, jl + half_win)
            f_end = min(n_pts - 1, jr + half_win)
            if f_end <= f_pre1 + 4 or breaks[f_pre0] != breaks[f_end]:
                continue
            if float(np.max(speed[f_pre1:f_end])) < CURVE_PULSE_MIN_SPEED_MPS:
                continue
            seg_s = sk[jl:jr + 1]
            k_lin = k_pre_med + (kr - k_pre_med) * (seg_s - seg_s[0]) / max(float(seg_s[-1] - seg_s[0]), 1.0)
            excess_deg = float(np.degrees(np.trapz(np.maximum(sign * kappa[jl:jr + 1] - k_lin, 0.0), seg_s)))
            if excess_deg < CURVE_PULSE_MIN_EXCESS_HEADING_DEG:
                continue

            baseline_fit = np.polyfit(arc[f_pre0:f_pre1 + 1], yaw_u[f_pre0:f_pre1 + 1], 1)
            rel_yaw = sign * (yaw_u[f_pre1:f_end + 1] - np.polyval(baseline_fit, arc[f_pre1:f_end + 1]))
            seg_ds = np.diff(arc[f_pre1:f_end + 1])
            seg_dt = dt[f_pre1:f_end]
            mid_rel = 0.5 * (rel_yaw[:-1] + rel_yaw[1:])
            lat_steps = seg_ds * np.sin(mid_rel)
            lat_pre = float(np.sum(lat_steps))
            peak_heading_deg = float(np.degrees(np.max(rel_yaw)))
            if not (CURVE_PULSE_MIN_LATERAL_M <= lat_pre <= CURVE_PULSE_MAX_LATERAL_M):
                continue
            if peak_heading_deg < CURVE_PULSE_MIN_PEAK_HEADING_DEG:
                continue
            if lat_steps[lat_steps < 0].sum() < -CURVE_PULSE_MAX_BACKTRACK_M:
                continue

            progress = np.r_[0.0, np.cumsum(lat_steps)]
            start, end = np.searchsorted(np.maximum.accumulate(progress),
                                         progress[-1] * np.asarray(EVENT_PROGRESS))
            start = f_pre1 + max(0, int(start) - 1)
            end = f_pre1 + min(len(progress) - 1, int(end))
            active_dur = float(time[end] - time[start])
            if active_dur <= 0:
                continue
            avg_lat_speed = float((progress[end - f_pre1] - progress[start - f_pre1]) / active_dur)
            peak_lat_speed = float(np.max(lat_steps / seg_dt))
            if avg_lat_speed < MIN_AVG_LATERAL_SPEED_MPS or peak_lat_speed < MIN_PEAK_LATERAL_SPEED_MPS:
                continue

            peak_idx = min(end, max(start, f_pre1 + int(np.argmax(rel_yaw))))
            axis_angle = float(yaw_u[f_pre1])
            endpoint_deg = float(np.degrees(yaw_u[f_end] - yaw_u[f_pre1]))
            maneuver = Maneuver(
                f_pre1, f_end, start, end, peak_idx,
                float(sign * lat_pre), axis_angle, endpoint_deg,
                peak_heading_deg, avg_lat_speed, peak_lat_speed, 1,
                float(abs(lat_pre - 3.6)),
            )
            if best is None or excess_deg > best[0]:
                best = (excess_deg, maneuver)
    return best[1] if best is not None else None


def has_lane_change_trajectory(xy, time, yaw, stride=2):
    """Return True if full-rate ego poses match any straight or gentle-curve lane change."""
    if len(xy) >= 5 * stride:
        xy_s = xy[::stride]
        time_s = time[::stride]
        _, moves = select_maneuvers(trajectory_windows(xy_s, time_s, stride), xy_s, time_s)
        if moves:
            return True
    elif len(xy) >= 5:
        _, moves = select_maneuvers(trajectory_windows(xy, time, 1), xy, time)
        if moves:
            return True
    if fine_trajectory_windows(xy, time, yaw):
        return True
    return curvature_pulse_maneuver(xy, time, yaw) is not None


def event_interval(start, end, indices, video_ids, times):
    return {
        "start_frame": video_ids[start],
        "end_frame": video_ids[end],
        "start_lmdb_idx": indices[start],
        "end_lmdb_idx": indices[end],
        "start_timestamp_ns": times[start],
        "end_timestamp_ns": times[end],
        "duration_sec": round((times[end] - times[start]) / 1e9, 3),
    }


def pad_event_interval(event, dataset, txn, clip_start, clip_end, previous=None):
    padding_ns = round(EVENT_PADDING_SEC * 1e9)
    for side, step, limit in (("start", -1, clip_start), ("end", 1, clip_end)):
        index = event[f"{side}_lmdb_idx"]
        video_id = event[f"{side}_frame"]
        timestamp = original_time = event[f"{side}_timestamp_ns"]
        target = original_time + step * padding_ns
        event[f"unpadded_{side}_frame"] = video_id
        if previous:
            prior_index = previous[f"{side}_lmdb_idx"]
            prior_time = previous[f"{side}_timestamp_ns"]
            if clip_start <= prior_index <= clip_end:
                event[f"previous_{side}_frame"] = previous[f"{side}_frame"]
                prior_target = prior_time + step * round(EXTRA_PADDING_SEC * 1e9)
                if step * (prior_target - target) > 0:
                    target = prior_target
                if step * (prior_index - index) > 0:
                    index, timestamp, video_id = prior_index, prior_time, previous[f"{side}_frame"]
        while index != limit and step * (target - timestamp) > 0:
            frame = dataset.decode_frame(index + step, txn)
            next_time = int(frame["tokens"]["timestamp"])
            if step * (next_time - timestamp) <= 0:
                break
            if abs(next_time - target) > abs(timestamp - target):
                break
            index += step
            timestamp = next_time
            video = (frame.get("sensor") or {}).get("video_info") or {}
            video_id = int(video.get("video_id", index - clip_start))
        event[f"{side}_frame"] = video_id
        event[f"{side}_lmdb_idx"] = index
        event[f"{side}_timestamp_ns"] = timestamp
        event[f"{side}_padding_sec"] = round(abs(timestamp - original_time) / 1e9, 3)
    event["duration_sec"] = round((event["end_timestamp_ns"] - event["start_timestamp_ns"]) / 1e9, 3)


def _decode_pose_frame(dataset, txn, index, clip_start):
    frame = dataset.decode_frame(index, txn)
    ego = ((frame.get("calibration") or {}).get("ego") or {}).get("ego2global")
    pose = np.asarray(ego, dtype=float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        return None
    stamp = int(frame["tokens"]["timestamp"])
    video = (frame.get("sensor") or {}).get("video_info") or {}
    video_id = int(video.get("video_id", index - clip_start))
    return pose, stamp, video_id


def scan_clip(dataset, txn, start, end, stride, reject_stats=None):
    indices = list(range(start, end + 1, stride))
    if len(indices) < 5:
        return "short_clip", None
    decoded = {}
    poses, times, video_ids = [], [], []
    for index in indices:
        item = _decode_pose_frame(dataset, txn, index, start)
        if item is None:
            return "invalid_pose", None
        decoded[index] = item
        pose, stamp, video_id = item
        poses.append(pose)
        times.append(stamp)
        video_ids.append(video_id)
    poses = np.asarray(poses)
    xy = poses[:, :2, 3]
    time = (np.asarray(times) - times[0]) / 1e9
    windows = trajectory_windows(xy, time, stride, reject_stats=reject_stats)
    maneuver_type, moves = select_maneuvers(windows, xy, time)
    active_indices, active_video_ids, active_times, active_xy, active_time = (
        indices, video_ids, times, xy, time
    )
    if not moves:
        full_indices = list(range(start, end + 1))
        full_poses, full_times, full_video_ids = [], [], []
        full_ok = True
        for index in full_indices:
            item = decoded.get(index)
            if item is None:
                item = _decode_pose_frame(dataset, txn, index, start)
            if item is None:
                full_ok = False
                break
            pose, stamp, video_id = item
            full_poses.append(pose)
            full_times.append(stamp)
            full_video_ids.append(video_id)
        if full_ok and len(full_poses) >= 9:
            full_poses = np.asarray(full_poses)
            full_xy = full_poses[:, :2, 3]
            full_time = (np.asarray(full_times) - full_times[0]) / 1e9
            full_yaw = np.arctan2(full_poses[:, 1, 0], full_poses[:, 0, 0])
            fine_windows = fine_trajectory_windows(full_xy, full_time, full_yaw)
            if fine_windows:
                best = min(fine_windows, key=lambda w: (w.score, w.start, w.end))
                maneuver_type, moves = f"single_{best.direction}_lane_change", [best]
            else:
                pulse = curvature_pulse_maneuver(full_xy, full_time, full_yaw)
                if pulse is not None:
                    maneuver_type, moves = f"single_{pulse.direction}_lane_change", [pulse]
            if moves:
                active_indices, active_video_ids, active_times, active_xy, active_time = (
                    full_indices, full_video_ids, full_times, full_xy, full_time
                )
    if not moves:
        return "no_trajectory_match", None
    first, last = moves[0], moves[-1]
    peak = max(moves, key=lambda move: move.peak_heading_deg).peak
    event = event_interval(first.start, last.end, active_indices, active_video_ids, active_times)
    event.update(key_frame=active_video_ids[peak], crossing_frame=None,
                 video_start_timestamp_ns=video_frame_timestamp(dict(zip(active_video_ids, active_times)), 0))
    details = []
    for move in moves:
        detail = event_interval(move.start, move.end, active_indices, active_video_ids, active_times)
        detail.update(direction=move.direction, estimated_lane_changes=move.lane_count,
                      signed_lateral_offset_m=round(move.lateral_m, 3),
                      endpoint_heading_delta_deg=round(move.endpoint_heading_deg, 3),
                      peak_relative_heading_deg=round(move.peak_heading_deg, 3),
                      avg_lateral_speed_mps=round(move.avg_lateral_speed_mps, 3),
                      peak_lateral_speed_mps=round(move.peak_lateral_speed_mps, 3))
        details.append(detail)
    if len(moves) == 1:
        net_lateral = first.lateral_m
    else:
        normal = np.array([-np.sin(first.axis_angle), np.cos(first.axis_angle)])
        net_lateral = float((active_xy[last.last] - active_xy[first.first]) @ normal)
    return maneuver_type, {
        "maneuver_type": maneuver_type,
        "direction": first.direction,
        "directions": [move.direction for move in moves],
        "estimated_lane_changes": sum(move.lane_count for move in moves),
        "start_video_id": active_video_ids[first.first],
        "end_video_id": active_video_ids[last.last],
        "start_lmdb_idx": active_indices[first.first],
        "end_lmdb_idx": active_indices[last.last],
        "duration_sec": round(float(active_time[last.last] - active_time[first.first]), 3),
        "signed_lateral_offset_m": round(net_lateral, 3),
        "maneuvers": details,
        "event": event,
    }


def scan_chunk(directory, scenes, stride, previous_events=None):
    dataset = LMDBClipDataset(str(directory), readahead=True)
    results = {}
    counts = Counter()
    reject_stats = Counter()
    try:
        with dataset.env.begin() as txn:
            for clip_id, start, end in scenes:
                status, evidence = scan_clip(dataset, txn, start, end, stride, reject_stats=reject_stats)
                counts[status] += 1
                if evidence is not None:
                    prior = previous_events.get(clip_id) if previous_events else None
                    pad_event_interval(evidence["event"], dataset, txn, start, end, prior)
                    results[clip_id] = (status, evidence)
    finally:
        dataset.close()
    return results, counts, reject_stats


def main(kind=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--tags-dir", type=Path)
    sources.add_argument("--trajectory-dir", type=Path,
                         help="Recheck a previous candidate subset. Use --tags-dir for full coverage.")
    parser.add_argument("--previous-events-json", type=Path,
                        help="Expand previous event intervals by one second per side when they extend farther.")
    parser.add_argument("--index-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--frame-stride", type=int, choices=(1, 2), default=2,
                        help="LMDB frame stride. The source clips are approximately 2 Hz.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--min-peak-speed-mps", type=float, default=DEFAULT_SPEED_MPS,
                        help="Require peak speed strictly above this value.")
    parser.add_argument("--speed-cache-dir", type=Path,
                        help="Resume or share the peak-speed scan with highway straight driving.")
    args = parser.parse_args()
    indexes = sorted(args.index_dir.glob("*_scene_index.json"))
    target_dir = args.output_dir / "highway_straight_lane_change" if kind else args.output_dir
    if args.workers < 1 or not indexes or target_dir.exists():
        parser.error("Supply scene indexes, positive workers, and a fresh output directory")
    if not math.isfinite(args.min_peak_speed_mps) or args.min_peak_speed_mps < 0:
        parser.error("Speed threshold must be finite and nonnegative")
    if args.trajectory_dir:
        new_layout = (args.trajectory_dir / "summary.json").is_file()
        summary_path = args.trajectory_dir / ("summary.json" if new_layout else "filter_summary.json")
        candidates_path = args.trajectory_dir / ("hits.jsonl" if new_layout else "clip_tags.jsonl")
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if args.frame_stride != previous["frame_stride"]:
            parser.error("Use the same frame stride as the previous scan")
        files = [candidates_path]
        previous_candidates = args.trajectory_dir / "trajectory_candidates.jsonl"
        if previous_candidates.is_file():
            files.append(previous_candidates)
    else:
        files = tag_files(args.tags_dir)
        if not files:
            parser.error(f"No clip tag shards under {args.tags_dir}")
    tagged, scanned_records = read_tag_rows(files)
    candidates, speed_gate = speed_candidates(
        tagged, files, indexes, args.speed_cache_dir or (args.output_dir / "highway_speed_gate"),
        args.workers, args.min_peak_speed_mps,
    )
    chunks, missing = scene_chunks(indexes, candidates)
    previous_events = {}
    if args.previous_events_json:
        payload = json.loads(args.previous_events_json.read_text(encoding="utf-8"))
        previous_events = {clip_id: row["event"] for clip_id, row in payload["clips"].items()}
    print(f"Indexed {len(candidates) - len(missing)}/{len(candidates)} highway straight clips", flush=True)
    out_dir = args.output_dir / "highway_straight_lane_change" if kind else args.output_dir
    hits_name = "hits.jsonl" if out_dir != args.output_dir else "clip_tags.jsonl"
    summary_name = "summary.json" if out_dir != args.output_dir else "filter_summary.json"
    results = {}
    by_index = {}
    outcomes = Counter()
    window_rejects = Counter()
    scanned_clips = 0

    def publish(status):
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        classes = Counter()
        for clip_id, row in candidates.items():
            if clip_id not in results:
                continue
            evidence = results[clip_id]
            maneuver_type = evidence["maneuver_type"]
            label = LANE_CHANGE_LABELS[maneuver_type]
            directions = {"left": "向左", "right": "向右"}
            sequence = " → ".join(directions[direction] for direction in evidence["directions"])
            exported = span_record(row, "highway_straight_lane_change", f"{label} · {sequence}",
                                   event=evidence["event"], sub_type=maneuver_type, sub_type_zh=label)
            exported["lane_change_evidence"] = evidence
            exported.pop("map_evidence", None)
            classes[maneuver_type] += 1
            records.append(exported)
        _atomic_write_jsonl(out_dir / hits_name, records)
        summary = {
            "scenario": "highway_straight_lane_change",
            "tags_dir": str(args.tags_dir) if args.tags_dir else None,
            "trajectory_dir": str(args.trajectory_dir) if args.trajectory_dir else None,
            "previous_events_json": str(args.previous_events_json) if args.previous_events_json else None,
            "pose_source": "calibration.ego.ego2global",
            "speed_gate": speed_gate,
            "thresholds": {
                "lateral_offset_m": [MIN_LATERAL_M, MAX_LATERAL_M],
                "analysis_window_sec": [MIN_WINDOW_SEC, MAX_WINDOW_SEC],
                "max_endpoint_heading_delta_deg": MAX_ENDPOINT_HEADING_DEG,
                "max_context_curve_deg": MAX_CONTEXT_CURVE_DEG,
                "min_lateral_heading_deg": MIN_MANEUVER_HEADING_DEG,
                "min_peak_prominence_deg": MIN_PEAK_PROMINENCE_DEG,
                "min_avg_lateral_speed_mps": MIN_AVG_LATERAL_SPEED_MPS,
                "min_multi_avg_lateral_speed_mps": MIN_MULTI_AVG_LATERAL_SPEED_MPS,
                "min_peak_lateral_speed_mps": MIN_PEAK_LATERAL_SPEED_MPS,
                "max_edge_lateral_speed_mps": MAX_EDGE_LATERAL_SPEED_MPS,
                "continuous_lateral_offset_m": [MIN_MULTI_LATERAL_M, MAX_MULTI_LATERAL_M],
                "continuous_window_max_sec": MAX_MULTI_WINDOW_SEC,
                "sequence_max_gap_sec": MAX_SEQUENCE_GAP_SEC,
                "sequence_max_heading_difference_deg": MAX_SEQUENCE_HEADING_DEG,
                "return_max_residual_lateral_m": MAX_RETURN_OFFSET_M,
                "event_lateral_progress": list(EVENT_PROGRESS),
                "event_padding_sec": EVENT_PADDING_SEC,
                "previous_event_extra_padding_sec": EXTRA_PADDING_SEC,
                "fine_fallback": {
                    "tangent_sec": FINE_TANGENT_SEC,
                    "window_sec": [FINE_MIN_WINDOW_SEC, FINE_MAX_WINDOW_SEC],
                    "max_endpoint_heading_delta_deg": FINE_MAX_ENDPOINT_HEADING_DEG,
                    "small_lateral_offset_m": [SMALL_MIN_LATERAL_M, MIN_LATERAL_M],
                    "small_max_window_sec": SMALL_MAX_WINDOW_SEC,
                    "small_max_endpoint_heading_delta_deg": SMALL_MAX_ENDPOINT_HEADING_DEG,
                    "small_min_peak_prominence_deg": SMALL_MIN_PEAK_PROMINENCE_DEG,
                    "small_min_heading_excursion_deg": SMALL_MIN_HEADING_EXCURSION_DEG,
                    "small_min_avg_lateral_speed_mps": SMALL_MIN_AVG_LATERAL_SPEED_MPS,
                    "small_max_edge_lateral_speed_mps": SMALL_MAX_EDGE_LATERAL_SPEED_MPS,
                    "small_max_backtrack_m": SMALL_MAX_BACKTRACK_M,
                },
                "curvature_pulse_fallback": {
                    "window_sec": CURVE_PULSE_WINDOW_SEC,
                    "min_speed_mps": CURVE_PULSE_MIN_SPEED_MPS,
                    "max_baseline_curvature_rad_per_m": CURVE_PULSE_MAX_BASELINE_CURVATURE,
                    "max_baseline_std_rad_per_m": CURVE_PULSE_MAX_BASELINE_STD,
                    "min_peak_curvature_rad_per_m": CURVE_PULSE_MIN_PEAK_CURVATURE,
                    "min_prominence_rad_per_m": CURVE_PULSE_MIN_PROMINENCE,
                    "min_rebound_rad_per_m": CURVE_PULSE_MIN_REBOUND,
                    "duration_sec": [CURVE_PULSE_MIN_DURATION_SEC, CURVE_PULSE_MAX_DURATION_SEC],
                    "min_excess_heading_deg": CURVE_PULSE_MIN_EXCESS_HEADING_DEG,
                    "min_peak_heading_deg": CURVE_PULSE_MIN_PEAK_HEADING_DEG,
                    "lateral_offset_m": [CURVE_PULSE_MIN_LATERAL_M, CURVE_PULSE_MAX_LATERAL_M],
                },
            },
            "frame_stride": args.frame_stride,
            "scanned_tag_records": scanned_records,
            "candidate_clips": len(candidates),
            "scanned_clips": scanned_clips,
            "missing_scene_index": sorted(missing),
            "outcomes": dict(outcomes),
            "window_reject_counts": dict(window_rejects),
            "matched_classes": dict(classes),
            "by_index": by_index,
        }
        if out_dir != args.output_dir:
            summary.update(status=status, kind="highway_straight_lane_change", hits=len(results),
                           processed=scanned_clips, eligible=len(candidates))
        _atomic_write_json(out_dir / summary_name, summary)
        events = {"schema_version": 1, "frame_index_base": 0, "clips": results}
        _atomic_write_json(out_dir / "lane_change_events.json", events)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {
            pool.submit(scan_chunk, directory, scenes, args.frame_stride,
                        {clip_id: previous_events[clip_id] for clip_id, _, _ in scenes
                         if clip_id in previous_events}): name
            for name, directory, scenes in chunks
        }
        for task in as_completed(tasks):
            name = tasks[task]
            batch, counts, reject_stats = task.result()
            by_index.setdefault(name, Counter()).update(counts)
            outcomes.update(counts)
            window_rejects.update(reject_stats)
            count = sum(counts.values())
            scanned_clips += count
            for clip_id, (status, evidence) in batch.items():
                results[clip_id] = dict(evidence, status=status, scene_index=name)
            if scanned_clips % 1200 < count or scanned_clips == len(candidates) - len(missing):
                print(f"Scanned {scanned_clips}/{len(candidates)}; classified {len(results)}", flush=True)
                if out_dir != args.output_dir and scanned_clips % 4000 < count:
                    publish("running")

    publish("complete")
    print(f"Saved results to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
