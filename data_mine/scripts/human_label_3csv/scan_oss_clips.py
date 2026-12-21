#!/usr/bin/env python3
"""Scan a CSV directly in OSS, or run the legacy LMDB fallback selection:
  - image_virtual_camera/front_wide_110/  (frame IDs + nanosecond timestamps)
  - ego_raw/IE_post_traj.asc              (100Hz NovAtel INSPVAXA -> UTM ego poses)
  - result_path/lb_all.json               (global vector road GT -> UTM + centerline chain merge)

Applies the exact geometric/kinematic rules from:
  - filter_highway_map.py
  - filter_highway_straight_lane_change.py
  - filter_roundabout_map.py
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pyproj import Transformer

DATA_MINE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DATA_MINE))
sys.path.insert(0, str(DATA_MINE / "scripts"))

from clip_tagger.lmdb_loader import LMDBClipDataset
import filter_highway_map as hmap
import filter_highway_straight_lane_change as hlc
import filter_roundabout_map as rb
from highway_speed_gate import DEFAULT_SPEED_MPS

BASE_DIR = DATA_MINE.parent
INPUT_DIR = BASE_DIR / "inputs"
INDEX_DIR = DATA_MINE / "outputs" / "scene_index"
OUT_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_mining_work"

GPS_EPOCH_UNIX = 315964800.0
GPS_LEAP_SEC = 18.0
FW_RE = re.compile(r"(?<!\d)(\d{13}|\d{16}|\d{19})_\d+_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
FRONT_VIEW = Path("image_virtual_camera/front_wide_110")
FRONT_CALIBRATION = Path("calib_virtual_camera/calib_cam_front_wide_fov110.json")
EGO_TRAJECTORY = Path("ego_raw/IE_post_traj.asc")
SCAN_VERSION = 3

_TRANSFORMERS = {}


def get_utm_transformer(zone: int) -> Transformer:
    tr = _TRANSFORMERS.get(zone)
    if tr is None:
        tr = Transformer.from_crs(
            "EPSG:4326",
            f"+proj=utm +zone={zone} +datum=WGS84 +units=m +no_defs",
            always_xy=True,
        )
        _TRANSFORMERS[zone] = tr
    return tr


def strip_gm(name: str) -> str:
    return name[:-3] if name.endswith("_GM") else name


def _to_ns(ts_str: str) -> int:
    val = int(ts_str)
    if len(ts_str) == 19:
        return val
    if len(ts_str) == 16:
        return val * 1000
    if len(ts_str) == 13:
        return val * 1_000_000
    return val


def list_camera_frames(clip_path: Path):
    """Return sorted list of (frame_id, timestamp_ns, filename) from image_virtual_camera."""
    cam_dir = clip_path / FRONT_VIEW
    if not cam_dir.is_dir():
        return [], None
    frames = []
    for name in os.listdir(cam_dir):
        m = FW_RE.search(name)
        if m:
            frames.append((int(m.group(2)), _to_ns(m.group(1)), name))
    frames.sort(key=lambda x: (x[0], x[1]))
    # Deduplicate frame_ids if any
    dedup = []
    seen = set()
    for fid, ts, name in frames:
        if fid not in seen:
            seen.add(fid)
            dedup.append((fid, ts, name))
    return dedup, cam_dir.name


def parse_ie_post_traj(path: Path):
    ts_list, lat_list, lon_list, az_list = [], [], [], []
    with path.open("r", encoding="utf-8-sig", errors="ignore") as f:
        for line in f:
            if ";" not in line:
                continue
            hdr, body = line.split(";", 1)
            hp = hdr.split(",")
            bp = body.split(",")
            if len(hp) < 7 or len(bp) < 12:
                continue
            try:
                week = int(hp[5])
                sow = float(hp[6])
                lat = float(bp[2])
                lon = float(bp[3])
                az = float(bp[11])
            except ValueError:
                continue
            if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(az)):
                continue
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                continue
            utc = GPS_EPOCH_UNIX + week * 604800.0 + sow - GPS_LEAP_SEC
            ts_list.append(utc)
            lat_list.append(lat)
            lon_list.append(lon)
            az_list.append(az)
    if len(ts_list) < 2:
        return None
    ts = np.asarray(ts_list, dtype=np.float64)
    lat = np.asarray(lat_list, dtype=np.float64)
    lon = np.asarray(lon_list, dtype=np.float64)
    az = np.asarray(az_list, dtype=np.float64)
    order = np.argsort(ts)
    ts, lat, lon, az = ts[order], lat[order], lon[order], az[order]
    keep = np.r_[True, np.diff(ts) > 1e-6]
    ts, lat, lon, az = ts[keep], lat[keep], lon[keep], az[keep]
    if len(ts) < 2:
        return None
    return ts, lat, lon, az


def build_oss_poses(clip_path: Path):
    frames, cam_name = list_camera_frames(clip_path)
    if len(frames) < 2:
        return "no_frames", None
    ie_path = clip_path / EGO_TRAJECTORY
    if not ie_path.is_file():
        return "no_ie_traj", None
    parsed = parse_ie_post_traj(ie_path)
    if parsed is None:
        return "invalid_ie_traj", None
    ts_ie, lat_ie, lon_ie, az_ie = parsed
    zone = int((float(np.median(lon_ie)) + 180.0) // 6.0) + 1
    tr = get_utm_transformer(zone)
    ux_ie, uy_ie = tr.transform(lon_ie, lat_ie)
    az_unwrapped = np.unwrap(np.deg2rad(az_ie))

    fids = [f[0] for f in frames]
    fts_ns = [f[1] for f in frames]
    fts_sec = np.asarray(fts_ns, dtype=np.float64) / 1e9
    if np.any(np.diff(fts_sec) <= 0):
        return "non_monotonic_frame_ts", None
    # Verify trajectory covers frame span (with 1.0s tolerance at edges)
    if fts_sec[-1] < ts_ie[0] or fts_sec[0] > ts_ie[-1]:
        return "ie_time_disjoint", None
    if fts_sec[0] < ts_ie[0] - 1.0 or fts_sec[-1] > ts_ie[-1] + 1.0:
        return "ie_time_incomplete", None

    ux = np.interp(fts_sec, ts_ie, ux_ie)
    uy = np.interp(fts_sec, ts_ie, uy_ie)
    yaw = (math.pi / 2.0) - np.interp(fts_sec, ts_ie, az_unwrapped)
    yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
    if not (np.isfinite(ux).all() and np.isfinite(uy).all() and np.isfinite(yaw).all()):
        return "non_finite_pose", None
    return "ok", {
        "fids": fids,
        "fts_ns": fts_ns,
        "ux": ux,
        "uy": uy,
        "yaw": yaw,
        "utm_zone": zone,
        "transformer": tr,
        "cam_name": cam_name,
    }


def merge_centerline_chains(centerlines_dict, max_gap=1.5):
    """Merge 1-to-1 connected centerline successor chains (matching LMDB merged_instance)."""
    succ = {k: [] for k in centerlines_dict}
    pred = {k: [] for k in centerlines_dict}
    for k, (pts, item) in centerlines_dict.items():
        for s in (item.get("successor") or []):
            sk = str(s)
            if sk in centerlines_dict and sk != k:
                if float(np.linalg.norm(pts[-1] - centerlines_dict[sk][0][0])) <= max_gap:
                    if sk not in succ[k]:
                        succ[k].append(sk)
                    if k not in pred[sk]:
                        pred[sk].append(k)
        for p in (item.get("predecessor") or []):
            pk = str(p)
            if pk in centerlines_dict and pk != k:
                if float(np.linalg.norm(centerlines_dict[pk][0][-1] - pts[0])) <= max_gap:
                    if k not in succ[pk]:
                        succ[pk].append(k)
                    if pk not in pred[k]:
                        pred[k].append(pk)

    visited = set()
    merged = []
    starts = [
        k for k in sorted(centerlines_dict)
        if not (len(pred[k]) == 1 and len(succ[pred[k][0]]) == 1)
    ]
    for start in starts:
        if start in visited:
            continue
        chain = [start]
        visited.add(start)
        cur = start
        while len(succ[cur]) == 1:
            nxt = succ[cur][0]
            if nxt in visited or len(pred[nxt]) != 1:
                break
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        if len(chain) > 1:
            pts_cat = [centerlines_dict[chain[0]][0]]
            for cid in chain[1:]:
                p = centerlines_dict[cid][0]
                pts_cat.append(p[1:] if float(np.linalg.norm(pts_cat[-1][-1] - p[0])) < 1e-3 else p)
            merged.append((chain[0], np.vstack(pts_cat)))
    for start in sorted(centerlines_dict):
        if start in visited:
            continue
        chain = [start]
        visited.add(start)
        cur = start
        while len(succ[cur]) == 1:
            nxt = succ[cur][0]
            if nxt in visited:
                break
            chain.append(nxt)
            visited.add(nxt)
            cur = nxt
        if len(chain) > 1:
            pts_cat = [centerlines_dict[chain[0]][0]]
            for cid in chain[1:]:
                p = centerlines_dict[cid][0]
                pts_cat.append(p[1:] if float(np.linalg.norm(pts_cat[-1][-1] - p[0])) < 1e-3 else p)
            merged.append((chain[0], np.vstack(pts_cat)))
    return merged


def load_lb_all_annos(lb_path: Path, transformer: Transformer):
    try:
        data = json.loads(lb_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "no_lb_all", None
    except ValueError:
        return "invalid_lb_all", None
    if not isinstance(data, dict) or data.get("valid") is False:
        return "lb_all_invalid_flag", None
    annos = []
    cl_map = {}
    for key in ("lane", "curb", "centerline", "center_line", "stop_line", "crosswalk"):
        cat = "centerline" if key == "center_line" else key
        items = data.get(key) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            pts = item.get("points") or []
            if len(pts) < 2:
                continue
            try:
                arr = np.asarray([[float(p[0]), float(p[1])] for p in pts], dtype=float)
            except (TypeError, ValueError, IndexError):
                continue
            if not np.isfinite(arr).all():
                continue
            # Check lon/lat vs already projected meters
            if np.max(np.abs(arr[:, 0])) <= 180.0 and np.max(np.abs(arr[:, 1])) <= 90.0:
                xs, ys = transformer.transform(arr[:, 0], arr[:, 1])
                xy = np.column_stack((xs, ys))
            else:
                xy = arr
            inst = item.get("id")
            if inst is None:
                inst = item.get("ID")
            inst_s = str(inst) if inst is not None else None
            if cat == "centerline" and inst_s in cl_map:
                continue
            annos.append({
                "category": cat,
                "instance": inst_s,
                "predecessor": [str(x) for x in (item.get("predecessor") or [])],
                "successor": [str(x) for x in (item.get("successor") or [])],
                "polyline3d": [{"x": float(x), "y": float(y)} for x, y in xy],
            })
            if cat == "centerline" and inst_s is not None:
                cl_map[inst_s] = (xy, item)
    if not annos:
        return "empty_lb_all", None
    for head_id, xy in merge_centerline_chains(cl_map):
        annos.append({
            "category": "centerline",
            "instance": f"merged_{head_id}",
            "predecessor": [],
            "successor": [],
            "polyline3d": [{"x": float(x), "y": float(y)} for x, y in xy],
        })
    return "ok", annos


def run_highway_screens(pose_data):
    fids = pose_data["fids"]
    fts_ns = pose_data["fts_ns"]
    ux = pose_data["ux"]
    uy = pose_data["uy"]
    yaw = pose_data["yaw"]
    n = len(fids)
    times = np.asarray(fts_ns, dtype=np.int64)
    dt = np.diff(times) / 1e9
    if np.any(dt <= 0):
        return {"speed_status": "invalid_motion"}
    dist = np.hypot(np.diff(ux), np.diff(uy))
    peak_speed = float(np.max(dist / dt))
    if not math.isfinite(peak_speed):
        return {"speed_status": "invalid_motion"}
    if peak_speed <= DEFAULT_SPEED_MPS:
        return {"speed_status": "not_above_threshold", "peak_speed_mps": peak_speed}

    # Subsample to ~2 Hz so 2Hz-calibrated trajectory_windows & heading detectors match LMDB behavior
    med_dt = float(np.median(dt))
    hz_step = max(1, int(round(0.5 / med_dt))) if med_dt > 0 else 1
    idx_2hz = list(range(0, n, hz_step))
    time_s = (times - times[0]) / 1e9
    xy = np.column_stack((ux, uy))
    xy_2 = xy[idx_2hz]
    t_2 = time_s[idx_2hz]
    yaw_2 = yaw[idx_2hz]

    # 1. Lane change screen
    stride = 2
    maneuver_type, moves = None, []
    active_orig_idx = None
    if len(idx_2hz) >= 5 * stride:
        sub = list(range(0, len(idx_2hz), stride))
        wins = hlc.trajectory_windows(xy_2[sub], t_2[sub], stride)
        maneuver_type, moves = hlc.select_maneuvers(wins, xy_2[sub], t_2[sub])
        if moves:
            active_orig_idx = [idx_2hz[i] for i in sub]
    elif len(idx_2hz) >= 5:
        wins = hlc.trajectory_windows(xy_2, t_2, 1)
        maneuver_type, moves = hlc.select_maneuvers(wins, xy_2, t_2)
        if moves:
            active_orig_idx = idx_2hz

    if not moves and len(idx_2hz) >= 9:
        fw = hlc.fine_trajectory_windows(xy_2, t_2, yaw_2)
        if fw:
            best = min(fw, key=lambda w: (w.score, w.start, w.end))
            maneuver_type, moves = f"single_{best.direction}_lane_change", [best]
            active_orig_idx = idx_2hz
        else:
            pulse = hlc.curvature_pulse_maneuver(xy_2, t_2, yaw_2)
            if pulse is not None:
                maneuver_type, moves = f"single_{pulse.direction}_lane_change", [pulse]
                active_orig_idx = idx_2hz

    lc_result = None
    if moves:
        first, last = moves[0], moves[-1]
        start_idx = active_orig_idx[first.start]
        end_idx = active_orig_idx[last.end]
        pad_ns = round(hlc.EVENT_PADDING_SEC * 1e9)
        s_target = times[start_idx] - pad_ns
        while start_idx > 0 and times[start_idx] > s_target:
            if abs(times[start_idx - 1] - s_target) > abs(times[start_idx] - s_target):
                break
            start_idx -= 1
        e_target = times[end_idx] + pad_ns
        while end_idx < n - 1 and times[end_idx] < e_target:
            if abs(times[end_idx + 1] - e_target) > abs(times[end_idx] - e_target):
                break
            end_idx += 1
        lc_result = {
            "sub_type": maneuver_type,
            "sub_type_zh": hlc.LANE_CHANGE_LABELS[maneuver_type],
            "start_frame": int(fids[start_idx]),
            "end_frame": int(fids[end_idx]),
            "start_timestamp_ns": int(fts_ns[start_idx]),
            "end_timestamp_ns": int(fts_ns[end_idx]),
        }

    # 2. Highway go straight screen (disjoint from lane change!)
    straight_status = "lane_change_trajectory"
    straight_result = None
    if lc_result is None:
        poses_2hz = [(int(fts_ns[i]), float(ux[i]), float(uy[i]), float(yaw[i])) for i in idx_2hz]
        # Note: peak_speed already verified > 18.0 on full rate; pass 0.0 only if 2Hz slightly dipped,
        # wait: keep exact 18.0 threshold on 2Hz to stay conservative and match filter_highway_map.py!
        straight_status, motion = hmap.motion_labels(
            poses_2hz, 0, DEFAULT_SPEED_MPS,
            hmap.DEFAULT_HEADING_EXCURSION_DEG, hmap.DEFAULT_HEADING_RECOVERY_RATIO,
        )
        if straight_status == "matched" and motion is not None:
            road_class = motion["road_class"]
            straight_result = {
                "sub_type": road_class,
                "sub_type_zh": hmap.ROAD_CLASS_LABELS[road_class],
                "start_frame": int(fids[0]),
                "end_frame": int(fids[-1]),
                "start_timestamp_ns": int(fts_ns[0]),
                "end_timestamp_ns": int(fts_ns[-1]),
            }

    return {
        "speed_status": "eligible",
        "peak_speed_mps": round(peak_speed, 4),
        "num_frames": n,
        "lane_change": lc_result,
        "straight_status": straight_status,
        "straight": straight_result,
    }


def run_roundabout_screen(pose_data, result_path: Path, *, road_gt=None):
    if road_gt is None:
        road_gt = load_lb_all_annos(result_path / "lb_all.json", pose_data["transformer"])
    status, annos = road_gt
    if status != "ok":
        return {"status": status, "hit": None}
    path = np.column_stack((pose_data["ux"], pose_data["uy"]))
    hit = rb.roundabout_map_geometry(annos, path)
    if hit is None:
        return {"status": "no_roundabout_geometry", "hit": None}

    method, arcs, distances = hit
    # Compute heading motion identically to filter_roundabout_map.read_heading_motion
    fids = np.asarray(pose_data["fids"], dtype=int)
    fts_ns = pose_data["fts_ns"]
    time_s = (np.asarray(fts_ns, dtype=np.int64) - fts_ns[0]) / 1e9
    smoothing_seconds = rb.DEFAULT_SMOOTHING_SECONDS
    heading = np.unwrap(pose_data["yaw"])
    scaled_time = (time_s[:, None] - time_s) / smoothing_seconds
    weights = np.where(np.abs(scaled_time) <= 3, np.exp(-0.5 * scaled_time ** 2), 0)
    heading = np.einsum("ij,j->i", weights, heading) / weights.sum(axis=1)
    heading -= heading[0]
    distance = np.linalg.norm(np.diff(path, axis=0), axis=1)
    dt = np.diff(time_s)
    frame_steps = np.diff(fids)
    valid_steps = frame_steps > 0
    nominal_dt = float(np.median(dt[valid_steps] / frame_steps[valid_steps])) if np.any(valid_steps) else float(np.median(dt))
    rate = float(round(1.0 / nominal_dt)) if nominal_dt > 0 else 10.0
    nominal_step = int(np.median(frame_steps[valid_steps])) if np.any(valid_steps) else 1
    continuous = (frame_steps == nominal_step) & (dt <= 1.5 * nominal_dt * nominal_step)
    speed = np.full(len(distance), np.nan)
    np.divide(distance, dt, out=speed, where=continuous & (dt > 0))
    gradient = np.full(len(distance), np.nan)
    np.divide(np.abs(np.diff(heading)), distance, out=gradient, where=continuous & (distance > 1e-3))

    motion = {
        "indices": np.arange(len(fids)),
        "time": time_s,
        "video_ids": fids,
        "timestamps": fts_ns,
        "speed": speed,
        "heading": heading,
        "gradient": gradient,
        "video_rate_fps": rate,
    }
    event_rules = dict(rb.EVENT_DEFAULTS, smoothing_seconds=smoothing_seconds)
    count = int(fids[-1]) + 1
    if not np.isfinite(gradient).any():
        event = {
            "status": "invalid_motion",
            "start_frame": int(fids[0]),
            "end_frame": int(fids[-1]),
            "start_timestamp_ns": int(fts_ns[0]),
            "end_timestamp_ns": int(fts_ns[-1]),
        }
    else:
        event = rb.detect_roundabout_event(motion, count, event_rules)
        for edge in ("start", "end"):
            nearest = int(np.argmin(np.abs(fids - int(event[f"{edge}_frame"]))))
            event[f"{edge}_frame"] = int(fids[nearest])
            event[f"{edge}_timestamp_ns"] = int(fts_ns[nearest])

    return {
        "status": "matched",
        "hit": {
            "sub_type": method,
            "sub_type_zh": rb.MAP_METHOD_LABELS.get(method, method),
            "min_ego_path_to_arc_m": round(float(min(distances)), 3),
            "event_status": event["status"],
            "start_frame": int(event["start_frame"]),
            "end_frame": int(event["end_frame"]),
            "start_timestamp_ns": int(event["start_timestamp_ns"]),
            "end_timestamp_ns": int(event["end_timestamp_ns"]),
        },
    }


def process_chunk(chunk_id, tasks):
    """Process a chunk of (source, clip_name, clip_path, result_path, mode) tuples."""
    results = []
    for item in tasks:
        source, clip_name, clip_path_s, result_path_s, mode = item
        cp, rp = Path(clip_path_s), Path(result_path_s)
        rec = {
            "source": source,
            "clip_name": clip_name,
            "scene_token": strip_gm(clip_name),
            "clip_path": clip_path_s,
            "result_path": result_path_s,
            "mode": mode,
            "front_calibration": str(cp / FRONT_CALIBRATION),
            "ego_trajectory": str(cp / EGO_TRAJECTORY),
            "road_gt_path": str(rp / "lb_all.json"),
        }
        try:
            pose_status, pose_data = build_oss_poses(cp)
            rec["pose_status"] = pose_status
            if pose_status == "ok":
                rec["num_frames"] = len(pose_data["fids"])
                rec["first_frame_id"] = int(pose_data["fids"][0])
                rec["last_frame_id"] = int(pose_data["fids"][-1])
                rec["first_timestamp_ns"] = int(pose_data["fts_ns"][0])
                rec["last_timestamp_ns"] = int(pose_data["fts_ns"][-1])
                rec["cam_name"] = pose_data["cam_name"]
                if mode == "full":
                    rec["highway"] = run_highway_screens(pose_data)
                road_gt = load_lb_all_annos(rp / "lb_all.json", pose_data["transformer"])
                rec["map_status"], annos = road_gt
                if annos:
                    rec["map_features"] = dict(Counter(a["category"] for a in annos))
                rec["roundabout"] = run_roundabout_screen(pose_data, rp, road_gt=road_gt)
        except OSError as exc:
            rec.setdefault("pose_status", "oss_io_error")
            rec["io_error"] = str(exc)
        results.append(rec)
    return chunk_id, results


def _find_lmdb_no_map_one(path_str: str):
    path = Path(path_str)
    idx = json.loads(path.read_text(encoding="utf-8"))
    lmdb_dir = Path(idx["lmdb_dir"])
    if not lmdb_dir.is_dir():
        lmdb_dir = Path("/mnt/data/dataset/upm_lmdb") / lmdb_dir.relative_to("/mnt/cpfs_a800_large/dataset")
    no_map = []
    ds = LMDBClipDataset(str(lmdb_dir), readahead=False)
    try:
        with ds.env.begin() as txn:
            for sc in idx["scenes"]:
                has_map = False
                for frame_i in rb.sample_indices(sc["start_lmdb_idx"], sc["end_lmdb_idx"], 3):
                    frame = ds.decode_frame(frame_i, txn)
                    if any(True for _ in rb.map_sources(frame)):
                        has_map = True
                        break
                if not has_map:
                    no_map.append(sc["scene_token"])
    finally:
        ds.close()
    return path.name, no_map


def find_lmdb_no_map_scenes(index_paths, workers=6):
    """Find scene_tokens in part36 & part58 LMDBs that had no_usable_map on 3 sampled frames (parallel)."""
    no_map = set()
    with ProcessPoolExecutor(max_workers=min(workers, len(index_paths))) as pool:
        futs = [pool.submit(_find_lmdb_no_map_one, str(p)) for p in index_paths]
        for fut in as_completed(futs):
            name, tokens = fut.result()
            no_map.update(tokens)
            print(f"  no_map scan {name}: {len(tokens)} scenes", flush=True)
    return no_map


def legacy_tasks(cache_dir, workers):
    # 1. Identify which scene_tokens are in part36/part58 (10Hz LMDB) vs 0bb0b215-only vs unindexed
    part36_58_paths = sorted(
        p for p in INDEX_DIR.glob("*_scene_index.json")
        if p.name.startswith("c7941512") or p.name.startswith("5ba032d3")
    )
    in_10hz_lmdb = set()
    for p in part36_58_paths:
        idx = json.loads(p.read_text(encoding="utf-8"))
        for sc in idx["scenes"]:
            in_10hz_lmdb.add(sc["scene_token"])

    no_map_cache = cache_dir / "lmdb_10hz_no_map_tokens.json"
    if no_map_cache.is_file():
        no_map_tokens = set(json.loads(no_map_cache.read_text(encoding="utf-8")))
        print(f"Loaded {len(no_map_tokens)} LMDB-no-map scene_tokens from cache.", flush=True)
    else:
        print("Scanning part36 & part58 LMDBs for no_usable_map scenes...", flush=True)
        t0 = time.perf_counter()
        no_map_tokens = find_lmdb_no_map_scenes(part36_58_paths, workers=workers)
        no_map_cache.write_text(json.dumps(sorted(no_map_tokens), indent=2) + "\n", encoding="utf-8")
        print(f"Found {len(no_map_tokens)} LMDB-no-map scenes in {time.perf_counter()-t0:.1f}s.", flush=True)

    # 2. Build task list across human_label_ruqi.csv and human_label_shujutang.csv
    tasks = []
    stats = Counter()
    for source, fname in [("human_label_ruqi", "human_label_ruqi.csv"),
                          ("human_label_shujutang", "human_label_shujutang.csv")]:
        with (INPUT_DIR / fname).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cn = row["clip_name"].strip()
                cp = row["clip_path"].strip()
                rp = row["result_path"].strip()
                st = strip_gm(cn)
                if st not in in_10hz_lmdb:
                    tasks.append((source, cn, cp, rp, "full"))
                    stats[f"{source}:full"] += 1
                elif st in no_map_tokens:
                    tasks.append((source, cn, cp, rp, "roundabout_only"))
                    stats[f"{source}:roundabout_only"] += 1
                else:
                    stats[f"{source}:covered_by_10hz_lmdb"] += 1

    return tasks, stats


def csv_tasks(path):
    tasks = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        required = {"clip_name", "clip_path", "result_path", "source"}
        if not required.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path} 缺少列 {sorted(required - set(rows.fieldnames or ()))!r}")
        for row in rows:
            source, name, clip, label = (row[key].strip() for key in
                                         ("source", "clip_name", "clip_path", "result_path"))
            if not all((source, name, clip, label)):
                raise ValueError(f"{path} 第 {rows.line_num} 行含空字段")
            tasks.append((source, name, clip, label, "full"))
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, help="直接扫描清单中的所有 OSS 样本")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--limit", type=int, help="只处理前 N 条，用于试跑")
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers、--chunk-size 和 --limit 必须为正整数")
    if args.limit and args.output_dir is None:
        parser.error("--limit 需要显式指定 --output-dir")

    default_output = OUT_DIR if args.input_csv is None else OUT_DIR.parent / args.input_csv.stem
    output_dir = args.output_dir or default_output
    cache_dir = output_dir / ".oss_scan_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if args.input_csv is None:
        tasks, stats = legacy_tasks(cache_dir, args.workers)
        tasks = tasks[:args.limit]
    else:
        tasks = csv_tasks(args.input_csv)[:args.limit]
        stats = Counter(f"{source}:{mode}" for source, _, _, _, mode in tasks)

    print(f"OSS scan plan: {len(tasks)} total tasks | breakdown={dict(stats)}", flush=True)
    chunks = [
        (i // args.chunk_size, tasks[i:i + args.chunk_size])
        for i in range(0, len(tasks), args.chunk_size)
    ]
    pending = []
    done_results = {}
    for cid, chunk_tasks in chunks:
        digest = hashlib.sha256(json.dumps(chunk_tasks, ensure_ascii=False).encode()).hexdigest()[:16]
        cpath = cache_dir / f"v{SCAN_VERSION}_{digest}.json"
        if cpath.is_file():
            done_results[cid] = json.loads(cpath.read_text(encoding="utf-8"))
        else:
            pending.append((cid, chunk_tasks, cpath))

    print(f"Chunks: {len(done_results)}/{len(chunks)} cached, {len(pending)} pending (workers={args.workers})", flush=True)
    t0 = time.perf_counter()
    completed_clips = sum(len(v) for v in done_results.values())
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_chunk, cid, ct): (cid, cpath) for cid, ct, cpath in pending}
            for i, fut in enumerate(as_completed(futs), 1):
                cid, cpath = futs[fut]
                _, res = fut.result()
                if not any(r.get("io_error") for r in res):
                    with tempfile.NamedTemporaryFile(mode="w", dir=cache_dir, delete=False,
                                                     encoding="utf-8") as tmp:
                        json.dump(res, tmp, ensure_ascii=False)
                    Path(tmp.name).replace(cpath)
                done_results[cid] = res
                completed_clips += len(res)
                if i == 1 or i % 5 == 0 or i == len(pending):
                    elapsed = time.perf_counter() - t0
                    rate = (completed_clips - (len(tasks) - sum(len(ct) for _, ct, _ in pending))) / max(elapsed, 0.1)
                    rem = (len(tasks) - completed_clips) / max(rate, 0.1)
                    print(f"  Progress: {completed_clips}/{len(tasks)} clips ({completed_clips*100/len(tasks):.1f}%) | {rate:.1f} clips/s | ETA {rem:.0f}s", flush=True)

    # Combine all results in order
    all_records = []
    for cid in sorted(done_results):
        all_records.extend(done_results[cid])

    out_jsonl = output_dir / "oss_scan_results.jsonl"
    tmp = out_jsonl.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)

    # Print summary
    pose_counts = Counter(r["pose_status"] for r in all_records)
    hw_straight = sum(1 for r in all_records if (r.get("highway") or {}).get("straight") is not None)
    hw_lc = sum(1 for r in all_records if (r.get("highway") or {}).get("lane_change") is not None)
    rb_hits = sum(1 for r in all_records if (r.get("roundabout") or {}).get("hit") is not None)
    summary = {
        "total_oss_tasks": len(all_records),
        "plan_breakdown": dict(stats),
        "pose_status_counts": dict(pose_counts),
        "map_status_counts": dict(Counter(r.get("map_status", "not_scanned") for r in all_records)),
        "raw_motion_highway_go_straight": hw_straight,
        "raw_motion_highway_straight_lane_change": hw_lc,
        "raw_geometry_roundabout": rb_hits,
    }
    (output_dir / "oss_scan_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("OSS scan complete! Summary:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
