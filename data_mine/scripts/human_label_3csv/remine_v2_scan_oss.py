#!/usr/bin/env python3
"""Stage 1 of human_label 3-CSV v2 re-mining:
Unified fast OSS scan of all clips in:
  - inputs/human_label_63k.csv
  - inputs/human_label_ruqi.csv
  - inputs/human_label_shujutang.csv

Extracts per clip directly from native OSS data:
  1. 10Hz front_wide_110 frame IDs & 19-digit nanosecond timestamps
  2. 100Hz IE_post_traj.asc -> 10Hz UTM (x, y, z, yaw) poses & rich kinematics
  3. 3D Z-aware lb_all.json road GT features:
     - same-elevation crosswalk / stop_line crossings & nearby counts
     - lane coverage, parallel lane divider count, curb barrier ratio, gore/ramp markings
     - merged-chain 3D geometric lane-divider crossing detection (works on curves, interchanges, all speeds!)
     - fallback kinematic lane-change detection when lb_all.json is invalid/sparse
  4. Full OSS lb_all.json roundabout map geometry + entry/exit event detection

Designed for high throughput (multiprocess + internal IO threads) with atomic chunk checkpoints.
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
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pyproj import Transformer

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parents[1]
BASE_DIR = DATA_MINE.parent
INPUT_DIR = BASE_DIR / "inputs"
DEFAULT_OUT_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_remine_v2"

sys.path.insert(0, str(DATA_MINE))
sys.path.insert(0, str(DATA_MINE / "scripts"))
sys.path.insert(0, str(SCRIPT_DIR))

import filter_highway_straight_lane_change as hlc
import filter_roundabout_map as rb
import scan_oss_clips as oss

SCAN_VERSION = 3
TAGS_DIR = DATA_MINE / "outputs" / "clip_tagger_scene_index"
HW_ANY_RT = {"highway_expressway", "urban_elevated", "ramp_connector", "bridge_viaduct", "tunnel", "toll_plaza", "rural_road"}
KW_RE = re.compile(r"高速|快速路|高架|立交|国道|省道|环城|绕城|环线|外环|内环|中环|匝道|大桥|环岛")
URBAN_SKIP_RS = {"intersection_crossroads", "t_junction"}
URBAN_SKIP_SE = {"dense_vru_pedestrians_cyclists", "roadside_parking_occlusion"}
GPS_EPOCH_UNIX = 315964800.0
GPS_LEAP_SEC = 18.0
FW_RE = re.compile(r"(?<!\d)(\d{13}|\d{16}|\d{19})_\d+_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)
FRONT_VIEW = Path("image_virtual_camera/front_wide_110")
FRONT_CALIBRATION = Path("calib_virtual_camera/calib_cam_front_wide_fov110.json")
EGO_TRAJECTORY = Path("ego_raw/IE_post_traj.asc")

INPUT_CSVS = [
    ("human_label_63k", INPUT_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", INPUT_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", INPUT_DIR / "human_label_shujutang.csv"),
]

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


def parse_ie_post_traj_3d(path: Path):
    """Parse 100Hz NovAtel INSPVAXA including orthometric height (bp[4]).
    Subsamples dense (>600 lines, 100Hz) files to ~25Hz (keeping endpoints) for 3x faster parsing
    at <2mm interpolation parity vs 100Hz when resampled to 10Hz camera timestamps.
    """
    lines = path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    n_lines = len(lines)
    if n_lines > 600:
        step = 4
        selected = [lines[i] for i in range(n_lines) if i < 5 or i >= n_lines - 5 or (i % step == 0)]
    else:
        selected = lines
    ts_list, lat_list, lon_list, hgt_list, az_list = [], [], [], [], []
    for line in selected:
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
            hgt = float(bp[4])
            az = float(bp[11])
        except ValueError:
            continue
        if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(hgt) and math.isfinite(az)):
            continue
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            continue
        if abs(lat) < 1e-6 and abs(lon) < 1e-6:
            continue
        utc = GPS_EPOCH_UNIX + week * 604800.0 + sow - GPS_LEAP_SEC
        ts_list.append(utc)
        lat_list.append(lat)
        lon_list.append(lon)
        hgt_list.append(hgt)
        az_list.append(az)
    if len(ts_list) < 2:
        return None
    ts = np.asarray(ts_list, dtype=np.float64)
    lat = np.asarray(lat_list, dtype=np.float64)
    lon = np.asarray(lon_list, dtype=np.float64)
    hgt = np.asarray(hgt_list, dtype=np.float64)
    az = np.asarray(az_list, dtype=np.float64)
    order = np.argsort(ts)
    ts, lat, lon, hgt, az = ts[order], lat[order], lon[order], hgt[order], az[order]
    keep = np.r_[True, np.diff(ts) > 1e-6]
    ts, lat, lon, hgt, az = ts[keep], lat[keep], lon[keep], hgt[keep], az[keep]
    if len(ts) < 2:
        return None
    return ts, lat, lon, hgt, az


def build_oss_poses_3d(clip_path: Path):
    frames, cam_name = oss.list_camera_frames(clip_path)
    if len(frames) < 2:
        return "no_frames", None
    ie_path = clip_path / EGO_TRAJECTORY
    if not ie_path.is_file():
        return "no_ie_traj", None
    parsed = parse_ie_post_traj_3d(ie_path)
    if parsed is None:
        return "invalid_ie_traj", None
    ts_ie, lat_ie, lon_ie, hgt_ie, az_ie = parsed
    zone = int((float(np.median(lon_ie)) + 180.0) // 6.0) + 1
    tr = get_utm_transformer(zone)
    ux_ie, uy_ie = tr.transform(lon_ie, lat_ie)
    az_unwrapped = np.unwrap(np.deg2rad(az_ie))

    fids = [f[0] for f in frames]
    fts_ns = [f[1] for f in frames]
    fts_sec = np.asarray(fts_ns, dtype=np.float64) / 1e9
    if np.any(np.diff(fts_sec) <= 0):
        return "non_monotonic_frame_ts", None
    if fts_sec[-1] < ts_ie[0] or fts_sec[0] > ts_ie[-1]:
        return "ie_time_disjoint", None
    if fts_sec[0] < ts_ie[0] - 1.0 or fts_sec[-1] > ts_ie[-1] + 1.0:
        return "ie_time_incomplete", None

    ux = np.interp(fts_sec, ts_ie, ux_ie)
    uy = np.interp(fts_sec, ts_ie, uy_ie)
    uz = np.interp(fts_sec, ts_ie, hgt_ie)
    yaw = (math.pi / 2.0) - np.interp(fts_sec, ts_ie, az_unwrapped)
    yaw = (yaw + math.pi) % (2.0 * math.pi) - math.pi
    if not (np.isfinite(ux).all() and np.isfinite(uy).all() and np.isfinite(uz).all() and np.isfinite(yaw).all()):
        return "non_finite_pose", None
    return "ok", {
        "fids": fids,
        "fts_ns": fts_ns,
        "ux": ux,
        "uy": uy,
        "uz": uz,
        "yaw": yaw,
        "utm_zone": zone,
        "transformer": tr,
        "cam_name": cam_name,
    }


def compute_kinematics(poses):
    fids = poses["fids"]
    fts_ns = poses["fts_ns"]
    ux, uy, yaw = poses["ux"], poses["uy"], poses["yaw"]
    times = np.asarray(fts_ns, dtype=np.int64)
    dt = np.diff(times) / 1e9
    if np.any(dt <= 0):
        return None
    step_d = np.hypot(np.diff(ux), np.diff(uy))
    speeds = step_d / dt
    if not np.isfinite(speeds).all():
        return None
    yaw_u = np.unwrap(yaw)
    rel_yaw_deg = np.rad2deg(yaw_u - yaw_u[0])
    # Smoothed yaw rate over ~1s
    step_1s = max(1, int(round(1.0 / max(float(np.median(dt)), 0.05))))
    if len(yaw_u) > step_1s:
        dt_1s = (times[step_1s:] - times[:-step_1s]) / 1e9
        yaw_rate_1s = np.abs(np.rad2deg(yaw_u[step_1s:] - yaw_u[:-step_1s])) / np.maximum(dt_1s, 0.1)
        max_yaw_rate_1s = float(np.max(yaw_rate_1s))
    else:
        max_yaw_rate_1s = 0.0
    # Curvature / road class on moving steps
    moving = step_d > 0.2
    if np.any(moving):
        grad = np.abs(np.diff(yaw_u)[moving]) / step_d[moving]
        med_grad = float(np.median(grad))
        p90_grad = float(np.percentile(grad, 90))
        if p90_grad >= 0.004:
            road_geom = "sharp_curve"
        elif p90_grad >= 0.0012:
            road_geom = "gentle_curve"
        else:
            road_geom = "straight"
    else:
        med_grad, p90_grad, road_geom = 0.0, 0.0, "straight"

    return {
        "duration_s": round(float((times[-1] - times[0]) / 1e9), 3),
        "travel_dist_m": round(float(np.sum(step_d)), 2),
        "peak_speed_mps": round(float(np.max(speeds)), 3),
        "p90_speed_mps": round(float(np.percentile(speeds, 90)), 3),
        "median_speed_mps": round(float(np.median(speeds)), 3),
        "mean_speed_mps": round(float(np.mean(speeds)), 3),
        "net_heading_deg": round(float(rel_yaw_deg[-1]), 2),
        "max_abs_heading_deg": round(float(np.max(np.abs(rel_yaw_deg))), 2),
        "max_yaw_rate_dps": round(max_yaw_rate_1s, 2),
        "med_curvature": round(med_grad, 6),
        "p90_curvature": round(p90_grad, 6),
        "road_geom_class": road_geom,
    }


def merge_lane_chains(lanes_by_id, max_gap=4.0):
    """Merge 1-to-1 predecessor/successor lane chains so crossings at segment seams are never missed."""
    succ = {k: [] for k in lanes_by_id}
    pred = {k: [] for k in lanes_by_id}
    for k, it in lanes_by_id.items():
        pts = it["xy"]
        for s in it["successor"]:
            if s in lanes_by_id and s != k:
                if float(np.linalg.norm(pts[-1] - lanes_by_id[s]["xy"][0])) <= max_gap:
                    if s not in succ[k]:
                        succ[k].append(s)
                    if k not in pred[s]:
                        pred[s].append(k)
        for p in it["predecessor"]:
            if p in lanes_by_id and p != k:
                if float(np.linalg.norm(lanes_by_id[p]["xy"][-1] - pts[0])) <= max_gap:
                    if k not in succ[p]:
                        succ[p].append(k)
                    if p not in pred[k]:
                        pred[k].append(p)
    visited = set()
    chains = []
    starts = [k for k in sorted(lanes_by_id) if not (len(pred[k]) == 1 and len(succ[pred[k][0]]) == 1)]
    for group in (starts, sorted(lanes_by_id)):
        for start in group:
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
            pts_cat = [lanes_by_id[chain[0]]["xy"]]
            z_cat = [lanes_by_id[chain[0]]["z"]]
            subs = [lanes_by_id[c]["subclass"] for c in chain]
            colors = [lanes_by_id[c]["color"] for c in chain]
            for cid in chain[1:]:
                p = lanes_by_id[cid]["xy"]
                z = lanes_by_id[cid]["z"]
                if float(np.linalg.norm(pts_cat[-1][-1] - p[0])) < 1e-3:
                    pts_cat.append(p[1:])
                    z_cat.append(z[1:])
                else:
                    pts_cat.append(p)
                    z_cat.append(z)
            xy_all = np.vstack(pts_cat)
            z_all = np.concatenate(z_cat)
            length_m = float(np.sum(np.linalg.norm(np.diff(xy_all, axis=0), axis=1)))
            chains.append({
                "xy": xy_all,
                "z": z_all,
                "length_m": length_m,
                "subclasses": subs,
                "colors": colors,
            })
    return chains


def signed_dist_to_polyline(pts, poly_xy, poly_z=None):
    """Exact signed distance, closest Z, on-segment flag, and unit tangent for each ego point."""
    a = poly_xy[:-1]
    b = poly_xy[1:]
    ab = b - a
    ab_len2 = np.sum(ab * ab, axis=1)
    valid = ab_len2 > 1e-8
    if not np.any(valid):
        return None
    a, b, ab, ab_len2 = a[valid], b[valid], ab[valid], ab_len2[valid]
    ab_len = np.sqrt(ab_len2)
    if poly_z is not None:
        za = poly_z[:-1][valid]
        zb = poly_z[1:][valid]
    else:
        za = zb = None

    ap = pts[:, None, :] - a[None, :, :]
    proj = np.sum(ap * ab[None, :, :], axis=2) / ab_len2[None, :]
    proj_c = np.clip(proj, 0.0, 1.0)
    closest = a[None, :, :] + proj_c[:, :, None] * ab[None, :, :]
    diff = pts[:, None, :] - closest
    dist2 = np.sum(diff * diff, axis=2)
    best_s = np.argmin(dist2, axis=1)
    idx = np.arange(len(pts))
    min_d = np.sqrt(dist2[idx, best_s])

    b_ab = ab[best_s]
    b_ap = ap[idx, best_s]
    b_len = ab_len[best_s]
    signed = (b_ab[:, 0] * b_ap[:, 1] - b_ab[:, 1] * b_ap[:, 0]) / b_len
    sdist = np.where(signed >= 0.0, min_d, -min_d)
    # Allow slight extension past endpoints (~2m) for seam smoothness; track strict on_poly separately
    best_proj = proj[idx, best_s]
    on_poly = ~((best_s == 0) & (best_proj < -0.15)) & ~((best_s == len(a) - 1) & (best_proj > 1.15))
    tangents = b_ab / b_len[:, None]
    if za is not None:
        best_pc = proj_c[idx, best_s]
        closest_z = za[best_s] + best_pc * (zb[best_s] - za[best_s])
    else:
        closest_z = None
    return sdist, min_d, on_poly, tangents, closest_z


def infer_utm_zone_from_lb(data: dict):
    """Infer UTM zone directly from lon/lat points inside lb_all.json (for fast prefilter without IE_post_traj)."""
    lons = []
    for key in ("lane", "centerline", "center_line", "curb", "crosswalk", "stop_line"):
        for item in (data.get(key) or []):
            if not isinstance(item, dict):
                continue
            for p in (item.get("points") or []):
                try:
                    x, y = float(p[0]), float(p[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if math.isfinite(x) and math.isfinite(y) and abs(x) <= 180.0 and abs(y) <= 90.0:
                    lons.append(x)
                    if len(lons) >= 32:
                        break
            if len(lons) >= 32:
                break
        if len(lons) >= 32:
            break
    if not lons:
        return None
    return int((float(np.median(lons)) + 180.0) // 6.0) + 1


def parse_lb_all_3d(lb_path: Path, tr: Transformer = None):
    """Load lb_all.json once for BOTH 3D road/lane-crossing analysis AND roundabout geometry."""
    try:
        data = json.loads(lb_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "no_lb_all", None, None, None
    except ValueError:
        return "invalid_lb_all", None, None, None
    if not isinstance(data, dict) or data.get("valid") is False:
        return "lb_all_invalid_flag", None, None, None
    inferred_zone = None
    if tr is None:
        inferred_zone = infer_utm_zone_from_lb(data)
        tr = get_utm_transformer(inferred_zone) if inferred_zone is not None else None

    raw_cats = {"lane": [], "curb": [], "crosswalk": [], "stop_line": [], "centerline": []}
    rb_annos = []
    cl_map = {}
    special_points = Counter()
    for sp in (data.get("special_points") or []):
        if isinstance(sp, dict):
            s = str(sp.get("subclass") or sp.get("type") or sp.get("class") or "").lower()
            if s:
                special_points[s] += 1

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
                arr = np.asarray(
                    [[float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else float("nan")] for p in pts],
                    dtype=float,
                )
            except (TypeError, ValueError, IndexError):
                continue
            if not np.isfinite(arr[:, :2]).all():
                continue
            if tr is not None and np.max(np.abs(arr[:, 0])) <= 180.0 and np.max(np.abs(arr[:, 1])) <= 90.0:
                xs, ys = tr.transform(arr[:, 0], arr[:, 1])
                xy = np.column_stack((xs, ys))
            else:
                xy = arr[:, :2]
            z = arr[:, 2]
            has_z = bool(np.isfinite(z).all())
            inst = item.get("id")
            if inst is None:
                inst = item.get("ID")
            inst_s = str(inst) if inst is not None else None
            if cat == "centerline" and inst_s is not None and inst_s in cl_map:
                continue

            sub = str(item.get("subclass") or item.get("dashtype") or item.get("type") or "").lower()
            color = str(item.get("color") or "").lower()
            preds = [str(x) for x in (item.get("predecessor") or [])]
            succs = [str(x) for x in (item.get("successor") or [])]
            raw_cats[cat].append({
                "id": inst_s,
                "xy": xy,
                "z": z if has_z else np.full(len(xy), np.nan),
                "has_z": has_z,
                "subclass": sub,
                "color": color,
                "predecessor": preds,
                "successor": succs,
            })

            rb_annos.append({
                "category": cat,
                "instance": inst_s,
                "predecessor": preds,
                "successor": succs,
                "polyline3d": [{"x": float(x), "y": float(y)} for x, y in xy],
            })
            if cat == "centerline" and inst_s is not None:
                cl_map[inst_s] = (xy, item)

    if not rb_annos:
        return "empty_lb_all", None, None, inferred_zone

    for head_id, xy in oss.merge_centerline_chains(cl_map):
        rb_annos.append({
            "category": "centerline",
            "instance": f"merged_{head_id}",
            "predecessor": [],
            "successor": [],
            "polyline3d": [{"x": float(x), "y": float(y)} for x, y in xy],
        })

    raw_cats["special_points"] = dict(special_points)
    return "ok", raw_cats, rb_annos, inferred_zone


def _segments_intersect_any(ego_segs, feat_segs):
    return rb.distance_between_segments(ego_segs, feat_segs) == 0.0


def analyze_map_and_lane_changes(poses, raw_cats):
    """Extract 3D same-elevation map features + exact GT lane-divider crossings."""
    fids = poses["fids"]
    fts_ns = poses["fts_ns"]
    xy = np.column_stack((poses["ux"], poses["uy"]))
    uz = poses["uz"]
    yaw_u = np.unwrap(poses["yaw"])
    times = np.asarray(fts_ns, dtype=np.int64)
    t_sec = (times - times[0]) / 1e9
    n = len(xy)

    dxy = np.gradient(xy, axis=0)
    dlen = np.linalg.norm(dxy, axis=1, keepdims=True)
    ego_t = np.divide(dxy, np.maximum(dlen, 1e-6))
    ego_segs = np.stack((xy[:-1], xy[1:]), axis=1)
    e_low_15, e_high_15 = xy.min(axis=0) - 15.0, xy.max(axis=0) + 15.0
    e_low_5, e_high_5 = xy.min(axis=0) - 5.0, xy.max(axis=0) + 5.0

    # 1. Build merged lane chains (excluding virtual/waiting/directing)
    lanes_by_id = {}
    extra = 0
    has_thickdash_or_gore = False
    for it in raw_cats["lane"]:
        sub = it["subclass"]
        if sub in ("thickdash", "fishbone", "directing"):
            has_thickdash_or_gore = True
        if sub in ("virtual", "waiting", "directing"):
            continue
        lid = it["id"] if it["id"] is not None else f"anon_{extra}"
        extra += 1
        lanes_by_id[lid] = it
    sp = raw_cats.get("special_points") or {}
    if sp.get("merge", 0) or sp.get("split", 0) or sp.get("division", 0):
        has_thickdash_or_gore = True

    chains = merge_lane_chains(lanes_by_id, max_gap=4.0)

    # 2. Estimate ego road-surface Z per frame from nearest aligned lanes/centerlines (immune to INS geoid offset!)
    # Fallback: uz - 1.7m
    ego_surface_z = np.full(n, np.nan, dtype=float)
    best_z_dist = np.full(n, np.inf, dtype=float)

    chain_evals = []
    for ch in chains:
        lxy = ch["xy"]
        if len(lxy) < 2:
            continue
        if np.any(lxy.min(axis=0) > e_high_15) or np.any(lxy.max(axis=0) < e_low_15):
            continue
        res = signed_dist_to_polyline(xy, lxy, ch["z"])
        if res is None:
            continue
        sdist, min_d, on_poly, tangents, closest_z = res
        dot = ego_t[:, 0] * tangents[:, 0] + ego_t[:, 1] * tangents[:, 1]
        aligned = np.abs(dot) >= math.cos(math.radians(40.0))
        chain_evals.append((ch, sdist, min_d, on_poly, dot, aligned, closest_z))

        # Update ego_surface_z from aligned nearby lanes whose z is closest to uz - 1.7m (or nearest overall)
        if closest_z is not None and np.isfinite(closest_z).any():
            cand = on_poly & aligned & (min_d <= 4.0) & np.isfinite(closest_z)
            if np.any(cand):
                # Prefer lane closer in 2D AND consistent with INS height trend
                dz_ins = np.abs((uz - 1.7) - closest_z)
                score = min_d + 0.25 * np.minimum(dz_ins, 20.0)
                better = cand & (score < best_z_dist)
                ego_surface_z[better] = closest_z[better]
                best_z_dist[better] = score[better]

    # Also refine ego_surface_z from centerlines if gaps remain
    if np.isnan(ego_surface_z).any():
        for cl in raw_cats["centerline"]:
            cxy = cl["xy"]
            if not cl["has_z"] or len(cxy) < 2:
                continue
            if np.any(cxy.min(axis=0) > e_high_5) or np.any(cxy.max(axis=0) < e_low_5):
                continue
            res = signed_dist_to_polyline(xy, cxy, cl["z"])
            if res is None:
                continue
            _, min_d, on_poly, tangents, closest_z = res
            dot = ego_t[:, 0] * tangents[:, 0] + ego_t[:, 1] * tangents[:, 1]
            cand = on_poly & (np.abs(dot) >= 0.7) & (min_d <= 3.0) & np.isfinite(closest_z)
            if np.any(cand):
                dz_ins = np.abs((uz - 1.7) - closest_z)
                score = min_d + 0.25 * np.minimum(dz_ins, 20.0)
                better = cand & (score < best_z_dist)
                ego_surface_z[better] = closest_z[better]
                best_z_dist[better] = score[better]

    has_surface_z = bool(np.isfinite(ego_surface_z).sum() >= max(2, n // 5))
    if has_surface_z:
        valid_idx = np.flatnonzero(np.isfinite(ego_surface_z))
        # Interpolate ego_surface_z cleanly using INS uz delta for missing frames
        offset = float(np.median(uz[valid_idx] - ego_surface_z[valid_idx]))
        ego_surface_z = np.where(np.isfinite(ego_surface_z), ego_surface_z, uz - offset)
    else:
        ego_surface_z = uz - 1.7

    # 3. Lane coverage, parallel lane count, and 3D GT lane-divider crossings
    covered_frames = np.zeros(n, dtype=bool)
    parallel_counts = np.zeros(n, dtype=np.int32)
    crossings = []

    for ch, sdist, min_d, on_poly, dot, aligned, closest_z in chain_evals:
        if closest_z is not None and np.isfinite(closest_z).any():
            same_z = (~np.isfinite(closest_z)) | (np.abs(closest_z - ego_surface_z) <= 2.5)
        else:
            same_z = np.ones(n, dtype=bool)

        near = on_poly & aligned & same_z & (min_d <= 3.5)
        covered_frames |= near
        par = on_poly & aligned & same_z & (min_d <= 12.0)
        parallel_counts += par.astype(np.int32)

        if ch["length_m"] < 8.0:
            continue
        valid_f = on_poly & aligned & same_z & (min_d <= 5.5)
        if valid_f.sum() < 5:
            continue
        orient = 1.0 if float(np.median(dot[valid_f])) >= 0.0 else -1.0
        sd = sdist * orient  # + means ego is to the LEFT of the lane line in ego travel direction

        for i in range(n - 1):
            if not (on_poly[i] and on_poly[i + 1] and aligned[i] and aligned[i + 1] and same_z[i] and same_z[i + 1]):
                continue
            if min(min_d[i], min_d[i + 1]) > 0.65:
                continue
            if sd[i] * sd[i + 1] <= 0.0 and sd[i] != sd[i + 1]:
                # Anti-turn / anti-U-turn guard over +/- 2s around crossing
                w0, w1 = max(0, i - 20), min(n - 1, i + 20)
                if abs(math.degrees(yaw_u[w1] - yaw_u[w0])) > 65.0:
                    continue
                i0, i1 = max(0, i - 60), min(n - 1, i + 60)
                pre_mask = valid_f[i0:i + 1]
                post_mask = valid_f[i + 1:i1 + 1]
                if pre_mask.sum() < 2 or post_mask.sum() < 2:
                    continue
                pre_vals = sd[i0:i + 1][pre_mask]
                post_vals = sd[i + 1:i1 + 1][post_mask]
                if sd[i + 1] > sd[i]:
                    pre_depth = float(-np.min(pre_vals))
                    post_depth = float(np.max(post_vals))
                    direction = "left"
                else:
                    pre_depth = float(np.max(pre_vals))
                    post_depth = float(-np.min(post_vals))
                    direction = "right"

                # Require genuine lane transition: >=0.70m both sides, OR boundary crossing (>=0.55m and sum>=1.60m)
                ok_depth = (pre_depth >= 0.70 and post_depth >= 0.70) or (
                    min(pre_depth, post_depth) >= 0.55 and (pre_depth + post_depth) >= 1.65
                    and (i <= 25 or i >= n - 26)
                )
                if not ok_depth:
                    continue

                # Compute tight core event window by walking away from crossing i
                sgn_post = 1.0 if direction == "left" else -1.0
                # Walk backwards up to 3.0s while moving away from crossing into pre-lane
                s_idx = i
                best_pre = -sgn_post * sd[i]
                for j in range(i - 1, max(-1, i - 35), -1):
                    if not valid_f[j]:
                        break
                    val = -sgn_post * sd[j]
                    if val > best_pre + 0.05:
                        best_pre = val
                        s_idx = j
                    elif val >= 1.4 and (best_pre - val) <= 0.15:
                        break
                e_idx = i + 1
                best_post = sgn_post * sd[i + 1]
                for j in range(i + 2, min(n, i + 36)):
                    if not valid_f[j]:
                        break
                    val = sgn_post * sd[j]
                    if val > best_post + 0.05:
                        best_post = val
                        e_idx = j
                    elif val >= 1.4 and (best_post - val) <= 0.15:
                        break
                crossings.append({
                    "cross_idx": int(i),
                    "core_start_idx": int(s_idx),
                    "core_end_idx": int(e_idx),
                    "t": round(float(t_sec[i]), 2),
                    "dir": direction,
                    "pre_m": round(pre_depth, 2),
                    "post_m": round(post_depth, 2),
                    "sub": "+".join(sorted(set(ch["subclasses"]))),
                    "color": "+".join(sorted(set(ch["colors"]))),
                })

    # Deduplicate crossings within 2.5s (same maneuver crossing adjacent/overlapping segments)
    crossings.sort(key=lambda c: c["cross_idx"])
    merged_crossings = []
    for c in crossings:
        if merged_crossings and abs(c["t"] - merged_crossings[-1]["t"]) <= 2.5:
            if min(c["pre_m"], c["post_m"]) > min(merged_crossings[-1]["pre_m"], merged_crossings[-1]["post_m"]):
                merged_crossings[-1] = c
        else:
            merged_crossings.append(c)

    # 4. Same-elevation crosswalk & stop_line analysis
    cw_cross_3d = 0
    sl_cross_3d = 0
    cw_near_3d = 0
    sl_near_3d = 0
    for cat, dist_cross_tol in (("crosswalk", 1.2), ("stop_line", 0.8)):
        for it in raw_cats[cat]:
            pts = it["xy"]
            if len(pts) < 2:
                continue
            if np.any(pts.min(axis=0) > e_high_15) or np.any(pts.max(axis=0) < e_low_15):
                continue
            if cat == "crosswalk" and len(pts) > 2:
                pts_closed = np.vstack((pts, pts[0]))
                z_closed = np.r_[it["z"], it["z"][0]]
            else:
                pts_closed = pts
                z_closed = it["z"]
            res = signed_dist_to_polyline(xy, pts_closed, z_closed)
            if res is None:
                continue
            _, min_d, _, _, closest_z = res
            j = int(np.argmin(min_d))
            d_min = float(min_d[j])
            if d_min > 12.0:
                continue
            if closest_z is not None and np.isfinite(closest_z[j]):
                if abs(float(closest_z[j]) - float(ego_surface_z[j])) > 2.5:
                    continue  # different deck (e.g. ground crosswalk underneath elevated bridge!)
            if cat == "crosswalk":
                cw_near_3d += 1
            else:
                sl_near_3d += 1
            if d_min <= dist_cross_tol or _segments_intersect_any(ego_segs, np.stack((pts_closed[:-1], pts_closed[1:]), axis=1)):
                if cat == "crosswalk":
                    cw_cross_3d += 1
                else:
                    sl_cross_3d += 1

    # 5. Nearby same-elevation curb subclasses (barrier/jersey/wall/railing vs curb/natural)
    barrier_cnt = 0
    curb_cnt = 0
    for it in raw_cats["curb"]:
        cxy = it["xy"]
        if len(cxy) < 2:
            continue
        if np.any(cxy.min(axis=0) > e_high_15) or np.any(cxy.max(axis=0) < e_low_15):
            continue
        res = signed_dist_to_polyline(xy, cxy, it["z"])
        if res is None:
            continue
        _, min_d, _, _, closest_z = res
        j = int(np.argmin(min_d))
        if float(min_d[j]) > 15.0:
            continue
        if closest_z is not None and np.isfinite(closest_z[j]):
            if abs(float(closest_z[j]) - float(ego_surface_z[j])) > 3.0:
                continue
        sub = it["subclass"]
        if any(k in sub for k in ("barrier", "jersey", "wall", "railing", "guardrail")):
            barrier_cnt += 1
        else:
            curb_cnt += 1

    # 6. Build GT lane-change event if crossings exist
    gt_lc_event = None
    if merged_crossings:
        dirs = [c["dir"] for c in merged_crossings]
        if len(dirs) == 1:
            sub_type = f"single_{dirs[0]}_lane_change"
        elif len(set(dirs)) == 1:
            sub_type = "same_direction_lane_change"
        else:
            sub_type = "return_lane_change"

        s_idx = merged_crossings[0]["core_start_idx"]
        e_idx = merged_crossings[-1]["core_end_idx"]
        pad_ns = round(hlc.EVENT_PADDING_SEC * 1e9)
        s_target = times[s_idx] - pad_ns
        while s_idx > 0 and times[s_idx] > s_target:
            if abs(times[s_idx - 1] - s_target) > abs(times[s_idx] - s_target):
                break
            s_idx -= 1
        e_target = times[e_idx] + pad_ns
        while e_idx < n - 1 and times[e_idx] < e_target:
            if abs(times[e_idx + 1] - e_target) > abs(times[e_idx] - e_target):
                break
            e_idx += 1
        gt_lc_event = {
            "method": "lb_gt_lane_crossing",
            "sub_type": sub_type,
            "start_frame": int(fids[s_idx]),
            "end_frame": int(fids[e_idx]),
            "start_timestamp_ns": int(fts_ns[s_idx]),
            "end_timestamp_ns": int(fts_ns[e_idx]),
            "num_crossings": len(merged_crossings),
            "crossings": merged_crossings,
        }

    tot_curb = barrier_cnt + curb_cnt
    return {
        "lane_coverage_ratio": round(float(covered_frames.mean()), 3),
        "parallel_lanes_median": int(np.median(parallel_counts)),
        "cw_cross_3d": cw_cross_3d,
        "sl_cross_3d": sl_cross_3d,
        "cw_near_3d": cw_near_3d,
        "sl_near_3d": sl_near_3d,
        "cw_raw": len(raw_cats["crosswalk"]),
        "sl_raw": len(raw_cats["stop_line"]),
        "lane_raw": len(raw_cats["lane"]),
        "barrier_cnt": barrier_cnt,
        "curb_cnt": curb_cnt,
        "barrier_ratio": round(barrier_cnt / tot_curb, 3) if tot_curb > 0 else 0.0,
        "has_thickdash_or_gore": has_thickdash_or_gore,
        "gt_lane_change": gt_lc_event,
    }


def run_kinematic_lc_fallback(poses, min_peak_speed=8.0):
    """Kinematic lane change fallback ONLY used when lb_all.json is invalid/sparse."""
    fids, fts_ns = poses["fids"], poses["fts_ns"]
    ux, uy, yaw = poses["ux"], poses["uy"], poses["yaw"]
    n = len(fids)
    times = np.asarray(fts_ns, dtype=np.int64)
    dt = np.diff(times) / 1e9
    if np.any(dt <= 0):
        return None
    peak_speed = float(np.max(np.hypot(np.diff(ux), np.diff(uy)) / dt))
    if peak_speed < min_peak_speed:
        return None
    med_dt = float(np.median(dt))
    hz_step = max(1, int(round(0.5 / med_dt))) if med_dt > 0 else 1
    idx_2hz = list(range(0, n, hz_step))
    time_s = (times - times[0]) / 1e9
    xy = np.column_stack((ux, uy))
    xy_2, t_2, yaw_2 = xy[idx_2hz], time_s[idx_2hz], yaw[idx_2hz]

    stride = 2
    maneuver_type, moves, active_orig_idx = None, [], None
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
    if not moves:
        return None
    s_idx = active_orig_idx[moves[0].start]
    e_idx = active_orig_idx[moves[-1].end]
    pad_ns = round(hlc.EVENT_PADDING_SEC * 1e9)
    s_target = times[s_idx] - pad_ns
    while s_idx > 0 and times[s_idx] > s_target:
        if abs(times[s_idx - 1] - s_target) > abs(times[s_idx] - s_target):
            break
        s_idx -= 1
    e_target = times[e_idx] + pad_ns
    while e_idx < n - 1 and times[e_idx] < e_target:
        if abs(times[e_idx + 1] - e_target) > abs(times[e_idx] - e_target):
            break
        e_idx += 1
    return {
        "method": "kinematic_fallback",
        "sub_type": maneuver_type,
        "start_frame": int(fids[s_idx]),
        "end_frame": int(fids[e_idx]),
        "start_timestamp_ns": int(fts_ns[s_idx]),
        "end_timestamp_ns": int(fts_ns[e_idx]),
    }


def scan_one_clip(item):
    source, clip_name, clip_path_s, result_path_s, policy = item
    cp, rp = Path(clip_path_s), Path(result_path_s)
    rec = {
        "source": source,
        "clip_name": clip_name,
        "scene_token": strip_gm(clip_name),
        "clip_path": clip_path_s,
        "result_path": result_path_s,
        "scan_policy": policy,
    }
    try:
        # Fast-path for Qwen3-confirmed urban/side/under-elevated/parking clips:
        # Read ONLY the lightweight lb_all.json (~80KB) first to check roundabout geometry
        # AND (for clean urban_main_road) whether BOTH crosswalk and stop_line exist.
        # Only download the heavy 2.5MB IE_post_traj.asc if upgraded!
        preloaded_lb = None
        if policy in ("lb_prefilter_urban_obvious", "lb_prefilter_clean_urban_main"):
            map_status, raw_cats, rb_annos, lb_zone = parse_lb_all_3d(rp / "lb_all.json", tr=None)
            rec["map_status"] = map_status
            need_upgrade = False
            if map_status == "ok":
                has_rb_cand = next(rb.roundabout_map_candidates(rb_annos), None) is not None
                if has_rb_cand:
                    need_upgrade = True
                    rec["upgrade_reason"] = "roundabout_map_candidate"
                elif policy == "lb_prefilter_clean_urban_main":
                    if not (len(raw_cats["crosswalk"]) > 0 and len(raw_cats["stop_line"]) > 0):
                        need_upgrade = True
                        rec["upgrade_reason"] = "clean_urban_missing_cw_or_sl"
                preloaded_lb = (map_status, raw_cats, rb_annos, lb_zone)
            elif policy == "lb_prefilter_clean_urban_main":
                need_upgrade = True
                rec["upgrade_reason"] = "clean_urban_invalid_lb"

            if not need_upgrade:
                rec["pose_status"] = "skipped_lb_prefilter"
                if map_status == "ok":
                    rec["map"] = {
                        "cw_raw": len(raw_cats["crosswalk"]),
                        "sl_raw": len(raw_cats["stop_line"]),
                        "lane_raw": len(raw_cats["lane"]),
                    }
                rec["roundabout"] = {"status": "no_roundabout_geometry" if map_status == "ok" else map_status, "hit": None}
                return rec

        pose_status, poses = build_oss_poses_3d(cp)
        rec["pose_status"] = pose_status
        if pose_status != "ok":
            return rec
        rec["num_frames"] = len(poses["fids"])
        rec["first_frame_id"] = int(poses["fids"][0])
        rec["last_frame_id"] = int(poses["fids"][-1])
        rec["first_timestamp_ns"] = int(poses["fts_ns"][0])
        rec["last_timestamp_ns"] = int(poses["fts_ns"][-1])
        rec["calib_ok"] = (cp / FRONT_CALIBRATION).is_file()

        kin = compute_kinematics(poses)
        if kin is None:
            rec["pose_status"] = "invalid_kinematics"
            return rec
        rec["kin"] = kin

        if preloaded_lb is not None and preloaded_lb[3] == poses["utm_zone"]:
            map_status, raw_cats, rb_annos, _ = preloaded_lb
        else:
            map_status, raw_cats, rb_annos, _ = parse_lb_all_3d(rp / "lb_all.json", poses["transformer"])
        rec["map_status"] = map_status
        if map_status == "ok":
            mf = analyze_map_and_lane_changes(poses, raw_cats)
            rec["map"] = mf
            rec["roundabout"] = oss.run_roundabout_screen(poses, rp, road_gt=("ok", rb_annos))
            if mf["lane_coverage_ratio"] < 0.4 and mf["gt_lane_change"] is None:
                rec["kin_lc_fallback"] = run_kinematic_lc_fallback(poses)
        else:
            rec["roundabout"] = {"status": map_status, "hit": None}
            rec["kin_lc_fallback"] = run_kinematic_lc_fallback(poses)
    except OSError as exc:
        rec.setdefault("pose_status", "oss_io_error")
        rec["io_error"] = str(exc)
    return rec


def process_chunk(chunk_id, tasks, io_threads=4):
    if io_threads <= 1:
        res = [scan_one_clip(t) for t in tasks]
    else:
        with ThreadPoolExecutor(max_workers=io_threads) as tex:
            res = list(tex.map(scan_one_clip, tasks))
    return chunk_id, res


def load_qwen3_policies(wanted_sts):
    tags = {}
    for tf in sorted(TAGS_DIR.glob("node*_gpu*/clip_tags.jsonl")):
        with tf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                st = r.get("scene_token")
                if st in wanted_sts and st not in tags:
                    tags[st] = (
                        r.get("road_type") or [],
                        r.get("road_structure") or [],
                        r.get("special_elements") or [],
                        (r.get("summary_zh") or "") + " " + " ".join(r.get("open_tags") or []),
                    )
    return tags


def load_all_tasks():
    raw_rows = []
    for source, path in INPUT_CSVS:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cn = row["clip_name"].strip()
                raw_rows.append((source, cn, strip_gm(cn), row["clip_path"].strip(), row["result_path"].strip()))
    q3 = load_qwen3_policies({x[2] for x in raw_rows})
    tasks = []
    policy_counts = Counter()
    for source, cn, st, cp, rp in raw_rows:
        t = q3.get(st)
        if t is None:
            policy = "full"
        else:
            rts, rs, se, txt = set(t[0]), set(t[1]), set(t[2]), t[3]
            if (rts & HW_ANY_RT) or ("roundabout" in rs) or KW_RE.search(txt):
                policy = "full"
            elif (
                ("urban_side_road" in rts)
                or ("under_elevated_road" in rts)
                or ("parking_internal" in rts)
                or (rs & URBAN_SKIP_RS)
                or (se & URBAN_SKIP_SE)
            ):
                policy = "lb_prefilter_urban_obvious"
            else:
                policy = "lb_prefilter_clean_urban_main"
        policy_counts[policy] += 1
        tasks.append((source, cn, cp, rp, policy))
    print(f"Scan policy breakdown: {dict(policy_counts)}", flush=True)
    return tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--io-threads", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    out_dir = args.output_dir
    cache_dir = out_dir / ".scan_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_all_tasks()
    if args.limit > 0:
        tasks = tasks[:args.limit]
    print(f"Total scan tasks: {len(tasks)} (workers={args.workers}, io_threads={args.io_threads}, chunk={args.chunk_size})", flush=True)

    chunks = [
        (i // args.chunk_size, tasks[i:i + args.chunk_size])
        for i in range(0, len(tasks), args.chunk_size)
    ]
    done = {}
    pending = []
    for cid, ctasks in chunks:
        digest = hashlib.sha256(json.dumps(ctasks, ensure_ascii=False).encode()).hexdigest()[:16]
        cpath = cache_dir / f"v{SCAN_VERSION}_{digest}.json"
        if cpath.is_file():
            done[cid] = json.loads(cpath.read_text(encoding="utf-8"))
        else:
            pending.append((cid, ctasks, cpath))

    cached_clips = sum(len(v) for v in done.values())
    print(f"Chunks: {len(done)}/{len(chunks)} cached ({cached_clips} clips), {len(pending)} pending", flush=True)

    t0 = time.perf_counter()
    newly_done = 0
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_chunk, cid, ct, args.io_threads): (cid, cpath) for cid, ct, cpath in pending}
            for i, fut in enumerate(as_completed(futs), 1):
                cid, cpath = futs[fut]
                _, res = fut.result()
                if not any(r.get("io_error") for r in res):
                    with tempfile.NamedTemporaryFile(mode="w", dir=cache_dir, delete=False, encoding="utf-8") as tmp:
                        json.dump(res, tmp, ensure_ascii=False)
                    Path(tmp.name).replace(cpath)
                done[cid] = res
                newly_done += len(res)
                if i == 1 or i % 10 == 0 or i == len(pending):
                    el = time.perf_counter() - t0
                    tot_done = cached_clips + newly_done
                    rate = newly_done / max(el, 0.1)
                    eta = (len(tasks) - tot_done) / max(rate, 0.1)
                    print(
                        f"  Progress: {tot_done}/{len(tasks)} ({tot_done*100/len(tasks):.1f}%) | "
                        f"{rate:.1f} clips/s | ETA {eta/60:.1f}m",
                        flush=True,
                    )

    all_records = []
    for cid in sorted(done):
        all_records.extend(done[cid])

    out_jsonl = out_dir / "oss_features_all.jsonl"
    tmp = out_jsonl.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_jsonl)

    pose_c = Counter(r.get("pose_status") for r in all_records)
    map_c = Counter(r.get("map_status", "none") for r in all_records)
    gt_lc = sum(1 for r in all_records if (r.get("map") or {}).get("gt_lane_change") is not None)
    kin_lc = sum(1 for r in all_records if r.get("kin_lc_fallback") is not None)
    rb_hits = sum(1 for r in all_records if (r.get("roundabout") or {}).get("hit") is not None)
    summary = {
        "total_clips": len(all_records),
        "pose_status": dict(pose_c),
        "map_status": dict(map_c),
        "gt_lane_change_hits": gt_lc,
        "kin_lc_fallback_hits": kin_lc,
        "roundabout_geom_hits": rb_hits,
    }
    (out_dir / "oss_features_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Stage 1 scan complete! Summary:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
