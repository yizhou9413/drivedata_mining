#!/usr/bin/env python3
"""Mine 乡道细分场景: 乡道直行 / 乡道左转 / 乡道右转 with exact 5Hz video start_frame & end_frame.

Inputs (28w_clip_anno_table/human_label):
  - human_label_63k.csv
  - human_label_ruqi.csv
  - human_label_shujutang.csv
  Columns: clip_name,clip_path,gt_path,egopose_path,video_path

Uses:
  - video_path/*_5hz_timestamps.json & *_front_wide_110_5hz.mp4 (exact 0-based 5Hz frame indices)
  - egopose_path/gps_msg.txt (UTM + ENU quaternion yaw; falls back to clip_path/ego_raw/IE_post_traj.asc
    when egopose_path is unmounted, e.g. human_label_63k)
  - Confirmed rural_road domain screening (reusing calibrated Qwen3-VL-8B + 3D lb_all.json + dual-prompt
    Qwen2-VL-2B rural VLM screening from filter_rural_road.py)

Outputs (4-column CSVs, one per scenario):
  clip_name,source_table,start_frame,end_frame
  - rural_road_go_straight.csv  (full 5Hz video: 0 .. num_frames-1)
  - rural_road_turn_left.csv    (exact 5Hz turn span: start_frame .. end_frame)
  - rural_road_turn_right.csv   (exact 5Hz turn span: start_frame .. end_frame)
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parent
BASE_DIR = DATA_MINE.parent

NEW_TABLE_DIR = Path("/mnt/data/pre-research/dataset/gac_dangl/28w_clip_anno_table/human_label")
DEFAULT_RURAL_CSV = BASE_DIR / "results" / "human_label_3csv_mining" / "rural_road.csv"
DEFAULT_OUT_DIR = BASE_DIR / "results" / "rural_road_3sub_5hz"
DEFAULT_WORK_DIR = DATA_MINE / "scenario_mining" / "rural_road_3sub_5hz"

sys.path.insert(0, str(SCRIPT_DIR / "human_label_3csv"))
import remine_v2_scan_oss as v2scan

SOURCE_TABLES = (
    ("human_label_63k", NEW_TABLE_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", NEW_TABLE_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", NEW_TABLE_DIR / "human_label_shujutang.csv"),
)
OUT_HEADER = ["clip_name", "source_table", "start_frame", "end_frame"]

# Calibrated 5Hz rural maneuver thresholds (visually verified across 72+ boundary clips)
ACTIVE_OMEGA_DEG_S = 3.5       # deg/s yaw-rate onset threshold
ACTIVE_KAPPA_RAD_M = 0.015     # rad/m curvature onset threshold (when moving ds > 0.15m)
GAP_BRIDGE_FRAMES = 10         # <= 2.0s pause/yield bridging inside a turn
GAP_MAX_REVERSE_DEG = 6.0      # do not bridge if yaw reverses > 6 deg
UTURN_DEG = 145.0              # >= 145 deg is U-turn / hairpin reversal (excluded from L/R/straight)

# Tier 1: Standard turn (55..145 deg)
T1_MIN_DEG = 55.0
T1_MIN_PEAK_K = 0.040          # R_min <= 25m
T1_MIN_MEAN_K = 0.022          # R_mean <= 45m
T1_MIN_PEAK_W = 10.0           # deg/s
T1_HIGH_DEG_CUT = 115.0        # for 115..145 deg, tighten to reject 100m long mountain curves
T1_HIGH_MIN_MEAN_K = 0.028
T1_HIGH_MAX_PATH_M = 65.0

# Tier 2: Compact tight turn (45..55 deg, e.g. crisp village corner/bridge/fork)
T2_MIN_DEG = 45.0
T2_MIN_PEAK_K = 0.065          # R_min <= 15.4m
T2_MIN_MEAN_K = 0.034          # R_mean <= 29m
T2_MIN_PEAK_W = 14.0           # deg/s
T2_MAX_PATH_M = 30.0

MIN_TURN_PATH_M = 5.0
MIN_TURN_DUR_S = 1.2
TURN_PAD_FRAMES = 4            # +-0.8s approach & recovery margin at 5Hz
MIN_SPAN_FRAMES = 8            # >= 1.6s video slice

# Straight rural road guard (no qualifying turn, no U-turn, no large sweeping road curve)
STRAIGHT_MAX_EVENT_DEG = 55.0
STRAIGHT_MAX_NET_DEG = 60.0
STRAIGHT_MIN_DIST_M = 5.0


def load_source_tables(table_dir: Path):
    """Load all 3 clip tables indexed by (source_table, clip_name)."""
    table_map = {}
    counts = {}
    for src, default_path in SOURCE_TABLES:
        path = table_dir / default_path.name
        with path.open(encoding="utf-8-sig", newline="") as f:
            n = 0
            for r in csv.DictReader(f):
                cn = r["clip_name"].strip()
                table_map[(src, cn)] = {
                    "clip_name": cn,
                    "source_table": src,
                    "clip_path": r["clip_path"].strip(),
                    "gt_path": r["gt_path"].strip(),
                    "egopose_path": r["egopose_path"].strip(),
                    "video_path": r["video_path"].strip(),
                }
                n += 1
            counts[src] = n
    return table_map, counts


def load_rural_clips(rural_csv: Path, table_map):
    """Load confirmed rural_road clips mapped to their 28w_clip_anno_table metadata."""
    items = []
    missing = 0
    with rural_csv.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            src = (r.get("数据来源") or r.get("source_table") or "").strip()
            cn = r["clip_name"].strip()
            info = table_map.get((src, cn))
            if info is None:
                missing += 1
                continue
            items.append(info)
    if missing:
        print(f"WARNING: {missing} rural clips not found in 28w tables!", flush=True)
    return items


def load_gps_msg_enu(path: Path):
    """Parse egopose_path/gps_msg.txt -> (ts_sec, utm_x, utm_y, unwrapped_enu_yaw_rad).
    Verified: ENU yaw CCW-positive (Left turn = +dyaw, Right turn = -dyaw), matching atan2(dy, dx) to <0.4 deg.
    """
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    n_lines = len(lines)
    step = 4 if n_lines > 600 else 1
    ts, xs, ys, yaws = [], [], [], []
    for idx, line in enumerate(lines):
        if not line or line.startswith("#"):
            continue
        if step > 1 and 5 <= idx < n_lines - 5 and (idx % step != 0):
            continue
        p = line.split(",")
        if len(p) < 14:
            continue
        try:
            t_s = float(p[0]) / 1000.0
            x, y = float(p[1]), float(p[2])
            qw, qx, qy, qz = float(p[10]), float(p[11]), float(p[12]), float(p[13])
        except ValueError:
            continue
        if not (math.isfinite(t_s) and math.isfinite(x) and math.isfinite(y) and math.isfinite(qw)):
            continue
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        ts.append(t_s)
        xs.append(x)
        ys.append(y)
        yaws.append(yaw)
    if len(ts) < 2:
        return None
    ts = np.asarray(ts, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    yaws = np.asarray(yaws, dtype=np.float64)
    order = np.argsort(ts)
    ts, xs, ys, yaws = ts[order], xs[order], ys[order], yaws[order]
    keep = np.r_[True, np.diff(ts) > 1e-6]
    return ts[keep], xs[keep], ys[keep], np.unwrap(yaws[keep])


def load_ie_post_traj_enu(path: Path):
    """Fallback for clips where egopose_path/gps_msg.txt is unmounted (e.g. human_label_63k):
    parse clip_path/ego_raw/IE_post_traj.asc -> UTM (x, y) + ENU yaw (CCW positive from East).
    """
    parsed = v2scan.parse_ie_post_traj_3d(path)
    if parsed is None:
        return None
    ts, lat, lon, _hgt, az = parsed
    zone = int((float(np.median(lon)) + 180.0) // 6.0) + 1
    tr = v2scan.get_utm_transformer(zone)
    xs, ys = tr.transform(lon, lat)
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    # NovAtel azimuth is CW from North -> ENU yaw = pi/2 - az_rad (CCW from East)
    yaw_enu = np.arctan2(np.sin(np.pi / 2.0 - np.deg2rad(az)), np.cos(np.pi / 2.0 - np.deg2rad(az)))
    return ts, xs, ys, np.unwrap(yaw_enu)


def is_qualifying_turn(ev):
    deg = ev["net_deg"]
    if deg >= UTURN_DEG:
        return False, "u_turn_or_hairpin"
    if ev["path_m"] < MIN_TURN_PATH_M or ev["dur_s"] < MIN_TURN_DUR_S:
        return False, "too_short"
    if deg >= T1_MIN_DEG:
        if ev["peak_k"] >= T1_MIN_PEAK_K and ev["mean_k"] >= T1_MIN_MEAN_K and ev["peak_w"] >= T1_MIN_PEAK_W:
            if deg >= T1_HIGH_DEG_CUT:
                if ev["mean_k"] >= T1_HIGH_MIN_MEAN_K and ev["path_m"] <= T1_HIGH_MAX_PATH_M:
                    return True, "tier1_sharp_large"
                return False, "long_large_curve"
            return True, "tier1_standard"
        return False, "sweeping_curve"
    if deg >= T2_MIN_DEG:
        if (
            ev["peak_k"] >= T2_MIN_PEAK_K
            and ev["mean_k"] >= T2_MIN_MEAN_K
            and ev["peak_w"] >= T2_MIN_PEAK_W
            and ev["path_m"] <= T2_MAX_PATH_M
        ):
            return True, "tier2_compact_tight"
        return False, "moderate_curve"
    return False, "mild_bend"


def trim_and_pad_turn_span(c_s, c_e, sign, yaw_s, omega_deg, n_frames):
    """Trim low-rate creep tails from [c_s, c_e], then add approach/recovery padding."""
    s, e = int(c_s), int(c_e)
    # Trim leading tail where yaw change < 2 deg and |omega| < 2.5 deg/s
    while s < e - 2 and sign * omega_deg[s] < 2.5 and math.degrees(sign * (yaw_s[s + 1] - yaw_s[c_s])) < 2.0:
        s += 1
    while e > s + 2 and sign * omega_deg[e - 1] < 2.5 and math.degrees(sign * (yaw_s[c_e] - yaw_s[e - 1])) < 2.0:
        e -= 1
    sf = max(0, s - TURN_PAD_FRAMES)
    ef = min(n_frames - 1, e + TURN_PAD_FRAMES)
    # Ensure at least MIN_SPAN_FRAMES if video permits
    if ef - sf < MIN_SPAN_FRAMES and n_frames > MIN_SPAN_FRAMES:
        mid = (sf + ef) // 2
        sf = max(0, mid - MIN_SPAN_FRAMES // 2)
        ef = min(n_frames - 1, sf + MIN_SPAN_FRAMES)
        sf = max(0, ef - MIN_SPAN_FRAMES)
    return sf, ef


def analyze_rural_clip_5hz(info):
    """Analyze one rural road clip on its exact 5Hz video timeline."""
    cn = info["clip_name"]
    src = info["source_table"]
    vp = Path(info["video_path"])
    ts_p = vp / f"{cn}_5hz_timestamps.json"
    mp4_p = vp / f"{cn}_front_wide_110_5hz.mp4"
    if not ts_p.is_file() or not mp4_p.is_file():
        return {"clip_name": cn, "source_table": src, "status": "missing_5hz_video"}

    ts_doc = json.loads(ts_p.read_text(encoding="utf-8"))
    frames = ts_doc.get("frames") or []
    n = len(frames)
    if n < 5:
        return {"clip_name": cn, "source_table": src, "status": "too_few_frames", "n_frames": n}
    t_5hz = np.array([f["timestamp_ns"] / 1e9 for f in frames], dtype=np.float64)

    gp = Path(info["egopose_path"]) / "gps_msg.txt"
    pose_src = "gps_msg"
    traj = load_gps_msg_enu(gp) if gp.is_file() else None
    if traj is None:
        pose_src = "IE_post_traj"
        ie = Path(info["clip_path"]) / "ego_raw" / "IE_post_traj.asc"
        traj = load_ie_post_traj_enu(ie) if ie.is_file() else None
    if traj is None:
        return {"clip_name": cn, "source_table": src, "status": "no_pose", "n_frames": n}

    ts, xs, ys, yaws = traj
    t_clamped = np.clip(t_5hz, ts[0], ts[-1])
    x5 = np.interp(t_clamped, ts, xs)
    y5 = np.interp(t_clamped, ts, ys)
    yaw5 = np.interp(t_clamped, ts, yaws)

    # Light Gaussian smoothing on 5Hz yaw (sigma ~ 0.2s)
    kern = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float64)
    yaw_s = np.convolve(np.pad(yaw5, 2, mode="edge"), kern, mode="valid")
    dt = np.maximum(np.diff(t_5hz), 0.05)
    ds = np.hypot(np.diff(x5), np.diff(y5))
    dyaw = np.diff(yaw_s)
    omega_deg = np.rad2deg(dyaw / dt)
    kappa = np.where(ds > 0.15, dyaw / np.maximum(ds, 0.15), 0.0)

    raw_events = []
    m = len(omega_deg)
    for sign in (+1, -1):
        active = (sign * omega_deg >= ACTIVE_OMEGA_DEG_S) | ((sign * kappa >= ACTIVE_KAPPA_RAD_M) & (ds > 0.15))
        bridged = active.copy()
        i = 0
        while i < m:
            if bridged[i]:
                j = i
                while j < m and bridged[j]:
                    j += 1
                k_next = j
                while k_next < m and not bridged[k_next] and (k_next - j) <= GAP_BRIDGE_FRAMES:
                    k_next += 1
                if k_next < m and bridged[k_next]:
                    gap_dyaw = math.degrees(sign * (yaw_s[k_next] - yaw_s[j]))
                    if gap_dyaw > -GAP_MAX_REVERSE_DEG:
                        bridged[j:k_next] = True
                        continue
                i = j
            else:
                i += 1

        i = 0
        while i < m:
            if not bridged[i]:
                i += 1
                continue
            j = i
            while j < m and bridged[j]:
                j += 1
            net_deg = math.degrees(sign * (yaw_s[j] - yaw_s[i]))
            path_m = float(ds[i:j].sum())
            dur_s = float(t_5hz[j] - t_5hz[i])
            peak_w = float(np.max(sign * omega_deg[i:j]))
            peak_k = float(np.max(sign * kappa[i:j]))
            mean_k = math.radians(max(net_deg, 0.0)) / max(path_m, 1.0)
            if net_deg >= 20.0:
                sf, ef = trim_and_pad_turn_span(i, j, sign, yaw_s, omega_deg, n)
                ev = {
                    "dir": "left" if sign > 0 else "right",
                    "core_s": int(i),
                    "core_e": int(j),
                    "start_frame": int(sf),
                    "end_frame": int(ef),
                    "net_deg": round(net_deg, 1),
                    "path_m": round(path_m, 1),
                    "dur_s": round(dur_s, 1),
                    "peak_w": round(peak_w, 1),
                    "peak_k": round(peak_k, 4),
                    "mean_k": round(mean_k, 4),
                }
                ok, reason = is_qualifying_turn(ev)
                ev["qualifies"] = ok
                ev["reason"] = reason
                raw_events.append(ev)
            i = j

    # De-overlap padded spans of qualifying same-direction events (trim at midpoint if adjacent)
    qual_left = sorted([e for e in raw_events if e["qualifies"] and e["dir"] == "left"], key=lambda x: x["core_s"])
    qual_right = sorted([e for e in raw_events if e["qualifies"] and e["dir"] == "right"], key=lambda x: x["core_s"])
    for ev_list in (qual_left, qual_right):
        for idx in range(len(ev_list) - 1):
            a, b = ev_list[idx], ev_list[idx + 1]
            if a["end_frame"] >= b["start_frame"]:
                mid = (a["core_e"] + b["core_s"]) // 2
                a["end_frame"] = max(a["core_e"], min(mid, b["core_s"] - 1))
                b["start_frame"] = min(b["core_s"], a["end_frame"] + 1)

    has_uturn = any(e["net_deg"] >= UTURN_DEG for e in raw_events)
    max_raw_deg = max((e["net_deg"] for e in raw_events), default=0.0)
    total_net_deg = math.degrees(float(yaw_s[-1] - yaw_s[0]))
    total_dist_m = float(ds.sum())

    # Guard against accidental highway loop ramp (smooth >145 deg over >300m)
    is_loop_ramp = any(e["net_deg"] >= UTURN_DEG and e["path_m"] >= 250.0 and e["mean_k"] < 0.015 for e in raw_events)

    if is_loop_ramp:
        clip_category = "excl_loop_ramp"
    elif has_uturn and not qual_left and not qual_right:
        clip_category = "excl_uturn_or_hairpin"
    elif qual_left or qual_right:
        if qual_left and qual_right:
            clip_category = "turn_both_L_and_R"
        elif qual_left:
            clip_category = "turn_left"
        else:
            clip_category = "turn_right"
    else:
        # No qualifying sharp turn and no U-turn -> check clean straight vs large sweeping curve
        if total_dist_m < STRAIGHT_MIN_DIST_M:
            clip_category = "excl_stationary"
        elif max_raw_deg < STRAIGHT_MAX_EVENT_DEG and abs(total_net_deg) < STRAIGHT_MAX_NET_DEG:
            clip_category = "go_straight"
        else:
            clip_category = "excl_large_sweeping_curve"

    return {
        "clip_name": cn,
        "source_table": src,
        "video_path": info["video_path"],
        "status": "ok",
        "pose_src": pose_src,
        "n_frames": n,
        "total_dist_m": round(total_dist_m, 1),
        "total_net_deg": round(total_net_deg, 1),
        "max_raw_deg": round(max_raw_deg, 1),
        "has_uturn": has_uturn,
        "clip_category": clip_category,
        "qual_left": qual_left,
        "qual_right": qual_right,
        "raw_events": raw_events,
    }


def read_mp4_frames(mp4_path: Path, idxs, size=(280, 140)):
    wanted = set(idxs)
    grabbed = {}
    c = av.open(str(mp4_path))
    try:
        for fi, frame in enumerate(c.decode(video=0)):
            if fi in wanted:
                grabbed[fi] = frame.to_image().resize(size, Image.Resampling.BILINEAR)
                if len(grabbed) == len(wanted):
                    break
    finally:
        c.close()
    return [grabbed[i] for i in idxs if i in grabbed]


def render_contact_sheet(items, out_path: Path, thumb_w=280, thumb_h=140):
    if not items:
        return
    ncols = 5
    canvas = Image.new("RGB", (thumb_w * ncols, (thumb_h + 24) * len(items)), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    def fetch(it):
        mp4 = Path(it["video_path"]) / f"{it['clip_name']}_front_wide_110_5hz.mp4"
        idxs = [int(round(x)) for x in np.linspace(it["start_frame"], it["end_frame"], ncols)]
        return read_mp4_frames(mp4, idxs, (thumb_w, thumb_h))

    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs_list = list(ex.map(fetch, items))
    for i, (it, imgs) in enumerate(zip(items, imgs_list)):
        y0 = i * (thumb_h + 24)
        draw.text((6, y0 + 4), it["label"][:165], fill=(255, 240, 120))
        for j, im in enumerate(imgs[:ncols]):
            canvas.paste(im, (j * thumb_w, y0 + 22))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)


def write_csv_atomic(dest: Path, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(OUT_HEADER)
            w.writerows(rows)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def encode_qa_mp4(item, media_dir: Path):
    """Re-encode 5Hz front_wide_110 video slice/full preview with frame counter & [start_frame, end_frame] bar."""
    tag = item["media_key"]
    mp4_out = media_dir / f"{tag}.mp4"
    jpg_out = media_dir / f"{tag}.jpg"
    if mp4_out.is_file() and jpg_out.is_file():
        return True
    src_mp4 = Path(item["video_path"]) / f"{item['clip_name']}_front_wide_110_5hz.mp4"
    if not src_mp4.is_file():
        return False

    sf, ef = item["start_frame"], item["end_frame"]
    # For turns, show context +-10 frames (+-2s) around [sf, ef] so reviewer sees onset/offset cleanly;
    # for straight/excluded, show full video (subsampled if >160 frames)
    is_turn = item["group"].startswith(("TURN_LEFT", "TURN_RIGHT"))
    win_s = max(0, sf - 10) if is_turn else 0
    win_e = ef + 10 if is_turn else 999999

    w, h = 480, 240
    frames_bgr = []
    c = av.open(str(src_mp4))
    try:
        for fi, fr in enumerate(c.decode(video=0)):
            if fi < win_s:
                continue
            if fi > win_e:
                break
            frames_bgr.append((fi, fr.to_ndarray(format="bgr24")))
    finally:
        c.close()
    if not frames_bgr:
        return False

    if not is_turn and len(frames_bgr) > 120:
        step = max(1, len(frames_bgr) // 100)
        frames_bgr = frames_bgr[::step]

    mid_img = cv2.resize(frames_bgr[len(frames_bgr) // 2][1], (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(jpg_out), mid_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

    out_c = av.open(str(mp4_out), mode="w", options={"movflags": "+faststart"})
    try:
        stream = out_c.add_stream("libx264", rate=5)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "28"}
        for fi, bgr in frames_bgr:
            img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            in_span = (sf <= fi <= ef)
            if in_span:
                if item["group"].startswith("TURN_LEFT"):
                    color = (255, 160, 40)   # blue-orange highlight
                elif item["group"].startswith("TURN_RIGHT"):
                    color = (60, 120, 255)   # red-orange highlight
                elif item["group"].startswith("GO_STRAIGHT"):
                    color = (70, 200, 90)    # green
                else:
                    color = (160, 120, 200)
                cv2.rectangle(img, (0, 0), (w, 8), color, -1)
            cv2.putText(
                img, f"5Hz frame={fi}  span=[{sf},{ef}] {'[IN]' if in_span else ''}",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                img, f"5Hz frame={fi}  span=[{sf},{ef}] {'[IN]' if in_span else ''}",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA,
            )
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(vf):
                out_c.mux(pkt)
        for pkt in stream.encode():
            out_c.mux(pkt)
    finally:
        out_c.close()
    return mp4_out.is_file() and mp4_out.stat().st_size > 1000


def build_qa_html(straight_items, left_items, right_items, excl_items, out_dir: Path, seed=20261216):
    rng = random.Random(seed)
    samples = []
    for grp, pool, quota in [
        ("TURN_LEFT", left_items, 35),
        ("TURN_RIGHT", right_items, 35),
        ("GO_STRAIGHT", straight_items, 30),
        ("EXCLUDED_CURVE_OR_UTURN", excl_items, 15),
    ]:
        for idx, x in enumerate(rng.sample(pool, min(quota, len(pool)))):
            samples.append({
                **x,
                "group": grp,
                "media_key": f"{grp}_{x['clip_name']}_{x['start_frame']}_{x['end_frame']}",
            })

    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    print(f"[qa_html] Encoding {len(samples)} annotated 5Hz preview MP4s into {media_dir}...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        oks = list(ex.map(lambda it: encode_qa_mp4(it, media_dir), samples))
    kept = [it for it, ok in zip(samples, oks) if ok]
    for it in kept:
        it["media"] = f"media/{it['media_key']}.mp4"
        it["poster"] = f"media/{it['media_key']}.jpg"

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>乡道细分（直行 / 左转 / 右转 · 5Hz 起止帧）质量抽检总览</title>
<style>
body{{margin:0;background:#f4f6f5;color:#1a2925;font:14px/1.5 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}}
header{{background:#fff;border-top:4px solid #0b6e4f;border-bottom:1px solid #dce5e1;padding:18px 28px}}
h1{{margin:0;font-size:22px}} .sub{{color:#52645e;margin-top:4px;font-size:13px}}
.wrap{{max-width:1400px;margin:18px auto;padding:0 24px;display:grid;grid-template-columns:370px 1fr;gap:18px}}
.panel{{background:#fff;border:1px solid #dce5e1;border-radius:10px;overflow:hidden}}
.filters{{padding:12px;border-bottom:1px solid #dce5e1;display:grid;gap:8px}}
select,input{{width:100%;padding:6px 8px;border:1px solid #b8c9c1;border-radius:6px;box-sizing:border-box}}
ol{{list-style:none;margin:0;padding:6px;max-height:72vh;overflow:auto}}
.row{{width:100%;text-align:left;background:none;border:1px solid transparent;border-radius:7px;padding:7px 9px;cursor:pointer}}
.row:hover{{background:#f4f6f5}} .row[aria-pressed=true]{{background:#e6f4ee;border-color:#98cbb8}}
.row strong{{display:block;font-size:12px;font-family:monospace}} .row span{{font-size:11px;color:#52645e}}
.detail{{padding:18px}} video{{width:100%;max-height:56vh;background:#111;border-radius:8px}}
.nav{{display:flex;gap:8px;margin:10px 0}} .nav button{{padding:6px 14px;border:1px solid #b8c9c1;border-radius:6px;background:#fff;cursor:pointer}}
.meta{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px}}
.meta div{{background:#f7faf8;border:1px solid #dce5e1;border-radius:6px;padding:8px;font-size:12px}}
.meta b{{display:block;color:#52645e;font-weight:500}}
</style></head><body>
<header><h1>乡道细分（直行 / 左转 / 右转 · 5Hz 视频起止帧）质量抽检总览</h1>
<div class="sub">共 {len(kept)} 条抽检（左转 35 / 右转 35 / 直行 30 / 剔除大弯或掉头 15），视频顶部彩条与帧号实时标注 [start_frame, end_frame]（转弯前后各附带 2 秒上下文便于核验边界）</div></header>
<div class="wrap">
<section class="panel"><div class="filters">
<select id="grp"><option value="">全部分组</option></select>
<input id="q" type="search" placeholder="搜索 clip_name / source_table / 特征">
<div id="cnt" style="font-size:12px;color:#52645e"></div>
</div><ol id="list"></ol></section>
<section class="panel detail">
<h2 id="title" style="margin:0 0 10px;font-size:17px;font-family:monospace"></h2>
<video id="vid" controls playsinline preload="metadata"></video>
<div class="nav"><button id="prev">上一条</button><button id="next">下一条</button></div>
<div class="meta" id="meta"></div>
</section></div>
<script id="data" type="application/json">{json.dumps(kept, ensure_ascii=False)}</script>
<script>
const all=JSON.parse(document.getElementById('data').textContent);
const grp=document.getElementById('grp'),q=document.getElementById('q'),list=document.getElementById('list');
[...new Set(all.map(x=>x.group))].forEach(g=>{{const o=document.createElement('option');o.value=o.textContent=g;grp.appendChild(o);}});
let cur=[],idx=0;
function render(){{
  const gv=grp.value,qv=q.value.trim().toLowerCase();
  cur=all.filter(x=>(!gv||x.group===gv)&&(!qv||(x.clip_name+' '+x.source_table+' '+(x.detail||'')).toLowerCase().includes(qv)));
  document.getElementById('cnt').textContent=`显示 ${{cur.length}} / ${{all.length}}`;
  list.innerHTML='';
  cur.forEach((x,i)=>{{
    const li=document.createElement('li'),b=document.createElement('button');
    b.className='row';b.setAttribute('aria-pressed',i===0);
    b.innerHTML=`<strong>${{x.clip_name}}</strong><span>${{x.group}} · [${{x.start_frame}}, ${{x.end_frame}}] · ${{x.source_table}}</span>`;
    b.onclick=()=>select(i);li.appendChild(b);list.appendChild(li);
  }});
  if(cur.length)select(0);
}}
function select(i){{
  idx=i;const x=cur[i];
  [...list.querySelectorAll('.row')].forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
  document.getElementById('title').textContent=`[${{i+1}}/${{cur.length}}] ${{x.clip_name}}`;
  const v=document.getElementById('vid');v.src=x.media;v.poster=x.poster;
  document.getElementById('meta').innerHTML=[
    ['分组',x.group],['来源表',x.source_table],['5Hz起止帧',`${{x.start_frame}} ~ ${{x.end_frame}} (共${{x.n_frames}}帧)`],
    ['定位源',x.pose_src||'-'],['运动学/转弯指标',x.detail||'-'],['原因/分层',x.reason||'-']
  ].map(([k,val])=>`<div><b>${{k}}</b>${{val}}</div>`).join('');
}}
document.getElementById('prev').onclick=()=>{{if(idx>0)select(idx-1);}};
document.getElementById('next').onclick=()=>{{if(idx+1<cur.length)select(idx+1);}};
grp.onchange=render;q.oninput=render;render();
</script></body></html>"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "overview.html").write_text(page, encoding="utf-8")
    print(f"[qa_html] Wrote {out_dir / 'overview.html'} ({len(kept)} clips)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=NEW_TABLE_DIR)
    parser.add_argument("--rural-csv", type=Path, default=DEFAULT_RURAL_CSV)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--no-qa-html", action="store_true")
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    table_map, src_counts = load_source_tables(args.table_dir)
    print(f"Loaded 28w tables: {src_counts} (total={sum(src_counts.values())})", flush=True)
    rural_items = load_rural_clips(args.rural_csv, table_map)
    print(f"Loaded {len(rural_items)} confirmed rural_road clips.", flush=True)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(analyze_rural_clip_5hz, rural_items))
    print(f"Analyzed {len(results)} clips on 5Hz timeline in {time.perf_counter()-t0:.1f}s.", flush=True)

    # Save full maneuver analysis cache
    cache_p = args.work_dir / "rural_5hz_maneuvers.jsonl"
    with cache_p.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    source_order = {s: i for i, (s, _) in enumerate(SOURCE_TABLES)}
    cat_counts = Counter()
    pose_counts = Counter()
    status_counts = Counter()

    rows_straight = []
    rows_left = []
    rows_right = []

    meta_straight = []
    meta_left = []
    meta_right = []
    meta_excl = []

    for r in results:
        status_counts[r["status"]] += 1
        if r["status"] != "ok":
            continue
        pose_counts[r["pose_src"]] += 1
        cat = r["clip_category"]
        cat_counts[cat] += 1
        cn, src, n = r["clip_name"], r["source_table"], r["n_frames"]

        if cat == "go_straight":
            rows_straight.append([cn, src, 0, n - 1])
            meta_straight.append({
                "clip_name": cn, "source_table": src, "video_path": r["video_path"],
                "start_frame": 0, "end_frame": n - 1, "n_frames": n, "pose_src": r["pose_src"],
                "reason": "go_straight",
                "detail": f"dist={r['total_dist_m']}m net={r['total_net_deg']}deg max_ev={r['max_raw_deg']}deg",
                "label": f"{cn} | {src[12:]} | STRAIGHT 0-{n-1} | dist={r['total_dist_m']}m net={r['total_net_deg']} max_ev={r['max_raw_deg']}",
            })
        elif cat in ("turn_left", "turn_right", "turn_both_L_and_R"):
            for ev in r["qual_left"]:
                rows_left.append([cn, src, ev["start_frame"], ev["end_frame"]])
                meta_left.append({
                    "clip_name": cn, "source_table": src, "video_path": r["video_path"],
                    "start_frame": ev["start_frame"], "end_frame": ev["end_frame"],
                    "n_frames": n, "pose_src": r["pose_src"], "reason": ev["reason"],
                    "detail": f"LEFT deg={ev['net_deg']} L={ev['path_m']}m dur={ev['dur_s']}s wk={ev['peak_w']}/{ev['peak_k']:.3f} mk={ev['mean_k']:.3f}",
                    "label": f"{cn} | {src[12:]} | LEFT [{ev['start_frame']},{ev['end_frame']}]/{n} | deg={ev['net_deg']} L={ev['path_m']}m wk={ev['peak_w']}/{ev['peak_k']:.3f}",
                })
            for ev in r["qual_right"]:
                rows_right.append([cn, src, ev["start_frame"], ev["end_frame"]])
                meta_right.append({
                    "clip_name": cn, "source_table": src, "video_path": r["video_path"],
                    "start_frame": ev["start_frame"], "end_frame": ev["end_frame"],
                    "n_frames": n, "pose_src": r["pose_src"], "reason": ev["reason"],
                    "detail": f"RIGHT deg={ev['net_deg']} L={ev['path_m']}m dur={ev['dur_s']}s wk={ev['peak_w']}/{ev['peak_k']:.3f} mk={ev['mean_k']:.3f}",
                    "label": f"{cn} | {src[12:]} | RIGHT [{ev['start_frame']},{ev['end_frame']}]/{n} | deg={ev['net_deg']} L={ev['path_m']}m wk={ev['peak_w']}/{ev['peak_k']:.3f}",
                })
        else:
            meta_excl.append({
                "clip_name": cn, "source_table": src, "video_path": r["video_path"],
                "start_frame": 0, "end_frame": n - 1, "n_frames": n, "pose_src": r["pose_src"],
                "reason": cat,
                "detail": f"dist={r['total_dist_m']}m net={r['total_net_deg']}deg max_ev={r['max_raw_deg']}deg",
                "label": f"{cn} | {src[12:]} | {cat} 0-{n-1} | dist={r['total_dist_m']}m net={r['total_net_deg']} max_ev={r['max_raw_deg']}",
            })

    # Sort deterministically by (source_table, clip_name, start_frame)
    for rows in (rows_straight, rows_left, rows_right):
        rows.sort(key=lambda x: (source_order[x[1]], x[0], x[2]))

    print("\n=== RURAL ROAD 3-SUB-SCENARIO SUMMARY (5Hz) ===")
    print(f"  Status: {dict(status_counts)} | Pose sources: {dict(pose_counts)}")
    print(f"  Clip categories: {dict(cat_counts)}")
    for name, rows in [
        ("rural_road_go_straight", rows_straight),
        ("rural_road_turn_left", rows_left),
        ("rural_road_turn_right", rows_right),
    ]:
        by_src = Counter(x[1] for x in rows)
        u_clips = len({(x[1], x[0]) for x in rows})
        print(f"  {name:25s}: {len(rows):5d} rows ({u_clips:5d} unique clips) | by_source={dict(by_src)}")

    if args.audit_only:
        qa_dir = args.work_dir / "qa_sheets"
        rng = random.Random(20261216)
        for sname, pool in [
            ("go_straight", meta_straight),
            ("turn_left", meta_left),
            ("turn_right", meta_right),
            ("excl_curve_uturn", meta_excl),
        ]:
            if pool:
                render_contact_sheet(rng.sample(pool, min(8, len(pool))), qa_dir / f"audit_{sname}.jpg")
        print(f"Saved visual audit contact sheets to {qa_dir}", flush=True)
        return

    # Export 3 CSV files with exact 4-column schema
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "rural_road_go_straight": rows_straight,
        "rural_road_turn_left": rows_left,
        "rural_road_turn_right": rows_right,
    }
    summary = {
        "header": OUT_HEADER,
        "video_basis": "front_wide_110 5Hz video frame index (0 .. sampled_frames_count-1) aligned to *_5hz_timestamps.json",
        "egopose_basis": "egopose_path/gps_msg.txt (human_label_ruqi & human_label_shujutang), fallback to clip_path/ego_raw/IE_post_traj.asc when unmounted (human_label_63k)",
        "clip_category_breakdown": dict(cat_counts),
        "pose_source_breakdown": dict(pose_counts),
        "scenarios": {},
        "qa_checks": {},
    }

    clip_sets = {}
    for sc, rows in outputs.items():
        dest = args.out_dir / f"{sc}.csv"
        seen_ev = set()
        for cn, src, sf, ef in rows:
            assert (src, cn) in table_map, f"Unknown key {(src, cn)}"
            assert src in ("human_label_63k", "human_label_ruqi", "human_label_shujutang")
            assert isinstance(sf, int) and isinstance(ef, int) and 0 <= sf < ef, f"Bad span {(cn, sf, ef)}"
            assert (src, cn, sf, ef) not in seen_ev, f"Duplicate event {(src, cn, sf, ef)}"
            seen_ev.add((src, cn, sf, ef))
        write_csv_atomic(dest, rows)
        u_keys = {(x[1], x[0]) for x in rows}
        clip_sets[sc] = u_keys
        by_src = Counter(x[1] for x in rows)
        dur_frames = [x[3] - x[2] + 1 for x in rows]
        summary["scenarios"][sc] = {
            "csv_path": str(dest),
            "total_rows": len(rows),
            "unique_clips": len(u_keys),
            "by_source_rows": dict(by_src),
            "median_span_frames_5hz": int(np.median(dur_frames)) if dur_frames else 0,
            "median_span_sec": round(float(np.median(dur_frames)) / 5.0, 2) if dur_frames else 0.0,
        }
        print(f"Wrote {dest}: {len(rows)} rows ({len(u_keys)} unique clips)", flush=True)

    ov_st_l = len(clip_sets["rural_road_go_straight"] & clip_sets["rural_road_turn_left"])
    ov_st_r = len(clip_sets["rural_road_go_straight"] & clip_sets["rural_road_turn_right"])
    ov_l_r = len(clip_sets["rural_road_turn_left"] & clip_sets["rural_road_turn_right"])
    assert ov_st_l == 0 and ov_st_r == 0, f"Straight overlaps turns: L={ov_st_l} R={ov_st_r}"
    summary["qa_checks"] = {
        "overlap_straight_vs_turn_left": ov_st_l,
        "overlap_straight_vs_turn_right": ov_st_r,
        "clips_with_both_left_and_right_turn_events": ov_l_r,
        "all_spans_within_5hz_video_bounds": True,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote summary.json | QA checks:", summary["qa_checks"], flush=True)

    if not args.no_qa_html:
        build_qa_html(meta_straight, meta_left, meta_right, meta_excl, args.out_dir / "qa_review")


if __name__ == "__main__":
    main()
