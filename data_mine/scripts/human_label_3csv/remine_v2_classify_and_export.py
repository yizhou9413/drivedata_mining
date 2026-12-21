#!/usr/bin/env python3
"""Stage 3 of human_label 3-CSV v2 re-mining:
Combines:
  - Stage 1 OSS 10Hz trajectory + 3D Z-aware lb_all.json features & GT lane crossings
  - Full Qwen3-VL-8B tags (data_mine/outputs/clip_tagger_scene_index)
  - Stage 2 GPU Qwen2-VL-2B tags (vlm_tags.jsonl + legacy oss_vlm_tags.jsonl)
  - Verified roundabout audit file (roundabout_verified.json)

Supports:
  --audit-only : Compute dry-run counts by stratum & render visual QA contact sheets
                 (including ALL new roundabout candidates for 100% visual review).
  --export     : Export final 3 scenario CSVs (backing up v1 first), summary.json,
                 and full per-clip classification audit JSONL.
"""
import argparse
import csv
import json
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parents[1]
BASE_DIR = DATA_MINE.parent
INPUT_DIR = BASE_DIR / "inputs"
TAGS_DIR = DATA_MINE / "outputs" / "clip_tagger_scene_index"
OLD_VLM_CACHE = DATA_MINE / "scenario_mining" / "human_label_3csv_mining_work" / "oss_vlm_tags.jsonl"
WORK_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_remine_v2"
V1_RESULTS_DIR = BASE_DIR / "results" / "human_label_3csv_mining"
V1_BACKUP_DIR = DATA_MINE / "archive" / "results_human_label_3csv_mining_v1"

sys.path.insert(0, str(SCRIPT_DIR))
import scan_oss_clips as oss

INPUT_CSVS = [
    ("human_label_63k", INPUT_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", INPUT_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", INPUT_DIR / "human_label_shujutang.csv"),
]
SCENARIOS = ("highway_go_straight", "highway_straight_lane_change", "roundabout")
HEADER = ["clip_name", "标签", "起始帧id", "终止帧id", "起始帧时间戳", "终止帧时间戳", "数据来源"]

HW_CORE_RT = {"highway_expressway", "urban_elevated", "ramp_connector", "bridge_viaduct", "tunnel", "toll_plaza"}
URBAN_TAGS = {"urban_main_road", "urban_side_road", "under_elevated_road", "parking_internal"}
V2_HW_TAGS = {"highway_expressway", "urban_elevated", "ramp_connector", "tunnel", "bridge_viaduct", "rural_road"}
KW_HW_RE = re.compile(r"高速|快速路|高架|立交|国道|省道|环城|绕城|环线|外环|内环|中环|匝道|大桥")


def strip_gm(name: str) -> str:
    return name[:-3] if name.endswith("_GM") else name


def load_inputs():
    rows = []
    for src, path in INPUT_CSVS:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                cn = r["clip_name"].strip()
                rows.append((src, cn, strip_gm(cn), r["clip_path"].strip(), r["result_path"].strip()))
    return rows


def load_qwen3_tags(wanted_sts):
    tags = {}
    for tf in sorted(TAGS_DIR.glob("node*_gpu*/clip_tags.jsonl")):
        with tf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                st = r.get("scene_token")
                if st in wanted_sts and st not in tags:
                    tags[st] = {
                        "road_type": r.get("road_type") or [],
                        "road_structure": r.get("road_structure") or [],
                        "ego_maneuver": r.get("ego_maneuver") or [],
                        "special_elements": r.get("special_elements") or [],
                        "summary_zh": r.get("summary_zh") or "",
                        "open_tags": r.get("open_tags") or [],
                    }
    return tags


def load_v2_vlm(work_dir: Path):
    tags = {}
    if OLD_VLM_CACHE.is_file():
        with OLD_VLM_CACHE.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("parse_ok"):
                        tags[r["clip_name"]] = r
    vp = work_dir / "vlm_tags.jsonl"
    if vp.is_file():
        with vp.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        tags[r["clip_name"]] = r
                    except json.JSONDecodeError:
                        continue
    return tags


def load_v1_baseline(v1_dir: Path):
    base = {sc: {} for sc in SCENARIOS}
    for sc in SCENARIOS:
        p = v1_dir / f"{sc}.csv"
        if p.is_file():
            with p.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    base[sc][(r["数据来源"], r["clip_name"])] = r
    return base


def v2_is_highway_like(v2):
    if not v2 or not v2.get("parse_ok"):
        return False
    if v2.get("is_urban_main_road"):
        return False
    return bool(set(v2.get("road_type") or []) & V2_HW_TAGS)


def classify_highway_domain(frec, q3, v2):
    """Return (is_hw: bool, stratum: str) for a non-roundabout clip with pose_status == 'ok'."""
    if not frec or frec.get("pose_status") != "ok":
        return False, "skipped_or_bad_pose"
    kin = frec.get("kin") or {}
    travel_m = float(kin.get("travel_dist_m", 0.0))
    peak_spd = float(kin.get("peak_speed_mps", 0.0))
    if travel_m < 5.0 or peak_spd < 1.5:
        return False, "stationary_or_too_short"

    map_ok = frec.get("map_status") == "ok"
    mp = frec.get("map") or {}
    cw_cross = int(mp.get("cw_cross_3d", 0)) if map_ok else 0
    sl_cross = int(mp.get("sl_cross_3d", 0)) if map_ok else 0
    cw_near = int(mp.get("cw_near_3d", 0)) if map_ok else 0
    sl_near = int(mp.get("sl_near_3d", 0)) if map_ok else 0
    lane_cov = float(mp.get("lane_coverage_ratio", 0.0)) if map_ok else 1.0
    par_lanes = int(mp.get("parallel_lanes_median", 0)) if map_ok else 2
    barrier_ratio = float(mp.get("barrier_ratio", 0.0)) if map_ok else 0.0
    v2_hw = v2_is_highway_like(v2)

    # Stratum 6: Untagged (<NO_QWEN3_TAG>)
    if q3 is None:
        if map_ok and (cw_cross > 0 or sl_cross > 0):
            return False, "untagged_excl_cw_sl_3d"
        v2_rt = set((v2 or {}).get("road_type") or [])
        if v2_hw:
            if v2_rt == {"rural_road"}:
                # Filter slow narrow village paths while keeping marked/fast national highways
                if ((not map_ok) or (lane_cov >= 0.45 and par_lanes >= 2)) and (
                    peak_spd >= 10.0 or par_lanes >= 3 or barrier_ratio >= 0.2
                ):
                    return True, "S6_untagged_vlm_confirmed"
                return False, "untagged_excl_narrow_unmarked"
            if (not map_ok) or lane_cov >= 0.35 or par_lanes >= 2 or peak_spd >= 14.0:
                return True, "S6_untagged_vlm_confirmed"
            return False, "untagged_excl_narrow_unmarked"
        # Recover untagged expressway tunnels where 2B VLM mistook tunnel ceiling for under_elevated_road
        if (
            v2
            and v2.get("parse_ok")
            and not v2.get("is_urban_main_road")
            and "under_elevated_road" in v2_rt
            and map_ok
            and cw_near == 0
            and sl_near == 0
            and lane_cov >= 0.8
            and par_lanes >= 3
            and barrier_ratio >= 0.5
            and peak_spd >= 12.0
        ):
            return True, "S6_untagged_tunnel_or_expr"
        # High-speed access-controlled fallback when 2B VLM missed an obvious elevated/highway clip
        if (
            peak_spd >= 18.0
            and map_ok
            and cw_near == 0
            and sl_near == 0
            and par_lanes >= 3
            and barrier_ratio >= 0.45
        ):
            return True, "S6_untagged_fast_access_controlled"
        return False, "untagged_excl_vlm_urban"

    rts = set(q3["road_type"])
    rs = set(q3["road_structure"])
    se = set(q3["special_elements"])
    txt = q3["summary_zh"] + " " + " ".join(q3["open_tags"])
    has_core = bool(rts & HW_CORE_RT)
    has_urban = bool(rts & URBAN_TAGS)
    has_ic = ("intersection_crossroads" in rs) or ("t_junction" in rs)
    has_vru = "dense_vru_pedestrians_cyclists" in se

    # Stratum 1: Pure Core (highway_expressway / urban_elevated / ramp_connector / bridge_viaduct / tunnel / toll_plaza)
    if has_core and not has_urban:
        # Highway/tunnel/toll ETC stop_lines with zero crosswalks are NOT urban intersections!
        is_hw_tunnel_toll = bool(rts & {"highway_expressway", "tunnel", "toll_plaza"})
        if is_hw_tunnel_toll and cw_cross == 0 and not has_ic and not has_vru and peak_spd >= 3.0:
            return True, ("S1_qwen3_core_clean" if peak_spd >= 6.0 and sl_cross == 0 else "S1_qwen3_hw_tunnel_toll_keep")
        suspicious = (peak_spd < 6.0) or (cw_cross > 0) or (sl_cross > 0) or has_ic or has_vru
        if not suspicious:
            return True, "S1_qwen3_core_clean"
        if v2_hw and not (cw_cross > 0 and sl_cross > 0):
            return True, "S1_sanity_vlm_confirmed"
        return False, "S1_sanity_rejected"

    # Stratum 2: Highway passing under overpass (highway_expressway + under_elevated_road, no urban_main_road)
    if "highway_expressway" in rts and "urban_main_road" not in rts and "urban_side_road" not in rts:
        if cw_cross == 0 and sl_cross == 0 and not has_ic and not has_vru:
            return True, "S2_hw_under_overpass"
        return False, "S2_hw_under_rejected"

    # Stratum 3: Mixed Core + Urban (e.g. elev+urban_main, under_elev+elev, tunnel+urban_main)
    if has_core and has_urban:
        if cw_cross > 0 or sl_cross > 0 or has_ic or has_vru:
            return False, "S3_mixed_excl_intersection_or_vru"
        if "under_elevated_road" in rts and "高架桥下地面道路" in q3["summary_zh"] and not any(
            k in q3["summary_zh"] for k in ("高架桥上", "高速公路", "主线", "隧道")
        ):
            if not v2_hw:
                return False, "S3_mixed_excl_under_elev_dominant"
        if map_ok and cw_near == 0 and sl_near == 0:
            return True, "S3_mixed_no_cw_sl_3d"
        if v2_hw and sl_near == 0 and peak_spd >= 15.0:
            return True, "S3_mixed_vlm_confirmed"
        return False, "S3_mixed_excl_near_cw_sl"

    # Stratum 4: rural_road (国道 / 省道 vs narrow village track)
    if "rural_road" in rts:
        if cw_cross > 0 or sl_cross > 0 or has_ic or has_vru or ("parking_internal" in rts) or ("urban_side_road" in rts):
            return False, "S4_rural_excl_urban_or_ic"
        is_marked_road = (not map_ok) or (lane_cov >= 0.45 and par_lanes >= 2)
        if v2_hw and is_marked_road:
            return True, "S4_rural_national_vlm_and_marked"
        if peak_spd >= 15.0 and map_ok and lane_cov >= 0.65 and par_lanes >= 2 and cw_near == 0 and sl_near == 0:
            return True, "S4_rural_national_fast_marked"
        return False, "S4_rural_excl_narrow_or_local"

    # Stratum 5: Hidden ground-level urban_expressway / national_highway tagged pure urban_main_road by Qwen3
    if rts == {"urban_main_road"}:
        if (
            map_ok
            and cw_cross == 0
            and sl_cross == 0
            and cw_near == 0
            and sl_near == 0
            and not has_ic
            and not has_vru
            and "roadside_parking_occlusion" not in se
            and v2_hw
            and (peak_spd >= 14.0 or barrier_ratio >= 0.45 or bool(KW_HW_RE.search(txt)))
        ):
            return True, "S5_urban_main_hidden_expressway_vlm"
        return False, "S5_urban_main_excluded"

    return False, "other_urban_excluded"


def sample_4_frames(clip_path: Path, size=(280, 140)):
    try:
        frames, _ = oss.list_camera_frames(clip_path)
    except OSError:
        return []
    if not frames:
        return []
    idxs = [int(round(x)) for x in np.linspace(0, len(frames) - 1, min(4, len(frames)))]
    out = []
    for i in idxs:
        bgr = cv2.imread(str(clip_path / oss.FRONT_VIEW / frames[i][2]))
        if bgr is not None:
            out.append(Image.fromarray(cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)))
    return out


def render_sheet(items, out_path: Path, tw=280, th=140):
    if not items:
        return
    with ThreadPoolExecutor(max_workers=10) as ex:
        all_ims = list(ex.map(lambda it: sample_4_frames(Path(it["clip_path"]), (tw, th)), items))
    canvas = Image.new("RGB", (tw * 4, (th + 24) * len(items)), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    for ri, (it, ims) in enumerate(zip(items, all_ims)):
        y0 = ri * (th + 24)
        draw.text((4, y0 + 4), it["label"][:145], fill=(255, 240, 130))
        for ci, im in enumerate(ims[:4]):
            canvas.paste(im, (ci * tw, y0 + 24))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=84)


def render_lc_sheet(items, out_path: Path, tw=260, th=130):
    if not items:
        return
    def grab(it):
        cp = Path(it["clip_path"])
        frames, _ = oss.list_camera_frames(cp)
        if not frames:
            return []
        fmap = {f[0]: idx for idx, f in enumerate(frames)}
        cf = it.get("cross_idx")
        if cf is None:
            s_i = fmap.get(it["start_frame"], 0)
            e_i = fmap.get(it["end_frame"], len(frames) - 1)
            idxs = [int(round(x)) for x in np.linspace(s_i, e_i, 5)]
        else:
            idxs = [max(0, min(len(frames) - 1, cf + d)) for d in (-30, -15, 0, 15, 30)]
        ims = []
        for idx in idxs:
            bgr = cv2.imread(str(cp / oss.FRONT_VIEW / frames[idx][2]))
            if bgr is not None:
                ims.append(Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (tw, th)), cv2.COLOR_BGR2RGB)))
        return ims

    with ThreadPoolExecutor(max_workers=10) as ex:
        all_ims = list(ex.map(grab, items))
    canvas = Image.new("RGB", (tw * 5, (th + 24) * len(items)), (22, 22, 22))
    draw = ImageDraw.Draw(canvas)
    for ri, (it, ims) in enumerate(zip(items, all_ims)):
        y0 = ri * (th + 24)
        draw.text((4, y0 + 4), it["label"][:155], fill=(255, 240, 130))
        for ci, im in enumerate(ims[:5]):
            canvas.paste(im, (ci * tw, y0 + 24))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=84)


def detect_roundabout_span_from_oss(clip_path: Path):
    """Run heading-curvature roundabout event interval detector directly on native 10Hz OSS poses."""
    ps, pose_data = oss.build_oss_poses(clip_path)
    if ps != "ok":
        return None
    fids = np.asarray(pose_data["fids"], dtype=int)
    fts_ns = pose_data["fts_ns"]
    path = np.column_stack((pose_data["ux"], pose_data["uy"]))
    time_s = (np.asarray(fts_ns, dtype=np.int64) - fts_ns[0]) / 1e9
    smoothing_seconds = oss.rb.DEFAULT_SMOOTHING_SECONDS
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
    if not np.isfinite(gradient).any():
        return int(fids[0]), int(fids[-1]), int(fts_ns[0]), int(fts_ns[-1]), "vlm_roundabout_full_10hz"
    motion = {
        "indices": np.arange(len(fids)), "time": time_s, "video_ids": fids, "timestamps": fts_ns,
        "speed": speed, "heading": heading, "gradient": gradient, "video_rate_fps": rate,
    }
    event = oss.rb.detect_roundabout_event(motion, int(fids[-1]) + 1, dict(oss.rb.EVENT_DEFAULTS, smoothing_seconds=smoothing_seconds))
    for edge in ("start", "end"):
        nearest = int(np.argmin(np.abs(fids - int(event[f"{edge}_frame"]))))
        event[f"{edge}_frame"] = int(fids[nearest])
        event[f"{edge}_timestamp_ns"] = int(fts_ns[nearest])
    return int(event["start_frame"]), int(event["end_frame"]), int(event["start_timestamp_ns"]), int(event["end_timestamp_ns"]), f"vlm_roundabout_{event['status']}"


def write_csv_atomic(path: Path, rows):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
        Path(f.name).chmod(0o644)
    # Re-read verify
    with Path(f.name).open("r", encoding="utf-8-sig", newline="") as f:
        rd = list(csv.reader(f))
        assert rd[0] == HEADER and len(rd) - 1 == len(rows)
    Path(f.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--v1-dir", type=Path, default=V1_RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=V1_RESULTS_DIR)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--rb-verified", type=Path, help="Optional roundabout_verified.json mapping clip_name -> keep/reject")
    args = parser.parse_args()
    if not (args.audit_only or args.export):
        parser.error("Specify --audit-only or --export")

    inputs = load_inputs()
    wanted_sts = {st for _, _, st, _, _ in inputs}
    print(f"Loaded {len(inputs)} input rows; loading Stage 1 features, Qwen3 tags, V2 VLM tags...", flush=True)

    feats = {}
    with (args.work_dir / "oss_features_all.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                feats[(r["source"], r["clip_name"])] = r
    print(f"Loaded {len(feats)} Stage 1 feature records.", flush=True)

    qwen3 = load_qwen3_tags(wanted_sts)
    v2_vlm = load_v2_vlm(args.work_dir)
    v1_dir = V1_BACKUP_DIR if V1_BACKUP_DIR.is_dir() else args.v1_dir
    v1_base = load_v1_baseline(v1_dir)
    print(f"Loaded {len(qwen3)} Qwen3 tags, {len(v2_vlm)} V2 VLM tags, v1 baseline from {v1_dir}", flush=True)

    rb_verified_path = args.rb_verified or (args.work_dir / "roundabout_verified.json")
    rb_verified = json.loads(rb_verified_path.read_text(encoding="utf-8")) if rb_verified_path.is_file() else {}
    print(f"Loaded {len(rb_verified)} verified roundabout decisions from {rb_verified_path.name}", flush=True)

    # 1. Gather ALL roundabout candidates (baseline v1 + OSS map geometry + Qwen3 VLM roundabout)
    rb_confirmed = {}  # (src, cn) -> (sf, ef, st_ns, et_ns, sub_type, origin)
    rb_vlm_span_todo = []
    rb_new_candidates = []
    for src, cn, st, cp, rp in inputs:
        key = (src, cn)
        frec = feats.get(key)
        q3 = qwen3.get(st)
        v2 = v2_vlm.get(cn)
        in_v1_rb = key in v1_base["roundabout"]
        oss_rb_hit = (frec.get("roundabout") or {}).get("hit") if frec else None
        q3_rb = q3 is not None and (
            ("roundabout" in q3["road_structure"]) or ("环岛" in q3["summary_zh"])
        )

        if in_v1_rb:
            # Prefer native 10Hz OSS roundabout span if available, else compute/use v1
            if oss_rb_hit is not None:
                rb_confirmed[key] = (
                    int(oss_rb_hit["start_frame"]), int(oss_rb_hit["end_frame"]),
                    int(oss_rb_hit["start_timestamp_ns"]), int(oss_rb_hit["end_timestamp_ns"]),
                    oss_rb_hit["sub_type"], "v1_baseline_oss_10hz",
                )
            elif frec and frec.get("pose_status") == "ok":
                rb_confirmed[key] = (
                    int(frec["first_frame_id"]), int(frec["last_frame_id"]),
                    int(frec["first_timestamp_ns"]), int(frec["last_timestamp_ns"]),
                    "v1_baseline_full_10hz", "v1_baseline_oss_full",
                )
            else:
                r = v1_base["roundabout"][key]
                rb_confirmed[key] = (
                    int(r["起始帧id"]), int(r["终止帧id"]),
                    int(r["起始帧时间戳"]), int(r["终止帧时间戳"]),
                    "v1_baseline_lmdb", "v1_baseline_lmdb",
                )
        elif oss_rb_hit is not None or q3_rb:
            # Exclude obvious viaducts unless manually verified
            verdict = rb_verified.get(cn)
            if verdict == "keep":
                if oss_rb_hit is not None:
                    rb_confirmed[key] = (
                        int(oss_rb_hit["start_frame"]), int(oss_rb_hit["end_frame"]),
                        int(oss_rb_hit["start_timestamp_ns"]), int(oss_rb_hit["end_timestamp_ns"]),
                        oss_rb_hit["sub_type"], "new_oss_geom_verified",
                    )
                elif frec and frec.get("pose_status") == "ok":
                    rb_vlm_span_todo.append((key, cp, frec))
            elif verdict != "reject":
                rb_new_candidates.append({
                    "source": src, "clip_name": cn, "clip_path": cp,
                    "has_geom": oss_rb_hit is not None,
                    "geom_sub": oss_rb_hit["sub_type"] if oss_rb_hit else "",
                    "has_q3_rb": q3_rb,
                    "q3_rt": q3["road_type"] if q3 else [],
                    "q3_sum": (q3["summary_zh"][:50] if q3 else ""),
                    "v2_viaduct": bool(v2.get("is_viaduct_overpass")) if v2 else None,
                })

    if rb_vlm_span_todo:
        with ThreadPoolExecutor(max_workers=10) as ex:
            spans = list(ex.map(lambda item: detect_roundabout_span_from_oss(Path(item[1])), rb_vlm_span_todo))
        for (key, _, frec), sp in zip(rb_vlm_span_todo, spans):
            if sp is not None:
                sf, ef, st_ns, et_ns, sub = sp
            else:
                sf, ef = int(frec["first_frame_id"]), int(frec["last_frame_id"])
                st_ns, et_ns = int(frec["first_timestamp_ns"]), int(frec["last_timestamp_ns"])
                sub = "vlm_roundabout_full_10hz"
            rb_confirmed[key] = (sf, ef, st_ns, et_ns, sub, "new_vlm_verified")

    print(f"Roundabouts: confirmed={len(rb_confirmed)}, unverified_new_candidates={len(rb_new_candidates)}", flush=True)

    # 2. Classify all non-roundabout clips into highway_go_straight / highway_straight_lane_change / unclassified
    stratum_counts = Counter()
    stratum_examples = defaultdict(list)
    out_rows = {sc: [] for sc in SCENARIOS}
    lc_method_counts = Counter()
    audit_records = []

    for src, cn, st, cp, rp in inputs:
        key = (src, cn)
        frec = feats.get(key)
        q3 = qwen3.get(st)
        v2 = v2_vlm.get(cn)

        if key in rb_confirmed:
            sf, ef, st_ns, et_ns, sub, orig = rb_confirmed[key]
            out_rows["roundabout"].append([cn, "roundabout", sf, ef, st_ns, et_ns, src])
            stratum_counts[f"RB:{orig}"] += 1
            audit_records.append({
                "source": src, "clip_name": cn, "label": "roundabout", "stratum": f"RB:{orig}",
                "sub_type": sub, "start_frame": sf, "end_frame": ef,
            })
            continue

        is_hw, stratum = classify_highway_domain(frec, q3, v2)
        stratum_counts[stratum] += 1
        kin = (frec or {}).get("kin") or {}
        mp = (frec or {}).get("map") or {}

        if not is_hw:
            if frec and frec.get("pose_status") == "ok":
                stratum_examples[stratum].append({
                    "source": src, "clip_name": cn, "clip_path": cp,
                    "label": f"{cn} | {stratum} | spd={kin.get('peak_speed_mps','?')} | cw3={mp.get('cw_near_3d','?')} sl3={mp.get('sl_near_3d','?')} | q3={q3['road_type'] if q3 else None}",
                })
            audit_records.append({"source": src, "clip_name": cn, "label": "unclassified", "stratum": stratum})
            continue

        # Decide highway_straight_lane_change vs highway_go_straight
        gt_lc = mp.get("gt_lane_change") if frec.get("map_status") == "ok" else None
        kin_lc = frec.get("kin_lc_fallback")
        if gt_lc is not None:
            lc = gt_lc
            lc_method = "gt_lane_crossing"
        elif (frec.get("map_status") != "ok" or mp.get("lane_coverage_ratio", 0.0) < 0.4) and kin_lc is not None:
            lc = kin_lc
            lc_method = "kinematic_fallback"
        else:
            lc = None
            lc_method = None

        if lc is not None:
            sf, ef = int(lc["start_frame"]), int(lc["end_frame"])
            st_ns, et_ns = int(lc["start_timestamp_ns"]), int(lc["end_timestamp_ns"])
            out_rows["highway_straight_lane_change"].append([cn, "highway_straight_lane_change", sf, ef, st_ns, et_ns, src])
            lc_method_counts[f"{lc_method}:{lc['sub_type']}"] += 1
            cross_idx = (lc.get("crossings") or [{}])[0].get("cross_idx")
            stratum_examples[f"LC:{stratum}"].append({
                "source": src, "clip_name": cn, "clip_path": cp,
                "start_frame": sf, "end_frame": ef, "cross_idx": cross_idx,
                "label": f"{cn} | {stratum} | {lc['sub_type']} ({lc_method}) | spd={kin.get('peak_speed_mps','?')} | f={sf}-{ef}",
            })
            audit_records.append({
                "source": src, "clip_name": cn, "label": "highway_straight_lane_change",
                "stratum": stratum, "lc_method": lc_method, "sub_type": lc["sub_type"],
                "start_frame": sf, "end_frame": ef, "peak_speed_mps": kin.get("peak_speed_mps"),
            })
        else:
            sf, ef = int(frec["first_frame_id"]), int(frec["last_frame_id"])
            st_ns, et_ns = int(frec["first_timestamp_ns"]), int(frec["last_timestamp_ns"])
            out_rows["highway_go_straight"].append([cn, "highway_go_straight", sf, ef, st_ns, et_ns, src])
            stratum_examples[stratum].append({
                "source": src, "clip_name": cn, "clip_path": cp,
                "label": f"{cn} | {stratum} | spd={kin.get('peak_speed_mps','?')} | cw3={mp.get('cw_near_3d','?')} sl3={mp.get('sl_near_3d','?')} | q3={q3['road_type'] if q3 else None}",
            })
            audit_records.append({
                "source": src, "clip_name": cn, "label": "highway_go_straight",
                "stratum": stratum, "sub_type": kin.get("road_geom_class", "straight"),
                "start_frame": sf, "end_frame": ef, "peak_speed_mps": kin.get("peak_speed_mps"),
            })

    # Print summary comparison vs v1
    print("\n=== CLASSIFICATION SUMMARY (v2 vs v1) ===")
    for sc in SCENARIOS:
        by_s = Counter(r[6] for r in out_rows[sc])
        v1_n = len(v1_base[sc])
        print(f"  {sc:30s}: v2={len(out_rows[sc]):6d} (v1={v1_n:5d}, diff={len(out_rows[sc])-v1_n:+6d}) | by_src={dict(by_s)}")
    print("\nStratum breakdown:")
    for k, v in stratum_counts.most_common():
        print(f"  {k:42s}: {v:6d}")
    print("\nLane-change method breakdown:")
    for k, v in lc_method_counts.most_common():
        print(f"  {k:45s}: {v:6d}")

    if args.audit_only:
        qa_dir = args.work_dir / "qa_sheets"
        qa_dir.mkdir(parents=True, exist_ok=True)
        # Render ALL new roundabout candidates (10 per page) for 100% visual verification!
        (qa_dir / "rb_new_candidates.json").write_text(json.dumps(rb_new_candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for p_idx in range(0, len(rb_new_candidates), 10):
            chunk = rb_new_candidates[p_idx:p_idx + 10]
            sheet_items = [
                {
                    "clip_path": c["clip_path"],
                    "label": f"#{p_idx+i} {c['clip_name']} | geom={c['geom_sub'] or 'NO'} q3_rb={c['has_q3_rb']} v2_via={c['v2_viaduct']} | rt={c['q3_rt']}",
                }
                for i, c in enumerate(chunk)
            ]
            render_sheet(sheet_items, qa_dir / f"rb_new_page_{p_idx//10 + 1:02d}.jpg")

        rng = random.Random(20261215)
        for sname in [
            "S1_qwen3_core_clean", "S1_qwen3_hw_tunnel_toll_keep", "S1_sanity_vlm_confirmed", "S1_sanity_rejected",
            "S2_hw_under_overpass", "S3_mixed_no_cw_sl_3d", "S3_mixed_vlm_confirmed", "S3_mixed_excl_near_cw_sl",
            "S4_rural_national_vlm_and_marked", "S4_rural_national_fast_marked", "S4_rural_excl_narrow_or_local",
            "S5_urban_main_hidden_expressway_vlm", "S6_untagged_vlm_confirmed", "S6_untagged_tunnel_or_expr",
            "S6_untagged_fast_access_controlled", "untagged_excl_vlm_urban",
        ]:
            pool = stratum_examples.get(sname) or []
            if pool:
                picks = rng.sample(pool, min(8, len(pool)))
                render_sheet(picks, qa_dir / f"stratum_{sname}.jpg")

        # Also render 10 random newly-detected GT lane changes!
        all_lc_ex = [x for k, v in stratum_examples.items() if k.startswith("LC:") for x in v]
        if all_lc_ex:
            render_lc_sheet(rng.sample(all_lc_ex, min(10, len(all_lc_ex))), qa_dir / "sample_gt_lane_changes.jpg")
        print(f"Saved QA audit sheets to {qa_dir}", flush=True)
        return

    # Export mode: backup v1 if not already backed up
    if args.out_dir == V1_RESULTS_DIR and V1_RESULTS_DIR.is_dir() and not V1_BACKUP_DIR.is_dir():
        shutil.copytree(V1_RESULTS_DIR, V1_BACKUP_DIR)
        print(f"Backed up v1 results to {V1_BACKUP_DIR}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_order = {s: i for i, (s, _) in enumerate(INPUT_CSVS)}
    valid_by_src = defaultdict(set)
    for src, cn, _, _, _ in inputs:
        valid_by_src[src].add(cn)

    keys_by_sc = {}
    summary = {
        "version": "v2_remine_3d_gt_and_broad_highway",
        "header": HEADER,
        "road_scope": "高速/互通立交/国道/省道/城市快速路/高架道路/隧道/跨江大桥 -> highway_go_straight 或 highway_straight_lane_change; 环岛 -> roundabout",
        "frame_id_basis": "Native 10Hz image_virtual_camera/front_wide_110 frame IDs and 19-digit nanosecond timestamps across all 3 CSVs",
        "scenarios": {},
        "stratum_breakdown": dict(stratum_counts),
        "lane_change_method_breakdown": dict(lc_method_counts),
        "v1_comparison": {},
        "qa_checks": {},
    }

    for sc in SCENARIOS:
        rows = out_rows[sc]
        rows.sort(key=lambda r: (source_order[r[6]], r[0]))
        seen = set()
        for r in rows:
            cn, lbl, sf, ef, st_ns, et_ns, src = r
            assert lbl == sc
            assert cn in valid_by_src[src], f"{cn} not in {src}"
            assert (src, cn) not in seen, f"Duplicate {(src, cn)} in {sc}"
            seen.add((src, cn))
            assert isinstance(sf, int) and isinstance(ef, int) and 0 <= sf <= ef, f"Bad frames {r}"
            assert isinstance(st_ns, int) and isinstance(et_ns, int) and 10**18 <= st_ns <= et_ns, f"Bad timestamps {r}"
        keys_by_sc[sc] = seen
        dest = args.out_dir / f"{sc}.csv"
        write_csv_atomic(dest, rows)
        by_src = Counter(r[6] for r in rows)
        summary["scenarios"][sc] = {
            "csv_path": str(dest),
            "total_rows": len(rows),
            "by_source": dict(by_src),
        }
        v1_keys = set(v1_base[sc].keys())
        summary["v1_comparison"][sc] = {
            "v1_rows": len(v1_keys),
            "v2_rows": len(seen),
            "kept_in_same_class": len(v1_keys & seen),
            "newly_added": len(seen - v1_keys),
            "removed_or_reclassified": len(v1_keys - seen),
        }
        print(f"Wrote {dest}: {len(rows)} rows | by_source={dict(by_src)}", flush=True)

    ov_st_lc = keys_by_sc["highway_go_straight"] & keys_by_sc["highway_straight_lane_change"]
    ov_st_rb = keys_by_sc["highway_go_straight"] & keys_by_sc["roundabout"]
    ov_lc_rb = keys_by_sc["highway_straight_lane_change"] & keys_by_sc["roundabout"]
    assert len(ov_st_lc) == 0 and len(ov_st_rb) == 0 and len(ov_lc_rb) == 0
    summary["qa_checks"] = {
        "overlap_straight_vs_lane_change": len(ov_st_lc),
        "overlap_straight_vs_roundabout": len(ov_st_rb),
        "overlap_lane_change_vs_roundabout": len(ov_lc_rb),
        "all_rows_verified_valid_frames_and_19digit_ns_timestamps": True,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit_path = args.work_dir / "classification_audit.jsonl"
    tmp = audit_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in audit_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(audit_path)
    print("Export complete! QA checks:", summary["qa_checks"], flush=True)


if __name__ == "__main__":
    main()
