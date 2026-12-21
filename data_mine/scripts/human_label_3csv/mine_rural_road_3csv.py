#!/usr/bin/env python3
"""Standalone 乡道 (rural_road) mining pipeline across the 3 human_label CSVs:
  - inputs/human_label_63k.csv
  - inputs/human_label_ruqi.csv
  - inputs/human_label_shujutang.csv

Reuses existing Stage-1 OSS features (data_mine/scenario_mining/human_label_3csv_remine_v2/oss_features_all.jsonl),
full Qwen3-VL-8B tags (data_mine/outputs/clip_tagger_scene_index), and existing v2 scenario outputs to guarantee
strict disjointness from highway_go_straight / highway_straight_lane_change / roundabout.

Stages (resumable, idempotent):
  --stage scan_extra : Fill full 10Hz OSS + 3D lb_all.json features for candidates skipped by v2 prefilter
  --stage vlm        : Run calibrated dual-prompt GPU Qwen2-VL-2B-Instruct (PROMPT_D + selective PROMPT_E)
  --stage audit      : Compute dry-run stratum stats & render visual QA contact sheets for every stratum
  --stage export     : Export results/human_label_3csv_mining/rural_road.csv, update summary.json, audit JSONL
  --stage qa_html    : Build interactive HTML QA review page (results/human_label_3csv_mining/qa_review_rural/overview.html)
  --stage all        : Run scan_extra -> vlm -> export -> qa_html
"""
import argparse
import csv
import html
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parents[1]
BASE_DIR = DATA_MINE.parent
INPUT_DIR = BASE_DIR / "inputs"
TAGS_DIR = DATA_MINE / "outputs" / "clip_tagger_scene_index"
V2_WORK_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_remine_v2"
DEFAULT_WORK_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_rural_road"
DEFAULT_RESULTS_DIR = BASE_DIR / "results" / "human_label_3csv_mining"
MODEL_PATH = Path(
    "/mnt/data/resources/hf_home/hub/models--Qwen--Qwen2-VL-2B-Instruct/"
    "snapshots/895c3a49bc3fa70a340399125c650a463535e71c"
)

sys.path.insert(0, str(SCRIPT_DIR))
import scan_oss_clips as oss
import remine_v2_scan_oss as v2scan

INPUT_CSVS = [
    ("human_label_63k", INPUT_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", INPUT_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", INPUT_DIR / "human_label_shujutang.csv"),
]
EXISTING_SCENARIOS = ("highway_go_straight", "highway_straight_lane_change", "roundabout")
HEADER = ["clip_name", "标签", "起始帧id", "终止帧id", "起始帧时间戳", "终止帧时间戳", "数据来源"]

RURAL_KW_RE = re.compile(
    r"乡村|乡道|村道|农村|郊区|山路|盘山|田间|农田|土路|泥路|机耕|村庄|民房|"
    r"竹林|林区|荒野|田野|山林|山坡|果园|菜地|鱼塘|堤坝|水库|乡间"
)
NEG_URBAN_SHOP_KW_RE = re.compile(r"商业街|步行街|写字楼|高层住宅|商场|十字路口|工业园|物流园|厂区|停车场|收费站")
NEG_CONST_PARK_KW_RE = re.compile(r"施工|围挡|园区|小区|校园|公园|工地|写字楼|住宅区")

# Calibrated Primary Prompt D (52-clip hard benchmark: 100.0% precision, 0/25 FP, 74.1% recall, 100% JSON parse)
PROMPT_RURAL_D = """请仔细观察这组按时间顺序抽样的车载前视广角行车画面，判断自车行驶的道路类型。
请严格从以下5个类别中仅选择最符合画面的1个代码：
- urban_main_road: 城市地面主干道/多车道宽阔公路（双向4车道及以上、或有斑马线/红绿灯/大型指路牌/绿化带/城市建筑）
- urban_side_road: 城市支路/城区街道/城中村商铺街巷（两侧有沿街商铺招牌、高层住宅楼、路边密集停车或人行道）
- highway_elevated: 高速公路/高架桥/城市快速路/跨线大桥/隧道/匝道（全封闭护栏、多车道桥面或高速标牌）
- industrial_parking: 工业园/物流园/厂区/写字楼园区/停车场内部道路（大面积厂房、仓库、办公楼、集装箱货车或停车位）
- rural_road: 乡道/村道/田间路/山路（农村、田野、林区、山间或村庄之间的1~2车道窄路或无标线水泥/土路，两侧主要是农田、树木、山坡、水渠或稀疏低矮农房）

请仅输出一行严格合法的JSON，不要输出任何额外解释，格式如下：
{"road_type": "...", "is_urban_or_industrial": true或false}"""

# Calibrated Secondary Rescue Prompt E (52-clip hard benchmark: 91.3% precision, 95.5% w/ par<=3, rescues village concrete/night/dusk rural clips)
PROMPT_RURAL_E = """请观察这组车载前视广角行车画面，先用简短中文客观描述道路宽度/车道数以及道路两侧看到的物体（如农田树林、山坡、低矮农房、沿街商铺、高层建筑、厂房仓库、高速护栏等），再从下面5类中选1个最符合的道路类型代码：
- urban_main_road: 城市多车道主干道或双向4车道以上宽阔国省道
- urban_side_road: 城市支路、城区街道、城中村商铺街巷、住宅区道路
- highway_elevated: 高速公路、高架桥、快速路、隧道或大桥
- industrial_parking: 工业园、物流园、厂区、办公园区或停车场内部路
- rural_road: 农村乡道、村道、田间路或山路（1~2车道窄路或无标线乡村道路，两侧为农田/树林/山坡/低矮农房）

仅输出一行严格合法的JSON：
{"desc": "20字以内客观描述", "road_type": "..."}"""


def strip_gm(name: str) -> str:
    return name[:-3] if name.endswith("_GM") else name


def parse_json(text: str):
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


def load_inputs(custom_csvs=None):
    csv_specs = []
    if custom_csvs:
        for p_str in custom_csvs:
            p = Path(p_str).resolve()
            csv_specs.append((p.stem, p))
    else:
        csv_specs = list(INPUT_CSVS)
    rows = []
    for src, path in csv_specs:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                cn = r["clip_name"].strip()
                rows.append((src, cn, strip_gm(cn), r["clip_path"].strip(), r["result_path"].strip()))
    return rows, [s for s, _ in csv_specs]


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


def load_existing_assigned(results_dir: Path, v2_work_dir: Path):
    """Load clips already assigned to highway_go_straight / highway_straight_lane_change / roundabout,
    plus v2 stratum metadata from classification_audit.jsonl."""
    assigned = {}
    for sc in EXISTING_SCENARIOS:
        p = results_dir / f"{sc}.csv"
        if p.is_file():
            with p.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    assigned[(r["数据来源"].strip(), r["clip_name"].strip())] = sc
    v2_audit = {}
    ap = v2_work_dir / "classification_audit.jsonl"
    if ap.is_file():
        with ap.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    v2_audit[(r["source"], r["clip_name"])] = r
    return assigned, v2_audit


def load_merged_oss_features(v2_work_dir: Path, work_dir: Path):
    feats = {}
    base_p = v2_work_dir / "oss_features_all.jsonl"
    if base_p.is_file():
        with base_p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    feats[(r["source"], r["clip_name"])] = r
    extra_p = work_dir / "extra_oss_features.jsonl"
    if extra_p.is_file():
        with extra_p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        feats[(r["source"], r["clip_name"])] = r
                    except json.JSONDecodeError:
                        continue
    return feats


def load_rural_vlm(work_dir: Path):
    tags = {}
    vp = work_dir / "rural_vlm_tags.jsonl"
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


def select_rural_candidates(inputs, qwen3, feats, assigned, v2_audit):
    """Select comprehensive recall-first rural road candidate pool from unclassified clips."""
    candidates = []
    pool_counts = Counter()
    for src, cn, st, cp, rp in inputs:
        key = (src, cn)
        if key in assigned:
            continue
        frec = feats.get(key) or {}
        q3 = qwen3.get(st)
        va = v2_audit.get(key) or {}
        v2_strat = va.get("stratum", "")
        mp = frec.get("map") or {}
        lbf = frec.get("lb_prefilter") or {}
        cw_n = int(mp.get("cw_near_3d", 0))
        sl_n = int(mp.get("sl_near_3d", 0))
        par = int(mp.get("parallel_lanes_median", 0))
        cw_raw = lbf.get("cw_raw", mp.get("cw_raw", 99)) if (lbf or mp) else 99
        sl_raw = lbf.get("sl_raw", mp.get("sl_raw", 99)) if (lbf or mp) else 99
        lane_raw = lbf.get("lane_raw", mp.get("lane_raw", 99)) if (lbf or mp) else 99

        pool = None
        if q3 is None:
            if v2_strat == "untagged_excl_narrow_unmarked":
                pool = "D1_untagged_narrow_unmarked"
            elif v2_strat == "untagged_excl_vlm_urban" and cw_n == 0 and sl_n == 0 and par <= 2:
                pool = "D2_untagged_nocw_par2"
            elif v2_strat == "untagged_excl_vlm_urban":
                pool = "D3_untagged_other_urban"
            elif v2_strat == "untagged_excl_cw_sl_3d" and par <= 2:
                pool = "D4_untagged_cwsl_par2"
            elif not v2_strat:
                # For custom new CSVs without v2_audit, include all untagged clips
                pool = "D0_untagged_custom"
        else:
            rts = set(q3["road_type"])
            rs = set(q3["road_structure"])
            txt = q3["summary_zh"] + " " + " ".join(q3["open_tags"])
            has_kw = bool(RURAL_KW_RE.search(txt))
            if "rural_road" in rts:
                if v2_strat == "S4_rural_excl_narrow_or_local":
                    pool = "A1_q3_rural_narrow_local"
                else:
                    pool = "A2_q3_rural_urban_or_ic"
            elif "urban_side_road" in rts:
                if has_kw:
                    pool = "C1_side_rural_kw"
                elif "narrow_road" in rs:
                    pool = "C3_side_narrow"
                elif cw_raw == 0 and sl_raw == 0 and lane_raw <= 4:
                    pool = "E1_side_unmarked_lowlane"
            elif has_kw:
                pool = "B1_other_rural_kw"
            elif "urban_main_road" in rts and (
                "narrow_road" in rs or (cw_raw == 0 and sl_raw == 0 and lane_raw <= 4)
            ):
                pool = "B2_urban_main_narrow_unmarked"

        if pool:
            pool_counts[pool] += 1
            candidates.append({
                "source": src,
                "clip_name": cn,
                "scene_token": st,
                "clip_path": cp,
                "result_path": rp,
                "cand_pool": pool,
            })
    return candidates, pool_counts


def run_scan_extra(candidates, feats, work_dir: Path, workers=10, io_threads=4):
    """Fill full 10Hz OSS + 3D lb_all.json features for candidates lacking full poses."""
    todo = []
    for c in candidates:
        key = (c["source"], c["clip_name"])
        frec = feats.get(key)
        if not frec or frec.get("pose_status") != "ok":
            todo.append((c["source"], c["clip_name"], c["clip_path"], c["result_path"], "full"))
    print(f"[scan_extra] {len(todo)}/{len(candidates)} candidates need full 10Hz OSS + 3D lb_all.json scan.", flush=True)
    if not todo:
        return

    extra_p = work_dir / "extra_oss_features.jsonl"
    t0 = time.perf_counter()
    chunks = [todo[i:i + 40] for i in range(0, len(todo), 40)]
    done_cnt = 0
    status_cnt = Counter()
    with extra_p.open("a", encoding="utf-8") as out_f:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(v2scan.process_chunk, idx, ch, io_threads) for idx, ch in enumerate(chunks)]
            for fut in as_completed(futs):
                _, res_list = fut.result()
                for r in res_list:
                    out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    status_cnt[r.get("pose_status", "?")] += 1
                    feats[(r["source"], r["clip_name"])] = r
                out_f.flush()
                done_cnt += len(res_list)
                if done_cnt % 200 < 40 or done_cnt == len(todo):
                    dt = time.perf_counter() - t0
                    print(
                        f"  scan_extra: {done_cnt}/{len(todo)} ({done_cnt/max(dt,0.1):.1f} clips/s) | {dict(status_cnt)}",
                        flush=True,
                    )
    print(f"[scan_extra] Complete in {time.perf_counter()-t0:.1f}s | {dict(status_cnt)}", flush=True)


def sample_frames(clip_path: Path, num_frames: int = 6, size=(392, 196)):
    try:
        frames, _ = oss.list_camera_frames(clip_path)
    except OSError:
        return []
    if not frames:
        return []
    idxs = sorted({int(round(x)) for x in np.linspace(0, len(frames) - 1, min(num_frames, len(frames)))})
    imgs = []
    for i in idxs:
        try:
            bgr = cv2.imread(str(clip_path / oss.FRONT_VIEW / frames[i][2]))
        except OSError:
            bgr = None
        if bgr is not None:
            rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            imgs.append(Image.fromarray(rgb))
    return imgs


def run_vlm_stage(candidates, feats, work_dir: Path, batch_size=24, num_frames=6, width=392, height=196, decode_workers=12):
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    vlm_out = work_dir / "rural_vlm_tags.jsonl"
    done = load_rural_vlm(work_dir)

    # Deduplicate by clip_name and skip non-moving or obviously wide 4+ lane urban intersections
    unique_todo = []
    seen = set()
    skipped_stationary = 0
    skipped_wide_urban = 0
    for c in candidates:
        cn = c["clip_name"]
        if cn in seen or cn in done:
            continue
        seen.add(cn)
        frec = feats.get((c["source"], cn)) or {}
        if frec.get("pose_status") != "ok":
            skipped_stationary += 1
            continue
        kin = frec.get("kin") or {}
        if float(kin.get("travel_dist_m", 0.0)) < 5.0 or float(kin.get("peak_speed_mps", 0.0)) < 1.5:
            skipped_stationary += 1
            continue
        mp = frec.get("map") or {}
        map_ok = frec.get("map_status") == "ok"
        par = int(mp.get("parallel_lanes_median", 0)) if map_ok else 0
        cw_n = int(mp.get("cw_near_3d", 0)) if map_ok else 0
        sl_n = int(mp.get("sl_near_3d", 0)) if map_ok else 0
        # For non-Qwen3-rural, non-untagged clips, skip obviously wide >=4 lane roads with 3D crosswalk/stopline
        if c["cand_pool"].startswith(("C", "E", "B")) and map_ok and par >= 4 and (cw_n > 0 or sl_n > 0):
            skipped_wide_urban += 1
            continue
        unique_todo.append({
            **c,
            "map_ok": map_ok,
            "par_lanes": par,
            "cw_cross_3d": int(mp.get("cw_cross_3d", 0)) if map_ok else 0,
            "sl_cross_3d": int(mp.get("sl_cross_3d", 0)) if map_ok else 0,
        })

    print(
        f"[vlm] Done cache={len(done)} | Todo={len(unique_todo)} "
        f"(skipped stationary/bad_pose={skipped_stationary}, wide_urban_4lane={skipped_wide_urban})",
        flush=True,
    )
    if not unique_todo:
        return

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_PATH, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).eval().to("cuda")
    for k in ("temperature", "top_p", "top_k"):
        if hasattr(model.generation_config, k):
            setattr(model.generation_config, k, None)
    print(f"[vlm] Loaded Qwen2-VL-2B on CUDA in {time.perf_counter()-t0:.1f}s", flush=True)

    chat_d = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT_RURAL_D}]}],
        tokenize=False, add_generation_prompt=True,
    )
    chat_e = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT_RURAL_E}]}],
        tokenize=False, add_generation_prompt=True,
    )

    size = (width, height)
    q = Queue(maxsize=3)

    def producer():
        with ThreadPoolExecutor(max_workers=decode_workers) as pool:
            for i in range(0, len(unique_todo), batch_size):
                b_items = unique_todo[i:i + batch_size]
                b_imgs = list(pool.map(lambda it: sample_frames(Path(it["clip_path"]), num_frames, size), b_items))
                q.put((b_items, b_imgs))
        q.put(None)

    prod_t = threading.Thread(target=producer, daemon=True)
    prod_t.start()

    processed = 0
    rescue_ran = 0
    rural_d_hits = 0
    rural_e_hits = 0
    t_inf = time.perf_counter()

    with vlm_out.open("a", encoding="utf-8") as out_f:
        batch_num = 0
        while True:
            pair = q.get()
            if pair is None:
                break
            b_items, b_imgs = pair
            batch_num += 1
            valid_idx = [j for j, ims in enumerate(b_imgs) if len(ims) >= 2]
            raw_d = [""] * len(b_items)
            obj_d = [{} for _ in b_items]
            raw_e = [""] * len(b_items)
            obj_e = [{} for _ in b_items]

            if valid_idx:
                vids_d = [b_imgs[j] for j in valid_idx]
                inp_d = processor(text=[chat_d] * len(vids_d), videos=vids_d, padding=True, return_tensors="pt").to("cuda")
                with torch.inference_mode():
                    gen_d = model.generate(**inp_d, max_new_tokens=48, do_sample=False)
                outs_d = processor.batch_decode(gen_d[:, inp_d.input_ids.shape[1]:], skip_special_tokens=True)
                del inp_d, gen_d

                rescue_idx = []
                for j, raw in zip(valid_idx, outs_d):
                    raw_d[j] = raw
                    o = parse_json(raw)
                    obj_d[j] = o
                    rt_d = o.get("road_type", "")
                    if rt_d == "rural_road":
                        rural_d_hits += 1
                    elif rt_d in ("urban_side_road", "urban_main_road", ""):
                        it = b_items[j]
                        # Selective PROMPT_E rescue for narrow/plausible non-crosswalk clips
                        if ((not it["map_ok"]) or it["par_lanes"] <= 3) and it["cw_cross_3d"] == 0:
                            rescue_idx.append(j)

                if rescue_idx:
                    rescue_ran += len(rescue_idx)
                    vids_e = [b_imgs[j] for j in rescue_idx]
                    inp_e = processor(text=[chat_e] * len(vids_e), videos=vids_e, padding=True, return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        gen_e = model.generate(**inp_e, max_new_tokens=72, do_sample=False)
                    outs_e = processor.batch_decode(gen_e[:, inp_e.input_ids.shape[1]:], skip_special_tokens=True)
                    del inp_e, gen_e
                    for j, raw in zip(rescue_idx, outs_e):
                        raw_e[j] = raw
                        o = parse_json(raw)
                        obj_e[j] = o
                        if o.get("road_type") == "rural_road":
                            rural_e_hits += 1

            for item, rd, od, re_raw, oe in zip(b_items, raw_d, obj_d, raw_e, obj_e):
                rec = {
                    "clip_name": item["clip_name"],
                    "scene_token": item["scene_token"],
                    "source": item["source"],
                    "cand_pool": item["cand_pool"],
                    "vlm_d_road_type": od.get("road_type", ""),
                    "vlm_d_urban_or_ind": bool(od.get("is_urban_or_industrial", False)),
                    "vlm_d_parse_ok": bool(od),
                    "vlm_d_raw": rd,
                    "vlm_e_ran": bool(re_raw),
                    "vlm_e_road_type": oe.get("road_type", ""),
                    "vlm_e_desc": oe.get("desc", ""),
                    "vlm_e_parse_ok": bool(oe),
                    "vlm_e_raw": re_raw,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            processed += len(b_items)
            if batch_num == 1 or batch_num % 4 == 0 or processed == len(unique_todo):
                el = time.perf_counter() - t_inf
                rate = processed / max(el, 0.1)
                eta = (len(unique_todo) - processed) / max(rate, 0.1)
                print(
                    f"  [vlm] {processed}/{len(unique_todo)} ({processed*100/len(unique_todo):.1f}%) | "
                    f"{rate:.2f} clips/s | ETA {eta/60:.1f}m | D_rural={rural_d_hits} E_ran={rescue_ran} E_rural={rural_e_hits}",
                    flush=True,
                )
    prod_t.join()
    print(f"[vlm] Complete in {(time.perf_counter()-t_inf)/60:.1f}m! D_rural={rural_d_hits}, E_rural={rural_e_hits}", flush=True)


def classify_rural_road(frec, q3, rvlm, cand_pool):
    """Multi-signal rural road (乡道/村道/山路/田间路) fusion classifier.
    Returns (is_rural: bool, stratum: str).
    """
    if not frec or frec.get("pose_status") != "ok":
        return False, "excl_bad_pose"
    kin = frec.get("kin") or {}
    travel_m = float(kin.get("travel_dist_m", 0.0))
    peak_spd = float(kin.get("peak_speed_mps", 0.0))
    if travel_m < 5.0 or peak_spd < 1.5:
        return False, "excl_stationary_or_short"

    map_ok = frec.get("map_status") == "ok"
    mp = frec.get("map") or {}
    par = int(mp.get("parallel_lanes_median", 0)) if map_ok else 0
    cw_cross = int(mp.get("cw_cross_3d", 0)) if map_ok else 0
    sl_cross = int(mp.get("sl_cross_3d", 0)) if map_ok else 0
    cw_near = int(mp.get("cw_near_3d", 0)) if map_ok else 0
    sl_near = int(mp.get("sl_near_3d", 0)) if map_ok else 0

    # Hard geometric & speed guards separating 乡道 (1-2 lane country/village roads) from wide arterials / urban crossroads
    # Note: 2-lane rural roads with road edges + double-yellow centerline can have par==4 in lb_all.json,
    # so hard-exclude par>=5 (true >=4-lane wide roads), and only allow par==4 when VLM_D confirms rural_road.
    if map_ok and par >= 5:
        return False, "excl_wide_par5plus"
    if map_ok and peak_spd >= 19.0 and par >= 3:
        return False, "excl_fast_arterial"
    if map_ok and (cw_cross >= 2 or (cw_near >= 2 and sl_near >= 2)):
        return False, "excl_urban_crosswalk_cluster"

    rt_d = (rvlm or {}).get("vlm_d_road_type", "")
    rt_e = (rvlm or {}).get("vlm_e_road_type", "")
    d_ok = bool((rvlm or {}).get("vlm_d_parse_ok"))
    e_ok = bool((rvlm or {}).get("vlm_e_parse_ok"))
    d_rural = d_ok and (rt_d == "rural_road")
    e_rural = e_ok and (rt_e == "rural_road")

    if map_ok and par == 4:
        # Visually verified 8/8 (100%) pure 2-lane rural roads when VLM_D confirms rural_road at non-highway speed
        if d_rural and peak_spd < 18.0 and cw_cross <= 1:
            if cand_pool.startswith(("A", "D", "C1")):
                return True, "R8_par4_2lane_vlmD_confirmed"
        return False, "excl_wide_par4_unconfirmed"

    # Pool A: Qwen3-VL-8B tagged rural_road (not routed to highway/national road)
    if cand_pool in ("A1_q3_rural_narrow_local", "A2_q3_rural_urban_or_ic"):
        rts = set((q3 or {}).get("road_type") or [])
        txt_a = ((q3 or {}).get("summary_zh") or "") + " " + " ".join((q3 or {}).get("open_tags") or [])
        if "parking_internal" in rts or "toll_plaza" in rts or "收费站" in txt_a:
            return False, "excl_q3_rural_parking_or_toll"
        if d_rural:
            return True, "R1a_q3_rural_vlmD"
        if e_rural and cw_cross == 0:
            return True, "R1b_q3_rural_vlmE"
        # Visually verified ~95%+ pure 2-lane rural/village roads where Qwen3-VL-8B tagged rural_road
        # (without highway/toll/ramp/elevated/urban_main tags) and 3D GT confirms par<=3 with <=1 crosswalk
        non_rural_rts = {"urban_main_road", "highway_expressway", "urban_elevated", "ramp_connector", "tunnel", "toll_plaza", "parking_internal"}
        if (
            rts.isdisjoint(non_rural_rts)
            and ((not map_ok) or (par <= 3 and cw_cross <= 1))
            and peak_spd < 18.5
            and rt_d != "industrial_parking"
        ):
            return True, "R2_q3_rural_narrow_q3_keep"
        return False, f"excl_q3_rural_vlm_{rt_d or 'none'}"

    # Pool D: Untagged (<NO_QWEN3_TAG>) clips
    if cand_pool.startswith("D"):
        if d_rural:
            if map_ok and par == 3 and (cw_near > 0 or sl_near > 0):
                return False, "excl_untagged_par3_cwsl"
            return True, "R3_untagged_vlmD"
        if e_rural and cw_near == 0 and ((not map_ok) or par <= 2):
            return True, "R4_untagged_vlmE"
        # Visually verified ~88% pure rural/village concrete lanes: D1/D2 completely unmarked (par==0, cw==0, sl==0)
        if (
            cand_pool in ("D1_untagged_narrow_unmarked", "D2_untagged_nocw_par2")
            and map_ok
            and par == 0
            and cw_near == 0
            and sl_near == 0
            and rt_d == "urban_side_road"
        ):
            return True, "R5_untagged_par0_unmarked_village"
        return False, f"excl_untagged_vlm_{rt_d or 'none'}"

    # Pool C / E / B: Qwen3 urban_side_road or other with rural keywords / narrow / unmarked
    txt = ((q3 or {}).get("summary_zh") or "") + " " + " ".join((q3 or {}).get("open_tags") or [])
    se = set((q3 or {}).get("special_elements") or [])
    has_neg_kw = bool(NEG_URBAN_SHOP_KW_RE.search(txt))
    if d_rural:
        if cw_cross > 0 or sl_cross >= 2:
            return False, "excl_side_vlmD_crosswalk"
        if has_neg_kw and map_ok and par >= 2:
            return False, "excl_side_vlmD_neg_kw"
        if cand_pool == "E1_side_unmarked_lowlane":
            if ("construction_zone" in se) or bool(NEG_CONST_PARK_KW_RE.search(txt)):
                return False, "excl_E1_const_or_urban_park"
        return True, f"R6_{cand_pool[:2]}_vlmD"
    if cand_pool == "C1_side_rural_kw" and e_rural and not has_neg_kw and cw_near == 0 and ((not map_ok) or par <= 2):
        return True, "R7_side_kw_vlmE"
    return False, f"excl_side_vlm_{rt_d or 'none'}"


def render_contact_sheet(items, out_path: Path, thumb_w=320, thumb_h=160):
    if not items:
        return
    canvas_w = thumb_w * 4
    canvas_h = (thumb_h + 24) * len(items)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    def fetch(it):
        return sample_frames(Path(it["clip_path"]), num_frames=4, size=(thumb_w, thumb_h))

    with ThreadPoolExecutor(max_workers=8) as ex:
        all_imgs = list(ex.map(fetch, items))
    for i, (it, imgs) in enumerate(zip(items, all_imgs)):
        y0 = i * (thumb_h + 24)
        draw.text((6, y0 + 4), it["label"][:155], fill=(255, 240, 120))
        for j, im in enumerate(imgs[:4]):
            canvas.paste(im, (j * thumb_w, y0 + 22))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)


def write_csv_atomic(dest: Path, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rows)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def encode_preview_mp4(item, media_dir: Path):
    cn = item["clip_name"]
    cp = Path(item["clip_path"])
    mp4_path = media_dir / f"{cn}.mp4"
    jpg_path = media_dir / f"{cn}.jpg"
    if mp4_path.is_file() and jpg_path.is_file():
        return True
    try:
        frames, _ = oss.list_camera_frames(cp)
    except OSError:
        return False
    if not frames:
        return False
    step = max(1, len(frames) // 90)
    picked = frames[::step]
    mid = picked[len(picked) // 2]
    bgr0 = cv2.imread(str(cp / oss.FRONT_VIEW / mid[2]))
    if bgr0 is None:
        return False
    h, w = 240, 480
    cv2.imwrite(str(jpg_path), cv2.resize(bgr0, (w, h), interpolation=cv2.INTER_AREA), [int(cv2.IMWRITE_JPEG_QUALITY), 80])

    container = av.open(str(mp4_path), mode="w", options={"movflags": "+faststart"})
    try:
        stream = container.add_stream("libx264", rate=6)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "28"}
        for f in picked:
            img = cv2.imread(str(cp / oss.FRONT_VIEW / f[2]))
            if img is None:
                continue
            resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            color = (70, 200, 90) if item["group"].startswith("RURAL") else (90, 120, 220)
            cv2.rectangle(resized, (0, 0), (w, 6), color, -1)
            frame = av.VideoFrame.from_ndarray(resized, format="bgr24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    return mp4_path.is_file() and mp4_path.stat().st_size > 1000


def build_qa_html(kept_rows, rejected_pool, out_dir: Path, seed=20261215):
    rng = random.Random(seed)
    samples = []
    # Sample across all 3 sources and strata
    by_src = defaultdict(list)
    for it in kept_rows:
        by_src[it["source"]].append(it)
    for src, quota in [("human_label_63k", 30), ("human_label_ruqi", 30), ("human_label_shujutang", 20)]:
        pool = by_src.get(src, [])
        for x in rng.sample(pool, min(quota, len(pool))):
            samples.append({**x, "group": f"RURAL_{src.replace('human_label_', '')}"})
    # Also sample 20 borderline rejected candidates to check recall
    for x in rng.sample(rejected_pool, min(20, len(rejected_pool))):
        samples.append({**x, "group": "REJECTED_BORDERLINE"})

    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    print(f"[qa_html] Encoding {len(samples)} preview MP4s into {media_dir}...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        oks = list(ex.map(lambda it: encode_preview_mp4(it, media_dir), samples))
    kept = [it for it, ok in zip(samples, oks) if ok]
    for it in kept:
        it["media"] = f"media/{it['clip_name']}.mp4"
        it["poster"] = f"media/{it['clip_name']}.jpg"

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三份人工标注清单 · 乡道 (rural_road) 筛选抽检总览</title>
<style>
body{{margin:0;background:#f4f6f5;color:#1a2925;font:14px/1.5 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}}
header{{background:#fff;border-top:4px solid #2b6cb0;border-bottom:1px solid #dce5e1;padding:18px 28px}}
h1{{margin:0;font-size:22px}} .sub{{color:#52645e;margin-top:4px;font-size:13px}}
.wrap{{max-width:1400px;margin:18px auto;padding:0 24px;display:grid;grid-template-columns:360px 1fr;gap:18px}}
.panel{{background:#fff;border:1px solid #dce5e1;border-radius:10px;overflow:hidden}}
.filters{{padding:12px;border-bottom:1px solid #dce5e1;display:grid;gap:8px}}
select,input{{width:100%;padding:6px 8px;border:1px solid #b8c9c1;border-radius:6px;box-sizing:border-box}}
ol{{list-style:none;margin:0;padding:6px;max-height:72vh;overflow:auto}}
.row{{width:100%;text-align:left;background:none;border:1px solid transparent;border-radius:7px;padding:7px 9px;cursor:pointer}}
.row:hover{{background:#f4f6f5}} .row[aria-pressed=true]{{background:#e7f1fa;border-color:#9bc0e6}}
.row strong{{display:block;font-size:12px;font-family:monospace}} .row span{{font-size:11px;color:#52645e}}
.detail{{padding:18px}} video{{width:100%;max-height:56vh;background:#111;border-radius:8px}}
.nav{{display:flex;gap:8px;margin:10px 0}} .nav button{{padding:6px 14px;border:1px solid #b8c9c1;border-radius:6px;background:#fff;cursor:pointer}}
.meta{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px}}
.meta div{{background:#f7faf8;border:1px solid #dce5e1;border-radius:6px;padding:8px;font-size:12px}}
.meta b{{display:block;color:#52645e;font-weight:500}}
</style></head><body>
<header><h1>三份人工标注清单 · 乡道 (rural_road) 筛选抽检总览</h1>
<div class="sub">共 {len(kept)} 条抽检（覆盖 63k / 如祺 / 数据堂 乡道正样本 + 边界剔除样本），绿色顶条=入选乡道，蓝紫顶条=边界剔除</div></header>
<div class="wrap">
<section class="panel"><div class="filters">
<select id="grp"><option value="">全部分组</option></select>
<input id="q" type="search" placeholder="搜索 clip_name、分层或候选池">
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
  cur=all.filter(x=>(!gv||x.group===gv)&&(!qv||(x.clip_name+' '+x.stratum+' '+x.cand_pool+' '+(x.vlm_info||'')).toLowerCase().includes(qv)));
  document.getElementById('cnt').textContent=`显示 ${{cur.length}} / ${{all.length}}`;
  list.innerHTML='';
  cur.forEach((x,i)=>{{
    const li=document.createElement('li'),b=document.createElement('button');
    b.className='row';b.setAttribute('aria-pressed',i===0);
    b.innerHTML=`<strong>${{x.clip_name}}</strong><span>${{x.group}} · ${{x.stratum}}</span>`;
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
    ['分组',x.group],['数据来源',x.source],['判定分层',x.stratum],
    ['候选池',x.cand_pool],['帧区间',x.start_frame!==null?`${{x.start_frame}} ~ ${{x.end_frame}}`:'-'],['VLM / 几何特征',x.vlm_info||'-']
  ].map(([k,val])=>`<div><b>${{k}}</b>${{val}}</div>`).join('');
}}
document.getElementById('prev').onclick=()=>{{if(idx>0)select(idx-1);}};
document.getElementById('next').onclick=()=>{{if(idx+1<cur.length)select(idx+1);}};
grp.onchange=render;q.oninput=render;render();
</script></body></html>"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "overview.html").write_text(page, encoding="utf-8")
    print(f"[qa_html] Wrote {out_dir / 'overview.html'} ({len(kept)} clips)", flush=True)


def run_pipeline(args):
    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    results_dir = args.results_dir

    inputs, source_names = load_inputs(args.input_csv)
    print(f"Loaded {len(inputs)} rows from {source_names}", flush=True)
    qwen3 = load_qwen3_tags({st for _, _, st, _, _ in inputs})
    print(f"Matched {len(qwen3)} Qwen3-VL-8B tags.", flush=True)

    assigned, v2_audit = load_existing_assigned(results_dir, args.v2_work_dir)
    print(f"Loaded {len(assigned)} existing assigned clips (highway/roundabout) to keep disjoint.", flush=True)

    feats = load_merged_oss_features(args.v2_work_dir, work_dir)
    print(f"Loaded {len(feats)} cached OSS feature records.", flush=True)

    candidates, pool_counts = select_rural_candidates(inputs, qwen3, feats, assigned, v2_audit)
    print(f"Selected {len(candidates)} rural road candidates | pools={dict(pool_counts)}", flush=True)

    if args.stage in ("scan_extra", "all"):
        run_scan_extra(candidates, feats, work_dir, workers=args.workers, io_threads=args.io_threads)

    if args.stage in ("vlm", "all"):
        run_vlm_stage(
            candidates, feats, work_dir,
            batch_size=args.batch_size, num_frames=args.frames,
            width=args.width, height=args.height, decode_workers=args.decode_workers,
        )

    if args.stage in ("audit", "export", "qa_html", "all"):
        rvlm_map = load_rural_vlm(work_dir)
        print(f"Loaded {len(rvlm_map)} rural VLM tag records.", flush=True)

        stratum_counts = Counter()
        kept_by_src = Counter()
        stratum_examples = defaultdict(list)
        rural_rows = []
        kept_meta = []
        rejected_meta = []
        audit_records = []

        for c in candidates:
            src, cn, st, cp = c["source"], c["clip_name"], c["scene_token"], c["clip_path"]
            key = (src, cn)
            frec = feats.get(key)
            q3 = qwen3.get(st)
            rvlm = rvlm_map.get(cn)
            is_rural, stratum = classify_rural_road(frec, q3, rvlm, c["cand_pool"])
            stratum_counts[stratum] += 1

            kin = (frec or {}).get("kin") or {}
            mp = (frec or {}).get("map") or {}
            spd = kin.get("peak_speed_mps", "?")
            par = mp.get("parallel_lanes_median", "?")
            cw3 = mp.get("cw_near_3d", "?")
            sl3 = mp.get("sl_near_3d", "?")
            d_rt = (rvlm or {}).get("vlm_d_road_type", "")
            e_rt = (rvlm or {}).get("vlm_e_road_type", "")
            vlm_info = f"D={d_rt} E={e_rt} | par={par} cw={cw3} sl={sl3} spd={spd}"
            lbl_str = f"{cn} | {src.replace('human_label_','')} | {stratum} | {vlm_info}"

            if is_rural:
                sf = int(frec["first_frame_id"])
                ef = int(frec["last_frame_id"])
                st_ns = int(frec["first_timestamp_ns"])
                et_ns = int(frec["last_timestamp_ns"])
                rural_rows.append([cn, "rural_road", sf, ef, st_ns, et_ns, src])
                kept_by_src[src] += 1
                kept_meta.append({
                    "source": src, "clip_name": cn, "clip_path": cp,
                    "stratum": stratum, "cand_pool": c["cand_pool"],
                    "start_frame": sf, "end_frame": ef, "vlm_info": vlm_info,
                })
                stratum_examples[stratum].append({"clip_path": cp, "label": lbl_str})
                audit_records.append({
                    "source": src, "clip_name": cn, "label": "rural_road",
                    "stratum": stratum, "cand_pool": c["cand_pool"],
                    "start_frame": sf, "end_frame": ef, "peak_speed_mps": spd,
                    "par_lanes": par, "vlm_d": d_rt, "vlm_e": e_rt,
                })
            else:
                if frec and frec.get("pose_status") == "ok":
                    stratum_examples[stratum].append({"clip_path": cp, "label": lbl_str})
                    if not stratum.startswith(("excl_stationary", "excl_bad_pose", "excl_wide_par4")):
                        rejected_meta.append({
                            "source": src, "clip_name": cn, "clip_path": cp,
                            "stratum": stratum, "cand_pool": c["cand_pool"],
                            "start_frame": None, "end_frame": None, "vlm_info": vlm_info,
                        })
                audit_records.append({
                    "source": src, "clip_name": cn, "label": "unclassified",
                    "stratum": stratum, "cand_pool": c["cand_pool"],
                    "vlm_d": d_rt, "vlm_e": e_rt,
                })

        print(f"\n=== RURAL ROAD CLASSIFICATION SUMMARY ===")
        print(f"  TOTAL rural_road: {len(rural_rows)} | by_source={dict(kept_by_src)}")
        print("\nStratum breakdown:")
        for k, v in stratum_counts.most_common():
            print(f"  {k:40s}: {v:6d}")

        if args.stage == "audit":
            qa_dir = work_dir / "qa_sheets"
            qa_dir.mkdir(parents=True, exist_ok=True)
            rng = random.Random(20261215)
            for sname, pool in sorted(stratum_examples.items()):
                if len(pool) >= 5:
                    picks = rng.sample(pool, min(8, len(pool)))
                    render_contact_sheet(picks, qa_dir / f"sheet_{sname}.jpg")
            print(f"Saved stratum QA contact sheets to {qa_dir}", flush=True)
            return

        if args.stage in ("export", "all"):
            source_order = {s: i for i, s in enumerate(source_names)}
            valid_by_src = defaultdict(set)
            for src, cn, _, _, _ in inputs:
                valid_by_src[src].add(cn)

            rural_rows.sort(key=lambda r: (source_order[r[6]], r[0]))
            seen_keys = set()
            for r in rural_rows:
                cn, lbl, sf, ef, st_ns, et_ns, src = r
                assert lbl == "rural_road"
                assert cn in valid_by_src[src], f"{cn} not in {src}"
                assert (src, cn) not in seen_keys, f"Duplicate {(src, cn)}"
                assert (src, cn) not in assigned, f"Overlap with {assigned[(src, cn)]}: {(src, cn)}"
                assert isinstance(sf, int) and isinstance(ef, int) and 0 <= sf <= ef, f"Bad frames {r}"
                assert isinstance(st_ns, int) and isinstance(et_ns, int) and 10**18 <= st_ns <= et_ns, f"Bad ts {r}"
                seen_keys.add((src, cn))

            dest = results_dir / "rural_road.csv"
            write_csv_atomic(dest, rural_rows)
            print(f"Wrote {dest}: {len(rural_rows)} rows | by_source={dict(kept_by_src)}", flush=True)

            # Update summary.json preserving existing v2 highway/roundabout keys & adding 4-way QA checks
            sum_path = results_dir / "summary.json"
            if sum_path.is_file():
                summary = json.loads(sum_path.read_text(encoding="utf-8"))
            else:
                summary = {"header": HEADER, "scenarios": {}, "qa_checks": {}}
            summary["road_scope"] = (
                "高速/互通立交/国道/省道/城市快速路/高架道路/隧道/跨江大桥 -> highway_go_straight 或 highway_straight_lane_change; "
                "环岛 -> roundabout; 乡道/村道/山路/田间路 -> rural_road"
            )
            summary.setdefault("scenarios", {})["rural_road"] = {
                "csv_path": str(dest),
                "total_rows": len(rural_rows),
                "by_source": dict(kept_by_src),
            }
            summary["rural_stratum_breakdown"] = dict(stratum_counts)
            # Check pairwise overlaps across all 4 CSVs
            existing_sets = {}
            for sc in EXISTING_SCENARIOS:
                p = results_dir / f"{sc}.csv"
                s = set()
                if p.is_file():
                    with p.open(encoding="utf-8-sig", newline="") as f:
                        for row in csv.DictReader(f):
                            s.add((row["数据来源"].strip(), row["clip_name"].strip()))
                existing_sets[sc] = s
            qa = summary.setdefault("qa_checks", {})
            qa["overlap_rural_vs_straight"] = len(seen_keys & existing_sets["highway_go_straight"])
            qa["overlap_rural_vs_lane_change"] = len(seen_keys & existing_sets["highway_straight_lane_change"])
            qa["overlap_rural_vs_roundabout"] = len(seen_keys & existing_sets["roundabout"])
            assert qa["overlap_rural_vs_straight"] == 0
            assert qa["overlap_rural_vs_lane_change"] == 0
            assert qa["overlap_rural_vs_roundabout"] == 0
            sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            audit_path = work_dir / "rural_classification_audit.jsonl"
            tmp = audit_path.with_suffix(".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for r in audit_records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            tmp.replace(audit_path)
            print("Updated summary.json & audit JSONL. QA checks:", qa, flush=True)

        if args.stage in ("qa_html", "all"):
            build_qa_html(kept_meta, rejected_meta, results_dir / "qa_review_rural")


def build_arg_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--stage",
        choices=("scan_extra", "vlm", "audit", "export", "qa_html", "all"),
        default="all",
    )
    p.add_argument("--input-csv", action="append", default=None, help="Optional custom input CSV(s); defaults to the 3 human_label CSVs.")
    p.add_argument("--v2-work-dir", type=Path, default=V2_WORK_DIR)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--io-threads", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--width", type=int, default=392)
    p.add_argument("--height", type=int, default=196)
    p.add_argument("--decode-workers", type=int, default=12)
    return p


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    run_pipeline(args)


if __name__ == "__main__":
    main()
