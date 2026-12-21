#!/usr/bin/env python3
"""Stage 2 of human_label 3-CSV v2 re-mining:
Targeted GPU VLM classification (Qwen2-VL-2B-Instruct with calibrated PROMPT_V1)
for untagged clips (<NO_QWEN3_TAG>) and borderline road-type strata.

Supports two resumable modes sharing one unified JSONL cache:
  --mode pre_scan  : Run immediately on known untagged + rural_road clips (can run in parallel with Stage 1!)
  --mode post_scan : After Stage 1 finishes, run on newly identified Stage-1 borderline clips
                     (no-crosswalk fast urban_main_road, suspicious low-speed/cw Tier-A clips, mixed clips)
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue
import threading

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parents[1]
BASE_DIR = DATA_MINE.parent
INPUT_DIR = BASE_DIR / "inputs"
TAGS_DIR = DATA_MINE / "outputs" / "clip_tagger_scene_index"
OLD_VLM_CACHE = DATA_MINE / "scenario_mining" / "human_label_3csv_mining_work" / "oss_vlm_tags.jsonl"
DEFAULT_OUT_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_remine_v2"
MODEL_PATH = Path(
    "/mnt/data/resources/hf_home/hub/models--Qwen--Qwen2-VL-2B-Instruct/"
    "snapshots/895c3a49bc3fa70a340399125c650a463535e71c"
)

sys.path.insert(0, str(SCRIPT_DIR))
import scan_oss_clips as oss
from run_vlm_filter import PROMPT_V1, parse_json

INPUT_CSVS = [
    ("human_label_63k", INPUT_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", INPUT_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", INPUT_DIR / "human_label_shujutang.csv"),
]
HW_CORE_RT = {"highway_expressway", "urban_elevated", "ramp_connector", "bridge_viaduct", "tunnel", "toll_plaza"}
KW_RE = re.compile(r"高速|快速路|高架|立交|国道|省道|环城|绕城|环线|外环|内环|中环|匝道|大桥")


def strip_gm(name: str) -> str:
    return name[:-3] if name.endswith("_GM") else name


def load_inputs():
    rows = []
    for src, path in INPUT_CSVS:
        with path.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                cn = r["clip_name"].strip()
                rows.append((src, cn, strip_gm(cn), r["clip_path"].strip()))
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


def build_pre_scan_queue(inputs, qwen3):
    queue = {}
    reasons = Counter()
    for src, cn, st, cp in inputs:
        t = qwen3.get(st)
        reason = None
        if t is None:
            reason = "no_qwen3_tag"
        else:
            rts = set(t["road_type"])
            if "rural_road" in rts:
                reason = "rural_road"
        if reason:
            reasons[reason] += 1
            queue.setdefault(cn, {
                "source": src, "clip_name": cn, "scene_token": st, "clip_path": cp, "reason": reason
            })
    return queue, reasons


def load_stage1_features(out_dir: Path):
    feats = {}
    full_path = out_dir / "oss_features_all.jsonl"
    if full_path.is_file():
        with full_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    feats[(r["source"], r["clip_name"])] = r
        return feats
    cdir = out_dir / ".scan_cache"
    if cdir.is_dir():
        for p in sorted(cdir.glob("v3_*.json")):
            try:
                for r in json.loads(p.read_text(encoding="utf-8")):
                    feats[(r["source"], r["clip_name"])] = r
            except Exception:
                continue
    return feats


def build_post_scan_queue(inputs, qwen3, out_dir: Path):
    feats = load_stage1_features(out_dir)
    assert feats, f"Missing Stage 1 output or .scan_cache in {out_dir}"
    print(f"Loaded {len(feats)} Stage 1 feature records for post_scan queue.", flush=True)

    queue = {}
    reasons = Counter()
    for src, cn, st, cp in inputs:
        frec = feats.get((src, cn))
        if not frec or frec.get("pose_status") != "ok":
            continue
        kin = frec.get("kin") or {}
        mp = frec.get("map") or {}
        map_ok = frec.get("map_status") == "ok"
        peak_spd = float(kin.get("peak_speed_mps", 0.0))
        cw_cross = int(mp.get("cw_cross_3d", 0)) if map_ok else 0
        sl_cross = int(mp.get("sl_cross_3d", 0)) if map_ok else 0
        cw_near = int(mp.get("cw_near_3d", 0)) if map_ok else 0
        sl_near = int(mp.get("sl_near_3d", 0)) if map_ok else 0
        no_cw_sl_3d = map_ok and cw_cross == 0 and sl_cross == 0 and cw_near == 0 and sl_near == 0

        t = qwen3.get(st)
        reason = None
        if t is None:
            reason = "no_qwen3_tag"
        else:
            rts = set(t["road_type"])
            rs = set(t["road_structure"])
            se = set(t["special_elements"])
            txt = t["summary_zh"] + " " + " ".join(t["open_tags"])
            has_core = bool(rts & HW_CORE_RT)
            has_urban = bool(rts & {"urban_main_road", "urban_side_road", "under_elevated_road", "parking_internal"})

            if "rural_road" in rts:
                reason = "rural_road"
            elif has_core and not has_urban:
                # Tier-A sanity guard: verify only suspicious clips (slow <6m/s, 3D crosswalk/stopline, intersection, VRU)
                if (
                    peak_spd < 6.0
                    or cw_cross > 0
                    or sl_cross > 0
                    or "intersection_crossroads" in rs
                    or "t_junction" in rs
                    or "dense_vru_pedestrians_cyclists" in se
                ):
                    reason = "tierA_sanity_check"
            elif has_core and has_urban:
                # Mixed (e.g. elev+urban_main, under_elev+elev, tunnel+urban_main):
                # verify when not obviously crossing a ground intersection
                if cw_cross == 0 and sl_cross == 0 and "intersection_crossroads" not in rs:
                    reason = "mixed_core_urban"
            elif rts == {"urban_main_road"}:
                # Catch hidden ground-level urban_expressway / national_highway mislabeled by Qwen3 as urban_main_road
                if (
                    no_cw_sl_3d
                    and "intersection_crossroads" not in rs
                    and "t_junction" not in rs
                    and "dense_vru_pedestrians_cyclists" not in se
                    and (peak_spd >= 14.0 or bool(KW_RE.search(txt)))
                ):
                    reason = "urban_main_no_cw_fast_or_kw"

        if reason:
            reasons[reason] += 1
            queue.setdefault(cn, {
                "source": src, "clip_name": cn, "scene_token": st, "clip_path": cp, "reason": reason
            })
    return queue, reasons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pre_scan", "post_scan"), required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--width", type=int, default=392)
    parser.add_argument("--height", type=int, default=196)
    parser.add_argument("--decode-workers", type=int, default=12)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    vlm_out = out_dir / "vlm_tags.jsonl"

    inputs = load_inputs()
    wanted_sts = {st for _, _, st, _ in inputs}
    print(f"Loaded {len(inputs)} input rows; loading Qwen3-VL-8B tags...", flush=True)
    qwen3 = load_qwen3_tags(wanted_sts)
    print(f"Matched {len(qwen3)} Qwen3-VL-8B tags.", flush=True)

    if args.mode == "pre_scan":
        queue, reasons = build_pre_scan_queue(inputs, qwen3)
    else:
        queue, reasons = build_post_scan_queue(inputs, qwen3, out_dir)
    print(f"Mode={args.mode}: queued={len(queue)} unique clips | breakdown={dict(reasons)}", flush=True)

    # Load existing cache from both vlm_out and OLD_VLM_CACHE (same model + PROMPT_V1!)
    done = {}
    if OLD_VLM_CACHE.is_file():
        with OLD_VLM_CACHE.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if r.get("parse_ok"):
                        done[r["clip_name"]] = r
    reused_old = sum(1 for cn in queue if cn in done)
    if vlm_out.is_file():
        with vlm_out.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        r = json.loads(line)
                        done[r["clip_name"]] = r
                    except json.JSONDecodeError:
                        continue
    todo = [v for cn, v in sorted(queue.items()) if cn not in done]
    print(f"Cache: {len(queue) - len(todo)} done (incl. {reused_old} from legacy cache), {len(todo)} pending.", flush=True)

    if not todo:
        print("Nothing to infer!", flush=True)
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
    print(f"Loaded Qwen2-VL-2B on CUDA in {time.perf_counter()-t0:.1f}s", flush=True)

    msg_tpl = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT_V1}]}]
    chat_txt = processor.apply_chat_template(msg_tpl, tokenize=False, add_generation_prompt=True)

    bs = args.batch_size
    processed = 0
    t_inf = time.perf_counter()
    size = (args.width, args.height)

    # Async prefetch queue overlaps OSS JPEG reads with GPU inference
    q = Queue(maxsize=3)
    def producer():
        with ThreadPoolExecutor(max_workers=args.decode_workers) as pool:
            for i in range(0, len(todo), bs):
                b_items = todo[i:i + bs]
                b_imgs = list(pool.map(lambda it: sample_frames(Path(it["clip_path"]), args.frames, size), b_items))
                q.put((b_items, b_imgs))
        q.put(None)

    prod_t = threading.Thread(target=producer, daemon=True)
    prod_t.start()

    with vlm_out.open("a", encoding="utf-8") as out_f:
        batch_num = 0
        while True:
            item_pair = q.get()
            if item_pair is None:
                break
            b_items, b_imgs = item_pair
            batch_num += 1
            valid_idx = [j for j, ims in enumerate(b_imgs) if len(ims) >= 2]
            parsed_batch = [None] * len(b_items)
            raw_batch = [""] * len(b_items)
            if valid_idx:
                videos = [b_imgs[j] for j in valid_idx]
                inputs_t = processor(
                    text=[chat_txt] * len(videos),
                    videos=videos,
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                with torch.inference_mode():
                    gen = model.generate(**inputs_t, max_new_tokens=64, do_sample=False)
                outs = processor.batch_decode(gen[:, inputs_t.input_ids.shape[1]:], skip_special_tokens=True)
                for j, raw_out in zip(valid_idx, outs):
                    raw_batch[j] = raw_out
                    parsed_batch[j] = parse_json(raw_out)
            for item, raw_out, parsed in zip(b_items, raw_batch, parsed_batch):
                parsed = parsed or {}
                rt = parsed.get("road_type") or []
                if isinstance(rt, str):
                    rt = [rt]
                is_urban = bool(parsed.get("is_urban_main_road", False)) or ("urban_main_road" in rt)
                is_viaduct = bool(parsed.get("is_viaduct_overpass", False))
                rec = {
                    "clip_name": item["clip_name"],
                    "scene_token": item["scene_token"],
                    "source": item["source"],
                    "reason": item["reason"],
                    "road_type": rt,
                    "is_urban_main_road": is_urban,
                    "is_viaduct_overpass": is_viaduct,
                    "parse_ok": bool(parsed),
                    "raw_output": raw_out,
                    "tag_origin": "qwen2_vl_2b_v1_remine",
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out_f.flush()
            processed += len(b_items)
            if batch_num == 1 or batch_num % 4 == 0 or processed == len(todo):
                el = time.perf_counter() - t_inf
                rate = processed / max(el, 0.1)
                eta = (len(todo) - processed) / max(rate, 0.1)
                print(
                    f"  VLM progress: {processed}/{len(todo)} ({processed*100/len(todo):.1f}%) | "
                    f"{rate:.2f} clips/s | ETA {eta/60:.1f}m",
                    flush=True,
                )
    prod_t.join()

    print(f"VLM mode={args.mode} complete in {(time.perf_counter()-t_inf)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
