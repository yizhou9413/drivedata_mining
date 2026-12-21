#!/usr/bin/env python3
"""Run calibrated Qwen2-VL-2B-Instruct (V1 prompt, 86.3% acc / 92.5% specificity)
on untagged OSS highway motion hits and roundabout map-geometry hits.
Also renders a visual contact sheet for all OSS roundabout map-geometry hits for human/agent verification.
"""
import argparse
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from scan_oss_clips import FRONT_VIEW, list_camera_frames

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODEL_PATH = Path("/mnt/data/resources/hf_home/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c")
BASE = Path("/mnt/data/pre-research/users/gac_dangl/gac_zhouyi")
TAGS_DIR = BASE / "data_mine/outputs/clip_tagger_scene_index"
OUT_DIR = BASE / "data_mine/scenario_mining/human_label_3csv_mining_work"
RESULTS_DIR = BASE / "results/human_label_3csv_mining"

# Exact calibrated V1 prompt (86.3% acc, 92.5% specificity against Qwen3-VL-8B)
PROMPT_V1 = """请仔细观察这组按时间顺序抽样的车载前视广角行车画面，判断自车行驶的道路类型。
请严格区分以下类别（可多选，仅输出最符合画面的1-2个代码）：
- highway_expressway: 全封闭高速公路（两侧高护栏、高速绿牌、无红绿灯/斑马线/非机动车/路边停车）
- urban_elevated: 高架桥上层主线/城市快速路高架桥面（视野开阔在桥面之上，两侧有水泥或金属防撞护栏，无斑马线/红绿灯/行人）
- under_elevated_road: 高架桥下地面道路（头顶可见高架桥底板或桥墩）
- urban_main_road: 城市地面主干道（地面多车道城市道路，可见平面路口、红绿灯、斑马线、路侧商铺/人行道/绿化带/非机动车道或路侧公交站）
- urban_side_road: 城市支路/辅道/园区窄路
- ramp_connector: 匝道/立交上下桥连接道
- tunnel: 封闭隧道内部或隧道出入口
- bridge_viaduct: 跨河/跨线桥梁路面
- rural_road: 乡村/郊区/国省道道路

请仅输出一行严格合法的JSON，不要输出任何额外解释，格式如下：
{"road_type": ["..."], "is_urban_main_road": true或false, "is_viaduct_overpass": true或false}
注意：只有当自车明显在城市地面主干道（有地面路口/红绿灯/斑马线/人行道/非机动车道等地面城市特征）行驶时，is_urban_main_road 才为 true；在全封闭高速、高架桥上层主线、隧道或高架匝道上时为 false。当画面主体为高架桥/立交桥（桥上或桥下）时，is_viaduct_overpass 为 true。"""


def sample_front_wide_frames(clip_path, num_frames=8, size=(448, 224), span=None):
    frames, _ = list_camera_frames(clip_path)
    if span is not None:
        start, end = span
        frames = [frame for frame in frames if start <= frame[0] <= end]
    if not frames:
        return [], []
    idxs = sorted({int(round(x)) for x in np.linspace(0, len(frames) - 1, min(num_frames, len(frames)))})
    imgs, sampled = [], []
    for i in idxs:
        frame = frames[i]
        bgr = cv2.imread(str(clip_path / FRONT_VIEW / frame[2]))
        if bgr is not None:
            rgb = cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            imgs.append(Image.fromarray(rgb))
            sampled.append(frame)
    return imgs, sampled


def sample_front_wide_images(clip_path: Path, num_frames: int = 8, size=(448, 224)):
    return sample_front_wide_frames(clip_path, num_frames, size)[0]


def parse_json(text: str):
    for m in re.finditer(r"\{[^{}]*\}", text, re.S):
        try:
            obj = json.loads(m.group())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return {}


def load_existing_tags():
    """Load existing Qwen3-VL-8B tags keyed by scene_token."""
    existing = {}
    for tf in sorted(TAGS_DIR.glob("node*_gpu*/clip_tags.jsonl")):
        with tf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                st = row.get("scene_token")
                if st and st not in existing:
                    existing[st] = {
                        "road_type": row.get("road_type") or [],
                        "summary_zh": row.get("summary_zh") or "",
                        "tag_origin": "existing_qwen3_vl_8b",
                    }
    return existing


def render_roundabout_contact_sheets(rb_items, out_dir: Path):
    """Render 4-frame contact sheets for all OSS roundabout candidates (10 clips per PNG)."""
    if not rb_items:
        return []
    sheet_paths = []
    thumb_w, thumb_h = 320, 160
    per_page = 12
    for page_idx in range(0, len(rb_items), per_page):
        chunk = rb_items[page_idx:page_idx + per_page]
        canvas_w = thumb_w * 4
        canvas_h = (thumb_h + 24) * len(chunk)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (20, 20, 20))
        draw = ImageDraw.Draw(canvas)
        for row_i, item in enumerate(chunk):
            y0 = row_i * (thumb_h + 24)
            label = f"{item['source']} | {item['clip_name']} | {item['rb_method']} | dist={item['rb_dist']}m | tag={item.get('tag_hint','')}"
            draw.text((6, y0 + 4), label[:140], fill=(255, 240, 120))
            imgs = sample_front_wide_images(Path(item["clip_path"]), num_frames=4, size=(thumb_w, thumb_h))
            for col_i, im in enumerate(imgs[:4]):
                canvas.paste(im, (col_i * thumb_w, y0 + 24))
        out_p = out_dir / f"oss_roundabout_review_page_{page_idx // per_page + 1:02d}.jpg"
        canvas.save(out_p, quality=85)
        sheet_paths.append(str(out_p))
    return sheet_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    oss_jsonl = OUT_DIR / "oss_scan_results.jsonl"
    assert oss_jsonl.is_file(), f"Missing {oss_jsonl}"

    print("Loading existing Qwen3-VL-8B tags...", flush=True)
    existing_tags = load_existing_tags()
    print(f"Loaded {len(existing_tags)} existing tagged scene_tokens.", flush=True)

    # Identify all OSS candidates that need visual filtering
    need_vlm = {}  # key = clip_name -> {source, clip_name, scene_token, clip_path, reasons}
    rb_for_review = []
    reused_count = 0

    with oss_jsonl.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("pose_status") != "ok":
                continue
            hw = r.get("highway") or {}
            rb_info = r.get("roundabout") or {}
            has_hw = (hw.get("straight") is not None) or (hw.get("lane_change") is not None)
            has_rb = rb_info.get("hit") is not None
            if not has_hw and not has_rb:
                continue
            st = r["scene_token"]
            if has_rb:
                ex = existing_tags.get(st)
                rb_for_review.append({
                    "source": r["source"],
                    "clip_name": r["clip_name"],
                    "scene_token": st,
                    "clip_path": r["clip_path"],
                    "rb_method": rb_info["hit"]["sub_type"],
                    "rb_dist": rb_info["hit"]["min_ego_path_to_arc_m"],
                    "tag_hint": ("EXISTING:" + ("高架桥" if "高架桥" in ex["summary_zh"] else "OK")) if ex else "UNTAGGED",
                })
            if st in existing_tags:
                reused_count += 1
                continue
            entry = need_vlm.setdefault(r["clip_name"], {
                "source": r["source"],
                "clip_name": r["clip_name"],
                "scene_token": st,
                "clip_path": r["clip_path"],
                "reasons": [],
            })
            if hw.get("straight") is not None:
                entry["reasons"].append("highway_go_straight")
            if hw.get("lane_change") is not None:
                entry["reasons"].append("highway_straight_lane_change")
            if has_rb:
                entry["reasons"].append("roundabout")

    print(f"OSS candidates: reused_existing_tags={reused_count}, need_vlm={len(need_vlm)}, oss_roundabout_hits={len(rb_for_review)}", flush=True)

    # Render contact sheets for all OSS roundabout hits
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sheets = render_roundabout_contact_sheets(rb_for_review, RESULTS_DIR)
    if sheets:
        print(f"Rendered {len(sheets)} roundabout review contact sheets: {sheets}", flush=True)

    vlm_out_path = OUT_DIR / "oss_vlm_tags.jsonl"
    done = {}
    if vlm_out_path.is_file():
        with vlm_out_path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done[row["clip_name"]] = row
    todo = [v for k, v in sorted(need_vlm.items()) if k not in done]
    print(f"VLM cache: {len(done)} already done, {len(todo)} pending.", flush=True)

    if todo:
        t0 = time.perf_counter()
        processor = AutoProcessor.from_pretrained(MODEL_PATH, local_files_only=True)
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            MODEL_PATH, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
        ).eval().to("cuda")
        if hasattr(model, "generation_config"):
            for k in ("temperature", "top_p", "top_k"):
                if hasattr(model.generation_config, k):
                    setattr(model.generation_config, k, None)
        print(f"Loaded Qwen2-VL-2B in {time.perf_counter()-t0:.1f}s", flush=True)

        t_inf = time.perf_counter()
        bs = args.batch_size
        # Process in macro-batches of 64 to pipeline decoding + incremental JSONL saving
        macro = 64
        processed = 0
        with vlm_out_path.open("a", encoding="utf-8") as out_f:
            for m0 in range(0, len(todo), macro):
                sub_items = todo[m0:m0 + macro]
                with ThreadPoolExecutor(max_workers=8) as ex:
                    decoded = list(ex.map(lambda it: sample_front_wide_images(Path(it["clip_path"]), num_frames=8, size=(448, 224)), sub_items))
                for i in range(0, len(sub_items), bs):
                    b_items = sub_items[i:i + bs]
                    b_imgs = decoded[i:i + bs]
                    valid_idx = [j for j, ims in enumerate(b_imgs) if ims]
                    parsed_batch = [None] * len(b_items)
                    raw_batch = [""] * len(b_items)
                    if valid_idx:
                        texts, videos = [], []
                        for j in valid_idx:
                            imgs = b_imgs[j]
                            msgs = [{"role": "user", "content": [{"type": "video", "video": imgs}, {"type": "text", "text": PROMPT_V1}]}]
                            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
                            videos.append(imgs)
                        inputs = processor(text=texts, videos=videos, padding=True, return_tensors="pt").to("cuda")
                        with torch.inference_mode():
                            gen = model.generate(**inputs, max_new_tokens=96, do_sample=False)
                        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen)]
                        outs = processor.batch_decode(trimmed, skip_special_tokens=True)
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
                            "reasons": item["reasons"],
                            "road_type": rt,
                            "is_urban_main_road": is_urban,
                            "is_viaduct_overpass": is_viaduct,
                            "parse_ok": bool(parsed),
                            "raw_output": raw_out,
                            "tag_origin": "qwen2_vl_2b_v1",
                        }
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done[item["clip_name"]] = rec
                    out_f.flush()
                    processed += len(b_items)
                elapsed = time.perf_counter() - t_inf
                rate = processed / max(elapsed, 0.1)
                rem = (len(todo) - processed) / max(rate, 0.1)
                print(f"  VLM progress: {processed}/{len(todo)} ({processed*100/len(todo):.1f}%) | {rate:.2f} clips/s | ETA {rem:.0f}s", flush=True)

    # Summary stats
    urban_cnt = sum(1 for r in done.values() if r.get("is_urban_main_road"))
    viaduct_cnt = sum(1 for r in done.values() if r.get("is_viaduct_overpass"))
    parse_fail = sum(1 for r in done.values() if not r.get("parse_ok"))
    print(f"VLM tagging complete! total={len(done)}, is_urban_main_road={urban_cnt}, is_viaduct_overpass={viaduct_cnt}, parse_fail={parse_fail}", flush=True)


if __name__ == "__main__":
    main()
