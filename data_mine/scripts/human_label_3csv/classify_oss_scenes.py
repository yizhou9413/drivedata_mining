#!/usr/bin/env python3
"""用 110° 前视 VLM 复核 OSS 轨迹和地图候选，并导出新增场景。"""
import argparse
import csv
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scan_oss_clips import (
    BASE_DIR, FRONT_CALIBRATION, FRONT_VIEW, OUT_DIR, SCAN_VERSION,
    build_oss_poses, csv_tasks, list_camera_frames, load_lb_all_annos, rb,
)

SCENES = ("highway_go_straight", "highway_straight_lane_change", "roundabout")
HEADER = ["clip_name", "标签", "起始帧id", "终止帧id", "起始帧时间戳", "终止帧时间戳", "数据来源"]
EVIDENCE_FIELDS = ["start_frame", "end_frame", "start_timestamp_ns", "end_timestamp_ns"]
MODEL_PATH = Path("/mnt/data/resources/hf_home/hub/models--Qwen--Qwen2-VL-2B-Instruct/snapshots/895c3a49bc3fa70a340399125c650a463535e71c")
PROMPT_VERSION = 2
ROAD_TYPES = {"highway", "urban_expressway", "surface", "ramp", "unknown"}
EGO_MOVES = {"straight", "lane_change", "roundabout", "other", "unknown"}
UNCERTAIN_EVIDENCE = ("无法判断", "不能判断", "不确定", "无法确认", "看不清",
                      "unclear", "uncertain", "cannot tell", "cannot determine")
PROMPT = """The video shows successive wide front views from one car. Classify the road under the camera car and its own path.
Choose one road code: surface (ordinary road with at-grade access, crossings, sidewalks or signals), ramp (connector), urban_expressway (access-controlled urban mainline), highway (access-controlled motorway mainline), unknown.
Choose one ego code: roundabout (the camera car follows the circular roadway around a central island), lane_change (the camera car crosses a lane divider into the next lane), straight (continues in the same lane, even on a bend), other, unknown.
Use unknown when the frames do not distinguish the options. In evidence, describe visible objects or lane markings specific to these frames.
Return one JSON object with exactly the keys "road", "ego", and "evidence". Use only the codes above for road and ego. Keep evidence under 20 words."""
COMPACT_PROMPT = """Classify the camera car using this front-view video.
Road: highway (motorway), urban_expressway (controlled-access urban mainline), surface (ordinary street), ramp, or unknown.
Ego: straight (same lane, including bends), lane_change (crosses into an adjacent lane), roundabout (circles a central island), other, or unknown.
Return one JSON object with string keys "road", "ego", "evidence". Use the listed codes and a short visible cue of at most eight words. Do not use quotation marks inside evidence."""


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_scan(scan_dir, keys):
    completed = scan_dir / "oss_scan_results.jsonl"
    if completed.is_file():
        rows = read_jsonl(completed)
    else:
        cache = (scan_dir / ".oss_scan_cache").glob(f"v{SCAN_VERSION}_*.json")
        rows = (row for path in cache for row in json.loads(path.read_text(encoding="utf-8")))
    records = {}
    for row in rows:
        key = (row["source"], row["clip_name"])
        if keys.get(key) == (row["clip_path"], row["result_path"]):
            records[key] = row
    return records


def baseline_matches(baseline_dir, names):
    matches = []
    for scene in SCENES:
        with (baseline_dir / f"{scene}.csv").open(encoding="utf-8-sig", newline="") as f:
            matches.extend(row for row in csv.DictReader(f) if row["clip_name"] in names)
    return matches


def rule_candidates(row):
    highway = row.get("highway") or {}
    roundabout = row.get("roundabout") or {}
    return {scene: hit for scene, hit in zip(
        SCENES, (highway.get("straight"), highway.get("lane_change"), roundabout.get("hit"))
    ) if hit is not None}


def visual_scene(tag):
    if tag["ego"] == "roundabout":
        return SCENES[2]
    if tag["road"] in {"highway", "urban_expressway"}:
        return {"straight": SCENES[0], "lane_change": SCENES[1]}.get(tag["ego"])
    return None


def highway_gt(row, event):
    """Inspect GT elements intersected by the candidate ego path."""
    import numpy as np

    try:
        status, poses = build_oss_poses(Path(row["clip_path"]))
        if status != "ok":
            return status, {}
        status, annotations = load_lb_all_annos(Path(row["road_gt_path"]), poses["transformer"])
    except OSError:
        return "oss_io_error", {}
    if status != "ok":
        return status, {}
    ids = np.asarray(poses["fids"])
    window = (ids >= event["start_frame"]) & (ids <= event["end_frame"])
    xy = np.column_stack((poses["ux"][window], poses["uy"][window]))
    if len(xy) < 2:
        return "insufficient_pose", {}
    ego_segments = np.stack((xy[:-1], xy[1:]), axis=1)
    low, high = xy.min(axis=0), xy.max(axis=0)
    crossings = Counter()
    for annotation in annotations:
        category = annotation["category"]
        if category not in {"crosswalk", "stop_line", "lane"}:
            continue
        points = rb.polyline_points(annotation)
        if points is None or np.any(points.min(axis=0) > high) or np.any(points.max(axis=0) < low):
            continue
        if category == "crosswalk" and len(points) > 2:
            points = np.vstack((points, points[0]))
        segments = np.stack((points[:-1], points[1:]), axis=1)
        if rb.distance_between_segments(ego_segments, segments) == 0.0:
            crossings[category] += 1
    return status, dict(crossings)


def decode_front(row, frames, mirror_root=None):
    import numpy as np
    from run_vlm_filter import sample_front_wide_frames

    clip = Path(row["clip_path"])
    status = "ok"
    try:
        calib = json.loads((clip / FRONT_CALIBRATION).read_text(encoding="utf-8"))
        setting = calib["virtual_camera_setting"]
        for field, shape in (("intrinsics", (3, 3)), ("extrinsics", (4, 4))):
            matrix = np.asarray(setting[field], dtype=float)
            if matrix.shape != shape or not np.isfinite(matrix).all():
                return "invalid_front_calibration", [], [], None
    except FileNotFoundError:
        status = "missing_front_calibration"
    except (ValueError, KeyError, TypeError):
        return "invalid_front_calibration", [], [], None
    except OSError:
        status = "front_io_error"
    try:
        if status != "ok":
            if mirror_root is None:
                return status, [], [], None
            clip = mirror_root / clip.name
            mirror_frames, _ = list_camera_frames(clip)
            if not mirror_frames or len(mirror_frames) != row.get("num_frames"):
                return "front_mirror_mismatch", [], [], None
            timestamps = {fid: stamp for fid, stamp, _ in mirror_frames}
            bounds = [(row.get(f"{edge}_frame_id"), row.get(f"{edge}_timestamp_ns"))
                      for edge in ("first", "last")]
            for event in rule_candidates(row).values():
                bounds.extend((event[f"{edge}_frame"], event[f"{edge}_timestamp_ns"]) for edge in ("start", "end"))
            if any(stamp is None or timestamps.get(fid) != stamp for fid, stamp in bounds):
                return "front_mirror_mismatch", [], [], None

        # Keep frames before and after the padded lane-change window as context.
        hit = rule_candidates(row).get(SCENES[1])
        if hit and frames >= 4:
            images, ids = sample_front_wide_frames(clip, frames - 2, span=(hit["start_frame"], hit["end_frame"]))
            context_images, context_ids = sample_front_wide_frames(clip, 2)
            combined = {frame: image for frame, image in zip(context_ids + ids, context_images + images)}
            ids = sorted(combined)
            images = [combined[frame] for frame in ids]
        else:
            images, ids = sample_front_wide_frames(clip, frames)
    except OSError:
        return "front_io_error", [], [], None
    return ("ok" if len(images) >= 2 else "insufficient_front_frames"), images, ids, str(clip / FRONT_VIEW)


def infer(rows, args, path, *, compact=False):
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
    from run_vlm_filter import parse_json

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    dtype = torch.bfloat16 if device.type == "cpu" or torch.cuda.is_bf16_supported() else torch.float16
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    temporal_patch_size = processor.image_processor.temporal_patch_size
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_path, local_files_only=True, torch_dtype=dtype,
        attn_implementation="eager" if device.type == "cpu" else "sdpa",
    ).eval().to(device)
    for field in ("temperature", "top_p", "top_k"):
        setattr(model.generation_config, field, None)
    prompt = COMPACT_PROMPT if compact else PROMPT
    generation = {"max_new_tokens": 96, "repetition_penalty": 1.12} if compact else {"max_new_tokens": 160}
    print(f"VLM device={device} queued={len(rows)} compact_retry={compact}", flush=True)

    with path.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.batch_size) as pool:
        # Keep any interrupted last write separate from the next record.
        out.write("\n")
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            decoded = list(pool.map(lambda row: decode_front(row, args.frames, args.front_mirror_root), batch))
            results = {}
            valid = [j for j, (status, _, _, _) in enumerate(decoded) if status == "ok"]
            if valid:
                videos = []
                for j in valid:
                    images = decoded[j][1]
                    # A lane-change boundary can coincide with a context frame. Pad
                    # the model input without adding duplicate frames to the audit.
                    padding = (-len(images)) % temporal_patch_size
                    videos.append(images + [images[-1]] * padding)
                message = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
                text = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text] * len(videos), videos=videos, padding=True, return_tensors="pt").to(device)
                with torch.inference_mode():
                    output = model.generate(**inputs, do_sample=False, **generation)
                results = dict(zip(valid, processor.batch_decode(
                    output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True
                )))
            for j, (row, (status, _, frames, frame_dir)) in enumerate(zip(batch, decoded)):
                raw = results.get(j, "")
                parsed = parse_json(raw)
                road, ego = parsed.get("road"), parsed.get("ego")
                if status == "ok" and (not isinstance(road, str) or road not in ROAD_TYPES or
                                       not isinstance(ego, str) or ego not in EGO_MOVES or
                                       not isinstance(parsed.get("evidence"), str)):
                    status = "invalid_vlm_response"
                tag = {
                    "source": row["source"], "clip_name": row["clip_name"], "clip_path": row["clip_path"],
                    "model": str(args.model_path.resolve()), "prompt_version": PROMPT_VERSION,
                    "requested_frames": args.frames, "status": status, "raw_output": raw,
                    "sampled_frames": frames, "front_frame_dir": frame_dir,
                    "compact_retry": compact,
                    **{field: parsed.get(field) for field in ("road", "ego", "evidence")},
                }
                out.write(json.dumps(tag, ensure_ascii=False) + "\n")
            out.flush()
            print(f"VLM {min(i + len(batch), len(rows))}/{len(rows)}", flush=True)


def load_tags(path, args, records):
    tags = {}
    if not path.is_file():
        return tags
    model = str(args.model_path.resolve())
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                tag = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = tag["source"], tag["clip_name"]
            if (key in records and tag.get("clip_path") == records[key]["clip_path"]
                    and tag.get("model") == model and tag.get("prompt_version") == PROMPT_VERSION
                    and tag.get("requested_frames") == args.frames):
                tags[key] = tag
    return tags


def write_csv(path, header, rows):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
        Path(f.name).chmod(0o644)
    Path(f.name).replace(path)


def export(output_dir, keys, records, existing, tags):
    existing_keys = {(row["clip_name"], row["标签"]) for row in existing}
    known = Counter(row["标签"] for row in existing)
    gt_events = {}
    for key, tag in tags.items():
        if tag["status"] == "ok":
            row = records[key]
            for scene, event in rule_candidates(row).items():
                if scene != SCENES[2]:
                    gt_events[(*key, scene)] = (row, event)
    gt_results = {}
    if gt_events:
        print(f"Highway ground truth queued={len(gt_events)}", flush=True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = pool.map(lambda item: highway_gt(*item), gt_events.values())
            for i, (key, result) in enumerate(zip(gt_events, results), 1):
                gt_results[key] = result
                if i % 100 == 0 or i == len(gt_events):
                    print(f"Highway ground truth {i}/{len(gt_events)}", flush=True)

    statuses = {scene: Counter() for scene in SCENES}
    review, confirmed = [], {scene: [] for scene in SCENES}
    for source, name in keys:
        key = source, name
        row = records.get(key)
        if row is None:
            continue
        tag = tags.get(key, {})
        vision = visual_scene(tag) if tag.get("status") == "ok" else None
        candidates = rule_candidates(row)
        if vision:
            candidates.setdefault(vision, {})
        for scene, event in candidates.items():
            gt_status, crossings = gt_results.get((*key, scene), ("", {}))
            lane_supported_by_map = (
                scene == SCENES[1] and tag.get("road") in ("highway", "urban_expressway")
                and tag.get("ego") == "unknown" and crossings.get("lane", 0) > 0
            )
            if (name, scene) in existing_keys:
                state = "already_in_baseline"
            elif not event:
                state = "visual_only_review"
            elif not tag:
                state = "pending_vlm"
            elif tag["status"] != "ok":
                state = tag["status"]
            elif crossings.get("crosswalk") or crossings.get("stop_line"):
                state = "ground_truth_conflict"
            elif any(word in tag["evidence"].lower() for word in UNCERTAIN_EVIDENCE):
                state = "vlm_disagrees_or_uncertain"
            elif vision != scene and not lane_supported_by_map:
                state = "vlm_disagrees_or_uncertain"
            elif scene != SCENES[2] and gt_status != "ok":
                state = "highway_ground_truth_unavailable"
            else:
                state = "matched" if vision == scene else "matched_with_lane_gt"
            span = [event.get(field, "") for field in EVIDENCE_FIELDS]
            base = [name, scene, *span, source]
            statuses[scene][state] += 1
            review.append([*base, state, event.get("sub_type", ""), event.get("event_status", ""),
                           (row.get("highway") or {}).get("peak_speed_mps", ""), row.get("map_status", ""),
                           tag.get("road", ""), tag.get("ego", ""), tag.get("evidence", ""),
                           gt_status, json.dumps(crossings, ensure_ascii=False) if gt_status == "ok" else ""])
            if state in {"matched", "matched_with_lane_gt"}:
                confirmed[scene].append(base)

    write_csv(output_dir / "existing_matches.csv", HEADER, ([r[k] for k in HEADER] for r in existing))
    write_csv(output_dir / "candidates.csv", HEADER + [
        "复核状态", "规则子类", "环岛区间状态", "峰值车速_mps", "地图状态", "VLM道路", "VLM自车动作", "VLM画面证据",
        "高速事件地图复核", "轨迹相交的道路真值",
    ], review)
    for scene, rows in confirmed.items():
        write_csv(output_dir / f"{scene}.csv", HEADER, rows)
    summary = {
        "input_clips": len(keys), "raw_scanned_clips": len(records),
        "raw_scanned_by_source": dict(Counter(source for source, _ in records)),
        "pose_status": dict(Counter(r["pose_status"] for r in records.values())),
        "map_status": dict(Counter(r.get("map_status", "not_scanned") for r in records.values())),
        "existing_matches": {scene: known[scene] for scene in SCENES},
        "vlm_status": dict(Counter(t["status"] for t in tags.values())),
        "candidates": {scene: dict(counts) for scene, counts in statuses.items()},
        "new_matches": {scene: len(rows) for scene, rows in confirmed.items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--scan-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--baseline-dir", type=Path, default=BASE_DIR / "results/human_label_3csv_mining")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--vlm-limit", type=int, help="本次最多推理的样本数；0 仅导出")
    parser.add_argument("--all-clips", action="store_true", help="允许对轨迹和地图未命中的样本运行 VLM")
    parser.add_argument("--clip", action="append", help="指定要推理的 clip_name，可重复传入")
    parser.add_argument("--source", action="append", help="仅对指定来源执行本次推理，可重复传入")
    parser.add_argument("--front-mirror-root", type=Path, help="原图不可读时使用的镜像原始数据目录，须与 OSS 扫描帧号和时间戳一致")
    args = parser.parse_args()
    if (args.frames < 2 or args.batch_size < 1 or args.cpu_threads < 1
            or (args.vlm_limit is not None and args.vlm_limit < 0)):
        parser.error("--frames 至少为 2；--batch-size、--cpu-threads 必须为正；--vlm-limit 不得为负")

    scan_dir = args.scan_dir or OUT_DIR.parent / args.input_csv.stem
    output_dir = args.output_dir or BASE_DIR / "results" / args.input_csv.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    keys = {(source, name): (clip, label) for source, name, clip, label, _ in csv_tasks(args.input_csv)}
    records = read_scan(scan_dir, keys)
    existing = baseline_matches(args.baseline_dir, {name for _, name in keys})
    existing_keys = {(row["clip_name"], row["标签"]) for row in existing}
    path = output_dir / "front_vlm.jsonl"
    tags = load_tags(path, args, records)
    selected = set(args.clip or ())
    sources = set(args.source or ())
    pending = [
        records[key] for key in keys if key in records
        and (not selected or key[1] in selected)
        and (not sources or key[0] in sources)
        and (args.all_clips or selected or any(
            (key[1], scene) not in existing_keys for scene in rule_candidates(records[key])
        ))
        and tags.get(key, {}).get("status") != "ok"
    ][:args.vlm_limit]
    if pending:
        infer(pending, args, path)
        tags = load_tags(path, args, records)
        retry = [row for row in pending
                 if tags[(row["source"], row["clip_name"])]["status"] == "invalid_vlm_response"]
        if retry:
            infer(retry, args, path, compact=True)
            tags = load_tags(path, args, records)
    export(output_dir, keys, records, existing, tags)


if __name__ == "__main__":
    main()
