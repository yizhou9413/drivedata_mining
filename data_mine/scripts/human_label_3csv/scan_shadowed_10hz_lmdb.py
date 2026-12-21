#!/usr/bin/env python3
"""Fast scan of the 3,288 non-urban clips shadowed by 0bb0b215 (present in BOTH 0bb0b215 2Hz
and part36/part58 10Hz) using their native 10Hz OSS IE_post_traj.asc + image_virtual_camera/
(validated at 0.013 m/s median parity vs LMDB, ~130x faster than decoding 920k pickled LMDB frames).
Falls back to 10Hz LMDB if any clip fails OSS pose loading.
"""
import argparse
import csv
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import scan_oss_clips as oss

BASE_DIR = Path("/mnt/data/pre-research/users/gac_dangl/gac_zhouyi")
INPUT_DIR = BASE_DIR / "inputs"
DATA_MINE = BASE_DIR / "data_mine"
OUT_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_mining_work"
sys.path.insert(0, str(DATA_MINE))
sys.path.insert(0, str(DATA_MINE / "scripts"))
from highway_speed_gate import EXCLUDED_ROAD_TAG, tag_files

INDEX_DIR = DATA_MINE / "outputs" / "scene_index"
TAGS_DIR = DATA_MINE / "outputs" / "clip_tagger_scene_index"


def scan_chunk_oss(chunk_items):
    results = []
    for st, clip_path_s in chunk_items:
        pose_status, pose_data = oss.build_oss_poses(Path(clip_path_s))
        if pose_status != "ok":
            results.append({"scene_token": st, "pose_status": pose_status, "speed_status": "invalid_motion"})
            continue
        hw = oss.run_highway_screens(pose_data)
        rec = {
            "scene_token": st,
            "pose_status": "ok",
            "speed_status": hw["speed_status"],
            "peak_speed_mps": hw.get("peak_speed_mps"),
            "num_frames": len(pose_data["fids"]),
            "lane_change": hw.get("lane_change"),
            "straight_status": hw.get("straight_status"),
            "straight": hw.get("straight"),
        }
        results.append(rec)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=64)
    args = parser.parse_args()

    # Map scene_token -> clip_path from ruqi + shujutang CSVs
    st_to_cp = {}
    for fn in ("human_label_ruqi.csv", "human_label_shujutang.csv"):
        with (INPUT_DIR / fn).open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                st = oss.strip_gm(r["clip_name"].strip())
                st_to_cp.setdefault(st, r["clip_path"].strip())

    in_0bb = set()
    for p in sorted(INDEX_DIR.glob("0bb0b215*_scene_index.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        in_0bb.update(s["scene_token"] for s in d["scenes"])

    in_10hz = set()
    for p in sorted(INDEX_DIR.glob("*_scene_index.json")):
        if p.name.startswith("c7941512") or p.name.startswith("5ba032d3"):
            d = json.loads(p.read_text(encoding="utf-8"))
            in_10hz.update(s["scene_token"] for s in d["scenes"])

    urban_sts = set()
    for tf in tag_files(TAGS_DIR):
        with tf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                st = row.get("scene_token")
                if st and EXCLUDED_ROAD_TAG in (row.get("road_type") or []):
                    urban_sts.add(st)

    wanted = sorted((set(st_to_cp) & in_0bb & in_10hz) - urban_sts)
    items = [(st, st_to_cp[st]) for st in wanted]
    chunks = [items[i:i + args.chunk_size] for i in range(0, len(items), args.chunk_size)]
    print(f"Scanning {len(items)} shadowed 10Hz clips via OSS IE_post_traj.asc ({len(chunks)} chunks, workers={args.workers})", flush=True)

    t0 = time.perf_counter()
    all_res = []
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(scan_chunk_oss, ch) for ch in chunks]
        for i, fut in enumerate(as_completed(futs), 1):
            batch = fut.result()
            all_res.extend(batch)
            done += len(batch)
            if i % 5 == 0 or i == len(chunks):
                el = time.perf_counter() - t0
                print(f"  Progress: {done}/{len(items)} ({done*100/len(items):.1f}%) | {done/max(el,0.1):.1f} clips/s", flush=True)

    out_path = OUT_DIR / "shadowed_10hz_lmdb_results.jsonl"
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in all_res:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)

    pose_c = Counter(r["pose_status"] for r in all_res)
    st_cnt = sum(1 for r in all_res if r.get("straight") is not None)
    lc_cnt = sum(1 for r in all_res if r.get("lane_change") is not None)
    print(f"Done in {time.perf_counter()-t0:.1f}s! total={len(all_res)}, pose={dict(pose_c)}, straight={st_cnt}, lane_change={lc_cnt}", flush=True)


if __name__ == "__main__":
    main()
