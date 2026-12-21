#!/usr/bin/env python3
"""Copy a reproducible sample of original clip MP4s for manual visual check."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _evenly_spaced(records: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    if count <= 0 or count >= len(records):
        return list(records)
    if count == 1:
        return [records[len(records) // 2]]
    chosen = []
    last = len(records) - 1
    for i in range(count):
        idx = round(i * last / (count - 1))
        chosen.append(records[idx])
    return chosen


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Copy original MP4s for a sample of filtered clips so they can be visually checked."
    )
    parser.add_argument(
        "--input-jsonl",
        type=str,
        default=str(repo_root / "scenario_mining" / "large_intersection_right_turn" / "clip_tags.jsonl"),
        help="Filtered clip_tags.jsonl to sample from.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(repo_root / "scenario_mining" / "large_intersection_right_turn" / "check_mp4"),
        help="Directory where sampled MP4s and a manifest are written.",
    )
    parser.add_argument("--count", type=int, default=10, help="How many clips to export.")
    args = parser.parse_args()

    records = _load_jsonl(Path(args.input_jsonl))
    if not records:
        print(f"No records in {args.input_jsonl}", file=sys.stderr)
        sys.exit(1)

    sample = _evenly_spaced(records, args.count)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "check_manifest.jsonl"

    copied = 0
    missing = 0
    with manifest_path.open("w", encoding="utf-8") as fh:
        for i, rec in enumerate(sample, start=1):
            src = Path(str(rec.get("video_path") or ""))
            scene_token = str(rec.get("scene_token") or "unknown")
            clip_id = str(rec.get("clip_id") or src.stem)
            dest_name = f"{i:02d}_{scene_token}_{clip_id}.mp4"
            dest = out_dir / dest_name
            status = "copied"
            if not src.is_file():
                status = "missing"
                missing += 1
            else:
                shutil.copy2(src, dest)
                copied += 1
            item = {
                "index": i,
                "status": status,
                "scene_token": scene_token,
                "clip_id": clip_id,
                "src_video_path": str(src),
                "dest_video_path": str(dest) if status == "copied" else None,
                "summary_zh": rec.get("summary_zh"),
                "road_type": rec.get("road_type"),
                "road_structure": rec.get("road_structure"),
                "ego_maneuver": rec.get("ego_maneuver"),
                "visual_evidence": rec.get("visual_evidence"),
            }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"[{status}] {dest_name}")
            print(f"         {rec.get('summary_zh')}")

    print(f"Sampled {len(sample)} / {len(records)} clips. copied={copied} missing={missing}")
    print(f"Manifest: {manifest_path}")
    if missing:
        sys.exit(2)


if __name__ == "__main__":
    main()
