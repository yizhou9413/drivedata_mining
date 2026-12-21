#!/usr/bin/env python3
"""Validate manual highway reviews and export the accepted candidates and counts."""
import argparse
import json
from collections import Counter
from pathlib import Path


def read_unique(path):
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id = row["clip_id"]
            if clip_id in records:
                raise ValueError(f"Duplicate clip_id {clip_id} in {path}")
            records[clip_id] = row
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("reviews", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    candidates = read_unique(args.candidates)
    reviews = read_unique(args.reviews)
    counts = Counter({"pass": 0, "reject": 0, "uncertain": 0})
    for clip_id, review in reviews.items():
        if clip_id not in candidates or review.get("verdict") not in counts:
            parser.error(f"Unknown clip_id or verdict for {clip_id}")
        frames = [review[key] for key in ("start_frame", "key_frame", "end_frame")
                  if review.get(key) is not None]
        if any(type(i) is not int or not 0 <= i < candidates[clip_id]["total_video_frames"] for i in frames):
            parser.error(f"Frame outside the source video for {clip_id}")
        if frames != sorted(frames):
            parser.error(f"Event frames out of order for {clip_id}")
        counts[review["verdict"]] += 1
    summary = dict(counts, total=len(candidates), reviewed=len(reviews),
                   unreviewed=len(candidates) - len(reviews))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "accepted.jsonl").open("w", encoding="utf-8") as stream:
        for clip_id, candidate in candidates.items():
            review = reviews.get(clip_id, {})
            if review.get("verdict") == "pass":
                stream.write(json.dumps(dict(candidate, human_review=review), ensure_ascii=False) + "\n")
    (args.output_dir / "review_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
