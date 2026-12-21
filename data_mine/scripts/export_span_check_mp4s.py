#!/usr/bin/env python3
"""Export a few span-ok clips as real-time 2 Hz MP4s with the VLM interval marked."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import av
import cv2
import numpy as np


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _evenly_spaced(records: List[Dict[str, Any]], count: int) -> List[Dict[str, Any]]:
    if count <= 0 or count >= len(records):
        return list(records)
    if count == 1:
        return [records[len(records) // 2]]
    last = len(records) - 1
    return [records[round(i * last / (count - 1))] for i in range(count)]


def _pick(rows: List[Dict[str, Any]], count: int) -> List[Tuple[str, Dict[str, Any]]]:
    """Cover short, long, early, and late intervals so a visual check is not all the same shape."""
    if count >= len(rows):
        return [("all", rec) for rec in rows]

    def span_len(rec: Dict[str, Any]) -> int:
        return int(rec["end_video_id"]) - int(rec["start_video_id"])

    by_start = sorted(rows, key=lambda rec: (int(rec["start_video_id"]), str(rec["clip_id"])))
    specs = [
        ("shortest", min(rows, key=lambda rec: (span_len(rec), int(rec["start_video_id"]), str(rec["clip_id"])))),
        ("longest", max(rows, key=lambda rec: (span_len(rec), -int(rec["start_video_id"]), str(rec["clip_id"])))),
        ("earliest", by_start[0]),
        ("latest", by_start[-1]),
        ("ends_last", max(rows, key=lambda rec: (int(rec["end_video_id"]), str(rec["clip_id"])))),
        ("mid_start", by_start[len(by_start) // 2]),
    ]
    chosen: List[Tuple[str, Dict[str, Any]]] = []
    seen = set()
    for tag, rec in specs:
        if len(chosen) >= count or rec["clip_id"] in seen:
            continue
        seen.add(rec["clip_id"])
        chosen.append((tag, rec))
    if len(chosen) < count:
        rest = [rec for rec in rows if rec["clip_id"] not in seen]
        for rec in _evenly_spaced(rest, count - len(chosen)):
            if rec["clip_id"] in seen:
                continue
            seen.add(rec["clip_id"])
            chosen.append(("sample", rec))
            if len(chosen) >= count:
                break
    return chosen


def _decode_all(video_path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Decoded zero frames from video: {video_path}")
    return frames


def _annotate(front_bgr: np.ndarray, idx: int, total: int, start: int, end: int, hz: float) -> np.ndarray:
    frame = front_bgr
    h, w = frame.shape[:2]
    bar_h = 48
    canvas = np.zeros((h + bar_h, w, 3), dtype=np.uint8)
    canvas[:h] = frame
    in_span = start <= idx <= end
    border = (50, 200, 70) if in_span else (70, 70, 70)
    cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), border, 6 if in_span else 2)
    state = "IN SPAN" if in_span else ("BEFORE" if idx < start else "AFTER")
    label = f"idx={idx:02d}/{total - 1:02d}  t={idx / hz:.1f}s  span={start}-{end}  {state}"
    cv2.rectangle(canvas, (0, 0), (w, 36), (16, 16, 16), -1)
    cv2.putText(canvas, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (245, 245, 245), 2, cv2.LINE_AA)
    y0, y1 = h + 10, h + bar_h - 10
    for i in range(total):
        x0 = int(i * w / total)
        x1 = max(x0 + 1, int((i + 1) * w / total) - 1)
        if start <= i <= end:
            color = (50, 200, 70)
        else:
            color = (90, 90, 90)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)
    mark = int((idx + 0.5) * w / total)
    cv2.line(canvas, (mark, h + 4), (mark, h + bar_h - 4), (255, 255, 255), 2)
    return canvas


def _write_mp4(frames: List[np.ndarray], path: Path, fps: int) -> None:
    h, w = frames[0].shape[:2]
    if w % 2 or h % 2:
        raise ValueError(f"Frame size must be even for yuv420p, got {w}x{h}")
    path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"crf": "23", "preset": "veryfast"}
    try:
        for frame in frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(video_frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from clip_tagger.video_sampler import _crop_stitched_frame

    parser = argparse.ArgumentParser(description="Export span-ok clips for a visual check of the VLM interval.")
    parser.add_argument(
        "--input-jsonl",
        type=str,
        default=str(repo_root / "scenario_mining" / "large_intersection_right_turn" / "turn_spans.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(repo_root / "scenario_mining" / "large_intersection_right_turn" / "span_check_mp4"),
    )
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--clip-id", action="append", default=[], help="Export these clip ids instead of a diverse sample.")
    parser.add_argument("--fps", type=int, default=2, help="Playback rate. Source frames are 2 Hz.")
    args = parser.parse_args()

    rows = [rec for rec in _load_jsonl(Path(args.input_jsonl)) if rec.get("span_ok")]
    if not rows:
        print(f"No span_ok records in {args.input_jsonl}", file=sys.stderr)
        sys.exit(1)
    if args.clip_id:
        by_id = {str(rec.get("clip_id")): rec for rec in rows}
        sample = [("check", by_id[clip_id]) for clip_id in args.clip_id if clip_id in by_id]
        missing = [clip_id for clip_id in args.clip_id if clip_id not in by_id]
        if missing:
            print(f"Skip clip ids without a span: {', '.join(missing)}", file=sys.stderr)
    else:
        sample = _pick(rows, args.count)
    if not sample:
        print("No clips to export", file=sys.stderr)
        sys.exit(1)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "span_check_manifest.jsonl"

    with manifest_path.open("w", encoding="utf-8") as fh:
        for i, (tag, rec) in enumerate(sample, start=1):
            src = Path(str(rec.get("video_path") or ""))
            scene_token = str(rec.get("scene_token") or "unknown")
            clip_id = str(rec.get("clip_id") or src.stem)
            start = int(rec["start_video_id"])
            end = int(rec["end_video_id"])
            dest_name = f"{i:02d}_{tag}_span{start:02d}-{end:02d}_{scene_token}_{clip_id}.mp4"
            dest = out_dir / dest_name
            raw_frames = _decode_all(str(src))
            annotated = [
                _annotate(_crop_stitched_frame(frame, view_mode="front_wide"), idx, len(raw_frames), start, end, float(args.fps))
                for idx, frame in enumerate(raw_frames)
            ]
            _write_mp4(annotated, dest, fps=args.fps)
            item = {
                "index": i,
                "pick": tag,
                "scene_token": scene_token,
                "clip_id": clip_id,
                "num_frames": len(raw_frames),
                "start_video_id": start,
                "end_video_id": end,
                "start_t_sec": rec.get("start_t_sec"),
                "end_t_sec": rec.get("end_t_sec"),
                "reason": rec.get("reason"),
                "src_video_path": str(src),
                "dest_video_path": str(dest),
                "playback_fps": args.fps,
                "view": "front_wide",
            }
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"[wrote] {dest_name}  frames={len(raw_frames)} span={start}-{end}")

    print(f"Exported {len(sample)} / {len(rows)} span-ok clips")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
