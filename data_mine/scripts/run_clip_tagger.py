#!/usr/bin/env python3
"""Standalone CLI to traverse all clips and generate trustworthy visual tags & summaries."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clip_tagger.pipeline import run_tagging_pipeline
from clip_tagger.sources import load_clip_items
from clip_tagger.vlm_runner import LocalQwenVideoTagger


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-clip pure-vision video summarization and tagging."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(REPO_ROOT / "configs" / "clip_tagger.yaml"),
        help="Path to clip_tagger YAML config.",
    )
    parser.add_argument("--source", type=str, default=None, help="Override source path (json/dir/manifest).")
    parser.add_argument("--source-type", type=str, default=None, choices=["auto", "scene_index", "dir", "manifest"])
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory.")
    parser.add_argument("--model-path", type=str, default=None, help="Override HF repo or local model dir.")
    parser.add_argument("--hf-cache-dir", type=str, default=None, help="Persistent HF cache directory.")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda:0).")
    parser.add_argument("--input-format", type=str, default=None, choices=["video", "images"])
    parser.add_argument("--view-mode", type=str, default=None, choices=["front_wide", "front_3cam", "raw"])
    parser.add_argument("--num-frames", type=int, default=None, help="Uniform frames sampled per clip.")
    parser.add_argument("--target-width", type=int, default=None, help="Resized frame width.")
    parser.add_argument("--batch-size", type=int, default=None, help="GPU batch size.")
    parser.add_argument("--decode-workers", type=int, default=None, help="CPU video decode threads.")
    parser.add_argument("--limit", type=int, default=None, help="Max pending clips to run (0 = all).")
    parser.add_argument("--clip-ids", nargs="*", default=None, help="Optional subset of clip_id or scene_token.")
    parser.add_argument("--no-resume", action="store_true", help="Restart from scratch instead of resuming.")
    parser.add_argument("--save-raw-output", action="store_true", help="Also keep raw VLM text on parsed records.")
    parser.add_argument("--dry-run", action="store_true", help="Only enumerate clips and print counts.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    args = parse_args()
    cfg = _load_yaml(args.config)

    src_cfg = cfg.get("source", {})
    vid_cfg = cfg.get("video", {})
    mod_cfg = cfg.get("model", {})
    run_cfg = cfg.get("runtime", {})

    source_path = args.source or src_cfg.get("path")
    source_type = args.source_type or src_cfg.get("type", "auto")
    video_glob = src_cfg.get("video_glob", "*.mp4")
    output_dir = args.output_dir or cfg.get("output_dir", str(REPO_ROOT / "outputs" / "clip_tagger"))

    items = load_clip_items(
        source_path=source_path,
        source_type=source_type,
        video_glob=video_glob,
        clip_ids=args.clip_ids,
    )
    logging.info("Discovered %d clips from %s (type=%s)", len(items), source_path, source_type)

    if args.dry_run:
        for it in items[:5]:
            logging.info("Sample clip: token=%s clip_id=%s path=%s", it.scene_token, it.clip_id, it.video_path)
        return

    hf_cache = args.hf_cache_dir or mod_cfg.get("hf_cache_dir")
    if hf_cache:
        os.environ["HF_HOME"] = hf_cache
    hf_endpoint = mod_cfg.get("hf_endpoint")
    if hf_endpoint:
        os.environ["HF_ENDPOINT"] = hf_endpoint
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

    runner = LocalQwenVideoTagger(
        model_path=args.model_path or mod_cfg.get("model_path", "Qwen/Qwen3-VL-8B-Instruct"),
        device=args.device or mod_cfg.get("device", "cuda:0"),
        torch_dtype=mod_cfg.get("torch_dtype", "bfloat16"),
        attn_implementation=mod_cfg.get("attn_implementation", "sdpa"),
        input_format=args.input_format or mod_cfg.get("input_format", "video"),
        min_pixels=int(mod_cfg.get("min_pixels", 128 * 28 * 28)),
        max_pixels=int(mod_cfg.get("max_pixels", 320 * 28 * 28)),
        max_new_tokens=int(mod_cfg.get("max_new_tokens", 512)),
        hf_cache_dir=hf_cache,
    )

    catalog = run_tagging_pipeline(
        items=items,
        runner=runner,
        output_dir=output_dir,
        num_frames=args.num_frames if args.num_frames is not None else int(vid_cfg.get("num_frames", 10)),
        view_mode=args.view_mode or vid_cfg.get("view_mode", "front_wide"),
        target_width=args.target_width if args.target_width is not None else int(vid_cfg.get("target_width", 672)),
        assumed_hz=float(vid_cfg.get("assumed_hz", 2.0)),
        burn_timestamp=bool(vid_cfg.get("burn_timestamp", True)),
        batch_size=args.batch_size if args.batch_size is not None else int(run_cfg.get("batch_size", 4)),
        decode_workers=args.decode_workers if args.decode_workers is not None else int(run_cfg.get("decode_workers", 6)),
        prefetch_batches=int(run_cfg.get("prefetch_batches", 3)),
        resume=(not args.no_resume) and bool(run_cfg.get("resume", True)),
        limit=args.limit if args.limit is not None else int(run_cfg.get("limit", 0)),
        save_raw_output=args.save_raw_output or bool(run_cfg.get("save_raw_output", False)),
        catalog_refresh_every=int(run_cfg.get("catalog_refresh_every", 100)),
    )

    logging.info(
        "Done. Total tagged=%d (parse_ok=%d, failed=%d). Top road_type=%s",
        catalog["total_clips"],
        catalog["parse_ok_clips"],
        catalog["failed_clips_count"],
        list(catalog["dimension_counts"].get("road_type", {}).items())[:6],
    )


if __name__ == "__main__":
    main()
