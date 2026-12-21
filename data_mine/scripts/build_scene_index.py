#!/usr/bin/env python3
"""Build or load the LMDB scene index used by the clip tagger."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from clip_tagger.lmdb_loader import LMDBClipDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan an LMDB and write its scene_index.json cache.")
    parser.add_argument("--lmdb-dir", type=str, required=True)
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Where to write the index. Defaults to outputs/cache/<lmdb_name>_scene_index.json.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Scan workers (0 = auto min(8, cpu_count), 1 = single-process).",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    ds = LMDBClipDataset(args.lmdb_dir)
    lmdb_name = Path(args.lmdb_dir).resolve().name
    cache_path = args.cache_path or str(ROOT_DIR / "outputs" / "cache" / f"{lmdb_name}_scene_index.json")
    try:
        scenes = ds.build_or_load_scene_index(
            cache_path=cache_path,
            num_workers=args.workers,
            show_progress=not args.quiet,
        )
    finally:
        ds.close()

    total_frames = sum(scene.num_frames for scene in scenes)
    print(f"LMDB Path    : {args.lmdb_dir}")
    print(f"Index Cache  : {cache_path}")
    print(f"Total Clips  : {len(scenes)}")
    print(f"Total Frames : {total_frames}")


if __name__ == "__main__":
    main()
