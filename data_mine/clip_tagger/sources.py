"""Independent clip enumerators (zero reliance on LMDB tags or map annotations)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class ClipItem:
    """Minimal pure-video identity for a clip."""

    clip_id: str
    scene_token: str
    video_path: str
    expected_frames: Optional[int] = None
    source_index: int = 0


def _derive_id_from_path(video_path: str) -> str:
    stem = Path(video_path).stem
    for suffix in ("_virtual_camera_2hz", "_virtual_camera", "_stitched"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem


def load_from_scene_index(
    index_json_path: str,
    verify_exists: bool = False,
) -> List[ClipItem]:
    """Load clip list from a scene_index.json file, deliberately ignoring `raw_tags`."""
    with open(index_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    scenes = data.get("scenes", data if isinstance(data, list) else [])
    items: List[ClipItem] = []
    seen_ids = set()

    for idx, entry in enumerate(scenes):
        video_path = str(entry.get("video_path") or "").strip()
        if not video_path:
            continue
        if verify_exists and not os.path.exists(video_path):
            continue

        clip_id = str(entry.get("clip_id") or "").strip() or _derive_id_from_path(video_path)
        scene_token = str(entry.get("scene_token") or "").strip() or clip_id
        unique_key = f"{scene_token}::{clip_id}"
        if unique_key in seen_ids:
            continue
        seen_ids.add(unique_key)

        num_frames = entry.get("num_frames")
        items.append(
            ClipItem(
                clip_id=clip_id,
                scene_token=scene_token,
                video_path=video_path,
                expected_frames=int(num_frames) if num_frames is not None else None,
                source_index=idx,
            )
        )
    return items


def load_from_video_dir(
    root_dir: str,
    pattern: str = "*.mp4",
) -> List[ClipItem]:
    """Recursively discover MP4 files under a directory."""
    root = Path(root_dir).resolve()
    paths = sorted(root.rglob(pattern))
    items: List[ClipItem] = []
    for idx, p in enumerate(paths):
        cid = _derive_id_from_path(str(p))
        items.append(
            ClipItem(
                clip_id=cid,
                scene_token=cid,
                video_path=str(p),
                expected_frames=None,
                source_index=idx,
            )
        )
    return items


def load_from_manifest(manifest_path: str) -> List[ClipItem]:
    """Load clips from a newline-delimited `.txt` path list or `.jsonl` manifest."""
    items: List[ClipItem] = []
    p = Path(manifest_path)
    is_jsonl = p.suffix.lower() == ".jsonl"

    with open(manifest_path, "r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if is_jsonl or line.startswith("{"):
                obj = json.loads(line)
                vpath = str(obj.get("video_path") or obj.get("path") or "").strip()
                if not vpath:
                    continue
                cid = str(obj.get("clip_id") or "").strip() or _derive_id_from_path(vpath)
                stoken = str(obj.get("scene_token") or "").strip() or cid
                nframes = obj.get("num_frames")
                items.append(
                    ClipItem(
                        clip_id=cid,
                        scene_token=stoken,
                        video_path=vpath,
                        expected_frames=int(nframes) if nframes is not None else None,
                        source_index=idx,
                    )
                )
            else:
                cid = _derive_id_from_path(line)
                items.append(
                    ClipItem(
                        clip_id=cid,
                        scene_token=cid,
                        video_path=line,
                        expected_frames=None,
                        source_index=idx,
                    )
                )
    return items


def load_clip_items(
    source_path: str,
    source_type: str = "auto",
    video_glob: str = "*.mp4",
    clip_ids: Optional[Sequence[str]] = None,
    verify_exists: bool = False,
) -> List[ClipItem]:
    """Unified entry point to load clips from scene_index.json, directory, or manifest."""
    p = Path(source_path)
    resolved_type = source_type
    if resolved_type == "auto":
        if p.is_dir():
            resolved_type = "dir"
        elif p.suffix.lower() == ".json":
            resolved_type = "scene_index"
        else:
            resolved_type = "manifest"

    if resolved_type == "scene_index":
        items = load_from_scene_index(str(p), verify_exists=verify_exists)
    elif resolved_type == "dir":
        items = load_from_video_dir(str(p), pattern=video_glob)
    elif resolved_type == "manifest":
        items = load_from_manifest(str(p))
    else:
        raise ValueError(f"Unsupported source_type: {source_type}")

    if clip_ids:
        wanted = set(clip_ids)
        items = [it for it in items if it.clip_id in wanted or it.scene_token in wanted]

    return items
