"""Producer-consumer batch pipeline, resumable JSONL store, and inverted tag catalog."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .sources import ClipItem
from .taxonomy import (
    ALL_DIMS,
    ClipTagRecord,
    build_system_prompt,
    build_user_prompt,
    parse_vlm_tag_output,
)
from .video_sampler import SampledClipFrames, sample_clip_frames
from .vlm_runner import LocalQwenVideoTagger

logger = logging.getLogger(__name__)


@dataclass
class _DecodedPayload:
    item: ClipItem
    sampled: Optional[SampledClipFrames] = None
    error: Optional[str] = None


def load_completed_keys(jsonl_path: str) -> Set[str]:
    """Read already-processed clip keys from `clip_tags.jsonl` for lossless resume."""
    done: Set[str] = set()
    if not os.path.exists(jsonl_path):
        return done
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                cid = obj.get("clip_id")
                stoken = obj.get("scene_token")
                if cid and stoken:
                    done.add(f"{stoken}::{cid}")
                elif cid:
                    done.add(str(cid))
            except json.JSONDecodeError:
                continue
    return done


def build_tag_catalog(jsonl_path: str, catalog_path: str) -> Dict[str, Any]:
    """Aggregate `clip_tags.jsonl` into a fast queryable inverted index & frequency report."""
    records: List[Dict[str, Any]] = []
    if os.path.exists(jsonl_path):
        # Keep the latest record per unique clip key if resumed/retried
        dedup: Dict[str, Dict[str, Any]] = {}
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = f"{obj.get('scene_token', '')}::{obj.get('clip_id', '')}"
                dedup[key] = obj
        records = list(dedup.values())

    dim_counts: Dict[str, Counter] = {dim: Counter() for dim in ALL_DIMS}
    open_tag_counts: Counter = Counter()
    confidence_counts: Counter = Counter()
    inverted_index: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    failed_clips: List[Dict[str, Any]] = []

    parse_ok_count = 0
    for rec in records:
        if rec.get("parse_ok", False):
            parse_ok_count += 1
        else:
            failed_clips.append(
                {
                    "scene_token": rec.get("scene_token", ""),
                    "clip_id": rec.get("clip_id", ""),
                    "error": rec.get("error") or "json_parse_failed",
                }
            )

        confidence_counts[str(rec.get("confidence", "low"))] += 1
        ref = {
            "scene_token": rec.get("scene_token", ""),
            "clip_id": rec.get("clip_id", ""),
            "video_path": rec.get("video_path", ""),
        }
        for dim in ALL_DIMS:
            for code in rec.get(dim) or []:
                dim_counts[dim][code] += 1
        for otag in rec.get("open_tags") or []:
            open_tag_counts[otag] += 1
        for ftag in rec.get("flat_tags") or []:
            inverted_index[ftag].append(ref)

    catalog = {
        "total_clips": len(records),
        "parse_ok_clips": parse_ok_count,
        "failed_clips_count": len(failed_clips),
        "confidence_distribution": dict(confidence_counts.most_common()),
        "dimension_counts": {dim: dict(cnt.most_common()) for dim, cnt in dim_counts.items()},
        "top_open_tags": dict(open_tag_counts.most_common(100)),
        "failed_clips": failed_clips,
        "inverted_index": {k: inverted_index[k] for k in sorted(inverted_index.keys())},
    }

    os.makedirs(os.path.dirname(os.path.abspath(catalog_path)), exist_ok=True)
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    return catalog


def run_tagging_pipeline(
    items: Sequence[ClipItem],
    runner: LocalQwenVideoTagger,
    output_dir: str,
    num_frames: int = 10,
    view_mode: str = "front_wide",
    target_width: int = 672,
    assumed_hz: float = 2.0,
    burn_timestamp: bool = True,
    batch_size: int = 4,
    decode_workers: int = 6,
    prefetch_batches: int = 3,
    resume: bool = True,
    limit: int = 0,
    save_raw_output: bool = False,
    catalog_refresh_every: int = 100,
) -> Dict[str, Any]:
    """Traverse clips with threaded video prefetching and batched GPU VLM tagging."""
    os.makedirs(output_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "clip_tags.jsonl")
    catalog_path = os.path.join(output_dir, "tag_catalog.json")

    done_keys = load_completed_keys(jsonl_path) if resume else set()
    if not resume and os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    pending: List[ClipItem] = []
    for it in items:
        key = f"{it.scene_token}::{it.clip_id}"
        if key in done_keys or it.clip_id in done_keys:
            continue
        pending.append(it)

    if limit and limit > 0:
        pending = pending[:limit]

    total_pending = len(pending)
    logger.info(
        "Tagging pipeline ready: total_source=%d, skipped_resumed=%d, to_process=%d, batch_size=%d",
        len(items),
        len(done_keys),
        total_pending,
        batch_size,
    )

    if total_pending == 0:
        catalog = build_tag_catalog(jsonl_path, catalog_path)
        return catalog

    system_prompt = build_system_prompt()
    q_size = max(batch_size * prefetch_batches, decode_workers * 2)
    work_queue: "queue.Queue[Optional[_DecodedPayload]]" = queue.Queue(maxsize=q_size)

    def _decode_one(item: ClipItem) -> _DecodedPayload:
        try:
            sampled = sample_clip_frames(
                video_path=item.video_path,
                num_frames=num_frames,
                view_mode=view_mode,
                target_width=target_width,
                assumed_hz=assumed_hz,
                burn_timestamp=burn_timestamp,
            )
            return _DecodedPayload(item=item, sampled=sampled)
        except Exception as exc:
            return _DecodedPayload(item=item, error=str(exc))

    def _producer() -> None:
        with ThreadPoolExecutor(max_workers=max(1, decode_workers)) as pool:
            for payload in pool.map(_decode_one, pending):
                work_queue.put(payload)
        work_queue.put(None)

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    processed = 0
    ok_count = 0
    fail_count = 0
    t_start = time.time()

    def _flush_batch(
        batch_payloads: List[_DecodedPayload],
        fh,
    ) -> Tuple[int, int]:
        if not batch_payloads:
            return 0, 0

        valid_payloads: List[_DecodedPayload] = []
        out_records: List[ClipTagRecord] = []

        for p in batch_payloads:
            if p.error or p.sampled is None:
                out_records.append(
                    ClipTagRecord(
                        clip_id=p.item.clip_id,
                        scene_token=p.item.scene_token,
                        video_path=p.item.video_path,
                        model_name=runner.model_name,
                        view_mode=view_mode,
                        total_video_frames=p.item.expected_frames or 0,
                        parse_ok=False,
                        error=f"video_decode_error: {p.error}",
                        confidence="low",
                    )
                )
            else:
                valid_payloads.append(p)

        if valid_payloads:
            t0 = time.time()
            batch_imgs = [p.sampled.images for p in valid_payloads if p.sampled is not None]
            batch_prompts = [
                build_user_prompt(
                    num_frames=len(p.sampled.images),
                    approx_duration_sec=p.sampled.approx_duration_sec,
                    view_mode=view_mode,
                )
                for p in valid_payloads
                if p.sampled is not None
            ]
            batch_metas = [
                {
                    "total_num_frames": p.sampled.total_video_frames,
                    "fps": assumed_hz,
                    "frames_indices": list(p.sampled.sampled_frame_indices),
                }
                for p in valid_payloads
                if p.sampled is not None
            ]

            try:
                raw_outputs = runner.generate_batch(
                    batch_images=batch_imgs,
                    system_prompt=system_prompt,
                    user_prompts=batch_prompts,
                    batch_video_metadata=batch_metas,
                )
            except Exception as batch_exc:
                # Fallback to single-item inference if batch OOMs or fails
                logger.warning("Batch inference failed (%s); falling back to per-clip.", batch_exc)
                raw_outputs = []
                for single_imgs, single_prompt, single_meta in zip(batch_imgs, batch_prompts, batch_metas):
                    try:
                        raw_outputs.append(
                            runner.generate_batch(
                                [single_imgs],
                                system_prompt,
                                [single_prompt],
                                batch_video_metadata=[single_meta],
                            )[0]
                        )
                    except Exception as single_exc:
                        raw_outputs.append(f"__INFERENCE_ERROR__: {single_exc}")

            per_clip_sec = (time.time() - t0) / max(len(valid_payloads), 1)

            for p, raw_text in zip(valid_payloads, raw_outputs):
                assert p.sampled is not None
                if raw_text.startswith("__INFERENCE_ERROR__:"):
                    out_records.append(
                        ClipTagRecord(
                            clip_id=p.item.clip_id,
                            scene_token=p.item.scene_token,
                            video_path=p.item.video_path,
                            model_name=runner.model_name,
                            view_mode=view_mode,
                            total_video_frames=p.sampled.total_video_frames,
                            sampled_frame_indices=p.sampled.sampled_frame_indices,
                            approx_duration_sec=p.sampled.approx_duration_sec,
                            parse_ok=False,
                            error=raw_text,
                            confidence="low",
                            elapsed_sec=round(per_clip_sec, 3),
                        )
                    )
                    continue

                parse_ok, fields = parse_vlm_tag_output(raw_text)
                out_records.append(
                    ClipTagRecord(
                        clip_id=p.item.clip_id,
                        scene_token=p.item.scene_token,
                        video_path=p.item.video_path,
                        model_name=runner.model_name,
                        view_mode=view_mode,
                        total_video_frames=p.sampled.total_video_frames,
                        sampled_frame_indices=p.sampled.sampled_frame_indices,
                        approx_duration_sec=p.sampled.approx_duration_sec,
                        parse_ok=parse_ok,
                        error=None if parse_ok else "json_parse_failed",
                        raw_output=raw_text if (save_raw_output or not parse_ok) else None,
                        elapsed_sec=round(per_clip_sec, 3),
                        **fields,
                    )
                )

        b_ok = 0
        b_fail = 0
        for rec in out_records:
            fh.write(rec.model_dump_json() + "\n")
            if rec.parse_ok:
                b_ok += 1
            else:
                b_fail += 1
        fh.flush()
        return b_ok, b_fail

    batch_buf: List[_DecodedPayload] = []
    with open(jsonl_path, "a", encoding="utf-8") as fh:
        while True:
            item = work_queue.get()
            if item is None:
                if batch_buf:
                    b_ok, b_fail = _flush_batch(batch_buf, fh)
                    ok_count += b_ok
                    fail_count += b_fail
                    processed += len(batch_buf)
                    batch_buf.clear()
                break

            batch_buf.append(item)
            if len(batch_buf) >= batch_size:
                b_ok, b_fail = _flush_batch(batch_buf, fh)
                ok_count += b_ok
                fail_count += b_fail
                processed += len(batch_buf)
                batch_buf.clear()

                elapsed = max(time.time() - t_start, 1e-6)
                rate = processed / elapsed
                eta_min = (total_pending - processed) / max(rate, 1e-6) / 60.0
                logger.info(
                    "Progress %d/%d (ok=%d, fail=%d) | %.2f clips/s | ETA %.1f min",
                    processed,
                    total_pending,
                    ok_count,
                    fail_count,
                    rate,
                    eta_min,
                )
                if catalog_refresh_every > 0 and processed % catalog_refresh_every < batch_size:
                    build_tag_catalog(jsonl_path, catalog_path)

    prod_thread.join(timeout=5.0)
    catalog = build_tag_catalog(jsonl_path, catalog_path)
    total_elapsed = time.time() - t_start
    logger.info(
        "Finished %d clips in %.1fs (%.2f clips/s). Catalog saved to %s",
        processed,
        total_elapsed,
        processed / max(total_elapsed, 1e-6),
        catalog_path,
    )
    return catalog
