"""Pure-vision MP4 uniform frame sampler and 3x3 stitched grid camera cropper."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

# Standard 3072x1536 (3 rows x 3 cols, 1024x512 per cell) virtual_camera_2hz.mp4 layout
DEFAULT_CAM_GRID: Dict[str, Tuple[int, int]] = {
    "front_wide_110": (0, 0),
    "front_wide_30": (0, 1),
    "front_narrow_30": (0, 2),
    "left_front_99": (1, 0),
    "right_front_99": (1, 1),
    "back_50": (1, 2),
    "left_back_99": (2, 0),
    "right_back_99": (2, 1),
}


@dataclass
class SampledClipFrames:
    """Decoded and preprocessed RGB PIL images for one clip."""

    images: List[Image.Image]
    sampled_frame_indices: List[int]
    total_video_frames: int
    approx_duration_sec: float


def compute_uniform_indices(total_frames: int, num_samples: int) -> List[int]:
    """Pick `num_samples` evenly spaced frame indices spanning [0, total_frames - 1]."""
    if total_frames <= 0:
        return []
    if num_samples <= 0 or total_frames <= num_samples:
        return list(range(total_frames))
    if num_samples == 1:
        return [total_frames // 2]
    lin = np.linspace(0, total_frames - 1, num_samples)
    indices = [int(round(float(x))) for x in lin]
    # Deduplicate while preserving monotonic order
    dedup: List[int] = []
    for idx in indices:
        if not dedup or idx != dedup[-1]:
            dedup.append(idx)
    return dedup


def _crop_stitched_frame(
    stitched_bgr: np.ndarray,
    view_mode: str,
    grid_rows: int = 3,
    grid_cols: int = 3,
    cam_grid: Dict[str, Tuple[int, int]] = DEFAULT_CAM_GRID,
) -> np.ndarray:
    """Extract target camera view(s) from a 3x3 stitched MP4 frame, or pass raw frame through."""
    if view_mode == "raw":
        return stitched_bgr

    h, w = stitched_bgr.shape[:2]
    # Guard: if input video is already a single-camera crop (not 3x3 stitched), return as-is
    if w < 1500 or h < 900:
        return stitched_bgr

    cell_h = h // grid_rows
    cell_w = w // grid_cols

    def _cell(name: str) -> np.ndarray:
        r, c = cam_grid[name]
        return stitched_bgr[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]

    if view_mode == "front_wide":
        return _cell("front_wide_110").copy()

    if view_mode == "front_3cam":
        # Arrange [left_front_99 | front_wide_110 | right_front_99]
        left = _cell("left_front_99")
        center = _cell("front_wide_110")
        right = _cell("right_front_99")
        return np.concatenate([left, center, right], axis=1)

    if view_mode in cam_grid:
        return _cell(view_mode).copy()

    raise ValueError(f"Unsupported view_mode: {view_mode}")


def _resize_keep_aspect(bgr: np.ndarray, target_width: int) -> np.ndarray:
    if target_width <= 0:
        return bgr
    h, w = bgr.shape[:2]
    if w == target_width:
        return bgr
    scale = target_width / float(w)
    new_h = max(28, int(round(h * scale / 28.0)) * 28)
    new_w = max(28, int(round(target_width / 28.0)) * 28)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(bgr, (new_w, new_h), interpolation=interp)


def _stamp_frame_header(bgr: np.ndarray, label: str) -> np.ndarray:
    """Burn a compact top-left timestamp tag so the VLM tracks temporal progression."""
    out = bgr.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    pad = 4
    cv2.rectangle(out, (0, 0), (tw + 2 * pad, th + baseline + 2 * pad), (15, 15, 15), -1)
    cv2.putText(
        out,
        label,
        (pad, th + pad),
        font,
        font_scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )
    return out


def sample_clip_frames(
    video_path: str,
    num_frames: int = 10,
    view_mode: str = "front_wide",
    target_width: int = 672,
    assumed_hz: float = 2.0,
    burn_timestamp: bool = True,
) -> SampledClipFrames:
    """Decode `num_frames` uniformly spaced frames from a clip MP4 in one sequential pass.

    Note: Container header FPS on these virtual_camera_2hz MP4s is often 25.0 even though
    frames are recorded at 2Hz (~40 frames = 20s). We therefore sample strictly by frame index.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")

    try:
        reported_total = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        if reported_total > 0:
            wanted = compute_uniform_indices(reported_total, num_frames)
            wanted_set = set(wanted)
            max_wanted = wanted[-1]
            raw_frames: Dict[int, np.ndarray] = {}
            cur_idx = 0
            while cur_idx <= max_wanted:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if cur_idx in wanted_set:
                    raw_frames[cur_idx] = frame
                cur_idx += 1
            actual_total = max(reported_total, cur_idx)
            # Handle rare container metadata mismatch where actual stream is shorter
            if len(raw_frames) < max(1, len(wanted) // 2) and cur_idx > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                all_frames: List[np.ndarray] = []
                while True:
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    all_frames.append(frame)
                actual_total = len(all_frames)
                wanted = compute_uniform_indices(actual_total, num_frames)
                raw_frames = {i: all_frames[i] for i in wanted}
        else:
            all_frames = []
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                all_frames.append(frame)
            actual_total = len(all_frames)
            wanted = compute_uniform_indices(actual_total, num_frames)
            raw_frames = {i: all_frames[i] for i in wanted}
    finally:
        cap.release()

    if not raw_frames:
        raise RuntimeError(f"Decoded zero frames from video: {video_path}")

    ordered_indices = sorted(raw_frames.keys())
    images: List[Image.Image] = []
    n_sel = len(ordered_indices)
    for rank, fidx in enumerate(ordered_indices, start=1):
        cropped = _crop_stitched_frame(raw_frames[fidx], view_mode=view_mode)
        resized = _resize_keep_aspect(cropped, target_width=target_width)
        if burn_timestamp:
            sec = fidx / max(assumed_hz, 1e-6)
            label = f"F{rank:02d}/{n_sel:02d} idx={fidx:02d} t={sec:04.1f}s"
            resized = _stamp_frame_header(resized, label)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(rgb))

    approx_duration = max(0.0, (actual_total - 1) / max(assumed_hz, 1e-6))
    return SampledClipFrames(
        images=images,
        sampled_frame_indices=ordered_indices,
        total_video_frames=actual_total,
        approx_duration_sec=round(approx_duration, 2),
    )
