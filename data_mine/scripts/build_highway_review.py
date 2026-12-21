#!/usr/bin/env python3
"""Build a scenario review batch from clip tags and matched LMDB indexes."""
import argparse
import errno
import html
import json
import os
import pickle
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

import av
import cv2
import numpy as np

from gen_html.build_check_html import build_check_html
from filter_highway_map import full_video_event_frames
from highway_scan import KINDS
from filter_roundabout_map import (DEFAULT_SMOOTHING_SECONDS, EVENT_DEFAULTS, METHOD_ORDER,
                                   detect_roundabout_event, excluded_by_summary, map_sources,
                                   polyline_points, read_heading_motion, video_capture_rate)
from render_gt_bev import LMDBClipDataset, _ego2global, _ego_annos, _polyline_xy, plt
from serve_highway_review import serve_review

ANCHORS = (("start_frame", "事件起点"), ("key_frame", "事件关键帧"), ("end_frame", "事件终点"))
VIDEO_ROOT = Path("/mnt/data/dataset/upm_lmdb")
DEFAULT_SCENARIO_NAME = "高速直行"
ROUNDABOUT_MAP_LABELS = {"centerline_cycle": "中心线拓扑成环", "closed_boundary": "路沿或车道线闭合成环",
                          "concentric_arcs": "相邻同心圆弧"}
ROUNDABOUT_EVENT_STATUS = {"matched": "已定位起点和终点", "no_entry": "未检测到进入",
                           "no_exit": "已找到起点，终点未检测到", "invalid_motion": "位姿不可用"}
HIGHWAY_ROAD_CLASSES = {"straight": "直道", "gentle_curve": "缓弯", "sharp_curve": "急弯"}
LANE_CHANGE_CLASSES = {
    "single_left_lane_change": "单次左变道",
    "single_right_lane_change": "单次右变道",
    "same_direction_lane_change": "同向连续变道",
    "return_lane_change": "往返变道",
}
LANE_CHANGE_GROUPS = dict(LANE_CHANGE_CLASSES, lane_crossing="地图跨线", trajectory_candidate="轨迹待复核")
LANE_CHANGE_STATUSES = {
    "lane_crossing": "轨迹跨越地图车道线",
    "lane_crossing_unconfirmed": "轨迹横移，地图未确认跨线",
    "no_usable_lane_geometry": "轨迹横移，缺少可用车道线",
}

PAPER_CSS = """/* review paper theme */
*{box-sizing:border-box}
body{margin:0;background:#fbfbf9;color:#1a1f29;font:16px/1.75 "Noto Sans SC","Source Han Sans SC","PingFang SC","Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}
a{color:#1f5fa8;text-decoration:none}
a:hover{color:#16457e;text-decoration:underline}
header{padding:26px 40px 20px;border-bottom:1px solid #e4e6e9;background:#ffffff}
header>div,header>h1{max-width:960px;margin-left:auto;margin-right:auto}
main{padding:36px 40px 96px;max-width:960px;margin:0 auto;min-width:0}
.crumb{color:#8b919b;font-size:13px;margin-bottom:10px}
.back-btn{display:inline-block;margin-bottom:14px;padding:5px 16px;border-radius:999px;background:#ffffff;border:1px solid #dfe2e6;color:#5c6570;font-size:13px}
.back-btn:hover{color:#1f5fa8;border-color:#1f5fa8;text-decoration:none}
h1{font-family:"Noto Serif SC","Source Han Serif SC",Georgia,"Songti SC",serif;font-size:25px;font-weight:600;margin:0 0 6px;letter-spacing:.01em}
h2{font-size:14px;font-weight:600;margin:38px 0 12px;color:#5c6570;letter-spacing:.1em;padding-bottom:7px;border-bottom:1px solid #e4e6e9}
h3{font-size:15px;font-weight:600;margin:0 0 6px}
p{margin:0 0 10px}
.tag{display:inline-block;padding:3px 11px;border-radius:999px;font-size:12.5px;margin-right:8px;border:1px solid transparent;line-height:1.5}
.ok{background:#e8f4ec;color:#1d7a46;border-color:#bfe0cb}
.bad{background:#fbeae8;color:#b3261e;border-color:#eec9c4}
.muted{background:#f0f1f3;color:#3c434d;border-color:#dfe2e6}
.grid{display:grid;grid-template-columns:150px minmax(0,1fr);border-top:1px solid #e4e6e9;margin:8px 0 6px;background:#ffffff}
.grid>div{padding:11px 16px;border-bottom:1px solid #e4e6e9;line-height:1.7;font-size:15px}
.grid .k{color:#5c6570;font-size:13.5px;border-right:1px solid #e4e6e9;background:#fafaf7}
ul.cards{list-style:none;padding:0;margin:0}
ul.cards li{margin:0 0 10px;padding:15px 20px;background:#ffffff;border:1px solid #e4e6e9;border-radius:8px}
ul.cards li b{font-family:"Noto Serif SC","Source Han Serif SC",Georgia,serif}
video{width:640px;max-width:100%;height:auto;background:#0a0c10;border-radius:4px;display:block}
.vlegend{display:flex;flex-wrap:wrap;gap:10px 20px;align-items:center;margin-top:10px;padding:9px 16px;width:640px;max-width:100%;box-sizing:border-box;border:1px solid #e4e6e9;border-radius:6px;background:#ffffff;font-size:12.5px;color:#5c6570}
.vlegend .sw{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:-1px;margin-right:6px;border:1px solid rgba(26,31,41,.18)}
.vlegend .sw-line{display:inline-block;width:2px;height:11px;background:#1a1f29;vertical-align:-1px;margin:0 7px 0 3px}
img{max-width:100%;display:block}
.placeholder{padding:26px 16px;text-align:center;color:#8b919b;background:#ffffff;border:1px dashed #c9cdd3;border-radius:6px;width:min(860px,100%);box-sizing:border-box}
.sub{color:#8b919b;font-size:13px;margin:8px 0}
nav.pager{display:flex;justify-content:space-between;gap:12px;margin-top:44px;padding-top:16px;border-top:1px solid #e4e6e9;font-size:14px}
.media-card{background:#ffffff;border:1px solid #e4e6e9;border-radius:8px;padding:14px;margin:12px 0;max-width:min(680px,100%)}
.media-card.diag{max-width:100%}
.media-cap{margin:0 0 10px;font-size:13.5px;font-weight:600;color:#5c6570}
.frame-counter{font-size:12.5px;color:#8b919b;margin:8px 2px 0;font-variant-numeric:tabular-nums}
.keyframes{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.kf{margin:0;background:#ffffff;border:1px solid #e4e6e9;border-radius:8px;overflow:hidden}
.kf figcaption{padding:8px 14px;font-size:13px;font-weight:600;color:#5c6570;border-bottom:1px solid #e4e6e9;background:#fafaf7}
.kf img{width:100%;border:none;border-radius:0;background:#0a0c10}
.kf .placeholder{margin:0;border:none;border-radius:0;width:100%}
.report-head{margin:10px 0 30px;padding:0 0 22px;border-bottom:1px solid #e4e6e9}
.report-head .report-kicker{font-size:12.5px;letter-spacing:.14em;color:#8b919b;margin:0 0 8px;font-weight:600}
.report-head h1{font-size:27px}
.report-head dl{display:flex;gap:32px;margin:14px 0 0;font-size:13.5px}
.report-head dl>div{display:flex;gap:8px;align-items:baseline}
.report-head dt{color:#8b919b}
.report-head dd{margin:0;color:#1a1f29;font-variant-numeric:tabular-nums}
.review-form{display:grid;gap:16px;max-width:640px;padding:20px 22px;background:#ffffff;border:1px solid #e4e6e9;border-radius:8px}
.review-form label{display:grid;gap:6px;font-size:13.5px;color:#5c6570}
.review-frames{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
input,select,textarea{font:inherit;font-size:14px;color:#1a1f29;background:#ffffff;border:1px solid #cfd3d9;border-radius:6px;padding:7px 10px}
input:focus,select:focus,textarea:focus{outline:none;border-color:#1f5fa8;box-shadow:0 0 0 3px rgba(31,95,168,.13)}
textarea{width:100%;resize:vertical}
button{font:inherit;font-size:14px;font-weight:600;padding:8px 22px;border:none;border-radius:6px;background:#1f5fa8;color:#ffffff;cursor:pointer}
button:hover{background:#16457e}
button:disabled{background:#c6ccd4;cursor:default}
header{border-top:4px solid #1f5fa8}
header>div,header>h1{max-width:1120px}
main{max-width:1200px}
h2{font-size:17px;color:#243449;letter-spacing:0}
.grid,.report-head,.media-card,.review-form{border:1px solid #dfe5ed;border-radius:12px;background:#fff}
.grid{overflow:hidden}
.grid>div{overflow-wrap:anywhere}
.grid>div:nth-last-child(-n+2){border-bottom:0}
.report-head{padding:20px 24px;background:#f0f5fb}
ul.cards li:hover{border-color:#9eb7d6}
.video-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.media-card{padding:14px;max-width:100%;min-width:0;margin:0}
.media-card video,.media-card.diag img{width:100%}
.video-grid video.event-active{outline:4px solid #22c55e;outline-offset:-4px}
.video-grid.single-player{grid-template-columns:1fr}
.playback-tools{display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:10px 0 0;font-size:13.5px}
.playback-tools button,.playback-tools select{font-size:13.5px}
.kf .placeholder{min-height:84px;display:grid;place-items:center}
nav.pager a{display:inline-block;border:1px solid #dfe5ed;border-radius:8px;background:#fff;padding:6px 12px}
#manual-review .review-form{max-width:none}
.review-form input,.review-form select{width:100%;min-width:0}
.review-form select{max-width:260px}
.review-actions{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
@media (max-width:760px){
  header{padding:20px 20px 16px}
  main{padding:24px 20px 64px}
  .grid{grid-template-columns:1fr}
  .grid>div.k{border:0;padding-bottom:2px}
  .video-grid,.keyframes,.review-frames{grid-template-columns:1fr}
  .report-head dl{flex-wrap:wrap;gap:14px 24px}
}
"""


def _inject_theme(text: str) -> str:
    return re.sub(r"<style>.*?</style>", "<style>\n" + PAPER_CSS + "</style>",
                  text, count=1, flags=re.S)


def _overview_span_badge(clip_id, row, review, playback):
    start = review.get("start_frame")
    end = review.get("end_frame")
    if start is None or end is None:
        return ' <span class="sub">· 待标注</span>'
    rate = (playback.get(clip_id) or (None, None))[1]
    if (start == row.get("start_video_id") and end == row.get("end_video_id")
            and row.get("start_t_sec") is not None and row.get("end_t_sec") is not None):
        start_sec, end_sec = float(row["start_t_sec"]), float(row["end_t_sec"])
    elif rate:
        start_sec, end_sec = start / rate, end / rate
    else:
        start_sec = end_sec = None
    if start_sec is not None and end_sec is not None:
        return f' <span class="sub">· 帧 {start}–{end}（{start_sec:.1f}s–{end_sec:.1f}s）</span>'
    return f' <span class="sub">· 帧 {start}–{end}</span>'


def _overview_stats(rows, playback, scenario_name):
    total = sum(count / rate for count, rate in playback.values())
    generated_at = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M")
    return (
        f'<section class="report-head"><p class="report-kicker">{html.escape(scenario_name)} · 人工复核批次</p>'
        f"<dl><div><dt>样本</dt><dd>{len(rows)}</dd></div>"
        f'<div><dt>总时长</dt><dd>{total:.1f} s</dd></div>'
        f'<div><dt>生成时间</dt><dd>{generated_at}</dd></div></dl></section>'
    )


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def mounted_path(path):
    source = Path(path)
    if source.exists():
        return source
    return VIDEO_ROOT / source.relative_to("/mnt/cpfs_a800_large/dataset")


def write_video(source, target, fast_target, anchors, folder):
    rate = video_capture_rate(source)
    decoder = cv2.VideoCapture(str(source))
    width = int(decoder.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(decoder.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not decoder.isOpened() or min(width, height) < 2:
        decoder.release()
        raise ValueError(f"Cannot decode {source}")
    scale = min(1, 1280 / max(width, height))
    size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
    folder.mkdir(exist_ok=True)
    frame_count = 0
    try:
        # Transcode to local temp files: mp4 muxing needs seekable writes, which
        # object storage mounts (ossfs2) do not support. Copy to the final
        # locations afterwards as whole files.
        with tempfile.TemporaryDirectory(prefix="review-") as temp:
            local_target = Path(temp) / "full.mp4"
            local_fast = Path(temp) / "fast.mp4"
            with ExitStack() as stack:
                encoders = []
                for path, fps in ((local_target, rate), (local_fast, 10)):
                    output = stack.enter_context(av.open(str(path), "w", options={"movflags": "+faststart"}))
                    stream = output.add_stream("libx264", rate=fps)
                    stream.width, stream.height = size
                    stream.pix_fmt = "yuv420p"
                    stream.options = {"preset": "veryfast", "crf": "21"}
                    encoders.append((output, stream))
                while True:
                    ok, frame = decoder.read()
                    if not ok:
                        break
                    if frame_count in anchors:
                        if not cv2.imwrite(str(folder / f"{frame_count}.jpg"), frame):
                            raise OSError(f"Could not save frame {frame_count} from {source}")
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                    for output, stream in encoders:
                        output.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="bgr24")))
                    frame_count += 1
                for output, stream in encoders:
                    output.mux(stream.encode())
            target.parent.mkdir(parents=True, exist_ok=True)
            fast_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_target, target)
            shutil.copyfile(local_fast, fast_target)
    finally:
        decoder.release()
    if not frame_count or any(not 0 <= frame < frame_count for frame in anchors):
        raise ValueError(f"Missing video frames or invalid review anchors for {source}")
    return frame_count, rate


def store_video(source, target):
    """Keep a video file that survives cleanup of its source batch."""
    source = source.resolve(strict=True)
    try:
        os.link(source, target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP, errno.EMLINK):
            raise
        shutil.copyfile(source, target)


def reuse_video(source_batch, clip_id, target, fast_target, anchors, folder, count, rate):
    for directory, path, fps in (("video", target, rate), ("video_10fps", fast_target, 10)):
        source = source_batch / directory / path.name
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            if stream.frames != count or stream.average_rate != fps:
                raise ValueError(f"Unexpected frame count or frame rate in {source}")
        store_video(source, path)
    save_review_anchor_images(target, clip_id, anchors, folder, count)
    return count, rate


def save_review_anchor_images(source, clip_id, anchors, folder, count):
    folder.mkdir(exist_ok=True)
    if anchors:
        decoder = cv2.VideoCapture(str(source))
        try:
            for frame in sorted(anchors):
                if not 0 <= frame < count or not decoder.set(cv2.CAP_PROP_POS_FRAMES, frame):
                    raise ValueError(f"Invalid review anchor {frame} for {clip_id}")
                ok, image = decoder.read()
                if not ok or not cv2.imwrite(str(folder / f"{frame}.jpg"), image):
                    raise OSError(f"Could not save frame {frame} for {clip_id}")
        finally:
            decoder.release()


def read_roundabout_diagnostics(dataset, scene, count, rate, event):
    smoothing = (event.get("rule") or {}).get("smoothing_seconds", DEFAULT_SMOOTHING_SECONDS)
    with dataset.env.begin() as txn:
        motion = read_heading_motion(dataset, txn, scene, count=count, rate=rate,
                                     smoothing_seconds=smoothing)
    if motion is None:
        return None
    return dict(motion, video_start=motion["video_ids"][0] / rate, event=event)


def render_motion(dataset, scene, path, *, highway_straight=True, map_frame_index=None, roundabout=None,
                  map_geometry=None, fps=None):
    start, end = (int(scene[key]) for key in ("start_lmdb_idx", "end_lmdb_idx"))
    indices = roundabout["indices"] if roundabout else np.unique(np.rint(np.linspace(start, end, 21)).astype(int))
    if len(indices) < 2:
        raise ValueError(f"Not enough poses for {scene['clip_id']}")
    anchor = len(indices) // 2
    if type(map_frame_index) is int and start <= map_frame_index <= end:
        indices = np.union1d(indices, [map_frame_index])
        anchor = int(np.searchsorted(indices, map_frame_index))
    map_lines = []
    geometry_lines = []
    geometry_ids = {(arc["category"], instance) for arc in (map_geometry or {}).get("arcs", [])
                    for instance in arc["instance_ids"]}
    colors = {"lane": "#9aa5b1", "curb": "#a16207"}
    with dataset.env.begin() as txn:
        reference = dataset.decode_frame(int(indices[anchor]), txn)
        for obj in _ego_annos(reference):
            category = obj.get("category")
            highlighted = (category, str(obj.get("instance"))) in geometry_ids
            if highlighted or category in colors:
                points = _polyline_xy(obj.get("polyline3d") or [])
                if points is not None:
                    if highlighted:
                        geometry_lines.append(points)
                    else:
                        map_lines.append((category, points))
        if roundabout:
            poses = roundabout["poses"]
            time = roundabout["time"] + roundabout["video_start"]
            heading = np.rad2deg(roundabout["heading"])
            sample_frames = [int(video_id) for video_id in roundabout["video_ids"]]
        else:
            frames = []
            for i, index in enumerate(indices):
                frame = reference if i == anchor else dataset.decode_frame(int(index), txn)
                video = (frame.get("sensor") or {}).get("video_info") or {}
                video_id = video.get("video_id")
                frames.append(int(video_id) if type(video_id) is int and video_id >= 0 else int(index - start))
            poses = np.asarray([_ego2global(reference if i == anchor else dataset.decode_frame(int(index), txn))
                                for i, index in enumerate(indices)])
            duration = (int(scene["end_timestamp_ns"]) - int(scene["start_timestamp_ns"])) / 1e9
            if duration <= 0:
                raise ValueError(f"Invalid timestamps for {scene['clip_id']}")
            time = (indices - start) / (end - start) * duration
            heading = np.rad2deg(np.unwrap(np.arctan2(poses[:, 1, 0], poses[:, 0, 0])))
            sample_frames = frames
    relative = np.linalg.inv(poses[anchor]) @ poses
    xy = relative[:, :2, 3]
    speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) / np.diff(time)

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": .8,
        "axes.titleweight": "normal", "text.color": "#1a1f29", "axes.labelcolor": "#1a1f29",
        "xtick.color": "#5c6570", "ytick.color": "#5c6570",
    })
    fig = plt.figure(figsize=(10, 8.2 if roundabout else 6.1), layout="constrained", facecolor="#ffffff")
    ratios = [1.25, 1, 1] if roundabout else [1.25, 1]
    grid = fig.add_gridspec(len(ratios), 2, height_ratios=ratios)
    path_ax, speed_ax, heading_ax = (fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]),
                                    fig.add_subplot(grid[1, 1]))
    axes = [path_ax, speed_ax, heading_ax]
    if roundabout:
        gradient_ax = fig.add_subplot(grid[2, :])
        axes.append(gradient_ax)
    for axis in axes:
        axis.set_facecolor("white")
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(color="#ececec", linewidth=.7)
        axis.set_axisbelow(True)
    shown = set()
    for category, points in map_lines:
        path_ax.plot(points[:, 0], points[:, 1], color=colors[category], lw=1,
                     alpha=.7, label=category if category not in shown else None)
        shown.add(category)
    for index, points in enumerate(geometry_lines):
        path_ax.plot(*points.T, color="#007d72", lw=2.1, label="Roundabout map evidence" if index == 0 else None)
    path_ax.plot(*xy.T, color="#1d4ed8", linewidth=2, label="Ego path")
    path_ax.scatter(*xy[0], color="#15803d", s=24, label="First pose", zorder=3)
    path_ax.scatter(*xy[-1], color="#dc2626", s=24, label="Last pose", zorder=3)
    path_ax.scatter(*xy[anchor], color="#1a1f29", s=24, label="Reference pose", zorder=3)
    bounds = np.concatenate([xy, *geometry_lines])
    for setter, points in zip((path_ax.set_xlim, path_ax.set_ylim), bounds.T):
        setter(points.min() - 8, points.max() + 8)
    if not highway_straight:
        path_ax.set_aspect("equal", adjustable="box")
    forward_label = "Forward (m) · independent axis scales" if highway_straight else "Forward (m)"
    path_ax.set(xlabel=forward_label, ylabel="Left (m)",
                title="Ego path and map" if shown or geometry_lines else "Ego path · no usable map lines at reference pose")
    path_ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    speed_ax.plot((time[:-1] + time[1:]) / 2, speed, color="#1e40af")
    speed_ax.set(title="Estimated speed", ylabel="m/s")
    relative_heading = heading - heading[0]
    heading_ax.axhline(0, color="#64748b", linewidth=.9, linestyle="--")
    heading_ax.plot(time, relative_heading, color="#7c3aed")
    heading_ax.set(title="Heading relative to first pose", ylabel="Degrees", xlabel="Clip time (s)")
    if roundabout:
        event = roundabout["event"]
        rules = event.get("rule") or {}
        heading_ax.set_title("Heading relative to first pose (smoothed)")
        gradient_ax.stairs(roundabout["gradient"], time, baseline=None, color="#7c3aed")
        if (threshold := rules.get("enter_gradient")) is not None:
            gradient_ax.axhline(threshold, color="#a16207", linestyle="--", label="Entry threshold")
        if (exit_threshold := rules.get("exit_gradient")) is not None and exit_threshold != threshold:
            gradient_ax.axhline(exit_threshold, color="#15803d", linestyle=":", label="Exit threshold")
        if (drop := event.get("gradient_drop_sec")) is not None:
            gradient_ax.axvline(drop, color="#007d72", linestyle=":", label="Exit threshold reached")
        gradient_ax.set(title="Absolute heading gradient by distance", ylabel="rad/m", xlabel="Clip time (s)")
        if gradient_ax.get_legend_handles_labels()[0]:
            gradient_ax.legend(frameon=False)
        start_sec, end_sec = (event.get(key) for key in ("start_video_time_sec", "end_video_time_sec"))
        if start_sec is not None and end_sec is not None:
            for axis in (speed_ax, heading_ax, gradient_ax):
                axis.axvspan(start_sec, end_sec, color="#22c55e", alpha=.10)
    if highway_straight:
        speed_ax.set_ylim(speed[0] - 20, speed[0] + 20)
        heading_limit = 8
        heading_ax.set(yticks=range(-heading_limit, heading_limit + 1, 4), ylim=(-heading_limit, heading_limit))
        below = relative_heading < -heading_limit
        above = relative_heading > heading_limit
        if below.any() or above.any():
            for outside, boundary, marker in ((below, -heading_limit, "v"), (above, heading_limit, "^")):
                heading_ax.scatter(time[outside], np.full(outside.sum(), boundary),
                                   color="#b3261e", marker=marker, s=30, clip_on=False, zorder=4)
            heading_ax.set_title(
                f"Heading relative to first pose\n"
                f"Actual min {relative_heading.min():+.2f}° / max {relative_heading.max():+.2f}°"
            )
    fig.savefig(path, dpi=200)
    plt.close(fig)
    if roundabout:
        sample_xy = poses[:, :2, 3] - poses[0, :2, 3]
        sample_time = roundabout["time"] + roundabout["video_start"]
        sample_heading = heading
        sample_fps = roundabout["video_rate_fps"]
    else:
        sample_xy = xy - xy[0]
        sample_time = time
        sample_heading = heading - heading[0]
        sample_fps = fps
    samples = [{"frame": int(frame), "t_sec": round(float(t), 3), "x": round(float(x), 3),
                "y": round(float(y), 3), "heading_deg": round(float(h), 3)}
               for frame, t, (x, y), h in zip(sample_frames, sample_time, sample_xy, sample_heading)]
    return {"fps": sample_fps, "samples": samples}


def load_scenes(index_dir, clip_ids, map_references=None):
    matches = {}
    for path in sorted(index_dir.glob("*_scene_index.json")):
        index = json.loads(path.read_text())
        for scene in index["scenes"]:
            clip_id = scene["clip_id"]
            if clip_id in clip_ids:
                reference = (map_references or {}).get(clip_id)
                if reference and (path.name != reference["scene_index"] or
                                  scene["start_lmdb_idx"] != reference["lmdb_frame_index"] - reference["clip_lmdb_frame_offset"]):
                    continue
                matches.setdefault(clip_id, (index["lmdb_dir"], scene))
    if missing := clip_ids - matches.keys():
        raise ValueError(f"Candidates missing from scene indexes: {sorted(missing)}")
    return matches


def apply_lane_change_events(path, candidates):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or payload.get("frame_index_base") != 0:
        raise ValueError(f"Expected lane-change events schema 1 with zero-based video frames in {path}")
    clips = payload["clips"]
    for row in candidates:
        clip_id = row["clip_id"]
        if clip_id not in clips:
            raise ValueError(f"No lane-change event entry for {clip_id} in {path}")
        evidence = clips[clip_id]
        event = evidence["event"]
        first, last = (event[key] for key in ("start_frame", "end_frame"))
        if type(first) is not int or type(last) is not int or not 0 <= first < last:
            raise ValueError(f"Invalid event interval for {clip_id} in {path}")
        for key in ("key_frame", "crossing_frame"):
            frame = event.get(key)
            if frame is not None and (type(frame) is not int or not first <= frame <= last):
                raise ValueError(f"Invalid {key} for {clip_id} in {path}")
        row["lane_change_evidence"] = evidence
        row.pop("map_evidence", None)
        if "map_evidence" in evidence:
            row["map_evidence"] = evidence["map_evidence"]


def apply_roundabout_events(path, candidates, *, allow_missing=False):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("scenario") != "roundabout" or payload.get("schema_version") != 1 or payload.get("frame_index_base") != 0:
        raise ValueError(f"Expected roundabout events schema 1 with zero-based video frames in {path}")
    clips = payload["clips"]
    for row in candidates:
        clip_id = row["clip_id"]
        if clip_id not in clips:
            if allow_missing:
                continue
            raise ValueError(f"No roundabout event entry for {clip_id} in {path}")
        event = clips[clip_id]
        start, end = (event.get(key) for key in ("start_frame", "end_frame"))
        if any(type(frame) is not int or frame < 0 for frame in (start, end) if frame is not None):
            raise ValueError(f"Invalid roundabout frame for {clip_id} in {path}")
        if end is not None and (start is None or end < start):
            raise ValueError(f"Invalid roundabout event interval for {clip_id} in {path}")
        row["roundabout_evidence"] = dict(event, rule=payload["rule"])


def has_passed_roundabout_screening(row):
    # Map-first outputs are already final: they carry the geometry match and its event.
    if bool(row.get("roundabout_map_evidence") and row.get("roundabout_evidence")):
        return True
    screening = row.get("roundabout_screening") or {}
    # Earlier filter outputs already carry both evidence records only for passing clips.
    return (screening.get("status", "passed") == "passed" and
            bool(row.get("roundabout_filter_evidence") and row.get("roundabout_map_evidence")))


def lane_change_review(row):
    evidence = row["lane_change_evidence"]
    event = evidence.get("event")
    maneuver_type = evidence.get("maneuver_type")
    directions = {"left": "向左", "right": "向右"}
    if maneuver_type in LANE_CHANGE_CLASSES:
        first, last, key = (event[key] for key in ("start_frame", "end_frame", "key_frame"))
        row["sub_type"] = maneuver_type
        sequence = " → ".join(directions[direction] for direction in evidence["directions"])
        row["reason"] = f"{LANE_CHANGE_CLASSES[maneuver_type]} · {sequence}"
        details = [
            {"k": "动作方向", "v": sequence},
            {"k": "估计变道次数", "v": evidence["estimated_lane_changes"]},
            {"k": "变道事件时长", "v": f"{event['duration_sec']:.1f} 秒"},
        ]
        for i, move in enumerate(evidence["maneuvers"], 1):
            details.append({
                "k": f"横移动作 {i}",
                "v": (f"{directions[move['direction']]} {abs(move['signed_lateral_offset_m']):.2f} m · "
                      f"帧 {move['start_frame']}–{move['end_frame']} · "
                      f"峰值相对航向 {move['peak_relative_heading_deg']:.2f}°"),
            })
        return {"start_frame": first, "key_frame": key, "end_frame": last}, details
    if event:
        first, last, crossing = (event[key] for key in ("start_frame", "end_frame", "crossing_frame"))
    else:
        first, last = (evidence[key] for key in ("start_video_id", "end_video_id"))
        crossing = (evidence.get("map_evidence") or {}).get("crossing_video_id")
    direction = directions[evidence["direction"]]
    status = evidence["status"]
    group = "lane_crossing" if status == "lane_crossing" else "trajectory_candidate"
    offset = abs(evidence["signed_lateral_offset_m"])
    row["sub_type"] = group
    row["reason"] = f"{LANE_CHANGE_STATUSES[status]} · {direction}横移 {offset:.2f} m"
    details = [
        {"k": "几何方向", "v": direction},
        {"k": "分析窗口", "v": f"{evidence['duration_sec']:.1f} 秒 · 横移 {offset:.2f} m"},
    ]
    if event:
        details.append({"k": "变道事件时长" if status == "lane_crossing" else "横移候选时长",
                        "v": f"{event['duration_sec']:.1f} 秒"})
    if crossing is not None:
        crossing_frames = (event or {}).get("crossing_frames") or [crossing]
        details.append({"k": "过线采样帧", "v": " / ".join(map(str, crossing_frames))})
    return {
        "start_frame": first,
        "key_frame": crossing if crossing is not None else (first + last) // 2,
        "end_frame": last,
    }, details


def prepare_review_clip(item, *, output, highway_straight, is_roundabout, scenario_name, reuse_from):
    row, review, (lmdb_path, scene) = item
    clip_id = row["clip_id"]
    for directory in ("video", "video_10fps", "diagnostics", "anchors", "trajectory"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    lane_change = row.get("lane_change_evidence")
    full_clip = highway_straight and not (lane_change or is_roundabout)
    motion = row.get("motion_evidence") if highway_straight else None
    details = []
    if lane_change:
        inferred, details = lane_change_review(row)
        review = dict(inferred, **review)
    elif is_roundabout and has_passed_roundabout_screening(row):
        row["reason"] = "通过全片航向梯度和环岛地图几何筛选。"
    elif is_roundabout:
        row["reason"] = "视频标签命中环岛，尚无终筛通过记录。"
    elif motion and motion.get("road_class") in HIGHWAY_ROAD_CLASSES:
        road_class = motion["road_class"]
        row["sub_type"] = road_class
        filters = "地图和速度" if row.get("map_evidence") else "速度和航向"
        row["reason"] = f"通过{filters}筛选，轨迹主标签为{HIGHWAY_ROAD_CLASSES[road_class]}。"
        distances = motion.get("distance_m_by_road_class") or {}
        details = [
            {"k": "峰值速度", "v": f"{motion['max_speed_mps']:.2f} m/s"},
            {"k": "各类路段里程", "v": " / ".join(
                f"{label} {distances.get(key, 0):.1f} m"
                for key, label in HIGHWAY_ROAD_CLASSES.items())},
        ]
    else:
        row["reason"] = f"标签粗筛命中{scenario_name}。"
    source = mounted_path(row["video_path"])
    rate = video_capture_rate(source)
    count = row.get("total_video_frames")
    if (is_roundabout or reuse_from) and (type(count) is not int or count < 1):
        raise ValueError(f"Missing positive video frame count for {clip_id}")
    map_frame_index = None
    map_geometry = row.get("roundabout_map_evidence")
    if lane_change or motion or not highway_straight:
        map_frame_index = (map_geometry or row.get("map_evidence") or {}).get("lmdb_frame_index")
        if lane_change and map_frame_index is None:
            map_frame_index = (lane_change["start_lmdb_idx"] + lane_change["end_lmdb_idx"]) // 2
    dataset = LMDBClipDataset(str(mounted_path(lmdb_path)), readahead=bool(lane_change) or is_roundabout)
    try:
        roundabout = None
        if is_roundabout:
            event = row.get("roundabout_evidence") or {}
            stored_frames = {key: event.get(key, row.get(field))
                             for key, field in (("start_frame", "start_video_id"), ("end_frame", "end_video_id"))}
            review = dict(stored_frames, **review)
            status = {"matched": "已找到起点和终点", "no_entry": "起点和终点待标注",
                      "no_exit": "已找到起点，终点待标注", "invalid_motion": "位姿或视频帧对齐不可用"}
            details.append({"k": "环岛区间检测", "v": status.get(event.get("status"), "筛选结果未提供事件状态")})
            roundabout = read_roundabout_diagnostics(dataset, scene, count, rate, event)
            if map_geometry:
                labels = {"centerline_cycle": "中心线拓扑成环", "closed_boundary": "路沿或车道线闭合成环",
                          "concentric_arcs": "两条相邻的同心圆弧"}
                radii = " / ".join(f"{arc['radius_m']:.1f} m" for arc in map_geometry["arcs"])
                details.append({"k": "环岛地图证据", "v": f"{labels[map_geometry['method']]} · 拟合半径 {radii}"})
        trajectory = render_motion(dataset, scene, output / "diagnostics" / f"{clip_id}.png",
                                   highway_straight=highway_straight or bool(lane_change),
                                   map_frame_index=map_frame_index, roundabout=roundabout,
                                   map_geometry=map_geometry, fps=rate)
    finally:
        dataset.close()

    anchors = {review[key] for key, _ in ANCHORS
               if (not full_clip or key == "key_frame") and review.get(key) is not None}
    if any(type(frame) is not int for frame in anchors):
        raise ValueError(f"Review anchors must be integer frame indices for {clip_id}")
    target = output / "video" / f"{clip_id}.mp4"
    fast_target = output / "video_10fps" / target.name
    folder = output / "anchors" / clip_id
    if reuse_from:
        count, rate = reuse_video(reuse_from, clip_id, target, fast_target, anchors, folder, count, rate)
    else:
        decoded_count, rate = write_video(source, target, fast_target, anchors, folder)
        if is_roundabout and decoded_count != count:
            raise ValueError(f"Video frame count changed for {clip_id}: expected {count}, got {decoded_count}")
        count = decoded_count
    if full_clip:
        frames = full_video_event_frames(count)
        review = dict(review, **frames)
        save_review_anchor_images(target, clip_id, set(frames.values()) - anchors, folder, count)
    if trajectory:
        trajectory.update(schema_version=1, fps=rate,
                          anchors={key: review.get(key) for key, _ in ANCHORS})
        (output / "trajectory" / f"{clip_id}.json").write_text(
            json.dumps(trajectory, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    row["scene_token_display"] = row["scene_token"]
    row["scene_token"] = clip_id
    row["event_frames"] = {key: review.get(key) for key, _ in ANCHORS}
    row["display_extra"] = [
        {"k": "场景", "v": row["scene_token_display"]},
        *details,
        {"k": "上游标签" if lane_change else "标签",
         "v": " / ".join(row["road_type"] + row["road_structure"] + row["ego_maneuver"])},
        {"k": "画面证据", "v": row.get("visual_evidence", "")},
        {"k": "回放", "v": f"{count} 帧 · 采集帧率版 {rate} fps / {count / rate:.1f} 秒 · 10 fps 版 {count / 10:.1f} 秒"},
        {"k": "人工结论", "v": {"pass": "通过", "reject": "不通过", "uncertain": "待确认"}.get(review.get("verdict"), "待审核")},
    ]
    if is_roundabout or (review.get("start_frame") is not None and review.get("end_frame") is not None):
        row.update(start_video_id=review.get("start_frame"), end_video_id=review.get("end_frame"))
    return row, review, count, rate


def paint_map_evidence(dataset, scene, evidence, target):
    frame_index = evidence["lmdb_frame_index"]
    with dataset.env.begin() as txn:
        frame = dataset.decode_frame(frame_index, txn)
        features = next((items for source, _, items in map_sources(frame) if source == evidence["map_source"]), None)
        if features is None:
            raise ValueError(f"Map evidence source missing for {scene['clip_id']} at LMDB frame {frame_index}")
        try:
            reference = _ego2global(frame)
        except (KeyError, TypeError, ValueError):
            reference = np.empty((0, 0))
        trace = []
        trace_frames = []
        if reference.shape == (4, 4) and np.isfinite(reference).all():
            start, end = (scene[key] for key in ("start_lmdb_idx", "end_lmdb_idx"))
            for index in sorted({start, (start + end) // 2, end, frame_index}):
                sample = frame if index == frame_index else dataset.decode_frame(index, txn)
                try:
                    pose = _ego2global(sample)
                except (KeyError, TypeError, ValueError):
                    continue
                if pose.shape == (4, 4) and np.isfinite(pose).all():
                    video = (sample.get("sensor") or {}).get("video_info") or {}
                    video_id = video.get("video_id")
                    frame_id = int(video_id) if type(video_id) is int and video_id >= 0 else int(index - start)
                    trace.append(((pose[:3, 3] - reference[:3, 3]) @ reference[:3, :3])[:2])
                    trace_frames.append(frame_id)
    geometry_ids = {(arc["category"], instance) for arc in evidence["arcs"] for instance in arc["instance_ids"]}
    colors = {"lane": "#aeb9c7", "curb": "#bb853e", "centerline": "#90b8a8"}
    lines, highlighted = [], []
    for feature in features:
        if not isinstance(feature, dict) or feature.get("category") not in colors:
            continue
        points = polyline_points(feature)
        if points is not None:
            category = feature["category"]
            if (category, str(feature.get("instance"))) in geometry_ids:
                highlighted.append(points)
            else:
                lines.append((points, colors[category]))
    if geometry_ids and not highlighted:
        raise ValueError(f"Map evidence lines missing for {scene['clip_id']} at LMDB frame {frame_index}")
    fig, axis = plt.subplots(figsize=(8.5, 5.4), layout="constrained")
    try:
        for points, color in lines:
            axis.plot(*points.T, color=color, lw=.8)
        for i, points in enumerate(highlighted):
            axis.plot(*points.T, color="#007d72", lw=2, label="Map evidence" if i == 0 else None)
        if trace:
            axis.plot(*np.asarray(trace).T, color="#1d4ed8", lw=1.5, linestyle="--", label="Sampled ego path")
        axis.scatter([0], [0], color="#1a1f29", s=24, zorder=5, label="Ego at evidence frame")
        centers = [arc["center_ego_xy_m"] for arc in evidence["arcs"]]
        bounds = np.vstack([np.zeros((1, 2)), np.asarray(centers), *highlighted])
        axis.set(xlim=(bounds[:, 0].min() - 8, bounds[:, 0].max() + 8),
                 ylim=(bounds[:, 1].min() - 8, bounds[:, 1].max() + 8), xlabel="Forward (m)", ylabel="Left (m)",
                 title=f"Map evidence at LMDB frame {frame_index}")
        axis.set_aspect("equal", adjustable="box")
        axis.grid(alpha=.18)
        axis.legend(frameon=False, loc="best")
        fig.savefig(target, dpi=120)
    finally:
        plt.close(fig)
    return list(zip(trace_frames, trace)), (frame.get("sensor") or {}).get("video_info") or {}


def prepare_map_review_clip(item, *, output):
    row, review, (lmdb_path, scene) = item
    clip_id = row["clip_id"]
    evidence = row["roundabout_map_evidence"]
    event = row.get("roundabout_evidence") or {}
    dataset = LMDBClipDataset(str(mounted_path(lmdb_path)), readahead=True)
    try:
        trace, map_video = paint_map_evidence(dataset, scene, evidence, output / "diagnostics" / f"{clip_id}.png")
    finally:
        dataset.close()
    source = mounted_path(row["video_path"])
    map_path = map_video.get("video_path")
    alternate = False
    if map_path and Path(map_path).name != source.name and not any(event.get(key) is not None for key, _ in ANCHORS):
        candidate = mounted_path(map_path)
        if candidate.is_file():
            source = candidate
            alternate = True
    capture_rate = video_capture_rate(source)
    count = row["total_video_frames"]
    with av.open(str(source)) as video:
        stream = video.streams.video[0]
        if (not stream.frames or (not alternate and stream.frames != count) or
                stream.codec_context.name != "h264" or not stream.average_rate):
            raise ValueError(f"Unexpected source video for {clip_id}")
        row["video_container_fps"] = float(stream.average_rate)
        if alternate:
            row.update(video_path=map_path, total_video_frames=stream.frames,
                       approx_duration_sec=stream.frames / capture_rate)
            count = stream.frames
    target = output / "video" / f"{clip_id}.mp4"
    store_video(source, target)
    match_frame = map_video.get("video_id")
    row["map_video_frame"] = None
    if map_path and Path(map_path).name == source.name and match_frame is not None:
        match_frame = int(match_frame)
        if 0 <= match_frame < count:
            row["map_video_frame"] = match_frame
    review = dict({key: event.get(key) for key, _ in ANCHORS}, **review)
    anchors = {review[key] for key, _ in ANCHORS if review.get(key) is not None}
    if any(type(frame) is not int for frame in anchors):
        raise ValueError(f"Review anchors must be integer frame indices for {clip_id}")
    save_review_anchor_images(target, clip_id, anchors, output / "anchors" / clip_id, count)
    origin = trace[0][1] if trace else None
    samples = [{"frame": int(frame_id), "t_sec": round(float(frame_id) / capture_rate, 3),
                "x": round(float(point[0] - (origin[0] if origin is not None else 0.0)), 3),
                "y": round(float(point[1] - (origin[1] if origin is not None else 0.0)), 3),
                "heading_deg": None} for frame_id, point in trace]
    trajectory = {"schema_version": 1, "fps": capture_rate,
                  "anchors": {key: review.get(key) for key, _ in ANCHORS}, "samples": samples}
    (output / "trajectory" / f"{clip_id}.json").write_text(
        json.dumps(trajectory, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    row["event_frames"] = {key: review.get(key) for key, _ in ANCHORS}
    row.update(start_video_id=review.get("start_frame"), end_video_id=review.get("end_frame"))
    row["sub_type"] = evidence["method"]
    row["reason"] = ROUNDABOUT_MAP_LABELS[evidence["method"]]
    row["scene_token_display"] = row["scene_token"]
    row["scene_token"] = clip_id
    radii = " / ".join(f"{arc['radius_m']:.1f} m" for arc in evidence["arcs"])
    row["display_extra"] = [
        {"k": "场景", "v": row["scene_token_display"]},
        {"k": "地图字段", "v": evidence["map_source"]},
        {"k": "地图命中", "v": f"LMDB 帧 {evidence['lmdb_frame_index']} · 拟合半径 {radii}"},
        {"k": "环岛区间", "v": ROUNDABOUT_EVENT_STATUS.get(event.get("status"), "待终筛")},
        {"k": "数据分片", "v": evidence["scene_index"]},
        {"k": "视觉环岛标签", "v": "有" if row.get("has_visual_roundabout_tag") else "无"},
        {"k": "上游标签", "v": " / ".join((row.get("road_type") or []) + (row.get("road_structure") or [])
                                            + (row.get("ego_maneuver") or []))},
        {"k": "回放", "v": f"{count} 帧 · 采集帧率 {capture_rate} fps · {count / capture_rate:.1f} 秒"},
    ]
    return row, review, count, capture_rate


def playback_html(count, rate, anchors, *, container_rate=None, map_frame=None, defer_media=False):
    start, end = (anchors.get(key) for key in ("start_frame", "end_frame"))
    start_attr, end_attr = ("" if value is None else value for value in (start, end))
    players = []
    streams = ((rate, "check_video.mp4", f"采集帧率（{rate} fps）"), (10, "check_video_10fps.mp4", "10 fps"))
    controls = ""
    grid_class = "video-grid"
    if container_rate is not None:
        streams = ((container_rate, "check_video.mp4", "源视频"),)
        grid_class += " single-player"
        seek_button = "" if map_frame is None else f'<button type="button" data-map-frame="{map_frame}">跳到地图命中帧</button>'
        controls = (f'<div class="playback-tools"><label>播放速度 <select data-capture-rate="{rate}">'
                    f'<option value="{rate}">采集帧率（{rate} fps）</option><option value="10">10 fps</option></select>'
                    f'</label>{seek_button}</div>')
    for fps, source, caption in streams:
        src_attr = "" if defer_media else f' src="{source}"'
        hidden_attr = " hidden" if defer_media else ""
        players.append(
            f'<figure class="media-card"><figcaption class="media-cap">检查视频 · {caption}</figcaption>'
            f'<video data-fps="{fps}"{src_attr} controls playsinline preload="metadata"{hidden_attr}></video>'
            f'<p class="frame-counter">当前帧 0</p>{controls}</figure>'
        )
    return (
        f'<h2>检查视频</h2><div class="{grid_class}" data-last-frame="{count - 1}" '
        f'data-event-start="{start_attr}" data-event-end="{end_attr}">{"".join(players)}</div>'
        """<script>
        const grid = document.querySelector('.video-grid');
        const last = Number(grid.dataset.lastFrame);
        let start = grid.dataset.eventStart === '' ? null : Number(grid.dataset.eventStart);
        let end = grid.dataset.eventEnd === '' ? null : Number(grid.dataset.eventEnd);
        const videos = [...grid.querySelectorAll('video[data-fps]')];
        const speed = grid.querySelector('select[data-capture-rate]');
        if (speed) {
            const player = videos[0];
            const setSpeed = () => {
                const ratio = Number(speed.value) / Number(player.dataset.fps);
                player.defaultPlaybackRate = ratio;
                player.playbackRate = ratio;
            };
            player.addEventListener('loadedmetadata', setSpeed);
            speed.addEventListener('change', setSpeed);
            const jump = grid.querySelector('button[data-map-frame]');
            jump?.addEventListener('click', () => {
                const time = (Number(jump.dataset.mapFrame) + 0.001) / Number(player.dataset.fps);
                player.currentTime = time;
            });
        }
        function showFrame(player, mediaTime = player.currentTime) {
            const frame = Math.min(last, Math.floor(mediaTime * Number(player.dataset.fps) + 0.00001));
            player.nextElementSibling.textContent = `当前帧 ${frame} / ${last}`;
            const hasSpan = Number.isInteger(start) && Number.isInteger(end) && start <= end;
            player.classList.toggle('event-active', hasSpan && frame >= start && frame <= end);
        }
        for (const player of videos) {
            for (const event of ['timeupdate', 'seeked', 'loadedmetadata', 'pause']) {
                player.addEventListener(event, () => showFrame(player));
            }
            player.addEventListener('play', () => {
                for (const other of videos) if (other !== player) other.pause();
            });
            if ('requestVideoFrameCallback' in player) {
                const update = (_, frame) => {
                    showFrame(player, frame.mediaTime);
                    player.requestVideoFrameCallback(update);
                };
                player.requestVideoFrameCallback(update);
            }
            showFrame(player);
        }
        document.addEventListener('review-span-change', ({detail}) => {
            start = detail.start;
            end = detail.end;
            videos.forEach(player => showFrame(player));
        });
        </script>"""
    )


def render_review_html(out, report, candidates, reviews, effective_reviews, playback, source_video, *,
                       scenario_name, map_evidence_review=False, include_unconfirmed_roundabouts=False,
                       copy_media=False):
    is_roundabout = scenario_name.lower() in {"环岛", "roundabout"}
    highway_straight = scenario_name == DEFAULT_SCENARIO_NAME
    report_name = f"{scenario_name}候选" if include_unconfirmed_roundabouts else scenario_name
    if map_evidence_review:
        report_name = "环岛地图证据候选"
    unconfirmed_clips = {r["clip_id"] for r in candidates if is_roundabout and not has_passed_roundabout_screening(r)}
    lane_rows = {r["clip_id"]: r["lane_change_evidence"] for r in candidates if r.get("lane_change_evidence")}
    subtype_labels = dict(LANE_CHANGE_GROUPS) if lane_rows else {}
    if map_evidence_review:
        subtype_labels.update(ROUNDABOUT_MAP_LABELS)
    if highway_straight and any(r.get("motion_evidence") for r in candidates):
        subtype_labels.update(HIGHWAY_ROAD_CLASSES)
    labels = None
    if subtype_labels:
        labels = out / "labels.json"
        labels.write_text(json.dumps({"subtype_labels": subtype_labels}, ensure_ascii=False), encoding="utf-8")
    build_check_html(out / "batch.jsonl", report, f"{report_name}人工复核", [out / "video"],
                     [out / "diagnostics"], extra_labels_json=labels, keep_all=True, copy_media=copy_media)
    diagnostic_note = "运动趋势基于 LMDB 采样位姿。轨迹图叠加参考帧可用的车道线和路缘线。"
    if highway_straight or lane_rows:
        diagnostic_note += "航向角图以红色三角标记超出 ±8° 的采样点。"
    if is_roundabout:
        diagnostic_note += "环岛判定使用平滑后的相对航向角，并以行驶距离计算绝对梯度。"
        if any(row.get("roundabout_map_evidence") for row in candidates):
            diagnostic_note += "轨迹图中的青绿色折线标出支持筛选的地图证据。"
    if map_evidence_review:
        diagnostic_note = "青绿色折线标出地图命中的几何要素，蓝色虚线连接片段内抽样位姿。"
    diagram_caption = "地图命中帧俯视图" if map_evidence_review else "运动诊断图"
    pages = {page.parent.name.partition("_")[2]: page for page in report.glob("kept/*/*/conclusion.html")}
    for clip_id in playback:
        page = pages[clip_id]
        figures = []
        for key, label in ANCHORS:
            lane_change = lane_rows.get(clip_id)
            if lane_change and key not in reviews.get(clip_id, {}):
                classified = lane_change.get("maneuver_type") in LANE_CHANGE_CLASSES
                crossing = lane_change["status"] == "lane_crossing"
                window = "分析窗口"
                if lane_change.get("event"):
                    window = "变道事件" if classified or crossing else "横移候选"
                key_label = "轨迹关键帧" if classified else ("过线采样帧" if crossing else window + "中点")
                label = {
                    "start_frame": window + "起点",
                    "key_frame": key_label,
                    "end_frame": window + "终点",
                }[key]
            frame = effective_reviews[clip_id].get(key)
            content = '<div class="placeholder">待标注</div>'
            if frame is not None:
                target = page.parent / f"{key}.jpg"
                source = out / "anchors" / clip_id / f"{frame}.jpg"
                if source.is_file():
                    shutil.copy2(source, target)
                content = f'<img src="{target.name}" alt="{html.escape(label)} · 帧 {frame}">'
            frame_label = "" if frame is None else f" · 帧 {frame}"
            figures.append(f'<figure class="kf"><figcaption>{html.escape(label)}{frame_label}</figcaption>{content}</figure>')
        text = page.read_text(encoding="utf-8")
        if clip_id in lane_rows:
            text = text.replace('<span class="tag ok">保留</span>', "")
        if map_evidence_review:
            text = text.replace('<span class="tag ok">保留</span>', '<span class="tag muted">地图证据</span>')
        elif clip_id in unconfirmed_clips:
            text = text.replace('<span class="tag ok">保留</span>', '<span class="tag muted">粗筛候选</span>')
        start = text.index('<h2>检查视频</h2>')
        end = text.index('<h2>诊断图</h2>', start)
        count, rate = playback[clip_id]
        if not map_evidence_review:
            shutil.copy2(out / "video_10fps" / f"{clip_id}.mp4", page.parent / "check_video_10fps.mp4")
        text = (text[:start] + playback_html(count, rate, effective_reviews[clip_id], **source_video.get(clip_id, {}))
                + '<h2>关键帧</h2><div class="keyframes">' + "".join(figures) + "</div>" + text[end:])
        text = text.replace('融合结论', '粗筛结论').replace('Stage2摘要', '上游场景摘要')
        text = text.replace('<h2>诊断图</h2>', f'<h2>诊断图</h2><p class="sub">{diagnostic_note}</p>'
                            f'<figure class="media-card diag"><figcaption class="media-cap">{diagram_caption}</figcaption>')
        text = text.replace('<img src="diag.png" alt="diag">', f'<img src="diag.png" alt="{diagram_caption}"></figure>')
        text = text.replace('<div class="k">span</div><div>—</div>',
                            '<div class="k">span</div><div>待人工标注</div>')
        text = text.replace('<div class="k">span</div>', f'<div class="k">{html.escape(scenario_name)}区间</div>')
        if (lane_rows.get(clip_id) or {}).get("event"):
            lane = lane_rows[clip_id]
            is_event = lane.get("maneuver_type") in LANE_CHANGE_CLASSES or lane["status"] == "lane_crossing"
            interval = "变道事件区间" if is_event else "横移候选区间"
            text = text.replace(f'<div class="k">{html.escape(scenario_name)}区间</div>',
                                f'<div class="k">{interval}</div>')
        text = (text.replace('#484c56', '#7a828c').replace('#46c832', '#2f9e5f')
                   .replace('#f5a523', '#d98a1f').replace('#f5283c', '#d0342c'))
        page.write_text(_inject_theme(text), encoding="utf-8")
    row_by_id = {row["clip_id"]: row for row in candidates}
    for path in sorted(report.glob("**/group.html")):
        text = path.read_text(encoding="utf-8")
        if path.parent.name in LANE_CHANGE_GROUPS:
            text = text.replace("保留 / " + LANE_CHANGE_GROUPS[path.parent.name], LANE_CHANGE_GROUPS[path.parent.name])
        if map_evidence_review and path.parent.name in ROUNDABOUT_MAP_LABELS:
            label = ROUNDABOUT_MAP_LABELS[path.parent.name]
            text = text.replace("保留 / " + label, label)
        if include_unconfirmed_roundabouts:
            text = text.replace("保留 / 默认保留", "环岛候选")
        for clip_id, page in pages.items():
            if page.parent.parent != path.parent:
                continue
            href = page.relative_to(path.parent).as_posix()
            badge = _overview_span_badge(clip_id, row_by_id.get(clip_id, {}), effective_reviews.get(clip_id, {}), playback)
            text = re.sub(
                rf'(<a href="{re.escape(href)}">[^<]*</a>)',
                lambda match: match.group(1) + badge,
                text,
                count=1,
            )
        path.write_text(_inject_theme(text), encoding="utf-8")
    overview_path = report / "overview.html"
    text = _inject_theme(overview_path.read_text(encoding="utf-8"))
    for key, label in LANE_CHANGE_GROUPS.items():
        text = text.replace(f"<b>kept / {key}</b></a> · 保留 / {label}", f"<b>{label}</b></a>")
    if map_evidence_review:
        for key, label in ROUNDABOUT_MAP_LABELS.items():
            text = text.replace(f"<b>kept / {key}</b></a> · 保留 / {label}", f"<b>{label}</b></a>")
    if include_unconfirmed_roundabouts:
        text = text.replace("保留 / 默认保留", "环岛候选")
    for clip_id, page in pages.items():
        href = page.relative_to(report).as_posix()
        badge = _overview_span_badge(clip_id, row_by_id.get(clip_id, {}), effective_reviews.get(clip_id, {}), playback)
        text = re.sub(
            rf'(<a href="{re.escape(href)}">[^<]*</a>)',
            lambda match: match.group(1) + badge,
            text,
            count=1,
        )
    overview_path.write_text(text.replace("<main>", "<main>" + _overview_stats(candidates, playback, report_name), 1),
                             encoding="utf-8")
    return overview_path


REFRESH_SCRIPT = """<script>
(() => {
  const KEY = 'rb_version';
  let seen = localStorage.getItem(KEY);
  async function poll() {
    try {
      const res = await fetch('refresh_version.txt', {cache: 'no-store'});
      if (!res.ok) return;
      const v = (await res.text()).trim();
      if (seen !== null && seen !== v) { location.reload(); return; }
      seen = v; localStorage.setItem(KEY, v);
    } catch (e) { /* opened without the review server: refresh manually */ }
  }
  poll(); setInterval(poll, 8000);
})();
</script>"""


def _event_only(item):
    """Detect the roundabout event for an already prepared clip, without touching its media."""
    row, lmdb_dir, scene = item
    clip_id = row["clip_id"]
    try:
        rules = dict(EVENT_DEFAULTS, smoothing_seconds=DEFAULT_SMOOTHING_SECONDS)
        source = mounted_path(row["video_path"])
        rate = video_capture_rate(source)
        count = row.get("total_video_frames")
        dataset = LMDBClipDataset(str(mounted_path(lmdb_dir)), readahead=True)
        try:
            with dataset.env.begin() as txn:
                motion = read_heading_motion(dataset, txn, scene, count=count, rate=rate,
                                             smoothing_seconds=DEFAULT_SMOOTHING_SECONDS)
        finally:
            dataset.close()
        return (clip_id,
                {"status": "invalid_motion"} if motion is None
                 else dict(detect_roundabout_event(motion, count, rules), rule=rules))
    except Exception as error:
        return (clip_id, {"status": "invalid_motion", "error": f"{type(error).__name__}: {error}"})


def _safe_prepare_review(item, *, output, highway_straight, is_roundabout, scenario_name, reuse_from):
    try:
        return prepare_review_clip(item, output=output, highway_straight=highway_straight,
                                   is_roundabout=is_roundabout, scenario_name=scenario_name,
                                   reuse_from=reuse_from)
    except Exception as error:  # never let av/matplotlib exceptions escape a worker process
        return {"error": f"{type(error).__name__}: {error}", "clip_id": item[0]["clip_id"]}


def _safe_prepare_map_review(item, output):
    try:
        row, _, (lmdb_path, scene) = item
        if not row.get("roundabout_evidence"):
            # Live clips carry no event yet: detect one now from LMDB poses.
            rules = dict(EVENT_DEFAULTS, smoothing_seconds=DEFAULT_SMOOTHING_SECONDS)
            try:
                source = mounted_path(row["video_path"])
                rate = video_capture_rate(source)
                count = row.get("total_video_frames")
                dataset = LMDBClipDataset(str(mounted_path(lmdb_path)), readahead=True)
                try:
                    with dataset.env.begin() as txn:
                        motion = read_heading_motion(dataset, txn, scene, count=count, rate=rate,
                                                     smoothing_seconds=DEFAULT_SMOOTHING_SECONDS)
                finally:
                    dataset.close()
                event = ({"status": "invalid_motion"} if motion is None
                         else dict(detect_roundabout_event(motion, count, rules), rule=rules))
            except Exception as error:
                event = {"status": "invalid_motion", "error": f"{type(error).__name__}: {error}"}
            row["roundabout_evidence"] = event
        return prepare_map_review_clip(item, output=output)
    except Exception as error:  # keep the watch loop alive on bad clips
        return {"error": f"{type(error).__name__}: {error}", "clip_id": item[0]["clip_id"]}


def run_follow(args, out, results_path, index_dir):
    """Keep a roundabout map-evidence review batch in sync with a running map-first scan."""
    scan = args.follow_scan_dir.resolve()
    cache_dir = scan / "roundabout" / ".map_scan"
    plan_path = cache_dir / "plan.json"
    print(f"Watching map-first scan: {scan}", flush=True)
    while not plan_path.exists():
        print("Waiting for the scan plan (plan.json)...", flush=True)
        time.sleep(3)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    tag_rows = {}
    index_cache = out / "clip_index.pkl"
    if index_cache.exists():
        try:
            with index_cache.open("rb") as stream:
                tag_rows = pickle.load(stream)
        except (EOFError, pickle.UnpicklingError):
            tag_rows = {}
    if not tag_rows:
        print(f"Building clip index from {len(plan['sources'])} tag shards...", flush=True)
        for i, source_path in enumerate(plan["sources"], 1):
            with open(source_path, encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("clip_id"):
                        tag_rows.setdefault(row["clip_id"], row)
            print(f"  shard {i}/{len(plan['sources'])} -> {len(tag_rows)} clips", flush=True)
        with index_cache.open("wb") as stream:
            pickle.dump(tag_rows, stream)

    for directory in ("video", "diagnostics", "anchors", "trajectory"):
        (out / directory).mkdir(parents=True, exist_ok=True)
    batch_path = out / "batch.jsonl"
    batch_stream = [batch_path.open("a", encoding="utf-8")]

    def flush_batch():
        """Atomically rewrite batch.jsonl from memory (rows gain events on backfill)."""
        batch_stream[0].flush()
        batch_stream[0].close()
        temp = batch_path.with_name(".batch.jsonl.tmp")
        with temp.open("w", encoding="utf-8") as stream:
            for row in batch_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temp.replace(batch_path)
        batch_stream[0] = batch_path.open("a", encoding="utf-8")
    batch_rows = []
    playback = {}
    source_video = {}
    prepared_reviews = {}
    pending_rows = {}
    version = 0
    if batch_path.exists() and batch_path.stat().st_size:
        for line in batch_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            batch_rows.append(row)
            clip_id = row["clip_id"]
            playback[clip_id] = (row.get("total_video_frames") or 0, row.get("video_container_fps") or 0)
            source_video[clip_id] = {"container_rate": row.get("video_container_fps"),
                                     "map_frame": row.get("map_video_frame")}
            prepared_reviews[clip_id] = {}
        print(f"Resumed with {len(batch_rows)} previously prepared clips", flush=True)

    def merged_hits():
        hits = {}
        for path in sorted(cache_dir.glob("*.json")):
            if path.name == "plan.json":
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for clip_id, evidence in data.get("hits", {}).items():
                rank = (METHOD_ORDER.get(evidence.get("method"), len(METHOD_ORDER)),
                        evidence.get("scene_index"), evidence.get("lmdb_frame_index"))
                previous = hits.get(clip_id)
                if previous is None or rank < previous[0]:
                    hits[clip_id] = (rank, evidence)
        return hits

    scene_lookup = {}
    scene_cache_path = out / "scene_cache.pkl"
    index_stamps = [(path.name, path.stat().st_size) for path in sorted(index_dir.glob("*_scene_index.json"))]
    if scene_cache_path.exists():
        try:
            with scene_cache_path.open("rb") as stream:
                saved_stamps, scene_lookup = pickle.load(stream)
            if saved_stamps != index_stamps:
                scene_lookup = {}
        except (EOFError, pickle.UnpicklingError, ValueError):
            scene_lookup = {}
    if not scene_lookup:
        print("Building scene lookup from index files (one-time)...", flush=True)
        for path in sorted(index_dir.glob("*_scene_index.json")):
            index = json.loads(path.read_text(encoding="utf-8"))
            for scene in index["scenes"]:
                scene_lookup.setdefault(scene["clip_id"], []).append((path.name, index["lmdb_dir"], scene))
            print(f"  {path.name} -> {len(scene_lookup)} clips", flush=True)
        with scene_cache_path.open("wb") as stream:
            pickle.dump((index_stamps, scene_lookup), stream)

    def find_scenes(clip_ids, map_references=None):
        matches = {}
        for clip_id in clip_ids:
            entries = scene_lookup.get(clip_id) or []
            chosen = None
            reference = (map_references or {}).get(clip_id)
            if reference:
                for entry in entries:
                    if (entry[0] == reference["scene_index"]
                            and entry[2]["start_lmdb_idx"] == reference["lmdb_frame_index"]
                            - reference["clip_lmdb_frame_offset"]):
                        chosen = entry
                        break
            if chosen is None and entries:
                chosen = entries[0]
            if chosen is not None:
                matches[clip_id] = (chosen[1], chosen[2])
        if missing := clip_ids - matches.keys():
            raise ValueError(f"Candidates missing from scene indexes: {sorted(missing)}")
        return matches

    def render():
        nonlocal version
        version += 1
        (out / "html").mkdir(exist_ok=True)
        flush_batch()
        saved = {}
        if results_path.is_file():
            try:
                saved = {row["clip_id"]: row for row in read_jsonl(results_path)}
            except (KeyError, json.JSONDecodeError):
                pass
        effective = {}
        for clip_id, review in prepared_reviews.items():
            merged = dict(review)
            record = saved.get(clip_id)
            if record:
                for key, _ in ANCHORS:
                    if isinstance(record.get(key), int):
                        merged[key] = record[key]
            frames = {merged[key] for key, _ in ANCHORS if isinstance(merged.get(key), int)}
            anchor_dir = out / "anchors" / clip_id
            missing = [frame for frame in frames if not (anchor_dir / f"{frame}.jpg").is_file()]
            if missing and (out / "video" / f"{clip_id}.mp4").is_file():
                try:
                    save_review_anchor_images(out / "video" / f"{clip_id}.mp4", clip_id,
                                              set(missing), anchor_dir, playback[clip_id][0])
                except (ValueError, OSError) as error:
                    print(f"  anchor refresh failed for {clip_id}: {error}", flush=True)
            effective[clip_id] = merged
        render_review_html(
            out, out / "html", batch_rows, {}, effective, playback, source_video,
            scenario_name="环岛", map_evidence_review=True, copy_media=True,
        )
        for page in [out / "html" / "overview.html"] + sorted((out / "html").glob("**/group.html")):
            text = page.read_text(encoding="utf-8")
            if "refresh_version.txt" not in text:
                page.write_text(text.replace("</body>", REFRESH_SCRIPT + "</body>", 1), encoding="utf-8")
        (out / "html" / "refresh_version.txt").write_text(f"{version}\n", encoding="utf-8")

    done = False

    def _follow_pass():
        nonlocal done
        while True:
            hits = merged_hits()
            need_events = [row for row in batch_rows if not row.get("roundabout_evidence")]
            if need_events:
                try:
                    scenes = find_scenes({row["clip_id"] for row in need_events},
                                         {row["clip_id"]: row.get("roundabout_map_evidence") or {}
                                          for row in need_events})
                except ValueError as error:
                    print(f"  event backfill lookup failed: {error}", flush=True)
                else:
                    jobs = [(row, scenes[row["clip_id"]][0], scenes[row["clip_id"]][1]) for row in need_events]
                    with ExitStack() as stack:
                        run = map
                        if args.workers > 1:
                            run = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers)).map
                        for clip_id, event in run(_event_only, jobs):
                            for row in batch_rows:
                                if row["clip_id"] == clip_id:
                                    row["roundabout_evidence"] = event
                                    review = prepared_reviews.setdefault(clip_id, {})
                                    review.update({key: event.get(key) for key, _ in ANCHORS})
                                    break
                    print(f"Backfilled events for {len(need_events)} prepared clips", flush=True)
                    try:
                        render()
                    except Exception as error:
                        print(f"  render failed: {error}; will retry on the next pass", flush=True)
            for clip_id, (_, evidence) in hits.items():
                if clip_id in prepared_reviews or clip_id in pending_rows:
                    continue
                tag = tag_rows.get(clip_id)
                if tag is None:
                    print(f"  no tag record for {clip_id}; skipped", flush=True)
                    continue
                if excluded_by_summary(tag):
                    continue
                row = dict(tag)
                row["roundabout_map_evidence"] = evidence
                row["has_visual_roundabout_tag"] = "roundabout" in (tag.get("road_structure") or [])
                pending_rows[clip_id] = row
            if pending_rows:
                try:
                    scenes = find_scenes(set(pending_rows),
                                         {cid: r["roundabout_map_evidence"] for cid, r in pending_rows.items()})
                except ValueError as error:
                    print(f"  scene lookup failed: {error}", flush=True)
                    pending_rows.clear()
                else:
                    jobs = [(row, {}, scenes[clip_id]) for clip_id, row in pending_rows.items()]
                    prepare = partial(_safe_prepare_map_review, output=out)
                    with ExitStack() as stack:
                        run = map
                        if args.workers > 1:
                            run = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers)).map
                        for result in run(prepare, jobs):
                            if "error" in result:
                                print(f"  prepare failed for {result['clip_id']}: {result['error']}", flush=True)
                                continue
                            row, review, count, rate = result
                            clip_id = row["clip_id"]
                            prepared_reviews[clip_id] = review
                            playback[clip_id] = (count, rate)
                            source_video[clip_id] = {"container_rate": row["video_container_fps"],
                                                     "map_frame": row["map_video_frame"]}
                            batch_rows.append(row)
                            batch_stream[0].write(json.dumps(row, ensure_ascii=False) + "\n")
                            batch_stream[0].flush()
                            print(f"  prepared {clip_id} ({len(batch_rows)} total)", flush=True)
                    pending_rows.clear()
                    try:
                        render()
                    except Exception as error:
                        print(f"  render failed: {error}; will retry on the next pass", flush=True)
            if (scan / "roundabout" / "summary.json").exists():
                events_files = list((scan / "roundabout").glob("roundabout_events.json"))
                if events_files:
                    try:
                        payload = json.loads(events_files[0].read_text(encoding="utf-8"))
                        events = payload.get("clips") or {}
                        rule = payload.get("rule") or {}
                        for row in batch_rows:
                            event = events.get(row["clip_id"])
                            if event:
                                row["roundabout_evidence"] = dict(event, rule=rule)
                                review = prepared_reviews.setdefault(row["clip_id"], {})
                                review.update({key: event.get(key) for key, _ in ANCHORS})
                        print(f"Applied final events from {events_files[0]}", flush=True)
                    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                        print(f"  failed to apply final events: {error}", flush=True)
                try:
                    render()
                except Exception as error:
                    print(f"  final render failed: {error}", flush=True)
                print(f"Scan finished. Review batch: {batch_path} ({len(batch_rows)} clips)", flush=True)
                print(f"Start the review server: python3 scripts/serve_highway_review.py "
                      f"{out} {results_path} --port {args.port}", flush=True)
                done = True
                return
            time.sleep(args.follow_interval)

    try:
        while not done:
            try:
                _follow_pass()
            except Exception as error:
                print(f"follow pass failed: {error}; will retry", flush=True)
            time.sleep(args.follow_interval)
    finally:
        batch_stream[0].close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--events-json", type=Path, help="Saved event frames and evidence, keyed by clip ID.")
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenario-name", default=DEFAULT_SCENARIO_NAME,
                        help="Display name for the scenario. Defaults to 高速直行.")
    parser.add_argument("--offset", type=int, default=0, help="Zero-based candidate offset")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--workers", type=int, default=1, help="Number of clip preparation processes.")
    parser.add_argument("--reuse-video-from", type=Path, help="Existing review batch with matching encoded clips.")
    parser.add_argument("--include-unconfirmed-roundabouts", action="store_true",
                        help="Review raw roundabout candidates along with clips that passed screening.")
    parser.add_argument("--map-evidence-review", action="store_true",
                        help="Review map-first roundabout candidates using their source videos and evidence-frame maps.")
    parser.add_argument("--review-jsonl", type=Path, help="Human results keyed by clip_id, with optional zero-based frame anchors")
    parser.add_argument("--serve", action="store_true",
                        help="Start the review server. Omit both inputs to serve an existing batch.")
    parser.add_argument("--port", type=int, default=8765, help="Local review port for --serve.")
    parser.add_argument("--open-vscode", action="store_true", help="Open the review via VS Code Remote when serving.")
    parser.add_argument("--follow", action="store_true",
                        help="Watch a running map-first roundabout scan and keep the review batch current.")
    parser.add_argument("--follow-scan-dir", type=Path,
                        help="Filter output directory containing .map_scan/ and progress.json.")
    parser.add_argument("--follow-interval", type=float, default=20.0,
                        help="Seconds between scan checks in --follow mode.")
    parser.add_argument("--copy-media", action="store_true",
                        help="Copy media into report pages instead of symlinking (required on ossfs2).")
    args = parser.parse_args()
    if args.open_vscode and not args.serve:
        parser.error("--open-vscode requires --serve")
    if args.follow:
        if args.follow_scan_dir is None:
            parser.error("--follow requires --follow-scan-dir")
        if args.follow_interval <= 0:
            parser.error("--follow-interval must be positive")
        if args.input_jsonl is not None:
            parser.error("--follow drives its own candidate selection; drop --input-jsonl")
        if args.serve:
            parser.error("--follow builds live; start the review server separately")
        out = args.output_dir.resolve()
        if out.exists():
            if not (out / "batch.jsonl").is_file() and any(out.iterdir()):
                parser.error("The review batch directory is neither empty nor a follow-mode batch")
        out.mkdir(parents=True, exist_ok=True)
        run_follow(args, out, out.parent / "review_results.jsonl", args.index_dir)
        return
    results_path = args.output_dir.parent / "review_results.jsonl"
    if args.serve and args.input_jsonl is None and args.index_dir is None:
        serve_review(args.output_dir, results_path, args.port, open_vscode=args.open_vscode)
        return
    if args.input_jsonl is None or args.index_dir is None:
        parser.error("Building a batch requires --input-jsonl and --index-dir")
    if args.offset < 0 or min(args.count, args.workers) < 1 or args.output_dir.exists():
        parser.error("Use a nonnegative offset, positive count and worker count, and a fresh output directory")
    scenario_name = args.scenario_name.strip()
    if not scenario_name:
        parser.error("Scenario name must not be empty")
    highway_straight = scenario_name == DEFAULT_SCENARIO_NAME
    is_roundabout = scenario_name.lower() in {"环岛", "roundabout"}
    if args.include_unconfirmed_roundabouts and not is_roundabout:
        parser.error("--include-unconfirmed-roundabouts requires the roundabout scenario")
    if args.map_evidence_review and (not is_roundabout or args.include_unconfirmed_roundabouts or args.reuse_video_from):
        parser.error("--map-evidence-review uses its own roundabout selection and source videos")
    rows = read_jsonl(args.input_jsonl)
    if is_roundabout and not (args.include_unconfirmed_roundabouts or args.map_evidence_review):
        selected = [row for row in rows if has_passed_roundabout_screening(row)]
        if rows and not selected:
            parser.error("No clips passed roundabout screening. Use the filter output or --include-unconfirmed-roundabouts.")
        if len(selected) < len(rows):
            print(f"Omitted {len(rows) - len(selected)} clips without a passing roundabout screening record", flush=True)
        rows = selected
    candidates = rows[args.offset:args.offset + args.count]
    if not candidates:
        parser.error("No records in the requested batch")
    map_references = None
    if args.map_evidence_review:
        map_references = {row["clip_id"]: row.get("roundabout_map_evidence") or {} for row in candidates}
        if any(ref.get("method") not in ROUNDABOUT_MAP_LABELS or not ref.get("scene_index") or not ref.get("map_source")
               for ref in map_references.values()):
            parser.error("The map-evidence review requires geometry, map fields and scene indexes from the map-first output")
    if is_roundabout:
        events_path = args.events_json or args.input_jsonl.with_name("roundabout_events.json")
        if args.events_json or events_path.is_file():
            apply_roundabout_events(events_path, candidates, allow_missing=args.map_evidence_review)
    elif args.events_json:
        apply_lane_change_events(args.events_json, candidates)
    reviews = {r["clip_id"]: r for r in read_jsonl(args.review_jsonl)} if args.review_jsonl else {}
    effective_reviews = {}
    scenes = load_scenes(args.index_dir, {r["clip_id"] for r in candidates}, map_references)
    out = args.output_dir.resolve()
    video_dir, fast_dir, diag_dir, anchor_dir, trajectory_dir = (
        out / name for name in ("video", "video_10fps", "diagnostics", "anchors", "trajectory"))
    directories = ((video_dir, diag_dir, anchor_dir, trajectory_dir) if args.map_evidence_review
                   else (video_dir, fast_dir, diag_dir, anchor_dir, trajectory_dir))
    for directory in directories:
        directory.mkdir(parents=True)
    playback = {}
    source_video = {}

    prepare = partial(_safe_prepare_review, output=out, highway_straight=highway_straight,
                      is_roundabout=is_roundabout, scenario_name=scenario_name,
                      reuse_from=args.reuse_video_from.resolve() if args.reuse_video_from else None)
    if args.map_evidence_review:
        prepare = partial(_safe_prepare_map_review, output=out)
    jobs = ((row, reviews.get(row["clip_id"], {}), scenes[row["clip_id"]]) for row in candidates)
    with ExitStack() as stack:
        batch = stack.enter_context((out / "batch.jsonl").open("w", encoding="utf-8"))
        run = map
        if args.workers > 1:
            run = stack.enter_context(ProcessPoolExecutor(max_workers=args.workers)).map
        for result in run(prepare, jobs):
            if "error" in result:
                print(f"prepare failed for {result['clip_id']}: {result['error']}", flush=True)
                continue
            row, review, count, rate = result
            clip_id = row["clip_id"]
            effective_reviews[clip_id] = review
            playback[clip_id] = (count, rate)
            if args.map_evidence_review:
                source_video[clip_id] = {"container_rate": row["video_container_fps"], "map_frame": row["map_video_frame"]}
            batch.write(json.dumps(row, ensure_ascii=False) + "\n")
            status = (row.get("roundabout_evidence") or {}).get("status", "ready")
            print(f"{clip_id}: {count} frames at {rate} fps ({status})", flush=True)

    overview_path = render_review_html(
        out, out / "html", candidates, reviews, effective_reviews, playback, source_video,
        scenario_name=scenario_name, map_evidence_review=args.map_evidence_review,
        include_unconfirmed_roundabouts=args.include_unconfirmed_roundabouts,
        copy_media=args.copy_media,
    )
    print(overview_path)
    if args.serve:
        scan = None
        if args.input_jsonl is not None and args.input_jsonl.name == "hits.jsonl" \
                and args.input_jsonl.parent.name in KINDS:
            scan = args.input_jsonl.parent.parent
        serve_review(out, results_path, args.port, open_vscode=args.open_vscode,
                     scan=scan, index_dir=args.index_dir, workers=args.workers)


if __name__ == "__main__":
    main()
