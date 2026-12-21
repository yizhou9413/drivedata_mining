#!/usr/bin/env python3
"""Render ego-frame BEV figures of map ground truth for selected clips.

Ground truth comes from LMDB `ground_truth.map.annos.CAMERA_FRONT_WIDE.ego_annos`.
Coordinates are ego frame: x forward, y left, meters.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clip_tagger.lmdb_loader import LMDBClipDataset

CATEGORY_STYLE = {
    "lane": {"color": "#4C9AFF", "lw": 1.2, "label": "lane"},
    "curb": {"color": "#F5A524", "lw": 2.0, "label": "curb"},
    "stopline": {"color": "#F31260", "lw": 2.4, "label": "stopline"},
    "crosswalk": {"color": "#17C964", "lw": 1.6, "label": "crosswalk"},
}
DRAW_CATEGORIES = ("lane", "curb", "stopline", "crosswalk")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _polyline_xy(pts: Sequence[Dict[str, Any]]) -> Optional[np.ndarray]:
    if not pts:
        return None
    xy = np.array([[float(p["x"]), float(p["y"])] for p in pts], dtype=np.float64)
    if xy.shape[0] < 2:
        return None
    return xy


def _ego_annos(frame: Dict[str, Any]) -> List[Dict[str, Any]]:
    gt = (frame.get("ground_truth") or {}).get("map") or {}
    return ((gt.get("annos") or {}).get("CAMERA_FRONT_WIDE") or {}).get("ego_annos") or []


def _ego2global(frame: Dict[str, Any]) -> np.ndarray:
    ego = ((frame.get("calibration") or {}).get("ego") or {}).get("ego2global")
    if ego is None:
        raise KeyError("calibration.ego.ego2global missing")
    return np.asarray(ego, dtype=np.float64)


def _nearest_feature_x(annos: Sequence[Dict[str, Any]], category: str) -> Optional[float]:
    best: Optional[float] = None
    for obj in annos:
        if obj.get("category") != category:
            continue
        xy = _polyline_xy(obj.get("polyline3d") or [])
        if xy is None:
            continue
        med_x = float(np.median(xy[:, 0]))
        if best is None or abs(med_x) < abs(best):
            best = med_x
    return best


def _choose_anchor(frames: Sequence[Dict[str, Any]]) -> int:
    """Prefer the frame whose stopline or crosswalk is closest in front of ego."""
    best_idx = len(frames) // 2
    best_score = 1e9
    for i, frame in enumerate(frames):
        annos = _ego_annos(frame)
        sl = _nearest_feature_x(annos, "stopline")
        cw = _nearest_feature_x(annos, "crosswalk")
        candidates = [v for v in (sl, cw) if v is not None and -8.0 <= v <= 40.0]
        if not candidates:
            continue
        score = min(abs(v) for v in candidates)
        if score < best_score:
            best_score = score
            best_idx = i
    return best_idx


def _transform_xy(xy: np.ndarray, src_T: np.ndarray, dst_T_inv: np.ndarray) -> np.ndarray:
    ones = np.ones((xy.shape[0], 1), dtype=np.float64)
    zeros = np.zeros((xy.shape[0], 1), dtype=np.float64)
    homo = np.concatenate([xy, zeros, ones], axis=1)
    out = (dst_T_inv @ src_T @ homo.T).T
    return out[:, :2]


def render_clip(
    frames: Sequence[Dict[str, Any]],
    out_png: Path,
    title: str,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
) -> Dict[str, int]:
    anchor_i = _choose_anchor(frames)
    anchor = frames[anchor_i]
    anchor_inv = np.linalg.inv(_ego2global(anchor))
    annos = _ego_annos(anchor)

    fig, ax = plt.subplots(figsize=(8.2, 8.2), dpi=140)
    ax.set_facecolor("#121417")
    fig.patch.set_facecolor("#121417")
    seen = set()
    counts = {cat: 0 for cat in DRAW_CATEGORIES}

    for obj in annos:
        cat = str(obj.get("category") or "")
        if cat not in CATEGORY_STYLE:
            continue
        xy = _polyline_xy(obj.get("polyline3d") or [])
        if xy is None:
            continue
        if np.all((xy[:, 0] < x_range[0] - 5) | (xy[:, 0] > x_range[1] + 5)):
            continue
        if np.all((xy[:, 1] < y_range[0] - 5) | (xy[:, 1] > y_range[1] + 5)):
            continue
        style = CATEGORY_STYLE[cat]
        label = style["label"] if cat not in seen else None
        seen.add(cat)
        counts[cat] += 1
        if cat == "crosswalk":
            ax.fill(xy[:, 0], xy[:, 1], color=style["color"], alpha=0.28, zorder=2)
        ax.plot(xy[:, 0], xy[:, 1], color=style["color"], lw=style["lw"], label=label, zorder=3)

    traj = []
    for frame in frames:
        origin = _transform_xy(np.array([[0.0, 0.0]]), _ego2global(frame), anchor_inv)[0]
        traj.append(origin)
    traj_arr = np.asarray(traj)
    ax.plot(traj_arr[:, 0], traj_arr[:, 1], color="#FFFFFF", lw=1.6, label="ego path", zorder=4)
    ax.scatter(traj_arr[:, 0], traj_arr[:, 1], s=8, color="#FFFFFF", zorder=4)
    ax.scatter([0.0], [0.0], s=46, color="#FF4D4D", zorder=5, label="anchor ego")
    ax.annotate("", xy=(6.0, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="->", color="#FF4D4D", lw=1.6))

    ax.set_xlim(*x_range)
    ax.set_ylim(*y_range)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x forward (m)", color="#D0D4DC")
    ax.set_ylabel("y left (m)", color="#D0D4DC")
    ax.tick_params(colors="#A8B0BD")
    ax.grid(True, color="#2A2F38", lw=0.6)
    for spine in ax.spines.values():
        spine.set_color("#3A4150")
    count_txt = "  ".join(f"{k}={counts[k]}" for k in DRAW_CATEGORIES)
    ax.set_title(
        f"{title}\nanchor frame {anchor_i}/{len(frames) - 1}   {count_txt}",
        color="#E8EAF0",
        fontsize=10,
    )
    legend = ax.legend(loc="upper right", framealpha=0.9, fontsize=8)
    legend.get_frame().set_facecolor("#1C212B")
    for text in legend.get_texts():
        text.set_color("#E8EAF0")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return {"anchor_frame": anchor_i, **counts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Render BEV ground-truth maps for check clips.")
    parser.add_argument(
        "--manifest",
        type=str,
        default=str(REPO_ROOT / "scenario_mining" / "large_intersection_right_turn" / "check_mp4" / "check_manifest.jsonl"),
    )
    parser.add_argument(
        "--scene-index",
        type=str,
        default=str(REPO_ROOT / "outputs" / "cache" / "new_clear_train_lmdb_0_scene_index.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(REPO_ROOT / "scenario_mining" / "large_intersection_right_turn" / "gt_bev"),
    )
    parser.add_argument("--x-min", type=float, default=-25.0)
    parser.add_argument("--x-max", type=float, default=80.0)
    parser.add_argument("--y-min", type=float, default=-50.0)
    parser.add_argument("--y-max", type=float, default=50.0)
    args = parser.parse_args()

    manifest = _load_jsonl(Path(args.manifest))
    index = json.loads(Path(args.scene_index).read_text(encoding="utf-8"))
    by_clip = {str(s["clip_id"]): s for s in index["scenes"]}
    ds = LMDBClipDataset(index["lmdb_dir"])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for row in manifest:
        clip_id = str(row["clip_id"])
        scene = by_clip.get(clip_id)
        if scene is None:
            print(f"missing scene index for {clip_id}")
            continue
        frames = [ds.decode_frame(i) for i in range(int(scene["start_lmdb_idx"]), int(scene["end_lmdb_idx"]) + 1)]
        name = f"{int(row['index']):02d}_{row['scene_token']}_{clip_id}.png"
        stats = render_clip(
            frames,
            out_dir / name,
            title=f"{int(row['index']):02d}  {row['scene_token']}",
            x_range=(args.x_min, args.x_max),
            y_range=(args.y_min, args.y_max),
        )
        stats.update({"index": row["index"], "scene_token": row["scene_token"], "clip_id": clip_id, "png": name})
        summary.append(stats)
        print(f"wrote {name}  {stats}")

    (out_dir / "render_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    ds.close()
    print(f"Rendered {len(summary)} figures to {out_dir}")


if __name__ == "__main__":
    main()
