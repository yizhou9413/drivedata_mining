#!/usr/bin/env python3
"""Build standardized hierarchical static HTML review pages (`check_html/overview.html`).

Implements `gen_html/check_html_spec.md`. Built-in labels and anchor names follow the
`ramp_exit` reference. Other scenarios adapt via `--labels-json` (group names,
metric labels, span / VLM anchors, legend text) without changing this script.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_SUBTYPE_LABELS: Dict[str, str] = {
    "type_a_curve_offramp": "Type-A 大曲率下匝道",
    "type_b_taper_straight_offramp": "Type-B 平行斜出",
    "type_c_elevated_descend": "Type-C 高架下桥",
    "type_d_y_fork_interchange": "Type-D Y型分叉",
    "default": "默认保留",
}

DEFAULT_REJECT_LABELS: Dict[str, str] = {
    "pass_by_diverge": "路过分流口",
    "mainline_lane_change": "主线变道",
    "urban_intersection_turn": "平交路口转弯",
    "urban_turn": "城市转弯",
    "ramp_merge": "上匝道汇入",
    "already_on_ramp": "已在匝道内",
    "insufficient_kinematics": "运动学不足",
    "insufficient_motion": "里程不足",
    "other": "其他拒绝",
}

# Reference anchors from ramp_exit. A scenario overrides these in --labels-json.
DEFAULT_SPAN_ANCHORS: Tuple[Tuple[str, str], ...] = (
    ("gore_video_id", "gore"),
    ("cross_video_id", "cross"),
)
DEFAULT_VLM_ANCHORS: Tuple[Tuple[str, str], ...] = (
    ("cutout_frame", "切出"),
    ("gore_pass_frame", "鼻端"),
    ("entered_ramp_frame", "进入匝道"),
)
DEFAULT_LEGEND: Tuple[Tuple[str, Optional[str], str, str], ...] = (
    ("out", "#484c56", "sw", "区间外 (Out of Span)"),
    ("in", "#46c832", "sw", "命中区间 (In Span)"),
    ("secondary", "#f5a523", "sw", "切出点 (Cutout)"),
    ("primary", "#f5283c", "sw", "分流鼻端 (Gore)"),
    ("current", None, "sw-line", "当前帧 (Current)"),
)
_METRIC_SKIP = {"strong_keep"}
_FLAT_METRIC_KEYS: Tuple[Tuple[str, str, str], ...] = (
    ("mean_speed_mps", "均速", "m/s"),
    ("min_radius_m", "Rmin", "m"),
    ("sharp_radius_m", "Rsharp", "m"),
    ("heading_deg", "转角", "°"),
    ("net_heading_deg", "净航向", "°"),
    ("path_length_m", "里程", "m"),
    ("arc_m", "弧长", "m"),
)

SHARED_CSS = """body{margin:0;background:#121417;color:#e8eaf0;font:15px/1.55 "Noto Sans SC","Source Han Sans SC",sans-serif}
a{color:#8ec8ff;text-decoration:none} a:hover{text-decoration:underline}
header{padding:18px 28px;border-bottom:1px solid #2a2f3a;background:#171a21}
main{padding:20px 28px 48px;max-width:1100px}
.crumb{color:#9aa3b2;font-size:13px;margin-bottom:8px}
.back-btn{display:inline-block;margin-bottom:10px;padding:4px 12px;border-radius:6px;background:#1f2937;border:1px solid #3b4252;color:#8ec8ff;font-size:13px}
.back-btn:hover{background:#2a3446;text-decoration:none}
h1{font-size:22px;margin:0 0 8px} h2{font-size:16px;margin:22px 0 8px}
.tag{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;margin-right:6px}
.ok{background:#14532d;color:#bbf7d0}.bad{background:#7f1d1d;color:#fecaca}.muted{background:#1f2937;color:#d1d5db}
.grid{display:grid;grid-template-columns:160px 1fr;gap:6px 12px;background:#171a21;border:1px solid #2a2f3a;border-radius:10px;padding:12px 14px}
.k{color:#9aa3b2}
video{width:640px;max-width:100%;height:auto;background:#000;border-radius:10px;border:1px solid #2a2f3a}
.vlegend{display:flex;flex-wrap:wrap;gap:10px 16px;align-items:center;margin-top:8px;padding:8px 12px;width:640px;max-width:100%;box-sizing:border-box;background:#171a21;border:1px solid #2a2f3a;border-radius:8px;font-size:12px;color:#cbd5e1}
.vlegend .sw{display:inline-block;width:11px;height:11px;border-radius:2px;vertical-align:-1px;margin-right:5px;border:1px solid #64748b}
.vlegend .sw-line{display:inline-block;width:2px;height:11px;background:#fff;vertical-align:-1px;margin:0 6px 0 3px}
img{width:min(960px,100%);background:#000;border-radius:10px;border:1px solid #2a2f3a}
.placeholder{padding:28px 16px;text-align:center;color:#9aa3b2;background:#171a21;border:1px dashed #3b4252;border-radius:10px;width:min(960px,100%);box-sizing:border-box}
ul.cards{list-style:none;padding:0} ul.cards li{margin:8px 0;padding:10px 12px;background:#171a21;border:1px solid #2a2f3a;border-radius:10px}
.sub{color:#9aa3b2;font-size:13px}
nav.pager{display:flex;justify-content:space-between;gap:12px;margin-top:18px}
"""


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _index_by_key(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        for k in ("clip_id", "scene_token"):
            v = r.get(k)
            if v:
                out[str(v)] = r
    return out


def _lookup(mapping: Dict[str, Dict[str, Any]], rec: Dict[str, Any]) -> Dict[str, Any]:
    for k in ("clip_id", "scene_token"):
        v = rec.get(k)
        if v and str(v) in mapping:
            return mapping[str(v)]
    return {}


def _safe_slug(val: Any, fallback: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(val or "").strip()).strip("_")
    return s or fallback


def _page(title: str, crumb: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="zh-CN"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
        f"<style>\n{SHARED_CSS}</style></head><body>\n"
        f"<header>{crumb}</header>\n<main>{body}</main></body></html>\n"
    )


def _rel(src_dir: Path, dst: Path) -> str:
    return os.path.relpath(dst, src_dir)


def _find_media(dirs: Sequence[Path], token: str, clip_id: str, exts: Tuple[str, ...]) -> Optional[Path]:
    hits: List[Path] = []
    for d in dirs:
        if not d.exists():
            continue
        for key in (token, clip_id):
            if not key:
                continue
            for p in d.glob(f"*{key}*"):
                if p.is_file() and p.suffix.lower() in exts:
                    hits.append(p)
            if hits:
                break
        if hits:
            break
    if not hits:
        return None
    return max(hits, key=lambda p: p.stat().st_mtime)


def _needs_web_transcode(src: Path) -> bool:
    try:
        import av  # type: ignore

        with av.open(str(src)) as c:
            s = c.streams.video[0]
            ctx = s.codec_context
            if ctx.name != "h264" or ctx.pix_fmt != "yuv420p":
                return True
            if s.width > 1920 or s.height > 1080:
                return True
            if (ctx.bit_rate or 0) > 10_000_000:
                return True
    except Exception:
        return False
    return False


def _transcode_web_mp4(src: Path, dst: Path, max_width: int = 1024) -> None:
    import av  # type: ignore

    with av.open(str(src)) as inp:
        in_stream = inp.streams.video[0]
        w, h = in_stream.width, in_stream.height
        if w > max_width:
            scale = max_width / float(w)
            out_w = max_width
            out_h = max(2, int(round(h * scale)) // 2 * 2)
        else:
            out_w = (w // 2) * 2
            out_h = (h // 2) * 2
        fps = in_stream.average_rate or 25
        with av.open(str(dst), mode="w", options={"movflags": "faststart"}) as out:
            out_stream = out.add_stream("libx264", rate=fps)
            out_stream.width = out_w
            out_stream.height = out_h
            out_stream.pix_fmt = "yuv420p"
            out_stream.options = {"crf": "23", "preset": "fast", "profile": "main"}
            for frame in inp.decode(video=0):
                rf = frame.reformat(width=out_w, height=out_h, format="yuv420p")
                for pkt in out_stream.encode(rf):
                    out.mux(pkt)
            for pkt in out_stream.encode():
                out.mux(pkt)


def _link_or_copy(src: Path, dst: Path, copy_media: bool, web_safe_video: bool = False) -> bool:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if web_safe_video and src.suffix.lower() in (".mp4", ".webm") and _needs_web_transcode(src):
        _transcode_web_mp4(src, dst)
        return True
    if copy_media:
        shutil.copy2(src, dst)
    else:
        os.symlink(os.path.relpath(src, dst.parent), dst)
    return False


def _extract_span_ok(rec: Dict[str, Any]) -> bool:
    for key in ("span_ok", "passed", "pass_sharp"):
        if key in rec and rec[key] is not None:
            return bool(rec[key])
    return True


def _parse_anchor_list(raw: Any) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    if not isinstance(raw, list):
        return out
    for item in raw:
        if isinstance(item, dict) and item.get("key"):
            out.append((str(item["key"]), str(item.get("label") or item["key"])))
    return out


def _load_scene_profile(extra_labels_json: Optional[Path]) -> Dict[str, Any]:
    """Ramp-exit defaults, overridden per scenario by `--labels-json`."""
    profile: Dict[str, Any] = {
        "subtype_labels": dict(DEFAULT_SUBTYPE_LABELS),
        "reject_labels": dict(DEFAULT_REJECT_LABELS),
        "metric_labels": {},
        "span_anchors": None,
        "vlm_anchors": None,
        "legend_labels": {},
    }
    if not extra_labels_json or not extra_labels_json.exists():
        return profile
    custom = json.loads(extra_labels_json.read_text(encoding="utf-8"))
    profile["subtype_labels"].update(custom.get("subtype_labels") or {})
    profile["reject_labels"].update(custom.get("reject_labels") or {})
    if isinstance(custom.get("metric_labels"), dict):
        profile["metric_labels"] = {str(k): str(v) for k, v in custom["metric_labels"].items()}
    if "span_anchors" in custom:
        profile["span_anchors"] = _parse_anchor_list(custom.get("span_anchors"))
    if "vlm_anchors" in custom:
        profile["vlm_anchors"] = _parse_anchor_list(custom.get("vlm_anchors"))
    if isinstance(custom.get("legend_labels"), dict):
        profile["legend_labels"] = {str(k): str(v) for k, v in custom["legend_labels"].items()}
    return profile


def _metric_name(key: str, metric_labels: Dict[str, str], fallback: str) -> str:
    return metric_labels.get(key, fallback)


def _format_kinematics(rec: Dict[str, Any], metric_labels: Optional[Dict[str, str]] = None) -> str:
    labels = metric_labels or {}
    m = rec.get("metrics") if isinstance(rec.get("metrics"), dict) else {}
    scalars = {
        k: v
        for k, v in m.items()
        if k not in _METRIC_SKIP and v is not None and not isinstance(v, (dict, list))
    }
    if scalars:
        parts: List[str] = []
        used = set()
        if scalars.get("v_start_mps") is not None or scalars.get("v_end_mps") is not None:
            vs, ve = scalars.get("v_start_mps"), scalars.get("v_end_mps")
            if vs is not None and ve is not None:
                parts.append(f"v {vs}→{ve} m/s")
            elif vs is not None:
                parts.append(f"{_metric_name('v_start_mps', labels, 'v')} {vs} m/s")
            else:
                parts.append(f"{_metric_name('v_end_mps', labels, 'v')} {ve} m/s")
            used.update(("v_start_mps", "v_end_mps"))
        for key, fallback, unit in (
            ("cw_drop_deg", "右偏", "°"),
            ("end_lat_m", "末段横移", " m"),
            ("delta_z_m", "Δz", " m"),
            ("min_turn_radius_m", "Rmin", " m"),
        ):
            if key in scalars:
                parts.append(f"{_metric_name(key, labels, fallback)} {scalars[key]}{unit}")
                used.add(key)
        for key, label in labels.items():
            if key in used or key not in scalars:
                continue
            parts.append(f"{label} {scalars[key]}")
        return "，".join(parts)

    parts = [
        f"{_metric_name(k, labels, lbl)} {rec[k]} {unit}"
        for k, lbl, unit in _FLAT_METRIC_KEYS
        if rec.get(k) is not None
    ]
    return "，".join(parts)


def _format_span(rec: Dict[str, Any], ok: bool, span_anchors: Optional[Sequence[Tuple[str, str]]]) -> str:
    if not ok or rec.get("start_video_id") is None or rec.get("end_video_id") is None:
        return "—"
    base = f"{rec.get('start_video_id')}–{rec.get('end_video_id')}"
    if span_anchors is None:
        for key, label in DEFAULT_SPAN_ANCHORS:
            if rec.get(key) is not None:
                return f"{base}，{label} {rec.get(key)}"
        return base
    extras = [f"{label} {rec.get(key)}" for key, label in span_anchors if rec.get(key) is not None]
    return f"{base}，{'，'.join(extras)}" if extras else base


def _format_vlm_anchors(vlm: Dict[str, Any], vlm_anchors: Optional[Sequence[Tuple[str, str]]]) -> str:
    spec = DEFAULT_VLM_ANCHORS if vlm_anchors is None else vlm_anchors
    if vlm_anchors is None:
        if not any(key in vlm for key, _label in spec):
            return ""
        return " / ".join(f"{label} {vlm.get(key)}" for key, label in spec)
    present = [(label, vlm.get(key)) for key, label in spec if key in vlm and vlm.get(key) is not None]
    return " / ".join(f"{label} {val}" for label, val in present)


def _legend_html(legend_labels: Dict[str, str]) -> str:
    chunks: List[str] = []
    for key, color, kind, text in DEFAULT_LEGEND:
        shown = legend_labels.get(key, text)
        if kind == "sw-line":
            sw = '<i class="sw-line"></i>'
        else:
            sw = f'<i class="sw" style="background:{color}"></i>'
        chunks.append(f"<span>{sw}{html.escape(shown)}</span>")
    return '<div class="vlegend">' + "".join(chunks) + "</div>"


def build_check_html(
    main_jsonl: Path,
    output_dir: Path,
    title: str,
    video_dirs: Sequence[Path],
    diag_dirs: Sequence[Path],
    stage4a_jsonl: Optional[Path] = None,
    stage4b_jsonl: Optional[Path] = None,
    tags_jsonl: Optional[Path] = None,
    extra_labels_json: Optional[Path] = None,
    copy_media: bool = False,
    only_with_media: bool = False,
    web_safe_video: bool = False,
    keep_all: bool = False,
) -> Dict[str, Any]:
    profile = _load_scene_profile(extra_labels_json)
    subtype_labels = profile["subtype_labels"]
    reject_labels = profile["reject_labels"]
    metric_labels = profile["metric_labels"]
    span_anchors = profile["span_anchors"]
    vlm_anchors = profile["vlm_anchors"]
    legend_labels = profile["legend_labels"]

    main_rows = _load_jsonl(main_jsonl)
    geom_map = _index_by_key(_load_jsonl(stage4a_jsonl)) if stage4a_jsonl and stage4a_jsonl.exists() else {}
    vlm_map = _index_by_key(_load_jsonl(stage4b_jsonl)) if stage4b_jsonl and stage4b_jsonl.exists() else {}
    tags_map = _index_by_key(_load_jsonl(tags_jsonl)) if tags_jsonl and tags_jsonl.exists() else {}

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pad = max(2, len(str(len(main_rows))))
    items: List[Dict[str, Any]] = []
    ordinal = 0
    for rec in main_rows:
        token = str(rec.get("scene_token") or rec.get("clip_id") or "unknown")
        cid = str(rec.get("clip_id") or "")
        mp4 = _find_media(video_dirs, token, cid, (".mp4", ".webm"))
        png = _find_media(diag_dirs, token, cid, (".png", ".jpg", ".jpeg", ".webp"))
        if only_with_media and mp4 is None and png is None:
            continue
        ordinal += 1
        ok = keep_all or _extract_span_ok(rec)
        if ok:
            raw_sub = rec.get("sub_type") or rec.get("curve_kind") or "default"
            cat = _safe_slug(raw_sub, "default")
            group = f"kept/{cat}"
            label = "保留 / " + subtype_labels.get(cat, str(raw_sub))
        else:
            raw_rej = rec.get("reject_code") or "other"
            cat = _safe_slug(raw_rej, "other")
            group = f"rejected/{cat}"
            label = "拒绝 / " + reject_labels.get(cat, str(raw_rej))
        folder = f"{ordinal:0{pad}d}_{_safe_slug(token, f'clip_{ordinal}')}"
        items.append(
            {
                "i": ordinal,
                "rec": rec,
                "token": token,
                "cid": cid,
                "ok": ok,
                "cat": cat,
                "group": group,
                "label": label,
                "folder": folder,
                "mp4": mp4,
                "png": png,
            }
        )

    n_mp4 = 0
    n_png = 0
    n_transcoded = 0
    for it in items:
        d = output_dir / it["group"] / it["folder"]
        d.mkdir(parents=True, exist_ok=True)
        if it["mp4"] is not None:
            if _link_or_copy(it["mp4"], d / "check_video.mp4", copy_media, web_safe_video=web_safe_video):
                n_transcoded += 1
            n_mp4 += 1
        if it["png"] is not None:
            _link_or_copy(it["png"], d / "diag.png", copy_media)
            n_png += 1

    for idx, it in enumerate(items):
        rec = it["rec"]
        g = _lookup(geom_map, rec)
        v = _lookup(vlm_map, rec)
        t = _lookup(tags_map, rec)
        m = rec.get("metrics") or {}
        d = output_dir / it["group"] / it["folder"]

        prev_html = (
            f'<a href="{_rel(d, output_dir / items[idx - 1]["group"] / items[idx - 1]["folder"] / "conclusion.html")}">'
            f'上一条 {html.escape(items[idx - 1]["token"])}</a>'
            if idx > 0
            else ""
        )
        next_html = (
            f'<a href="{_rel(d, output_dir / items[idx + 1]["group"] / items[idx + 1]["folder"] / "conclusion.html")}">'
            f'下一条 {html.escape(items[idx + 1]["token"])}</a>'
            if idx + 1 < len(items)
            else ""
        )

        tag_html = '<span class="tag ok">保留</span>' if it["ok"] else '<span class="tag bad">拒绝</span>'
        kind_lbl = subtype_labels.get(it["cat"], it["cat"]) if it["ok"] else reject_labels.get(it["cat"], it["cat"])

        rows: List[Tuple[str, str]] = [("融合结论", str(rec.get("reason") or "—"))]
        if v:
            if v.get("scene_verdict") not in (None, ""):
                rows.append(("VLM判定", str(v.get("scene_verdict"))))
            elif "span_ok" in v and v.get("span_ok") is not None:
                rows.append(("VLM判定", "通过" if v.get("span_ok") else "拒绝"))
            if v.get("visual_reason") or v.get("reason"):
                rows.append(("VLM依据", str(v.get("visual_reason") or v.get("reason"))))
            anchor_txt = _format_vlm_anchors(v, vlm_anchors)
            if anchor_txt:
                rows.append(("VLM锚点", anchor_txt))
        if g:
            g_ok = _extract_span_ok(g)
            g_code = g.get("sub_type") if g_ok else g.get("reject_code")
            rows.append(("几何初判", f"{'通过' if g_ok else '拒绝'} {g_code or ''}；{g.get('reason') or ''}".strip("；")))
        if isinstance(m, dict) and "strong_keep" in m:
            rows.append(("强规则", str(m.get("strong_keep"))))
        if rec.get("coarse_tier") or rec.get("coarse_matched_rules"):
            rows.append(("粗筛", f"{rec.get('coarse_tier') or ''} {rec.get('coarse_matched_rules') or ''}".strip()))
        summary_zh = rec.get("summary_zh") or t.get("summary_zh") or ""
        if summary_zh:
            rows.append(("Stage2摘要", str(summary_zh)))
        if rec.get("index_name"):
            rows.append(("数据源", str(rec.get("index_name"))))
        kin_str = _format_kinematics(rec, metric_labels)
        if kin_str:
            rows.append(("运动学", kin_str))
        rows.append(("span", _format_span(rec, it["ok"], span_anchors)))

        # Extensible display_extra list: [{"k": "...", "v": "..."}]
        for item in rec.get("display_extra") or []:
            if isinstance(item, dict) and item.get("k") is not None:
                rows.append((str(item["k"]), str(item.get("v", ""))))

        grid_html = "".join(
            f'<div class="k">{html.escape(k)}</div><div>{html.escape(val)}</div>' for k, val in rows
        )
        overview_href = _rel(d, output_dir / "overview.html")
        crumb = (
            f'<div><a class="back-btn" href="{overview_href}">← 返回总览</a></div>'
            f'<div class="crumb"><a href="{overview_href}">overview</a> / '
            f'<a href="{_rel(d, output_dir / it["group"] / "group.html")}">{html.escape(it["group"])}</a> / '
            f'{html.escape(it["token"])}</div><h1>{it["i"]:0{pad}d} {html.escape(it["token"])}</h1>'
        )
        media_blocks: List[str] = []
        if it["mp4"] is not None:
            media_blocks.append(
                '<h2>检查视频</h2><video src="check_video.mp4" controls playsinline></video>'
                + _legend_html(legend_labels)
            )
        else:
            media_blocks.append('<h2>检查视频</h2><div class="placeholder">检查视频缺失</div>')
        if it["png"] is not None:
            media_blocks.append('<h2>诊断图</h2><img src="diag.png" alt="diag">')
        else:
            media_blocks.append('<h2>诊断图</h2><div class="placeholder">参考图缺失</div>')
        body = (
            f'<p>{tag_html}<span class="tag muted">{html.escape(kind_lbl)}</span></p>'
            f'<div class="grid">{grid_html}</div>'
            f'{"".join(media_blocks)}'
            f'<nav class="pager"><span>{prev_html}</span><span>{next_html}</span></nav>'
        )
        (d / "conclusion.html").write_text(
            _page(f"{it['i']:0{pad}d} {it['token']}", crumb, body), encoding="utf-8"
        )

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(it["group"], []).append(it)
    group_order = sorted(groups, key=lambda gname: (0 if gname.startswith("kept/") else 1, groups[gname][0]["i"]))

    cards: List[str] = []
    for gname in group_order:
        members = groups[gname]
        lis = "".join(
            f'<li><a href="{m["group"]}/{m["folder"]}/conclusion.html">{m["i"]:0{pad}d} {html.escape(m["token"])}</a>'
            + (
                f' · {html.escape(str(_lookup(vlm_map, m["rec"]).get("scene_verdict") or ""))}'
                if _lookup(vlm_map, m["rec"]).get("scene_verdict")
                else ""
            )
            + "</li>"
            for m in members
        )
        cards.append(
            f'<li><a href="{gname}/group.html"><b>{html.escape(gname.replace("/", " / "))}</b></a>'
            f' · {html.escape(members[0]["label"])} · {len(members)} 条<ul>{lis}</ul></li>'
        )
    (output_dir / "overview.html").write_text(
        _page(
            title,
            f'<div class="crumb">{html.escape(title)} / overview</div><h1>{html.escape(title)}</h1>',
            f'<ul class="cards">{"".join(cards)}</ul>',
        ),
        encoding="utf-8",
    )

    for gname, members in groups.items():
        gd = output_dir / gname
        lis = "".join(
            f'<li><a href="{m["folder"]}/conclusion.html">{m["i"]:0{pad}d} {html.escape(m["token"])}</a>'
            f'<div class="sub">{html.escape(str(m["rec"].get("reason") or "")[:180])}</div></li>'
            for m in members
        )
        overview_href = _rel(gd, output_dir / "overview.html")
        crumb = (
            f'<div><a class="back-btn" href="{overview_href}">← 返回总览</a></div>'
            f'<div class="crumb"><a href="{overview_href}">overview</a> / '
            f'{html.escape(gname)}</div><h1>{html.escape(members[0]["label"])}</h1>'
        )
        (gd / "group.html").write_text(_page(gname, crumb, f'<ul class="cards">{lis}</ul>'), encoding="utf-8")

    return {
        "pages": len(items),
        "groups": len(groups),
        "mp4_linked": n_mp4,
        "mp4_transcoded": n_transcoded,
        "png_linked": n_png,
        "png_missing": len(items) - n_png,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build standardized check_html review pages.")
    parser.add_argument("--input-jsonl", type=Path, required=True, help="Main conclusion JSONL.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Target check_html directory.")
    parser.add_argument("--title", type=str, default="scenario_mining review")
    parser.add_argument("--video-dir", type=Path, action="append", default=[], help="Video directory (repeatable).")
    parser.add_argument("--diag-dir", type=Path, action="append", default=[], help="Diagnostic plot directory (repeatable).")
    parser.add_argument("--stage4a-jsonl", type=Path, default=None, help="Optional Stage 4A geometry JSONL.")
    parser.add_argument("--stage4b-jsonl", type=Path, default=None, help="Optional Stage 4B VLM JSONL.")
    parser.add_argument("--tags-jsonl", type=Path, default=None, help="Optional Stage 2/3 clip_tags.jsonl for summary_zh.")
    parser.add_argument(
        "--labels-json",
        type=Path,
        default=None,
        help="Per-scenario labels: subtype_labels, reject_labels, metric_labels, span_anchors, vlm_anchors, legend_labels.",
    )
    parser.add_argument("--copy-media", action="store_true", help="Copy media instead of creating relative symlinks.")
    parser.add_argument("--only-with-media", action="store_true", help="Skip records that have neither video nor plot.")
    parser.add_argument("--web-safe-video", action="store_true", help="Transcode oversized/non-web MP4s to browser-safe H.264.")
    args = parser.parse_args()

    stats = build_check_html(
        main_jsonl=args.input_jsonl,
        output_dir=args.output_dir,
        title=args.title,
        video_dirs=args.video_dir,
        diag_dirs=args.diag_dir,
        stage4a_jsonl=args.stage4a_jsonl,
        stage4b_jsonl=args.stage4b_jsonl,
        tags_jsonl=args.tags_jsonl,
        extra_labels_json=args.labels_json,
        copy_media=args.copy_media,
        only_with_media=args.only_with_media,
        web_safe_video=args.web_safe_video,
    )
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
