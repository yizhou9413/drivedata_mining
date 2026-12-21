#!/usr/bin/env python3
"""Build per-kind dynamic review pages for the highway scenarios."""

import html
from pathlib import Path
from urllib.parse import urlencode

from gen_html.build_check_html import _page

TITLES = {"highway_go_straight": "高速直行", "highway_straight_lane_change": "高速变道", "roundabout": "环岛"}
PAGE_SIZE = 100


def page_name(kind):
    return f"{kind}.html"


def row_label(kind, row):
    if kind == "highway_go_straight":
        from build_highway_review import HIGHWAY_ROAD_CLASSES
        return HIGHWAY_ROAD_CLASSES.get(row.get("sub_type"), row.get("sub_type_zh") or "待复核")
    if kind == "highway_straight_lane_change":
        from build_highway_review import LANE_CHANGE_CLASSES, LANE_CHANGE_STATUSES
        evidence = row.get("lane_change_evidence") or {}
        maneuver = evidence.get("maneuver_type")
        if maneuver in LANE_CHANGE_CLASSES:
            return LANE_CHANGE_CLASSES[maneuver]
        return LANE_CHANGE_STATUSES.get(evidence.get("status"), row.get("sub_type_zh") or "待复核")
    from build_highway_review import ROUNDABOUT_MAP_LABELS
    return ROUNDABOUT_MAP_LABELS.get(row.get("sub_type"), row.get("sub_type_zh") or "待复核")


def span_label(row):
    start, end = row.get("start_video_id"), row.get("end_video_id")
    if type(start) is int and type(end) is int:
        return f"{start}–{end} 帧"
    return "待标注"


def row_anchors(row):
    anchors = dict(row.get("event_frames") or {})
    if not any(type(anchors.get(key)) is int for key in ("start_frame", "end_frame")) \
            and type(row.get("start_video_id")) is int and type(row.get("end_video_id")) is int:
        anchors["start_frame"] = row.get("start_video_id")
        anchors["end_frame"] = row.get("end_video_id")
    event = (row.get("lane_change_evidence") or {}).get("event") or {}
    if not any(type(anchors.get(key)) is int for key in ("start_frame", "end_frame")) and event:
        anchors["start_frame"] = event.get("start_frame")
        anchors["end_frame"] = event.get("end_frame")
        anchors["key_frame"] = event.get("key_frame") if event.get("key_frame") is not None else event.get("crossing_frame")
    rb = row.get("roundabout_evidence") or {}
    if not any(type(anchors.get(key)) is int for key in ("start_frame", "end_frame")) and rb:
        anchors["start_frame"] = rb.get("start_frame")
        anchors["end_frame"] = rb.get("end_frame")
    return anchors


def overview(kind, summary, rows, search, page):
    title = TITLES[kind]
    nav = " · ".join(
        f'<strong aria-current="page">{label}</strong>' if name == kind
        else f'<a href="/review/{name}.html">{label}</a>'
        for name, label in TITLES.items()
    )
    normalized = search.casefold()
    matched = [row for row in rows if not normalized
               or normalized in (row.get("scene_token") or "").casefold()
               or normalized in row["clip_id"].casefold()]
    num_pages = max(1, (len(matched) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = max(1, min(page, num_pages))
    first = (page - 1) * PAGE_SIZE
    records = []
    for row in matched[first:first + PAGE_SIZE]:
        link = f'/review/{kind}/{html.escape(row["clip_id"], quote=True)}'
        scene = html.escape(row.get("scene_token") or row["clip_id"])
        reason = html.escape(str(row.get("reason") or ""))
        records.append(
            f'<tr><td><a href="{link}">{scene}</a></td>'
            f'<td>{html.escape(row_label(kind, row))}</td><td>{reason}</td>'
            f'<td>{span_label(row)}</td></tr>'
        )
    if not records:
        records.append('<tr><td colspan="4">当前没有匹配的候选。</td></tr>')

    pages = []
    for target, label in ((page - 1, "上一页"), (page + 1, "下一页")):
        if 1 <= target <= num_pages:
            href = page_name(kind) + "?" + urlencode({"q": search, "page": target})
            pages.append(f'<a href="{html.escape(href, quote=True)}">{label}</a>')
    pagination = " · ".join([f"第 {page:,} / {num_pages:,} 页，共 {len(matched):,} 条"] + pages)
    hits = summary.get("hits")
    if hits is None:
        hits = summary.get("matched_clips")
    if hits is None:
        hits = len(rows)
    state = "扫描完成" if summary.get("status") == "complete" else "扫描进行中"
    processed, eligible = summary.get("processed"), summary.get("eligible")
    if type(processed) is int and type(eligible) is int and eligible:
        progress = f'{state} · 已处理 {processed:,} / {eligible:,} · 命中 {hits:,} 条'
    else:
        progress = f'{state} · 命中 {hits:,} 条'
    heading = f'<h1>{html.escape(title)}</h1><nav aria-label="场景切换">{nav}</nav>'
    return _page(title, heading, f"""
<p>{progress}</p>
<form method="get" action="{page_name(kind)}">
<label>场景编号或 clip ID <input name="q" value="{html.escape(search, quote=True)}"></label>
<button type="submit">查找</button> <a href="{page_name(kind)}">刷新结果</a>
</form>
<p>{pagination}</p>
<table><thead><tr><th>场景</th><th>类别</th><th>说明</th><th>区间</th></tr></thead>
<tbody>{''.join(records)}</tbody></table>
<p>{pagination}</p>
""")


def detail_page(kind, hits_row, batch_row=None):
    from build_highway_review import playback_html
    from filter_roundabout_map import video_capture_rate

    clip_id = hits_row["clip_id"]
    title = TITLES[kind]
    if batch_row is not None:
        count = batch_row.get("total_video_frames")
        rate = batch_row.get("video_container_fps")
        anchors = {key: batch_row.get("event_frames", {}).get(key)
                   for key in ("start_frame", "key_frame", "end_frame")}
    else:
        count = hits_row.get("total_video_frames")
        rate = None
        anchors = row_anchors(hits_row)
    if not rate:
        try:
            rate = video_capture_rate(Path(hits_row.get("video_path") or ""))
        except (TypeError, ValueError):
            rate = None
    count = count if type(count) is int and count > 0 else 0
    rate = rate or 2
    anchor_values = {key: value if type(value) is int and 0 <= value < count else None
                     for key, value in anchors.items()}
    reason = html.escape(str(hits_row.get("reason") or ""))
    label = html.escape(row_label(kind, hits_row))
    annotation = f'<p><strong>{label}</strong> · {reason}</p><p>区间：{span_label(hits_row)}</p>'
    jumps = "".join(
        f'<button type="button" data-jump="{key}">{zh}</button>'
        for key, zh in (("start_frame", "事件起点"), ("key_frame", "事件关键帧"), ("end_frame", "事件终点"))
    )
    body = f"""
<a class="back-btn" href="/review/{kind}.html">← 返回{html.escape(title)}候选列表</a>
<section class="dynamic-review" data-clip="{html.escape(clip_id, quote=True)}" data-kind="{kind}"
  data-status-url="/review/{kind}/{html.escape(clip_id, quote=True)}/status"
  data-trajectory-url="/trajectory/{html.escape(clip_id, quote=True)}.json" data-max-frame="{count - 1}">
{annotation}
{playback_html(count, rate, anchor_values, defer_media=True)}
<div class="review-controls">{jumps}
<button type="button" data-step="-1">上一帧</button>
<button type="button" data-step="1">下一帧</button></div>
<section class="motion-panel"><h2>自车轨迹（俯视）</h2>
<canvas id="trajectory" width="600" height="390" hidden></canvas>
<p class="sub trajectory-state">正在读取轨迹。</p></section>
</section>
<section id="manual-review" data-clip="{html.escape(clip_id, quote=True)}"></section>
<script src="/highway-review-form.js" defer></script>
"""
    return _page(f"{html.escape(hits_row.get('scene_token') or clip_id)}", f'<h1>{html.escape(title)}</h1>', body)
