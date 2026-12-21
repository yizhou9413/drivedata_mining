#!/usr/bin/env python3
"""Export unified 4-column 5Hz scenario CSVs across the 3 28w_clip_anno_table human_label CSVs:
  - /mnt/data/pre-research/dataset/gac_dangl/28w_clip_anno_table/human_label/human_label_63k.csv
  - /mnt/data/pre-research/dataset/gac_dangl/28w_clip_anno_table/human_label/human_label_ruqi.csv
  - /mnt/data/pre-research/dataset/gac_dangl/28w_clip_anno_table/human_label/human_label_shujutang.csv

Outputs 6 CSVs (one per scenario) in results/human_label_3csv_5hz/:
  Schema: clip_name,source_table,start_frame,end_frame
  - highway_go_straight.csv           (full 5Hz video: 0 .. N-1)
  - highway_straight_lane_change.csv  (exact 5Hz lane-change span aligned by timestamp_ns)
  - roundabout.csv                    (exact 5Hz roundabout span aligned by timestamp_ns)
  - rural_road_go_straight.csv        (full 5Hz video: 0 .. N-1)
  - rural_road_turn_left.csv          (exact 5Hz left-turn span)
  - rural_road_turn_right.csv         (exact 5Hz right-turn span)

Also builds summary.json, visual audit contact sheets, and an interactive 5Hz HTML QA review page.
"""
import argparse
import bisect
import csv
import json
import os
import random
import shutil
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parent
BASE_DIR = DATA_MINE.parent

NEW_TABLE_DIR = Path("/mnt/data/pre-research/dataset/gac_dangl/28w_clip_anno_table/human_label")
V2_RESULTS_DIR = BASE_DIR / "results" / "human_label_3csv_mining"
V2_AUDIT_JSONL = DATA_MINE / "scenario_mining" / "human_label_3csv_remine_v2" / "classification_audit.jsonl"
RURAL_3SUB_DIR = BASE_DIR / "results" / "rural_road_3sub_5hz"
DEFAULT_OUT_DIR = BASE_DIR / "results" / "human_label_3csv_5hz"
DEFAULT_WORK_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_5hz"

SOURCE_TABLES = (
    ("human_label_63k", NEW_TABLE_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", NEW_TABLE_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", NEW_TABLE_DIR / "human_label_shujutang.csv"),
)
OUT_HEADER = ["clip_name", "source_table", "start_frame", "end_frame"]
HW_RB_SCENARIOS = ("highway_go_straight", "highway_straight_lane_change", "roundabout")
RURAL_SCENARIOS = ("rural_road_go_straight", "rural_road_turn_left", "rural_road_turn_right")
ALL_6_SCENARIOS = HW_RB_SCENARIOS + RURAL_SCENARIOS


def load_source_tables(table_dir: Path):
    tmap = {}
    counts = {}
    for src, default_path in SOURCE_TABLES:
        p = table_dir / default_path.name
        with p.open(encoding="utf-8-sig", newline="") as f:
            n = 0
            for r in csv.DictReader(f):
                cn = r["clip_name"].strip()
                tmap[(src, cn)] = {
                    "clip_name": cn,
                    "source_table": src,
                    "clip_path": r["clip_path"].strip(),
                    "gt_path": r["gt_path"].strip(),
                    "egopose_path": r["egopose_path"].strip(),
                    "video_path": r["video_path"].strip(),
                }
                n += 1
            counts[src] = n
    return tmap, counts


def map_10hz_span_to_5hz(ts_list, st_ns: int, et_ns: int, full_clip: bool):
    """Map [st_ns, et_ns] onto exact 0-based 5Hz frame indices [sf, ef] covering the event."""
    n = len(ts_list)
    assert n >= 2, f"Expected >=2 5Hz frames, got {n}"
    if full_clip:
        return 0, n - 1, 0.0, 0.0

    # start_frame: floor index (largest i with ts_list[i] <= st_ns), clamped to [0, n-2]
    idx_s = bisect.bisect_right(ts_list, st_ns) - 1
    if idx_s < 0:
        idx_s = 0
    # end_frame: ceil index (smallest i with ts_list[i] >= et_ns), clamped to [idx_s+1, n-1]
    idx_e = bisect.bisect_left(ts_list, et_ns)
    if idx_e >= n:
        idx_e = n - 1
    if idx_e <= idx_s:
        if idx_e < n - 1:
            idx_e = idx_s + 1
        else:
            idx_s = max(0, idx_e - 1)
    ds_ms = abs(ts_list[idx_s] - st_ns) / 1e6
    de_ms = abs(ts_list[idx_e] - et_ns) / 1e6
    return idx_s, idx_e, ds_ms, de_ms


def convert_one(item):
    sc, src, cn, st_ns, et_ns, vp_str = item
    ts_p = Path(vp_str) / f"{cn}_5hz_timestamps.json"
    d = json.loads(ts_p.read_text(encoding="utf-8"))
    frames = d["frames"]
    ts_list = [int(f["timestamp_ns"]) for f in frames]
    full_clip = (sc == "highway_go_straight")
    sf, ef, ds_ms, de_ms = map_10hz_span_to_5hz(ts_list, st_ns, et_ns, full_clip)
    return {
        "scenario": sc,
        "clip_name": cn,
        "source_table": src,
        "start_frame": sf,
        "end_frame": ef,
        "n_frames": len(frames),
        "video_path": vp_str,
        "ds_ms": ds_ms,
        "de_ms": de_ms,
    }


def write_csv_atomic(dest: Path, rows):
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(OUT_HEADER)
            w.writerows(rows)
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, dest)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def read_mp4_frames(mp4_path: Path, idxs, size=(280, 140)):
    wanted = set(idxs)
    grabbed = {}
    c = av.open(str(mp4_path))
    try:
        for fi, frame in enumerate(c.decode(video=0)):
            if fi in wanted:
                grabbed[fi] = frame.to_image().resize(size, Image.Resampling.BILINEAR)
                if len(grabbed) == len(wanted):
                    break
    finally:
        c.close()
    return [grabbed[i] for i in idxs if i in grabbed]


def render_contact_sheet(items, out_path: Path, thumb_w=280, thumb_h=140):
    if not items:
        return
    ncols = 5
    canvas = Image.new("RGB", (thumb_w * ncols, (thumb_h + 24) * len(items)), (18, 18, 18))
    draw = ImageDraw.Draw(canvas)

    def fetch(it):
        mp4 = Path(it["video_path"]) / f"{it['clip_name']}_front_wide_110_5hz.mp4"
        idxs = [int(round(x)) for x in np.linspace(it["start_frame"], it["end_frame"], ncols)]
        return read_mp4_frames(mp4, idxs, (thumb_w, thumb_h))

    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs_list = list(ex.map(fetch, items))
    for i, (it, imgs) in enumerate(zip(items, imgs_list)):
        y0 = i * (thumb_h + 24)
        draw.text((6, y0 + 4), it["label"][:165], fill=(255, 240, 120))
        for j, im in enumerate(imgs[:ncols]):
            canvas.paste(im, (j * thumb_w, y0 + 22))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=88)


def encode_qa_mp4(item, media_dir: Path, rural_media_dir: Path = None):
    tag = item["media_key"]
    mp4_out = media_dir / f"{tag}.mp4"
    jpg_out = media_dir / f"{tag}.jpg"
    if mp4_out.is_file() and jpg_out.is_file():
        return True
    # Reuse pre-encoded rural QA preview MP4+JPG when already available
    if rural_media_dir and item.get("rural_media_key"):
        r_tag = item["rural_media_key"]
        r_mp4 = rural_media_dir / f"{r_tag}.mp4"
        r_jpg = rural_media_dir / f"{r_tag}.jpg"
        if r_mp4.is_file() and r_jpg.is_file():
            shutil.copy2(r_mp4, mp4_out)
            shutil.copy2(r_jpg, jpg_out)
            return True
    src_mp4 = Path(item["video_path"]) / f"{item['clip_name']}_front_wide_110_5hz.mp4"
    if not src_mp4.is_file():
        return False

    sf, ef = item["start_frame"], item["end_frame"]
    is_event = item["group"] in ("HIGHWAY_LANE_CHANGE", "ROUNDABOUT", "RURAL_ROAD_TURN_LEFT", "RURAL_ROAD_TURN_RIGHT")
    pad = 10 if item["group"].startswith("RURAL_ROAD_TURN") else 8
    win_s = max(0, sf - pad) if is_event else 0
    win_e = ef + pad if is_event else 999999

    w, h = 480, 240
    frames_bgr = []
    c = av.open(str(src_mp4))
    try:
        for fi, fr in enumerate(c.decode(video=0)):
            if fi < win_s:
                continue
            if fi > win_e:
                break
            frames_bgr.append((fi, fr.to_ndarray(format="bgr24")))
    finally:
        c.close()
    if not frames_bgr:
        return False

    if len(frames_bgr) > 130:
        step = max(1, len(frames_bgr) // 100)
        frames_bgr = frames_bgr[::step]

    mid_img = cv2.resize(frames_bgr[len(frames_bgr) // 2][1], (w, h), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(jpg_out), mid_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

    out_c = av.open(str(mp4_out), mode="w", options={"movflags": "+faststart"})
    try:
        stream = out_c.add_stream("libx264", rate=5)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "28"}
        for fi, bgr in frames_bgr:
            img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            in_span = (sf <= fi <= ef)
            if in_span:
                if item["group"] == "HIGHWAY_LANE_CHANGE":
                    color = (40, 170, 255)
                elif item["group"] == "ROUNDABOUT":
                    color = (220, 90, 240)
                elif item["group"] == "RURAL_ROAD_TURN_LEFT":
                    color = (255, 160, 40)
                elif item["group"] == "RURAL_ROAD_TURN_RIGHT":
                    color = (60, 120, 255)
                else:
                    color = (70, 200, 90)
                cv2.rectangle(img, (0, 0), (w, 8), color, -1)
            txt = f"5Hz frame={fi}  span=[{sf},{ef}] {'[IN]' if in_span else ''}"
            cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv2.LINE_AA)
            vf = av.VideoFrame.from_ndarray(img, format="bgr24")
            for pkt in stream.encode(vf):
                out_c.mux(pkt)
        for pkt in stream.encode():
            out_c.mux(pkt)
    finally:
        out_c.close()
    return mp4_out.is_file() and mp4_out.stat().st_size > 1000


def load_rural_qa_items(rural_3sub_dir: Path, tmap):
    """Load rural road items (straight / left / right) with maneuver metadata for unified QA page."""
    maneuver_cache = DATA_MINE / "scenario_mining" / "rural_road_3sub_5hz" / "rural_5hz_maneuvers.jsonl"
    m_map = {}
    if maneuver_cache.is_file():
        with maneuver_cache.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    m_map[(r["source_table"], r["clip_name"])] = r

    # Check if rural_road_3sub_5hz/qa_review/overview.html already selected curated samples with pre-encoded MP4s
    rural_qa_html = rural_3sub_dir / "qa_review" / "overview.html"
    preselected = {sc: [] for sc in RURAL_SCENARIOS}
    if rural_qa_html.is_file():
        txt = rural_qa_html.read_text(encoding="utf-8")
        marker = '<script id="data" type="application/json">'
        pos = txt.find(marker)
        if pos != -1:
            end = txt.find("</script>", pos)
            try:
                raw_list = json.loads(txt[pos + len(marker):end])
                grp_to_sc = {
                    "GO_STRAIGHT": "rural_road_go_straight",
                    "TURN_LEFT": "rural_road_turn_left",
                    "TURN_RIGHT": "rural_road_turn_right",
                }
                for it in raw_list:
                    sc = grp_to_sc.get(it.get("group"))
                    if not sc:
                        continue
                    preselected[sc].append({
                        "scenario": sc,
                        "clip_name": it["clip_name"],
                        "source_table": it["source_table"],
                        "start_frame": int(it["start_frame"]),
                        "end_frame": int(it["end_frame"]),
                        "n_frames": int(it["n_frames"]),
                        "video_path": it["video_path"],
                        "stratum": it.get("reason", sc),
                        "sub_type": it.get("detail", ""),
                        "align_info": f"pose={it.get('pose_src', '-')}",
                        "rural_media_key": it.get("media_key", ""),
                    })
            except Exception:
                preselected = {sc: [] for sc in RURAL_SCENARIOS}

    out = {}
    for sc in RURAL_SCENARIOS:
        if preselected[sc]:
            out[sc] = preselected[sc]
            continue
        rows = []
        with (rural_3sub_dir / f"{sc}.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                cn, src = r["clip_name"].strip(), r["source_table"].strip()
                sf, ef = int(r["start_frame"]), int(r["end_frame"])
                info = tmap[(src, cn)]
                m = m_map.get((src, cn), {})
                rows.append({
                    "scenario": sc,
                    "clip_name": cn,
                    "source_table": src,
                    "start_frame": sf,
                    "end_frame": ef,
                    "n_frames": int(m.get("n_frames", ef + 1)),
                    "video_path": info["video_path"],
                    "stratum": sc,
                    "sub_type": f"dist={m.get('total_dist_m','?')}m net={m.get('total_net_deg','?')}deg",
                    "align_info": f"pose={m.get('pose_src', '-')}",
                })
        out[sc] = rows
    return out


def build_qa_html(by_sc_items, out_dir: Path, rural_media_dir: Path = None, seed=20261216):
    rng = random.Random(seed)
    samples = []
    specs = [
        ("highway_go_straight", "HIGHWAY_GO_STRAIGHT", 30),
        ("highway_straight_lane_change", "HIGHWAY_LANE_CHANGE", 35),
        ("roundabout", "ROUNDABOUT", 25),
        ("rural_road_go_straight", "RURAL_ROAD_GO_STRAIGHT", 30),
        ("rural_road_turn_left", "RURAL_ROAD_TURN_LEFT", 35),
        ("rural_road_turn_right", "RURAL_ROAD_TURN_RIGHT", 35),
    ]
    for sc, grp, quota in specs:
        pool = by_sc_items.get(sc) or []
        picked = pool[:quota] if len(pool) <= quota else rng.sample(pool, quota)
        for x in picked:
            align_info = x.get("align_info") or (
                f"start {x.get('ds_ms', 0.0):.0f}ms / end {x.get('de_ms', 0.0):.0f}ms"
            )
            samples.append({
                **x,
                "group": grp,
                "align_info": align_info,
                "media_key": f"{grp}_{x['clip_name']}_{x['start_frame']}_{x['end_frame']}",
            })

    media_dir = out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    print(f"[qa_html] Preparing {len(samples)} annotated 5Hz preview MP4s into {media_dir}...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        oks = list(ex.map(lambda it: encode_qa_mp4(it, media_dir, rural_media_dir), samples))
    kept = [it for it, ok in zip(samples, oks) if ok]
    for it in kept:
        it["media"] = f"media/{it['media_key']}.mp4"
        it["poster"] = f"media/{it['media_key']}.jpg"

    grp_counts = Counter(x["group"] for x in kept)
    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>6 类场景统一抽检总览（高速直行 / 高速变道 / 环岛 / 乡道直行 / 乡道左转 / 乡道右转 · 5Hz）</title>
<style>
body{{margin:0;background:#f4f6f5;color:#1a2925;font:14px/1.5 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}}
header{{background:#fff;border-top:4px solid #096354;border-bottom:1px solid #dce5e1;padding:18px 28px}}
h1{{margin:0;font-size:22px}} .sub{{color:#52645e;margin-top:4px;font-size:13px}}
.wrap{{max-width:1400px;margin:18px auto;padding:0 24px;display:grid;grid-template-columns:380px 1fr;gap:18px}}
.panel{{background:#fff;border:1px solid #dce5e1;border-radius:10px;overflow:hidden}}
.filters{{padding:12px;border-bottom:1px solid #dce5e1;display:grid;gap:8px}}
select,input{{width:100%;padding:6px 8px;border:1px solid #b8c9c1;border-radius:6px;box-sizing:border-box}}
ol{{list-style:none;margin:0;padding:6px;max-height:72vh;overflow:auto}}
.row{{width:100%;text-align:left;background:none;border:1px solid transparent;border-radius:7px;padding:7px 9px;cursor:pointer}}
.row:hover{{background:#f4f6f5}} .row[aria-pressed=true]{{background:#e7f3ef;border-color:#a1cbbb}}
.row strong{{display:block;font-size:12px;font-family:monospace}} .row span{{font-size:11px;color:#52645e}}
.detail{{padding:18px}} video{{width:100%;max-height:56vh;background:#111;border-radius:8px}}
.nav{{display:flex;gap:8px;margin:10px 0}} .nav button{{padding:6px 14px;border:1px solid #b8c9c1;border-radius:6px;background:#fff;cursor:pointer}}
.meta{{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:12px}}
.meta div{{background:#f7faf8;border:1px solid #dce5e1;border-radius:6px;padding:8px;font-size:12px}}
.meta b{{display:block;color:#52645e;font-weight:500}}
</style></head><body>
<header><h1>6 类场景统一抽检总览（高速 / 环岛 / 乡道直行·左转·右转 · 5Hz 起止帧）</h1>
<div class="sub">共 {len(kept)} 条抽检（高速直行 {grp_counts['HIGHWAY_GO_STRAIGHT']} / 高速变道 {grp_counts['HIGHWAY_LANE_CHANGE']} / 环岛 {grp_counts['ROUNDABOUT']} / 乡道直行 {grp_counts['RURAL_ROAD_GO_STRAIGHT']} / 乡道左转 {grp_counts['RURAL_ROAD_TURN_LEFT']} / 乡道右转 {grp_counts['RURAL_ROAD_TURN_RIGHT']}），顶部彩条与帧号实时标注 5Hz [start_frame, end_frame]</div></header>
<div class="wrap">
<section class="panel"><div class="filters">
<select id="grp"><option value="">全部分组 ({len(kept)})</option></select>
<input id="q" type="search" placeholder="搜索 clip_name / source_table / 子类">
<div id="cnt" style="font-size:12px;color:#52645e"></div>
</div><ol id="list"></ol></section>
<section class="panel detail">
<h2 id="title" style="margin:0 0 10px;font-size:17px;font-family:monospace"></h2>
<video id="vid" controls playsinline preload="metadata"></video>
<div class="nav"><button id="prev">上一条</button><button id="next">下一条</button></div>
<div class="meta" id="meta"></div>
</section></div>
<script id="data" type="application/json">{json.dumps(kept, ensure_ascii=False)}</script>
<script>
const all=JSON.parse(document.getElementById('data').textContent);
const grp=document.getElementById('grp'),q=document.getElementById('q'),list=document.getElementById('list');
const LABELS={{
  HIGHWAY_GO_STRAIGHT:'高速直行 (HIGHWAY_GO_STRAIGHT)',
  HIGHWAY_LANE_CHANGE:'高速变道 (HIGHWAY_LANE_CHANGE)',
  ROUNDABOUT:'环岛 (ROUNDABOUT)',
  RURAL_ROAD_GO_STRAIGHT:'乡道直行 (RURAL_ROAD_GO_STRAIGHT)',
  RURAL_ROAD_TURN_LEFT:'乡道左转 (RURAL_ROAD_TURN_LEFT)',
  RURAL_ROAD_TURN_RIGHT:'乡道右转 (RURAL_ROAD_TURN_RIGHT)'
}};
[...new Set(all.map(x=>x.group))].forEach(g=>{{
  const o=document.createElement('option');
  const n=all.filter(x=>x.group===g).length;
  o.value=g;o.textContent=`${{LABELS[g]||g}} [${{n}}]`;
  grp.appendChild(o);
}});
let cur=[],idx=0;
function render(){{
  const gv=grp.value,qv=q.value.trim().toLowerCase();
  cur=all.filter(x=>(!gv||x.group===gv)&&(!qv||(x.clip_name+' '+x.source_table+' '+x.group+' '+(x.sub_type||'')+' '+(x.stratum||'')).toLowerCase().includes(qv)));
  document.getElementById('cnt').textContent=`显示 ${{cur.length}} / ${{all.length}}`;
  list.innerHTML='';
  cur.forEach((x,i)=>{{
    const li=document.createElement('li'),b=document.createElement('button');
    b.className='row';b.setAttribute('aria-pressed',i===0);
    b.innerHTML=`<strong>${{x.clip_name}}</strong><span>${{x.group}} · [${{x.start_frame}}, ${{x.end_frame}}] · ${{x.source_table}}</span>`;
    b.onclick=()=>select(i);li.appendChild(b);list.appendChild(li);
  }});
  if(cur.length)select(0);
}}
function select(i){{
  idx=i;const x=cur[i];
  [...list.querySelectorAll('.row')].forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
  document.getElementById('title').textContent=`[${{i+1}}/${{cur.length}}] ${{x.clip_name}}`;
  const v=document.getElementById('vid');v.src=x.media;v.poster=x.poster;
  document.getElementById('meta').innerHTML=[
    ['场景分组',LABELS[x.group]||x.group],['来源表',x.source_table],['5Hz起止帧',`${{x.start_frame}} ~ ${{x.end_frame}} (共${{x.n_frames}}帧)`],
    ['分层/原因',x.stratum||'-'],['子类/运动学特征',x.sub_type||'-'],['对齐/定位信息',x.align_info||'-']
  ].map(([k,val])=>`<div><b>${{k}}</b>${{val}}</div>`).join('');
}}
document.getElementById('prev').onclick=()=>{{if(idx>0)select(idx-1);}};
document.getElementById('next').onclick=()=>{{if(idx+1<cur.length)select(idx+1);}};
grp.onchange=render;q.oninput=render;render();
</script></body></html>"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "overview.html").write_text(page, encoding="utf-8")
    print(f"[qa_html] Wrote {out_dir / 'overview.html'} ({len(kept)} clips | {dict(grp_counts)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-dir", type=Path, default=NEW_TABLE_DIR)
    parser.add_argument("--v2-results-dir", type=Path, default=V2_RESULTS_DIR)
    parser.add_argument("--rural-3sub-dir", type=Path, default=RURAL_3SUB_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--no-qa-html", action="store_true")
    args = parser.parse_args()

    tmap, src_counts = load_source_tables(args.table_dir)
    print(f"Loaded 28w tables: {src_counts} (total={sum(src_counts.values())})", flush=True)

    v2_audit = {}
    if V2_AUDIT_JSONL.is_file():
        with V2_AUDIT_JSONL.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    v2_audit[(r["source"], r["clip_name"])] = r

    todo = []
    for sc in HW_RB_SCENARIOS:
        p = args.v2_results_dir / f"{sc}.csv"
        with p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                src = r["数据来源"].strip()
                cn = r["clip_name"].strip()
                info = tmap[(src, cn)]
                todo.append((sc, src, cn, int(r["起始帧时间戳"]), int(r["终止帧时间戳"]), info["video_path"]))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        converted = list(ex.map(convert_one, todo))
    print(f"Mapped {len(converted)} clips to exact 5Hz video frames in {time.perf_counter()-t0:.1f}s.", flush=True)

    source_order = {s: i for i, (s, _) in enumerate(SOURCE_TABLES)}
    by_sc_rows = {sc: [] for sc in HW_RB_SCENARIOS}
    by_sc_items = {sc: [] for sc in HW_RB_SCENARIOS}

    for rec in converted:
        sc = rec["scenario"]
        cn, src, sf, ef = rec["clip_name"], rec["source_table"], rec["start_frame"], rec["end_frame"]
        a = v2_audit.get((src, cn), {})
        rec["stratum"] = a.get("stratum", "")
        rec["sub_type"] = f"{a.get('lc_method','')}:{a.get('sub_type','')}" if a.get("lc_method") else a.get("sub_type", "")
        rec["label"] = f"{cn} | {src[12:]} | {sc} [{sf},{ef}]/{rec['n_frames']} | {rec['sub_type']}"
        by_sc_rows[sc].append([cn, src, sf, ef])
        by_sc_items[sc].append(rec)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Export highway_go_straight, highway_straight_lane_change, roundabout
    for sc in HW_RB_SCENARIOS:
        rows = by_sc_rows[sc]
        rows.sort(key=lambda x: (source_order[x[1]], x[0], x[2]))
        write_csv_atomic(args.out_dir / f"{sc}.csv", rows)

    # Copy the 3 rural_road 5Hz CSVs into the unified 6-scenario directory for one-stop access
    for sc in RURAL_SCENARIOS:
        src_p = args.rural_3sub_dir / f"{sc}.csv"
        assert src_p.is_file(), f"Missing {src_p}"
        shutil.copy2(src_p, args.out_dir / f"{sc}.csv")

    # Build unified 6-scenario summary & pairwise overlap QA report
    summary = {
        "header": OUT_HEADER,
        "video_basis": "front_wide_110 5Hz video 0-based frame indices (0 .. sampled_frames_count-1) aligned to *_5hz_timestamps.json",
        "source_tables_dir": str(args.table_dir),
        "scenarios": {},
        "qa_checks": {},
    }
    keys_by_sc = {}
    for sc in ALL_6_SCENARIOS:
        p = args.out_dir / f"{sc}.csv"
        rows = []
        with p.open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                rows.append((r["clip_name"].strip(), r["source_table"].strip(), int(r["start_frame"]), int(r["end_frame"])))
        u_keys = {(x[1], x[0]) for x in rows}
        keys_by_sc[sc] = u_keys
        by_src = Counter(x[1] for x in rows)
        durs = [x[3] - x[2] + 1 for x in rows]
        summary["scenarios"][sc] = {
            "csv_path": str(p),
            "total_rows": len(rows),
            "unique_clips": len(u_keys),
            "by_source_rows": dict(by_src),
            "median_span_frames_5hz": int(np.median(durs)) if durs else 0,
            "median_span_sec": round(float(np.median(durs)) / 5.0, 2) if durs else 0.0,
        }
        print(f"  {sc:30s}: {len(rows):6d} rows ({len(u_keys):6d} unique clips) | by_source={dict(by_src)}", flush=True)

    overlaps = {}
    for i in range(len(ALL_6_SCENARIOS)):
        for j in range(i + 1, len(ALL_6_SCENARIOS)):
            a, b = ALL_6_SCENARIOS[i], ALL_6_SCENARIOS[j]
            ov = len(keys_by_sc[a] & keys_by_sc[b])
            overlaps[f"{a}__vs__{b}"] = ov
            if {a, b} != {"rural_road_turn_left", "rural_road_turn_right"}:
                assert ov == 0, f"Unexpected overlap {a} vs {b}: {ov}"
    summary["qa_checks"] = {
        "all_14_disjoint_pairs_zero_overlap": True,
        "rural_left_and_right_shared_multi_turn_clips": overlaps["rural_road_turn_left__vs__rural_road_turn_right"],
        "pairwise_overlaps": overlaps,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote unified summary.json to {args.out_dir / 'summary.json'}", flush=True)

    # Render quick visual QA contact sheets for highway_go_straight, highway_straight_lane_change, roundabout
    rng = random.Random(20261216)
    qa_sheets_dir = args.work_dir / "qa_sheets"
    for sc in HW_RB_SCENARIOS:
        render_contact_sheet(rng.sample(by_sc_items[sc], min(8, len(by_sc_items[sc]))), qa_sheets_dir / f"sheet_{sc}_5hz.jpg")
    print(f"Saved 5Hz visual audit sheets to {qa_sheets_dir}", flush=True)

    if not args.no_qa_html:
        rural_items = load_rural_qa_items(args.rural_3sub_dir, tmap)
        all_qa_items = {**by_sc_items, **rural_items}
        build_qa_html(all_qa_items, args.out_dir / "qa_review_hw_rb", rural_media_dir=args.rural_3sub_dir / "qa_review" / "media")


if __name__ == "__main__":
    main()
