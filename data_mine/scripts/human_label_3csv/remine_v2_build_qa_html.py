#!/usr/bin/env python3
"""Generate an interactive HTML QA review page sampling:
  - newly recovered highway_go_straight (30)
  - newly recovered highway_straight_lane_change (30)
  - roundabout (20, prioritizing newly recovered)
  - remaining unclassified clips (40, to verify zero missed highways/roundabouts)
"""
import argparse
import csv
import html
import json
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_MINE = SCRIPT_DIR.parents[1]
BASE_DIR = DATA_MINE.parent
INPUT_DIR = BASE_DIR / "inputs"
WORK_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_remine_v2"
RESULTS_DIR = BASE_DIR / "results" / "human_label_3csv_mining"
V1_BACKUP_DIR = DATA_MINE / "archive" / "results_human_label_3csv_mining_v1"

sys.path.insert(0, str(SCRIPT_DIR))
import scan_oss_clips as oss


def encode_preview_mp4(item, media_dir: Path):
    cn = item["clip_name"]
    cp = Path(item["clip_path"])
    mp4_path = media_dir / f"{cn}.mp4"
    jpg_path = media_dir / f"{cn}.jpg"
    if mp4_path.is_file() and jpg_path.is_file():
        return True
    try:
        frames, _ = oss.list_camera_frames(cp)
    except OSError:
        return False
    if not frames:
        return False
    # Sample at ~5fps (every 2nd frame for 10Hz) capped to 120 frames
    step = max(1, len(frames) // 100)
    picked = frames[::step]
    mid = picked[len(picked) // 2]
    bgr0 = cv2.imread(str(cp / oss.FRONT_VIEW / mid[2]))
    if bgr0 is None:
        return False
    h, w = 240, 480
    cv2.imwrite(str(jpg_path), cv2.resize(bgr0, (w, h), interpolation=cv2.INTER_AREA), [int(cv2.IMWRITE_JPEG_QUALITY), 80])

    # Encode browser-compatible H.264 MP4 directly via PyAV
    container = av.open(str(mp4_path), mode="w", options={"movflags": "+faststart"})
    try:
        stream = container.add_stream("libx264", rate=6)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"preset": "ultrafast", "crf": "28"}
        for f in picked:
            img = cv2.imread(str(cp / oss.FRONT_VIEW / f[2]))
            if img is None:
                continue
            resized = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            fid = f[0]
            sf, ef = item.get("start_frame"), item.get("end_frame")
            if sf is not None and ef is not None and sf <= fid <= ef:
                color = (40, 180, 255) if item["group"].startswith("LC") else (70, 200, 90)
                cv2.rectangle(resized, (0, 0), (w, 6), color, -1)
            frame = av.VideoFrame.from_ndarray(resized, format="bgr24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
    finally:
        container.close()
    return mp4_path.is_file() and mp4_path.stat().st_size > 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR / "qa_review_v2")
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()

    cp_map = {}
    for src in ("human_label_63k", "human_label_ruqi", "human_label_shujutang"):
        with (INPUT_DIR / f"{src}.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                cp_map[(src, r["clip_name"].strip())] = r["clip_path"].strip()

    v1_sets = {}
    for sc in ("highway_go_straight", "highway_straight_lane_change", "roundabout"):
        p = V1_BACKUP_DIR / f"{sc}.csv"
        s = set()
        if p.is_file():
            with p.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    s.add((r["数据来源"], r["clip_name"].strip()))
        v1_sets[sc] = s

    audit = {}
    with (args.work_dir / "classification_audit.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                audit[(r["source"], r["clip_name"])] = r

    rng = random.Random(args.seed)
    samples = []

    # 1. Newly recovered highway_go_straight (30)
    st_new = []
    with (args.results_dir / "highway_go_straight.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["数据来源"], r["clip_name"].strip())
            if k not in v1_sets["highway_go_straight"]:
                a = audit.get(k, {})
                st_new.append({
                    "group": "NEW_highway_go_straight",
                    "source": k[0], "clip_name": k[1], "clip_path": cp_map[k],
                    "start_frame": int(r["起始帧id"]), "end_frame": int(r["终止帧id"]),
                    "stratum": a.get("stratum", ""), "peak_speed": a.get("peak_speed_mps", ""),
                    "sub_type": a.get("sub_type", ""),
                })
    samples.extend(rng.sample(st_new, min(30, len(st_new))))

    # 2. Newly recovered highway_straight_lane_change (30)
    lc_new = []
    with (args.results_dir / "highway_straight_lane_change.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["数据来源"], r["clip_name"].strip())
            if k not in v1_sets["highway_straight_lane_change"]:
                a = audit.get(k, {})
                lc_new.append({
                    "group": "LC_NEW_highway_straight_lane_change",
                    "source": k[0], "clip_name": k[1], "clip_path": cp_map[k],
                    "start_frame": int(r["起始帧id"]), "end_frame": int(r["终止帧id"]),
                    "stratum": a.get("stratum", ""), "peak_speed": a.get("peak_speed_mps", ""),
                    "sub_type": f"{a.get('lc_method','')}:{a.get('sub_type','')}",
                })
    samples.extend(rng.sample(lc_new, min(30, len(lc_new))))

    # 3. Roundabout (up to 20, prioritizing newly added)
    rb_all = []
    with (args.results_dir / "roundabout.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (r["数据来源"], r["clip_name"].strip())
            a = audit.get(k, {})
            rb_all.append({
                "group": "NEW_roundabout" if k not in v1_sets["roundabout"] else "BASE_roundabout",
                "source": k[0], "clip_name": k[1], "clip_path": cp_map[k],
                "start_frame": int(r["起始帧id"]), "end_frame": int(r["终止帧id"]),
                "stratum": a.get("stratum", ""), "peak_speed": "", "sub_type": a.get("sub_type", ""),
            })
    rb_new = [x for x in rb_all if x["group"] == "NEW_roundabout"]
    rb_old = [x for x in rb_all if x["group"] == "BASE_roundabout"]
    rb_pick = rng.sample(rb_new, min(15, len(rb_new))) + rng.sample(rb_old, min(5, len(rb_old)))
    samples.extend(rb_pick)

    # 4. Remaining unclassified (40)
    uncl = [
        {
            "group": "UNCLASSIFIED",
            "source": k[0], "clip_name": k[1], "clip_path": cp_map[k],
            "start_frame": None, "end_frame": None,
            "stratum": a.get("stratum", ""), "peak_speed": "", "sub_type": "",
        }
        for k, a in audit.items() if a.get("label") == "unclassified" and k in cp_map
    ]
    samples.extend(rng.sample(uncl, min(40, len(uncl))))

    media_dir = args.out_dir / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    print(f"Encoding {len(samples)} QA preview MP4s into {media_dir}...", flush=True)
    with ThreadPoolExecutor(max_workers=10) as ex:
        oks = list(ex.map(lambda it: encode_preview_mp4(it, media_dir), samples))
    kept = [it for it, ok in zip(samples, oks) if ok]
    for it in kept:
        it["media"] = f"media/{it['clip_name']}.mp4"
        it["poster"] = f"media/{it['clip_name']}.jpg"

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三份人工标注清单重筛 V2 · 质量抽检总览</title>
<style>
body{{margin:0;background:#f4f6f5;color:#1a2925;font:14px/1.5 system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif}}
header{{background:#fff;border-top:4px solid #096354;border-bottom:1px solid #dce5e1;padding:18px 28px}}
h1{{margin:0;font-size:22px}} .sub{{color:#52645e;margin-top:4px;font-size:13px}}
.wrap{{max-width:1400px;margin:18px auto;padding:0 24px;display:grid;grid-template-columns:340px 1fr;gap:18px}}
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
<header><h1>三份人工标注清单重筛 V2 · 质量抽检总览</h1>
<div class="sub">共 {len(kept)} 条抽检（新增高速直行 / 新增高速变道 / 环岛 / 剩余未归类），顶部彩条表示事件区间</div></header>
<div class="wrap">
<section class="panel"><div class="filters">
<select id="grp"><option value="">全部分组</option></select>
<input id="q" type="search" placeholder="搜索 clip_name 或分层">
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
[...new Set(all.map(x=>x.group))].forEach(g=>{{const o=document.createElement('option');o.value=o.textContent=g;grp.appendChild(o);}});
let cur=[],idx=0;
function render(){{
  const gv=grp.value,qv=q.value.trim().toLowerCase();
  cur=all.filter(x=>(!gv||x.group===gv)&&(!qv||(x.clip_name+' '+x.stratum+' '+x.sub_type).toLowerCase().includes(qv)));
  document.getElementById('cnt').textContent=`显示 ${{cur.length}} / ${{all.length}}`;
  list.innerHTML='';
  cur.forEach((x,i)=>{{
    const li=document.createElement('li'),b=document.createElement('button');
    b.className='row';b.setAttribute('aria-pressed',i===0);
    b.innerHTML=`<strong>${{x.clip_name}}</strong><span>${{x.group}} · ${{x.stratum}}</span>`;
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
    ['分组',x.group],['来源',x.source],['分层依据',x.stratum],
    ['子类/检测方法',x.sub_type||'-'],['帧区间',x.start_frame!==null?`${{x.start_frame}} ~ ${{x.end_frame}}`:'-'],['峰值车速(m/s)',x.peak_speed||'-']
  ].map(([k,val])=>`<div><b>${{k}}</b>${{val}}</div>`).join('');
}}
document.getElementById('prev').onclick=()=>{{if(idx>0)select(idx-1);}};
document.getElementById('next').onclick=()=>{{if(idx+1<cur.length)select(idx+1);}};
grp.onchange=render;q.oninput=render;render();
</script></body></html>"""
    (args.out_dir / "overview.html").write_text(page, encoding="utf-8")
    print(f"Wrote QA review page: {args.out_dir / 'overview.html'} ({len(kept)} clips)", flush=True)


if __name__ == "__main__":
    main()
