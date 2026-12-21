#!/usr/bin/env python3
"""Replay this batch's visual decisions, validate the partition, and build the review page."""
import argparse, base64, csv, hashlib, html, io, json, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path(
    "/mnt/data/pre-research/users/gac_dangl/gac_lanqi/8w/native_keyframe_results/剩余1921_标线路口复筛/标线复筛后_剩余.csv"
)
SELECT = "乡村道路"
CHECK = "待复核"
OUT = "未选入"


def parse(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))


def load(name):
    return parse((ROOT / name).read_bytes())


def index(data):
    result = {r["clip_name"]: r for r in data}
    if len(result) != len(data) or not all(result):
        raise ValueError("clip_name 重复或为空")
    return result


def save(name, rows, keys):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    if load(name) != rows:
        raise ValueError(name + " 回读校验失败")


def latest():
    # The upstream CSV may be atomically replaced while other annotations are running.
    for trial in range(10):
        try:
            raw = SOURCE.read_bytes()
            time.sleep(0.4)
            if SOURCE.read_bytes() == raw:
                return raw
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError("源文件仍在更新，请重试")


def report(audit):
    esc = html.escape
    cards = []
    for r in sorted(audit, key=lambda x: [SELECT, CHECK, OUT].index(x["结论"])):
        if r["结论"] == OUT and r["旧清单"] == "否":
            continue
        k = r["clip_name"]
        pic = base64.b64encode((ROOT / "frames" / (k + ".jpg")).read_bytes()).decode()
        orig = esc(r["场景分类"] or "空")
        group = esc(r["结论"])
        attr = "新增" if r["旧清单"] == "否" else "旧清单内"
        if group != SELECT and attr == "新增":
            attr = "旧清单外"
        extra = " · ".join(
            label
            for key, label in [("侧视复核", "已查侧视"), ("七帧复核", "已查七帧")]
            if r[key] == "1"
        )
        cards.append(
            f"""<article data-confirm="{esc(r['确认方式'])}" data-group="{group}" data-old="{r['旧清单']}" {'hidden' if group!=SELECT else ''}>
<h2><b>#{r['序号']}</b> {esc(k)} <em>{esc(r['道路形态'] or group)}</em></h2>
<p>{esc(r['判定依据'])}</p><small>{esc(r['source_table'])} · {attr} · 源表场景分类 {orig} {(' · '+extra) if extra else ''}</small>
<img loading="lazy" width="1536" height="256" alt="{esc(k)} 的前、中、后三帧" src="data:image/jpeg;base64,{pic}"></article>"""
        )
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>乡村道路复筛</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1320px;padding:18px;color:#16312f;background:#eff4f2;font:16px/1.55 system-ui,sans-serif}
header{padding:8px}h1{font-size:26px;margin:0}p,h2{margin:0 0 4px}small{color:#516861}
nav{position:sticky;top:0;display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:12px 0;background:#eff4f2}
button,input,select{border:1px solid #bdd0c9;border-radius:6px;background:white;font:inherit;padding:7px 12px;color:inherit}
button{cursor:pointer}button[aria-pressed=true]{background:#125e50;color:white}input{flex:1;min-width:160px}
article{border:1px solid #d3e1db;background:white;border-radius:12px;padding:14px;margin-bottom:16px}
h2{font-size:17px;overflow-wrap:anywhere}b{color:#62867f}em{font:inherit;color:#126452;background:#e5f6ef;padding:2px 7px;border-radius:4px}
img{display:block;width:100%;height:auto;margin-top:10px;border-radius:5px;cursor:zoom-in}article:has(img.wide){overflow:auto}img.wide{width:1536px;cursor:zoom-out}
</style><header><h1>乡村道路复筛 · 1,131 段</h1>
<p>按整段主要道路环境筛选。原待复核的 29 段已全部确认为乡村道路。未选入页仅展示旧乡道清单中本次排除的片段。</p>
<small>前视广角画面从左到右取自片段的 12%、50%、88% 处。点击图片放大。编号对应输入数据行，从 1 开始。</small></header>
<nav><button aria-pressed="true">乡村道路</button><button aria-pressed="false">用户确认</button><button aria-pressed="false">未选入</button>
<select aria-label="旧清单"><option value="">全部片段</option><option value="否">旧清单外</option><option value="是">旧清单内</option></select>
<input type="search" placeholder="搜索片段名、编号或依据" aria-label="搜索"><strong></strong></nav><main>"""
    page += (
        "\n".join(cards)
        + """</main><script>
const buttons=[...document.querySelectorAll("button")],cards=[...document.querySelectorAll("article")];
const input=document.querySelector("input"),sel=document.querySelector("select");
function filter(){
 const mode=buttons.find(b=>b.getAttribute('aria-pressed')==='true').textContent;
 const q=input.value.trim().toLowerCase();
 let n=0;
 for(const c of cards){
 c.hidden=(mode==='用户确认'?c.dataset.confirm!==mode:c.dataset.group!==mode)||(sel.value&&sel.value!==c.dataset.old)||!c.textContent.toLowerCase().includes(q);
 if(!c.hidden)n++;
 }
 document.querySelector('strong').textContent=n+' 段';
 window.scrollTo(0,0);
}
for(const b of buttons)b.onclick=()=>{for(const t of buttons)t.setAttribute('aria-pressed',String(t===b));filter()};
for(const im of document.images)im.onclick=()=>im.classList.toggle('wide');
input.oninput=sel.onchange=filter;filter();
</script></html>"""
    )
    (ROOT / "overview.html").write_text(page, encoding="utf-8")


def main(refresh):
    raw = latest() if refresh else (ROOT / "input.csv").read_bytes()
    data = parse(raw)
    current = index(data)
    reference = load("input.csv")
    keys = ["clip_name", "source_table", "clip_path", "gt_path", "egopose_path", "video_path"]
    if len(data) != 1131 or [[r[k] for k in keys] for r in data] != [
        [r[k] for k in keys] for r in reference
    ]:
        raise ValueError("批次或顺序变化，请重新核查，不得套用旧结论")
    review = index(load("visual_review.csv"))
    features = index(load("signals.csv"))
    if current.keys() != review.keys() or current.keys() != features.keys():
        raise ValueError("片段不匹配")
    selected = []
    remaining = []
    pending = []
    added = []
    audit = []
    for i, r in enumerate(data, 1):
        name = r["clip_name"]
        a = review[name]
        t = features[name]
        label = a["结论"]
        if label not in (SELECT, CHECK, OUT):
            raise ValueError(name)
        if (label != OUT or t["old"] == "True") and not a["判定依据"]:
            raise ValueError(name)
        if t["candidate"] == "True" and a["三帧复核"] != "1":
            raise ValueError(name)
        if label == SELECT:
            selected.append(r)
            if t["old"] == "False":
                added.append(r)
        else:
            remaining.append(r)
            if label == CHECK:
                pending.append(r)
        audit.append(
            {
                "序号": str(i),
                **r,
                **a,
                "旧清单": "是" if t["old"] == "True" else "否",
                "历史视觉道路类型": t["type"],
                "历史视觉描述": t["desc"],
                "前视拼图": "frames/" + name + ".jpg",
            }
        )
    if set(index(selected)) & set(index(remaining)) or index(selected + remaining) != current:
        raise ValueError("未能还原源数据")
    if refresh:
        (ROOT / "input.csv").write_bytes(raw)
    for title, part in [
        ("乡村道路", selected),
        ("复筛后_剩余", remaining),
        ("待复核", pending),
        (
            "原待复核_已确认",
            [r for r in selected if review[r["clip_name"]]["确认方式"] == "用户确认"],
        ),
        ("乡村道路_新增", added),
    ]:
        save(title + ".csv", part, data[0].keys())
    save("复筛明细.csv", audit, audit[0].keys())
    stats = {
        "源文件": str(SOURCE),
        "输入快照SHA256": hashlib.sha256(raw).hexdigest(),
        "输入": len(data),
        "乡村道路": len(selected),
        "剩余": len(remaining),
        "其中待复核": len(pending),
        "乡村道路中新增": len(added),
        "旧清单重合片段去向": Counter(r["结论"] for r in audit if r["旧清单"] == "是"),
        "乡村道路来源": Counter(r["source_table"] for r in selected),
        "乡村道路形态": Counter(r["道路形态"] for r in audit if r["结论"] == SELECT),
        "用户确认": sum(r["确认方式"] == "用户确认" for r in audit),
        "乡村道路中保留的其他标签": {
            r["clip_name"]: r["场景分类"]
            for r in selected
            if r["场景分类"] and r["场景分类"] != SELECT
        },
        "已核对中间帧": len(review),
        **{
            k: sum(int(a[k]) for a in review.values()) for k in ("三帧复核", "侧视复核", "七帧复核")
        },
    }
    report(audit)
    summary = json.dumps(stats, ensure_ascii=False, indent=2)
    (ROOT / "summary.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--refresh", action="store_true", help="读取同一批次最新场景分类并更新本目录快照"
    )
    main(parser.parse_args().refresh)
