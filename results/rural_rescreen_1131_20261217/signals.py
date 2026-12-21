"""Collect existing visual tags, map cues and prior decisions read-only."""

from frames import ROOT, rows
import json, csv, re, collections

DM = ROOT.parents[1] / "data_mine"
WORK = DM / "scenario_mining"


def main():
    data = rows()
    names = {r["clip_name"].removesuffix("_GM"): r["clip_name"] for r in data}
    result = {
        r["clip_name"]: dict(
            id=i,
            clip_name=r["clip_name"],
            old=False,
            prior="",
            type="",
            desc="",
            lanes="",
            speed="",
            crossings="",
            candidate=False,
        )
        for i, r in enumerate(data, 1)
    }
    with (ROOT.parent / "human_label_3csv_mining/rural_road.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["clip_name"] in result:
                result[r["clip_name"]]["old"] = True
    for file in (
        "remine_v2/oss_features_all",
        "rural_road/extra_oss_features",
        "rural_road/rural_classification_audit",
    ):
        with (WORK / ("human_label_3csv_" + file + ".jsonl")).open() as f:
            for line in f:
                r = json.loads(line)
                if r["clip_name"] not in result:
                    continue
                t = result[r["clip_name"]]
                if "stratum" in r:
                    t["prior"] = r["stratum"]
                else:
                    m = r.get("map") or {}
                    t.update(
                        lanes=m.get("parallel_lanes_median", ""),
                        speed=(r.get("kin") or {}).get("peak_speed_mps", ""),
                        crossings=m.get("cw_cross_3d", ""),
                    )
    seen = set()
    for file in sorted((DM / "outputs/clip_tagger_scene_index").glob("node*_gpu*/clip_tags.jsonl")):
        with file.open() as f:
            for line in f:
                r = json.loads(line)
                name = names.get(r.get("scene_token"))
                if not name or name in seen:
                    continue
                seen.add(name)
                result[name].update(
                    type=",".join(r.get("road_type") or []),
                    desc=(r.get("summary_zh") or "") + " " + " ".join(r.get("open_tags") or []),
                )
    print(len(seen), collections.Counter(t["type"] for t in result.values()))
    with (ROOT / "signals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(result.values()))))
        w.writeheader()
        for t in result.values():
            t["candidate"] = bool(
                t["old"]
                or "rural" in t["type"]
                or "q3_rural" in t["prior"]
                or re.search(
                    "村|乡|田|山路|山林|山坡|林间|果园|水渠|农|鱼塘|土路|林区|荒野|菜地|郊外|水库|堤坝",
                    t["desc"],
                )
            )
            w.writerow(t)


if __name__ == "__main__":
    main()
