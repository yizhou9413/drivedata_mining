#!/usr/bin/env python3
"""Merge indexed LMDB results (full_scene_run_20261211_speed18), shadowed 10Hz LMDB results
(shadowed_10hz_lmdb_results.jsonl), OSS raw scan results (oss_scan_results.jsonl), and
GPU VLM tags (oss_vlm_tags.jsonl) across the 3 input CSVs:
  - human_label_63k.csv
  - human_label_ruqi.csv
  - human_label_shujutang.csv

Produces 3 scenario-grouped CSVs with exact schema:
  clip_name,标签,起始帧id,终止帧id,起始帧时间戳,终止帧时间戳,数据来源
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/mnt/data/pre-research/users/gac_dangl/gac_zhouyi")
INPUT_DIR = BASE / "inputs"
DATA_MINE = BASE / "data_mine"
INDEX_DIR = DATA_MINE / "outputs" / "scene_index"
TAGS_DIR = DATA_MINE / "outputs" / "clip_tagger_scene_index"
FULL_RUN = DATA_MINE / "scenario_mining" / "full_scene_run_20261211_speed18"
WORK_DIR = DATA_MINE / "scenario_mining" / "human_label_3csv_mining_work"
OUT_DIR = BASE / "results" / "human_label_3csv_mining"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_oss_clips as oss

INPUT_CSVS = [
    ("human_label_63k", INPUT_DIR / "human_label_63k.csv"),
    ("human_label_ruqi", INPUT_DIR / "human_label_ruqi.csv"),
    ("human_label_shujutang", INPUT_DIR / "human_label_shujutang.csv"),
]

SCENARIOS = ("highway_go_straight", "highway_straight_lane_change", "roundabout")
HEADER = ["clip_name", "标签", "起始帧id", "终止帧id", "起始帧时间戳", "终止帧时间戳", "数据来源"]


def strip_gm(name: str) -> str:
    return name[:-3] if name.endswith("_GM") else name


def load_existing_tags():
    tags = {}
    for tf in sorted(TAGS_DIR.glob("node*_gpu*/clip_tags.jsonl")):
        with tf.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                st = row.get("scene_token")
                if st and st not in tags:
                    tags[st] = {
                        "road_type": row.get("road_type") or [],
                        "summary_zh": row.get("summary_zh") or "",
                    }
    return tags


def extract_lmdb_span(row: dict, kind: str):
    """Extract valid (start_frame, end_frame, start_ts_ns, end_ts_ns) from a full_scene_run hit."""
    if (
        row.get("span_ok")
        and row.get("start_video_id") is not None
        and row.get("end_video_id") is not None
        and row.get("start_timestamp_ns") is not None
        and row.get("end_timestamp_ns") is not None
    ):
        return (
            int(row["start_video_id"]),
            int(row["end_video_id"]),
            int(row["start_timestamp_ns"]),
            int(row["end_timestamp_ns"]),
        )
    # Fallback for the 2 part58 clips where video_id[0] > 0 caused span_ok=False despite valid event dict
    ev_key = {
        "highway_go_straight": "motion_evidence",
        "highway_straight_lane_change": "lane_change_evidence",
        "roundabout": "roundabout_evidence",
    }[kind]
    ev = row.get(ev_key) or {}
    if kind != "roundabout":
        ev = ev.get("event") or {}
    sf, ef = ev.get("start_frame"), ev.get("end_frame")
    st_ns, et_ns = ev.get("start_timestamp_ns"), ev.get("end_timestamp_ns")
    assert sf is not None and ef is not None and st_ns is not None and et_ns is not None, (
        f"Missing span in {kind} for {row.get('scene_token')}: {ev}"
    )
    return int(sf), int(ef), int(st_ns), int(et_ns)


def main():
    # 1. Load all 3 input CSVs
    csv_clips = {}  # source -> list of clip_name
    csv_st_lookup = {}  # source -> {scene_token: clip_name}
    csv_cp_lookup = {}  # (source, clip_name) -> clip_path
    for source, path in INPUT_CSVS:
        names = []
        st_map = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                cn = row["clip_name"].strip()
                names.append(cn)
                st_map[strip_gm(cn)] = cn
                csv_cp_lookup[(source, cn)] = row["clip_path"].strip()
        csv_clips[source] = names
        csv_st_lookup[source] = st_map
        print(f"Input {source}: {len(names)} rows ({len(st_map)} unique scene_tokens)")

    # Load part36/part58 scene_index frame counts to detect truncated LMDB spans
    p36_58_nf = {}
    for p in sorted(INDEX_DIR.glob("*_scene_index.json")):
        if p.name.startswith("c7941512") or p.name.startswith("5ba032d3"):
            d = json.loads(p.read_text(encoding="utf-8"))
            for s in d["scenes"]:
                p36_58_nf[s["scene_token"]] = int(s["num_frames"])

    # 2. Load existing Qwen3-VL-8B tags
    existing_tags = load_existing_tags()
    print(f"Loaded {len(existing_tags)} existing Qwen3-VL-8B tags.")

    # 3. Load full_scene_run hits indexed by (index_prefix, scene_token)
    lmdb_hits = {k: {} for k in SCENARIOS}  # kind -> { (prefix, st): row }
    for kind in SCENARIOS:
        with (FULL_RUN / kind / "hits.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                st = row["scene_token"]
                ev = (
                    row.get("motion_evidence")
                    or row.get("lane_change_evidence")
                    or row.get("roundabout_map_evidence")
                    or {}
                )
                si = ev.get("scene_index", "")
                prefix = si[:8]
                lmdb_hits[kind][(prefix, st)] = row
        print(f"Loaded {len(lmdb_hits[kind])} full_scene_run hits for {kind}")

    # 4. Load shadowed 10Hz LMDB results (part36/part58 clips shadowed by 0bb0b215)
    shadowed_path = WORK_DIR / "shadowed_10hz_lmdb_results.jsonl"
    assert shadowed_path.is_file(), f"Missing {shadowed_path}"
    shadowed = {}
    with shadowed_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                shadowed[r["scene_token"]] = r
    print(f"Loaded {len(shadowed)} shadowed 10Hz LMDB records.")

    # 5. Load OSS scan results & GPU VLM tags
    oss_path = WORK_DIR / "oss_scan_results.jsonl"
    vlm_path = WORK_DIR / "oss_vlm_tags.jsonl"
    assert oss_path.is_file(), f"Missing {oss_path}"
    assert vlm_path.is_file(), f"Missing {vlm_path}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    oss_by_key = {}  # (source, clip_name) -> record
    with oss_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                oss_by_key[(r["source"], r["clip_name"])] = r
    print(f"Loaded {len(oss_by_key)} OSS scan records.")

    vlm_by_cn = {}
    with vlm_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                vlm_by_cn[r["clip_name"]] = r
    print(f"Loaded {len(vlm_by_cn)} GPU VLM tag records.")

    # 6. Assemble per-scenario rows across all 3 input CSVs
    out_rows = {k: [] for k in SCENARIOS}
    audit = defaultdict(Counter)

    for source, names in csv_clips.items():
        for cn in names:
            st = strip_gm(cn)

            if source == "human_label_63k":
                # 63k comes exclusively from 270f46ed LMDB (2Hz)
                for kind in SCENARIOS:
                    row = lmdb_hits[kind].get(("270f46ed", st))
                    if row is not None:
                        sf, ef, st_ns, et_ns = extract_lmdb_span(row, kind)
                        out_rows[kind].append([cn, kind, sf, ef, st_ns, et_ns, source])
                        audit[f"{kind}:origin"][f"{source}:lmdb_270f46ed"] += 1
                        audit[f"{kind}:sub_type"][f"{source}:{row.get('sub_type') or 'unknown'}"] += 1
                continue

            # ruqi & shujutang (10Hz native)
            oss_rec = oss_by_key.get((source, cn))

            # --- A. Highway go straight & lane change ---
            if st in shadowed:
                sh = shadowed[st]
                if sh.get("straight") is not None:
                    ev = sh["straight"]
                    out_rows["highway_go_straight"].append([
                        cn, "highway_go_straight",
                        ev["start_frame"], ev["end_frame"],
                        ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                        source,
                    ])
                    audit["highway_go_straight:origin"][f"{source}:lmdb_10hz_shadowed_fix"] += 1
                    audit["highway_go_straight:sub_type"][f"{source}:{ev['sub_type']}"] += 1
                if sh.get("lane_change") is not None:
                    ev = sh["lane_change"]
                    out_rows["highway_straight_lane_change"].append([
                        cn, "highway_straight_lane_change",
                        ev["start_frame"], ev["end_frame"],
                        ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                        source,
                    ])
                    audit["highway_straight_lane_change:origin"][f"{source}:lmdb_10hz_shadowed_fix"] += 1
                    audit["highway_straight_lane_change:sub_type"][f"{source}:{ev['sub_type']}"] += 1
            elif oss_rec is not None and oss_rec.get("mode") == "full":
                hw = oss_rec.get("highway") or {}
                has_st = hw.get("straight") is not None
                has_lc = hw.get("lane_change") is not None
                if has_st or has_lc:
                    # Check urban_main_road exclusion
                    if st in existing_tags:
                        excluded = "urban_main_road" in existing_tags[st]["road_type"]
                        tag_src = "oss_plus_qwen3_existing"
                    else:
                        vrec = vlm_by_cn.get(cn)
                        assert vrec is not None, f"Missing VLM tag for untagged OSS hit {cn}"
                        excluded = bool(vrec["is_urban_main_road"])
                        tag_src = "oss_plus_qwen2_vlm"
                    if excluded:
                        audit["oss_vlm_excluded"][f"{source}:{'straight' if has_st else 'lane_change'}:{tag_src}"] += 1
                    else:
                        if has_st:
                            ev = hw["straight"]
                            out_rows["highway_go_straight"].append([
                                cn, "highway_go_straight",
                                ev["start_frame"], ev["end_frame"],
                                ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                                source,
                            ])
                            audit["highway_go_straight:origin"][f"{source}:{tag_src}"] += 1
                            audit["highway_go_straight:sub_type"][f"{source}:{ev['sub_type']}"] += 1
                        if has_lc:
                            ev = hw["lane_change"]
                            out_rows["highway_straight_lane_change"].append([
                                cn, "highway_straight_lane_change",
                                ev["start_frame"], ev["end_frame"],
                                ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                                source,
                            ])
                            audit["highway_straight_lane_change:origin"][f"{source}:{tag_src}"] += 1
                            audit["highway_straight_lane_change:sub_type"][f"{source}:{ev['sub_type']}"] += 1
            else:
                # Directly covered by part36 (c7941512) or part58 (5ba032d3) in full_scene_run
                row_st = (
                    lmdb_hits["highway_go_straight"].get(("c7941512", st))
                    or lmdb_hits["highway_go_straight"].get(("5ba032d3", st))
                )
                row_lc = (
                    lmdb_hits["highway_straight_lane_change"].get(("c7941512", st))
                    or lmdb_hits["highway_straight_lane_change"].get(("5ba032d3", st))
                )
                # Repair rare truncated LMDB straight spans directly from native 10Hz OSS trajectory
                if row_st is not None:
                    sf, ef, st_ns, et_ns = extract_lmdb_span(row_st, "highway_go_straight")
                    expected_nf = p36_58_nf.get(st, ef + 1)
                    if ef + 1 < expected_nf:
                        ps, pd = oss.build_oss_poses(Path(csv_cp_lookup[(source, cn)]))
                        assert ps == "ok", f"OSS repair failed for truncated LMDB clip {cn}: {ps}"
                        hw_rep = oss.run_highway_screens(pd)
                        if hw_rep.get("straight") is not None:
                            ev = hw_rep["straight"]
                            out_rows["highway_go_straight"].append([
                                cn, "highway_go_straight",
                                ev["start_frame"], ev["end_frame"],
                                ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                                source,
                            ])
                            audit["highway_go_straight:origin"][f"{source}:oss_truncated_lmdb_repair"] += 1
                            audit["highway_go_straight:sub_type"][f"{source}:{ev['sub_type']}"] += 1
                        elif hw_rep.get("lane_change") is not None and row_lc is None:
                            ev = hw_rep["lane_change"]
                            out_rows["highway_straight_lane_change"].append([
                                cn, "highway_straight_lane_change",
                                ev["start_frame"], ev["end_frame"],
                                ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                                source,
                            ])
                            audit["highway_straight_lane_change:origin"][f"{source}:oss_truncated_lmdb_repair"] += 1
                            audit["highway_straight_lane_change:sub_type"][f"{source}:{ev['sub_type']}"] += 1
                        else:
                            audit["oss_truncated_lmdb_reclassified_nonmatch"][f"{source}:{cn}"] += 1
                    else:
                        out_rows["highway_go_straight"].append([cn, "highway_go_straight", sf, ef, st_ns, et_ns, source])
                        audit["highway_go_straight:origin"][f"{source}:lmdb_10hz_full_run"] += 1
                        audit["highway_go_straight:sub_type"][f"{source}:{row_st.get('sub_type') or 'unknown'}"] += 1
                if row_lc is not None:
                    sf, ef, st_ns, et_ns = extract_lmdb_span(row_lc, "highway_straight_lane_change")
                    out_rows["highway_straight_lane_change"].append([cn, "highway_straight_lane_change", sf, ef, st_ns, et_ns, source])
                    audit["highway_straight_lane_change:origin"][f"{source}:lmdb_10hz_full_run"] += 1
                    audit["highway_straight_lane_change:sub_type"][f"{source}:{row_lc.get('sub_type') or 'unknown'}"] += 1

            # --- B. Roundabout ---
            rb_lmdb = (
                lmdb_hits["roundabout"].get(("c7941512", st))
                or lmdb_hits["roundabout"].get(("5ba032d3", st))
            )
            if rb_lmdb is not None:
                sf, ef, st_ns, et_ns = extract_lmdb_span(rb_lmdb, "roundabout")
                out_rows["roundabout"].append([cn, "roundabout", sf, ef, st_ns, et_ns, source])
                audit["roundabout:origin"][f"{source}:lmdb_10hz_full_run"] += 1
                audit["roundabout:sub_type"][f"{source}:{rb_lmdb.get('sub_type') or 'unknown'}"] += 1
            elif oss_rec is not None and (oss_rec.get("roundabout") or {}).get("hit") is not None:
                ev = oss_rec["roundabout"]["hit"]
                if st in existing_tags:
                    excluded = "高架桥" in existing_tags[st]["summary_zh"]
                    tag_src = "oss_plus_qwen3_existing"
                else:
                    vrec = vlm_by_cn.get(cn)
                    assert vrec is not None, f"Missing VLM tag for untagged OSS roundabout hit {cn}"
                    excluded = bool(vrec["is_viaduct_overpass"])
                    tag_src = "oss_plus_qwen2_vlm"
                if excluded:
                    audit["oss_vlm_excluded"][f"{source}:roundabout:{tag_src}"] += 1
                else:
                    out_rows["roundabout"].append([
                        cn, "roundabout",
                        ev["start_frame"], ev["end_frame"],
                        ev["start_timestamp_ns"], ev["end_timestamp_ns"],
                        source,
                    ])
                    audit["roundabout:origin"][f"{source}:{tag_src}"] += 1
                    audit["roundabout:sub_type"][f"{source}:{ev['sub_type']}"] += 1

    # 7. Sort, validate integrity, and write the 3 final CSVs
    source_order = {s: i for i, (s, _) in enumerate(INPUT_CSVS)}
    summary = {"header": HEADER, "scenarios": {}, "qa_checks": {}}

    # Cross-scenario overlap check (within same source)
    keys_by_kind = {}
    for kind in SCENARIOS:
        rows = out_rows[kind]
        rows.sort(key=lambda r: (source_order[r[6]], r[0]))
        seen_keys = set()
        for r in rows:
            cn, lbl, sf, ef, st_ns, et_ns, src = r
            assert lbl == kind
            assert cn in csv_clips[src], f"{cn} not in {src}"
            assert (src, cn) not in seen_keys, f"Duplicate {(src, cn)} in {kind}"
            seen_keys.add((src, cn))
            assert isinstance(sf, int) and isinstance(ef, int) and 0 <= sf <= ef, f"Bad frames {r}"
            assert isinstance(st_ns, int) and isinstance(et_ns, int) and 10**18 <= st_ns <= et_ns, f"Bad timestamps {r}"
        keys_by_kind[kind] = seen_keys

        dest = OUT_DIR / f"{kind}.csv"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rows)
        # Re-read verify
        with tmp.open("r", encoding="utf-8-sig", newline="") as f:
            rd = list(csv.reader(f))
            assert rd[0] == HEADER
            assert len(rd) - 1 == len(rows)
        tmp.replace(dest)

        by_src = Counter(r[6] for r in rows)
        summary["scenarios"][kind] = {
            "csv_path": str(dest),
            "total_rows": len(rows),
            "by_source": dict(by_src),
            "by_origin": dict(audit[f"{kind}:origin"]),
            "by_sub_type": dict(audit[f"{kind}:sub_type"]),
        }
        print(f"Wrote {dest.name}: {len(rows)} rows | by_source={dict(by_src)}")

    summary["oss_vlm_excluded"] = dict(audit["oss_vlm_excluded"])
    ov_st_lc = keys_by_kind["highway_go_straight"] & keys_by_kind["highway_straight_lane_change"]
    ov_st_rb = keys_by_kind["highway_go_straight"] & keys_by_kind["roundabout"]
    ov_lc_rb = keys_by_kind["highway_straight_lane_change"] & keys_by_kind["roundabout"]
    summary["qa_checks"] = {
        "overlap_straight_vs_lane_change": len(ov_st_lc),
        "overlap_straight_vs_roundabout": len(ov_st_rb),
        "overlap_lane_change_vs_roundabout": len(ov_lc_rb),
        "all_rows_verified_valid_frames_and_19digit_ns_timestamps": True,
    }
    assert len(ov_st_lc) == 0, f"Unexpected overlap straight vs lane_change: {list(ov_st_lc)[:5]}"

    sum_path = OUT_DIR / "summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("QA checks:", summary["qa_checks"])
    print("Saved summary to", sum_path)


if __name__ == "__main__":
    main()
