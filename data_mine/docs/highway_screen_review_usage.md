# 高速场景挖掘与复核使用说明

对齐参考流水线（`urban_merge_mining` / `urban_mining_results`）后的高速挖掘 + 复核链路。

所有命令在仓库根目录执行：

```bash
cd /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine
```

## 一、挖掘（薄包装入口）

三个场景入口均为薄包装，调用共享分派模块 `highway_scan.main(kind)`：

| 场景 | kind | 命令 |
|---|---|---|
| 高速直行 | `highway_go_straight` | `python3 scripts/screen_highway_go_straight.py` |
| 高速变道 | `highway_straight_lane_change` | `python3 scripts/screen_highway_straight_lane_change.py` |
| 环岛 | `roundabout` | `python3 scripts/screen_roundabout.py` |

示例（全量，`outputs/clip_tagger_scene_index` 为 VLM 打标分片，`outputs/scene_index` 为 LMDB 场景索引）：

```bash
# 高速直行（标签 + 速度 + 航向筛选）
python3 scripts/screen_highway_go_straight.py \
  --tags-dir outputs/clip_tagger_scene_index --index-dir outputs/scene_index \
  --output-dir scenario_mining/highway_run --workers 8

# 高速变道（轨迹横向运动分类）
python3 scripts/screen_highway_straight_lane_change.py \
  --tags-dir outputs/clip_tagger_scene_index --index-dir outputs/scene_index \
  --output-dir scenario_mining/lane_change_run --workers 8

# 环岛（地图优先，默认 --map-first）
python3 scripts/screen_roundabout.py \
  --tags-dir outputs/clip_tagger_scene_index --index-dir outputs/scene_index \
  --output-dir scenario_mining/roundabout_run --workers 8
```

### 输出布局（新，参考式）

```
{output}/
└── {kind}/
    ├── hits.jsonl          # 命中行（含事件帧 + 证据）
    └── summary.json        # 含 status/kind/hits 字段
```

- 直行：仅上述两个文件。
- 变道：另含 `lane_change_events.json`。
- 环岛：另含 `roundabout_events.json`、`progress.json`、`.map_scan/`（断点缓存）。

直接运行实现脚本（如 `python3 scripts/filter_highway_map.py …`）仍输出旧平铺格式
`clip_tags.jsonl + filter_summary.json`，供旧命令与环岛内部 map-only 子进程兼容。

### 扫描与查看同时进行

三个场景扫描期间都会**增量发布** `{kind}/hits.jsonl + summary.json`（`status` 为
`running`→`complete`，并带 `processed/eligible/hits` 计数）。复核服务按 mtime 重读，因此
可以在筛选还没跑完时就打开 HTML 看候选列表实时增长。

三个场景各写 `{output}/{kind}/`，互不冲突，可共用一个输出根目录，便于单个服务同时查看三页：

```bash
# 终端 A —— 三个场景并行扫描（各写 scenario_mining/run/{kind}/）
python3 scripts/screen_highway_go_straight.py \
  --tags-dir outputs/clip_tagger_scene_index --index-dir outputs/scene_index \
  --output-dir scenario_mining/run --workers 8 &

python3 scripts/screen_highway_straight_lane_change.py \
  --tags-dir outputs/clip_tagger_scene_index --index-dir outputs/scene_index \
  --output-dir scenario_mining/run --workers 8 &

python3 scripts/screen_roundabout.py \
  --tags-dir outputs/clip_tagger_scene_index --index-dir outputs/scene_index \
  --output-dir scenario_mining/run --workers 8 &

# 终端 B —— 起复核服务（--scan 指向同一输出根，无需预建批次，自动生成骨架首页）
python3 scripts/serve_highway_review.py \
  scenario_mining/run/review_batch scenario_mining/review_results.jsonl \
  --scan scenario_mining/run --index-dir outputs/scene_index \
  --workers 2 --port 8765
```

服务起来后打开 `/review/{kind}.html`（三页顶部有切换导航），列表页顶部显示
「扫描进行中/扫描完成 · 已处理 X / Y · 命中 N 条」，点击任一候选进入详情页，
视频与轨迹在首次访问时按需渲染。

## 二、复核站

### 构建复核批次（静态导出 + 轨迹 JSON）

```bash
python3 scripts/build_highway_review.py \
  --input-jsonl scenario_mining/highway_run/highway_go_straight/hits.jsonl \
  --index-dir outputs/scene_index \
  --output-dir scenario_mining/highway_run/review_batch \
  --scenario-name 高速直行 --count 30 --workers 4
```

环岛、变道把 `--input-jsonl` 换成对应 `{kind}/hits.jsonl`，`--scenario-name` 分别用「环岛」「高速变道」。
批次内产出 `video/`、`video_10fps/`、`diagnostics/`、`anchors/`、`trajectory/`（轨迹 JSON）、`html/`（静态页）。

### 起服务（静态页 + 动态复核页）

```bash
python3 scripts/serve_highway_review.py \
  scenario_mining/highway_run/review_batch scenario_mining/review_results.jsonl \
  --scan scenario_mining/highway_run --index-dir outputs/scene_index \
  --workers 2 --port 8765
```

也可以构建后直接 `build_highway_review.py ... --serve`（会自动推断 `--scan`）。

### 路由

| 路径 | 说明 |
|---|---|
| `/html/overview.html` | 静态复核批次总览（check_html 风格） |
| `/review/{kind}.html` | 动态候选列表页（搜索/分页，每页 100 条） |
| `/review/{kind}/{cid}` | 详情页：双帧率播放器 + 轨迹画布（点击跳帧）+ 人工复核表单 |
| `POST /review/{kind}/{cid}/status` | 媒体就绪轮询；缺失时后台按需渲染后返回 ready |
| `GET/POST /api/reviews/{cid}` | 复核结果读取 / 保存 |
| `GET /api/frames/{cid}/{frame}` | 帧图片预览 |

kind 取值同「一、挖掘」表格。

### 汇总

```bash
python3 scripts/summarize_highway_review.py \
  scenario_mining/highway_run/review_batch/batch.jsonl \
  scenario_mining/review_results.jsonl \
  scenario_mining/highway_run/review_summary
```
