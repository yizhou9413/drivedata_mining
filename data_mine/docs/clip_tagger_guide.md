# 独立全量 Clip 纯视觉总结与初始打标工具指南 (`clip_tagger`)

本文档说明 `data_mine` 仓库中独立实现的 **全量 Clip 纯视觉视频总结与初始打标系统（`clip_tagger`）** 的设计背景、核心工作原理、混合标签体系、运行环境及常用命令。

---

## 1. 设计背景与定位

当上游数据包或 LMDB 自带的 `raw_tags` 存在漏标、误标或粒度不可信时，若直接用原始标签做粗筛，会导致真实目标场景在第一层就被静默丢弃。

打标只看视频画面，不读取 LMDB `raw_tags`，也不使用矢量化地图真值：
1. **纯视觉事实源**：只读取每条 Clip 的原始视频文件（如 `3072×1536` 九宫格 `virtual_camera_2hz.mp4`），裁取前视相机画面送入开源视频大模型（默认 `Qwen/Qwen3-VL-8B-Instruct`）。
2. **全量一次遍历，多维复用**：对全库每一条 Clip（约 20 秒）做一次通盘阅读，同时产出**固定核心维度标签 + 中文自然语言过程总结 + 开放长尾补充标签**。
3. **可续跑、可秒级检索**：支持任意中断后的 `--resume` 无损续跑，并自动构建倒排索引 `tag_catalog.json`。

---

## 2. 核心工作原理与流水线架构

```text
Clip 枚举源 (scene_index.json / MP4 目录 / .txt 或 .jsonl 清单)
  │  • 仅提取 (clip_id, scene_token, video_path)，彻底丢弃原库 raw_tags
  ▼
[Stage 1: CPU 多线程预解码与九宫格裁剪队列]  (video_sampler.py)
  │  • 忽略失真的 MP4 容器头 FPS(25.0)，严格按实际总帧数均匀采样 N 帧（默认 10 帧覆盖 0~19.5s）
  │  • 从 3072x1536 九宫格精准裁取 (0,0) 格 front_wide_110（或拼接左前+前广角+右前 front_3cam）
  │  • 等比缩放至 28 倍数宽度（默认 672x336），左上角烧录轻量时间序号戳 [F01/10 idx=00 t=00.0s]
  ▼
[Stage 2: GPU 批处理视频理解推理]            (vlm_runner.py)
  │  • 加载本地 Qwen3-VL-8B-Instruct (BF16 + SDPA)，Left-Padding 组 Batch 并发生成
  │  • 显式注入真实帧率与帧索引 video_metadata + do_sample_frames=False，防止处理器二次重采样丢帧
  │  • 若偶发单 Batch 异常，自动降级为逐条推理，绝不中断全量长任务
  ▼
[Stage 3: 结构化解析、词表清洗与语义一致性校准] (taxonomy.py)
  │  • 剥离 Markdown 围栏与尾逗号，校验 6 大受控维度枚举值（拦截全词表复读幻觉）
  │  • 语义对齐校准（如摘要/依据明确出现“高架桥下”，自动将误标的 urban_elevated 修正为 under_elevated_road）
  │  • 生成扁平化检索键 flat_tags（如 road_type:under_elevated_road, open:高架桥下路口）
  ▼
[Stage 4: 增量落盘与倒排目录]                 (pipeline.py)
     • 每完成 1 个 Batch 立即追加写入 clip_tags.jsonl 并 flush，支持随时中断与 --resume 续跑
     • 周期性及结束时汇总生成 tag_catalog.json（各维度分布统计 + tag -> clip 倒排索引）
```

### 关键工程细节说明

1. **规避容器头帧率陷阱**：数据集中 `virtual_camera_2hz.mp4` 实际为 2Hz 录制（约 40 帧对应 20 秒），但 MP4 容器头部的 `CAP_PROP_FPS` 标记为 `25.0`。`video_sampler.py` 不依赖容器 FPS，直接按总帧数线性等距抽取帧下标（如 40 帧抽 `[0, 4, 9, 13, 17, 22, 26, 30, 35, 39]`），并按 `assumed_hz=2.0` 计算真实秒数。
2. **锁定 `Qwen3-VL` 视频帧输入**：`transformers` 中的 `Qwen3VLProcessor` 若不传入 `video_metadata` 且不关闭 `do_sample_frames`，默认会把已抽好的 10 帧按 24fps 假定再次下采样成 4 帧。`vlm_runner.py` 显式传入 `video_metadata={"total_num_frames": ..., "fps": 2.0, "frames_indices": ...}` 与 `do_sample_frames=False`，确保 10 帧完整进入视觉编码器（`video_grid_thw` 时间维 `T=5`，对应 10 帧）。
3. **生产者-消费者流水线隐藏解码耗时**：`pipeline.py` 使用后台 `ThreadPoolExecutor`（默认 8 线程）提前解码裁剪下一批 MP4 放入有界队列，GPU 主线程无等待连续执行 `batch_size=8` 推理，在单张 96GB PPU 上稳定达到 `~0.33 clips/s`（全库 5,956 条 Clip 约 5 小时跑完）。

---

## 3. 代码目录结构

```text
/mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine/
├── clip_tagger/                            # 【独立全量视频打标核心包】
│   ├── __init__.py                         # 包导出入口
│   ├── sources.py                          # 多源 Clip 枚举器（scene_index.json / MP4 目录 / 清单）
│   ├── video_sampler.py                    # 3x3 九宫格裁剪、均匀帧索引抽样与时间戳烧录
│   ├── taxonomy.py                         # 6 大固定维度词表、Prompt 模板、JSON 清洗与语义校准规则
│   ├── vlm_runner.py                       # 本地 Qwen3-VL / Qwen2.5-VL BF16 批推理封装
│   └── pipeline.py                         # 多线程预取队列、断点续跑 JSONL 落盘与倒排索引构建
├── configs/
│   └── clip_tagger.yaml                    # 默认配置文件（数据源、抽帧参数、模型路径、批大小）
├── docs/
│   └── clip_tagger_guide.md                # 本文档：原理说明与使用手册
└── scripts/
    └── run_clip_tagger.py                  # 全量/抽样打标主入口 CLI
```

---

## 4. 混合标签体系说明 (`clip_tagger/taxonomy.py`)

每条 Clip 同时产出 **6 个受控核心维度**（英文标准码，便于程序精确筛选）、**1 段中文自然语言摘要**（`summary_zh`）、**1 句视觉依据**（`visual_evidence`）与 **开放长尾标签**（`open_tags`）：

| 维度字段 | 选择方式 | 允许的标准码 (`code`) 及含义 |
| :--- | :--- | :--- |
| `road_type`<br>（道路类型） | 可多选 | `highway_expressway`（全封闭高速）、`urban_elevated`（高架桥上主线）、`under_elevated_road`（高架桥下地面道路）、`urban_main_road`（城市地面主干道）、`urban_side_road`（城市支路/辅道/园区窄路）、`ramp_connector`（上下桥匝道/连接道）、`tunnel`（隧道内或洞口）、`bridge_viaduct`（跨河/跨线桥面）、`toll_plaza`（收费站/ETC）、`parking_internal`（停车场/内部路）、`rural_road`（乡村/郊区无隔离路）、`other` |
| `road_structure`<br>（静态道路结构） | 可多选 | `straight`（常规直道）、`curve_bend`（明显弯道）、`intersection_crossroads`（平交十字路口）、`t_junction`（丁字/三岔口）、`roundabout`（环岛）、`ramp_split_diverge`（高速/快速路分流口）、`ramp_merge_converge`（高速/快速路汇流口）、`lane_split_or_merge`（车道增减/变窄）、`u_turn_opening`（中央分隔带掉头口）、`narrow_road`（窄路通道） |
| `ego_maneuver`<br>（自车粗动作） | 可多选 | `go_straight`（直行巡航）、`lane_change_left`（左变道）、`lane_change_right`（右变道）、`turn_left`（路口左转）、`turn_right`（路口右转）、`u_turn`（掉头）、`merge_onto_mainline`（汇入主路）、`exit_to_ramp`（驶入匝道）、`stop_or_creeping`（红灯驻车/低速蠕行）、`detour_around_obstacle`（绕行障碍/借道） |
| `lighting`<br>（光照条件） | 通常 1~2 项 | `daylight`（白天正常光）、`overcast`（阴天漫射光）、`dusk_dawn`（黄昏/黎明）、`night_lit`（夜间有路灯）、`night_dark`（夜间无路灯暗光）、`tunnel_portal_transition`（隧道进出明暗过渡）、`strong_glare`（强逆光/远光眩光） |
| `weather_surface`<br>（天气与路面） | 通常 1~2 项 | `dry`（干燥路面）、`rain_wet`（降雨/湿滑反光路面）、`standing_water`（明显积水）、`fog_haze`（雾霾低能见度）、`snow_ice`（冰雪路面） |
| `special_elements`<br>（显著特殊元素） | 可多选，无则 `[]` | `construction_zone`（施工围挡占道）、`traffic_cones_barriers`（锥桶/水马阵列）、`gore_chevron_marking`（导流鱼肚线）、`faded_or_double_markings`（新旧重叠/磨损标线）、`heavy_congestion`（明显拥堵排队）、`dense_vru_pedestrians_cyclists`（密集行人/两轮车混行）、`large_truck_or_special_vehicle`（大货车/挂车/特种车临近）、`cut_in_or_close_vehicle`（旁车加塞切入/近距交互）、`roadside_parking_occlusion`（路侧违停遮挡）、`camera_blur_or_raindrop`（镜头雨滴/污渍模糊） |

此外，系统自动将上述维度与 `open_tags` 拼接为统一的 `flat_tags` 字符串数组（格式为 `<维度>:<标准码>` 或 `open:<中文词>`），供下游一键过滤。

---

## 5. 运行环境说明

为保留宿主机适配 96GB PPU 的 `torch 2.4.0+cu123`，同时支持 `Qwen3-VL` 所需的新版 `transformers (4.57.6)`，环境安装在 CPFS 持久化隔离目录中，模型权重缓存亦持久化在 CPFS 上：

- **Python 解释器路径**：`/mnt/cpfs_a800_large/workspace/gac_dangling/.venv_clip_tagger/bin/python`
- **持久化模型缓存目录**：`/mnt/cpfs_a800_large/workspace/gac_dangling/.hf_cache`（已缓存 `Qwen/Qwen3-VL-8B-Instruct` 完整权重，离线/重启后可直接秒级加载）

若需在终端简化命令，可先声明别名：

```bash
cd /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine
TAG_PY=/mnt/cpfs_a800_large/workspace/gac_dangling/.venv_clip_tagger/bin/python
```

---

## 6. 常用运行命令手册

### 6.1 干跑检查数据源（不加载大模型，验证 Clip 枚举数量）

```bash
$TAG_PY scripts/run_clip_tagger.py --dry-run
```

支持三种输入源（通过 `--source` 指定，自动识别类型）：
1. **已有索引 JSON**（默认）：`outputs/cache/new_clear_train_lmdb_2_scene_index.json`（只取 `video_path` / `clip_id` / `scene_token`，忽略 `raw_tags`）；
2. **任意 MP4 视频目录**：`--source /path/to/videos_dir --source-type dir`；
3. **路径清单文件**：`--source /path/to/clips.txt`（每行一个 MP4 路径）或 `.jsonl` 清单。

### 6.2 小批量先导试跑与重新开始

```bash
# 从头试跑前 50 条 Clip（--no-resume 会清空旧的 clip_tags.jsonl 重新生成）
$TAG_PY scripts/run_clip_tagger.py \
  --limit 50 \
  --batch-size 8 \
  --no-resume
```

### 6.3 全量遍历打标与断点续跑（推荐生产命令）

默认配置文件 `configs/clip_tagger.yaml` 已开启 `resume: true`、`limit: 0`、`batch_size: 8`。直接运行即可从上次已完成的条数之后无缝继续遍历剩余全部 Clip：

```bash
# 前台直接运行（随时 Ctrl+C 中断，下次执行同一命令自动续跑）
$TAG_PY scripts/run_clip_tagger.py

# 或使用 nohup 挂载后台跑完全量 5,956 条 Clip
nohup $TAG_PY scripts/run_clip_tagger.py > outputs/clip_tagger/full_run.log 2>&1 &
tail -f outputs/clip_tagger/full_run.log
```

### 6.4 切换三目前视拼接或调整抽帧密度

```bash
# 开启左前 + 前广角 + 右前 三相机拼接（适合需要观察大角度路口或侧方汇流的场景）
$TAG_PY scripts/run_clip_tagger.py \
  --view-mode front_3cam \
  --target-width 980 \
  --batch-size 4 \
  --output-dir outputs/clip_tagger_3cam

# 指定若干特定 scene_token 或 clip_id 定向重跑调试，并保留模型原始输出文本
$TAG_PY scripts/run_clip_tagger.py \
  --clip-ids GACRT022_1756902114 GACRT022_1761445810 \
  --save-raw-output \
  --output-dir outputs/clip_tagger_debug \
  --no-resume
```

---

## 7. 输出产物格式详解

默认输出在 `outputs/clip_tagger/` 目录下，包含两个核心文件：

### 7.1 `clip_tags.jsonl`（逐 Clip 完整标签与摘要记录）

每行一个独立的 JSON 对象（`ClipTagRecord`），字段如下：

```json
{
  "clip_id": "1e5bc990-6eee-5b31-a7c7-50947635aacd",
  "scene_token": "GACRT022_1761443854",
  "video_path": "/mnt/cpfs_a800_large/dataset/.../1e5bc990-6eee-5b31-a7c7-50947635aacd_virtual_camera_2hz.mp4",
  "model_name": "Qwen3-VL-8B-Instruct",
  "view_mode": "front_wide",
  "total_video_frames": 40,
  "sampled_frame_indices": [0, 4, 9, 13, 17, 22, 26, 30, 35, 39],
  "approx_duration_sec": 19.5,
  "road_type": ["urban_main_road"],
  "road_structure": ["straight", "intersection_crossroads"],
  "ego_maneuver": ["go_straight", "stop_or_creeping"],
  "lighting": ["overcast"],
  "weather_surface": ["dry"],
  "special_elements": [
    "construction_zone",
    "dense_vru_pedestrians_cyclists",
    "large_truck_or_special_vehicle"
  ],
  "summary_zh": "自车在阴天的城市主干道上直行，途经有红绿灯的平交路口并短暂停车，道路两侧有施工围挡和密集非机动车，曾有大型货车临近。",
  "open_tags": ["红绿灯路口", "路边施工围挡", "非机动车混行"],
  "visual_evidence": "画面中可见路口红绿灯、路边黑色施工围挡、非机动车道上骑行者及一辆白色平板货车驶过。",
  "confidence": "high",
  "flat_tags": [
    "road_type:urban_main_road",
    "road_structure:straight",
    "road_structure:intersection_crossroads",
    "ego_maneuver:go_straight",
    "ego_maneuver:stop_or_creeping",
    "lighting:overcast",
    "weather_surface:dry",
    "special_elements:construction_zone",
    "special_elements:dense_vru_pedestrians_cyclists",
    "special_elements:large_truck_or_special_vehicle",
    "open:红绿灯路口",
    "open:路边施工围挡",
    "open:非机动车混行"
  ],
  "parse_ok": true,
  "error": null,
  "raw_output": null,
  "elapsed_sec": 2.86
}
```

### 7.2 `tag_catalog.json`（全局统计与倒排检索索引）

用于下游脚本在毫秒级按标签拉取候选 `scene_token` / `clip_id` 列表：
- `total_clips` / `parse_ok_clips` / `failed_clips_count`：总处理数与解析成功率统计；
- `dimension_counts`：6 大核心维度下每个标准码的命中 Clip 计数；
- `top_open_tags`：高频开放长尾词统计（可用于发现新高频场景并扩充固定词表）；
- `inverted_index`：键为任意 `flat_tag`（如 `"special_elements:traffic_cones_barriers"`），值为命中的 `[{"scene_token": ..., "clip_id": ..., "video_path": ...}]` 数组。

下游可以用倒排索引取出某类场景的全部 `scene_token`：

```python
import json

catalog = json.load(open("outputs/clip_tagger/tag_catalog.json", encoding="utf-8"))
hits = catalog["inverted_index"].get("special_elements:traffic_cones_barriers", [])
scene_tokens = [item["scene_token"] for item in hits]
```
