# gac_zhouyi 工作目录说明

本目录用于自动驾驶场景分类挖掘（高速直行 `highway_go_straight`、高速变道 `highway_straight_lane_change`、环岛 `roundabout`、乡道 `rural_road`）。

## 目录结构

```text
gac_zhouyi/
├── README.md                                  # 本说明文档
├── inputs/                                    # 原始输入清单与验证集清单
│   ├── human_label_63k.csv                    # 63,378 条人工标注清单
│   ├── human_label_ruqi.csv                   # 11,698 条如祺人工标注清单
│   ├── human_label_shujutang.csv              # 10,892 条数据堂人工标注清单
│   └── val/                                   # 验证集与辅助清单
│       ├── val_clip.csv
│       ├── val_clip2.csv
│       └── urban_intersection_clip_names.csv
├── results/                                   # 最终交付成果
│   ├── human_label_3csv_mining/               # 三份人工标注清单的场景分类汇总 CSV（v2 全量重筛 + 乡道筛选，10Hz）
│   │   ├── highway_go_straight.csv            # 高速直行（19,018 条，含高速/互通立交/国道/快速路/高架等）
│   │   ├── highway_straight_lane_change.csv   # 高速变道（8,896 条，基于 3D lb_all.json 跨线真值）
│   │   ├── roundabout.csv                     # 环岛（209 条，含 100% 目视复核新增 93 条）
│   │   ├── rural_road.csv                     # 乡道（2,257 条，乡道/村道/山路/田间路，与前三类严格互斥）
│   │   ├── summary.json                       # 分类统计、v1/v2 对比与 4 类互斥 QA 校验报告
│   │   ├── qa_review_v2/overview.html         # 高速/环岛/未归类 120 条抽检可视化复核页
│   │   └── qa_review_rural/overview.html      # 乡道 100 条抽检可视化复核页（含边界剔除样本）
│   ├── rural_road_3sub_5hz/                   # 乡道细分场景（5Hz front_wide_110 起止帧，4 列格式）
│   │   ├── rural_road_go_straight.csv         # 乡道直行（1,532 条，整段 5Hz 视频 0..N-1）
│   │   ├── rural_road_turn_left.csv           # 乡道左转（340 条 / 301 clip，精准 5Hz 左转起止帧）
│   │   ├── rural_road_turn_right.csv          # 乡道右转（311 条 / 276 clip，精准 5Hz 右转起止帧）
│   │   ├── summary.json                       # 5Hz 乡道细分统计与 QA 校验报告
│   │   └── qa_review/overview.html            # 115 条带 5Hz 帧号与区间标注的视频抽检页
│   └── human_label_3csv_5hz/                  # 全部 6 类统一 4 列 5Hz 交付目录（clip_name,source_table,start_frame,end_frame）
│       ├── highway_go_straight.csv            # 高速直行（19,018 条，整段 5Hz 视频 0..N-1）
│       ├── highway_straight_lane_change.csv   # 高速变道（8,896 条，精准 5Hz 变道起止帧）
│       ├── roundabout.csv                     # 环岛（209 条，精准 5Hz 环岛起止帧）
│       ├── rural_road_go_straight.csv         # 乡道直行（1,532 条，整段 5Hz 视频 0..N-1）
│       ├── rural_road_turn_left.csv           # 乡道左转（340 条 / 301 clip）
│       ├── rural_road_turn_right.csv          # 乡道右转（311 条 / 276 clip）
│       ├── summary.json                       # 6 类统一统计与 15 组两两互斥 QA 报告
│       └── qa_review_hw_rb/overview.html      # 全部 6 类统一抽检页（190 条，含高速直行/高速变道/环岛/乡道直行/乡道左转/乡道右转）
└── data_mine/                                 # 核心工程代码、共享索引、最新运行目录与归档
    ├── clip_tagger/                           # 纯视觉 VLM 打标模块
    ├── configs/                               # 配置文件
    ├── docs/                                  # 使用说明与 LMDB 字段文档
    ├── scripts/                               # 场景筛选、可视化复核与批处理脚本
    │   ├── filter_highway_map.py              # 高速直行筛选规则
    │   ├── filter_highway_straight_lane_change.py  # 高速变道筛选规则
    │   ├── filter_roundabout_map.py           # 环岛地图几何+区间筛选规则
    │   ├── filter_rural_road.py               # 乡道筛选独立入口（支持默认 3 CSV 或自定义 --input-csv）
    │   ├── filter_rural_road_maneuvers.py     # 乡道细分（直行/左转/右转）及 5Hz 起止帧识别脚本
    │   ├── export_human_label_3csv_5hz.py     # 统一导出全部 6 类 4 列 5Hz CSV（高速直行/高速变道/环岛/乡道3子类）
    │   ├── highway_speed_gate.py              # 峰值速度 (>18 m/s) 与 urban_main_road 门控
    │   └── human_label_3csv/                  # 3 份 CSV（LMDB + OSS + VLM）分类流水线脚本
    ├── outputs/                               # 核心共享资产（原位保留）
    │   ├── clip_tagger_scene_index/           # 全量 Qwen3-VL-8B 视觉标签库 (1.2G)
    │   └── scene_index/                       # 全量 13 份 LMDB 场景索引 (211M)
    ├── scenario_mining/                       # 当前有效/最新运行目录
    │   ├── full_scene_run_20261211_speed18/   # 全量 LMDB speed18 完整产出
    │   ├── val_clip2_run_v3_speed18/          # val_clip2 最新 v3 评估与 HTML 复核页
    │   ├── human_label_3csv_mining_work/      # v1 3 份 CSV 分类中间结果与断点缓存
    │   ├── human_label_3csv_remine_v2/        # v2 全量 3 份 CSV 重筛中间特征、VLM 缓存与审核记录
    │   ├── human_label_3csv_rural_road/       # 乡道筛选补扫特征、双提示词 VLM 缓存与分层审核记录
    │   └── rural_road_3sub_5hz/               # 乡道细分 5Hz 轨迹事件分析缓存与审核接触表
    └── archive/                               # 历史实验与旧版测试归档（完整保留未删）
        ├── results_human_label_3csv_mining_v1/# v1 原版 3 份 CSV 交付结果完整备份
        ├── outputs_tests/                     # 原 outputs/ 下的测试目录 (avtest, biandao)
        └── scenario_mining_legacy/            # 旧版场景挖掘与审查实验 (~7.4G)
```

## 常用入口

- **最新 4 份场景分类 CSV（10Hz）**：`results/human_label_3csv_mining/`（统一采用 OSS 原生 10Hz `front_wide_110` 帧号与 19 位纳秒时间戳；列结构：`clip_name,标签,起始帧id,终止帧id,起始帧时间戳,终止帧时间戳,数据来源`）
- **乡道细分 3 份 CSV（5Hz）**：`results/rural_road_3sub_5hz/`（`rural_road_go_straight.csv`、`rural_road_turn_left.csv`、`rural_road_turn_right.csv`；列结构：`clip_name,source_table,start_frame,end_frame`，起止帧对齐 5Hz `front_wide_110` 视频帧号）
- **重跑 v2 全量三清单重筛与导出**（支持断点续跑）：
  ```bash
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 data_mine/scripts/human_label_3csv/remine_v2_scan_oss.py --workers 10 --io-threads 6
  python3 data_mine/scripts/human_label_3csv/remine_v2_vlm.py --mode post_scan --batch-size 24
  python3 data_mine/scripts/human_label_3csv/remine_v2_classify_and_export.py --export
  python3 data_mine/scripts/human_label_3csv/remine_v2_build_qa_html.py
  ```
- **重跑乡道（`rural_road`）及细分（直行/左转/右转 · 5Hz）筛选与导出**：
  ```bash
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 data_mine/scripts/filter_rural_road.py --stage all --batch-size 20
  python3 data_mine/scripts/filter_rural_road_maneuvers.py --workers 16
  ```
- **最新 6 份统一场景分类 CSV（5Hz，4 列）**：`results/human_label_3csv_5hz/`（`highway_go_straight.csv`、`highway_straight_lane_change.csv`、`roundabout.csv`、`rural_road_go_straight.csv`、`rural_road_turn_left.csv`、`rural_road_turn_right.csv`；列结构：`clip_name,source_table,start_frame,end_frame`，起止帧精确对齐 `front_wide_110` 5Hz 视频帧号）
- **重跑全部 6 类 5Hz 导出**：
  ```bash
  python3 data_mine/scripts/export_human_label_3csv_5hz.py --workers 24
  ```
- **查看质量抽检总览**：`results/human_label_3csv_5hz/qa_review_hw_rb/overview.html`、`results/rural_road_3sub_5hz/qa_review/overview.html`、`results/human_label_3csv_mining/qa_review_v2/overview.html`
- **查看 `val_clip2` 最新审查总览**：`data_mine/scenario_mining/val_clip2_run_v3_speed18/overview.html`

## DSW 重启后恢复开发环境

Antigravity 的程序、会话、配置和 VS Code 扩展存于 `antigravity/`，Codex 用户数据与扩展存于 `codex/`，代理存于 `mihomo/`。

DSW 实例的自定义启动脚本会在开发服务启动前运行下面的命令。它重建软链接，将 Codex、Codex Audio 和 Antigravity 的持久化注册记录合并到当前 VS Code Server 的 `extensions.json`，并启动 Mihomo。这条命令也可以在服务器终端手动执行。

```bash
bash /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/env_scripts/restore_after_reboot.sh
```

启动结果可在 `/var/log/user-command/` 的日志中查看。

## 从 OSS 补扫 human_label_not_in_206252.csv

从本目录运行。OSS 扫描按清单读取三种来源，使用 `front_wide_110` 图像文件名中的帧号和时间戳对齐 `ego_raw/IE_post_traj.asc`，同时支持道路真值 `lb_all.json` 中的 `center_line` 和 `centerline`。VLM 用 `calib_virtual_camera/calib_cam_front_wide_fov110.json` 核对虚拟相机后读取对应图像。高速类复用峰值车速大于 18 m/s 的门槛及原有轨迹规则。环岛仍使用道路几何和自车轨迹定位区间。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 data_mine/scripts/human_label_3csv/scan_oss_clips.py \
  --input-csv human_label_not_in_206252.csv --workers 12 --chunk-size 16

python3 data_mine/scripts/human_label_3csv/classify_oss_scenes.py \
  --input-csv human_label_not_in_206252.csv --device auto
```

按同一条命令重跑会复用已扫描的分片和成功的 VLM 推理。VLM 默认复核规则候选，`--clip CLIP_NAME` 可指定样本，`--all-clips` 可检查规则未命中的画面。使用 `--vlm-limit 0` 可在扫描时根据已完成分片导出当前进度。汇总里的 `raw_scanned_clips` 是实际完成原始数据扫描的条数。

OSS 前视文件不可读时，`--front-mirror-root` 可指向镜像的 `raw_data` 目录。脚本验证镜像帧数以及首尾帧和候选区间边界的帧号、时间戳，再读取 110° 前视图。VLM 日志记录实际图像目录。高速事件的道路真值复核仍使用清单中的原始路径。

`results/human_label_not_in_206252/` 下的 `existing_matches.csv` 汇总清单与已有三类结果的交集。`candidates.csv` 含候选帧区间、轨迹/地图依据和 VLM 复核状态，`front_vlm.jsonl` 可追溯到每次抽取的图像文件。三份按场景命名的 CSV 采用现有交付列。高速变道若由 VLM 确认道路类型、自车动作待定，也可用变道轨迹和相交车道线共同判定。高速候选若在平面上跨过人行横道或停车线，会留在候选表中。
