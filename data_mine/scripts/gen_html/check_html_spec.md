# 场景挖掘人工复核 HTML 可视化标准规范（AI 工具复现指南）

> **包内容**：
> - `gen_html/check_html_spec.md`：本规范文档
> - `gen_html/build_check_html.py`：通用、零外部框架依赖的静态 HTML 生成脚本
>
> **适用范围**：`scenario_mining` 下任意场景（如 `ramp_exit`、`ramp_merge`、`large_intersection_right_turn`、`sharp_curve` 及后续新增场景）的示例验证页与批量抽检复核页。

---

## 0. 给 AI 工具的快速执行指南（Quick Start）

如果你是接手新场景的 AI 编程助手，按以下 3 步即可一键复现完全合规的复核页面，**无需从零手写 HTML**：

1. **检查输入素材**：确认待复核批次下的主结论 JSONL、视频目录（可选，可多个）、参考/诊断图目录（可选，可多个），以及可选的 `stage4a` / `stage4b` / `clip_tags.jsonl`。
2. **调用参考脚本**：直接运行 `python3 gen_html/build_check_html.py ...`（详见第 6 节参数表与示例）。
   - 若原始视频包含高分辨率（宽 > 1920）或高码率（> 10 Mbps）的未重编码原片，**务必加上 `--web-safe-video`**，否则部分浏览器无法播放。
   - 若主结论 JSONL 记录远多于已导出的视频/图片数量，可加 `--only-with-media` 仅渲染已有素材的抽检子集。
3. **执行第 7 节一键校验脚本**：确保零断链、零 `index.html`、样式与媒体尺寸全部达标。

### 硬性约束（Must Follow）
- **禁止生成 `index.html`**：总览页固定为 `overview.html`，分组页固定为 `group.html`，单条详情页固定为 `conclusion.html`。
- **全英文路径与文件名**：输出目录与文件仅使用 ASCII 英文、数字、下划线；页面内容使用简体中文。
- **纯静态相对路径**：所有 `href` / `src` 与默认媒体软链均使用相对路径，离线 `file://` 或外部查看器均可直接打开；**不要擅自启动后台 HTTP 服务**（除非用户明确要求）。
- **只读输入、不改原目录**：切勿修改或覆盖原始场景数据目录，所有产物统一写入 `--output-dir`。
- **运行环境要求**：Python 3.10+（仅标准库即可运行）；仅在使用 `--web-safe-video` 转码时依赖 `av`（PyAV，需内置 `libx264` 编码器）。

---

## 1. 输入规范（Inputs）

### 1.1 必需输入
| 输入项 | CLI 参数 | 说明 |
|---|---|---|
| 主结论文件 | `--input-jsonl` | 每行一条 JSON，决定页面条目顺序、分组与最终保留/拒绝状态 |
| 输出目录 | `--output-dir` | 建议命名为 `<batch_dir>/check_html`（生成时会重建该目录） |

主结论 JSONL 的公共字段见下。下面这组业务字段是 `ramp_exit` 的参考样例，不是所有场景的固定 schema。换场景时保留 `clip_id` / `scene_token` / `span_ok` / `sub_type` / `reject_code` / `reason` 等公共字段，锚点名、运动学键和图例文案用 `--labels-json` 适配（见第 1.2 节），页面上要额外展示的字段放入 `display_extra`。
```json
{
  "clip_id": "string",
  "scene_token": "string",
  "index_name": "string",
  "span_ok": true,
  "sub_type": "type_a_curve_offramp",
  "reject_code": null,
  "start_video_id": 17,
  "end_video_id": 32,
  "cutout_video_id": 23,
  "gore_video_id": 25,
  "coarse_tier": "T1",
  "coarse_matched_rules": ["..."],
  "summary_zh": "string",
  "reason": "string",
  "metrics": {
    "strong_keep": "late_curve",
    "v_start_mps": 22.1,
    "v_end_mps": 11.4,
    "cw_drop_deg": 48.2,
    "end_lat_m": -12.5,
    "delta_z_m": -2.3,
    "min_turn_radius_m": 42.0
  },
  "display_extra": [
    {"k": "自定义字段名", "v": "自定义值"}
  ]
}
```

### 1.2 可选输入（存在则自动关联，缺失则安全降级）
| 输入项 | CLI 参数 | 关联键 | 用途 |
|---|---|---|---|
| 检查视频目录 | `--video-dir`（可重复传多个） | 文件名含 `scene_token` 或 `clip_id` | 匹配 `.mp4` / `.webm`（多文件命中取最新 `mtime`） |
| 诊断/参考图目录 | `--diag-dir`（可重复传多个） | 文件名含 `scene_token` 或 `clip_id` | 匹配 `.png` / `.jpg` / `.jpeg` / `.webp` |
| 几何初判文件 | `--stage4a-jsonl` | `clip_id` / `scene_token` | 展示纯运动学/地图初判结论，与融合结论对照 |
| VLM 复核文件 | `--stage4b-jsonl` | `clip_id` / `scene_token` | 展示视觉模型判定、视觉依据与锚点帧 |
| Stage 2/3 标签文件 | `--tags-jsonl` | `clip_id` / `scene_token` | 当主结论缺 `summary_zh` 时自动补全中文摘要 |
| 场景适配字典 | `--labels-json` | 分组码、运动学键、锚点键 | 按具体场景覆盖中文名、锚点字段与图例文案。不传时使用 `ramp_exit` 参考默认值 |

`--labels-json` 只写本场景需要改的项，未写的项沿用参考默认值：

```json
{
  "subtype_labels": {
    "type_a_curve_onramp": "Type-A 弯道上匝道汇入",
    "large_right_turn": "大路口右转"
  },
  "reject_labels": {
    "pass_by_merge": "主线直行路过汇流口",
    "toll_plaza_merge": "收费站广场收窄并道"
  },
  "metric_labels": {
    "d_pre_m": "汇前距离",
    "yaw_span_deg": "航向变化"
  },
  "span_anchors": [
    {"key": "merge_nose_video_id", "label": "nose"},
    {"key": "merge_start_video_id", "label": "merge"}
  ],
  "vlm_anchors": [
    {"key": "merge_start_frame", "label": "开始汇入"},
    {"key": "merge_nose_frame", "label": "汇流鼻端"},
    {"key": "merged_mainline_frame", "label": "并入主线"}
  ],
  "legend_labels": {
    "secondary": "汇入起点 (Merge start)",
    "primary": "汇流鼻端 (Nose)"
  }
}
```

| 键 | 不传时的参考默认 | 传入后 |
|---|---|---|
| `subtype_labels` / `reject_labels` | 内置下匝道子型与拒绝码中文名，未命中则透传英文码 | 与默认表合并，同名键覆盖 |
| `metric_labels` | 只显示参考键，短标签固定（如 `cw_drop_deg` → `右偏`） | 同名参考键改显示名；不在参考键里的字段按这里的中文名追加 |
| `span_anchors` | 保留样本在 `start–end` 后只附第一个有值的键：`gore_video_id`，否则 `cross_video_id` | 按列表顺序附上全部有值的锚点 |
| `vlm_anchors` | 有任一默认键即显示 `切出 / 鼻端 / 进入匝道` | 只拼接本场景列表里有值的键 |
| `legend_labels` | 灰=区间外、绿=命中区间、橙=切出点、红=分流鼻端、白竖线=当前帧 | 按 `out` / `in` / `secondary` / `primary` / `current` 覆盖对应文案，颜色不变 |

---

## 2. 输出目录结构与命名规范（Outputs）

```text
check_html/
├── overview.html                                  # 一级：总览页（kept/* 在前，rejected/* 在后）
├── kept/
│   └── <sub_type>/                                # 缺失 sub_type 时自动归入 default
│       ├── group.html                             # 二级：该子型分组列表页
│       └── <NN>_<scene_token>/                    # NN 自动按总条数补零（两位或三位）
│           ├── conclusion.html                    # 三级：单条结论与媒体详情页
│           ├── check_video.mp4                    # 相对路径软链（或复制/转码文件）
│           └── diag.png                           # 相对路径软链（或复制文件）；缺失时页面显示占位符
└── rejected/
    └── <reject_code>/                             # 缺失 reject_code 时自动归入 other
        ├── group.html
        └── <NN>_<scene_token>/
            ├── conclusion.html
            ├── check_video.mp4
            └── diag.png
```

### 关键结构规则
- **分组排序**：`overview.html` 中 `kept/*` 排在前面，`rejected/*` 排在后面；同大类内按组内首条序号升序排列。
- **顶部返回与翻页链路**：每个子页面（`group.html`、`conclusion.html`）顶部均提供醒目的 **`← 返回总览`** 相对链接按钮（`.back-btn`）及面包屑导航；每个 `conclusion.html` 底部包含全局序号顺序的 `上一条 / 下一条` 相对路径链接，支持跨组连续翻页。
- **缺失占位符**：若某条样本缺少参考/诊断图，页面仍保留 `<h2>诊断图</h2>` 区块并渲染深色虚线占位框 **`参考图缺失`**（缺视频同理显示 **`检查视频缺失`**），便于人工识别素材缺口。

---

## 3. 文字、视频与图表的数据来源映射

### 3.1 详情页信息表（`.grid` 标准字段映射）
| 页面显示项 | 数据来源 | JSON 字段（含兼容别名） | 格式化 / 缺失处理 |
|---|---|---|---|
| 顶部徽章 1 | 主结论 | `span_ok` / `passed` / `pass_sharp` | `true` → 绿色 `保留`；`false` → 红色 `拒绝`（全缺默认保留） |
| 顶部徽章 2 | 主结论 | `sub_type` / `curve_kind` / `reject_code` | 查中文映射表；未命中直接透传原英文码 |
| `融合结论` | 主结论 | `reason` | 缺失显示 `—` |
| `VLM判定` | `--stage4b-jsonl` | `scene_verdict` / `span_ok` | 优先 `scene_verdict`；没有时 `span_ok=true/false` 显示为 `通过` / `拒绝`。未提供文件或两个字段都无值时隐藏 |
| `VLM依据` | `--stage4b-jsonl` | `visual_reason` / `reason` | 无值隐藏 |
| `VLM锚点` | `--stage4b-jsonl` | 默认 `cutout_frame` / `gore_pass_frame` / `entered_ramp_frame`；其它场景见 `vlm_anchors` | 默认拼成 `切出 X / 鼻端 Y / 进入匝道 Z`。配置了 `vlm_anchors` 后只拼有值的键。无相关键隐藏 |
| `几何初判` | `--stage4a-jsonl` | `span_ok`, `sub_type`/`reject_code`, `reason` | 拼接为 `通过/拒绝 <code>；<reason>`；未提供文件时隐藏 |
| `强规则` | 主结论 | `metrics.strong_keep` | 无该键时隐藏 |
| `粗筛` | 主结论 | `coarse_tier`, `coarse_matched_rules` | 无值隐藏 |
| `Stage2摘要` | 主结论或 `--tags-jsonl` | `summary_zh` | 优先主结论，其次 `--tags-jsonl`；均无则隐藏 |
| `数据源` | 主结论 | `index_name` | 无值隐藏 |
| `运动学` | 主结论 | `metrics` 中的参考标量，或无 `metrics` 时的顶层平铺字段；场景自有键通过 `metric_labels` 点名 | 参考键只要有值就拼接（`v a→b m/s`、`右偏`、`末段横移`、`Δz`、`Rmin`），不再要求这组键同时出现。其它键不自动展开，写入 `metric_labels` 后按该中文名追加。无 `metrics` 时汇总 `mean_speed_mps`、`min_radius_m`、`sharp_radius_m`、`heading_deg`、`net_heading_deg`、`path_length_m`、`arc_m` |
| `span` | 主结论 | `start_video_id`, `end_video_id`，以及默认 `gore_video_id` / `cross_video_id` 或 `span_anchors` | 保留且起止帧都有值时显示 `{start}–{end}`，再附锚点；拒绝或起止帧缺失显示 `—` |
| 自定义扩展行 | 主结论 | `display_extra`（`[{"k": "...", "v": "..."}]`） | 自动追加到 `.grid` 末尾 |

### 3.2 检查视频（`check_video.mp4`）与诊断图（`diag.png`）规格建议
- **检查视频**：推荐 2Hz H.264（`yuv420p`，宽 800~1024px）；对 10Hz 长视频应按 `step=5` 均匀抽帧至 2Hz 全片实速导出（不截断关键分流/汇入事件）。
  - **推荐布局**：顶部固定独立 HUD 区（含状态/指标、固定时间轴进度条及颜色图例，避免被浏览器原生 `<video controls>` 底部控制栏遮挡）+ 双行三视角画面（上排左前 `FL` / 右前 `FR`，下排大前视 `FRONT` 占满整行宽度）。
  - **页面图例条（`.vlegend`）**：HTML 详情页在 `<video>` 下方同步渲染图例条。颜色语义固定：灰色=区间外、绿色=命中区间、橙色=次锚点、红色=主锚点、白竖线=当前帧。默认文案是匝道参考（切出点 / 分流鼻端）；其它场景用 `legend_labels` 换成自己的锚点名称。
  - 若直接复用未重编码的原始多视角拼接 MP4（如 `3072×1536`、Level 5.0、码率 17~57 Mbps），**必须启用 `--web-safe-video`**，脚本会自动将其转码为宽 `<=1024px`、H.264 Main、`yuv420p`、`faststart` 存放在 `check_html` 目录内。
- **诊断图**：推荐深色背景（`#121417`）PNG，可为四联物理诊断图（BEV 轨迹 + 车速 + 航向/曲率 + 高程/纵坡）或单张 BEV 地图真值图（如 `gt_bev/`）。

---

## 4. 统一 CSS 与尺寸红线

所有三级页面内联以下统一深色主题 CSS（已内置于 `gen_html/build_check_html.py`）：

```css
body{margin:0;background:#121417;color:#e8eaf0;font:15px/1.55 "Noto Sans SC","Source Han Sans SC",sans-serif}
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
```

- 正文最大宽度：`1100px`
- 视频显示宽度：固定 `640px`（`max-width: 100%; height: auto`）
- 诊断图 / 占位框宽度：`min(960px, 100%)`

---

## 5. 跨场景字段兼容规则

`gen_html/build_check_html.py` 内置以下兼容逻辑，可直接适配历史及未来新增场景：
1. **保留状态别名**：`span_ok` → `passed` → `pass_sharp` → 默认 `true`。
2. **子型/拒绝码缺省**：`sub_type` 兼容 `curve_kind`，缺失归入 `kept/default`；拒绝缺 `reject_code` 归入 `rejected/other`。
3. **锚点字段**：未配置时优先 `gore_video_id`，其次 `cross_video_id`，均无则仅展示 `start–end`。其它场景在 `--labels-json` 的 `span_anchors` 里写自己的字段名和标签，页面按该列表展示。
4. **运动学**：参考键（速度、右偏、横移、高差、最小转弯半径）有值即显示，缺哪项就跳过哪项。场景自己的指标写入 `metric_labels` 后才出现在这一行，避免把内部计算量全部铺开。没有 `metrics` 时，汇总顶层的 `mean_speed_mps`、`min_radius_m`、`sharp_radius_m`、`heading_deg`、`net_heading_deg`、`path_length_m`、`arc_m`。
5. **文本摘要外联**：支持 `--tags-jsonl` 从 `clip_tags.jsonl` 自动补全 `summary_zh`。
6. **场景适配**：分组中文名、运动学显示名、span / VLM 锚点和图例文案都放在同一个 `--labels-json`。不传该文件时，锚点与图例使用 `ramp_exit` 参考默认值。

---

## 6. `gen_html/build_check_html.py` 完整参数与调用示例

### 6.1 CLI 参数一览
| 参数 | 必填 | 默认值 | 说明 |
|---|---|---|---|
| `--input-jsonl` | 是 | — | 主结论 JSONL 路径 |
| `--output-dir` | 是 | — | 目标 `check_html` 输出目录 |
| `--title` | 否 | `scenario_mining review` | 总览页标题与面包屑前缀 |
| `--video-dir` | 否 | `[]` | 视频目录，可重复传入多个（按先后顺序优先匹配） |
| `--diag-dir` | 否 | `[]` | 诊断/参考图目录，可重复传入多个 |
| `--stage4a-jsonl` | 否 | `None` | Stage 4A 几何初判 JSONL |
| `--stage4b-jsonl` | 否 | `None` | Stage 4B VLM 复核 JSONL |
| `--tags-jsonl` | 否 | `None` | Stage 2/3 `clip_tags.jsonl`（补全 `summary_zh`） |
| `--labels-json` | 否 | `None` | 场景适配 JSON：`subtype_labels` / `reject_labels` / `metric_labels` / `span_anchors` / `vlm_anchors` / `legend_labels`。不传则锚点与图例使用匝道参考默认值 |
| `--copy-media` | 否 | `False` | 复制媒体文件替代相对软链（适合打包外发或不支持软链的环境） |
| `--only-with-media` | 否 | `False` | 跳过既无视频又无图片的记录 |
| `--web-safe-video` | 否 | `False` | 自动将超分辨率/高码率/非 `yuv420p` MP4 转码为浏览器兼容 H.264 |

脚本执行成功后会在 stdout 输出一行 JSON 统计摘要，例如：
```json
{"pages": 16, "groups": 2, "mp4_linked": 16, "mp4_transcoded": 10, "png_linked": 10, "png_missing": 6}
```

### 6.2 标准调用示例
```bash
# 示例 1：参考场景 ramp_exit。不传 --labels-json，锚点与图例使用内置默认值
python3 gen_html/build_check_html.py \
  --input-jsonl outputs/ramp_exit/examples/v3/stage4c_fused_spans.jsonl \
  --stage4a-jsonl outputs/ramp_exit/examples/v3/stage4a_spans.jsonl \
  --stage4b-jsonl outputs/ramp_exit/examples/v3/stage4b_vlm.jsonl \
  --video-dir outputs/ramp_exit/examples/v3/check_mp4s \
  --diag-dir outputs/ramp_exit/examples/v3/diag_plots \
  --output-dir outputs/ramp_exit/examples/v3/check_html \
  --title "ramp_exit v3"

# 示例 2：另一场景（如 ramp_merge）。公共参数不变，场景差异写进 --labels-json
python3 gen_html/build_check_html.py \
  --input-jsonl outputs/ramp_merge/examples/v2/stage4c_fused_spans.jsonl \
  --stage4a-jsonl outputs/ramp_merge/examples/v2/stage4a_spans.jsonl \
  --stage4b-jsonl outputs/ramp_merge/examples/v2/stage4b_vlm.jsonl \
  --video-dir outputs/ramp_merge/examples/v2/check_mp4s \
  --diag-dir outputs/ramp_merge/examples/v2/diag_plots \
  --labels-json outputs/ramp_merge/viz_labels.json \
  --output-dir outputs/ramp_merge/examples/v2/check_html \
  --title "ramp_merge v2"

# 示例 3：历史多目录场景（如 large_intersection_right_turn，含高码率原片与部分缺图）
python3 gen_html/build_check_html.py \
  --input-jsonl <SCENE_DIR>/turn_spans.jsonl \
  --stage4b-jsonl <SCENE_DIR>/turn_spans_vlm.jsonl \
  --tags-jsonl <SCENE_DIR>/clip_tags.jsonl \
  --video-dir <SCENE_DIR>/span_check_mp4 \
  --video-dir <SCENE_DIR>/check_mp4 \
  --diag-dir <SCENE_DIR>/gt_bev \
  --only-with-media \
  --web-safe-video \
  --output-dir outputs/large_intersection_right_turn/check_html \
  --title "large_intersection_right_turn"
```

---

## 7. 生成后一键质检脚本（推荐 AI 每次生成后运行）

将 `<CHECK_HTML_DIR>` 替换为实际输出目录运行以下校验，退出码为 0 即表示完全合标：

```bash
python3 - <<'PY'
import re
from pathlib import Path

root = Path("<CHECK_HTML_DIR>")
assert (root / "overview.html").exists(), "缺少 overview.html"
assert not list(root.rglob("index.html")), "存在禁止的 index.html"

broken = []
for html_file in root.rglob("*.html"):
    txt = html_file.read_text(encoding="utf-8")
    for ref in re.findall(r'(?:href|src)="([^"]+)"', txt):
        if ref.startswith(("http://", "https://", "#")):
            continue
        if not (html_file.parent / ref).resolve().exists():
            broken.append((str(html_file), ref))
assert not broken, f"存在断链: {broken[:5]}"

conclusions = list(root.rglob("conclusion.html"))
assert conclusions, "未生成任何 conclusion.html"
sample_txt = conclusions[0].read_text(encoding="utf-8")
for token in ("max-width:1100px", "width:640px", "overview.html", "group.html"):
    assert token in sample_txt, f"conclusion.html 缺少规范标记: {token}"

print(f"PASS: {len(conclusions)} 条详情页，0 断链，0 index.html")
PY
```
