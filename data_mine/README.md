# Autodriving Video Tagging (`data_mine`)

全量 Clip 纯视觉打标：不依赖 LMDB 自带 `raw_tags` 或地图标注，遍历 Clip 视频，用本地 `Qwen3-VL-8B-Instruct` 生成固定维度标签、中文过程总结和开放标签。原理与命令见 [`docs/clip_tagger_guide.md`](docs/clip_tagger_guide.md)。

LMDB 读取和 `scene_index.json` 缓存在 `clip_tagger/lmdb_loader.py`。

## 目录

```text
data_mine/
├── clip_tagger/
│   ├── lmdb_loader.py                  # LMDB 读取与 scene_index.json
│   ├── sources.py                      # Clip 枚举（scene_index.json / MP4 目录 / 清单）
│   ├── video_sampler.py                # 九宫格裁剪、均匀抽帧与时间戳烧录
│   ├── taxonomy.py                     # 标签词表、Prompt 与 JSON 校验
│   ├── vlm_runner.py                   # 本地 Qwen3-VL 批推理
│   └── pipeline.py                     # 预解码、断点续跑与倒排索引
├── configs/
│   └── clip_tagger.yaml
├── docs/
│   ├── clip_tagger_guide.md
│   └── lmdb_frame_dict_schema.md
└── scripts/
    ├── build_scene_index.py            # 扫描 LMDB，写出 scene_index.json
    └── run_clip_tagger.py
```

## 使用

```bash
TAG_PY=/mnt/cpfs_a800_large/workspace/gac_dangling/.venv_clip_tagger/bin/python

# 为新 LMDB 生成索引缓存
python3 scripts/build_scene_index.py --lmdb-dir /你的路径/xxx_lmdb

# 全量打标（支持断点续跑）
$TAG_PY scripts/run_clip_tagger.py
```
