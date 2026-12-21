1. 先跑一条命令给新 LMDB 生成索引缓存（几秒钟）：
python3 scripts/build_scene_index.py --lmdb-dir /你的新路径/xxx_lmdb
它会自动生成 outputs/cache/xxx_lmdb_scene_index.json。

2. 然后在 configs/clip_tagger.yaml 的 source.path（或命令行 --source outputs/cache/xxx_lmdb_scene_index.json）里指向新生成的 JSON 即可。

3. 如果新数据干脆只有 MP4 目录、没有 LMDB，直接传 --source /你的视频目录 即可，不需要先生成 scene_index.json。

----

TAG_PY=/mnt/cpfs_a800_large/workspace/gac_dangling/.venv_clip_tagger/bin/python

# 1. 全量遍历打标（推荐给新 LMDB 单独指定 --output-dir，避免和旧库结果混在一起）
$TAG_PY scripts/run_clip_tagger.py \
  --model-path /mnt/cpfs_a800_large/workspace/gac_dangling/.hf_cache/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --source /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine/outputs/cache/new_clear_train_lmdb_0_scene_index.json \
  --output-dir /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine/outputs/clip_tagger \
  --batch-size 8 \
  --limit 0

# 如果数据量大，建议后台挂载跑（默认开启 --resume，断了重跑同一条命令自动续接）
nohup $TAG_PY scripts/run_clip_tagger.py \
  --source outputs/cache/xxx_lmdb_scene_index.json \
  --output-dir outputs/clip_tagger_xxx \
  --batch-size 8 \
  --limit 0 \
  > outputs/clip_tagger_xxx.log 2>&1 &

默认路径（由 configs/clip_tagger.yaml 第 9 行控制）： /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine/outputs/clip_tagger/
自定义路径：通过命令行的 --output-dir <你的目录> 指定。

该目录下会产出 2 个文件：
1. clip_tags.jsonl：逐条 Clip 的完整打标与总结记录（每跑完 1 个 Batch 实时追加并 flush，--resume 也是靠读它跳过已完成的 Clip）。
2. tag_catalog.json：全库汇总统计 + 按标签查 Clip 的倒排索引（每处理 100 条以及全部结束时自动刷新）。