set -eu
cd /mnt/data/pre-research/users/gac_dangl/gac_zhouyi/data_mine

PY=/mnt/cpfs_a800_large/workspace/gac_dangling/.venv_clip_tagger/bin/python
MODEL=/mnt/cpfs_a800_large/workspace/gac_dangling/.hf_cache/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
export HF_HUB_OFFLINE=1
export HF_HUB_DISABLE_XET=1
export HF_HOME=/mnt/cpfs_a800_large/workspace/gac_dangling/.hf_cache

BATCH_SIZE=80
DECODE_WORKERS=4
NODE_RANK=${RANK:-0}
NNODES=${WORLD_SIZE:-1}
NGPU=$("$PY" -c "import torch; print(torch.cuda.device_count())")
echo "node ${NODE_RANK}/${NNODES}, local_gpus=${NGPU}, batch_size=${BATCH_SIZE}"

"$PY" - << PY
import json, os
from pathlib import Path

node_rank = int(os.environ.get("RANK", "0"))
nnodes = int(os.environ.get("WORLD_SIZE", "1"))
ngpu = int("${NGPU}")
total = nnodes * ngpu
out_root = Path("outputs/clip_tagger_dlc/shards")
out_root.mkdir(parents=True, exist_ok=True)

done = set()
done_path = Path("outputs/clip_tagger/clip_tags.jsonl")
if done_path.exists():
    for line in done_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        done.add(f"{obj.get('scene_token','')}::{obj.get('clip_id','')}")

data = json.load(open("outputs/cache/new_clear_train_lmdb_0_scene_index.json", encoding="utf-8"))
pending = []
for scene in data.get("scenes", []):
    key = f"{scene.get('scene_token','')}::{scene.get('clip_id','')}"
    if key not in done:
        pending.append(scene)

for local in range(ngpu):
    gid = node_rank * ngpu + local
    part = pending[gid::total]
    json.dump(
        {"num_scenes": len(part), "scenes": part},
        open(out_root / f"node{node_rank}_gpu{local}.json", "w"),
        ensure_ascii=False,
    )
print(f"lmdb_0 pending={len(pending)} total_shards={total} node={node_rank}")
PY

mkdir -p outputs/clip_tagger_dlc/logs
pidfile="outputs/clip_tagger_dlc/logs/pids_node${NODE_RANK}.txt"
: > "$pidfile"
local=0
while [ "$local" -lt "$NGPU" ]; do
  CUDA_VISIBLE_DEVICES=$local "$PY" scripts/run_clip_tagger.py \
    --model-path "$MODEL" \
    --source "outputs/clip_tagger_dlc/shards/node${NODE_RANK}_gpu${local}.json" \
    --output-dir "outputs/clip_tagger_dlc/node${NODE_RANK}_gpu${local}" \
    --batch-size "$BATCH_SIZE" \
    --decode-workers "$DECODE_WORKERS" \
    --limit 0 \
    > "outputs/clip_tagger_dlc/logs/node${NODE_RANK}_gpu${local}.log" 2>&1 &
  echo $! >> "$pidfile"
  local=$((local + 1))
done

fail=0
while read pid; do
  wait "$pid" || fail=1
done < "$pidfile"
exit "$fail"