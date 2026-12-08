#!/bin/bash
#SBATCH -J ink2-dspark-dl
#SBATCH -p emr
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 06:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Official Inkling-2-Small DSpark drafter (mtp.safetensors) plus what llama.cpp's --dspark
# converter reads from the target: config/tokenizer, shard 1 (embed_norm), shard 24 (unembed).
set -uo pipefail
DEST=${DEST:-/scratch/egeorgan/models/Inkling-2-Small-hf}
mkdir -p "$DEST"
export HF_XET_HIGH_PERFORMANCE=1
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
hostname; date
for attempt in 1 2 3 4 5; do
  hf download thinkingmachines/Inkling-2-Small --local-dir "$DEST" --max-workers 8 \
     --include "mtp.safetensors" "model-00001-of-00024.safetensors" "model-00024-of-00024.safetensors" \
               "*.json" "tiktoken/*" "chat_template.jinja" && break
  echo "retry $attempt"; sleep 30
done
date; ls -la "$DEST"
