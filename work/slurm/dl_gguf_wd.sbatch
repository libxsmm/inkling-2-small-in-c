#!/bin/bash
#SBATCH -J ink2-gguf-dl
#SBATCH -p emr
#SBATCH -N 1
#SBATCH -c 16
#SBATCH -t 24:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Download one unsloth/Inkling-2-Small-GGUF quant to /scratch. Resumable; a watchdog restarts
# `hf download` when it has written nothing for 15 minutes (xet transfers can hang).
set -uo pipefail
QUANT=${QUANT:-UD-Q2_K_XL}
DEST=${DEST:-/scratch/egeorgan/models/Inkling-2-Small-GGUF}
mkdir -p "$DEST"
export HF_XET_HIGH_PERFORMANCE=1
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
hostname; date
wbytes() { awk '/^wchar/ {print $2}' "/proc/$1/io" 2>/dev/null || echo 0; }
for attempt in $(seq 1 20); do
  echo "== attempt $attempt $(date +%T)"
  hf download unsloth/Inkling-2-Small-GGUF --include "${QUANT}/*" --local-dir "$DEST" --max-workers 8 &
  pid=$!
  last=$(wbytes $pid); idle=0
  while kill -0 $pid 2>/dev/null; do
    sleep 300
    now=$(wbytes $pid)
    if [[ "$now" == "$last" ]]; then idle=$((idle + 1)); else idle=0; last=$now; fi
    if (( idle >= 3 )); then echo "no progress for 15 min at $now bytes, restarting"; kill $pid; sleep 10; kill -9 $pid 2>/dev/null; break; fi
  done
  wait $pid && { echo "download complete"; break; }
done
date; du -sh "$DEST/$QUANT"; ls -l "$DEST/$QUANT"
n=$(ls "$DEST/$QUANT"/*.gguf | wc -l); want=$(ls "$DEST/$QUANT"/*.gguf | head -1 | sed 's/.*-of-0*\([0-9]*\)\.gguf/\1/')
[[ "$n" == "$want" ]] || { echo "only $n of $want shards present"; exit 1; }
