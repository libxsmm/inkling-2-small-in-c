#!/bin/bash
#SBATCH -J ink2-cmp
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Real model: llama.cpp reference logits + greedy tokens, then the engine on the same ids.
# Single process over the node with interleaved memory: correctness, not the BKM layout.
set -euo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-inkling/build-gnr/bin
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
OUT=$ROOT/work/runs/cmp-$SLURM_JOB_ID
mkdir -p "$OUT"
cd "$ROOT"
hostname; lscpu | grep -E "Model name|NUMA node\(s\)"; cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ink2 2>&1 | grep -E "error|warning" || true
PROMPT=${PROMPT:-The capital of France is}
GEN=${GEN:-16}
echo "== llama.cpp reference"
/usr/bin/time -v numactl --interleave=all $LL/ink2_logits "$MODEL" "$OUT/ref" --prompt "$PROMPT" --gen $GEN --threads 128 2>"$OUT/ref.err" | tee "$OUT/ref.txt"
grep -E "Maximum resident|Elapsed" "$OUT/ref.err" || true
IDS=$(paste -sd, "$OUT/ref.ids")
echo "== engine (exact fp32 activations), ids $IDS"
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores INK_PROF=1 numactl --interleave=all \
    bin-gnr/ink2 "$MODEL" --ids "$IDS" --gen $GEN --logits "$OUT/eng" | tee "$OUT/eng.txt"
python3 tools/cmp_logits.py "$OUT/ref.f32" "$OUT/eng.f32" | tail -2
for s in 1 2 3 4 5 6 7; do [[ -f $OUT/ref.f32.$s && -f $OUT/eng.f32.$s ]] && python3 tools/cmp_logits.py "$OUT/ref.f32.$s" "$OUT/eng.f32.$s" | head -1; done
echo "== engine, INK_EXPERT_Q8=1"
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores INK_PROF=1 INK_EXPERT_Q8=1 numactl --interleave=all \
    bin-gnr/ink2 "$MODEL" --ids "$IDS" --gen $GEN --logits "$OUT/engq8" | tee "$OUT/engq8.txt"
python3 tools/cmp_logits.py "$OUT/ref.f32" "$OUT/engq8.f32" | tail -2
