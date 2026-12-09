#!/bin/bash
#SBATCH -J ink2-perf
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Decode speed of the engine on GNR, NUMA-group layout (one thread group per SNC domain,
# each owning node-bound row slices of every matrix). Same prompt as the llama.cpp ref.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
cd "$ROOT"
OUT=$ROOT/work/runs/perf-$SLURM_JOB_ID
mkdir -p "$OUT"
hostname; cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ink2 2>&1 | grep -E " error|warning: [^‘]" || true
IDS=${IDS:-371,151451,149879,151194,149884}
GEN=${GEN:-64}
REF=$ROOT/work/runs/cmp-423043/ref
run() {   # label threads env...
    local lab=$1 nt=$2; shift 2
    echo "== $lab ($nt threads) $*"
    env OMP_NUM_THREADS=$nt OMP_PROC_BIND=close OMP_PLACES=cores INK_PROF=1 "$@" \
        bin-gnr/ink2 "$MODEL" --ids "$IDS" --gen $GEN --logits "$OUT/$lab" > "$OUT/$lab.txt" 2>&1
    grep -E "groups|tensors|load|greedy|decode|^  |^profile" "$OUT/$lab.txt"
    python3 tools/cmp_logits.py "$REF.f32" "$OUT/$lab.f32" | head -1
}
for cfg in ${CONFIGS:-node_q8 node_exact socket_q8 node_flat_q8}; do
    case $cfg in
        node_q8)      run $cfg 256 INK_EXPERT_Q8=1 ;;
        cold_q8)      run $cfg 256 INK_EXPERT_Q8=1 INK_DROP_CACHE=1 ;;
        node_exact)   run $cfg 256 ;;
        socket_q8)    run $cfg 128 INK_EXPERT_Q8=1 ;;
        node_syncoff) run $cfg 256 INK_EXPERT_Q8=1 INK_SYNC_OFF=1 ;;
        node_tq8)     run $cfg 256 INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 ;;
        node_tq8_c0)  run $cfg 256 INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 INK_ATT_CHUNK=0 ;;
        node_tq8_c16) run $cfg 256 INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 INK_ATT_CHUNK=16 ;;
        node_tq8_c64) run $cfg 256 INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 INK_ATT_CHUNK=64 ;;
        node_flat_q8) run $cfg 256 INK_EXPERT_Q8=1 INK_GROUPS=1 ;;
        snc_q8)       run $cfg 42 INK_EXPERT_Q8=1 ;;
    esac
done
