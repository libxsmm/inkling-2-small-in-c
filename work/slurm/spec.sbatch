#!/bin/bash
#SBATCH -J ink2-spec
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Speculative greedy decode with the DSpark draft against plain greedy decode: the token
# streams must be identical; acceptance and ms/token per draft length.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
DRAFT=/scratch/egeorgan/models/Inkling-2-Small-GGUF/Inkling-2-Small-DSpark-BF16.gguf
cd "$ROOT"
OUT=$ROOT/work/runs/spec-$SLURM_JOB_ID
mkdir -p "$OUT"
B=bin-gnr
if [[ -n "${ICX:-}" ]]; then
    # icx + Intel OpenMP (libiomp5); the same strict fp model as the gcc build
    set +u
    source /swtools/intel/2026.0/oneapi-vars.sh > /dev/null 2>&1 || source /swtools/intel/setvars.sh > /dev/null 2>&1
    set -u
    B=bin-icx
    make -j64 CC=icx BUILD=build-icx BIN=bin-icx \
        CFLAGS="-O3 -march=native -qopenmp -ffp-contract=off -fno-fast-math -std=gnu11 -g" \
        LDLIBS="-qopenmp -lnuma -lm" bin-icx/ink2 2>&1 | grep -E " error|rror:" || true
    export KMP_BLOCKTIME=${KMP_BLOCKTIME:-infinite}
else
    make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ink2 2>&1 | grep -E " error" || true
fi
IDS=$(cat ${IDSF:-work/demo/prompt_echo.ids})
GEN=${GEN:-200}
run() {   # label env...
    local lab=$1; shift
    env OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 "$@" \
        $B/ink2 "$MODEL" --ids "$IDS" --gen $GEN ${ARGS:-} > "$OUT/$lab.txt" 2>&1
    echo "== $lab $*"
    grep -E "dspark:|prompt|decode|error|failed" "$OUT/$lab.txt"
    grep "^greedy:" "$OUT/$lab.txt" | head -c 300; echo
}
run plain
for n in ${NS:-3 2 4}; do
    ARGS="--dspark $DRAFT --dspark-n $n" run ds$n
    if cmp -s <(grep "^greedy:" "$OUT/plain.txt") <(grep "^greedy:" "$OUT/ds$n.txt"); then
        echo "ds$n: tokens identical to plain greedy"
    else
        echo "ds$n: TOKENS DIFFER from plain greedy"
    fi
done
# INK_DS_BF16=1: the bf16 / fp32-activation draft as a precision reference
if [[ -n "${BF16:-}" ]]; then
    ARGS="--dspark $DRAFT --dspark-n 3" run ds3_bf16 INK_DS_BF16=1
fi
