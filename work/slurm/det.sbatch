#!/bin/bash
#SBATCH -J ink2-det
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Run-to-run determinism of the real model: the same config twice, plus thread/group variants.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
cd "$ROOT"
OUT=$ROOT/work/runs/det-$SLURM_JOB_ID
mkdir -p "$OUT"
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ink2 2>&1 | grep -E " error" || true
IDS=${IDS:-371,151451,149879,151194,149884}
REF=$ROOT/work/runs/cmp-423043/ref
run() {   # label threads env...
    local lab=$1 nt=$2; shift 2
    env OMP_NUM_THREADS=$nt OMP_PROC_BIND=close OMP_PLACES=cores "$@" \
        bin-gnr/ink2 "$MODEL" --ids "$IDS" --gen ${GEN:-2} --logits "$OUT/$lab" > "$OUT/$lab.txt" 2>&1
    echo "$lab: $(python3 tools/cmp_logits.py "$REF.f32" "$OUT/$lab.f32" | head -1)"
}
IFS='|' read -ra VS <<< "${VARIANTS:-a 256|b 256|c 256 INK_ATT_CHUNK=0|x 256 INK_EXPERT_Q8=0 INK_TRUNK_Q8=0|y 256 INK_EXPERT_Q8=0 INK_TRUNK_Q8=0}"
for v in "${VS[@]}"; do
    set -- $v
    lab=$1 nt=$2; shift 2
    run "$lab" "$nt" INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 "$@"
done
cmp "$OUT/a.f32" "$OUT/b.f32" && echo "a == b (run to run)"
cmp "$OUT/a.f32" "$OUT/c.f32" && echo "a == c (chunk 32 vs unsplit, 5 positions)"
cmp "$OUT/x.f32" "$OUT/y.f32" && echo "x == y (exact, run to run)"
cmp "$OUT/p.f32" "$OUT/q.f32" && echo "p == q (INK_PROF, run to run)"
cmp "$OUT/a.f32" "$OUT/p.f32" && echo "a == p (INK_PROF on/off)"
for s in 1 10 100 500; do cmp "$OUT/a.f32.$s" "$OUT/b.f32.$s" >/dev/null 2>&1 && echo "step $s: a == b" || echo "step $s: a != b"; done
