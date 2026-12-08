#!/bin/bash
#SBATCH -J ink2-pfsweep
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Prefetch-distance sweep on the real model (BKM step 4): INK_PF (dense rows: Q6_K, Q8_0,
# F32) x INK_PF_IQ (expert rows: IQ2_XS, IQ3_XXS, IQ4_XS), node layout, int8 experts.
set -uo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
cd "$ROOT"
make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ink2 2>&1 | grep -E " error" || true
IDS=371,151451,149879,151194,149884
for pf in ${PFS:-0 256 512 1024 2048}; do
  for pfiq in ${PFIQS:-0 1024 2048 4096 8192}; do
    r=$(OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores INK_EXPERT_Q8=1 INK_PF=$pf INK_PF_IQ=$pfiq \
        bin-gnr/ink2 "$MODEL" --ids $IDS --gen 64 | grep "^decode")
    echo "PF=$pf PF_IQ=$pfiq $r"
  done
done
