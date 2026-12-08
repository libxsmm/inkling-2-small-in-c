#!/bin/bash
#SBATCH -J ink2-sync
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
cd /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
mkdir -p bin-kb
gcc -O3 -march=native -fopenmp -Isrc benchmarks/bench_sync.c src/team.c -o bin-kb/bench_sync
for n in 42 85 128 256; do OMP_NUM_THREADS=$n OMP_PROC_BIND=close OMP_PLACES=cores bin-kb/bench_sync; done
for n in 128 256; do OMP_NUM_THREADS=$n OMP_PROC_BIND=spread OMP_PLACES=cores bin-kb/bench_sync; done
