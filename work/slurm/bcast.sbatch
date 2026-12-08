#!/bin/bash
#SBATCH -J ink2-bcast
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 00:20:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
cd /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
mkdir -p bin-kb
gcc -O3 -march=native -fopenmp -Isrc benchmarks/bench_bcast.c src/team.c -o bin-kb/bench_bcast -lnuma -lm
for n in 42 128 256; do OMP_NUM_THREADS=$n OMP_PROC_BIND=close OMP_PLACES=cores bin-kb/bench_bcast 2000; done
