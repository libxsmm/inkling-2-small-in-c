#!/bin/bash
#SBATCH -J ink2-llbench
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# llama.cpp baseline on the same node and model: llama-bench tg (decode) and pp.
set -uo pipefail
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-inkling/build-gnr/bin
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
hostname; sysctl kernel.numa_balancing
echo "== interleave all, numa distribute, threads 128/256"
numactl --interleave=all $LL/llama-bench -m "$MODEL" -t 128,256 -p 0 -n 32 -r 3 --numa distribute -lm dio 2>&1 | tail -6
echo "== socket 0 only (membind 0-2), 128 threads"
numactl -N 0,1,2 -m 0,1,2 $LL/llama-bench -m "$MODEL" -t 128 -p 0 -n 32 -r 3 -lm dio 2>&1 | tail -4
echo "== pp512 interleave, 256 threads"
numactl --interleave=all $LL/llama-bench -m "$MODEL" -t 256 -p 512 -n 0 -r 1 --numa distribute -lm dio 2>&1 | tail -4
