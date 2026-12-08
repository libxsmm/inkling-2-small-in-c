#!/bin/bash
#SBATCH -J ink2-roofs
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
cd /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
hostname; cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
benchmarks/roofs.sh 8
