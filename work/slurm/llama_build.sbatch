#!/bin/bash
#SBATCH -J ink2-llama-build
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH -c 64
#SBATCH -t 01:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# CPU build of ggml-org/llama.cpp master (inkling2 arch, PR #32217+) on the GNR node, plus
# tools/llref/ink2_logits. Native ISA (AVX-512, VNNI, BF16, AMX) of the node it runs on.
set -euo pipefail
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
SRC=${SRC:-/data/nfs_home/egeorgan/kimi3_server/llama.cpp-inkling}
B=${B:-build-gnr}
cd "$SRC"
git log --oneline -1
cmake -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
      -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++
cmake --build "$B" -j 64 --target llama llama-server llama-cli llama-bench llama-perplexity llama-tokenize
g++ -O2 -std=c++17 -I include -I ggml/include "$ROOT/tools/llref/ink2_logits.cpp" -o "$B/bin/ink2_logits" \
    -L "$B/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$SRC/$B/bin"
ls -la "$B/bin" | head -40
