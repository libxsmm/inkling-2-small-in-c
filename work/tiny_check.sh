#!/bin/bash
# Tiny-model architecture check: llama.cpp (reference) vs tools/ink2_ref.py (numpy spec).
#   srun -p gnrap -n1 -c 32 work/tiny_check.sh
set -euo pipefail
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-inkling/build-gnr/bin
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
cd "$ROOT/work/tiny"
IDS=${IDS:-9906,11,1495,382,261,1746,328,2420,13,7535,15,220,16,17,18,19,1001,2002,3003,4004,5005,6006}
$LL/ink2_logits ${M:-tiny_tok}.gguf ll --ids "$IDS" --gen 4 --threads 16 --all \
    --dump attn_out-,ffn_out-,l_out-,result_norm 2>ll.err | tail -4
python3 "$ROOT/tools/ink2_ref.py" ${M:-tiny_tok}.gguf ref --ids "$IDS" --dump
NV=200058
python3 "$ROOT/tools/cmp_logits.py" ll.all.f32 ref.all.f32 --vocab $NV | tail -25 || true
python3 "$ROOT/tools/cmp_dumps.py" ll ref 256 12
exit 0
for t in x; do
    [[ -f ll.t.$t.f32 ]] || { echo "no ll dump $t"; continue; }
    echo "== $t"; python3 "$ROOT/tools/cmp_logits.py" ll.t.$t.f32 ref.t.$t.f32 --vocab 256 --no-kl | tail -1
    python3 "$ROOT/tools/cmp_logits.py" ll.t.$t.f32 ref.t.$t.f32 --vocab 256 --no-kl | sort -k4 -n | head -1
done
