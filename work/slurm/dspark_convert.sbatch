#!/bin/bash
#SBATCH -J ink2-dspark-conv
#SBATCH -p emr
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 02:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Inkling-2-Small DSpark drafter (mtp.safetensors) -> GGUF with llama.cpp's converter
# (--dspark reads the target's lm head and embedding norm from the same directory).
set -euo pipefail
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-inkling
HF=/scratch/egeorgan/models/Inkling-2-Small-hf
OUT=${OUT:-/scratch/egeorgan/models/Inkling-2-Small-GGUF/Inkling-2-Small-DSpark-BF16.gguf}
VENV=/scratch/egeorgan/venv-llconvert
if [[ ! -x $VENV/bin/python ]]; then
    /usr/bin/python3 -m venv $VENV
    $VENV/bin/pip install -q --upgrade pip
    $VENV/bin/pip install -q -r $LL/requirements/requirements-convert_hf_to_gguf.txt
fi
$VENV/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__)"
# only shards 1 and 24 are local (the draft needs the target's embed_norm and unembed):
# stage symlinks and an index trimmed to them, since the converter checks index vs shards
STAGE=/scratch/egeorgan/models/Inkling-2-Small-hf-dspark-stage
rm -rf "$STAGE"; mkdir -p "$STAGE"
for f in "$HF"/*; do [[ $(basename "$f") == model.safetensors.index.json ]] || ln -s "$f" "$STAGE/"; done
$VENV/bin/python - "$HF" "$STAGE" <<'PY'
import json, os, sys
src, dst = sys.argv[1], sys.argv[2]
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
have = {f for f in os.listdir(src) if f.startswith("model-") and f.endswith(".safetensors")}
idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if v in have}
json.dump(idx, open(os.path.join(dst, "model.safetensors.index.json"), "w"))
print("kept", len(idx["weight_map"]), "tensors from", sorted(have))
PY
cd $LL
$VENV/bin/python convert_hf_to_gguf.py "$STAGE" --dspark --outtype bf16 --outfile "$OUT"
ls -la "$OUT"
$VENV/bin/python -c "
import sys; sys.path.insert(0, '$LL/gguf-py'); import gguf
r = gguf.GGUFReader('$OUT')
for f in r.fields.values():
    if not f.name.startswith('tokenizer.'):
        v = f.contents()
        print(f.name, '=', v if not isinstance(v, list) or len(v) < 20 else f'<{len(v)}>')
for t in r.tensors: print(t.name, t.tensor_type.name, list(t.shape))
"
