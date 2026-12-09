#!/bin/bash
#SBATCH -J ink2-demo
#SBATCH -p gnrap
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c/work/logs/%x-%j.out
# Side-by-side code-prompt benchmark on 2S GNR (Kimi K3 demo setup): same GGUF (UD-Q2_K_XL),
# same prompt, greedy, thinking effort 0, every streamed text delta timestamped.
#   native     llama.cpp llama-server on all 256 cores (memory interleaved, --numa distribute)
#   native_ds  the same + llama.cpp's built-in DSpark speculator (official mtp.safetensors)
#   ink2       Inkling-2-Small in C (TP per SNC, int8 activations) behind the same llama-server
#              binary with LLAMA_REMOTE_BACKEND
#   ink2_ds    the same + the engine's DSpark (draft and verify inside the engine)
set -uo pipefail
export TMPDIR=/tmp
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY
ROOT=/data/nfs_home/egeorgan/kimi3_server/inkling-2-small-in-c
D=$ROOT/work/demo
LL=/data/nfs_home/egeorgan/kimi3_server/llama.cpp-inkling/build-gnr/bin
MODEL=/scratch/egeorgan/models/Inkling-2-Small-GGUF/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf
DRAFT=/scratch/egeorgan/models/Inkling-2-Small-GGUF/Inkling-2-Small-DSpark-BF16.gguf
PY=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin/python3
PROMPT=${PROMPT:-$D/prompt_echo.txt}; NTOK=${NTOK:-512}; PORT=18090; CTX=8192
STEPS=${STEPS:-native native_ds ink2 ink2_ds}
OUT=${OUT:-$D/stream-$SLURM_JOB_ID}; mkdir -p $OUT; cd $OUT
hostname; date; (cd $ROOT && git --no-pager log --oneline -1); (cd $LL/../.. && git --no-pager log --oneline -1)
cat /sys/kernel/mm/transparent_hugepage/enabled; sysctl kernel.numa_balancing
(cd $ROOT && make -j64 BUILD=build-gnr BIN=bin-gnr bin-gnr/ink2 2>&1 | grep -E " error" ) || true
EB=$ROOT/bin-gnr
if [[ ${ICX:-1} == 1 ]]; then
    # the engine on icx + Intel OpenMP (libiomp5)
    set +u; source /swtools/intel/2026.0/oneapi-vars.sh > /dev/null 2>&1; set -u
    (cd $ROOT && make -j64 CC=icx BUILD=build-icx BIN=bin-icx \
        CFLAGS="-O3 -march=native -qopenmp -ffp-contract=off -fno-fast-math -std=gnu11 -g" \
        LDLIBS="-qopenmp -lnuma -lm" bin-icx/ink2 2>&1 | grep -E "rror:" ) || true
    EB=$ROOT/bin-icx
    export KMP_BLOCKTIME=infinite
fi
echo "engine binary: $EB/ink2"
pkill -9 -f "bin-gnr/ink2 " 2>/dev/null; pkill -9 -f "build-gnr/bin/llama-server" 2>/dev/null; sleep 2
wait_health() { for i in $(seq 1 ${2:-1800}); do curl -s 127.0.0.1:$PORT/health | grep -q '"ok"' && return 0; kill -0 $1 2>/dev/null || return 1; sleep 1; done; return 1; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

native() {   # label extra-args...
    local lab=$1; shift
    echo "=== $lab: llama.cpp load"; date
    numactl --interleave=all $LL/llama-server -m $MODEL -lm dio -t 256 --numa distribute --host 127.0.0.1 --port $PORT \
        -c $CTX -np 1 --jinja --no-warmup --cache-ram 0 "$@" > server-$lab.log 2>&1 &
    local pid=$!
    if wait_health $pid 3000; then
        echo "$lab up"; date
        $PY $D/stream_client.py $PORT $PROMPT $lab.json $NTOK
        grep -iE "draft acceptance|accepted|n_draft" server-$lab.log | tail -3
    else
        echo "$lab server failed"; tail -20 server-$lab.log
    fi
    kill $pid; wait $pid 2>/dev/null; pkill -9 -f "build-gnr/bin/llama-server" 2>/dev/null; sleep 5
}

engine() {   # label engine-args...
    local lab=$1; shift
    echo "=== $lab engine load"; date
    SOCK=/tmp/ink2-demo-$SLURM_JOB_ID.sock
    OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores INK_EXPERT_Q8=1 INK_TRUNK_Q8=1 \
        $EB/ink2 $MODEL --serve $SOCK --serve-ctx $CTX "$@" > engine-$lab.log 2>&1 &
    EPID=$!
    for i in $(seq 1 900); do grep -q "serving on" engine-$lab.log && break; kill -0 $EPID || { echo engine died; tail -30 engine-$lab.log; return; }; sleep 2; done
    grep -E "tensors|load|serving|dspark" engine-$lab.log
    LLAMA_REMOTE_BACKEND=$SOCK $LL/llama-server -m $MODEL --host 127.0.0.1 --port $PORT -c $CTX -np 1 --jinja \
        --no-warmup --cache-ram 0 --ctx-checkpoints 0 -t 4 > server-$lab.log 2>&1 &
    SPID=$!
    if wait_health $SPID 120; then echo "$lab up"; date; $PY $D/stream_client.py $PORT $PROMPT $lab.json $NTOK
    else echo "$lab front end failed"; tail -30 server-$lab.log; fi
    kill $SPID; wait $SPID 2>/dev/null; sleep 2
    grep "client gone" engine-$lab.log | tail -1
    kill $EPID; wait $EPID 2>/dev/null; pkill -9 -f "bin-gnr/ink2 " 2>/dev/null; sleep 2
}

has native && native native
has native_ds && native native_ds -md $DRAFT --spec-type draft-dspark --spec-draft-n-max ${DSN:-3} -fa on
has ink2 && engine ink2
has ink2_ds && engine ink2_ds --dspark $DRAFT --dspark-n ${EDSN:-3}
echo "=== outputs identical?"
for a in native native_ds ink2 ink2_ds; do [[ -f $a.json ]] && $PY -c "import json,sys; e=json.load(open('$a.json'))['events']; open('$a.c','w').write(''.join(t for _,t in e))"; done
for p in "native native_ds" "native ink2" "native ink2_ds" "ink2 ink2_ds"; do set -- $p; [[ -f $1.c && -f $2.c ]] && { cmp -s $1.c $2.c && echo "$1 == $2" || echo "$1 != $2"; }; done
echo "=== generated code: compiles and echoes?"
for a in native native_ds ink2 ink2_ds; do
    [[ -f $a.c ]] || continue
    if ! gcc -Wall -o echo_$a $a.c 2> cc_$a.txt; then echo "$a: does not compile"; continue; fi
    ./echo_$a & P=$!; sleep 0.5
    r=$($PY -c "
import socket
s=socket.create_connection(('127.0.0.1',8080)); out=''
for msg in [b'hello', b'world '*1000]:
    s.sendall(msg); got=b''
    while len(got)<len(msg): got+=s.recv(65536)
    out+='ok ' if got==msg else 'BAD '
print(out)" 2>&1)
    echo "$a: compiles ($(grep -c warning cc_$a.txt || true) warnings), echo test: $r"; kill $P 2>/dev/null; wait $P 2>/dev/null; sleep 1
done
echo "=== render"
B="Inkling-2-Small, 384-expert MoE, 2-bit GGUF (unsloth UD-Q2_K_XL), same file on both  |  2x Xeon 6980P (GNR), 256 cores each  |  greedy"
[[ -f native_ds.json && -f ink2_ds.json ]] && $PY $D/render_gif.py native_ds.json ink2_ds.json native_ds_vs_ink2_ds.gif \
    --left-title "llama.cpp + DSpark speculative (CPU, 256 thr)" --right-title "Inkling-2-Small in C + DSpark (TP per SNC, int8, Intel OpenMP)" \
    --banner "$B" --idle-fps 1 2>&1 | tail -1
[[ -f native.json && -f ink2_ds.json ]] && $PY $D/render_gif.py native.json ink2_ds.json native_vs_ink2_ds.gif \
    --left-title "llama.cpp (CPU, 256 thr)" --right-title "Inkling-2-Small in C + DSpark (TP per SNC, int8, Intel OpenMP)" \
    --banner "$B" --idle-fps 1 2>&1 | tail -1
ls -la *.gif 2>/dev/null
echo "=== done"; date
