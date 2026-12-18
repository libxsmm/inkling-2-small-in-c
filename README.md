# inkling-2-small-in-c

Inkling-2-Small inference in C for x86-64 CPUs, for the 2-bit dynamic quantization
[unsloth/Inkling-2-Small-GGUF](https://huggingface.co/unsloth/Inkling-2-Small-GGUF) `UD-Q2_K_XL`.
It reads the GGUF directly: no BLAS, no framework, no GPU.

* Model (`inkling2` GGUF architecture): 48 layers, E 4608, 48 query / 8 KV heads x 128, sliding
  window 1024, 384 routed experts (top 8, F 2304); 205 GB in UD-Q2_K_XL (IQ2_XS / IQ3_XXS experts,
  IQ3_XXS / IQ4_XS down projections, Q8_0 / Q6_K trunk).
* Decode: one process, tensor parallel over the NUMA nodes (one thread group per SNC domain), int8
  VNNI kernels, single-token and multi-token (T <= 8) sweeps.
* DSpark speculative decoding (`--dspark`, the draft model in C), serve mode for a llama.cpp front
  end (`--serve`).
* An exact fp32 path matching a float64 numpy spec (`tools/ink2_ref.py`), itself validated against
  llama.cpp.

## Results (2-socket Xeon 6 "Granite Rapids", 2 x 128 cores, SNC3, 6 NUMA nodes)

Greedy decode of the demo prompt (`work/demo/prompt_echo.ids`), 200 tokens, 256 threads,
`INK_EXPERT_Q8=1 INK_TRUNK_Q8=1`:

| Build | Plain decode | DSpark, 3 drafts |
|---|---|---|
| icx + Intel OpenMP | 12.73 ms/token (78.6 tok/s) | 7.98 ms/token (125.4 tok/s) |
| gcc + GNU OpenMP | 13.50 ms/token (74.1 tok/s) | 8.47 ms/token (118.1 tok/s) |

DSpark output is token-identical to plain greedy decoding (`work/slurm/spec.sbatch` checks it).

## Build

```sh
make -j BUILD=build-gnr BIN=bin-gnr          # bin-gnr/ink2, -march=native: build on the CPU you run on
make -j BUILD=build-gnr BIN=bin-gnr test     # kernel tests + tiny-model tests (no real weights needed)
# icx + Intel OpenMP (fastest on GNR):
make -j CC=icx BUILD=build-icx BIN=bin-icx \
    CFLAGS="-O3 -march=native -qopenmp -ffp-contract=off -fno-fast-math -std=gnu11" \
    LDLIBS="-qopenmp -lnuma -lm" bin-icx/ink2
```

AVX-512 with VNNI is needed for the int8 kernels (an fp32 AVX-512 path and a portable scalar path
exist). `-ffp-contract=off` keeps the bit-exactness gates.

## Get the model

```sh
hf download unsloth/Inkling-2-Small-GGUF --include "UD-Q2_K_XL/*" --local-dir MODELS
```

The DSpark draft is converted from the model's `mtp.safetensors` (plus the first and last shard
for the shared embedding norm and lm head) with llama.cpp's `convert_hf_to_gguf.py`; see
`work/slurm/dl_dspark.sbatch` and `work/slurm/dspark_convert.sbatch`.

## Run

```sh
export OMP_NUM_THREADS=256 OMP_PROC_BIND=close OMP_PLACES=cores INK_EXPERT_Q8=1 INK_TRUNK_Q8=1
bin-gnr/ink2 MODELS/UD-Q2_K_XL/Inkling-2-Small-UD-Q2_K_XL-00001-of-00006.gguf --ids 1,2,3,... --gen 200
bin-gnr/ink2 MODEL.gguf --ids ... --gen 200 --dspark Inkling-2-Small-DSpark-BF16.gguf --dspark-n 3
bin-gnr/ink2 MODEL.gguf --serve SOCKET --serve-ctx 16384 [--dspark DRAFT.gguf]
# icx build: also KMP_BLOCKTIME=infinite
```

`--ids` takes token ids (for example from llama.cpp's `llama-tokenize`); `--all OUT` / `--logits OUT`
write fp32 logits of every / the last position. `--serve` speaks the llama.cpp remote-backend
protocol (v2) used by the kimi-k3-in-c llama.cpp front end; `work/demo/` has the four-way serve demo.

## Best known methods

* **One thread per physical core, close binding, SNC on.** The engine forms one thread group per NUMA
  node of the bound threads; every group keeps node-local copies of activations, KV and conv state,
  and the weights are row-sliced so each group streams only its own node's memory. Hyper-threads do
  not help.
* **Int8 activations.** `INK_EXPERT_Q8=1 INK_TRUNK_Q8=1` (off by default: the default is the exact
  fp32 path that matches the spec bit for bit across thread and group counts).
* **icx + Intel OpenMP** with `KMP_BLOCKTIME=infinite` is about 6% faster than gcc + libgomp on GNR.
* **Weights in memory.** Load copies the GGUF into node-bound pages; keep the model on a local disk
  or in page cache (`INK_DROP_CACHE=1` evicts the shards first, for cold-load measurements).
* Useful switches:

| Variable | Default | Meaning |
|---|---|---|
| `INK_EXPERT_Q8`, `INK_TRUNK_Q8` | 0 | int8 activations into the routed experts / the trunk projections and lm head |
| `INK_WO_Q8` | 1 | attention output quantized by its merger and exchanged as int8 into wo |
| `INK_PF`, `INK_PF_IQ` | 1024 | weight prefetch distance (bytes) of the dense / i-quant kernels |
| `INK_ATT_CHUNK` | 32 | keys per attention task |
| `INK_PREFILL_T` | 8 | prompt tokens per sweep (bit-identical for any value) |
| `INK_GROUPS` | 0 | 0: one group per NUMA node, 1: flat, k >= 2: k equal groups (tests) |
| `INK_PROF` | 0 | per-phase wall / work / wait and GB/s |

* **Checking accuracy.** `--all OUT` against `tools/ink2_ref.py`, compared with `tools/cmp_logits.py`.
* **Kernel roofs.** `benchmarks/roofs.sh`, `benchmarks/kbench.c` (`work/slurm/roofs.sbatch`).

## Layout

| Path | Contents |
|---|---|
| `src/gq.c`, `src/gq.h` | GEMV kernels of every type (fp32 exact, int8 VNNI) |
| `src/forward.c` | decode state and the forward sweep, tensor parallel over the groups |
| `src/load.c` | GGUF loader, groups, node-bound slices |
| `src/dspark.c`, `src/serve.c` | DSpark drafter, serve mode |
| `tools/` | float64 spec, tiny-model generators, logit comparison |
| `work/` | the cluster scripts, runs and demo used during development (Slurm, GNR) |

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE) (`third_party/ggml_iq_grids.h`: ggml
codebooks, MIT).
