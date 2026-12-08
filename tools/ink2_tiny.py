#!/usr/bin/env python3
"""Write a tiny Inkling-2 (arch "inkling2") GGUF with random weights and the real tensor graph.

Every tensor has the name, ggml shape and ggml type it has in unsloth's UD-Q2_K_XL (Q6_K/Q8_0
trunk, IQ2_XS/IQ3_XXS/IQ4_XS experts, Q5_K embedding, BF16 sink projection, F32 small tensors).
Quantized tensors are random but valid blocks: random code bytes, then every block scale
(d, and dmin for Q5_K) set so the dequantized tensor has the wanted RMS.

    ink2_tiny.py OUT.gguf [--tok SHARD1.gguf] [--vocab N] [--seed S]

--tok copies the tokenizer.* metadata of a real shard (so llama.cpp can load the model;
vocab = that tokenizer's size). Without it the vocabulary is --vocab tokens and only the C
engine and ink2_ref.py can read the file.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp-inkling", "gguf-py")))
import gguf  # noqa: E402
from gguf import GGMLQuantizationType as Q  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

ARCH = "inkling2"
# bytes per block, weights per block, byte offsets of the fp16 block scales
QINFO = {
    Q.Q8_0: (34, 32, (0,)),
    Q.Q5_K: (176, 256, (0, 2)),
    Q.Q6_K: (210, 256, (208,)),
    Q.IQ2_XS: (74, 256, (0,)),
    Q.IQ3_XXS: (98, 256, (0,)),
    Q.IQ4_XS: (136, 256, (0,)),
}

# tiny geometry; every quantized row length is a multiple of 256
CFG = dict(
    n_layer=12, n_embd=256, n_head=4, n_head_kv=2, head_dim=128, n_ff_exp=256, n_expert=16,
    n_expert_used=4, n_rel=16, rel_extent=12, n_swa=8, n_conv=4, attn_res_block=4,
    log_floor=4, log_alpha=0.1, qk_clip=22.627416610717773, rel_clip=8.0, situ_beta=4.0,
    situ_linear_beta=25.0, expert_weights_scale=8.0, softcap=30.0, eps=1e-6,
    swa_pattern=[True, True, True, True, True, False] * 2,
    # layers >= this use the layers-40..47 expert types (IQ3_XXS gate_up, IQ4_XS down)
    hi_expert_layer=10,
)


def quant_random(rng, rows, cols, qt, rms):
    """rows x cols weights of type qt as uint8 [rows, row_bytes], dequantized RMS ~ rms."""
    bb, bw, doffs = QINFO[qt]
    assert cols % bw == 0
    nb = rows * cols // bw
    blocks = rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)
    base = rng.uniform(0.5, 1.5, size=nb).astype(np.float32)
    for o in doffs:
        blocks[:, o:o + 2] = base.astype(np.float16).view(np.uint8).reshape(nb, 2)
    w = dequantize(blocks.reshape(rows, -1), qt)
    cur = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    s = rms / cur
    for o in doffs:
        d = blocks[:, o:o + 2].copy().view(np.float16).astype(np.float32).reshape(nb) * s
        blocks[:, o:o + 2] = d.astype(np.float16).view(np.uint8).reshape(nb, 2)
    return blocks.reshape(rows, -1)


class Tiny:
    def __init__(self, path, rng, vocab_unpadded, vocab_padded, as_f32=False):
        self.w = gguf.GGUFWriter(path, ARCH)
        self.rng = rng
        self.nv, self.nvp = vocab_unpadded, vocab_padded
        self.as_f32 = as_f32

    def f32(self, name, ggml_shape, arr):
        self.w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32).reshape(tuple(reversed(ggml_shape))))

    def q(self, name, ggml_shape, qt, rms):
        """ggml_shape = [in, out, (n_expert)]: rows of `in` weights."""
        rows = int(np.prod(ggml_shape[1:]))
        b = quant_random(self.rng, rows, ggml_shape[0], qt, rms)
        if self.as_f32:
            self.f32(name, ggml_shape, dequantize(b, qt))
            return
        b = b.reshape(tuple(reversed(ggml_shape[1:])) + (b.shape[-1],))
        self.w.add_tensor(name, b, raw_dtype=qt)

    def bf16(self, name, ggml_shape, arr):
        a = np.ascontiguousarray(arr, dtype=np.float32).reshape(tuple(reversed(ggml_shape)))
        u = a.view(np.uint32)
        r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
        if self.as_f32:
            self.f32(name, ggml_shape, (r.astype(np.uint32) << 16).view(np.float32))
            return
        self.w.add_tensor(name, r.view(np.uint8).reshape(a.shape[:-1] + (a.shape[-1] * 2,)), raw_dtype=Q.BF16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tok", help="real shard 1 to copy the tokenizer from")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--f32", action="store_true", help="store every weight as F32 (same values)")
    ap.add_argument("--embd", type=int, default=CFG["n_embd"], help="embedding length (multiple of 256)")
    a = ap.parse_args()
    c = dict(CFG, n_embd=a.embd)
    rng = np.random.default_rng(a.seed)

    tok_fields = []
    if a.tok:
        r = gguf.GGUFReader(a.tok)
        for f in r.fields.values():
            if f.name.startswith("tokenizer."):
                vt = f.types[0]
                sub = f.types[1] if vt == gguf.GGUFValueType.ARRAY else None
                tok_fields.append((f.name, f.contents(), vt, sub))
        nv = len(r.fields["tokenizer.ggml.tokens"].data)
    else:
        nv = a.vocab
    nvp = (nv + 63) // 64 * 64

    t = Tiny(a.out, rng, nv, nvp, a.f32)
    w = t.w
    L, E, H, KV, D = c["n_layer"], c["n_embd"], c["n_head"], c["n_head_kv"], c["head_dim"]
    F, NE, R, NC = c["n_ff_exp"], c["n_expert"], c["n_rel"], c["n_conv"]
    w.add_string("general.name", "Inkling-2-Tiny")
    p = ARCH
    w.add_uint32(f"{p}.block_count", L)
    w.add_uint32(f"{p}.context_length", 4096)
    w.add_uint32(f"{p}.embedding_length", E)
    w.add_uint32(f"{p}.feed_forward_length", F)
    w.add_uint32(f"{p}.attention.head_count", H)
    w.add_uint32(f"{p}.attention.head_count_kv", KV)
    w.add_float32(f"{p}.attention.layer_norm_rms_epsilon", c["eps"])
    w.add_uint32(f"{p}.expert_count", NE)
    w.add_uint32(f"{p}.expert_used_count", c["n_expert_used"])
    w.add_uint32(f"{p}.attention.key_length", D)
    w.add_uint32(f"{p}.attention.value_length", D)
    w.add_uint32(f"{p}.vocab_size", nvp)
    w.add_uint32(f"{p}.vocab_size_unpadded", nv)
    w.add_uint32(f"{p}.expert_feed_forward_length", F)
    w.add_float32(f"{p}.expert_weights_scale", c["expert_weights_scale"])
    w.add_float32(f"{p}.final_logit_softcapping", c["softcap"])
    w.add_uint32(f"{p}.attention.sliding_window", c["n_swa"])
    w.add_array(f"{p}.attention.sliding_window_pattern", c["swa_pattern"])
    w.add_uint32(f"{p}.attention.relative_length", R)
    w.add_uint32(f"{p}.attention.relative_extent", c["rel_extent"])
    w.add_float32(f"{p}.attention.qk_clip", c["qk_clip"])
    w.add_float32(f"{p}.attention.relative_clip", c["rel_clip"])
    w.add_uint32(f"{p}.attention.log_scale_floor", c["log_floor"])
    w.add_float32(f"{p}.attention.log_scale_alpha", c["log_alpha"])
    w.add_uint32(f"{p}.attn_res.block_size", c["attn_res_block"])
    w.add_uint32(f"{p}.shortconv.l_cache", NC)
    w.add_float32(f"{p}.activation.situ_beta", c["situ_beta"])
    w.add_float32(f"{p}.activation.situ_linear_beta", c["situ_linear_beta"])
    for name, val, vt, sub in tok_fields:
        w.add_key_value(name, val, vt, sub)

    s_in = 1.0 / math.sqrt(E)
    norm = lambda n: 1.0 + 0.1 * rng.standard_normal(n)  # noqa: E731

    t.q("token_embd.weight", [E, nvp], Q.Q5_K, 1.0)
    t.f32("token_embd_norm.weight", [E], norm(E))
    t.q("output.weight", [E, nvp], Q.Q6_K, 2.0 * s_in)
    t.f32("output_norm.weight", [E], norm(E))
    t.f32("output_res_query.weight", [E], rng.standard_normal(E) * 0.5)
    for il in range(L):
        swa = c["swa_pattern"][il]
        b = f"blk.{il}."
        tq = Q.Q6_K if swa else Q.Q8_0
        ext = c["n_swa"] if swa else c["rel_extent"]
        # large Q/K/R so the L2 clips are active for some heads
        t.q(b + "attn_q.weight", [E, H * D], tq, 2.5 * s_in)
        t.q(b + "attn_k.weight", [E, KV * D], Q.Q8_0, 2.5 * s_in)
        t.q(b + "attn_v.weight", [E, KV * D], Q.Q8_0, s_in)
        t.q(b + "attn_gate.weight", [E, H * D], tq, s_in)
        t.q(b + "attn_output.weight", [H * D, E], tq, 1.0 / math.sqrt(H * D))
        t.f32(b + "attn_q_clip.weight", [D, H], 1.0 + 0.2 * rng.standard_normal((H, D)))
        t.bf16(b + "attn_sink_proj.weight", [E, H], rng.standard_normal((H, E)) * s_in)
        t.q(b + "attn_rel.weight", [E, R * H], Q.Q8_0, 1.5 * s_in)
        t.f32(b + "attn_rel_bias.weight", [R, ext], rng.standard_normal((ext, R)) * 0.5)
        t.f32(b + "attn_rel_clip.weight", [R, H], 1.0 + 0.2 * rng.standard_normal((H, R)))
        t.f32(b + "attn_k_conv.weight", [NC, KV * D], rng.standard_normal((KV * D, NC)) * 0.5)
        t.f32(b + "attn_v_conv.weight", [NC, KV * D], rng.standard_normal((KV * D, NC)) * 0.5)
        t.f32(b + "attn_post_conv.weight", [NC, E], rng.standard_normal((E, NC)) * 0.5)
        t.f32(b + "ffn_post_conv.weight", [NC, E], rng.standard_normal((E, NC)) * 0.5)
        if swa:
            t.f32(b + "attn_norm.weight", [E], norm(E))
        else:
            t.f32(b + "attn_q_inp_norm.weight", [E], norm(E))
            t.f32(b + "attn_k_inp_norm.weight", [E], norm(E))
            t.f32(b + "attn_v_inp_norm.weight", [E], norm(E))
            t.f32(b + "attn_k_conv_proj.weight", [E, NC * KV], rng.standard_normal((NC * KV, E)) * 0.5 * s_in)
            t.f32(b + "attn_v_conv_proj.weight", [E, NC * KV], rng.standard_normal((NC * KV, E)) * 0.5 * s_in)
        if il > 0:
            nq = 1 if swa else 3
            t.f32(b + "attn_res_query.weight", [E] if nq == 1 else [E, nq], rng.standard_normal((nq, E)) * 0.5)
        t.f32(b + "ffn_res_query.weight", [E], rng.standard_normal(E) * 0.5)
        t.f32(b + "ffn_norm.weight", [E], norm(E))
        t.f32(b + "ffn_gate_inp.weight", [E, NE], rng.standard_normal((NE, E)) * s_in)
        t.f32(b + "exp_probs_b.bias", [NE], rng.standard_normal(NE) * 0.3)
        hi = il >= c["hi_expert_layer"]
        t.q(b + "ffn_gate_up_exps.weight", [E, 2 * F, NE], Q.IQ3_XXS if hi else Q.IQ2_XS, 2.0 * s_in)
        t.q(b + "ffn_down_exps.weight", [F, E, NE], Q.IQ4_XS if hi else Q.IQ3_XXS, 1.0 / math.sqrt(F))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {a.out}: vocab {nv} (padded {nvp}), {L} layers")


if __name__ == "__main__":
    main()
