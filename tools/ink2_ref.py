#!/usr/bin/env python3
"""Float64 numpy reference forward of an inkling2 GGUF (the executable spec of the C engine).

    ink2_ref.py MODEL.gguf --ids 1,2,3 OUT [--dump]

Writes OUT.all.f32: logits [n_tokens][n_vocab_unpadded] (float32) of every position, and
with --dump the intermediates OUT.t.<name>.f32 under llama.cpp's graph names
(attn_out-<il>, ffn_out-<il>, l_out-<il>, result_norm), [n_tokens][n_embd] each.

Mirrors llama.cpp src/models/inkling2.cpp (ggml-org master): block attention residuals
over depth, short causal convolutions on K, V, the attention output and the MoE output,
L2-clipped Q/K and relative-position queries, per-query attention sinks, sliding-window
layers, log-scaled positions on the full-attention layers, sigmoid-routed MoE with SiTU.
Only for small models: every weight is dequantized to float64.
"""
import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("GGUF_PY", os.path.join(os.path.dirname(__file__), "..", "..", "llama.cpp-inkling", "gguf-py")))
import gguf  # noqa: E402
from gguf.quants import dequantize  # noqa: E402


class Model:
    def __init__(self, path):
        r = gguf.GGUFReader(path)
        self.kv = {f.name: f.contents() for f in r.fields.values()
                   if not f.name.startswith("tokenizer.")}
        self.t = {t.name: t for t in r.tensors}
        a = "inkling2."
        g = lambda k: self.kv[a + k]  # noqa: E731
        self.L = g("block_count")
        self.E = g("embedding_length")
        self.H = g("attention.head_count")
        self.KV = g("attention.head_count_kv")
        self.D = g("attention.key_length")
        self.NE = g("expert_count")
        self.K = g("expert_used_count")
        self.F = g("expert_feed_forward_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.nv = g("vocab_size_unpadded")
        self.swa = list(g("attention.sliding_window_pattern"))
        self.n_swa = g("attention.sliding_window")
        self.R = g("attention.relative_length")
        self.ext = g("attention.relative_extent")
        self.qk_clip = g("attention.qk_clip")
        self.rel_clip = g("attention.relative_clip")
        self.floor = g("attention.log_scale_floor")
        self.alpha = g("attention.log_scale_alpha")
        self.bs = g("attn_res.block_size")
        self.NC = g("shortconv.l_cache")
        self.beta = g("activation.situ_beta")
        self.lbeta = g("activation.situ_linear_beta")
        self.wscale = self.kv.get(a + "expert_weights_scale", 1.0)
        self.cap = self.kv.get(a + "final_logit_softcapping", 0.0)

    def has(self, name):
        return name in self.t

    def w(self, name):
        """numpy array in reversed ggml order: a [in, out] matrix is (out, in)."""
        t = self.t[name]
        shape = tuple(int(x) for x in reversed(t.shape))
        return dequantize(t.data, t.tensor_type).astype(np.float64).reshape(shape)


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def clip(x, t):
    """per row: x * min(1, t/|x|) = t * x / max(|x|, t)"""
    return t * x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), t)


def mix(blocks, cur, q, E):
    """attention over depth: q (nq, E) against norm([blocks..., cur]) per token -> (T, nq, E)"""
    S = np.stack([rms(b, 1e-6) for b in blocks] + [rms(cur, 1e-6)], axis=1)  # (T, S, E)
    sc = np.einsum("tse,qe->tqs", S, q) / math.sqrt(E)
    sc = np.exp(sc - sc.max(-1, keepdims=True))
    sc /= sc.sum(-1, keepdims=True)
    return np.einsum("tqs,tse->tqe", sc, S)


def convolve(cur, w, dyn=None):
    """causal short conv over tokens with zero history. cur (T, C), w (C, NC), dyn (T, NC*nh)"""
    T, C = cur.shape
    NC = w.shape[1]
    x = np.concatenate([np.zeros((NC - 1, C)), cur], axis=0)
    out = np.zeros_like(cur)
    for k in range(NC):  # tap k multiplies x[t - (NC-1) + k]
        out += w[:, k] * x[k:k + T]
    if dyn is not None:
        nh = dyn.shape[1] // NC
        d = dyn.reshape(T, nh, NC)  # [t][head][lag]
        for lag in range(NC):
            win = x[NC - 1 - lag:NC - 1 - lag + T].reshape(T, nh, C // nh)
            out += (win * d[:, :, lag:lag + 1]).reshape(T, C)
    return (cur + out) / math.sqrt((2 if dyn is not None else 1) * NC + 1)


def forward(m, ids, dump=None):
    E, H, KV, D, T = m.E, m.H, m.KV, m.D, len(ids)
    pos = np.arange(T)
    emb = m.w("token_embd.weight")[ids]
    cur = rms(emb, m.eps) * m.w("token_embd_norm.weight")
    tau = 1.0 + m.alpha * np.log(np.maximum(1.0, (pos + 1.0) / m.floor))
    blocks = []
    for il in range(m.L):
        b = f"blk.{il}."
        swa = m.swa[il]
        inpSA = cur
        if m.has(b + "attn_res_query.weight"):
            q = m.w(b + "attn_res_query.weight").reshape(-1, E)
            mixed = mix(blocks, cur, q, E)
            ins = [mixed[:, 0 if swa else j] for j in range(3)]
        else:
            ins = [cur] * 3
        if swa:
            x = rms(ins[0], m.eps) * m.w(b + "attn_norm.weight")
            xq = xk = xv = x
        else:
            xq = rms(ins[0], m.eps) * m.w(b + "attn_q_inp_norm.weight")
            xk = rms(ins[1], m.eps) * m.w(b + "attn_k_inp_norm.weight")
            xv = rms(ins[2], m.eps) * m.w(b + "attn_v_inp_norm.weight")
        Q = xq @ m.w(b + "attn_q.weight").T
        dk = None if swa else xk @ m.w(b + "attn_k_conv_proj.weight").T
        dv = None if swa else xv @ m.w(b + "attn_v_conv_proj.weight").T
        K = convolve(xk @ m.w(b + "attn_k.weight").T, m.w(b + "attn_k_conv.weight"), dk)
        V = convolve(xv @ m.w(b + "attn_v.weight").T, m.w(b + "attn_v_conv.weight"), dv)
        Rq = xq @ m.w(b + "attn_rel.weight").T
        Q = clip(Q.reshape(T, H, D) * m.w(b + "attn_q_clip.weight"), m.qk_clip)
        K = clip(K.reshape(T, KV, D), m.qk_clip)
        V = rms(V.reshape(T, KV, D), m.eps)
        Rq = clip(Rq.reshape(T, H, m.R) * m.w(b + "attn_rel_clip.weight"), m.rel_clip)
        if not swa:
            Q = Q * tau[:, None, None]
            Rq = Rq * tau[:, None, None]
        sink = xq @ m.w(b + "attn_sink_proj.weight").T  # (T, H)
        relb = m.w(b + "attn_rel_bias.weight")  # (ext, R)
        ext = relb.shape[0]
        rb = np.einsum("thr,dr->thd", Rq, relb)  # (T, H, ext)
        att = np.zeros((T, H, D))
        g = H // KV
        for i in range(T):
            j = np.arange(i + 1)
            if swa:
                j = j[i - j < m.n_swa]
            dist = i - j
            for h in range(H):
                s = K[j, h // g] @ Q[i, h] / math.sqrt(D)
                s = s + np.where(dist < ext, rb[i, h, np.minimum(dist, ext - 1)], 0.0) - sink[i, h]
                mx = max(s.max(), 0.0)
                p = np.exp(s - mx)
                den = p.sum() + math.exp(-mx)  # the zero sink logit
                att[i, h] = (p / den) @ V[j, h // g]
        att = att.reshape(T, H * D) * (1.0 / (1.0 + np.exp(-(xq @ m.w(b + "attn_gate.weight").T))))
        o = convolve(att @ m.w(b + "attn_output.weight").T, m.w(b + "attn_post_conv.weight"))
        if dump is not None:
            dump[f"attn_out-{il}"] = o
        if il % m.bs == 0:
            blocks.append(inpSA)
            cur = o
        else:
            cur = inpSA + o
        ffn_inp = cur
        h = mix(blocks, cur, m.w(b + "ffn_res_query.weight").reshape(1, E), E)[:, 0]
        h = rms(h, m.eps) * m.w(b + "ffn_norm.weight")
        logits = h @ m.w(b + "ffn_gate_inp.weight").T  # (T, NE)
        probs = 1.0 / (1.0 + np.exp(-logits))
        sel = probs + m.w(b + "exp_probs_b.bias")
        gu_w = m.w(b + "ffn_gate_up_exps.weight")  # (NE, 2F, E)
        dn_w = m.w(b + "ffn_down_exps.weight")  # (NE, E, F)
        y = np.zeros((T, E))
        for t in range(T):
            top = np.argsort(-sel[t], kind="stable")[:m.K]
            wt = probs[t, top]
            wt = wt / (wt.sum() + 1e-20) * m.wscale
            for e, we in zip(top, wt):
                gu = gu_w[e] @ h[t]
                gt, up = gu[:m.F], gu[m.F:]
                act = m.beta * np.tanh(gt / m.beta) / (1.0 + np.exp(-gt))
                if m.lbeta > 0:
                    up = m.lbeta * np.tanh(up / m.lbeta)
                y[t] += we * (dn_w[e] @ (act * up))
        f = convolve(y, m.w(b + "ffn_post_conv.weight"))
        if dump is not None:
            dump[f"ffn_out-{il}"] = f
        cur = ffn_inp + f
        if dump is not None:
            dump[f"l_out-{il}"] = cur
    h = mix(blocks, cur, m.w("output_res_query.weight").reshape(1, E), E)[:, 0]
    h = rms(h, m.eps) * m.w("output_norm.weight")
    if dump is not None:
        dump["result_norm"] = h
    lg = h @ m.w("output.weight").T
    if m.cap:
        lg = m.cap * np.tanh(lg / m.cap)
    return lg[:, :m.nv]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()
    m = Model(a.model)
    ids = [int(x) for x in a.ids.split(",")]
    dump = {} if a.dump else None
    lg = forward(m, ids, dump)
    lg.astype(np.float32).tofile(a.out + ".all.f32")
    for k, v in (dump or {}).items():
        np.asarray(v, dtype=np.float32).tofile(f"{a.out}.t.{k}.f32")
    print("argmax per position:", " ".join(str(int(x)) for x in lg.argmax(-1)))


if __name__ == "__main__":
    main()
