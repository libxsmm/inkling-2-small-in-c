#!/usr/bin/env python3
"""Per-layer comparison of two dump sets: PREFIX_A.t.<name>.f32 vs PREFIX_B.t.<name>.f32.

    cmp_dumps.py A_PREFIX B_PREFIX N_EMBD [N_LAYER]

Prints, per tensor, min/median row cosine and max relative row error.
"""
import os
import sys

import numpy as np


def main():
    a, b, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    L = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    names = []
    for il in range(L):
        names += [f"attn_out-{il}", f"ffn_out-{il}", f"l_out-{il}"]
    names.append("result_norm")
    for nm in names:
        fa, fb = f"{a}.t.{nm}.f32", f"{b}.t.{nm}.f32"
        if not (os.path.exists(fa) and os.path.exists(fb)):
            continue
        A = np.fromfile(fa, dtype=np.float32).astype(np.float64).reshape(-1, n)
        B = np.fromfile(fb, dtype=np.float32).astype(np.float64).reshape(-1, n)
        cos = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-300)
        rel = np.linalg.norm(A - B, axis=1) / (np.linalg.norm(B, axis=1) + 1e-300)
        print(f"{nm:14s} cos min {cos.min():.6f} med {np.median(cos):.6f} (row {cos.argmin():2d})  rel max {rel.max():.3e}")


if __name__ == "__main__":
    main()
