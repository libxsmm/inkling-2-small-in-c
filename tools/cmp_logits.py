#!/usr/bin/env python3
"""Compare two float32 logit dumps [n_rows][n_vocab] (or two intermediate tensors).

    cmp_logits.py A.f32 B.f32 [--vocab N]

Prints per row cosine, max |diff|, argmax of each, KL(softmax A || softmax B), and a summary.
Exit 1 when any row's argmax differs (use --tol-cos to also gate on cosine).
"""
import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--vocab", type=int, default=0, help="row length (default: one row)")
    ap.add_argument("--tol-cos", type=float, default=0.0)
    ap.add_argument("--no-kl", action="store_true", help="not logits: skip KL/argmax gating")
    x = ap.parse_args()
    A = np.fromfile(x.a, dtype=np.float32).astype(np.float64)
    B = np.fromfile(x.b, dtype=np.float32).astype(np.float64)
    if A.size != B.size:
        print(f"size mismatch {A.size} vs {B.size}")
        return 2
    n = x.vocab or A.size
    A, B = A.reshape(-1, n), B.reshape(-1, n)
    bad = 0
    for r, (a, b) in enumerate(zip(A, B)):
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
        md = float(np.abs(a - b).max())
        line = f"row {r:4d} cos {cos:.6f} max|d| {md:.4g} rms {np.sqrt(np.mean(a*a)):.4g}"
        if not x.no_kl:
            pa = np.exp(a - a.max()); pa /= pa.sum()
            pb = np.exp(b - b.max()); pb /= pb.sum()
            kl = float(np.sum(pa * (np.log(pa + 1e-300) - np.log(pb + 1e-300))))
            am, bm = int(a.argmax()), int(b.argmax())
            line += f" argmax {am} {bm} KL {kl:.3g}"
            bad += am != bm
        if cos < x.tol_cos:
            bad += 1
        print(line)
    print(f"rows {A.shape[0]} bad {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
