#!/usr/bin/env python3
"""Parse GGUF headers (KV + tensor infos) of remote shards via HTTP range requests."""
import json
import struct
import sys
import urllib.request

BASE = "https://huggingface.co/unsloth/Inkling-2-Small-GGUF/resolve/main/"
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
              17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
              23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
              30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0"}


class Buf:
    def __init__(self, url):
        self.url, self.data, self.pos = url, b"", 0

    def need(self, n):
        while self.pos + n > len(self.data):
            want = max(4 << 20, len(self.data))
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={len(self.data)}-{len(self.data) + want - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                chunk = r.read()
            if not chunk:
                raise EOFError
            self.data += chunk

    def take(self, fmt):
        n = struct.calcsize(fmt)
        self.need(n)
        v = struct.unpack_from("<" + fmt, self.data, self.pos)
        self.pos += n
        return v[0] if len(v) == 1 else v

    def string(self):
        n = self.take("Q")
        self.need(n)
        s = self.data[self.pos:self.pos + n].decode("utf-8", "replace")
        self.pos += n
        return s


SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def value(b, t):
    if t in SCALAR:
        return b.take(SCALAR[t])
    if t == 8:
        return b.string()
    if t == 9:
        et, n = b.take("I"), b.take("Q")
        vals = [value(b, et) for _ in range(n)]
        return vals if n <= 64 else f"<array {n} x type{et}>"
    raise ValueError(t)


def parse(url):
    b = Buf(url)
    assert b.take("4s") == b"GGUF"
    ver, nt, nkv = b.take("I"), b.take("Q"), b.take("Q")
    kv = {}
    for _ in range(nkv):
        k = b.string()
        kv[k] = value(b, b.take("I"))
    tensors = []
    for _ in range(nt):
        name = b.string()
        nd = b.take("I")
        dims = [b.take("Q") for _ in range(nd)]
        t = b.take("I")
        off = b.take("Q")
        tensors.append({"name": name, "dims": dims, "type": GGML_TYPES.get(t, t), "off": off})
    return {"version": ver, "kv": kv, "tensors": tensors}


if __name__ == "__main__":
    quant, nshards = sys.argv[1], int(sys.argv[2])
    out = {}
    for i in range(1, nshards + 1):
        fn = f"{quant}/Inkling-2-Small-{quant}-{i:05d}-of-{nshards:05d}.gguf"
        out[fn] = parse(BASE + fn)
        print(fn, len(out[fn]["tensors"]), "tensors", file=sys.stderr)
    json.dump(out, sys.stdout, indent=1, default=str)
