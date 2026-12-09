#!/usr/bin/env python3
"""Stream one chat completion from llama-server and record when every text delta arrives.

usage: stream_client.py PORT PROMPT_FILE OUT.json [MAX_TOKENS]
Writes {"prompt", "t_send", "events": [[t_rel_s, text], ...], "timings", "finish_reason"}.
"""
import json
import os
import sys
import time
import urllib.request

port, prompt_file, out = sys.argv[1], sys.argv[2], sys.argv[3]
ntok = int(sys.argv[4]) if len(sys.argv) > 4 else 512
prompt = open(prompt_file).read().strip()
body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": ntok, "temperature": 0, "stream": True,
        "chat_template_kwargs": json.loads(os.environ.get("CHAT_KWARGS", "{\"reasoning_effort\": \"none\"}"))}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
events, timings, finish = [], {}, None
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        now = time.time() - t0
        ch = json.loads(data)
        timings = ch.get("timings", timings)
        for c in ch.get("choices", []):
            finish = c.get("finish_reason") or finish
            d = (c.get("delta") or {}).get("content")
            if d:
                events.append([round(now, 4), d])
json.dump({"prompt": prompt, "t_send": t0, "events": events, "timings": timings, "finish_reason": finish,
           "wall_s": round(time.time() - t0, 3)}, open(out, "w"), indent=1)
t = timings
print(f"{out}: prompt {t.get('prompt_n')} tok {t.get('prompt_per_second', 0):.1f} tok/s | gen {t.get('predicted_n')} tok "
      f"{t.get('predicted_per_second', 0):.2f} tok/s | first text {events[0][0] if events else -1:.2f} s | "
      f"wall {time.time() - t0:.1f} s | finish {finish}", flush=True)
