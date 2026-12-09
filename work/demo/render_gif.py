#!/usr/bin/env python3
"""Side-by-side demo GIF (or MP4 if OUT ends in .mp4) from two stream_client.py captures, replayed on their real token timestamps.

usage: render_gif.py LEFT.json RIGHT.json OUT.gif [--fps 5] [--tail 6] [--speed 1]
Time 0 is the moment each request was sent, so time-to-first-token and decode speed are both as measured.
"""
import argparse
import json
import math
import os
import random
import re
import textwrap

import matplotlib
from PIL import Image, ImageDraw, ImageFont

FD = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf")
BG, BAR, FG, DIM = (39, 40, 34), (24, 24, 22), (230, 230, 225), (140, 140, 130)
CYAN, GREEN, YELLOW, PINK, ORANGE, PURPLE = (102, 217, 239), (166, 226, 46), (230, 219, 116), (249, 38, 114), (253, 151, 31), (174, 129, 255)
KW = set("int char void return if else for while break continue struct sizeof const unsigned long short static "
         "ssize_t size_t socklen_t".split())
TOKRE = re.compile(r'(//.*$|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\b\d+\b|\b\w+\b|\s+|.)')

ap = argparse.ArgumentParser()
ap.add_argument("left"), ap.add_argument("right"), ap.add_argument("out")
ap.add_argument("--left-title", default="llama.cpp (native, CPU)")
ap.add_argument("--right-title", default="Kimi K3 in C (AMX + tensor parallel + MTP)")
ap.add_argument("--banner", default="Kimi K3, 2.8T-parameter MoE, 2-bit GGUF (UD-Q2_K_XL)  |  "
                                     "same 2-socket Xeon 6980P node, same model file, same prompt, 256 cores each")
ap.add_argument("--fps", type=float, default=5)
ap.add_argument("--idle-fps", type=float, default=0, help="frame rate once one side has finished (default: --fps)")
ap.add_argument("--colors", type=int, default=64, help="GIF palette size")
ap.add_argument("--tail", type=float, default=6, help="seconds to hold the final frame")
ap.add_argument("--speed", type=float, default=1, help="generation playback speed-up (shown on screen if != 1)")
ap.add_argument("--type-cps", type=float, default=28, help="prompt typing speed, characters/s (0: no typing)")
ap.add_argument("--enter-pause", type=float, default=0.6, help="pause after typing, before the request is sent")
ap.add_argument("--cols", type=int, default=100)
ap.add_argument("--rows", type=int, default=52)
ap.add_argument("--size", type=int, default=15)
ap.add_argument("--meter-max", type=float, default=0, help="tok/s at full meter scale (default: 1.2x the faster side)")
a = ap.parse_args()

F = ImageFont.truetype(f"{FD}/DejaVuSansMono.ttf", a.size)
FB = ImageFont.truetype(f"{FD}/DejaVuSansMono-Bold.ttf", a.size)
FT = ImageFont.truetype(f"{FD}/DejaVuSansMono-Bold.ttf", a.size + 2)
CW = F.getlength("M")
LH = int(a.size * 1.32)
PAD = 12
PW = math.ceil(a.cols * CW) + 2 * PAD
TB = LH + 10
BN = LH + 14
PH = a.rows * LH + 2 * PAD
FM = ImageFont.truetype(f"{FD}/DejaVuSansMono-Bold.ttf", int(a.size * 2.4))
MH = int(a.size * 2.4) + 2 * LH + 2 * PAD + 14
W, H = 2 * PW + 6, BN + TB + PH + MH


def load(p):
    d = json.load(open(p))
    ev = [(t, s) for t, s in d["events"]]
    t = d.get("timings", {})
    return dict(prompt=d["prompt"], ev=ev, n=t.get("predicted_n", len(ev)), tps=t.get("predicted_per_second", 0),
                pms=t.get("predicted_ms", 0), end=ev[-1][0] if ev else 0, first=ev[0][0] if ev else 0,
                fenced="```" in "".join(s for _, s in ev))


L, R = load(a.left), load(a.right)
assert L['prompt'] == R['prompt'], 'both captures must use the same prompt'
_rng, _t, TYPE_AT = random.Random(7), 0.0, []
for _c in L['prompt'] if a.type_cps > 0 else '':
    _t += (0.55 + 0.9 * _rng.random()) / a.type_cps + (0.12 if _c in ',.' else 0.0)
    TYPE_AT.append(_t)
T0 = (TYPE_AT[-1] + a.enter_pause) if TYPE_AT else 0.0   # request sent at T0 on both sides
SCALE = a.meter_max or 5 * -(-max(L['tps'], R['tps']) * 1.2 // 5)


def wrap(text, cols):
    out = []
    for line in text.split("\n"):
        while len(line) > cols:
            out.append(line[:cols]); line = line[cols:]
        out.append(line)
    return out


def colour_line(line, state):
    """[(text, colour)] with light C highlighting; state tracks being inside a ``` fence."""
    if line.startswith("```"):
        return [(line, DIM)]
    if not state["code"]:
        return [(line, FG)]
    if line.lstrip().startswith("#"):
        m = re.match(r"(\s*#\s*\w+)(.*)$", line)
        return [(m.group(1), PINK), (m.group(2), YELLOW)] if m else [(line, PINK)]
    segs = []
    for m in TOKRE.finditer(line):
        s = m.group(0)
        c = FG
        if s.startswith("//") or s.startswith("/*"):
            c = DIM
        elif s[0] in "\"'":
            c = YELLOW
        elif s.isdigit():
            c = PURPLE
        elif s in KW:
            c = PINK
        elif re.match(r"\w+$", s) and line[m.end():m.end() + 1] == "(":
            c = GREEN
        elif s.isupper() and len(s) > 1:
            c = PURPLE
        segs.append((s, c))
    return segs


def pane(img, x0, title, S, tau, label):
    t = tau - T0
    d = ImageDraw.Draw(img)
    d.rectangle([x0, BN, x0 + PW, BN + TB], fill=BAR)
    tw = FT.getlength(title)
    d.text((x0 + (PW - tw) / 2, BN + 5), title, font=FT, fill=FG)
    d.rectangle([x0, BN + TB, x0 + PW, H], fill=BG)
    shown = "".join(s for tt, s in S["ev"] if tt <= t)
    n = sum(1 for tt, _ in S["ev"] if tt <= t)
    typing = t < 0
    k = sum(1 for x in TYPE_AT if x <= tau) if typing else len(S["prompt"])
    lines = [[(w, FG)] for w in textwrap.wrap("you> " + S["prompt"][:k], a.cols)] or [[("you> ", FG)]]
    lines[0] = [("you> ", GREEN), (lines[0][0][0][5:], FG)]
    if typing and S["prompt"][:k].endswith(" ") and k < len(S["prompt"]):
        lines[-1].append((" ", FG))
    if not typing:
        lines.append([("", FG)])
    body = wrap(shown, a.cols)
    st = {"code": not S["fenced"]}   # "reply with only the code": no fence, the whole reply is C
    blines = []
    for bl in body:
        segs = colour_line(bl, st)
        if bl.startswith("```"):
            st["code"] = not st["code"]
        blines.append(segs)
    if typing:
        blines = []
    elif blines:
        blines[0] = [("bot> ", ORANGE)] + blines[0]
    else:
        blines = [[("bot> ", ORANGE)]]
    done = bool(S["ev"]) and t >= S["end"]
    # streamed chunks ~ tokens; rescale so the count ends at the server's predicted_n
    n_tok = n * S["n"] / max(len(S["ev"]), 1)
    if typing:
        phase, rate = "typing", 0.0
    elif not S["ev"] or t < S["first"]:
        phase, rate = "prefill", 0.0
    elif not done:
        dt = t - S["first"]
        phase, rate = "decode", (n_tok - 1) / dt if dt > 0.3 and n_tok > 1 else 0.0
    else:
        phase, rate = "done", S["tps"]
    allines = lines + blines
    room = a.rows - 1
    if len(allines) > room:
        allines = allines[len(allines) - room:]
    y = BN + TB + PAD
    for segs in allines:
        x = x0 + PAD
        for s_, c in segs:
            d.text((x, y), s_, font=F, fill=c)
            x += F.getlength(s_)
        y += LH
    if not done:
        d.rectangle([x, y - LH + 2, x + CW - 2, y - 2], fill=FG)
    # ---- tok/s meter
    my = BN + TB + PH
    d.rectangle([x0, my, x0 + PW, H], fill=(30, 31, 26))
    d.line([x0, my, x0 + PW, my], fill=(70, 70, 60), width=1)
    big = (f"{rate:5.2f}" if rate < 10 else f"{rate:5.1f}") if phase not in ("prefill", "typing") else "  ---"
    col = YELLOW if phase == "done" else (CYAN if phase == "decode" else DIM)
    d.text((x0 + PAD, my + PAD), big, font=FM, fill=col)
    bx = x0 + PAD + FM.getlength("00000") + 10
    d.text((bx, my + PAD + int(a.size * 2.4) - LH), "tok/s", font=FB, fill=col)
    info = {"typing": "waiting for the prompt", "prefill": f"prefill   {t:5.1f} s",
            "decode": f"decode   {n_tok:4.0f} tokens   {t - S['first']:5.1f} s",
            "done": f"{S['n']} tokens in {S['pms'] / 1000:.1f} s (decode), first token after {S['first']:.1f} s"}[phase]
    d.text((bx + FB.getlength("tok/s  ") + 10, my + PAD + int(a.size * 2.4) - LH), info, font=F, fill=FG if phase not in ("prefill", "typing") else DIM)
    # bar on the shared scale
    gx0, gx1 = x0 + PAD, x0 + PW - PAD
    gy0 = my + PAD + int(a.size * 2.4) + 8
    gy1 = gy0 + LH
    d.rectangle([gx0, gy0, gx1, gy1], fill=(55, 56, 48))
    fw = (gx1 - gx0) * min(rate / SCALE, 1.0)
    if fw > 0:
        d.rectangle([gx0, gy0, gx0 + max(fw, 3), gy1], fill=col)
    step_ = 5 if SCALE <= 40 else 10
    v = 0
    while v <= SCALE + 1e-6:
        tx = gx0 + (gx1 - gx0) * v / SCALE
        d.line([tx, gy1, tx, gy1 + 4], fill=DIM)
        lab = f"{v:g}"
        d.text((min(max(tx - F.getlength(lab) / 2, gx0), gx1 - F.getlength(lab)), gy1 + 5), lab, font=F, fill=DIM)
        v += step_


def frame(t):
    img = Image.new("RGB", (W, H), BAR)
    d = ImageDraw.Draw(img)
    ban = a.banner + (f"   [playback {a.speed:g}x]" if a.speed != 1 and t >= T0 else "")
    d.text(((W - F.getlength(ban)) / 2, 7), ban, font=F, fill=CYAN)
    pane(img, 0, a.left_title, L, t, "llama.cpp")
    pane(img, PW + 6, a.right_title, R, t, "Inkling-2-Small in C")
    d.rectangle([PW, BN, PW + 6, H], fill=(10, 10, 10))
    return img


T = T0 + max(L["end"], R["end"])
T_IDLE = T0 + min(L["end"], R["end"])
MP4 = a.out.lower().endswith(".mp4")
if MP4:
    import imageio_ffmpeg
    VFPS = 15
    W2, H2 = W + W % 2, H + H % 2
    vw = imageio_ffmpeg.write_frames(a.out, (W2, H2), fps=VFPS, codec="libx264", pix_fmt_out="yuv420p", quality=None,
                                     output_params=["-crf", "28", "-preset", "slow", "-tune", "stillimage",
                                                    "-movflags", "+faststart"], macro_block_size=1)
    vw.send(None)
    acc = 0.0

    def emit(im, dur):
        global acc
        acc += dur * VFPS / 1000
        k = int(acc); acc -= k
        if k:
            buf = im.tobytes() if (W2, H2) == (W, H) else Image.new("RGB", (W2, H2), BAR).paste(im) or None
            if buf is None:
                c = Image.new("RGB", (W2, H2), BAR); c.paste(im); buf = c.tobytes()
            for _ in range(k):
                vw.send(buf)
frames, durs, last, lastim = [], [], None, None
t, ts = 0.0, []
while True:
    ts.append(t)
    if t >= T:
        break
    typing_ = t < T0
    fps = max(a.fps, 15) if typing_ else (a.idle_fps if a.idle_fps and t > T_IDLE + 1 else a.fps)
    t = min(t + 1 / fps * (1 if typing_ else a.speed), T)
for i, t in enumerate(ts):
    dt = ts[i + 1] - t if i + 1 < len(ts) else 0.0
    dur = 1000 * dt / (1 if t < T0 else a.speed)
    im = frame(t)
    if MP4:
        emit(im, dur); lastim = im
    else:
        b = im.tobytes()
        if b == last:
            durs[-1] += dur
        else:
            frames.append(im.convert("P", palette=Image.ADAPTIVE, colors=a.colors)); durs.append(dur); last = b
if MP4:
    emit(lastim, a.tail * 1000); vw.close()
    lastim.save(os.path.splitext(a.out)[0] + "_final.png")
    n_out, total = "video", T - T0 * (1 - 1 / a.speed) + a.tail
else:
    durs = [int(round(x / 10) * 10) for x in durs]   # GIF delays are in 1/100 s
    durs[-1] += int(a.tail * 1000)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=True, disposal=1)
    frames[-1].convert("RGB").save(os.path.splitext(a.out)[0] + "_final.png")
    n_out, total = f"{len(frames)} frames", sum(durs) / 1000
print(f"{a.out}: {n_out}, {W}x{H}, {os.path.getsize(a.out) / 1e6:.1f} MB; "
      f"left {L['n']} tok {L['tps']:.2f} tok/s, right {R['n']} tok {R['tps']:.2f} tok/s, ratio {R['tps'] / max(L['tps'], 1e-9):.1f}x")
