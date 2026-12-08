/* SPDX-License-Identifier: Apache-2.0 */
/* serve.c - compute backend for an external front end: llama.cpp with the remote-backend
 * patch (LLAMA_REMOTE_BACKEND=<socket>) keeps the tokenizer, chat template, sampling and
 * HTTP; every decode comes here. One client at a time on a UNIX socket.
 * Protocol (little endian), shared with kimi-k3-in-c: request u32 op, u32 n, i32 pos0, u32 n_out
 *   INFO      -> i32 vocab, i32 n_ctx, i32 n_embd, i32 cached, i32 min_pos
 *   DECODE    i32 ids[n], u8 want[n] -> i32 status, i32 min_pos, then n_out * vocab floats
 *   TRUNCATE  pos0 -> i32 status (0 ok), i32 cached, i32 min_pos
 *   RESET     -> i32 status
 * One sequence, appended in order. The short-conv histories are not positional, so the
 * state is checkpointed after every multi-token batch (a prompt end: where a chat's next,
 * re-rendered prompt diverges); truncating into the middle restores the latest checkpoint
 * at or before the cut and replays the tokens up to it. The sliding-window KV caches keep
 * --serve-ctx slots, so every position since a checkpoint is still there. */
#define _GNU_SOURCE

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include "ink2.h"
#include "team.h"

enum { OP_INFO = 1, OP_DECODE = 2, OP_TRUNCATE = 3, OP_RESET = 4 };

static int io(int fd, void *p, size_t n, int wr)
{
    char *c = (char *)p;
    while (n > 0) {
        const ssize_t k = wr ? write(fd, c, n) : read(fd, c, n);
        if (k <= 0) {
            if (k < 0 && errno == EINTR) continue;
            return -1;
        }
        c += k;
        n -= (size_t)k;
    }
    return 0;
}

typedef struct {
    const IkModel *m;
    IkState *st;
    int *ids;                            /* token at every cached position */
    int nsnap, ring0;                    /* checkpoints in slots ring0 .. ring0 + nsnap - 1 (mod IK_SNAPS) */
    int snap_pos[IK_SNAPS];
    long n_replay;
} Srv;

static int slot_of(const Srv *v, int i) { return (v->ring0 + i) % IK_SNAPS; }

static void clear(Srv *v)
{
    ik_state_reset(v->st);
    v->nsnap = 0;
}

static int min_pos(const Srv *v)
{
    const int vis = ik_state_pos(v->st);
    int m = vis > 0 ? vis - 1 : 0;
    if (v->nsnap > 0 && v->snap_pos[slot_of(v, 0)] < m) m = v->snap_pos[slot_of(v, 0)];
    return m;
}

/* forward ids[p0 .. p0 + n) from the current position; rows gets the wanted logits */
static int feed(Srv *v, int n, const uint8_t *want, float *rows)
{
    const int p0 = ik_state_pos(v->st);
    size_t k = 0;
    for (int i = 0; i < n; i++) {
        const int w = want ? want[i] : 0;
        const float *lg = ik_forward(v->m, v->st, v->ids[p0 + i], w);
        if (w) {
            if (!lg) return -1;
            memcpy(rows + k * v->m->nv, lg, sizeof(float) * (size_t)v->m->nv);
            k++;
        } else if (ik_state_pos(v->st) != p0 + i + 1) {
            return -1;
        }
    }
    return 0;
}

/* back to position p < current: restore the latest checkpoint at or before p, replay.
 * 1 if no checkpoint reaches (state untouched), -5 if the replay failed (state cleared). */
static int rewind_to(Srv *v, int p)
{
    if (p <= 0) { clear(v); return 0; }
    int k = v->nsnap - 1;
    while (k >= 0 && v->snap_pos[slot_of(v, k)] > p) k--;
    if (k < 0) return 1;
    v->nsnap = k + 1;
    ik_state_restore(v->st, slot_of(v, k));
    const int n = p - ik_state_pos(v->st);
    if (n > 0) {
        if (feed(v, n, NULL, NULL) != 0) { clear(v); return -5; }
        v->n_replay += n;
    }
    return 0;
}

static void checkpoint(Srv *v)
{
    if (v->nsnap == IK_SNAPS) { v->ring0 = (v->ring0 + 1) % IK_SNAPS; v->nsnap--; }
    const int k = slot_of(v, v->nsnap);
    ik_state_snapshot(v->st, k);
    v->snap_pos[k] = ik_state_pos(v->st);
    v->nsnap++;
}

int ik_serve(const IkModel *m, IkState *st, const char *path)
{
    Srv v;
    memset(&v, 0, sizeof v);
    v.m = m;
    v.st = st;
    const int ctx = ik_state_ctx(st);
    v.ids = (int *)malloc(sizeof(int) * (size_t)ctx);
    int *rid = (int *)malloc(sizeof(int) * (size_t)ctx);
    uint8_t *want = (uint8_t *)malloc((size_t)ctx);
    float *rows = NULL;
    size_t rows_cap = 0;
    clear(&v);
    const int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un a;
    memset(&a, 0, sizeof a);
    a.sun_family = AF_UNIX;
    snprintf(a.sun_path, sizeof a.sun_path, "%s", path);
    unlink(path);
    if (lfd < 0 || bind(lfd, (struct sockaddr *)&a, sizeof a) != 0 || listen(lfd, 1) != 0) {
        fprintf(stderr, "serve: cannot listen on %s: %s\n", path, strerror(errno));
        return 1;
    }
    printf("serving on %s: %d positions, vocab %d, %d checkpoints\n", path, ctx, m->nv, IK_SNAPS);
    fflush(stdout);
    int cfd = -1;
    long n_req = 0, n_tok = 0;
    double t_busy = 0, t_batch = 0;
    for (;;) {
        uint32_t hdr[4];
        while (cfd < 0) {
            cfd = accept(lfd, NULL, NULL);
            if (cfd >= 0) printf("serve: client connected\n"), fflush(stdout);
        }
        if (io(cfd, hdr, sizeof hdr, 0) != 0) {
            close(cfd);
            cfd = -1;
            printf("serve: client gone after %ld requests, %ld tokens (%ld replayed), %.1f s busy, batches %.1f s\n",
                   n_req, n_tok, v.n_replay, t_busy, t_batch);
            fflush(stdout);
            if (getenv("INK_SERVE_ONCE")) break;
            continue;
        }
        const uint32_t op = hdr[0], n = hdr[1], n_out = hdr[3];
        const int32_t pos0 = (int32_t)hdr[2];
        const double t0 = ik_now();
        int vis = ik_state_pos(st);
        if (op == OP_INFO) {
            const int32_t r[5] = { m->nv, ctx, m->E, vis, min_pos(&v) };
            io(cfd, (void *)r, sizeof r, 1);
        } else if (op == OP_RESET || (op == OP_TRUNCATE && pos0 <= 0)) {
            clear(&v);
            const int32_t r[3] = { 0, 0, 0 };
            io(cfd, (void *)r, op == OP_RESET ? 4 : 12, 1);
        } else if (op == OP_TRUNCATE) {
            int32_t status = 0;
            if (pos0 < vis) status = rewind_to(&v, pos0);
            const int32_t r[3] = { status, ik_state_pos(st), min_pos(&v) };
            io(cfd, (void *)r, sizeof r, 1);
        } else if (op == OP_DECODE) {
            if (n == 0 || n > (uint32_t)ctx || io(cfd, rid, (size_t)n * 4, 0) || io(cfd, want, n, 0)) {
                close(cfd); cfd = -1;
                continue;
            }
            int32_t status = 0;
            uint32_t nw = 0;
            for (uint32_t i = 0; i < n; i++) {
                nw += want[i] != 0;
                if (rid[i] < 0 || rid[i] >= m->nv) status = -4;
            }
            if (nw != n_out) status = -4;
            if (pos0 < 0 || pos0 + (int)n > ctx) status = -3;
            if (status == 0) {
                if (pos0 == 0 && vis > 0) { clear(&v); vis = 0; }   /* a fresh prompt */
                if (pos0 < vis) status = rewind_to(&v, pos0) == 0 ? 0 : -2;
                else if (pos0 != vis) status = -2;
            }
            if (status == 0) {
                memcpy(v.ids + pos0, rid, (size_t)n * sizeof(int));
                if ((size_t)n_out * m->nv > rows_cap) {
                    free(rows);
                    rows_cap = (size_t)(n_out ? n_out : 1) * m->nv;
                    rows = (float *)malloc(rows_cap * sizeof(float));
                }
                const double tb = ik_now();
                if (feed(&v, (int)n, want, rows) != 0) { clear(&v); status = -5; }
                else {
                    if (n > 1) { checkpoint(&v); t_batch += ik_now() - tb; }
                    n_tok += n;
                }
            }
            const int32_t r[2] = { status, min_pos(&v) };
            if (io(cfd, (void *)r, sizeof r, 1) == 0 && status == 0)
                io(cfd, rows, (size_t)n_out * m->nv * sizeof(float), 1);
        } else {
            fprintf(stderr, "serve: unknown op %u\n", op);
            close(cfd); cfd = -1;
            continue;
        }
        n_req++;
        t_busy += ik_now() - t0;
    }
    close(lfd);
    unlink(path);
    return 0;
}
