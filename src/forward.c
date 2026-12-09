/* SPDX-License-Identifier: Apache-2.0 */
/* forward.c - decode state and the forward sweep over 1..IK_MAXT tokens, tensor parallel over
 * the thread groups (one per NUMA node; the Kimi K3 TP-per-SNC layout inside one process).
 *
 * Every group keeps its own node-local replica of the activations, conv rings and the KV
 * cache of its kv heads, and synchronizes only within itself (ik_group_barrier). Group g
 * computes q heads [h0, h1) end to end (projections, conv, clips, attention) and a share of
 * the rows of every other matrix. Five gathers per layer move the sliced results between
 * groups: attention output, o, router logits, SiTU activations, MoE output. A gather is a
 * ready flag per group (sequence-numbered, no node-wide barrier) and one pull of every
 * other group's slice into the local replica.
 *
 * A sweep of T tokens (speculative verify, prefill) reads every weight row once for all T and
 * every routed expert once for the tokens that chose it (the Kimi K3 verify sweep). All state
 * is positional (KV caches, short-conv input rings), so stepping back up to IK_MAXT positions
 * is free: ik_state_set_pos.
 *
 * Elementwise work runs on 256-element chunks owned by one thread of the group; every
 * reduction is a sum of per-chunk partials in chunk order. Rows, chunks, heads and tokens per
 * sweep do not change any arithmetic, so the output is bit-identical for any thread, group or
 * sweep size. The executable spec is tools/ink2_ref.py (validated against llama.cpp). */
#define _GNU_SOURCE

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gq.h"
#include "ink2.h"
#include "par.h"
#include "team.h"

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

int ik_prof_on;
double ik_prof_work[IK_PROF_MAXT][IK_PROF_PAD] __attribute__((aligned(64)));
double ik_prof_wait[IK_PROF_MAXT][IK_PROF_PAD] __attribute__((aligned(64)));
const char *const ik_prof_name[IKP_N] = {
    "embed", "attn mix+norms", "qkv proj", "attn partials", "attn merge", "attn wo", "post conv+resid",
    "moe mix+norm", "router gemv", "router top-k", "gate_up+situ", "act gather+q8", "down+wsum",
    "moe out+conv", "lm_head"
};

#define ACK 256          /* most attention chunks per head and position */
#define IK_MAXGQ 8       /* q heads per kv head */
#define NR 16            /* positional ring slots: >= NC - 1 + IK_MAXT, so IK_MAXT positions rewind for free */
#define NGATH 7
enum { GA_ATT, GA_O, GA_RLOG, GA_ACT, GA_Y, GA_ATQ, GA_ATS };

/* per-token buffers ([IK_MAXT][size] each; a token's view offsets them by t * size) */
#define TOKF(X) X(cur) X(blk) X(bnorm) X(xq) X(xk) X(xv) X(q) X(gate) X(kr) X(vr) X(rel) X(sink) X(kdyn) X(vdyn) \
                X(att) X(o) X(h) X(rlog) X(act) X(ysum) X(stA) X(stB) X(xqd) X(actd) X(dxq) X(attq) X(atts)
#define TOKQ(X) X(xqq) X(actq) X(xq8)
typedef struct {
#define DECLF(f) float *f;
#define DECLQ(f) int8_t *f;
    TOKF(DECLF)                          /* xq8: [3][E] int8 projection inputs (INK_TRUNK_Q8), dxq [3][E / 256] */
    TOKQ(DECLQ)
    float *apart;                        /* attention partials [heads][IK_MAXT][ACK + 1][D + 2] */
    float *ring2;                        /* [L][NR][2E]: post-conv and ffn-conv inputs of position p in slot p % NR */
    float *kvring;                       /* [L][NR][2 * KVD]: raw K, V inputs of position p in slot p % NR */
    float **kc, **vc;                    /* [L] -> [cap][(kv1 - kv0) * D]: this group's kv heads */
} GBuf;
typedef struct {
#define DECLS(f) size_t f;
    TOKF(DECLS) TOKQ(DECLS)
} TokStride;


struct IkState {
    int ctx, pos, slack;
    int ach;                             /* attention chunk granule (positions); 0: unsplit */
    int *cap;                            /* KV slots per layer */
    GBuf gb[IK_MAXG];
    TokStride ts;
    float *logits;
    uint64_t step;
    size_t nhist, nring;                 /* floats of the ring state per group */
    float *snap[IK_SNAPS][IK_MAXG];
    int snap_pos[IK_SNAPS];
    IkFlag flag[NGATH][IK_MAXG] __attribute__((aligned(64)));
    IkFlag cnt[IK_MAXG];                 /* per group: dynamic task claims of the current sweep */
    IkFlag arr[IK_MAXG];                 /* per group: gather arrivals of the current sweep */
};

static GBuf tview(const IkState *s, int g, int t)
{
    GBuf v = s->gb[g];
#define OFFT(f) v.f += (size_t)t * s->ts.f;
    TOKF(OFFT) TOKQ(OFFT)
    return v;
}

int ik_state_pos(const IkState *s) { return s->pos; }
int ik_state_ctx(const IkState *s) { return s->ctx; }
int ik_state_swa_slack(const IkState *s) { return s->slack; }
void ik_state_set_pos(IkState *s, int pos) { s->pos = pos; }

void ik_state_reset(IkState *s)
{
    for (int g = 0; g < ik_g.ng; g++) {
        memset(s->gb[g].ring2, 0, sizeof(float) * s->nhist);
        memset(s->gb[g].kvring, 0, sizeof(float) * s->nring);
    }
    s->pos = 0;
}

int ik_state_snapshot(IkState *s, int k)
{
    if (k < 0 || k >= IK_SNAPS) return -1;
#pragma omp parallel for
    for (int g = 0; g < ik_g.ng; g++) {
        if (!s->snap[k][g]) s->snap[k][g] = (float *)ik_alloc_node(sizeof(float) * (s->nhist + s->nring), ik_g.node[g]);
        memcpy(s->snap[k][g], s->gb[g].ring2, sizeof(float) * s->nhist);
        memcpy(s->snap[k][g] + s->nhist, s->gb[g].kvring, sizeof(float) * s->nring);
    }
    s->snap_pos[k] = s->pos;
    return 0;
}

int ik_state_restore(IkState *s, int k)
{
    if (k < 0 || k >= IK_SNAPS || !s->snap[k][0]) return -1;
#pragma omp parallel for
    for (int g = 0; g < ik_g.ng; g++) {
        memcpy(s->gb[g].ring2, s->snap[k][g], sizeof(float) * s->nhist);
        memcpy(s->gb[g].kvring, s->snap[k][g] + s->nhist, sizeof(float) * s->nring);
    }
    s->pos = s->snap_pos[k];
    return 0;
}

/* bump allocation from one node-local arena per group */
typedef struct { char *p; size_t used, cap; } Arena;
static void *bump(Arena *a, size_t n)
{
    n = (n + 63) / 64 * 64;
    if (a->used + n > a->cap) return NULL;
    void *r = a->p + a->used;
    a->used += n;
    return r;
}

IkState *ik_state_new(const IkModel *m, int ctx)
{
    return ik_state_new_slack(m, ctx, 0);
}

IkState *ik_state_new_slack(const IkModel *m, int ctx, int swa_slack)
{
    IkState *s = (IkState *)calloc(1, sizeof *s);
    const int L = m->L, E = m->E, KVD = m->KV * m->D, HD = m->H * m->D, nch = E / CH;
    s->ctx = ctx;
    s->slack = swa_slack;
    s->ach = getenv("INK_ATT_CHUNK") ? atoi(getenv("INK_ATT_CHUNK")) : 32;
    int nhg = 0;
    for (int g = 0; g < ik_g.ng; g++) if (m->h1[g] - m->h0[g] > nhg) nhg = m->h1[g] - m->h0[g];
    const size_t napart = (size_t)nhg * IK_MAXT * (ACK + 1) * (m->D + 2);
    s->nhist = (size_t)L * NR * 2 * E;
    s->nring = (size_t)L * NR * 2 * KVD;
    s->cap = (int *)calloc((size_t)L, sizeof(int));
    for (int il = 0; il < L; il++) {
        /* a multi-token step may run up to IK_MAXT positions past an accepted one */
        const long sw = (long)m->n_swa + (swa_slack > IK_MAXT ? swa_slack : IK_MAXT);
        s->cap[il] = m->layer[il].swa && sw < ctx ? (int)sw : ctx;
    }
    s->logits = (float *)ik_alloc_node(sizeof(float) * (size_t)m->nvp, -1);
    TokStride *ts = &s->ts;
    ts->cur = E; ts->blk = (size_t)IK_MAX_BLOCKS * E; ts->bnorm = (size_t)IK_MAX_BLOCKS * E;
    ts->xq = ts->xk = ts->xv = ts->o = ts->h = ts->ysum = E;
    ts->q = ts->gate = ts->att = HD; ts->kr = ts->vr = KVD;
    ts->attq = HD / 4; ts->atts = HD / CH;   /* attq: HD int8 values in float units */
    ts->rel = (size_t)m->R * m->H; ts->sink = m->H;
    ts->kdyn = ts->vdyn = (size_t)m->NC * m->KV;
    ts->rlog = m->NE; ts->act = (size_t)m->K * m->F;
    ts->stA = (size_t)(1 + 3 * (IK_MAX_BLOCKS + 1)) * nch; ts->stB = 3 * (size_t)nch;
    ts->xqd = nch; ts->actd = (size_t)m->K * m->F / CH; ts->dxq = 3 * (size_t)nch;
    ts->xqq = E; ts->actq = (size_t)m->K * m->F; ts->xq8 = 3 * (size_t)E;
    size_t per_tok = 0;
#define SUMF(f) per_tok += ((ts->f * sizeof(float) + 63) / 64 * 64);
#define SUMQ(f) per_tok += ((ts->f + 63) / 64 * 64);
    TOKF(SUMF) TOKQ(SUMQ)
    for (int g = 0; g < ik_g.ng; g++) {
        GBuf *b = &s->gb[g];
        const size_t nkvd = (size_t)(m->kv1[g] - m->kv0[g]) * m->D;
        size_t kvb = 0;
        for (int il = 0; il < L; il++) kvb += 2 * ((size_t)s->cap[il] * nkvd * 4 + 64);
        Arena a = { NULL, 0, per_tok * IK_MAXT + 64 * 32 + (napart + s->nhist + s->nring) * 4 + 3 * 64 +
                             kvb + 2 * ((size_t)L * sizeof(float *) + 64) + 4096 };
        a.p = (char *)ik_alloc_node(a.cap, ik_g.node[g]);
        memset(a.p, 0, a.cap);
#define ALLOCF(f) b->f = (float *)bump(&a, sizeof(float) * ts->f * IK_MAXT);
#define ALLOCQ(f) b->f = (int8_t *)bump(&a, ts->f * IK_MAXT);
        TOKF(ALLOCF) TOKQ(ALLOCQ)
        b->apart = (float *)bump(&a, sizeof(float) * napart);
        b->ring2 = (float *)bump(&a, sizeof(float) * s->nhist);
        b->kvring = (float *)bump(&a, sizeof(float) * s->nring);
        b->kc = (float **)bump(&a, (size_t)L * sizeof(float *));
        b->vc = (float **)bump(&a, (size_t)L * sizeof(float *));
        for (int il = 0; b->vc && il < L; il++) {
            b->kc[il] = (float *)bump(&a, sizeof(float) * (size_t)s->cap[il] * nkvd);
            b->vc[il] = (float *)bump(&a, sizeof(float) * (size_t)s->cap[il] * nkvd);
        }
        if (!b->vc || !b->vc[L - 1]) { fprintf(stderr, "ink2: state arena too small\n"); return NULL; }
    }
    return s;
}

void ik_state_free(IkState *s)
{
    (void)s;   /* process lifetime */
}

/* ------------------------------------------------------------------ helpers */
float ik_dotf(const float *a, const float *b, int n)
{
#if defined(__AVX512F__)
    if (n % 64 == 0) {
        __m512 c[4] = { _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps() };
        for (int i = 0; i < n; i += 64)
            for (int k = 0; k < 4; k++) c[k] = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16 * k), _mm512_loadu_ps(b + i + 16 * k), c[k]);
        const __m512 s = _mm512_add_ps(_mm512_add_ps(c[0], c[1]), _mm512_add_ps(c[2], c[3]));
        const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(s), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1)));
        __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
        q = _mm_add_ps(q, _mm_movehl_ps(q, q));
        q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
        return _mm_cvtss_f32(q);
    }
#endif
    float acc = 0.0f;
    for (int i = 0; i < n; i++) acc = fmaf(a[i], b[i], acc);
    return acc;
}

#define dotf ik_dotf

static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

int ik_sync_off;
#define sync_off ik_sync_off

/* partials of what the next depth mix needs: |cur|^2, q_j.bnorm_t and q_j.cur */
static void stats_chunk(GBuf *b, int E, int nch, int c, const float *q, int nq, int nb)
{
    const int i0 = c * CH;
    b->stA[c] = dotf(b->cur + i0, b->cur + i0, CH);
    for (int j = 0; j < nq; j++) {
        for (int t = 0; t < nb; t++)
            b->stA[(size_t)(1 + j * (nb + 1) + t) * nch + c] = dotf(q + (size_t)j * E + i0, b->bnorm + (size_t)t * E + i0, CH);
        b->stA[(size_t)(1 + j * (nb + 1) + nb) * nch + c] = dotf(q + (size_t)j * E + i0, b->cur + i0, CH);
    }
}

/* Chunk c of the depth mix: in_j = sum_t softmax(q_j . S_t / sqrt(E)) S_t over S = [bnorm, cur/rms]
 * (in_j = cur without queries); writes xo[j] = in_j * wn[j] and the partial |in_j|^2 to
 * stB[j]. Returns 1/rms(cur), which a new block's normalized copy needs. */
static float mix_chunk(GBuf *b, int E, int nch, int c, const float *q, int nq, int nb, int nout,
                       const float *const *wn, float *const *xo)
{
    const float inv_c = 1.0f / sqrtf(red(b->stA, 0, nch) / (float)E + 1e-6f);
    float p[3][IK_MAX_BLOCKS + 1];
    const float sc = 1.0f / sqrtf((float)E);
    for (int j = 0; j < nq; j++) {
        float mx = -INFINITY, sum = 0.0f;
        for (int t = 0; t <= nb; t++) {
            float v = red(b->stA, 1 + j * (nb + 1) + t, nch);
            if (t == nb) v *= inv_c;
            p[j][t] = v * sc;
            mx = fmaxf(mx, p[j][t]);
        }
        for (int t = 0; t <= nb; t++) { p[j][t] = expf(p[j][t] - mx); sum += p[j][t]; }
        for (int t = 0; t <= nb; t++) p[j][t] /= sum;
    }
    const int i0 = c * CH;
    float in[CH];
    for (int j = 0; j < nout; j++) {
        const int jj = nq ? (nq == 1 ? 0 : j) : -1;
        for (int i = 0; i < CH; i++) {
            if (jj < 0) { in[i] = b->cur[i0 + i]; continue; }
            float acc = 0.0f;
            for (int t = 0; t < nb; t++) acc += p[jj][t] * b->bnorm[(size_t)t * E + i0 + i];
            in[i] = acc + p[jj][nb] * (b->cur[i0 + i] * inv_c);
        }
        for (int i = 0; i < CH; i++) xo[j][i0 + i] = in[i] * wn[j][i0 + i];
        b->stB[(size_t)j * nch + c] = dotf(in, in, CH);
    }
    return inv_c;
}

static int act_q8 = -1, trunk_q8, wo_q8, wo_al;

/* Dynamic tasks within a group: one counter per sweep; a phase of n tasks hands out claims
 * cb .. cb + n - 1 and every thread stops at its first claim past them, so the next phase
 * (after a barrier) starts at cb + n + group size. Which thread runs a task never changes
 * its arithmetic. */
static inline long claim(IkFlag *c, uint64_t cb)
{
    return (long)(__atomic_fetch_add(&c->v, 1, __ATOMIC_RELAXED) - cb);
}

/* Tasks of weight w after weight base, out of wsum split over n threads: the first of the
 * cnt tasks whose start falls in thread r's share (r = n: cnt) */
static inline long wfirst(long wsum, long base, long w, int n, int r, long cnt)
{
    const long num = wsum * r - base * n, den = w * n;
    const long i = num <= 0 ? 0 : (num + den - 1) / den;
    return i < cnt ? i : cnt;
}

void ik_run_jobs(const Job *j, int n, int T, const Me *me)
{
    const int g = me->g;
    size_t total = 0;
    for (int i = 0; i < n; i++) total += (size_t)ik_mat_rows(j[i].w, g) * j[i].w->rb;
    const size_t lo = total * (size_t)me->r / (size_t)me->n, hi = total * (size_t)(me->r + 1) / (size_t)me->n;
    size_t base = 0;
    for (int i = 0; i < n; i++) {
        const IkMat *w = j[i].w;
        const int nr = ik_mat_rows(w, g);
        const size_t sz = (size_t)nr * w->rb;
        if (base + sz > lo && base < hi) {
            const long r0 = lo <= base ? 0 : (long)((lo - base + w->rb - 1) / w->rb);
            long r1 = hi >= base + sz ? nr : (long)((hi - base + w->rb - 1) / w->rb);
            if (r1 > nr) r1 = nr;
            const unsigned char *W = w->gp[g] + (size_t)j[i].e * nr * w->rb;
            float *y[IK_MAXT];
            for (int t = 0; t < T; t++) y[t] = j[i].Y[t] + w->lo[g];
            if (r0 < r1) {
                if (j[i].XQ) ik_rows_q8_P(w->type, y, j[i].XQ, j[i].XD, T, W, w->in, (int)r0, (int)r1);
                else ik_rows_P(w->type, y, j[i].X, T, W, w->in, (int)r0, (int)r1);
                if (j[i].sc)
                    for (int t = 0; t < T; t++)
                        if (j[i].sc[t] != 1.0f) for (long r = r0; r < r1; r++) y[t][r] *= j[i].sc[t];
            }
        }
        base += sz;
    }
}

void ik_gather(IkFlag *flag, float *const *buf, const int *lo, const int *hi, int nseg, int stride,
               uint64_t seq, const Me *me)
{
    const int G = ik_g.ng, g = me->g;
    if (G == 1 || sync_off) return;
    if (me->r == 0) __atomic_store_n(&flag[g].v, seq, __ATOMIC_RELEASE);
    long tot = 0;
    for (int h = 0; h < G; h++) if (h != g) tot += (long)(hi[h] - lo[h]) * nseg;
    const long a = tot * me->r / me->n, bnd = tot * (me->r + 1) / me->n;
    long base = 0;
    for (int h = 0; h < G && base < bnd; h++) {
        if (h == g) continue;
        const long n = (long)(hi[h] - lo[h]) * nseg;
        if (base + n > a) {
            while ((int64_t)(__atomic_load_n(&flag[h].v, __ATOMIC_ACQUIRE) - seq) < 0) __builtin_ia32_pause();
            const float *src = buf[h];
            float *d = buf[g];
            const long x0 = a > base ? a - base : 0, x1 = bnd < base + n ? bnd - base : n;
            const int len = hi[h] - lo[h];
            for (long x = x0; x < x1;) {
                const long j = x / len, o = x % len, c = (len - o) < (x1 - x) ? (len - o) : (x1 - x);
                const size_t at = (size_t)j * stride + lo[h] + o;
                memcpy(d + at, src + at, sizeof(float) * (size_t)c);
                x += c;
            }
        }
        base += n;
    }
    gsync(me);
}

void ik_gather_v(IkFlag *flag, IkFlag *arrive, uint64_t target, const IkGSeg *sg, int ns, uint64_t seq,
                 const Me *me)
{
    const int G = ik_g.ng, g = me->g;
    if (sync_off) return;
    if (G == 1) { gsync(me); return; }
    if (__atomic_add_fetch(&arrive[g].v, 1, __ATOMIC_ACQ_REL) == target)
        __atomic_store_n(&flag[g].v, seq, __ATOMIC_RELEASE);
    long tot = 0;
    for (int i = 0; i < ns; i++)
        for (int h = 0; h < G; h++) if (h != g) tot += (long)(sg[i].hi[h] - sg[i].lo[h]) * sg[i].nseg;
    const long a = tot * me->r / me->n, bnd = tot * (me->r + 1) / me->n;
    long base = 0;
    for (int i = 0; i < ns && base < bnd; i++)
        for (int h = 0; h < G && base < bnd; h++) {
            if (h == g) continue;
            const IkGSeg *s = &sg[i];
            const long n = (long)(s->hi[h] - s->lo[h]) * s->nseg;
            if (base + n > a && n > 0) {
                while ((int64_t)(__atomic_load_n(&flag[h].v, __ATOMIC_ACQUIRE) - seq) < 0) __builtin_ia32_pause();
                const float *src = s->buf[h];
                float *d = s->buf[g];
                const long x0 = a > base ? a - base : 0, x1 = bnd < base + n ? bnd - base : n;
                const int len = s->hi[h] - s->lo[h];
                for (long x = x0; x < x1;) {
                    const long j = x / len, o = x % len, c = (len - o) < (x1 - x) ? (len - o) : (x1 - x);
                    const size_t at = (size_t)j * s->stride + s->lo[h] + o;
                    memcpy(d + at, src + at, sizeof(float) * (size_t)c);
                    x += c;
                }
            }
            base += n;
        }
    gsync(me);
}

/* the target's gathers: kind k of GBuf fields (boff), all groups' replicas, no barrier before */
static void gather_a(IkState *s, int k, int ns, const size_t *boff, const int *const *lo, const int *const *hi,
                     const int *nseg, const int *stride, uint64_t seq, uint64_t target, const Me *me)
{
    float *buf[4][IK_MAXG];
    IkGSeg sg[4];
    for (int i = 0; i < ns; i++) {
        for (int h = 0; h < ik_g.ng; h++) buf[i][h] = *(float *const *)((const char *)&s->gb[h] + boff[i]);
        sg[i] = (IkGSeg){ buf[i], lo[i], hi[i], nseg[i], stride[i] };
    }
    ik_gather_v(s->flag[k], s->arr, target, sg, ns, seq, me);
}

static inline void clip_vec(float *x, int n, float t)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / fmaxf(sqrtf(ss), t);
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * t;
}

/* causal short conv of channels [c0, c1) at position pos (residual included); the inputs of
 * earlier positions come from bx[p - pb] for p >= pb (the current sweep's tokens; bx NULL:
 * none), else from a ring (slot p % NR, stride floats apart, zero before 0); dyn adds
 * per-head taps; y and x are indexed from c0, bx rows by channel */
static void conv_ring(float *y, const float *x, const float *w, const float *ring, size_t stride, int pos,
                      const float *const *bx, int pb, const float *dyn, int cph, int NC, int c0, int c1)
{
    const float sc = 1.0f / sqrtf((float)((dyn ? 2 : 1) * NC + 1));
    float win[16];
    for (int c = c0; c < c1; c++) {
        for (int k = 0; k < NC - 1; k++) {
            const int p = pos - (NC - 1) + k;
            win[k] = p < 0 ? 0.0f : bx && p >= pb ? bx[p - pb][c] : ring[(size_t)(p % NR) * stride + c];
        }
        win[NC - 1] = x[c - c0];
        float acc = 0.0f;
        for (int k = 0; k < NC; k++) acc += win[k] * w[(size_t)c * NC + k];
        if (dyn) {
            const float *d = dyn + (size_t)(c / cph) * NC;
            for (int lag = 0; lag < NC; lag++) acc += win[NC - 1 - lag] * d[lag];
        }
        y[c - c0] = (x[c - c0] + acc) * sc;
    }
}

/* INK_PROF: every thread accumulates, per phase, its work (since its last release) and its
 * wait in the group barrier or gather that ends the phase; TICK charges work only. */
#define TICK(ph) do { if (ik_prof_on) { const double t_ = ik_now(); ik_prof_work[tid][ph] += t_ - tp_; tp_ = t_; } } while (0)
#define SYNC(ph) do { if (ik_prof_on) { const double t_ = ik_now(); ik_prof_work[tid][ph] += t_ - tp_; gsync(&me); \
                      tp_ = ik_now(); ik_prof_wait[tid][ph] += tp_ - t_; } else gsync(&me); } while (0)
/* a gather straight after this thread's writes (no barrier before): GATHERA(ph, kind, field, lo, hi, nseg, stride) */
#define GATHERA(ph, k, f, lo_, hi_, ns_, st_) do { const size_t bo_[1] = { OFF(f) }; const int *l_[1] = { lo_ }, *h_[1] = { hi_ }; \
                      const int n_[1] = { ns_ }, s_[1] = { st_ }; GATHERV(ph, k, 1, bo_, l_, h_, n_, s_); } while (0)
#define GATHERV(ph, k, nb_, bo, l, h, nsg_, st) do { if (ik_prof_on) { const double t_ = ik_now(); ik_prof_work[tid][ph] += t_ - tp_; tp_ = t_; } \
                      const double t_ = ik_prof_on ? ik_now() : 0; narr++; \
                      gather_a(s, k, nb_, bo, l, h, nsg_, st, seq++, (uint64_t)narr * me.n, &me); \
                      if (ik_prof_on) { tp_ = ik_now(); ik_prof_wait[tid][ph] += tp_ - t_; } } while (0)
#define OFF(field) offsetof(GBuf, field)

/* K and V of kv head kh at position p from token view b: conv over the position ring (inputs of
 * positions >= pb from bk / bv: the current sweep's), clip / norm; stored in the cache slot
 * and the raw inputs in the ring */
static void kv_at(const IkModel *m, const IkLayer *l, int g, const GBuf *b, float *ring, float *kc, float *vc,
                  int p, int slot, int kh, int kl, int nkvd, const float *const *bk, const float *const *bv, int pb,
                  float *kcur, float *vcur)
{
    const int D = m->D, KVD = m->KV * D, NC = m->NC, c0 = kh * D;
    conv_ring(kcur, b->kr + c0, IK_P(m, g, l->k_conv), ring, 2 * (size_t)KVD, p, bk, pb, l->swa ? NULL : b->kdyn, D, NC, c0, c0 + D);
    conv_ring(vcur, b->vr + c0, IK_P(m, g, l->v_conv), ring + KVD, 2 * (size_t)KVD, p, bv, pb, l->swa ? NULL : b->vdyn, D, NC, c0, c0 + D);
    clip_vec(kcur, D, m->qk_clip);
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += vcur[i] * vcur[i];
    const float iv = 1.0f / sqrtf(ss / (float)D + m->eps);
    for (int i = 0; i < D; i++) vcur[i] *= iv;
    memcpy(kc + (size_t)slot * nkvd + (size_t)kl * D, kcur, sizeof(float) * D);
    memcpy(vc + (size_t)slot * nkvd + (size_t)kl * D, vcur, sizeof(float) * D);
    memcpy(ring + (size_t)(p % NR) * 2 * KVD + c0, b->kr + c0, sizeof(float) * D);
    memcpy(ring + (size_t)(p % NR) * 2 * KVD + KVD + c0, b->vr + c0, sizeof(float) * D);
}

/* ------------------------------------------------------------------ forward */
int ik_forward_n(const IkModel *m, IkState *s, const int *tok, int T, float *const *lrow,
                 float *taps, const int *tap_l, int ntap_l)
{
    const int E = m->E, H = m->H, KV = m->KV, D = m->D, R = m->R, NC = m->NC, F = m->F, K = m->K;
    const int KVD = KV * D, HD = H * D, pos = s->pos, gq = H / KV, nch = E / CH, ach = K * F / CH, G = ik_g.ng;
    if (T < 1 || T > IK_MAXT || pos + T > s->ctx) return -1;
    for (int t = 0; t < T; t++) if (tok[t] < 0 || tok[t] >= m->nvp) return -1;
    if (gq > IK_MAXGQ || D > 256 || R > 64 || K > IK_MAX_TOPK) return -1;
    if (act_q8 < 0) {
        const char *e = getenv("INK_EXPERT_Q8");
        act_q8 = e && atoi(e) > 0 && ik_have_q8(m->layer[0].gate_up.type);
        sync_off = getenv("INK_SYNC_OFF") && atoi(getenv("INK_SYNC_OFF")) > 0;
        trunk_q8 = getenv("INK_TRUNK_Q8") && atoi(getenv("INK_TRUNK_Q8")) > 0;
        /* INK_WO_Q8=0: the attention output stays fp32 into wo. wo_al: every group's heads are
         * whole 256-blocks, so each block is quantized by its merger and exchanged as int8 */
        wo_q8 = !(getenv("INK_WO_Q8") && atoi(getenv("INK_WO_Q8")) == 0) && HD % CH == 0;
        wo_al = CH % D == 0;
        for (int g = 0; g < G; g++) if ((m->h0[g] * D) % CH || (m->h1[g] * D) % CH) wo_al = 0;
    }
    float tau[IK_MAXT];
    for (int t = 0; t < T; t++) tau[t] = 1.0f + m->alpha * logf(fmaxf(1.0f, (float)(pos + t + 1) * (1.0f / m->floor_)));
    int wt[IK_MAXT], nw = 0;
    for (int t = 0; t < T; t++) if (lrow && lrow[t]) wt[nw++] = t;
    const int ntap = ntap_l + 1;
    int tapi[m->L];
    for (int il = 0; il < m->L; il++) tapi[il] = -1;
    for (int i = 0; taps && i < ntap_l; i++) if (tap_l[i] >= 0 && tap_l[i] < m->L) tapi[tap_l[i]] = i;
    /* slices of the row-split matrices, by group */
    int elo[IK_MAXG], ehi[IK_MAXG], qlo[IK_MAXG], qhi[IK_MAXG], nlo[IK_MAXG], nhi[IK_MAXG], flo[IK_MAXG], fhi[IK_MAXG];
    for (int g = 0; g < G; g++) {
        elo[g] = m->layer[0].wo.lo[g]; ehi[g] = m->layer[0].wo.hi[g];
        qlo[g] = m->h0[g] * D; qhi[g] = m->h1[g] * D;
        nlo[g] = m->layer[0].router.lo[g]; nhi[g] = m->layer[0].router.hi[g];
        flo[g] = m->layer[0].gate_up.lo[g]; fhi[g] = m->layer[0].gate_up.hi[g];
    }
    const uint64_t seq0 = ++s->step * 1024;
    for (int g = 0; g < G; g++) s->cnt[g].v = s->arr[g].v = 0;

#pragma omp parallel
    {
        const int tid = ik_tid();
        const Me me = { ik_g.grp[tid], ik_g.rank[tid], ik_g.nth[ik_g.grp[tid]] };
        const int g = me.g;
        IkFlag *cnt = &s->cnt[g];
        uint64_t cb = 0;
        int narr = 0;
        GBuf bt[IK_MAXT];
        for (int t = 0; t < T; t++) bt[t] = tview(s, g, t);
        const GBuf *b = &bt[0];              /* the token-independent buffers */
        double tp_ = ik_prof_on ? ik_now() : 0;
        uint64_t seq = seq0;
        int nb = 0;
        float inv_c[IK_MAXT];
        for (int t = 0; t < T; t++) inv_c[t] = 1.0f;
        const int kv0 = m->kv0[g], nkg = m->kv1[g] - kv0, nkvd = nkg * D, nhg = m->h1[g] - m->h0[g];
#define P(p) IK_P(m, g, p)
        /* embedding: own chunks of the row, |x|^2 partials; then the norm and layer 0's stats */
        for (int x = 0; x < T * nch; x++)
            if (own(x, T * nch, &me)) {
                const int t = x / nch, c = x % nch;
                ik_dequant(m->embd.type, m->embd.gp[0] + (size_t)tok[t] * m->embd.rb + (size_t)c * (m->embd.rb / nch), bt[t].o + c * CH, CH);
                bt[t].stB[c] = dotf(bt[t].o + c * CH, bt[t].o + c * CH, CH);
            }
        gsync(&me);
        for (int x = 0; x < T * nch; x++)
            if (own(x, T * nch, &me)) {
                const int t = x / nch, c = x % nch;
                GBuf *v = &bt[t];
                const float inv = 1.0f / sqrtf(red(v->stB, 0, nch) / (float)E + m->eps);
                const float *wn = P(m->embd_norm);
                for (int i = c * CH; i < (c + 1) * CH; i++) v->cur[i] = v->o[i] * inv * wn[i];
                stats_chunk(v, E, nch, c, P(m->layer[0].attn_res_q), m->layer[0].n_attn_q, 0);
            }
        SYNC(IKP_EMBED);

        for (int il = 0; il < m->L; il++) {
            const IkLayer *l = &m->layer[il];
            float *ring2 = b->ring2 + (size_t)il * NR * 2 * E;
            /* DSpark target features: the layer input (the partial block), from group 0 */
            if (tapi[il] >= 0 && g == 0)
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        memcpy(taps + ((size_t)t * ntap + tapi[il]) * E + c * CH, bt[t].cur + c * CH, sizeof(float) * CH);
                    }
            /* ---- attention inputs: depth mix over the blocks with the input norms folded in */
            const int nout = l->swa ? 1 : 3;
            {
                const float *wn[3] = { P(l->swa ? l->attn_norm : l->q_norm), P(l->k_norm), P(l->v_norm) };
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        GBuf *v = &bt[t];
                        float *xo[3] = { v->xq, v->xk, v->xv };
                        inv_c[t] = mix_chunk(v, E, nch, c, P(l->attn_res_q), l->n_attn_q, nb, nout, wn, xo);
                        if (trunk_q8)
                            for (int j = 0; j < nout; j++)
                                ik_quant_x(v->xq8 + (size_t)j * E + c * CH, v->dxq + (size_t)j * nch + c, xo[j] + c * CH, CH);
                    }
            }
            SYNC(IKP_MIX);
            const int jk = l->swa ? 0 : 1, jv = l->swa ? 0 : 2;
            /* ---- projections of this group's heads */
            {
                float inv[3][IK_MAXT];
                const float *X[3][IK_MAXT];
                const int8_t *XQ8[3][IK_MAXT];
                const float *DQ[3][IK_MAXT];
                float *Y[8][IK_MAXT];
                for (int t = 0; t < T; t++) {
                    GBuf *v = &bt[t];
                    for (int j = 0; j < 3; j++) {
                        inv[j][t] = j < nout ? 1.0f / sqrtf(red(v->stB, j, nch) / (float)E + m->eps) : 1.0f;
                        XQ8[j][t] = v->xq8 + (size_t)j * E;
                        DQ[j][t] = v->dxq + (size_t)j * nch;
                    }
                    X[0][t] = v->xq; X[1][t] = l->swa ? v->xq : v->xk; X[2][t] = l->swa ? v->xq : v->xv;
                    Y[0][t] = v->q; Y[1][t] = v->gate; Y[2][t] = v->kr; Y[3][t] = v->vr;
                    Y[4][t] = v->rel; Y[5][t] = v->sink; Y[6][t] = v->kdyn; Y[7][t] = v->vdyn;
                }
#define XQ(w, j) (trunk_q8 && ik_have_q8((w).type) ? XQ8[j] : NULL)
                Job jb[8] = {
                    { &l->wq, 0, X[0], XQ(l->wq, 0), DQ[0], Y[0], inv[0] }, { &l->wgate, 0, X[0], XQ(l->wgate, 0), DQ[0], Y[1], inv[0] },
                    { &l->wk, 0, X[1], XQ(l->wk, jk), DQ[jk], Y[2], inv[jk] }, { &l->wv, 0, X[2], XQ(l->wv, jv), DQ[jv], Y[3], inv[jv] },
                    { &l->wrel, 0, X[0], XQ(l->wrel, 0), DQ[0], Y[4], inv[0] }, { &l->wsink, 0, X[0], XQ(l->wsink, 0), DQ[0], Y[5], inv[0] },
                    { &l->wkcp, 0, X[1], XQ(l->wkcp, jk), DQ[jk], Y[6], inv[jk] }, { &l->wvcp, 0, X[2], XQ(l->wvcp, jv), DQ[jv], Y[7], inv[jv] } };
#undef XQ
                ik_run_jobs(jb, l->swa ? 6 : 8, T, &me);
            }
            SYNC(IKP_PROJ);
            /* ---- attention of this group's q heads in tasks (kv head, token, chunk of positions)
             * over all the group's threads: a task streams its kv head's K/V once for every group
             * q head sharing it and leaves per head the chunk's max, exp-sum and exp-weighted V
             * sum. Chunks are multiples of s->ach positions, widened so a span has at most ACK
             * of them (a function of the position only, never of thread or token count). One
             * token: the task holding pos forms the kv head's K/V there (kv_at); other tasks read
             * only earlier slots. Several tokens: their K/V are formed first, in position order. */
            int ck0t[IK_MAXT], nckt[IK_MAXT], j0t[IK_MAXT];
            long pcht[IK_MAXT], off[IK_MAXT + 1];
            off[0] = 0;
            for (int t = 0; t < T; t++) {
                const int p = pos + t;
                j0t[t] = l->swa && p + 1 > m->n_swa ? p + 1 - m->n_swa : 0;
                const long span = p - j0t[t] + 1;
                pcht[t] = s->ach > 0 ? s->ach * ((span + (long)s->ach * ACK - 1) / ((long)s->ach * ACK)) : p + 1;
                ck0t[t] = (int)(j0t[t] / pcht[t]);
                nckt[t] = (int)(p / pcht[t]) - ck0t[t] + 1;
                off[t + 1] = off[t] + nckt[t];
            }
            float *kvr = b->kvring + (size_t)il * NR * 2 * KVD;
            const int cap = s->cap[il];
            if (T > 1) {
                const float *bk[IK_MAXT], *bv[IK_MAXT];
                for (int t = 0; t < T; t++) { bk[t] = bt[t].kr; bv[t] = bt[t].vr; }
                for (int x = 0; x < nkg * T; x++)
                    if (own(x, nkg * T, &me)) {
                        const int kl = x / T, t = x % T;
                        float kcur[256], vcur[256];
                        kv_at(m, l, g, &bt[t], kvr, b->kc[il], b->vc[il], pos + t, (pos + t) % cap, kv0 + kl, kl, nkvd,
                              bk, bv, pos, kcur, vcur);
                    }
                SYNC(IKP_QKV);
            }
            {
                const float ksc = 1.0f / sqrtf((float)D);
                const float *rbias = P(l->rel_bias), *qc = P(l->q_clip), *rc = P(l->rel_clip);
                /* a task costs about the number of group q heads its kv head serves */
                long wsum = 0, wkv[IK_MAXG * 8];
                for (int kl = 0; kl < nkg; kl++) {
                    const int kh = kv0 + kl, ha = kh * gq > m->h0[g] ? kh * gq : m->h0[g];
                    wkv[kl] = ((kh + 1) * gq < m->h1[g] ? (kh + 1) * gq : m->h1[g]) - ha;
                    wsum += wkv[kl] * off[T];
                }
                for (long kq = 0, wb = 0; kq < nkg; wb += wkv[kq] * off[T], kq++)
                for (long x = kq * off[T] + wfirst(wsum, wb, wkv[kq], me.n, me.r, off[T]),
                          xe = kq * off[T] + wfirst(wsum, wb, wkv[kq], me.n, me.r + 1, off[T]); x < xe; x++) {
                    const int kl = (int)(x / off[T]);
                    const long rem = x % off[T];
                    int t = 0;
                    while (rem >= off[t + 1]) t++;
                    const GBuf *v = &bt[t];
                    const int p = pos + t, j0 = j0t[t], ck = ck0t[t] + (int)(rem - off[t]), kh = kv0 + kl;
                    const long pch = pcht[t];
                    const int ha = kh * gq > m->h0[g] ? kh * gq : m->h0[g];
                    const int nq = ((kh + 1) * gq < m->h1[g] ? (kh + 1) * gq : m->h1[g]) - ha;
                    const int ja = ck * pch > j0 ? (int)(ck * pch) : j0, jb = ck * pch + pch - 1 < p ? (int)(ck * pch + pch - 1) : p;
                    float qv[IK_MAXGQ][256], rv[IK_MAXGQ][64], mx[IK_MAXGQ], sum[IK_MAXGQ], acc[IK_MAXGQ][256];
                    for (int q = 0; q < nq; q++) {
                        const int h = ha + q;
                        for (int i = 0; i < D; i++) qv[q][i] = v->q[(size_t)h * D + i] * qc[(size_t)h * D + i];
                        clip_vec(qv[q], D, m->qk_clip);
                        for (int i = 0; i < R; i++) rv[q][i] = v->rel[(size_t)h * R + i] * rc[(size_t)h * R + i];
                        clip_vec(rv[q], R, m->rel_clip);
                        if (!l->swa) {
                            for (int i = 0; i < D; i++) qv[q][i] *= tau[t];
                            for (int i = 0; i < R; i++) rv[q][i] *= tau[t];
                        }
                        mx[q] = -INFINITY; sum[q] = 0.0f;
                        for (int i = 0; i < D; i++) acc[q][i] = 0.0f;
                    }
                    float kcur[256], vcur[256];
                    const int fused = T == 1 && jb == p;
                    if (fused) kv_at(m, l, g, v, kvr, b->kc[il], b->vc[il], p, p % cap, kh, kl, nkvd, NULL, NULL, 0, kcur, vcur);
                    /* online softmax over sub-blocks of 32 positions */
                    for (int jt = ja; jt <= jb; jt += 32) {
                        const int je = jt + 31 < jb ? jt + 31 : jb;
                        float sv[IK_MAXGQ][32];
                        for (int j = jt; j <= je; j++) {
                            const int dist = p - j;
                            const float *kj = fused && j == p ? kcur : b->kc[il] + (size_t)(j % cap) * nkvd + (size_t)kl * D;
                            const float *rb = dist < l->ext ? rbias + (size_t)dist * R : NULL;
                            for (int q = 0; q < nq; q++) {
                                float bb = 0.0f;
                                if (rb) for (int i = 0; i < R; i++) bb += rv[q][i] * rb[i];
                                sv[q][j - jt] = dotf(qv[q], kj, D) * ksc + (bb - v->sink[ha + q]);
                            }
                        }
                        for (int q = 0; q < nq; q++) {
                            float bm = mx[q];
                            for (int j = 0; j <= je - jt; j++) bm = fmaxf(bm, sv[q][j]);
                            if (bm > mx[q]) {
                                const float f = expf(mx[q] - bm);
                                sum[q] *= f;
                                for (int i = 0; i < D; i++) acc[q][i] *= f;
                                mx[q] = bm;
                            }
                            for (int j = 0; j <= je - jt; j++) { sv[q][j] = expf(sv[q][j] - mx[q]); sum[q] += sv[q][j]; }
                        }
                        for (int j = jt; j <= je; j++) {
                            const float *vj = fused && j == p ? vcur : b->vc[il] + (size_t)(j % cap) * nkvd + (size_t)kl * D;
                            for (int q = 0; q < nq; q++) {
                                const float pj = sv[q][j - jt];
                                for (int i = 0; i < D; i++) acc[q][i] += pj * vj[i];
                            }
                        }
                    }
                    for (int q = 0; q < nq; q++) {
                        float *pp = b->apart + (((size_t)(ha + q - m->h0[g]) * IK_MAXT + t) * (ACK + 1) + (ck - ck0t[t])) * (D + 2);
                        pp[0] = mx[q];
                        pp[1] = sum[q];
                        memcpy(pp + 2, acc[q], sizeof(float) * D);
                    }
                }
            }
            SYNC(IKP_QKV);
            /* ---- merge each (head, token)'s chunks in chunk order with the zero sink logit; gate.
             * int8 wo: items are (256-block of heads, token), the block quantized by its merger */
            const int woq = trunk_q8 && wo_q8 && ik_have_q8(l->wo.type), hpb = woq && wo_al ? CH / D : 1;
            for (int hx = 0; hx < nhg / hpb * T; hx++)
                if (own(hx, nhg / hpb * T, &me))
                for (int hh = hx / T * hpb, t = hx % T; hh < (hx / T + 1) * hpb; hh++) {
                    const int h = m->h0[g] + hh;
                    const float *pp = b->apart + ((size_t)hh * IK_MAXT + t) * (ACK + 1) * (D + 2);
                    float mxa = 0.0f;
                    for (int c = 0; c < nckt[t]; c++) mxa = fmaxf(mxa, pp[(size_t)c * (D + 2)]);
                    float sa = expf(-mxa), *ah = bt[t].att + (size_t)h * D;
                    for (int i = 0; i < D; i++) ah[i] = 0.0f;
                    for (int c = 0; c < nckt[t]; c++) {
                        const float *pc = pp + (size_t)c * (D + 2), f = expf(pc[0] - mxa);
                        sa += pc[1] * f;
                        for (int i = 0; i < D; i++) ah[i] += pc[2 + i] * f;
                    }
                    const float iv = 1.0f / sa;
                    for (int i = 0; i < D; i++) ah[i] *= iv * sigm(bt[t].gate[(size_t)h * D + i]);
                    if (woq && wo_al && hh % hpb == hpb - 1) {
                        const int a0 = (h + 1 - hpb) * D;
                        ik_quant_x((int8_t *)bt[t].attq + a0, bt[t].atts + a0 / CH, bt[t].att + a0, CH);
                    }
                }
            if (woq && wo_al) {
                int alo[IK_MAXG], ahi[IK_MAXG], slo[IK_MAXG], shi[IK_MAXG];
                for (int h = 0; h < G; h++) {
                    alo[h] = qlo[h] / 4; ahi[h] = qhi[h] / 4;
                    slo[h] = qlo[h] / CH; shi[h] = qhi[h] / CH;
                }
                const size_t bo[2] = { OFF(attq), OFF(atts) };
                const int *lo2[2] = { alo, slo }, *hi2[2] = { ahi, shi }, ns2[2] = { T, T }, st2[2] = { HD / 4, HD / CH };
                GATHERV(IKP_ATTN, GA_ATQ, 2, bo, lo2, hi2, ns2, st2);
            } else {
                GATHERA(IKP_ATTN, GA_ATT, att, qlo, qhi, T, HD);
                if (woq) {
                    for (int x = 0; x < T * (HD / CH); x++)
                        if (own(x, T * (HD / CH), &me)) {
                            const int t = x / (HD / CH), c = x % (HD / CH);
                            ik_quant_x((int8_t *)bt[t].attq + c * CH, bt[t].atts + c, bt[t].att + c * CH, CH);
                        }
                    SYNC(IKP_ATTN);
                }
            }
            {
                const float *X[IK_MAXT], *XD[IK_MAXT];
                const int8_t *XQ[IK_MAXT];
                float *Y[IK_MAXT];
                for (int t = 0; t < T; t++) { X[t] = bt[t].att; XQ[t] = (const int8_t *)bt[t].attq; XD[t] = bt[t].atts; Y[t] = bt[t].o; }
                Job jb[1] = { { &l->wo, 0, X, woq ? XQ : NULL, XD, Y, NULL } };
                ik_run_jobs(jb, 1, T, &me);
            }
            GATHERA(IKP_WO, GA_O, o, elo, ehi, T, E);
            /* post conv; a new block starts at every bs-th layer (its normalized copy from the
             * attention mix's 1/rms), else residual add; then the MoE mix's statistics */
            {
                const int newblk = il % m->bs == 0;
                const float *bx[IK_MAXT];
                for (int t = 0; t < T; t++) bx[t] = bt[t].o;
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        GBuf *v = &bt[t];
                        const int i0 = c * CH;
                        conv_ring(v->h + i0, v->o + i0, P(l->post_conv), ring2, 2 * (size_t)E, pos + t, bx, pos, NULL, 1, NC, i0, i0 + CH);
                        memcpy(ring2 + (size_t)((pos + t) % NR) * 2 * E + i0, v->o + i0, sizeof(float) * CH);
                        float *bk = v->blk + (size_t)nb * E, *bn = v->bnorm + (size_t)nb * E;
                        for (int i = i0; i < i0 + CH; i++) {
                            if (newblk) { bk[i] = v->cur[i]; bn[i] = v->cur[i] * inv_c[t]; v->cur[i] = v->h[i]; }
                            else v->cur[i] += v->h[i];
                        }
                        stats_chunk(v, E, nch, c, P(l->ffn_res_q), 1, nb + newblk);
                    }
                nb += newblk;
            }
            SYNC(IKP_OUT);
            /* ---- MoE input: depth mix with the norm folded in; int8 copy per chunk */
            {
                const float *wn[1] = { P(l->ffn_norm) };
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        GBuf *v = &bt[t];
                        float *xo[1] = { v->h };
                        mix_chunk(v, E, nch, c, P(l->ffn_res_q), 1, nb, 1, wn, xo);
                        if (act_q8) ik_quant_x(v->xqq + c * CH, v->xqd + c, v->h + c * CH, CH);
                    }
            }
            SYNC(IKP_FMIX);
            float inv_f[IK_MAXT];
            for (int t = 0; t < T; t++) inv_f[t] = 1.0f / sqrtf(red(bt[t].stB, 0, nch) / (float)E + m->eps);
            /* router: rows of this group's expert slice split over its threads; the thread that
             * computes a logit also turns it into the sigmoid score, so the gathered replica holds
             * scores and the top-k below needs no exponentials */
            {
                const IkMat *w = &l->router;
                const int nr = ik_mat_rows(w, g), r0 = (int)((long)nr * me.r / me.n), r1 = (int)((long)nr * (me.r + 1) / me.n);
                const float *X[IK_MAXT];
                float *Y[IK_MAXT];
                for (int t = 0; t < T; t++) { X[t] = bt[t].h; Y[t] = bt[t].rlog + w->lo[g]; }
                if (r0 < r1) ik_rows_P(w->type, Y, X, T, w->gp[g], w->in, r0, r1);
                for (int t = 0; t < T; t++)
                    for (int r = r0; r < r1; r++) {
                        if (inv_f[t] != 1.0f) Y[t][r] *= inv_f[t];
                        Y[t][r] = sigm(Y[t][r]);
                    }
            }
            GATHERA(IKP_ROUTER, GA_RLOG, rlog, nlo, nhi, T, m->NE);
            /* ---- top-k on score + bias over the local replica; normalized weights x scale; then
             * the union of the tokens' experts, each with its tokens and their slots */
            int sel[IK_MAXT][IK_MAX_TOPK], nU = 0;
            float wsel[IK_MAXT][IK_MAX_TOPK];
            int ue[IK_MAXT * IK_MAX_TOPK], un[IK_MAXT * IK_MAX_TOPK];
            unsigned char utok[IK_MAXT * IK_MAX_TOPK][IK_MAXT], uslot[IK_MAXT * IK_MAX_TOPK][IK_MAXT];
            {
                const float *pb = P(l->probs_b);
                for (int t = 0; t < T; t++) {
                    const float *rl = bt[t].rlog;
                    float best[IK_MAX_TOPK];
                    for (int k = 0; k < K; k++) { sel[t][k] = -1; best[k] = -INFINITY; }
                    for (int e = 0; e < m->NE; e++) {
                        const float v = rl[e] + (pb ? pb[e] : 0.0f);
                        if (v <= best[K - 1]) continue;
                        int k = K - 1;
                        while (k > 0 && v > best[k - 1]) { best[k] = best[k - 1]; sel[t][k] = sel[t][k - 1]; k--; }
                        best[k] = v; sel[t][k] = e;
                    }
                    float wsum = 0.0f;
                    for (int k = 0; k < K; k++) { wsel[t][k] = rl[sel[t][k]]; wsum += wsel[t][k]; }
                    wsum += 1e-20f;
                    for (int k = 0; k < K; k++) wsel[t][k] = wsel[t][k] / wsum * m->wscale;
                    for (int k = 0; k < K; k++) {
                        int u = 0;
                        while (u < nU && ue[u] != sel[t][k]) u++;
                        if (u == nU) { ue[nU] = sel[t][k]; un[nU++] = 0; }
                        utok[u][un[u]] = (unsigned char)t;
                        uslot[u][un[u]++] = (unsigned char)k;
                    }
                }
            }
            TICK(IKP_TOPK);
            /* ---- gate/up pairs of this group's f range for every expert of the union, each read
             * once for its tokens; SiTU by the thread that computed them. One token: contiguous
             * byte shares (long streams). A sweep: tasks (expert, 32 pairs) claimed dynamically,
             * as an expert's cost grows with the tokens that chose it. */
            {
                const IkMat *w = &l->gate_up;
                const int q8 = act_q8 && ik_have_q8(w->type), np = w->hi[g] - w->lo[g], nbp = (np + 31) / 32;
                const long ntask = (long)nU * nbp, tot = (long)nU * np;
                long x = T == 1 ? tot * me.r / me.n : 0;
                const long z = T == 1 ? tot * (me.r + 1) / me.n : 0;
                for (;;) {
                    int u, pa, pb;
                    if (T == 1) {
                        if (x >= z) break;
                        u = (int)(x / np); pa = (int)(x % np);
                        pb = pa + 64 < np ? pa + 64 : np;
                        if (pb - pa > z - x) pb = pa + (int)(z - x);
                        x += pb - pa;
                    } else {
                        const long c = claim(cnt, cb);
                        if (c >= ntask) break;
                        if (c < 0) continue;
                        u = (int)(c / nbp); pa = (int)(c % nbp) * 32;
                        pb = pa + 32 < np ? pa + 32 : np;
                    }
                    const int nt = un[u];
                    const unsigned char *Wa = w->gp[g] + ((size_t)ue[u] * 2 * np + (size_t)2 * pa) * w->rb;
                    float gu[IK_MAXT][2 * 64], *Yp[IK_MAXT];
                    const float *Xp[IK_MAXT], *DXp[IK_MAXT];
                    const int8_t *XQp[IK_MAXT];
                    for (int i = 0; i < nt; i++) {
                        const GBuf *v = &bt[utok[u][i]];
                        Yp[i] = gu[i]; Xp[i] = v->h; XQp[i] = v->xqq; DXp[i] = v->xqd;
                    }
                    if (q8) ik_rows_q8_P(w->type, Yp, XQp, DXp, nt, Wa, w->in, 0, 2 * (pb - pa));
                    else ik_rows_P(w->type, Yp, Xp, nt, Wa, w->in, 0, 2 * (pb - pa));
                    for (int i = 0; i < nt; i++) {
                        const int t = utok[u][i];
                        float *ac = bt[t].act + (size_t)uslot[u][i] * F + w->lo[g];
                        for (int p = pa; p < pb; p++) {
                            const float gt = gu[i][2 * (p - pa)] * inv_f[t];
                            float up = gu[i][2 * (p - pa) + 1] * inv_f[t];
                            if (m->lbeta > 0) up = m->lbeta * tanhf(up / m->lbeta);
                            ac[p] = m->beta * tanhf(gt / m->beta) * sigm(gt) * up;
                        }
                    }
                }
                if (T > 1) cb += ntask + me.n;
            }
            GATHERA(IKP_ACT, GA_ACT, act, flo, fhi, T * K, F);
            if (act_q8 && ik_have_q8(l->down.type)) {
                for (int a = 0; a < T * ach; a++)
                    if (own(a, T * ach, &me)) {
                        GBuf *v = &bt[a / ach];
                        const int aa = a % ach;
                        ik_quant_x(v->actq + (size_t)aa * CH, v->actd + aa, v->act + (size_t)aa * CH, CH);
                    }
                SYNC(IKP_ACT);
            }
            /* ---- down rows of this group's E slice, each expert of the union read once for its
             * tokens; the weighted sum over every token's K experts fused, in slot order */
            {
                const IkMat *w = &l->down;
                const int q8 = act_q8 && ik_have_q8(w->type), nr = w->hi[g] - w->lo[g], nbk = F / IK_QK;
                const int r0 = (int)((long)nr * me.r / me.n), r1 = (int)((long)nr * (me.r + 1) / me.n);
                float yk[IK_MAXT][IK_MAX_TOPK][32];
                for (int ra = r0; ra < r1; ra += 32) {
                    const int rb = ra + 32 < r1 ? ra + 32 : r1;
                    for (int u = 0; u < nU; u++) {
                        const unsigned char *W = w->gp[g] + ((size_t)ue[u] * nr + ra) * w->rb;
                        float *Yp[IK_MAXT];
                        const float *Xp[IK_MAXT], *DXp[IK_MAXT];
                        const int8_t *XQp[IK_MAXT];
                        for (int i = 0; i < un[u]; i++) {
                            const GBuf *v = &bt[utok[u][i]];
                            const int k = uslot[u][i];
                            Yp[i] = yk[utok[u][i]][k];
                            Xp[i] = v->act + (size_t)k * F; XQp[i] = v->actq + (size_t)k * F; DXp[i] = v->actd + (size_t)k * nbk;
                        }
                        if (q8) ik_rows_q8_P(w->type, Yp, XQp, DXp, un[u], W, w->in, 0, rb - ra);
                        else ik_rows_P(w->type, Yp, Xp, un[u], W, w->in, 0, rb - ra);
                    }
                    for (int t = 0; t < T; t++)
                        for (int i = 0; i < rb - ra; i++) {
                            float acc = 0.0f;
                            for (int k = 0; k < K; k++) acc += wsel[t][k] * yk[t][k][i];
                            bt[t].ysum[w->lo[g] + ra + i] = acc;
                        }
                }
            }
            GATHERA(IKP_EXP_DOWN, GA_Y, ysum, elo, ehi, T, E);
            /* post conv, residual; then the next depth mix's statistics */
            {
                const int last = il + 1 == m->L;
                const float *nq_q = P(last ? m->out_res_q : m->layer[il + 1].attn_res_q);
                const int nq = last ? 1 : m->layer[il + 1].n_attn_q;
                const float *bx[IK_MAXT];
                for (int t = 0; t < T; t++) bx[t] = bt[t].ysum;
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        GBuf *v = &bt[t];
                        const int i0 = c * CH;
                        conv_ring(v->h + i0, v->ysum + i0, P(l->ffn_conv), ring2 + E, 2 * (size_t)E, pos + t, bx, pos, NULL, 1, NC, i0, i0 + CH);
                        memcpy(ring2 + (size_t)((pos + t) % NR) * 2 * E + E + i0, v->ysum + i0, sizeof(float) * CH);
                        for (int i = i0; i < i0 + CH; i++) v->cur[i] += v->h[i];
                        stats_chunk(v, E, nch, c, nq_q, nq, nb);
                    }
            }
            SYNC(IKP_FFN_OUT);
        }
        /* ---- output: depth mix with the norm folded in (the last DSpark feature is its normed
         * value); lm_head rows of this group for the wanted tokens, soft cap */
        if (nw > 0 || taps) {
            const float *wn[1] = { P(m->out_norm) };
            for (int x = 0; x < T * nch; x++)
                if (own(x, T * nch, &me)) {
                    const int t = x / nch, c = x % nch;
                    GBuf *v = &bt[t];
                    float *xo[1] = { v->h };
                    mix_chunk(v, E, nch, c, P(m->out_res_q), 1, nb, 1, wn, xo);
                    if (trunk_q8) ik_quant_x(v->xq8 + c * CH, v->dxq + c, v->h + c * CH, CH);
                }
            SYNC(IKP_HEAD);
            float inv_o[IK_MAXT];
            for (int t = 0; t < T; t++) inv_o[t] = 1.0f / sqrtf(red(bt[t].stB, 0, nch) / (float)E + m->eps);
            if (taps && g == 0)
                for (int x = 0; x < T * nch; x++)
                    if (own(x, T * nch, &me)) {
                        const int t = x / nch, c = x % nch;
                        float *d = taps + ((size_t)t * ntap + ntap_l) * E;
                        for (int i = c * CH; i < (c + 1) * CH; i++) d[i] = bt[t].h[i] * inv_o[t];
                    }
            if (nw > 0) {
                const float *X[IK_MAXT], *DX[IK_MAXT];
                const int8_t *XQ8[IK_MAXT];
                float *Y[IK_MAXT], sc[IK_MAXT];
                for (int i = 0; i < nw; i++) {
                    const GBuf *v = &bt[wt[i]];
                    X[i] = v->h; XQ8[i] = v->xq8; DX[i] = v->dxq; Y[i] = lrow[wt[i]]; sc[i] = inv_o[wt[i]];
                }
                Job jb[1] = { { &m->out, 0, X, trunk_q8 && ik_have_q8(m->out.type) ? XQ8 : NULL, DX, Y, sc } };
                ik_run_jobs(jb, 1, nw, &me);
                SYNC(IKP_HEAD);
                if (m->cap > 0) {
                    const int v0 = m->out.lo[g], v1 = m->out.hi[g] < m->nv ? m->out.hi[g] : m->nv;
                    for (int i = 0; i < nw; i++) {
                        float *lg = lrow[wt[i]];
                        for (int j = v0 + me.r; j < v1; j += me.n) lg[j] = m->cap * tanhf(lg[j] / m->cap);
                    }
                }
            }
            TICK(IKP_HEAD);
        }
#undef P
    }
    s->pos += T;
    return 0;
}

const float *ik_forward(const IkModel *m, IkState *s, int token, int want_logits)
{
    float *row = want_logits ? s->logits : NULL;
    if (ik_forward_n(m, s, &token, 1, &row, NULL, NULL, 0) != 0) return NULL;
    return want_logits ? s->logits : NULL;
}

void ik_argmax_rows(float *const *rows, int T, int n, int *out)
{
    float bv[IK_PROF_MAXT][IK_MAXT];
    int bi[IK_PROF_MAXT][IK_MAXT], nth = 1;
#pragma omp parallel
    {
        const int t = ik_tid(), p = omp_get_num_threads();
        if (t == 0) nth = p;
        const int a = (int)((long)n * t / p), z = (int)((long)n * (t + 1) / p);
        for (int r = 0; r < T; r++) {
            const float *x = rows[r];
            int b = a;
            for (int i = a + 1; i < z; i++) if (x[i] > x[b]) b = i;
            bv[t][r] = a < z ? x[b] : -INFINITY;
            bi[t][r] = b;
        }
    }
    for (int r = 0; r < T; r++) {
        int b = bi[0][r];
        float v = bv[0][r];
        for (int t = 1; t < nth; t++) if (bv[t][r] > v) { v = bv[t][r]; b = bi[t][r]; }
        out[r] = b;
    }
}
