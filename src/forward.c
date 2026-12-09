/* SPDX-License-Identifier: Apache-2.0 */
/* forward.c - decode state and the one-token forward step, tensor parallel over the thread
 * groups (one per NUMA node; the Kimi K3 TP-per-SNC layout inside one process).
 *
 * Every group keeps its own node-local replica of the activations, conv history and the KV
 * cache of its kv heads, and synchronizes only within itself (ik_group_barrier). Group g
 * computes q heads [h0, h1) end to end (projections, conv, clips, attention) and a share of
 * the rows of every other matrix. Five gathers per layer move the sliced results between
 * groups: attention output, o, router logits, SiTU activations, MoE output. A gather is a
 * ready flag per group (sequence-numbered, no node-wide barrier) and one pull of every
 * other group's slice into the local replica.
 *
 * Elementwise work runs on 256-element chunks owned by one thread of the group; every
 * reduction is a sum of per-chunk partials in chunk order. Rows, chunks and heads do not
 * change any arithmetic, so the output is bit-identical for any thread or group count.
 * The executable spec is tools/ink2_ref.py (validated against llama.cpp's inkling2 graph). */
#define _GNU_SOURCE

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gq.h"
#include "ink2.h"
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

#define CH 256
#define ACK 256          /* most attention chunks per head and position */
#define IK_MAXGQ 8       /* q heads per kv head */
#define NGATH 5
enum { GA_ATT, GA_O, GA_RLOG, GA_ACT, GA_Y };

typedef struct {
    float *cur, *blk, *bnorm, *xq, *xk, *xv, *q, *gate, *kr, *vr, *rel, *sink, *kdyn, *vdyn;
    float *att, *o, *h, *rlog, *act, *ysum, *stA, *stB, *apart, *hist;
    float *kvring;                       /* [L][NC][2 * KVD]: raw K, V inputs at position p in slot p % NC */
    int8_t *xqq, *actq, *xq8;            /* xq8: [3][E] int8 projection inputs (INK_TRUNK_Q8) */
    float *xqd, *actd, *dxq;             /* dxq: [3][E / 256] */
    float **kc, **vc;                    /* [L] -> [cap][(kv1 - kv0) * D]: this group's kv heads */
} GBuf;

typedef struct { uint64_t v; char pad[56]; } Flag;

struct IkState {
    int ctx, pos, chist, slack;
    int ach;                             /* attention chunk granule (positions); 0: unsplit */
    int *cap;                            /* KV slots per layer */
    GBuf gb[IK_MAXG];
    float *logits;
    uint64_t step;
    size_t nhist, nring;                 /* floats of the non-positional state per group */
    float *snap[IK_SNAPS][IK_MAXG];
    int snap_pos[IK_SNAPS];
    Flag flag[NGATH][IK_MAXG] __attribute__((aligned(64)));
};

int ik_state_pos(const IkState *s) { return s->pos; }
int ik_state_ctx(const IkState *s) { return s->ctx; }
int ik_state_swa_slack(const IkState *s) { return s->slack; }

void ik_state_reset(IkState *s)
{
    for (int g = 0; g < ik_g.ng; g++) {
        memset(s->gb[g].hist, 0, sizeof(float) * s->nhist);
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
        memcpy(s->snap[k][g], s->gb[g].hist, sizeof(float) * s->nhist);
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
        memcpy(s->gb[g].hist, s->snap[k][g], sizeof(float) * s->nhist);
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
    const size_t napart = (size_t)nhg * (ACK + 1) * (m->D + 2);
    s->chist = 2 * KVD + 2 * E;
    s->nhist = (size_t)L * s->chist * (m->NC - 1);
    s->nring = (size_t)L * m->NC * 2 * KVD;
    s->cap = (int *)calloc((size_t)L, sizeof(int));
    for (int il = 0; il < L; il++) {
        const long sw = (long)m->n_swa + swa_slack;
        s->cap[il] = m->layer[il].swa && sw < ctx ? (int)sw : ctx;
    }
    s->logits = (float *)ik_alloc_node(sizeof(float) * (size_t)m->nvp, -1);
    for (int g = 0; g < ik_g.ng; g++) {
        GBuf *b = &s->gb[g];
        const size_t nkvd = (size_t)(m->kv1[g] - m->kv0[g]) * m->D;
        size_t kvb = 0;
        for (int il = 0; il < L; il++) kvb += 2 * ((size_t)s->cap[il] * nkvd * 4 + 64);
        const size_t fl = (size_t)E * (2 * IK_MAX_BLOCKS + 8) + (size_t)HD * 3 + (size_t)KVD * 2 + (size_t)m->R * m->H +
                          m->H + 2 * (size_t)m->NC * m->KV + m->NE + 2 * (size_t)m->K * m->F +
                          (size_t)(1 + 3 * (IK_MAX_BLOCKS + 1)) * nch + 3 * (size_t)nch +
                          napart + (size_t)L * s->chist * (m->NC - 1) + (size_t)m->K * m->F / CH + nch;
        Arena a = { NULL, 0, fl * 4 + kvb + (size_t)E + (size_t)m->K * m->F + (size_t)64 * 64 + 2 * (size_t)L * sizeof(float *) +
                             (size_t)L * m->NC * 2 * KVD * 4 + 3 * (size_t)E + 3 * (size_t)nch * 4 + 4096 };
        a.p = (char *)ik_alloc_node(a.cap, ik_g.node[g]);
        memset(a.p, 0, a.cap);
#define FA(n) ((float *)bump(&a, sizeof(float) * (size_t)(n)))
        b->cur = FA(E); b->blk = FA((size_t)IK_MAX_BLOCKS * E); b->bnorm = FA((size_t)IK_MAX_BLOCKS * E);
        b->xq = FA(E); b->xk = FA(E); b->xv = FA(E); b->o = FA(E); b->h = FA(E); b->ysum = FA(E);
        b->q = FA(HD); b->gate = FA(HD); b->att = FA(HD); b->kr = FA(KVD); b->vr = FA(KVD);
        b->rel = FA((size_t)m->R * m->H); b->sink = FA(m->H);
        b->kdyn = FA((size_t)m->NC * m->KV); b->vdyn = FA((size_t)m->NC * m->KV);
        b->rlog = FA(m->NE); b->act = FA((size_t)m->K * m->F);
        b->stA = FA((size_t)(1 + 3 * (IK_MAX_BLOCKS + 1)) * nch); b->stB = FA(3 * (size_t)nch);
        b->apart = FA(napart);
        b->hist = FA((size_t)L * s->chist * (m->NC - 1));
        b->xqd = FA(nch); b->actd = FA((size_t)m->K * m->F / CH);
        b->xqq = (int8_t *)bump(&a, (size_t)E);
        b->actq = (int8_t *)bump(&a, (size_t)m->K * m->F);
        b->xq8 = (int8_t *)bump(&a, 3 * (size_t)E);
        b->dxq = FA(3 * (size_t)nch);
        b->kvring = FA((size_t)L * m->NC * 2 * KVD);
        b->kc = (float **)bump(&a, (size_t)L * sizeof(float *));
        b->vc = (float **)bump(&a, (size_t)L * sizeof(float *));
        for (int il = 0; il < L; il++) {
            b->kc[il] = FA((size_t)s->cap[il] * nkvd);
            b->vc[il] = FA((size_t)s->cap[il] * nkvd);
        }
#undef FA
        if (!b->vc || !b->vc[L - 1]) { fprintf(stderr, "ink2: state arena too small\n"); return NULL; }
    }
    return s;
}

void ik_state_free(IkState *s)
{
    (void)s;   /* process lifetime */
}

/* ------------------------------------------------------------------ helpers */
/* deterministic dot: the GEMV lane scheme, n % 64 == 0 */
static float dotf(const float *a, const float *b, int n)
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

static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* team position of the calling thread */
typedef struct { int g, r, n; } Me;

/* INK_SYNC_OFF=1: timing experiment only (wrong results): no group barriers, no gathers */
static int sync_off;
static inline void gsync(const Me *me) { if (!sync_off) ik_group_barrier(me->g, me->r, me->n); }
static inline int own(int c, int nch, const Me *me) { return (int)((long)c * me->n / nch) == me->r; }

static inline float red(const float *st, int s, int nch)
{
    float a = 0.0f;
    for (int c = 0; c < nch; c++) a += st[(size_t)s * nch + c];
    return a;
}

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

/* GEMV jobs over the group's slices: thread r of the group computes the rows whose first
 * byte lies in its share of the slices' bytes; outputs land at y[lo + local row], times sc. */
typedef struct { const IkMat *w; int e; const float *x; const int8_t *xq; const float *xd; float *y; float sc; } Job;

static int act_q8 = -1, trunk_q8;

static void run_jobs(const Job *j, int n, const Me *me)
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
            float *y = j[i].y + w->lo[g];
            if (r0 < r1) {
                if (j[i].xq) ik_rows_q8(w->type, y, j[i].xq, j[i].xd, W, w->in, (int)r0, (int)r1);
                else ik_rows(w->type, y, j[i].x, W, w->in, (int)r0, (int)r1);
                if (j[i].sc != 1.0f) for (long r = r0; r < r1; r++) y[r] *= j[i].sc;
            }
        }
        base += sz;
    }
}

/* Gather kind k: this group's slice of every segment is complete (callers gsync first);
 * publish it, then pull the other groups' slices of buf (nseg segments [lo + j*stride,
 * hi + j*stride)) from their replicas into ours, and gsync. */
static void gather(IkState *s, int k, size_t boff, const int *lo, const int *hi, int nseg, int stride,
                   uint64_t seq, const Me *me)
{
    const int G = ik_g.ng, g = me->g;
    if (G == 1 || sync_off) return;
    if (me->r == 0) __atomic_store_n(&s->flag[k][g].v, seq, __ATOMIC_RELEASE);
    long tot = 0;
    for (int h = 0; h < G; h++) if (h != g) tot += (long)(hi[h] - lo[h]) * nseg;
    const long a = tot * me->r / me->n, bnd = tot * (me->r + 1) / me->n;
    long base = 0;
    for (int h = 0; h < G && base < bnd; h++) {
        if (h == g) continue;
        const long n = (long)(hi[h] - lo[h]) * nseg;
        if (base + n > a) {
            while ((int64_t)(__atomic_load_n(&s->flag[k][h].v, __ATOMIC_ACQUIRE) - seq) < 0) __builtin_ia32_pause();
            const float *src = *(float *const *)((const char *)&s->gb[h] + boff);
            float *d = *(float *const *)((const char *)&s->gb[g] + boff);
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

/* causal short conv of channels [c0, c1) with the layer history; dyn adds per-head taps */
static void conv_ch(float *y, const float *x, const float *w, float *hist, const float *dyn, int cph,
                    int NC, int c0, int c1)
{
    const float sc = 1.0f / sqrtf((float)((dyn ? 2 : 1) * NC + 1));
    float win[16];
    for (int c = c0; c < c1; c++) {
        float *hc = hist + (size_t)c * (NC - 1);
        for (int k = 0; k < NC - 1; k++) win[k] = hc[k];
        win[NC - 1] = x[c];
        float acc = 0.0f;
        for (int k = 0; k < NC; k++) acc += win[k] * w[(size_t)c * NC + k];
        if (dyn) {
            const float *d = dyn + (size_t)(c / cph) * NC;
            for (int lag = 0; lag < NC; lag++) acc += win[NC - 1 - lag] * d[lag];
        }
        for (int k = 0; k < NC - 1; k++) hc[k] = win[k + 1];
        y[c] = (x[c] + acc) * sc;
    }
}

static inline void clip_vec(float *x, int n, float t)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / fmaxf(sqrtf(ss), t);
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * t;
}

/* conv_ch's arithmetic for channels [c0, c1) of one position, the inputs of earlier
 * positions read from a ring (slot p % NC, stride floats apart) instead of a shifted history;
 * y and x are indexed from c0 */
static void conv_ring(float *y, const float *x, const float *w, const float *ring, size_t stride, int pos,
                      const float *dyn, int cph, int NC, int c0, int c1)
{
    const float sc = 1.0f / sqrtf((float)((dyn ? 2 : 1) * NC + 1));
    float win[16];
    for (int c = c0; c < c1; c++) {
        for (int k = 0; k < NC - 1; k++) {
            const int p = pos - (NC - 1) + k;
            win[k] = p < 0 ? 0.0f : ring[(size_t)(p % NC) * stride + c];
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
#define GATHER(ph, ...) do { const double t_ = ik_prof_on ? ik_now() : 0; gather(s, __VA_ARGS__, seq++, &me); \
                      if (ik_prof_on) { tp_ = ik_now(); ik_prof_wait[tid][ph] += tp_ - t_; } } while (0)
#define OFF(field) offsetof(GBuf, field)

/* ------------------------------------------------------------------ forward */
const float *ik_forward(const IkModel *m, IkState *s, int token, int want_logits)
{
    const int E = m->E, H = m->H, KV = m->KV, D = m->D, R = m->R, NC = m->NC, F = m->F, K = m->K;
    const int KVD = KV * D, pos = s->pos, gq = H / KV, nch = E / CH, ach = K * F / CH, G = ik_g.ng;
    if (pos >= s->ctx || token < 0 || token >= m->nvp) return NULL;
    if (gq > IK_MAXGQ || D > 256 || R > 64) return NULL;
    if (act_q8 < 0) {
        const char *e = getenv("INK_EXPERT_Q8");
        act_q8 = e && atoi(e) > 0 && ik_have_q8(m->layer[0].gate_up.type);
        sync_off = getenv("INK_SYNC_OFF") && atoi(getenv("INK_SYNC_OFF")) > 0;
        trunk_q8 = getenv("INK_TRUNK_Q8") && atoi(getenv("INK_TRUNK_Q8")) > 0;
    }
    const float tau = 1.0f + m->alpha * logf(fmaxf(1.0f, (float)(pos + 1) * (1.0f / m->floor_)));
    /* slices of the row-split matrices, by group */
    int elo[IK_MAXG], ehi[IK_MAXG], qlo[IK_MAXG], qhi[IK_MAXG], nlo[IK_MAXG], nhi[IK_MAXG], flo[IK_MAXG], fhi[IK_MAXG];
    for (int g = 0; g < G; g++) {
        elo[g] = m->layer[0].wo.lo[g]; ehi[g] = m->layer[0].wo.hi[g];
        qlo[g] = m->h0[g] * D; qhi[g] = m->h1[g] * D;
        nlo[g] = m->layer[0].router.lo[g]; nhi[g] = m->layer[0].router.hi[g];
        flo[g] = m->layer[0].gate_up.lo[g]; fhi[g] = m->layer[0].gate_up.hi[g];
    }
    const uint64_t seq0 = ++s->step * 256;

#pragma omp parallel
    {
        const int tid = ik_tid();
        const Me me = { ik_g.grp[tid], ik_g.rank[tid], ik_g.nth[ik_g.grp[tid]] };
        const int g = me.g;
        GBuf *b = &s->gb[g];
        double tp_ = ik_prof_on ? ik_now() : 0;
        uint64_t seq = seq0;
        int nb = 0;
        float inv_c = 1.0f;
        const int kv0 = m->kv0[g], nkvd = (m->kv1[g] - kv0) * D;
#define P(p) IK_P(m, g, p)
        /* embedding: own chunks of the row, |x|^2 partials; then the norm and layer 0's stats */
        for (int c = 0; c < nch; c++)
            if (own(c, nch, &me)) {
                ik_dequant(m->embd.type, m->embd.gp[0] + (size_t)token * m->embd.rb + (size_t)c * (m->embd.rb / nch), b->o + c * CH, CH);
                b->stB[c] = dotf(b->o + c * CH, b->o + c * CH, CH);
            }
        gsync(&me);
        for (int c = 0; c < nch; c++)
            if (own(c, nch, &me)) {
                const float inv = 1.0f / sqrtf(red(b->stB, 0, nch) / (float)E + m->eps);
                const float *wn = P(m->embd_norm);
                for (int i = c * CH; i < (c + 1) * CH; i++) b->cur[i] = b->o[i] * inv * wn[i];
                stats_chunk(b, E, nch, c, P(m->layer[0].attn_res_q), m->layer[0].n_attn_q, 0);
            }
        SYNC(IKP_EMBED);

        for (int il = 0; il < m->L; il++) {
            const IkLayer *l = &m->layer[il];
            float *hist = b->hist + (size_t)il * s->chist * (NC - 1);
            /* ---- attention inputs: depth mix over the blocks with the input norms folded in */
            const int nout = l->swa ? 1 : 3;
            {
                const float *wn[3] = { P(l->swa ? l->attn_norm : l->q_norm), P(l->k_norm), P(l->v_norm) };
                float *xo[3] = { b->xq, b->xk, b->xv };
                for (int c = 0; c < nch; c++)
                    if (own(c, nch, &me)) {
                        inv_c = mix_chunk(b, E, nch, c, P(l->attn_res_q), l->n_attn_q, nb, nout, wn, xo);
                        if (trunk_q8)
                            for (int j = 0; j < nout; j++)
                                ik_quant_x(b->xq8 + (size_t)j * E + c * CH, b->dxq + (size_t)j * nch + c, xo[j] + c * CH, CH);
                    }
            }
            SYNC(IKP_MIX);
            float inv[3];
            for (int j = 0; j < nout; j++) inv[j] = 1.0f / sqrtf(red(b->stB, j, nch) / (float)E + m->eps);
            const int jk = l->swa ? 0 : 1, jv = l->swa ? 0 : 2;
            const float *xk = l->swa ? b->xq : b->xk, *xv = l->swa ? b->xq : b->xv;
            const float ik_ = inv[jk], iv_ = inv[jv];
            /* ---- projections of this group's heads */
            {
#define XQ(w, j) (trunk_q8 && ik_have_q8((w).type) ? b->xq8 + (size_t)(j) * E : NULL)
                const float *dq = b->dxq;
                Job jb[8] = {
                    { &l->wq, 0, b->xq, XQ(l->wq, 0), dq, b->q, inv[0] }, { &l->wgate, 0, b->xq, XQ(l->wgate, 0), dq, b->gate, inv[0] },
                    { &l->wk, 0, xk, XQ(l->wk, jk), dq + jk * nch, b->kr, ik_ }, { &l->wv, 0, xv, XQ(l->wv, jv), dq + jv * nch, b->vr, iv_ },
                    { &l->wrel, 0, b->xq, XQ(l->wrel, 0), dq, b->rel, inv[0] }, { &l->wsink, 0, b->xq, XQ(l->wsink, 0), dq, b->sink, inv[0] },
                    { &l->wkcp, 0, xk, XQ(l->wkcp, jk), dq + jk * nch, b->kdyn, ik_ }, { &l->wvcp, 0, xv, XQ(l->wvcp, jv), dq + jv * nch, b->vdyn, iv_ } };
#undef XQ
                run_jobs(jb, l->swa ? 6 : 8, &me);
            }
            SYNC(IKP_PROJ);
            /* ---- attention of this group's q heads in tasks (kv head, chunk of positions) over all
             * the group's threads: a task streams its kv head's K/V once for every group q head
             * sharing it and leaves per head the chunk's max, exp-sum and exp-weighted V sum.
             * Chunks are multiples of s->ach positions, widened so a span has at most ACK of them
             * (a function of pos only, never of the thread count). The task holding pos forms the
             * kv head's K/V at pos (conv over the position ring, clip / norm), stores them in the
             * cache and the raw inputs in the ring; other tasks read only earlier slots. */
            const int j0 = l->swa && pos + 1 > m->n_swa ? pos + 1 - m->n_swa : 0;
            const long span = pos - j0 + 1;
            const long pch = s->ach > 0 ? s->ach * ((span + (long)s->ach * ACK - 1) / ((long)s->ach * ACK)) : pos + 1;
            const int ck0 = (int)(j0 / pch), nckl = (int)(pos / pch) - ck0 + 1, nhg = m->h1[g] - m->h0[g];
            {
                const float ksc = 1.0f / sqrtf((float)D);
                const float *rbias = P(l->rel_bias), *qc = P(l->q_clip), *rc = P(l->rel_clip);
                float *ring = b->kvring + (size_t)il * NC * 2 * KVD;
                const int slot = pos % s->cap[il], cap = s->cap[il];
                const long ntask = (long)(m->kv1[g] - kv0) * nckl;
                for (long t = ntask * me.r / me.n; t < ntask * (me.r + 1) / me.n; t++) {
                    const int kl = (int)(t / nckl), ck = ck0 + (int)(t % nckl), kh = kv0 + kl, c0 = kh * D;
                    const int ha = kh * gq > m->h0[g] ? kh * gq : m->h0[g];
                    const int nq = ((kh + 1) * gq < m->h1[g] ? (kh + 1) * gq : m->h1[g]) - ha;
                    const int ja = ck * pch > j0 ? (int)(ck * pch) : j0, jb = ck * pch + pch - 1 < pos ? (int)(ck * pch + pch - 1) : pos;
                    float qv[IK_MAXGQ][256], rv[IK_MAXGQ][64], mx[IK_MAXGQ], sum[IK_MAXGQ], acc[IK_MAXGQ][256];
                    for (int q = 0; q < nq; q++) {
                        const int h = ha + q;
                        for (int i = 0; i < D; i++) qv[q][i] = b->q[(size_t)h * D + i] * qc[(size_t)h * D + i];
                        clip_vec(qv[q], D, m->qk_clip);
                        for (int i = 0; i < R; i++) rv[q][i] = b->rel[(size_t)h * R + i] * rc[(size_t)h * R + i];
                        clip_vec(rv[q], R, m->rel_clip);
                        if (!l->swa) {
                            for (int i = 0; i < D; i++) qv[q][i] *= tau;
                            for (int i = 0; i < R; i++) rv[q][i] *= tau;
                        }
                        mx[q] = -INFINITY; sum[q] = 0.0f;
                        for (int i = 0; i < D; i++) acc[q][i] = 0.0f;
                    }
                    float kcur[256], vcur[256];
                    if (jb == pos) {
                        conv_ring(kcur, b->kr + c0, P(l->k_conv), ring, 2 * (size_t)KVD, pos, l->swa ? NULL : b->kdyn, D, NC, c0, c0 + D);
                        conv_ring(vcur, b->vr + c0, P(l->v_conv), ring + KVD, 2 * (size_t)KVD, pos, l->swa ? NULL : b->vdyn, D, NC, c0, c0 + D);
                        clip_vec(kcur, D, m->qk_clip);
                        float ss = 0.0f;
                        for (int i = 0; i < D; i++) ss += vcur[i] * vcur[i];
                        const float iv = 1.0f / sqrtf(ss / (float)D + m->eps);
                        for (int i = 0; i < D; i++) vcur[i] *= iv;
                        memcpy(b->kc[il] + (size_t)slot * nkvd + (size_t)kl * D, kcur, sizeof(float) * D);
                        memcpy(b->vc[il] + (size_t)slot * nkvd + (size_t)kl * D, vcur, sizeof(float) * D);
                        memcpy(ring + (size_t)(pos % NC) * 2 * KVD + c0, b->kr + c0, sizeof(float) * D);
                        memcpy(ring + (size_t)(pos % NC) * 2 * KVD + KVD + c0, b->vr + c0, sizeof(float) * D);
                    }
                    /* online softmax over sub-blocks of 32 positions */
                    for (int jt = ja; jt <= jb; jt += 32) {
                        const int je = jt + 31 < jb ? jt + 31 : jb;
                        float sv[IK_MAXGQ][32];
                        for (int j = jt; j <= je; j++) {
                            const int dist = pos - j;
                            const float *kj = j == pos ? kcur : b->kc[il] + (size_t)(j % cap) * nkvd + (size_t)kl * D;
                            const float *rb = dist < l->ext ? rbias + (size_t)dist * R : NULL;
                            for (int q = 0; q < nq; q++) {
                                float bb = 0.0f;
                                if (rb) for (int i = 0; i < R; i++) bb += rv[q][i] * rb[i];
                                sv[q][j - jt] = dotf(qv[q], kj, D) * ksc + (bb - b->sink[ha + q]);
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
                            const float *vj = j == pos ? vcur : b->vc[il] + (size_t)(j % cap) * nkvd + (size_t)kl * D;
                            for (int q = 0; q < nq; q++) {
                                const float pj = sv[q][j - jt];
                                for (int i = 0; i < D; i++) acc[q][i] += pj * vj[i];
                            }
                        }
                    }
                    for (int q = 0; q < nq; q++) {
                        float *pp = b->apart + ((size_t)(ha + q - m->h0[g]) * (ACK + 1) + (ck - ck0)) * (D + 2);
                        pp[0] = mx[q];
                        pp[1] = sum[q];
                        memcpy(pp + 2, acc[q], sizeof(float) * D);
                    }
                }
            }
            SYNC(IKP_QKV);
            /* ---- merge each head's chunks in chunk order with the zero sink logit; output gate */
            for (int hh = 0; hh < nhg; hh++)
                if (own(hh, nhg, &me)) {
                    const int h = m->h0[g] + hh;
                    const float *pp = b->apart + (size_t)hh * (ACK + 1) * (D + 2);
                    float mxa = 0.0f;
                    for (int c = 0; c < nckl; c++) mxa = fmaxf(mxa, pp[(size_t)c * (D + 2)]);
                    float sa = expf(-mxa), *ah = b->att + (size_t)h * D;
                    for (int i = 0; i < D; i++) ah[i] = 0.0f;
                    for (int c = 0; c < nckl; c++) {
                        const float *pc = pp + (size_t)c * (D + 2), f = expf(pc[0] - mxa);
                        sa += pc[1] * f;
                        for (int i = 0; i < D; i++) ah[i] += pc[2 + i] * f;
                    }
                    const float iv = 1.0f / sa;
                    for (int i = 0; i < D; i++) ah[i] *= iv * sigm(b->gate[(size_t)h * D + i]);
                }
            SYNC(IKP_ATTN);
            GATHER(IKP_ATTN, GA_ATT, OFF(att), qlo, qhi, 1, 0);
            {
                Job jb[1] = { { &l->wo, 0, b->att, NULL, NULL, b->o, 1.0f } };
                run_jobs(jb, 1, &me);
            }
            SYNC(IKP_WO);
            GATHER(IKP_WO, GA_O, OFF(o), elo, ehi, 1, 0);
            /* post conv; a new block starts at every bs-th layer (its normalized copy from the
             * attention mix's 1/rms), else residual add; then the MoE mix's statistics */
            {
                const int newblk = il % m->bs == 0;
                for (int c = 0; c < nch; c++)
                    if (own(c, nch, &me)) {
                        const int i0 = c * CH;
                        conv_ch(b->h, b->o, P(l->post_conv), hist + (size_t)2 * KVD * (NC - 1), NULL, 1, NC, i0, i0 + CH);
                        float *bk = b->blk + (size_t)nb * E, *bn = b->bnorm + (size_t)nb * E;
                        for (int i = i0; i < i0 + CH; i++) {
                            if (newblk) { bk[i] = b->cur[i]; bn[i] = b->cur[i] * inv_c; b->cur[i] = b->h[i]; }
                            else b->cur[i] += b->h[i];
                        }
                        stats_chunk(b, E, nch, c, P(l->ffn_res_q), 1, nb + newblk);
                    }
                nb += newblk;
            }
            SYNC(IKP_OUT);
            /* ---- MoE input: depth mix with the norm folded in; int8 copy per chunk */
            {
                const float *wn[1] = { P(l->ffn_norm) };
                float *xo[1] = { b->h };
                for (int c = 0; c < nch; c++)
                    if (own(c, nch, &me)) {
                        mix_chunk(b, E, nch, c, P(l->ffn_res_q), 1, nb, 1, wn, xo);
                        if (act_q8) ik_quant_x(b->xqq + c * CH, b->xqd + c, b->h + c * CH, CH);
                    }
            }
            SYNC(IKP_FMIX);
            const float inv_f = 1.0f / sqrtf(red(b->stB, 0, nch) / (float)E + m->eps);
            {
                Job jb[1] = { { &l->router, 0, b->h, NULL, NULL, b->rlog, inv_f } };
                run_jobs(jb, 1, &me);
            }
            SYNC(IKP_ROUTER);
            GATHER(IKP_ROUTER, GA_RLOG, OFF(rlog), nlo, nhi, 1, 0);
            /* ---- top-k on score + bias over the local replica; normalized weights x scale */
            int sel[IK_MAX_TOPK];
            float wsel[IK_MAX_TOPK];
            {
                const float *pb = P(l->probs_b);
                float best[IK_MAX_TOPK];
                for (int k = 0; k < K; k++) { sel[k] = -1; best[k] = -INFINITY; }
                for (int e = 0; e < m->NE; e++) {
                    const float v = sigm(b->rlog[e]) + (pb ? pb[e] : 0.0f);
                    if (v <= best[K - 1]) continue;
                    int k = K - 1;
                    while (k > 0 && v > best[k - 1]) { best[k] = best[k - 1]; sel[k] = sel[k - 1]; k--; }
                    best[k] = v; sel[k] = e;
                }
                float wsum = 0.0f;
                for (int k = 0; k < K; k++) { wsel[k] = sigm(b->rlog[sel[k]]); wsum += wsel[k]; }
                wsum += 1e-20f;
                for (int k = 0; k < K; k++) wsel[k] = wsel[k] / wsum * m->wscale;
            }
            TICK(IKP_TOPK);
            /* ---- gate/up pairs of this group's f range, SiTU by the thread that computed them */
            {
                const IkMat *w = &l->gate_up;
                const int q8 = act_q8 && ik_have_q8(w->type), np = w->hi[g] - w->lo[g];
                const long tot = (long)K * np, a = tot * me.r / me.n, z = tot * (me.r + 1) / me.n;
                for (long x = a; x < z;) {
                    const int k = (int)(x / np), p0 = (int)(x % np);
                    const int p1 = (z - x) < (np - p0) ? p0 + (int)(z - x) : np;
                    const unsigned char *W = w->gp[g] + (size_t)sel[k] * 2 * np * w->rb;
                    float gu[2 * 64];
                    for (int pa = p0; pa < p1; pa += 64) {
                        const int pb = pa + 64 < p1 ? pa + 64 : p1;
                        const unsigned char *Wa = W + (size_t)2 * pa * w->rb;
                        if (q8) ik_rows_q8(w->type, gu, b->xqq, b->xqd, Wa, w->in, 0, 2 * (pb - pa));
                        else ik_rows(w->type, gu, b->h, Wa, w->in, 0, 2 * (pb - pa));
                        for (int p = pa; p < pb; p++) {
                            const float gt = gu[2 * (p - pa)] * inv_f;
                            float up = gu[2 * (p - pa) + 1] * inv_f;
                            if (m->lbeta > 0) up = m->lbeta * tanhf(up / m->lbeta);
                            b->act[(size_t)k * F + w->lo[g] + p] = m->beta * tanhf(gt / m->beta) * sigm(gt) * up;
                        }
                    }
                    x += p1 - p0;
                }
            }
            SYNC(IKP_EXP_UP);
            GATHER(IKP_ACT, GA_ACT, OFF(act), flo, fhi, K, F);
            if (act_q8 && ik_have_q8(l->down.type)) {
                for (int a = 0; a < ach; a++)
                    if (own(a, ach, &me)) ik_quant_x(b->actq + (size_t)a * CH, b->actd + a, b->act + (size_t)a * CH, CH);
                SYNC(IKP_ACT);
            }
            /* ---- down rows of this group's E slice, the weighted sum over the K experts fused */
            {
                const IkMat *w = &l->down;
                const int q8 = act_q8 && ik_have_q8(w->type), nr = w->hi[g] - w->lo[g], nbk = F / IK_QK;
                const int r0 = (int)((long)nr * me.r / me.n), r1 = (int)((long)nr * (me.r + 1) / me.n);
                float yk[IK_MAX_TOPK][32];
                for (int ra = r0; ra < r1; ra += 32) {
                    const int rb = ra + 32 < r1 ? ra + 32 : r1;
                    for (int k = 0; k < K; k++) {
                        const unsigned char *W = w->gp[g] + ((size_t)sel[k] * nr + ra) * w->rb;
                        if (q8) ik_rows_q8(w->type, yk[k], b->actq + (size_t)k * F, b->actd + (size_t)k * nbk, W, w->in, 0, rb - ra);
                        else ik_rows(w->type, yk[k], b->act + (size_t)k * F, W, w->in, 0, rb - ra);
                    }
                    for (int i = 0; i < rb - ra; i++) {
                        float acc = 0.0f;
                        for (int k = 0; k < K; k++) acc += wsel[k] * yk[k][i];
                        b->ysum[w->lo[g] + ra + i] = acc;
                    }
                }
            }
            SYNC(IKP_EXP_DOWN);
            GATHER(IKP_EXP_DOWN, GA_Y, OFF(ysum), elo, ehi, 1, 0);
            /* post conv, residual; then the next depth mix's statistics */
            {
                const int last = il + 1 == m->L;
                const float *nq_q = P(last ? m->out_res_q : m->layer[il + 1].attn_res_q);
                const int nq = last ? 1 : m->layer[il + 1].n_attn_q;
                for (int c = 0; c < nch; c++)
                    if (own(c, nch, &me)) {
                        const int i0 = c * CH;
                        conv_ch(b->h, b->ysum, P(l->ffn_conv), hist + (size_t)(2 * KVD + E) * (NC - 1), NULL, 1, NC, i0, i0 + CH);
                        for (int i = i0; i < i0 + CH; i++) b->cur[i] += b->h[i];
                        stats_chunk(b, E, nch, c, nq_q, nq, nb);
                    }
            }
            SYNC(IKP_FFN_OUT);
        }
        /* ---- output: depth mix with the norm folded in; lm_head rows of this group, soft cap */
        if (want_logits) {
            const float *wn[1] = { P(m->out_norm) };
            float *xo[1] = { b->h };
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me)) {
                    mix_chunk(b, E, nch, c, P(m->out_res_q), 1, nb, 1, wn, xo);
                    if (trunk_q8) ik_quant_x(b->xq8 + c * CH, b->dxq + c, b->h + c * CH, CH);
                }
            SYNC(IKP_HEAD);
            const float inv_o = 1.0f / sqrtf(red(b->stB, 0, nch) / (float)E + m->eps);
            Job jb[1] = { { &m->out, 0, b->h, trunk_q8 && ik_have_q8(m->out.type) ? b->xq8 : NULL, b->dxq, s->logits, inv_o } };
            run_jobs(jb, 1, &me);
            SYNC(IKP_HEAD);
            if (m->cap > 0) {
                const int v0 = m->out.lo[g], v1 = m->out.hi[g] < m->nv ? m->out.hi[g] : m->nv;
                for (int i = v0 + me.r; i < v1; i += me.n) s->logits[i] = m->cap * tanhf(s->logits[i] / m->cap);
            }
            TICK(IKP_HEAD);
        }
#undef P
    }
    s->pos++;
    return want_logits ? s->logits : NULL;
}
