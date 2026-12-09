/* SPDX-License-Identifier: Apache-2.0 */
/* dspark.c - the DSpark draft model of Inkling-2-Small (GGUF arch "dflash", llama.cpp
 * src/models/dflash.cpp + dspark.cpp, driver common/speculative.cpp draft-dspark), in the
 * shape of the Kimi K3 engine's k3_dspark: open / context / propose.
 *
 * The draft is 5 dense layers whose keys/values for verified positions come from the
 * target's features (the inputs of target layers 5, 11, ..., 41 and the final-norm output):
 * per layer rms(sum_i ctx_mix[i] f_i) * ctx_norm through wk_ctx / wv_ctx, k-norm and NeoX
 * rope. A block [anchor, mask_1, ..., mask_n] at positions pos0.. attends non-causally over
 * that context (sliding window of the anchor; layer 2 full) and itself; its final hidden
 * state at slot i gives base logits through the target's lm_head, and a Markov RNN head
 * (state, markov_w1[previous token], hidden, f_rnn -> joint_proj) adds a bias chained left
 * to right, soft-capped; greedy picks the drafts.
 *
 * Every matrix is int8 (Q8_0, quantized from the bf16 file at load) and runs on the int8
 * VNNI kernels with int8 activations, row-sliced over the thread groups like the target
 * (q/k/v and the context projections by the group's heads, the rest by row shares, results
 * exchanged by ik_gather). The draft only proposes: the target verifies every token. */
#define _GNU_SOURCE

#include "dspark.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "par.h"

#define DL_MAX 8
#define ACKD 256         /* most context chunks per head */
#define NFR 16           /* f_rnn ring slots (positions) */
enum { DG_ATT, DG_O, DG_ACT, DG_Y, DG_J, DG_BEST, DG_N };

typedef struct {
    IkMat wq, wk, wv, wo, gu, down, wkc, wvc;   /* gu: gate/up pairs, F share */
    float *attn_norm, *ffn_norm, *q_norm, *k_norm, *kc_norm, *ctx_norm, *ctx_mix;
    int swa;
} DLayer;

typedef struct {
    float *x, *xn, *xd, *q, *k, *v, *att, *attd, *o, *act, *actd, *y, *hid, *hidd, *st;
    int8_t *xq, *attq, *actq, *hidq;
    float *base;                         /* [IK_MAXT][nvp]: base logits, this group's vocab slice */
    float *cctx, *cctxd;                 /* context features mixed per layer [L][IK_MAXT][E] */
    int8_t *cctxq;
    float *joint, *jd, *jout, *mk, *mkd, *state, *bias, *best, *tbest, *apart;
    int8_t *jq, *mkq;
    float *frnn;                         /* [NFR][E] by position */
    int frnn_pos[NFR];
    float **kc, **vc;                    /* [L] -> [cap][nkvd] */
} DBuf;

struct IkDraft {
    const IkModel *m;
    int L, E, H, KV, D, F, R, NJ, n_swa, bs, ntap, ctx, mask_id;
    int tap[16];
    float eps, cap;
    float inv_freq[128];
    int cap_l[DL_MAX];
    DLayer ly[DL_MAX];
    IkMat joint, w2;
    const uint16_t *w1;
    float *joint_b, *w2_b, *mask_embd, *tok_norm, *out_norm, *mctx_mix, *mctx_norm;
    int vlo[IK_MAXG], vhi[IK_MAXG];
    DBuf gb[IK_MAXG];
    IkFlag flag[DG_N][IK_MAXG] __attribute__((aligned(64)));
    IkFlag arr[IK_MAXG];                 /* per group: gather arrivals of the current proposal */
    uint64_t step;
    long blocks, drafted;
    double t_ctx, t_draft;
};

/* ------------------------------------------------------------------ load */
static void share_n(int n, int *lo, int *hi)
{
    for (int g = 0; g < ik_g.ng; g++) {
        lo[g] = (int)((long)n * ik_g.cum[g] / ik_g.cum[ik_g.ng]);
        hi[g] = (int)((long)n * ik_g.cum[g + 1] / ik_g.cum[ik_g.ng]);
    }
}

static const IkTensor *dneed(const IkGguf *f, const char *name, int64_t ne0, int64_t ne1)
{
    const IkTensor *t = ik_gguf_find(f, name);
    if (!t) { fprintf(stderr, "dspark: missing tensor %s\n", name); return NULL; }
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || (t->type != IK_BF16 && t->type != IK_F32)) {
        fprintf(stderr, "dspark: %s has shape [%lld %lld] type %d, want [%lld %lld] bf16/f32\n", name,
                (long long)t->ne[0], (long long)t->ne[1], t->type, (long long)ne0, (long long)ne1);
        return NULL;
    }
    return t;
}

/* rows [r0, r1) of a bf16/f32 matrix as fp32 */
static int read_rows(const IkGguf *f, const IkTensor *t, int r0, int r1, float *dst)
{
    const size_t eb = t->type == IK_F32 ? 4 : 2, n = (size_t)(r1 - r0) * t->ne[0];
    void *raw = malloc(n * eb);
    if (!raw || ik_gguf_read(f, t->shard, t->off + (int64_t)r0 * t->ne[0] * eb, (int64_t)(n * eb), raw)) { free(raw); return -1; }
    ik_dequant(t->type, raw, dst, (int64_t)n);
    free(raw);
    return 0;
}

/* An int8 (Q8_0) matrix, group g holding rows [lo[g], hi[g]) on its node (lo NULL: one copy);
 * with t2 (gate/up), units are f and group rows interleave (t[f], t2[f]). */
typedef struct { IkMat *w; const IkTensor *t, *t2; } DMat;

/* INK_DS_BF16=1: weights stay bf16, fp32 activations (a precision reference, not the fast path) */
static int ds_bf16;

static int dmat(const IkGguf *f, DMat *dm, int *nd, IkMat *w, const char *name, const char *name2,
                int in, int out, const int *lo, const int *hi)
{
    const IkTensor *t = dneed(f, name, in, out), *t2 = name2 ? dneed(f, name2, in, out) : NULL;
    if (!t || (name2 && !t2) || in % 256) return -1;
    memset(w, 0, sizeof *w);
    w->type = ds_bf16 ? IK_BF16 : IK_Q8_0; w->in = in; w->nexp = 1;
    w->out = name2 ? 2 * out : out;
    w->pair = name2 ? out : 0;
    w->rb = ik_row_bytes(w->type, in);
    w->ng = lo ? ik_g.ng : 1;
    for (int g = 0; g < w->ng; g++) {
        w->lo[g] = lo ? lo[g] : 0;
        w->hi[g] = lo ? hi[g] : out;
        w->gp[g] = (unsigned char *)ik_alloc_node((size_t)ik_mat_rows(w, g) * w->rb, lo ? ik_g.node[g] : -1);
        if (!w->gp[g]) return -1;
    }
    dm[*nd].w = w; dm[*nd].t = t; dm[*nd].t2 = t2;
    (*nd)++;
    return 0;
}

/* read and quantize every pending matrix: (matrix, group, 64-row block) items over all threads */
static int dmat_flush(const IkGguf *f, DMat *dm, int nd)
{
    long *cum = (long *)malloc(sizeof(long) * ((size_t)nd * IK_MAXG + 1));
    int n = 0;
    cum[0] = 0;
    for (int i = 0; i < nd; i++)
        for (int g = 0; g < dm[i].w->ng; g++, n++) {
            const IkMat *w = dm[i].w;
            cum[n + 1] = cum[n] + (w->hi[g] - w->lo[g] + 63) / 64;
        }
    int bad = 0;
#pragma omp parallel reduction(| : bad)
    {
        float *buf = (float *)malloc(sizeof(float) * 64 * 18432);
#pragma omp for schedule(dynamic, 1)
        for (long it = 0; it < cum[n]; it++) {
            int k = 0;
            while (it >= cum[k + 1]) k++;
            int i = 0, g = k;
            while (g >= dm[i].w->ng) { g -= dm[i].w->ng; i++; }
            IkMat *w = dm[i].w;
            const int u0 = w->lo[g] + (int)(it - cum[k]) * 64, u1 = u0 + 64 < w->hi[g] ? u0 + 64 : w->hi[g];
            for (int half = 0; half < (w->pair ? 2 : 1); half++) {
                if (!buf || read_rows(f, half ? dm[i].t2 : dm[i].t, u0, u1, buf)) { bad = 1; continue; }
                for (int u = u0; u < u1; u++) {
                    const size_t lr = w->pair ? 2 * (size_t)(u - w->lo[g]) + (size_t)half : (size_t)(u - w->lo[g]);
                    if (w->type == IK_BF16) {
                        uint16_t *o = (uint16_t *)(w->gp[g] + lr * w->rb);
                        const float *x = buf + (size_t)(u - u0) * w->in;
                        for (int i = 0; i < w->in; i++) {
                            union { float f; uint32_t u; } cv = { x[i] };
                            o[i] = (uint16_t)(cv.u >> 16);
                        }
                    } else {
                        ik_quant_q80(buf + (size_t)(u - u0) * w->in, w->gp[g] + lr * w->rb, w->in);
                    }
                }
            }
        }
        free(buf);
    }
    free(cum);
    return bad ? -1 : 0;
}

static float *dvec(const IkGguf *f, const char *name, int64_t ne0, int64_t ne1)
{
    const IkTensor *t = dneed(f, name, ne0, ne1);
    float *v = t ? (float *)malloc(sizeof(float) * (size_t)(ne0 * ne1)) : NULL;
    if (v && read_rows(f, t, 0, (int)ne1, v)) { free(v); return NULL; }
    return v;
}

IkDraft *ik_draft_open(const IkModel *m, const char *path, int ctx)
{
    static IkGguf f;
    ds_bf16 = getenv("INK_DS_BF16") && atoi(getenv("INK_DS_BF16")) > 0;
    if (ik_gguf_open(&f, path)) return NULL;
    if (strcmp(f.arch, "dflash")) { fprintf(stderr, "dspark: architecture '%s', want dflash\n", f.arch); return NULL; }
    IkDraft *d = (IkDraft *)calloc(1, sizeof *d);
    d->m = m;
    d->ctx = ctx;
    d->L = (int)ik_gguf_num(&f, "block_count", 0);
    d->E = (int)ik_gguf_num(&f, "embedding_length", 0);
    d->H = (int)ik_gguf_num(&f, "attention.head_count", 0);
    d->KV = (int)ik_gguf_num(&f, "attention.head_count_kv", 0);
    d->D = (int)ik_gguf_num(&f, "attention.key_length", 0);
    d->F = (int)ik_gguf_num(&f, "feed_forward_length", 0);
    d->n_swa = (int)ik_gguf_num(&f, "attention.sliding_window", 0);
    d->bs = (int)ik_gguf_num(&f, "block_size", 0);
    d->eps = (float)ik_gguf_num(&f, "attention.layer_norm_rms_epsilon", 1e-6);
    d->cap = (float)ik_gguf_num(&f, "final_logit_softcapping", 0);
    const double theta = ik_gguf_num(&f, "rope.freq_base", 10000.0);
    char key[192];
    snprintf(key, sizeof key, "%s.attention.sliding_window_pattern", f.arch);
    const IkKv *pat = ik_gguf_kv(&f, key);
    snprintf(key, sizeof key, "%s.target_layers", f.arch);
    const IkKv *tl = ik_gguf_kv(&f, key);
    snprintf(key, sizeof key, "%s.sample_from_anchor", f.arch);
    const IkKv *sfa = ik_gguf_kv(&f, key);
    snprintf(key, sizeof key, "%s.has_markov_context", f.arch);
    const IkKv *hmc = ik_gguf_kv(&f, key);
    const IkKv *mk = ik_gguf_kv(&f, "tokenizer.ggml.mask_token_id");
    d->mask_id = mk ? (int)mk->i : 0;
    if (d->L <= 0 || d->L > DL_MAX || d->E != m->E || d->H != m->H || d->KV != m->KV || d->D != m->D ||
        d->D > 256 || d->D % 2 || d->F % 256 || d->n_swa <= 0 || d->bs < 2 || !pat || pat->na != d->L ||
        !tl || tl->na < 2 || tl->na > 16 || !sfa || sfa->i || !hmc || !hmc->i) {
        fprintf(stderr, "dspark: unsupported draft (needs the Inkling2 DSpark: markov context, bonus anchor)\n");
        return NULL;
    }
    d->ntap = (int)tl->na;
    for (int i = 0; i < d->ntap; i++) d->tap[i] = (int)tl->a[i];
    if (d->tap[d->ntap - 1] != m->L) { fprintf(stderr, "dspark: the last target layer must be the output\n"); return NULL; }
    for (int i = 0; i < d->D / 2; i++) d->inv_freq[i] = (float)pow(theta, -2.0 * i / d->D);
    const IkTensor *j = ik_gguf_find(&f, "joint_proj.weight");
    const IkTensor *w1 = ik_gguf_find(&f, "markov_w1.weight");
    if (!j || !w1 || w1->type != IK_BF16 || w1->ne[1] < m->nv) { fprintf(stderr, "dspark: markov head missing\n"); return NULL; }
    d->R = (int)w1->ne[0];
    d->NJ = (int)j->ne[0];
    if (d->NJ != 2 * d->E + 2 * d->R || d->NJ % 256 || d->R % 256 || j->ne[1] != 3 * d->R) {
        fprintf(stderr, "dspark: joint_proj [%lld %lld] does not match rank %d\n", (long long)j->ne[0], (long long)j->ne[1], d->R);
        return NULL;
    }
    const int E = d->E, D = d->D, KVD = d->KV * D, HD = d->H * D, G = ik_g.ng;
    int qlo[IK_MAXG], qhi[IK_MAXG], klo[IK_MAXG], khi[IK_MAXG], elo[IK_MAXG], ehi[IK_MAXG];
    int flo[IK_MAXG], fhi[IK_MAXG], jlo[IK_MAXG], jhi[IK_MAXG];
    for (int g = 0; g < G; g++) {
        qlo[g] = m->h0[g] * D; qhi[g] = m->h1[g] * D;
        klo[g] = m->kv0[g] * D; khi[g] = m->kv1[g] * D;
        d->vlo[g] = m->out.lo[g];
        d->vhi[g] = m->out.hi[g] < m->nv ? m->out.hi[g] : m->nv;
    }
    share_n(E, elo, ehi);
    share_n(d->F, flo, fhi);
    share_n(3 * d->R, jlo, jhi);
    static DMat dm[DL_MAX * 8 + 4];
    int nd = 0;
    const double t0 = ik_now();
    for (int il = 0; il < d->L; il++) {
        DLayer *l = &d->ly[il];
        char n[160], n2[160];
#define NM(s) (snprintf(n, sizeof n, "blk.%d.%s", il, s), n)
#define NM2(s) (snprintf(n2, sizeof n2, "blk.%d.%s", il, s), n2)
        l->swa = (int)pat->a[il];
        d->cap_l[il] = l->swa && d->n_swa + IK_MAXT + 8 < ctx ? d->n_swa + IK_MAXT + 8 : ctx;
        if (dmat(&f, dm, &nd, &l->wq, NM("attn_q.weight"), NULL, E, HD, qlo, qhi) ||
            dmat(&f, dm, &nd, &l->wk, NM("attn_k.weight"), NULL, E, KVD, klo, khi) ||
            dmat(&f, dm, &nd, &l->wv, NM("attn_v.weight"), NULL, E, KVD, klo, khi) ||
            dmat(&f, dm, &nd, &l->wkc, NM("attn_k_ctx.weight"), NULL, E, KVD, klo, khi) ||
            dmat(&f, dm, &nd, &l->wvc, NM("attn_v_ctx.weight"), NULL, E, KVD, klo, khi) ||
            dmat(&f, dm, &nd, &l->wo, NM("attn_output.weight"), NULL, HD, E, elo, ehi) ||
            dmat(&f, dm, &nd, &l->gu, NM("ffn_gate.weight"), NM2("ffn_up.weight"), E, d->F, flo, fhi) ||
            dmat(&f, dm, &nd, &l->down, NM("ffn_down.weight"), NULL, d->F, E, elo, ehi))
            return NULL;
        if (!(l->attn_norm = dvec(&f, NM("attn_norm.weight"), E, 1)) || !(l->ffn_norm = dvec(&f, NM("ffn_norm.weight"), E, 1)) ||
            !(l->q_norm = dvec(&f, NM("attn_q_norm.weight"), D, 1)) || !(l->k_norm = dvec(&f, NM("attn_k_norm.weight"), D, 1)) ||
            !(l->kc_norm = dvec(&f, NM("attn_k_ctx_norm.weight"), D, 1)) || !(l->ctx_norm = dvec(&f, NM("ctx_norm.weight"), E, 1)) ||
            !(l->ctx_mix = dvec(&f, NM("ctx_mix.weight"), d->ntap, 1)))
            return NULL;
#undef NM
#undef NM2
    }
    if (dmat(&f, dm, &nd, &d->joint, "joint_proj.weight", NULL, d->NJ, 3 * d->R, jlo, jhi) ||
        dmat(&f, dm, &nd, &d->w2, "markov_w2.weight", NULL, d->R, m->nv, d->vlo, d->vhi))
        return NULL;
    if (dmat_flush(&f, dm, nd)) { fprintf(stderr, "dspark: weight read failed\n"); return NULL; }
    {
        uint16_t *p = (uint16_t *)malloc((size_t)w1->nbytes);
        if (!p || ik_gguf_read(&f, w1->shard, w1->off, w1->nbytes, p)) return NULL;
        d->w1 = p;
    }
    if (!(d->joint_b = dvec(&f, "joint_proj.bias", 3 * d->R, 1)) || !(d->w2_b = dvec(&f, "markov_w2.bias", m->nv, 1)) ||
        !(d->mask_embd = dvec(&f, "mask_embd.weight", E, d->bs - 1)) || !(d->tok_norm = dvec(&f, "token_embd_norm.weight", E, 1)) ||
        !(d->out_norm = dvec(&f, "output_norm.weight", E, 1)) || !(d->mctx_mix = dvec(&f, "markov_ctx_mix.weight", d->ntap, 1)) ||
        !(d->mctx_norm = dvec(&f, "markov_ctx_norm.weight", E, 1)))
        return NULL;
    /* per-group buffers */
    const int T = IK_MAXT, nch = E / CH;
    for (int g = 0; g < G; g++) {
        DBuf *b = &d->gb[g];
        const int node = ik_g.node[g], nhg = m->h1[g] - m->h0[g];
        const size_t nkvd = (size_t)(m->kv1[g] - m->kv0[g]) * D;
#define AF(n) ((float *)ik_alloc_node(sizeof(float) * (size_t)(n) + 64, node))
#define AQ(n) ((int8_t *)ik_alloc_node((size_t)(n) + 64, node))
        b->x = AF(T * E); b->xn = AF(T * E); b->xd = AF(T * nch); b->xq = AQ(T * E);
        b->q = AF(T * HD); b->k = AF(T * KVD); b->v = AF(T * KVD);
        b->att = AF(T * HD); b->attd = AF(T * HD / CH); b->attq = AQ(T * HD);
        b->o = AF(T * E); b->act = AF(T * d->F); b->actd = AF(T * d->F / CH); b->actq = AQ(T * d->F);
        b->y = AF(T * E); b->hid = AF(T * E); b->hidd = AF(T * nch); b->hidq = AQ(T * E);
        b->st = AF((size_t)(DL_MAX + 1) * T * nch);
        b->base = AF((size_t)T * m->nvp);
        b->cctx = AF((size_t)d->L * T * E); b->cctxd = AF((size_t)d->L * T * nch); b->cctxq = AQ((size_t)d->L * T * E);
        b->joint = AF(d->NJ); b->jd = AF(d->NJ / CH); b->jq = AQ(d->NJ); b->jout = AF(3 * d->R);
        b->mk = AF(d->R); b->mkd = AF(d->R / CH); b->mkq = AQ(d->R); b->state = AF(d->R);
        b->bias = AF(m->nv); b->best = AF(2 * IK_MAXG); b->tbest = AF(2 * 1024);
        b->apart = AF((size_t)nhg * T * (ACKD + 1) * (D + 2));
        b->frnn = AF((size_t)NFR * E);
        for (int i = 0; i < NFR; i++) b->frnn_pos[i] = -1;
        b->kc = (float **)calloc((size_t)d->L, sizeof(float *));
        b->vc = (float **)calloc((size_t)d->L, sizeof(float *));
        for (int il = 0; il < d->L; il++) {
            b->kc[il] = AF((size_t)d->cap_l[il] * nkvd);
            b->vc[il] = AF((size_t)d->cap_l[il] * nkvd);
            if (!b->kc[il] || !b->vc[il]) return NULL;
        }
#undef AF
#undef AQ
        if (!b->apart || !b->frnn || !b->base || !b->cctx) return NULL;
    }
    size_t bytes = 0;
    for (int i = 0; i < nd; i++)
        for (int g = 0; g < dm[i].w->ng; g++) bytes += (size_t)ik_mat_rows(dm[i].w, g) * dm[i].w->rb;
    printf("dspark: %d layers, rank %d, block %d, taps", d->L, d->R, d->bs);
    for (int i = 0; i < d->ntap; i++) printf(" %d", d->tap[i]);
    printf(" | int8 weights %.2f GB in %.1f s\n", bytes / 1e9, ik_now() - t0);
    return d;
}

int ik_draft_taps(const IkDraft *d, const int **layers)
{
    *layers = d->tap;
    return d->ntap - 1;
}

int ik_draft_block(const IkDraft *d) { return d->bs; }

void ik_draft_stats(const IkDraft *d, long *blocks, long *drafted, double *t_ctx, double *t_draft)
{
    *blocks = d->blocks; *drafted = d->drafted; *t_ctx = d->t_ctx; *t_draft = d->t_draft;
}

/* ------------------------------------------------------------------ pieces */
#define dotf ik_dotf
static inline float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* NeoX rope of one head at position p */
static void rope(const IkDraft *d, float *x, int p)
{
    const int h = d->D / 2;
    for (int i = 0; i < h; i++) {
        const float a = (float)p * d->inv_freq[i], c = cosf(a), s = sinf(a);
        const float x0 = x[i], x1 = x[i + h];
        x[i] = x0 * c - x1 * s;
        x[i + h] = x0 * s + x1 * c;
    }
}

/* rms norm of one head in place, with weight w */
static void head_norm(float *x, const float *w, int n, float eps)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float iv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) x[i] = x[i] * iv * w[i];
}

#define DSYNC() gsync(&me)
#define JQ(xq) (ds_bf16 ? NULL : (xq))
#define DGATHER(k, field, lo, hi, nseg, stride) do {                                      \
        float *bf_[IK_MAXG];                                                              \
        for (int h_ = 0; h_ < ik_g.ng; h_++) bf_[h_] = d->gb[h_].field;                   \
        const IkGSeg sg_ = { bf_, lo, hi, nseg, stride };                                 \
        narr++;                                                                           \
        ik_gather_v(d->flag[k], d->arr, (uint64_t)narr * me.n, &sg_, 1, seq++, &me);      \
    } while (0)

/* ------------------------------------------------------------------ context */
int ik_draft_context(IkDraft *d, const float *taps, int n, int pos0)
{
    if (n <= 0) return 0;
    const IkModel *m = d->m;
    const int E = d->E, D = d->D, nch = E / CH, ntap = d->ntap, L = d->L;
    const double t0 = ik_now();
    for (int s0 = 0; s0 < n; s0 += IK_MAXT) {
        const int T = n - s0 < IK_MAXT ? n - s0 : IK_MAXT, p0 = pos0 + s0;
        if (p0 + T > d->ctx) return -1;
        const float *tp = taps + (size_t)s0 * ntap * E;
#pragma omp parallel
        {
            const Me me = ik_me();
            const int g = me.g;
            DBuf *b = &d->gb[g];
            const int kv0 = m->kv0[g], nkg = m->kv1[g] - kv0, nkvd = nkg * D;
            /* per layer (and the Markov head, slot L) the mix of the target features, |.|^2 partials */
            float *st = b->st;   /* [L + 1][IK_MAXT][nch] */
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me))
                    for (int t = 0; t < T; t++)
                        for (int il = 0; il <= L; il++) {
                            const float *mix = il < L ? d->ly[il].ctx_mix : d->mctx_mix;
                            float *o = il < L ? b->cctx + ((size_t)il * IK_MAXT + t) * E : b->frnn + (size_t)((p0 + t) % NFR) * E;
                            for (int i = c * CH; i < (c + 1) * CH; i++) {
                                float a = 0.0f;
                                for (int k = 0; k < ntap; k++) a += mix[k] * tp[((size_t)t * ntap + k) * E + i];
                                o[i] = a;
                            }
                            st[((size_t)il * IK_MAXT + t) * nch + c] = dotf(o + c * CH, o + c * CH, CH);
                        }
            DSYNC();
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me))
                    for (int t = 0; t < T; t++)
                        for (int il = 0; il <= L; il++) {
                            const float iv = 1.0f / sqrtf(red(st, il * IK_MAXT + t, nch) / (float)E + d->eps);
                            const float *w = il < L ? d->ly[il].ctx_norm : d->mctx_norm;
                            float *o = il < L ? b->cctx + ((size_t)il * IK_MAXT + t) * E : b->frnn + (size_t)((p0 + t) % NFR) * E;
                            for (int i = c * CH; i < (c + 1) * CH; i++) o[i] = o[i] * iv * w[i];
                            if (il < L)
                                ik_quant_x(b->cctxq + ((size_t)il * IK_MAXT + t) * E + c * CH,
                                           b->cctxd + ((size_t)il * IK_MAXT + t) * nch + c, o + c * CH, CH);
                        }
            DSYNC();
            if (me.r == 0) for (int t = 0; t < T; t++) b->frnn_pos[(p0 + t) % NFR] = p0 + t;
            /* K, V of this group's kv heads for every layer */
            {
                Job jb[2 * DL_MAX];
                const int8_t *XQ[DL_MAX][IK_MAXT];
                const float *XD[DL_MAX][IK_MAXT], *XF[DL_MAX][IK_MAXT];
                float *YK[IK_MAXT], *YV[IK_MAXT];
                for (int t = 0; t < T; t++) { YK[t] = b->k + (size_t)t * d->KV * D; YV[t] = b->v + (size_t)t * d->KV * D; }
                /* one layer at a time: k/v buffers hold one layer's tokens */
                for (int il = 0; il < L; il++) {
                    for (int t = 0; t < T; t++) {
                        XQ[il][t] = b->cctxq + ((size_t)il * IK_MAXT + t) * E;
                        XD[il][t] = b->cctxd + ((size_t)il * IK_MAXT + t) * nch;
                        XF[il][t] = b->cctx + ((size_t)il * IK_MAXT + t) * E;
                    }
                    jb[0] = (Job){ &d->ly[il].wkc, 0, XF[il], JQ(XQ[il]), XD[il], YK, NULL };
                    jb[1] = (Job){ &d->ly[il].wvc, 0, XF[il], JQ(XQ[il]), XD[il], YV, NULL };
                    ik_run_jobs(jb, 2, T, &me);
                    DSYNC();
                    const int cap = d->cap_l[il];
                    for (int x = 0; x < nkg * T; x++)
                        if (own(x, nkg * T, &me)) {
                            const int kl = x / T, t = x % T, p = p0 + t, kh = kv0 + kl;
                            float kk[256];
                            memcpy(kk, b->k + (size_t)t * d->KV * D + (size_t)kh * D, sizeof(float) * D);
                            head_norm(kk, d->ly[il].kc_norm, D, d->eps);
                            rope(d, kk, p);
                            memcpy(b->kc[il] + (size_t)(p % cap) * nkvd + (size_t)kl * D, kk, sizeof(float) * D);
                            memcpy(b->vc[il] + (size_t)(p % cap) * nkvd + (size_t)kl * D,
                                   b->v + (size_t)t * d->KV * D + (size_t)kh * D, sizeof(float) * D);
                        }
                    DSYNC();
                }
            }
        }
    }
    d->t_ctx += ik_now() - t0;
    return 0;
}

/* ------------------------------------------------------------------ propose */
int ik_draft_propose(IkDraft *d, int anchor, int pos0, int nd, int *out)
{
    const IkModel *m = d->m;
    if (nd < 1 || nd >= d->bs || nd + 1 > IK_MAXT || pos0 < 1 || pos0 + nd + 1 > d->ctx) return -1;
    const int fs = (pos0 - 1) % NFR;
    for (int g = 0; g < ik_g.ng; g++) if (d->gb[g].frnn_pos[fs] != pos0 - 1) return -1;
    const int E = d->E, D = d->D, H = d->H, KV = d->KV, KVD = KV * D, HD = H * D, F = d->F, R = d->R;
    const int nch = E / CH, T = nd + 1, gq = H / KV, G = ik_g.ng;
    int elo[IK_MAXG], ehi[IK_MAXG], qlo[IK_MAXG], qhi[IK_MAXG], flo[IK_MAXG], fhi[IK_MAXG], blo[IK_MAXG], bhi[IK_MAXG];
    for (int g = 0; g < G; g++) {
        elo[g] = d->ly[0].wo.lo[g]; ehi[g] = d->ly[0].wo.hi[g];
        qlo[g] = m->h0[g] * D; qhi[g] = m->h1[g] * D;
        flo[g] = d->ly[0].gu.lo[g]; fhi[g] = d->ly[0].gu.hi[g];
        blo[g] = 2 * g; bhi[g] = 2 * g + 2;
    }
    const double t0 = ik_now();
    const uint64_t seq0 = ++d->step * 1024;
    for (int g = 0; g < G; g++) d->arr[g].v = 0;
    int toks[IK_MAXT];
#pragma omp parallel
    {
        const Me me = ik_me();
        const int g = me.g;
        DBuf *b = &d->gb[g];
        uint64_t seq = seq0;
        int narr = 0;
        const int kv0 = m->kv0[g], nkg = m->kv1[g] - kv0, nkvd = nkg * D, nhg = m->h1[g] - m->h0[g];
        /* block inputs: the anchor's embedding through tok_norm, then the mask rows */
        for (int c = 0; c < nch; c++)
            if (own(c, nch, &me))
                for (int t = 0; t < T; t++) {
                    float *x = b->x + (size_t)t * E + c * CH;
                    if (t == 0) ik_dequant(m->embd.type, m->embd.gp[0] + (size_t)anchor * m->embd.rb + (size_t)c * (m->embd.rb / nch), x, CH);
                    else memcpy(x, d->mask_embd + (size_t)(t - 1) * E + c * CH, sizeof(float) * CH);
                    b->st[((size_t)IK_MAXT + t) * nch + c] = dotf(x, x, CH);
                }
        DSYNC();
        /* the anchor's tok_norm; every token's |x|^2 for layer 0's input norm */
        for (int c = 0; c < nch; c++)
            if (own(c, nch, &me)) {
                const float iv = 1.0f / sqrtf(red(b->st + (size_t)IK_MAXT * nch, 0, nch) / (float)E + d->eps);
                float *x = b->x + c * CH;
                for (int i = 0; i < CH; i++) x[i] = x[i] * iv * d->tok_norm[c * CH + i];
                for (int t = 0; t < T; t++) b->st[(size_t)t * nch + c] = dotf(b->x + (size_t)t * E + c * CH, b->x + (size_t)t * E + c * CH, CH);
            }
        DSYNC();
        for (int il = 0; il < d->L; il++) {
            const DLayer *l = &d->ly[il];
            /* attention input norm (statistics from the pass that finished x), int8 copy */
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me))
                    for (int t = 0; t < T; t++) {
                        const float iv = 1.0f / sqrtf(red(b->st, t, nch) / (float)E + d->eps);
                        const float *x = b->x + (size_t)t * E + c * CH;
                        float *xn = b->xn + (size_t)t * E + c * CH;
                        for (int i = 0; i < CH; i++) xn[i] = x[i] * iv * l->attn_norm[c * CH + i];
                        ik_quant_x(b->xq + (size_t)t * E + c * CH, b->xd + (size_t)t * nch + c, xn, CH);
                    }
            DSYNC();
            {
                const int8_t *XQ[IK_MAXT];
                const float *XD[IK_MAXT], *XF[IK_MAXT];
                float *YQ[IK_MAXT], *YK[IK_MAXT], *YV[IK_MAXT];
                for (int t = 0; t < T; t++) {
                    XQ[t] = b->xq + (size_t)t * E; XD[t] = b->xd + (size_t)t * nch; XF[t] = b->xn + (size_t)t * E;
                    YQ[t] = b->q + (size_t)t * HD; YK[t] = b->k + (size_t)t * KVD; YV[t] = b->v + (size_t)t * KVD;
                }
                const Job jb[3] = { { &l->wq, 0, XF, JQ(XQ), XD, YQ, NULL }, { &l->wk, 0, XF, JQ(XQ), XD, YK, NULL },
                                    { &l->wv, 0, XF, JQ(XQ), XD, YV, NULL } };
                ik_run_jobs(jb, 3, T, &me);
            }
            DSYNC();
            /* q / k head norms and rope at pos0 + t */
            for (int x = 0; x < (nhg + nkg) * T; x++)
                if (own(x, (nhg + nkg) * T, &me)) {
                    const int u = x / T, t = x % T;
                    if (u < nhg) {
                        float *q = b->q + (size_t)t * HD + (size_t)(m->h0[g] + u) * D;
                        head_norm(q, l->q_norm, D, d->eps);
                        rope(d, q, pos0 + t);
                    } else {
                        float *k = b->k + (size_t)t * KVD + (size_t)(kv0 + u - nhg) * D;
                        head_norm(k, l->k_norm, D, d->eps);
                        rope(d, k, pos0 + t);
                    }
                }
            DSYNC();
            /* attention: context chunks [jlo, pos0) in tasks (kv head, chunk) for every q head
             * of the group sharing it and every block query; then per (head, query) the merge
             * with the block's own keys. Non-causal: the window is the anchor's. */
            const int cap = d->cap_l[il], jlo = l->swa && pos0 > d->n_swa - 1 ? pos0 - (d->n_swa - 1) : 0;
            const long span = pos0 - jlo, pch = span > 0 ? 32L * ((span + 32L * ACKD - 1) / (32L * ACKD)) : 1;
            const int ck0 = (int)(jlo / pch), nck = span > 0 ? (int)((pos0 - 1) / pch) - ck0 + 1 : 0;
            const float ksc = 1.0f / sqrtf((float)D);
            for (long x = (long)nkg * nck * me.r / me.n; x < (long)nkg * nck * (me.r + 1) / me.n; x++) {
                const int kl = (int)(x / nck), ck = ck0 + (int)(x % nck), kh = kv0 + kl;
                const int ha = kh * gq > m->h0[g] ? kh * gq : m->h0[g];
                const int nq = ((kh + 1) * gq < m->h1[g] ? (kh + 1) * gq : m->h1[g]) - ha;
                const int ja = ck * pch > jlo ? (int)(ck * pch) : jlo, jb = ck * pch + pch - 1 < pos0 - 1 ? (int)(ck * pch + pch - 1) : pos0 - 1;
                for (int q = 0; q < nq; q++)
                    for (int t = 0; t < T; t++) {
                        const float *qv = b->q + (size_t)t * HD + (size_t)(ha + q) * D;
                        float mx = -INFINITY, sum = 0.0f, acc[256];
                        for (int i = 0; i < D; i++) acc[i] = 0.0f;
                        for (int jt = ja; jt <= jb; jt += 32) {
                            const int je = jt + 31 < jb ? jt + 31 : jb;
                            float sv[32], bm = mx;
                            for (int j = jt; j <= je; j++) {
                                sv[j - jt] = dotf(qv, b->kc[il] + (size_t)(j % cap) * nkvd + (size_t)kl * D, D) * ksc;
                                bm = fmaxf(bm, sv[j - jt]);
                            }
                            if (bm > mx) {
                                const float f = expf(mx - bm);
                                sum *= f;
                                for (int i = 0; i < D; i++) acc[i] *= f;
                                mx = bm;
                            }
                            for (int j = jt; j <= je; j++) {
                                const float pj = expf(sv[j - jt] - mx);
                                const float *vj = b->vc[il] + (size_t)(j % cap) * nkvd + (size_t)kl * D;
                                sum += pj;
                                for (int i = 0; i < D; i++) acc[i] += pj * vj[i];
                            }
                        }
                        float *pp = b->apart + (((size_t)(ha + q - m->h0[g]) * IK_MAXT + t) * (ACKD + 1) + (ck - ck0)) * (D + 2);
                        pp[0] = mx; pp[1] = sum;
                        memcpy(pp + 2, acc, sizeof(float) * D);
                    }
            }
            DSYNC();
            for (int x = 0; x < nhg * T; x++)
                if (own(x, nhg * T, &me)) {
                    const int hh = x / T, t = x % T, h = m->h0[g] + hh, kh = h / gq;
                    const float *qv = b->q + (size_t)t * HD + (size_t)h * D;
                    const float *pp = b->apart + ((size_t)hh * IK_MAXT + t) * (ACKD + 1) * (D + 2);
                    float sb[IK_MAXT], mx = -INFINITY;
                    for (int u = 0; u < T; u++) {
                        sb[u] = dotf(qv, b->k + (size_t)u * KVD + (size_t)kh * D, D) * ksc;
                        mx = fmaxf(mx, sb[u]);
                    }
                    for (int c = 0; c < nck; c++) mx = fmaxf(mx, pp[(size_t)c * (D + 2)]);
                    float sum = 0.0f, *ah = b->att + (size_t)t * HD + (size_t)h * D;
                    for (int i = 0; i < D; i++) ah[i] = 0.0f;
                    for (int c = 0; c < nck; c++) {
                        const float *pc = pp + (size_t)c * (D + 2), f = expf(pc[0] - mx);
                        sum += pc[1] * f;
                        for (int i = 0; i < D; i++) ah[i] += pc[2 + i] * f;
                    }
                    for (int u = 0; u < T; u++) {
                        const float pu = expf(sb[u] - mx), *vu = b->v + (size_t)u * KVD + (size_t)kh * D;
                        sum += pu;
                        for (int i = 0; i < D; i++) ah[i] += pu * vu[i];
                    }
                    const float iv = 1.0f / sum;
                    for (int i = 0; i < D; i++) ah[i] *= iv;
                }
            DGATHER(DG_ATT, att, qlo, qhi, T, HD);
            for (int c = 0; c < T * HD / CH; c++)
                if (own(c, T * HD / CH, &me)) ik_quant_x(b->attq + (size_t)c * CH, b->attd + c, b->att + (size_t)c * CH, CH);
            DSYNC();
            {
                const int8_t *XQ[IK_MAXT];
                const float *XD[IK_MAXT], *XF[IK_MAXT];
                float *Y[IK_MAXT];
                for (int t = 0; t < T; t++) { XQ[t] = b->attq + (size_t)t * HD; XD[t] = b->attd + (size_t)t * HD / CH; XF[t] = b->att + (size_t)t * HD; Y[t] = b->o + (size_t)t * E; }
                const Job jb[1] = { { &l->wo, 0, XF, JQ(XQ), XD, Y, NULL } };
                ik_run_jobs(jb, 1, T, &me);
            }
            DGATHER(DG_O, o, elo, ehi, T, E);
            /* residual, ffn norm */
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me))
                    for (int t = 0; t < T; t++) {
                        float *x = b->x + (size_t)t * E + c * CH;
                        const float *o = b->o + (size_t)t * E + c * CH;
                        for (int i = 0; i < CH; i++) x[i] += o[i];
                        b->st[(size_t)t * nch + c] = dotf(x, x, CH);
                    }
            DSYNC();
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me))
                    for (int t = 0; t < T; t++) {
                        const float iv = 1.0f / sqrtf(red(b->st, t, nch) / (float)E + d->eps);
                        const float *x = b->x + (size_t)t * E + c * CH;
                        float *xn = b->xn + (size_t)t * E + c * CH;
                        for (int i = 0; i < CH; i++) xn[i] = x[i] * iv * l->ffn_norm[c * CH + i];
                        ik_quant_x(b->xq + (size_t)t * E + c * CH, b->xd + (size_t)t * nch + c, xn, CH);
                    }
            DSYNC();
            /* SwiGLU: gate/up pairs of this group's f range */
            {
                const IkMat *w = &l->gu;
                const int np = w->hi[g] - w->lo[g];
                const int p0 = (int)((long)np * me.r / me.n), p1 = (int)((long)np * (me.r + 1) / me.n);
                const int8_t *XQ[IK_MAXT];
                const float *XD[IK_MAXT], *XF[IK_MAXT];
                for (int t = 0; t < T; t++) { XQ[t] = b->xq + (size_t)t * E; XD[t] = b->xd + (size_t)t * nch; XF[t] = b->xn + (size_t)t * E; }
                for (int pa = p0; pa < p1; pa += 64) {
                    const int pb = pa + 64 < p1 ? pa + 64 : p1;
                    float gu[IK_MAXT][128], *Y[IK_MAXT];
                    for (int t = 0; t < T; t++) Y[t] = gu[t];
                    if (ds_bf16) ik_rows_P(IK_BF16, Y, XF, T, w->gp[g] + (size_t)2 * pa * w->rb, w->in, 0, 2 * (pb - pa));
                    else ik_rows_q8_P(IK_Q8_0, Y, XQ, XD, T, w->gp[g] + (size_t)2 * pa * w->rb, w->in, 0, 2 * (pb - pa));
                    for (int t = 0; t < T; t++)
                        for (int p = pa; p < pb; p++) {
                            const float gt = gu[t][2 * (p - pa)], up = gu[t][2 * (p - pa) + 1];
                            b->act[(size_t)t * F + w->lo[g] + p] = gt * sigm(gt) * up;
                        }
                }
            }
            DGATHER(DG_ACT, act, flo, fhi, T, F);
            for (int c = 0; c < T * F / CH; c++)
                if (own(c, T * F / CH, &me)) ik_quant_x(b->actq + (size_t)c * CH, b->actd + c, b->act + (size_t)c * CH, CH);
            DSYNC();
            {
                const int8_t *XQ[IK_MAXT];
                const float *XD[IK_MAXT], *XF[IK_MAXT];
                float *Y[IK_MAXT];
                for (int t = 0; t < T; t++) { XQ[t] = b->actq + (size_t)t * F; XD[t] = b->actd + (size_t)t * F / CH; XF[t] = b->act + (size_t)t * F; Y[t] = b->y + (size_t)t * E; }
                const Job jb[1] = { { &l->down, 0, XF, JQ(XQ), XD, Y, NULL } };
                ik_run_jobs(jb, 1, T, &me);
            }
            DGATHER(DG_Y, y, elo, ehi, T, E);
            for (int c = 0; c < nch; c++)
                if (own(c, nch, &me))
                    for (int t = 0; t < T; t++) {
                        float *x = b->x + (size_t)t * E + c * CH;
                        const float *y = b->y + (size_t)t * E + c * CH;
                        for (int i = 0; i < CH; i++) x[i] += y[i];
                        b->st[(size_t)t * nch + c] = dotf(x, x, CH);
                    }
            DSYNC();
        }
        /* output norm of the draft slots 1..nd; base logits through the target's lm_head */
        for (int c = 0; c < nch; c++)
            if (own(c, nch, &me))
                for (int t = 1; t < T; t++) {
                    const float iv = 1.0f / sqrtf(red(b->st, t, nch) / (float)E + d->eps);
                    const float *x = b->x + (size_t)t * E + c * CH;
                    float *h = b->hid + (size_t)t * E + c * CH;
                    for (int i = 0; i < CH; i++) h[i] = x[i] * iv * d->out_norm[c * CH + i];
                    ik_quant_x(b->hidq + (size_t)t * E + c * CH, b->hidd + (size_t)t * nch + c, h, CH);
                }
        DSYNC();
        {
            const int8_t *XQ[IK_MAXT];
            const float *XD[IK_MAXT], *X[IK_MAXT];
            float *Y[IK_MAXT];
            for (int t = 1; t < T; t++) {
                XQ[t - 1] = b->hidq + (size_t)t * E; XD[t - 1] = b->hidd + (size_t)t * nch;
                X[t - 1] = b->hid + (size_t)t * E; Y[t - 1] = b->base + (size_t)t * m->nvp;
            }
            const Job jb[1] = { { &m->out, 0, X, ik_have_q8(m->out.type) ? JQ(XQ) : NULL, XD, Y, NULL } };
            ik_run_jobs(jb, 1, nd, &me);
        }
        /* the Markov RNN head, left to right: state, w1[prev], hidden_i, f_rnn -> joint_proj */
        int prev = anchor;
        const float *frnn = b->frnn + (size_t)fs * E;
        if (me.r == 0) for (int i = 0; i < R; i++) b->state[i] = 0.0f;
        DSYNC();
        for (int i = 1; i <= nd; i++) {
            const int njc = d->NJ / CH;
            for (int c = 0; c < njc; c++)
                if (own(c, njc, &me)) {
                    for (int k = c * CH; k < (c + 1) * CH; k++) {
                        float v;
                        if (k < R) v = b->state[k];
                        else if (k < 2 * R) {
                            union { uint32_t u; float f; } cv;
                            cv.u = (uint32_t)d->w1[(size_t)prev * R + (k - R)] << 16;
                            v = cv.f;
                        } else if (k < 2 * R + E) v = b->hid[(size_t)i * E + (k - 2 * R)];
                        else v = frnn[k - 2 * R - E];
                        b->joint[k] = v;
                    }
                    ik_quant_x(b->jq + (size_t)c * CH, b->jd + c, b->joint + (size_t)c * CH, CH);
                }
            DSYNC();
            {
                const int8_t *XQ[1] = { b->jq };
                const float *XD[1] = { b->jd }, *XF[1] = { b->joint };
                float *Y[1] = { b->jout };
                const Job jb[1] = { { &d->joint, 0, XF, JQ(XQ), XD, Y, NULL } };
                ik_run_jobs(jb, 1, 1, &me);
            }
            DGATHER(DG_J, jout, d->joint.lo, d->joint.hi, 1, 0);
            for (int c = 0; c < R / CH; c++)
                if (own(c, R / CH, &me)) {
                    for (int k = c * CH; k < (c + 1) * CH; k++) {
                        const float gt = sigm(b->jout[k] + d->joint_b[k]);
                        const float cand = tanhf(b->jout[R + k] + d->joint_b[R + k]);
                        b->state[k] = cand + gt * (b->state[k] - cand);
                        b->mk[k] = tanhf(b->jout[2 * R + k] + d->joint_b[2 * R + k]);
                    }
                    ik_quant_x(b->mkq + (size_t)c * CH, b->mkd + c, b->mk + (size_t)c * CH, CH);
                }
            DSYNC();
            {
                const int8_t *XQ[1] = { b->mkq };
                const float *XD[1] = { b->mkd }, *XF[1] = { b->mk };
                float *Y[1] = { b->bias };
                const Job jb[1] = { { &d->w2, 0, XF, JQ(XQ), XD, Y, NULL } };
                ik_run_jobs(jb, 1, 1, &me);
            }
            DSYNC();
            /* soft-capped base + bias over this group's vocab slice: thread, group, then global argmax */
            {
                const float *bl = b->base + (size_t)i * m->nvp;
                const int v0 = d->vlo[g], nv = d->vhi[g] - v0;
                const int a = v0 + (int)((long)nv * me.r / me.n), z = v0 + (int)((long)nv * (me.r + 1) / me.n);
                float bv = -INFINITY;
                int bi = -1;
                for (int v = a; v < z; v++) {
                    float col = bl[v] + b->bias[v] + d->w2_b[v];
                    if (d->cap > 0) col = d->cap * tanhf(col / d->cap);
                    if (col > bv) { bv = col; bi = v; }
                }
                b->tbest[2 * me.r] = bv;
                b->tbest[2 * me.r + 1] = (float)bi;
            }
            DSYNC();
            if (me.r == 0) {
                float bv = -INFINITY, bi = -1;
                for (int r = 0; r < me.n; r++)
                    if (b->tbest[2 * r + 1] >= 0 && b->tbest[2 * r] > bv) { bv = b->tbest[2 * r]; bi = b->tbest[2 * r + 1]; }
                b->best[2 * g] = bv;
                b->best[2 * g + 1] = bi;
            }
            DGATHER(DG_BEST, best, blo, bhi, 1, 0);
            {
                float bv = -INFINITY, bi = -1;
                for (int h = 0; h < G; h++)
                    if (b->best[2 * h + 1] >= 0 && b->best[2 * h] > bv) { bv = b->best[2 * h]; bi = b->best[2 * h + 1]; }
                prev = (int)bi;
            }
            if (g == 0 && me.r == 0) toks[i - 1] = prev;
        }
    }
    for (int i = 0; i < nd; i++) {
        if (toks[i] < 0) return -1;
        out[i] = toks[i];
    }
    d->blocks++;
    d->drafted += nd;
    d->t_draft += ik_now() - t0;
    return nd;
}
