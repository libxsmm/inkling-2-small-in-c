/* SPDX-License-Identifier: Apache-2.0 */
/* model.c - Inkling-2 weights from GGUF, decode state, and the one-token forward step.
 * The executable spec is tools/ink2_ref.py (validated against llama.cpp's inkling2 graph). */
#define _GNU_SOURCE

#include <math.h>
#include <fcntl.h>
#include <numa.h>
#include <numaif.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include "gq.h"
#include "ink2.h"
#include "team.h"

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

int ik_prof_on;
double ik_prof_s[IKP_N];
const char *const ik_prof_name[IKP_N] = {
    "embed", "attnres mix+norms", "qkv proj", "qkv post", "attention", "attn out+conv",
    "router", "experts gate_up", "experts down", "moe out+conv", "lm_head"
};

/* ------------------------------------------------------------------ groups */
IkGroups ik_g;

void ik_groups_init(void)
{
    static int done;
    if (done) return;
    done = 1;
    const int nth = omp_get_max_threads();
    int node_of[1024];
    const int ng_env = getenv("INK_GROUPS") ? atoi(getenv("INK_GROUPS")) : 0;
    const int flat = ng_env == 1;
#pragma omp parallel
    node_of[omp_get_thread_num()] = flat || numa_available() < 0 ? -1 : numa_node_of_cpu(sched_getcpu());
    /* INK_GROUPS=k >= 2: k equal groups with no NUMA binding (tests group-count invariance) */
    if (ng_env >= 2)
        for (int t = 0; t < nth && t < 1024; t++) node_of[t] = -2 - (int)((long)t * ng_env / nth);
    memset(&ik_g, 0, sizeof ik_g);
    for (int t = 0; t < nth && t < 1024; t++) {
        int g = 0;
        while (g < ik_g.ng && ik_g.node[g] != node_of[t]) g++;
        if (g == ik_g.ng) {
            if (ik_g.ng == IK_MAXG) { g = IK_MAXG - 1; }
            else { ik_g.node[g] = node_of[t]; ik_g.ng++; }
        }
        ik_g.grp[t] = g;
        ik_g.rank[t] = ik_g.nth[g]++;
    }
    for (int g = 0; g < ik_g.ng; g++) ik_g.cum[g + 1] = ik_g.cum[g] + ik_g.nth[g];
    printf("ink2: %d threads in %d group(s):", nth, ik_g.ng);
    for (int g = 0; g < ik_g.ng; g++) printf(" node %d x%d", ik_g.node[g], ik_g.nth[g]);
    printf("\n");
}

/* ------------------------------------------------------------------ load */
static void *alloc_node(size_t n, int node)
{
    const size_t a = (size_t)2 << 20, sz = n ? (n + a - 1) / a * a : a;
    void *p = NULL;
    if (posix_memalign(&p, a, sz)) return NULL;
    madvise(p, sz, MADV_HUGEPAGE);
    if (node >= 0) {
        unsigned long mask[16] = { 0 };
        mask[node / 64] |= 1ul << (node % 64);
        if (mbind(p, sz, MPOL_BIND, mask, 1024, 0)) perror("mbind");
    }
    return p;
}

static const IkTensor *need(IkModel *m, const char *name, int type, int64_t ne0, int64_t ne1, int64_t ne2)
{
    const IkTensor *t = ik_gguf_find(&m->g, name);
    if (!t) { fprintf(stderr, "ink2: missing tensor %s\n", name); return NULL; }
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != ne2 || t->ne[3] != 1) {
        fprintf(stderr, "ink2: %s has shape [%lld %lld %lld %lld], want [%lld %lld %lld]\n", name,
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                (long long)ne0, (long long)ne1, (long long)ne2);
        return NULL;
    }
    if (type >= 0 && t->type != type) {
        fprintf(stderr, "ink2: %s is %s, want %s\n", name, ik_type_name(t->type), ik_type_name(type));
        return NULL;
    }
    if (t->nbytes < 0) { fprintf(stderr, "ink2: %s: unsupported type %d\n", name, t->type); return NULL; }
    return t;
}

/* matrices allocated but not yet read; load_flush reads them all at once */
#define MAXPEND 4096
static struct { IkMat *w; const IkTensor *t; } pend[MAXPEND];
static int npend;

static int load_mat_g(IkModel *m, IkMat *w, const char *name, int in, int out, int nexp, int split)
{
    const IkTensor *t = need(m, name, -1, in, out, nexp);
    if (!t) return -1;
    if (t->type != IK_F32 && t->type != IK_BF16 && t->type != IK_Q8_0 && t->type != IK_Q6_K &&
        t->type != IK_Q5_K && t->type != IK_IQ2_XS && t->type != IK_IQ3_XXS && t->type != IK_IQ4_XS) {
        fprintf(stderr, "ink2: %s: type %s has no kernel\n", name, ik_type_name(t->type));
        return -1;
    }
    memset(w, 0, sizeof *w);
    w->type = t->type; w->in = in; w->out = out; w->nexp = nexp;
    w->rb = ik_row_bytes(t->type, in);
    w->ng = split ? ik_g.ng : 1;
    /* rows by thread share, so every group streams about the same bytes */
    for (int g = 0; g <= w->ng; g++)
        w->r0[g] = split ? (int)((long)out * ik_g.cum[g] / ik_g.cum[ik_g.ng]) : (g ? out : 0);
    int bad = 0;
    for (int g = 0; g < w->ng; g++) {
        const size_t rows = (size_t)(w->r0[g + 1] - w->r0[g]);
        w->gp[g] = (unsigned char *)alloc_node(rows * w->rb * nexp, split && ik_g.node[g] >= 0 ? ik_g.node[g] : -1);
        if (!w->gp[g]) return -1;
    }
    if (npend == MAXPEND) { fprintf(stderr, "ink2: too many tensors\n"); return -1; }
    pend[npend].w = w;
    pend[npend].t = t;
    npend++;
    (void)bad;
    m->bytes += (size_t)t->nbytes;
    return 0;
}

/* Read every pending matrix in one parallel pass: the node-bound pages are first faulted in
 * parallel, then fixed-size chunks of all tensors are spread over all threads (many reads
 * in flight on the NFS-over-RDMA /scratch), each row scattered to its group's slice. */
#define LCHUNK ((size_t)8 << 20)
static int load_flush(IkModel *m)
{
    const double t0 = ik_now();
    size_t nb = 0, *cum = (size_t *)malloc(sizeof(size_t) * (npend + 1));
    cum[0] = 0;
    for (int i = 0; i < npend; i++) {
        nb += (size_t)pend[i].t->nbytes;
        cum[i + 1] = cum[i] + ((size_t)pend[i].t->nbytes + LCHUNK - 1) / LCHUNK;
    }
    /* fault: 2 MB steps over every slice */
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t k = 0; k < (size_t)npend * IK_MAXG; k++) {
        const IkMat *w = pend[k / IK_MAXG].w;
        const int g = (int)(k % IK_MAXG);
        if (g >= w->ng) continue;
        const size_t sz = (size_t)(w->r0[g + 1] - w->r0[g]) * w->rb * w->nexp;
        for (size_t o = 0; o < sz; o += (size_t)2 << 20) w->gp[g][o] = 0;
    }
    const double t1 = ik_now();
    int bad = 0;
#pragma omp parallel reduction(| : bad)
    {
        unsigned char *buf = (unsigned char *)malloc(LCHUNK);
#pragma omp for schedule(dynamic, 1)
        for (size_t ci = 0; ci < cum[npend]; ci++) {
            int i = 0;
            while (ci >= cum[i + 1]) i++;
            const IkMat *w = pend[i].w;
            const IkTensor *t = pend[i].t;
            const size_t total = (size_t)t->nbytes, b0 = (ci - cum[i]) * LCHUNK;
            const size_t n = total - b0 < LCHUNK ? total - b0 : LCHUNK;
            if (!buf || ik_gguf_read(&m->g, t->shard, t->off + (int64_t)b0, (int64_t)n, buf)) { bad = 1; continue; }
            size_t row = b0 / w->rb;
            for (size_t p = row * w->rb; p < b0 + n; row++, p += w->rb) {
                const int e = (int)(row / (size_t)w->out), r = (int)(row % (size_t)w->out);
                int g = 0;
                while (r >= w->r0[g + 1]) g++;
                const size_t rows = (size_t)(w->r0[g + 1] - w->r0[g]);
                unsigned char *dst = w->gp[g] + ((size_t)e * rows + (size_t)(r - w->r0[g])) * w->rb;
                /* a row may straddle the chunk boundary: copy the part inside this chunk */
                const size_t s0 = p < b0 ? b0 - p : 0, s1 = p + w->rb > b0 + n ? b0 + n - p : w->rb;
                memcpy(dst + s0, buf + (p + s0 - b0), s1 - s0);
            }
        }
        free(buf);
    }
    const double t2 = ik_now();
    printf("ink2: %d tensors, %.2f GB: fault %.1f s, read %.1f s (%.2f GB/s)\n", npend, nb / 1e9,
           t1 - t0, t2 - t1, nb / 1e9 / (t2 - t1));
    free(cum);
    npend = 0;
    if (bad) fprintf(stderr, "ink2: weight read failed\n");
    return bad ? -1 : 0;
}

static int load_mat(IkModel *m, IkMat *w, const char *name, int in, int out, int nexp)
{
    return load_mat_g(m, w, name, in, out, nexp, 1);
}

/* small tensor of any float type -> fp32 */
static float *load_f32(IkModel *m, const char *name, int64_t ne0, int64_t ne1, int optional)
{
    const IkTensor *t = ik_gguf_find(&m->g, name);
    if (!t && optional) return NULL;
    t = need(m, name, -1, ne0, ne1, 1);
    if (!t) return NULL;
    void *raw = malloc((size_t)t->nbytes);
    float *f = (float *)malloc(sizeof(float) * (size_t)(ne0 * ne1));
    if (!raw || !f || ik_gguf_read(&m->g, t->shard, t->off, t->nbytes, raw)) { free(raw); free(f); return NULL; }
    ik_dequant(t->type, raw, f, ne0 * ne1);
    free(raw);
    m->bytes += (size_t)t->nbytes;
    return f;
}

#define LF(dst, name, n0, n1) do { if (!((dst) = load_f32(m, name, n0, n1, 0))) return -1; } while (0)

int ik_model_load(IkModel *m, const char *path)
{
    memset(m, 0, sizeof *m);
    ik_groups_init();
    if (ik_gguf_open(&m->g, path)) return -1;
    IkGguf *g = &m->g;
    /* INK_DROP_CACHE=1: evict the shards from the page cache, for cold-load measurements */
    if (getenv("INK_DROP_CACHE") && atoi(getenv("INK_DROP_CACHE")) > 0)
        for (int i = 0; i < g->nshard; i++) posix_fadvise(g->fd[i], 0, 0, POSIX_FADV_DONTNEED);
    if (strcmp(g->arch, "inkling2")) { fprintf(stderr, "ink2: architecture '%s', want inkling2\n", g->arch); return -1; }
    m->L = (int)ik_gguf_num(g, "block_count", 0);
    m->E = (int)ik_gguf_num(g, "embedding_length", 0);
    m->H = (int)ik_gguf_num(g, "attention.head_count", 0);
    m->KV = (int)ik_gguf_num(g, "attention.head_count_kv", 0);
    m->D = (int)ik_gguf_num(g, "attention.key_length", 0);
    m->NE = (int)ik_gguf_num(g, "expert_count", 0);
    m->K = (int)ik_gguf_num(g, "expert_used_count", 0);
    m->F = (int)ik_gguf_num(g, "expert_feed_forward_length", 0);
    m->R = (int)ik_gguf_num(g, "attention.relative_length", 0);
    m->ext = (int)ik_gguf_num(g, "attention.relative_extent", 0);
    m->n_swa = (int)ik_gguf_num(g, "attention.sliding_window", 0);
    m->NC = (int)ik_gguf_num(g, "shortconv.l_cache", 0);
    m->bs = (int)ik_gguf_num(g, "attn_res.block_size", 0);
    m->nv = (int)ik_gguf_num(g, "vocab_size_unpadded", 0);
    m->nvp = (int)ik_gguf_num(g, "vocab_size", 0);
    m->eps = (float)ik_gguf_num(g, "attention.layer_norm_rms_epsilon", 0);
    m->qk_clip = (float)ik_gguf_num(g, "attention.qk_clip", 0);
    m->rel_clip = (float)ik_gguf_num(g, "attention.relative_clip", 0);
    m->floor_ = (float)ik_gguf_num(g, "attention.log_scale_floor", 0);
    m->alpha = (float)ik_gguf_num(g, "attention.log_scale_alpha", -1);
    m->beta = (float)ik_gguf_num(g, "activation.situ_beta", 0);
    m->lbeta = (float)ik_gguf_num(g, "activation.situ_linear_beta", 0);
    m->wscale = (float)ik_gguf_num(g, "expert_weights_scale", 1.0);
    m->cap = (float)ik_gguf_num(g, "final_logit_softcapping", 0.0);
    char key[192];
    snprintf(key, sizeof key, "%s.attention.sliding_window_pattern", g->arch);
    const IkKv *pat = ik_gguf_kv(g, key);
    if (m->L <= 0 || m->E <= 0 || m->H <= 0 || m->KV <= 0 || m->H % m->KV || m->D <= 0 || m->NE <= 0 ||
        m->K <= 0 || m->K > IK_MAX_TOPK || m->K > m->NE || m->F <= 0 || m->R <= 0 || m->ext <= 0 ||
        m->n_swa <= 0 || m->NC < 2 || m->bs <= 0 || m->L / m->bs + 2 > IK_MAX_BLOCKS || m->nv <= 0 ||
        m->nvp < m->nv || m->eps <= 0 || m->qk_clip <= 0 || m->rel_clip <= 0 || m->floor_ <= 0 ||
        m->alpha < 0 || m->beta <= 0 || !pat || !pat->a || pat->na != m->L) {
        fprintf(stderr, "ink2: metadata does not describe a usable inkling2 model\n");
        return -1;
    }
    const int E = m->E, H = m->H, KV = m->KV, D = m->D, R = m->R, NC = m->NC, KVD = KV * D;
    if (load_mat_g(m, &m->embd, "token_embd.weight", E, m->nvp, 1, 0) || load_mat(m, &m->out, "output.weight", E, m->nvp, 1)) return -1;
    LF(m->embd_norm, "token_embd_norm.weight", E, 1);
    LF(m->out_norm, "output_norm.weight", E, 1);
    LF(m->out_res_q, "output_res_query.weight", E, 1);
    m->layer = (IkLayer *)calloc((size_t)m->L, sizeof(IkLayer));
    if (!m->layer) return -1;
    for (int il = 0; il < m->L; il++) {
        IkLayer *l = &m->layer[il];
        char n[160];
#define NM(s) (snprintf(n, sizeof n, "blk.%d.%s", il, s), n)
        l->swa = (int)pat->a[il];
        l->ext = l->swa ? m->n_swa : m->ext;
        if (load_mat(m, &l->wq, NM("attn_q.weight"), E, H * D, 1) ||
            load_mat(m, &l->wk, NM("attn_k.weight"), E, KVD, 1) ||
            load_mat(m, &l->wv, NM("attn_v.weight"), E, KVD, 1) ||
            load_mat(m, &l->wo, NM("attn_output.weight"), H * D, E, 1) ||
            load_mat(m, &l->wgate, NM("attn_gate.weight"), E, H * D, 1) ||
            load_mat(m, &l->wrel, NM("attn_rel.weight"), E, R * H, 1) ||
            load_mat(m, &l->wsink, NM("attn_sink_proj.weight"), E, H, 1) ||
            load_mat(m, &l->router, NM("ffn_gate_inp.weight"), E, m->NE, 1) ||
            load_mat(m, &l->gate_up, NM("ffn_gate_up_exps.weight"), E, 2 * m->F, m->NE) ||
            load_mat(m, &l->down, NM("ffn_down_exps.weight"), m->F, E, m->NE))
            return -1;
        if (l->router.type != IK_F32) { fprintf(stderr, "ink2: router must be F32\n"); return -1; }
        LF(l->q_clip, NM("attn_q_clip.weight"), D, H);
        LF(l->rel_clip, NM("attn_rel_clip.weight"), R, H);
        LF(l->rel_bias, NM("attn_rel_bias.weight"), R, l->ext);
        LF(l->k_conv, NM("attn_k_conv.weight"), NC, KVD);
        LF(l->v_conv, NM("attn_v_conv.weight"), NC, KVD);
        LF(l->post_conv, NM("attn_post_conv.weight"), NC, E);
        LF(l->ffn_conv, NM("ffn_post_conv.weight"), NC, E);
        if (l->swa) {
            LF(l->attn_norm, NM("attn_norm.weight"), E, 1);
        } else {
            LF(l->q_norm, NM("attn_q_inp_norm.weight"), E, 1);
            LF(l->k_norm, NM("attn_k_inp_norm.weight"), E, 1);
            LF(l->v_norm, NM("attn_v_inp_norm.weight"), E, 1);
            if (load_mat(m, &l->wkcp, NM("attn_k_conv_proj.weight"), E, NC * KV, 1) ||
                load_mat(m, &l->wvcp, NM("attn_v_conv_proj.weight"), E, NC * KV, 1))
                return -1;
        }
        if (il > 0) {
            l->n_attn_q = l->swa ? 1 : 3;
            LF(l->attn_res_q, NM("attn_res_query.weight"), E, l->n_attn_q);
        }
        LF(l->ffn_res_q, NM("ffn_res_query.weight"), E, 1);
        LF(l->ffn_norm, NM("ffn_norm.weight"), E, 1);
        l->probs_b = load_f32(m, NM("exp_probs_b.bias"), m->NE, 1, 1);
#undef NM
    }
    if (load_flush(m)) return -1;
    printf("ink2: %s | layers %d E %d heads %d/%d x %d | experts %d top%d ff %d | swa %d ext %d | vocab %d (%d) | %.2f GB\n",
           g->arch, m->L, E, H, KV, D, m->NE, m->K, m->F, m->n_swa, m->ext, m->nv, m->nvp, m->bytes / 1e9);
    return 0;
}

void ik_model_free(IkModel *m)
{
    /* process-lifetime weights; only the file handles are released */
    ik_gguf_close(&m->g);
}

/* ------------------------------------------------------------------ state */
struct IkState {
    int ctx, pos, chist;                 /* chist: conv channels per layer */
    float **kc, **vc;                    /* [L] -> [cap][KVD] */
    int *cap;                            /* KV slots per layer */
    float *hist;                         /* [L][chist][NC-1], oldest first */
    /* step scratch, shared by the team */
    float *cur, *blk, *bnorm, *curn, *in3, *xq, *xk, *xv, *q, *gate, *kr, *vr, *rel, *sink, *kdyn, *vdyn;
    float *att, *o, *h, *rlog, *gu, *act, *ye, *logits;
    float *score;                        /* [nth][ctx] attention scratch */
    int8_t *xqq, *actq;
    float *xqd, *actd;
    float *stA, *stB;                    /* chunk partials: depth-mix statistics, input |x|^2 */
};

int ik_state_pos(const IkState *s) { return s->pos; }

static float *fz(size_t n)
{
    float *p = NULL;
    if (posix_memalign((void **)&p, 64, (n ? n : 1) * sizeof(float))) return NULL;
    memset(p, 0, (n ? n : 1) * sizeof(float));
    return p;
}

IkState *ik_state_new(const IkModel *m, int ctx)
{
    IkState *s = (IkState *)calloc(1, sizeof *s);
    const int L = m->L, E = m->E, KVD = m->KV * m->D, HD = m->H * m->D;
    s->ctx = ctx;
    s->chist = 2 * KVD + 2 * E;
    s->kc = (float **)calloc((size_t)L, sizeof(float *));
    s->vc = (float **)calloc((size_t)L, sizeof(float *));
    s->cap = (int *)calloc((size_t)L, sizeof(int));
    for (int il = 0; il < L; il++) {
        s->cap[il] = m->layer[il].swa && m->n_swa < ctx ? m->n_swa : ctx;
        s->kc[il] = fz((size_t)s->cap[il] * KVD);
        s->vc[il] = fz((size_t)s->cap[il] * KVD);
    }
    s->hist = fz((size_t)L * s->chist * (m->NC - 1));
    s->cur = fz(E); s->blk = fz((size_t)IK_MAX_BLOCKS * E); s->bnorm = fz((size_t)IK_MAX_BLOCKS * E);
    s->curn = fz(E); s->in3 = fz(3 * (size_t)E); s->xq = fz(E); s->xk = fz(E); s->xv = fz(E);
    s->q = fz(HD); s->gate = fz(HD); s->kr = fz(KVD); s->vr = fz(KVD); s->rel = fz((size_t)m->R * m->H);
    s->sink = fz(m->H); s->kdyn = fz((size_t)m->NC * m->KV); s->vdyn = fz((size_t)m->NC * m->KV);
    s->att = fz(HD); s->o = fz(E); s->h = fz(E); s->rlog = fz(m->NE);
    s->gu = fz((size_t)m->K * 2 * m->F); s->act = fz((size_t)m->K * m->F); s->ye = fz((size_t)m->K * E);
    s->logits = fz(m->nvp);
    s->score = fz((size_t)omp_get_max_threads() * (ctx + 1));
    s->xqq = (int8_t *)malloc((size_t)E); s->xqd = fz(E / IK_QK + 1);
    s->actq = (int8_t *)malloc((size_t)m->K * m->F); s->actd = fz((size_t)m->K * (m->F / IK_QK + 1));
    s->stA = fz((size_t)(1 + 3 * (IK_MAX_BLOCKS + 1)) * (E / 256 + 1));
    s->stB = fz((size_t)3 * (E / 256 + 1));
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

/* Elementwise work runs on CH-element chunks, chunk c owned by one thread. Every reduction
 * is a sum of per-chunk partials (fixed chunk size) added in chunk order by each thread
 * that needs it, so results do not depend on thread or group counts, no thread re-reads a
 * whole shared vector, and norms fold into the consumer (GEMV outputs scaled by 1/rms). */
#define CH 256

static inline int own(int c, int nch) { return (int)((long)c * ik_nth() / nch) == ik_tid(); }

static inline float red(const float *st, int s, int nch)
{
    float a = 0.0f;
    for (int c = 0; c < nch; c++) a += st[(size_t)s * nch + c];
    return a;
}

/* partials of what the next depth mix needs: |cur|^2, q_j.bnorm_t and q_j.cur */
static void stats_chunk(IkState *s, int E, int nch, int c, const float *q, int nq, int nb)
{
    const int i0 = c * CH;
    s->stA[c] = dotf(s->cur + i0, s->cur + i0, CH);
    for (int j = 0; j < nq; j++) {
        for (int t = 0; t < nb; t++)
            s->stA[(size_t)(1 + j * (nb + 1) + t) * nch + c] = dotf(q + (size_t)j * E + i0, s->bnorm + (size_t)t * E + i0, CH);
        s->stA[(size_t)(1 + j * (nb + 1) + nb) * nch + c] = dotf(q + (size_t)j * E + i0, s->cur + i0, CH);
    }
}

/* Chunk c of the depth mix: in_j = sum_t softmax(q_j . S_t / sqrt(E)) S_t over S = [bnorm, cur/rms]
 * (in_j = cur without queries); writes xo[j] = in_j * wn[j] and the partial |in_j|^2 to
 * stB[j]. Returns 1/rms(cur), which a new block's normalized copy needs. */
static float mix_chunk(IkState *s, int E, int nch, int c, const float *q, int nq, int nb, int nout,
                       const float *const *wn, float *const *xo)
{
    const float inv_c = 1.0f / sqrtf(red(s->stA, 0, nch) / (float)E + 1e-6f);
    float p[3][IK_MAX_BLOCKS + 1];
    const float sc = 1.0f / sqrtf((float)E);
    for (int j = 0; j < nq; j++) {
        float mx = -INFINITY, sum = 0.0f;
        for (int t = 0; t <= nb; t++) {
            float v = red(s->stA, 1 + j * (nb + 1) + t, nch);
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
            if (jj < 0) { in[i] = s->cur[i0 + i]; continue; }
            float acc = 0.0f;
            for (int t = 0; t < nb; t++) acc += p[jj][t] * s->bnorm[(size_t)t * E + i0 + i];
            in[i] = acc + p[jj][nb] * (s->cur[i0 + i] * inv_c);
        }
        for (int i = 0; i < CH; i++) xo[j][i0 + i] = in[i] * wn[j][i0 + i];
        s->stB[(size_t)j * nch + c] = dotf(in, in, CH);
    }
    return inv_c;
}

/* GEMV jobs. Thread t of group g computes rows of group g's slice of every job matrix (its
 * own NUMA node's memory), the group's threads splitting the slices' bytes evenly. Outputs
 * are multiplied by sc (the input's 1/rms) when sc != 1. */
typedef struct { const IkMat *w; int e; const float *x; const int8_t *xq; const float *xd; float *y; float sc; } Job;

static int act_q8 = -1;

static void run_jobs(const Job *j, int n)
{
    const int tid = ik_tid(), g = ik_g.grp[tid], t = ik_g.rank[tid], p = ik_g.nth[g];
    size_t total = 0;
    for (int i = 0; i < n; i++)
        total += (size_t)(j[i].w->r0[g + 1] - j[i].w->r0[g]) * j[i].w->rb;
    const size_t lo = total * (size_t)t / (size_t)p, hi = total * (size_t)(t + 1) / (size_t)p;
    size_t base = 0;
    for (int i = 0; i < n; i++) {
        const IkMat *w = j[i].w;
        const int gr0 = w->r0[g], nr = w->r0[g + 1] - gr0;
        const size_t sz = (size_t)nr * w->rb;
        if (base + sz > lo && base < hi) {
            /* local rows whose first byte lies in [lo, hi) */
            const long r0 = lo <= base ? 0 : (long)((lo - base + w->rb - 1) / w->rb);
            long r1 = hi >= base + sz ? nr : (long)((hi - base + w->rb - 1) / w->rb);
            if (r1 > nr) r1 = nr;
            /* kernels index rows from W's row 0 and write y[row]: shift both to the slice */
            const unsigned char *W = w->gp[g] + (size_t)j[i].e * nr * w->rb;
            float *y = j[i].y + gr0;
            if (r0 < r1) {
                if (j[i].xq) ik_rows_q8(w->type, y, j[i].xq, j[i].xd, W, w->in, (int)r0, (int)r1);
                else ik_rows(w->type, y, j[i].x, W, w->in, (int)r0, (int)r1);
                if (j[i].sc != 1.0f) for (long r = r0; r < r1; r++) y[r] *= j[i].sc;
            }
        }
        base += sz;
    }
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

#define PROF(ph) do { if (ik_prof_on && ik_tid() == 0) { const double t_ = ik_now(); ik_prof_s[ph] += t_ - tp_; tp_ = t_; } } while (0)

/* ------------------------------------------------------------------ forward */
const float *ik_forward(const IkModel *m, IkState *s, int token, int want_logits)
{
    const int E = m->E, H = m->H, KV = m->KV, D = m->D, R = m->R, NC = m->NC, F = m->F, K = m->K;
    const int KVD = KV * D, pos = s->pos, g = H / KV, nch = E / CH, ach = K * F / CH;
    if (pos >= s->ctx || token < 0 || token >= m->nvp || E % CH || F % CH) return NULL;
    if (act_q8 < 0) {
        const char *e = getenv("INK_EXPERT_Q8");
        act_q8 = e && atoi(e) > 0 && ik_have_q8(m->layer[0].gate_up.type);
    }
    const float tau = 1.0f + m->alpha * logf(fmaxf(1.0f, (float)(pos + 1) * (1.0f / m->floor_)));

#pragma omp parallel
    {
        double tp_ = ik_prof_on ? ik_now() : 0;
        long lo, hi;
        int nb = 0;
        float inv_c = 1.0f;
        /* embedding: own chunks of the row, |x|^2 partials; then the norm and layer 0's stats */
        for (int c = 0; c < nch; c++)
            if (own(c, nch)) {
                ik_dequant(m->embd.type, m->embd.gp[0] + (size_t)token * m->embd.rb + (size_t)c * (m->embd.rb / nch), s->o + c * CH, CH);
                s->stB[c] = dotf(s->o + c * CH, s->o + c * CH, CH);
            }
        ik_sync();
        for (int c = 0; c < nch; c++)
            if (own(c, nch)) {
                const float inv = 1.0f / sqrtf(red(s->stB, 0, nch) / (float)E + m->eps);
                for (int i = c * CH; i < (c + 1) * CH; i++) s->cur[i] = s->o[i] * inv * m->embd_norm[i];
                stats_chunk(s, E, nch, c, m->layer[0].attn_res_q, m->layer[0].n_attn_q, 0);
            }
        ik_sync();
        PROF(IKP_EMBED);

        for (int il = 0; il < m->L; il++) {
            const IkLayer *l = &m->layer[il];
            float *hist = s->hist + (size_t)il * s->chist * (NC - 1);
            /* ---- attention inputs: depth mix over the blocks with the input norms folded in */
            const int nout = l->swa ? 1 : 3;
            {
                const float *wn[3] = { l->swa ? l->attn_norm : l->q_norm, l->k_norm, l->v_norm };
                float *xo[3] = { s->xq, s->xk, s->xv };
                for (int c = 0; c < nch; c++)
                    if (own(c, nch)) inv_c = mix_chunk(s, E, nch, c, l->attn_res_q, l->n_attn_q, nb, nout, wn, xo);
            }
            ik_sync();
            PROF(IKP_MIX);
            float inv[3];
            for (int j = 0; j < nout; j++) inv[j] = 1.0f / sqrtf(red(s->stB, j, nch) / (float)E + m->eps);
            const float *xk = l->swa ? s->xq : s->xk, *xv = l->swa ? s->xq : s->xv;
            const float ik_ = l->swa ? inv[0] : inv[1], iv_ = l->swa ? inv[0] : inv[2];
            /* ---- projections */
            {
                Job jb[8] = {
                    { &l->wq, 0, s->xq, NULL, NULL, s->q, inv[0] }, { &l->wgate, 0, s->xq, NULL, NULL, s->gate, inv[0] },
                    { &l->wk, 0, xk, NULL, NULL, s->kr, ik_ }, { &l->wv, 0, xv, NULL, NULL, s->vr, iv_ },
                    { &l->wrel, 0, s->xq, NULL, NULL, s->rel, inv[0] }, { &l->wsink, 0, s->xq, NULL, NULL, s->sink, inv[0] },
                    { &l->wkcp, 0, xk, NULL, NULL, s->kdyn, ik_ }, { &l->wvcp, 0, xv, NULL, NULL, s->vdyn, iv_ } };
                run_jobs(jb, l->swa ? 6 : 8);
            }
            ik_sync();
            PROF(IKP_PROJ);
            /* ---- K/V conv + norms into the cache; Q and R clips. Tasks: KV kv-heads, then H q-heads */
            {
                const int slot = pos % s->cap[il];
                ik_split(KV + H, &lo, &hi);
                for (long tk = lo; tk < hi; tk++) {
                    if (tk < KV) {
                        const int c0 = (int)tk * D, c1 = c0 + D;
                        float *kd = s->kc[il] + (size_t)slot * KVD, *vd = s->vc[il] + (size_t)slot * KVD;
                        conv_ch(kd, s->kr, l->k_conv, hist, l->swa ? NULL : s->kdyn, D, NC, c0, c1);
                        conv_ch(vd, s->vr, l->v_conv, hist + (size_t)KVD * (NC - 1), l->swa ? NULL : s->vdyn, D, NC, c0, c1);
                        clip_vec(kd + c0, D, m->qk_clip);
                        float ss = 0.0f;
                        for (int i = c0; i < c1; i++) ss += vd[i] * vd[i];
                        const float inv = 1.0f / sqrtf(ss / (float)D + m->eps);
                        for (int i = c0; i < c1; i++) vd[i] *= inv;
                    } else {
                        const int h = (int)tk - KV;
                        float *qh = s->q + (size_t)h * D, *rh = s->rel + (size_t)h * R;
                        for (int i = 0; i < D; i++) qh[i] *= l->q_clip[(size_t)h * D + i];
                        clip_vec(qh, D, m->qk_clip);
                        for (int i = 0; i < R; i++) rh[i] *= l->rel_clip[(size_t)h * R + i];
                        clip_vec(rh, R, m->rel_clip);
                        if (!l->swa) {
                            for (int i = 0; i < D; i++) qh[i] *= tau;
                            for (int i = 0; i < R; i++) rh[i] *= tau;
                        }
                    }
                }
            }
            ik_sync();
            PROF(IKP_QKV);
            /* ---- attention, one q head per task */
            {
                const int j0 = l->swa && pos + 1 > m->n_swa ? pos + 1 - m->n_swa : 0;
                const float ksc = 1.0f / sqrtf((float)D);
                float *sc = s->score + (size_t)ik_tid() * (s->ctx + 1);
                ik_split(H, &lo, &hi);
                for (long h = lo; h < hi; h++) {
                    const float *qh = s->q + (size_t)h * D, *rh = s->rel + (size_t)h * R;
                    const int kh = (int)h / g;
                    float mx = 0.0f;   /* the zero sink logit */
                    for (int j = j0; j <= pos; j++) {
                        const int dist = pos - j;
                        const float *kj = s->kc[il] + (size_t)(j % s->cap[il]) * KVD + (size_t)kh * D;
                        float b = 0.0f;
                        if (dist < l->ext) {
                            const float *rb = l->rel_bias + (size_t)dist * R;
                            for (int i = 0; i < R; i++) b += rh[i] * rb[i];
                        }
                        const float v = dotf(qh, kj, D) * ksc + (b - s->sink[h]);
                        sc[j - j0] = v;
                        mx = fmaxf(mx, v);
                    }
                    float sum = expf(-mx);
                    for (int j = j0; j <= pos; j++) { sc[j - j0] = expf(sc[j - j0] - mx); sum += sc[j - j0]; }
                    const float inv = 1.0f / sum;
                    float *ah = s->att + (size_t)h * D;
                    for (int i = 0; i < D; i++) ah[i] = 0.0f;
                    for (int j = j0; j <= pos; j++) {
                        const float *vj = s->vc[il] + (size_t)(j % s->cap[il]) * KVD + (size_t)kh * D;
                        const float pj = sc[j - j0] * inv;
                        for (int i = 0; i < D; i++) ah[i] += pj * vj[i];
                    }
                    for (int i = 0; i < D; i++) ah[i] *= sigm(s->gate[(size_t)h * D + i]);
                }
            }
            ik_sync();
            PROF(IKP_ATTN);
            {
                Job jb[1] = { { &l->wo, 0, s->att, NULL, NULL, s->o, 1.0f } };
                run_jobs(jb, 1);
            }
            ik_sync();
            /* post conv; a new block starts at every bs-th layer (its normalized copy from the
             * attention mix's 1/rms), else residual add; then the MoE mix's statistics */
            {
                const int newblk = il % m->bs == 0;
                for (int c = 0; c < nch; c++)
                    if (own(c, nch)) {
                        const int i0 = c * CH;
                        conv_ch(s->h, s->o, l->post_conv, hist + (size_t)2 * KVD * (NC - 1), NULL, 1, NC, i0, i0 + CH);
                        float *b = s->blk + (size_t)nb * E, *bn = s->bnorm + (size_t)nb * E;
                        for (int i = i0; i < i0 + CH; i++) {
                            if (newblk) { b[i] = s->cur[i]; bn[i] = s->cur[i] * inv_c; s->cur[i] = s->h[i]; }
                            else s->cur[i] += s->h[i];
                        }
                        stats_chunk(s, E, nch, c, l->ffn_res_q, 1, nb + newblk);
                    }
                nb += newblk;
            }
            ik_sync();
            PROF(IKP_OUT);
            /* ---- MoE input: depth mix with the norm folded in; int8 copy per chunk */
            {
                const float *wn[1] = { l->ffn_norm };
                float *xo[1] = { s->h };
                for (int c = 0; c < nch; c++)
                    if (own(c, nch)) {
                        mix_chunk(s, E, nch, c, l->ffn_res_q, 1, nb, 1, wn, xo);
                        if (act_q8) ik_quant_x(s->xqq + c * CH, s->xqd + c, s->h + c * CH, CH);
                    }
            }
            ik_sync();
            PROF(IKP_MIX);
            const float inv_f = 1.0f / sqrtf(red(s->stB, 0, nch) / (float)E + m->eps);
            /* ---- router: sigmoid scores, top-k on score + bias, normalized weights x scale */
            {
                Job jb[1] = { { &l->router, 0, s->h, NULL, NULL, s->rlog, inv_f } };
                run_jobs(jb, 1);
            }
            ik_sync();
            int sel[IK_MAX_TOPK];
            float wsel[IK_MAX_TOPK];
            {
                float best[IK_MAX_TOPK];
                for (int k = 0; k < K; k++) { sel[k] = -1; best[k] = -INFINITY; }
                for (int e = 0; e < m->NE; e++) {
                    const float v = sigm(s->rlog[e]) + (l->probs_b ? l->probs_b[e] : 0.0f);
                    if (v <= best[K - 1]) continue;
                    int k = K - 1;
                    while (k > 0 && v > best[k - 1]) { best[k] = best[k - 1]; sel[k] = sel[k - 1]; k--; }
                    best[k] = v; sel[k] = e;
                }
                float wsum = 0.0f;
                for (int k = 0; k < K; k++) { wsel[k] = sigm(s->rlog[sel[k]]); wsum += wsel[k]; }
                wsum += 1e-20f;
                for (int k = 0; k < K; k++) wsel[k] = wsel[k] / wsum * m->wscale;
            }
            PROF(IKP_ROUTER);
            /* ---- experts */
            {
                Job jb[IK_MAX_TOPK];
                const int q8 = act_q8 && ik_have_q8(l->gate_up.type);
                for (int k = 0; k < K; k++)
                    jb[k] = (Job){ &l->gate_up, sel[k], s->h, q8 ? s->xqq : NULL, s->xqd, s->gu + (size_t)k * 2 * F, inv_f };
                run_jobs(jb, K);
            }
            ik_sync();
            {
                const int q8 = act_q8 && ik_have_q8(l->down.type);
                for (int a = 0; a < ach; a++)
                    if (own(a, ach)) {
                        for (long i = (long)a * CH; i < (long)(a + 1) * CH; i++) {
                            const long k = i / F, f = i % F;
                            const float gt = s->gu[k * 2 * F + f];
                            float up = s->gu[k * 2 * F + F + f];
                            if (m->lbeta > 0) up = m->lbeta * tanhf(up / m->lbeta);
                            s->act[i] = m->beta * tanhf(gt / m->beta) * sigm(gt) * up;
                        }
                        if (q8) ik_quant_x(s->actq + (size_t)a * CH, s->actd + a, s->act + (size_t)a * CH, CH);
                    }
            }
            ik_sync();
            PROF(IKP_EXP_UP);
            {
                Job jb[IK_MAX_TOPK];
                const int q8 = act_q8 && ik_have_q8(l->down.type);
                const int nbk = F / IK_QK;
                for (int k = 0; k < K; k++)
                    jb[k] = (Job){ &l->down, sel[k], s->act + (size_t)k * F, q8 ? s->actq + (size_t)k * F : NULL,
                                   s->actd + (size_t)k * nbk, s->ye + (size_t)k * E, 1.0f };
                run_jobs(jb, K);
            }
            ik_sync();
            PROF(IKP_EXP_DOWN);
            /* weighted expert sum, post conv, residual; then the next depth mix's statistics */
            {
                const int last = il + 1 == m->L;
                const float *nq_q = last ? m->out_res_q : m->layer[il + 1].attn_res_q;
                const int nq = last ? 1 : m->layer[il + 1].n_attn_q;
                for (int c = 0; c < nch; c++)
                    if (own(c, nch)) {
                        const int i0 = c * CH;
                        for (int i = i0; i < i0 + CH; i++) {
                            float acc = 0.0f;
                            for (int k = 0; k < K; k++) acc += wsel[k] * s->ye[(size_t)k * E + i];
                            s->o[i] = acc;
                        }
                        conv_ch(s->h, s->o, l->ffn_conv, hist + (size_t)(2 * KVD + E) * (NC - 1), NULL, 1, NC, i0, i0 + CH);
                        for (int i = i0; i < i0 + CH; i++) s->cur[i] += s->h[i];
                        stats_chunk(s, E, nch, c, nq_q, nq, nb);
                    }
            }
            ik_sync();
            PROF(IKP_FFN_OUT);
        }
        /* ---- output: depth mix with the norm folded in, lm_head, soft cap */
        if (want_logits) {
            const float *wn[1] = { m->out_norm };
            float *xo[1] = { s->h };
            for (int c = 0; c < nch; c++)
                if (own(c, nch)) mix_chunk(s, E, nch, c, m->out_res_q, 1, nb, 1, wn, xo);
            ik_sync();
            const float inv_o = 1.0f / sqrtf(red(s->stB, 0, nch) / (float)E + m->eps);
            Job jb[1] = { { &m->out, 0, s->h, NULL, NULL, s->logits, inv_o } };
            run_jobs(jb, 1);
            ik_sync();
            if (m->cap > 0) {
                ik_split(m->nv, &lo, &hi);
                for (long i = lo; i < hi; i++) s->logits[i] = m->cap * tanhf(s->logits[i] / m->cap);
            }
            PROF(IKP_HEAD);
        }
    }
    s->pos++;
    return want_logits ? s->logits : NULL;
}
