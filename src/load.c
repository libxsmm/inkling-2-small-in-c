/* SPDX-License-Identifier: Apache-2.0 */
/* load.c - thread groups (one per NUMA node), the GGUF weight loader and the per-group
 * weight slices of the tensor-parallel layout (see forward.c). */
#define _GNU_SOURCE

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
            if (ik_g.ng == IK_MAXG) g = IK_MAXG - 1;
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

void *ik_alloc_node(size_t n, int node)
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

/* ------------------------------------------------------------------ slicing */
/* [lo, hi) of n items for group g by the groups' thread shares */
static void share(int n, int *lo, int *hi)
{
    for (int g = 0; g < ik_g.ng; g++) {
        lo[g] = (int)((long)n * ik_g.cum[g] / ik_g.cum[ik_g.ng]);
        hi[g] = (int)((long)n * ik_g.cum[g + 1] / ik_g.cum[ik_g.ng]);
    }
}

static void scaled(const int *a, const int *b, int unit, int *lo, int *hi)
{
    for (int g = 0; g < ik_g.ng; g++) { lo[g] = a[g] * unit; hi[g] = b[g] * unit; }
}

/* ------------------------------------------------------------------ load */
static const IkTensor *need(IkModel *m, const char *name, int64_t ne0, int64_t ne1, int64_t ne2)
{
    const IkTensor *t = ik_gguf_find(&m->g, name);
    if (!t) { fprintf(stderr, "ink2: missing tensor %s\n", name); return NULL; }
    if (t->ne[0] != ne0 || t->ne[1] != ne1 || t->ne[2] != ne2 || t->ne[3] != 1) {
        fprintf(stderr, "ink2: %s has shape [%lld %lld %lld %lld], want [%lld %lld %lld]\n", name,
                (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3],
                (long long)ne0, (long long)ne1, (long long)ne2);
        return NULL;
    }
    if (t->nbytes < 0) { fprintf(stderr, "ink2: %s: unsupported type %d\n", name, t->type); return NULL; }
    return t;
}

/* matrices allocated but not yet read; load_flush reads them all at once */
#define MAXPEND 4096
static struct { IkMat *w; const IkTensor *t; } pend[MAXPEND];
static int npend;

/* Group g gets rows [lo[g], hi[g]) of every expert (lo == NULL: one unsplit copy). With
 * pair, the units are f in [0, out/2) and each f brings rows f and f + out/2. */
static int load_mat(IkModel *m, IkMat *w, const char *name, int in, int out, int nexp,
                    const int *lo, const int *hi, int pair)
{
    const IkTensor *t = need(m, name, in, out, nexp);
    if (!t) return -1;
    if (t->type != IK_F32 && t->type != IK_BF16 && t->type != IK_Q8_0 && t->type != IK_Q6_K &&
        t->type != IK_Q5_K && t->type != IK_IQ2_XS && t->type != IK_IQ3_XXS && t->type != IK_IQ4_XS) {
        fprintf(stderr, "ink2: %s: type %s has no kernel\n", name, ik_type_name(t->type));
        return -1;
    }
    memset(w, 0, sizeof *w);
    w->type = t->type; w->in = in; w->out = out; w->nexp = nexp;
    w->pair = pair ? out / 2 : 0;
    w->rb = ik_row_bytes(t->type, in);
    w->ng = lo ? ik_g.ng : 1;
    for (int g = 0; g < w->ng; g++) {
        w->lo[g] = lo ? lo[g] : 0;
        w->hi[g] = lo ? hi[g] : (pair ? out / 2 : out);
        const int node = lo && ik_g.node[g] >= 0 ? ik_g.node[g] : -1;
        w->gp[g] = (unsigned char *)ik_alloc_node((size_t)ik_mat_rows(w, g) * w->rb * nexp, node);
        if (!w->gp[g]) return -1;
    }
    if (npend == MAXPEND) { fprintf(stderr, "ink2: too many tensors\n"); return -1; }
    pend[npend].w = w;
    pend[npend].t = t;
    npend++;
    m->bytes += (size_t)t->nbytes;
    return 0;
}

/* Read every pending matrix in one parallel pass: fixed-size chunks of all tensors spread
 * over all threads (many reads in flight on NFS-over-RDMA), each row copied to every
 * group whose range holds it. */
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
                const int u = w->pair ? r % w->pair : r, half = w->pair ? r / w->pair : 0;
                /* a row may straddle the chunk boundary: copy the part inside this chunk */
                const size_t s0 = p < b0 ? b0 - p : 0, s1 = p + w->rb > b0 + n ? b0 + n - p : w->rb;
                for (int g = 0; g < w->ng; g++) {
                    if (u < w->lo[g] || u >= w->hi[g]) continue;
                    const size_t lr = w->pair ? 2 * (size_t)(u - w->lo[g]) + (size_t)half : (size_t)(u - w->lo[g]);
                    unsigned char *dst = w->gp[g] + ((size_t)e * ik_mat_rows(w, g) + lr) * w->rb;
                    memcpy(dst + s0, buf + (p + s0 - b0), s1 - s0);
                }
            }
        }
        free(buf);
    }
    const double t1 = ik_now();
    printf("ink2: %d tensors, %.2f GB in %.1f s (%.2f GB/s)\n", npend, nb / 1e9, t1 - t0, nb / 1e9 / (t1 - t0));
    free(cum);
    npend = 0;
    if (bad) fprintf(stderr, "ink2: weight read failed\n");
    return bad ? -1 : 0;
}

/* Small tensors (norms, queries, conv taps, clip tables, rel bias, expert bias) go to one
 * arena, dequantized to fp32; after loading it is copied to every group's node and forward
 * reads them through IK_P(m, g, ptr). */
static char *arena;
static size_t arena_used, arena_cap;

static float *load_f32(IkModel *m, const char *name, int64_t ne0, int64_t ne1, int optional)
{
    const IkTensor *t = ik_gguf_find(&m->g, name);
    if (!t && optional) return NULL;
    t = need(m, name, ne0, ne1, 1);
    if (!t) return NULL;
    const size_t sz = ((size_t)(ne0 * ne1) * sizeof(float) + 63) / 64 * 64;
    if (arena_used + sz > arena_cap) { fprintf(stderr, "ink2: small-tensor arena full\n"); return NULL; }
    void *raw = malloc((size_t)t->nbytes);
    float *f = (float *)(arena + arena_used);
    if (!raw || ik_gguf_read(&m->g, t->shard, t->off, t->nbytes, raw)) { free(raw); return NULL; }
    ik_dequant(t->type, raw, f, ne0 * ne1);
    free(raw);
    arena_used += sz;
    m->bytes += (size_t)t->nbytes;
    return f;
}

#define LF(dst, name, n0, n1) do { if (!((dst) = load_f32(m, name, n0, n1, 0))) return -1; } while (0)

int ik_model_load(IkModel *m, const char *path)
{
    memset(m, 0, sizeof *m);
    ik_gq_init();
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
        m->n_swa <= 0 || m->NC < 2 || m->NC > 16 || m->bs <= 0 || m->L / m->bs + 2 > IK_MAX_BLOCKS ||
        m->nv <= 0 || m->nvp < m->nv || m->eps <= 0 || m->qk_clip <= 0 || m->rel_clip <= 0 ||
        m->floor_ <= 0 || m->alpha < 0 || m->beta <= 0 || !pat || !pat->a || pat->na != m->L ||
        m->E % 256 || m->F % 256 || m->NE > 1024 || m->D > 256) {
        fprintf(stderr, "ink2: metadata does not describe a usable inkling2 model\n");
        return -1;
    }
    const int E = m->E, H = m->H, KV = m->KV, D = m->D, R = m->R, NC = m->NC, KVD = KV * D, G = ik_g.ng;
    if (G > H) { fprintf(stderr, "ink2: %d groups but only %d heads\n", G, H); return -1; }
    /* heads evenly per group, and the kv heads those q heads use */
    for (int gg = 0; gg < G; gg++) {
        m->h0[gg] = H * gg / G;
        m->h1[gg] = H * (gg + 1) / G;
        m->kv0[gg] = m->h0[gg] / (H / KV);
        m->kv1[gg] = (m->h1[gg] - 1) / (H / KV) + 1;
    }
    int qlo[IK_MAXG], qhi[IK_MAXG], rlo[IK_MAXG], rhi[IK_MAXG], slo[IK_MAXG], shi[IK_MAXG];
    int klo[IK_MAXG], khi[IK_MAXG], clo[IK_MAXG], chi[IK_MAXG];
    int elo[IK_MAXG], ehi[IK_MAXG], nlo[IK_MAXG], nhi[IK_MAXG], flo[IK_MAXG], fhi[IK_MAXG], vlo[IK_MAXG], vhi[IK_MAXG];
    scaled(m->h0, m->h1, D, qlo, qhi);
    scaled(m->h0, m->h1, R, rlo, rhi);
    scaled(m->h0, m->h1, 1, slo, shi);
    scaled(m->kv0, m->kv1, D, klo, khi);
    scaled(m->kv0, m->kv1, NC, clo, chi);
    share(E, elo, ehi);
    share(m->NE, nlo, nhi);
    share(m->F, flo, fhi);
    share(m->nvp, vlo, vhi);
    arena_cap = (size_t)256 << 20;
    arena = (char *)malloc(arena_cap);
    arena_used = 0;
    if (load_mat(m, &m->embd, "token_embd.weight", E, m->nvp, 1, NULL, NULL, 0) ||
        load_mat(m, &m->out, "output.weight", E, m->nvp, 1, vlo, vhi, 0))
        return -1;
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
        if (load_mat(m, &l->wq, NM("attn_q.weight"), E, H * D, 1, qlo, qhi, 0) ||
            load_mat(m, &l->wgate, NM("attn_gate.weight"), E, H * D, 1, qlo, qhi, 0) ||
            load_mat(m, &l->wk, NM("attn_k.weight"), E, KVD, 1, klo, khi, 0) ||
            load_mat(m, &l->wv, NM("attn_v.weight"), E, KVD, 1, klo, khi, 0) ||
            load_mat(m, &l->wrel, NM("attn_rel.weight"), E, R * H, 1, rlo, rhi, 0) ||
            load_mat(m, &l->wsink, NM("attn_sink_proj.weight"), E, H, 1, slo, shi, 0) ||
            load_mat(m, &l->wo, NM("attn_output.weight"), H * D, E, 1, elo, ehi, 0) ||
            load_mat(m, &l->router, NM("ffn_gate_inp.weight"), E, m->NE, 1, nlo, nhi, 0) ||
            load_mat(m, &l->gate_up, NM("ffn_gate_up_exps.weight"), E, 2 * m->F, m->NE, flo, fhi, 1) ||
            load_mat(m, &l->down, NM("ffn_down_exps.weight"), m->F, E, m->NE, elo, ehi, 0))
            return -1;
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
            if (load_mat(m, &l->wkcp, NM("attn_k_conv_proj.weight"), E, NC * KV, 1, clo, chi, 0) ||
                load_mat(m, &l->wvcp, NM("attn_v_conv_proj.weight"), E, NC * KV, 1, clo, chi, 0))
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
    for (int gg = 0; gg < G; gg++) {
        char *rep = (char *)ik_alloc_node(arena_used, ik_g.node[gg]);
        if (!rep) return -1;
        memcpy(rep, arena, arena_used);
        m->sp_off[gg] = rep - arena;
    }
    printf("ink2: %s | layers %d E %d heads %d/%d x %d | experts %d top%d ff %d | swa %d ext %d | vocab %d (%d) | %.2f GB\n",
           g->arch, m->L, E, H, KV, D, m->NE, m->K, m->F, m->n_swa, m->ext, m->nv, m->nvp, m->bytes / 1e9);
    return 0;
}

void ik_model_free(IkModel *m)
{
    /* process-lifetime weights; only the file handles are released */
    ik_gguf_close(&m->g);
}
