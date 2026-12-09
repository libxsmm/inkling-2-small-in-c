/* SPDX-License-Identifier: Apache-2.0 */
/* ink2.h - Inkling-2 ("inkling2" GGUF arch) inference engine: model, state, forward. */
#ifndef INK2_H
#define INK2_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#define IK_MAX_TOPK   16
#define IK_MAX_BLOCKS 64
#define IK_MAXG       16

/* A weight matrix in its ggml layout: nexp experts x out rows x `in` weights of `type`.
 * Group g (one per NUMA node) holds rows [lo[g], hi[g]) of every expert at gp[g], on its own
 * node (ranges may overlap: kv heads shared by two groups' q heads). With pair = F (expert
 * gate_up, rows [0,F) gate, [F,2F) up), group g holds f in [lo, hi) as interleaved pairs
 * (gate f, up f), so one thread computes both rows of a pair. */
typedef struct {
    int type, in, out, nexp, ng, pair;
    size_t rb;                       /* bytes per row */
    int lo[IK_MAXG], hi[IK_MAXG];
    unsigned char *gp[IK_MAXG];
} IkMat;

static inline int ik_mat_rows(const IkMat *w, int g) { return (w->hi[g] - w->lo[g]) * (w->pair ? 2 : 1); }

/* thread groups: INK_GROUPS=0 (default) one per NUMA node of the bound threads, 1 = flat */
typedef struct {
    int ng, node[IK_MAXG], nth[IK_MAXG], cum[IK_MAXG + 1];
    int grp[1024], rank[1024];       /* by OpenMP thread id */
} IkGroups;
extern IkGroups ik_g;
void ik_groups_init(void);

typedef struct {
    int swa, ext;                    /* sliding-window layer; rel-bias extent */
    IkMat wq, wk, wv, wo, wgate, wrel, wsink, wkcp, wvcp;   /* wkcp/wvcp: global layers */
    float *q_clip, *rel_clip, *rel_bias;                    /* [H][D], [H][R], [ext][R] */
    float *k_conv, *v_conv, *post_conv, *ffn_conv;          /* [C][NC] */
    float *attn_norm, *q_norm, *k_norm, *v_norm;            /* attn_norm (swa) or q/k/v (global) */
    float *attn_res_q;               /* [n_attn_q][E], NULL on layer 0 */
    int n_attn_q;
    float *ffn_res_q, *ffn_norm;
    IkMat router;                    /* F32 [NE][E] */
    float *probs_b;                  /* [NE] or NULL */
    IkMat gate_up, down;             /* [NE][2F][E], [NE][E][F] */
} IkLayer;

typedef struct {
    int L, E, H, KV, D, NE, K, F, R, NC, bs, n_swa, ext, nv, nvp;
    float eps, qk_clip, rel_clip, alpha, beta, lbeta, wscale, cap, floor_;
    IkMat embd, out;
    float *embd_norm, *out_norm, *out_res_q;
    IkLayer *layer;
    int h0[IK_MAXG], h1[IK_MAXG], kv0[IK_MAXG], kv1[IK_MAXG];   /* q heads / kv heads per group */
    ptrdiff_t sp_off[IK_MAXG];       /* small fp32 tensors: group g's node-local copy */
    size_t bytes;                    /* resident weight bytes */
    IkGguf g;
} IkModel;

/* group g's node-local copy of a small fp32 tensor */
#define IK_P(m, g, p) ((p) ? (const float *)((const char *)(p) + (m)->sp_off[g]) : (const float *)0)

void *ik_alloc_node(size_t n, int node);   /* 2 MB aligned, huge pages, NOT zeroed; node < 0: anywhere */

int  ik_model_load(IkModel *m, const char *path);
void ik_model_free(IkModel *m);

typedef struct IkState IkState;

IkState *ik_state_new(const IkModel *m, int ctx);
/* swa_slack: extra sliding-window KV slots, so the state can rewind up to that many positions */
IkState *ik_state_new_slack(const IkModel *m, int ctx, int swa_slack);
void     ik_state_free(IkState *s);
int      ik_state_pos(const IkState *s);
int      ik_state_ctx(const IkState *s);
int      ik_state_swa_slack(const IkState *s);
void     ik_state_reset(IkState *s);
/* The non-positional state (short-conv histories) at the current position, kept in snapshot
 * slot k (0 <= k < IK_SNAPS); restoring it also sets the position. 0 = ok. */
#define IK_SNAPS 8
int      ik_state_snapshot(IkState *s, int k);
int      ik_state_restore(IkState *s, int k);
/* One token at the next position. Returns the logits [nv] when want_logits, else NULL. */
const float *ik_forward(const IkModel *m, IkState *s, int token, int want_logits);
/* T <= IK_MAXT tokens at the next T positions in one sweep (weights and each routed expert read
 * once for all of them); per token bit-identical to T ik_forward calls. lrow[t] (nvp floats) gets
 * token t's logits unless lrow or lrow[t] is NULL. taps (or NULL): [T][ntap_l + 1][E], the
 * inputs of layers tap_l[] and the final-norm output (the DSpark target features). 0 = ok. */
int ik_forward_n(const IkModel *m, IkState *s, const int *tok, int T, float *const *lrow,
                 float *taps, const int *tap_l, int ntap_l);
/* Rewind to an earlier position: free within the last IK_MAXT positions (positional rings and
 * caches keep everything before it) */
void ik_state_set_pos(IkState *s, int pos);
/* out[r] = argmax of rows[r][0..n) for r < T (the first maximum), over all threads */
void ik_argmax_rows(float *const *rows, int T, int n, int *out);

/* compute backend for llama.cpp's remote-backend patch on a UNIX socket (serve.c) */
/* compute backend for llama.cpp's remote-backend patch on a UNIX socket (serve.c); with a
 * DSpark draft (or NULL), single-token decodes draft spec_n tokens and verify them in one sweep */
struct IkDraft;
int ik_serve(const IkModel *m, IkState *s, const char *path, struct IkDraft *dr, int spec_n);

/* INK_PROF=1: per thread and phase, work and barrier-wait seconds */
enum { IKP_EMBED, IKP_MIX, IKP_PROJ, IKP_QKV, IKP_ATTN, IKP_WO, IKP_OUT, IKP_FMIX, IKP_ROUTER, IKP_TOPK,
       IKP_EXP_UP, IKP_ACT, IKP_EXP_DOWN, IKP_FFN_OUT, IKP_HEAD, IKP_N };
#define IK_PROF_MAXT 1024
#define IK_PROF_PAD  16
extern int ik_prof_on;
extern double ik_prof_work[IK_PROF_MAXT][IK_PROF_PAD], ik_prof_wait[IK_PROF_MAXT][IK_PROF_PAD];
extern const char *const ik_prof_name[IKP_N];

#endif /* INK2_H */
