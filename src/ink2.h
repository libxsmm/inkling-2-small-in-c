/* SPDX-License-Identifier: Apache-2.0 */
/* ink2.h - Inkling-2 ("inkling2" GGUF arch) inference engine: model, state, forward. */
#ifndef INK2_H
#define INK2_H

#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

#define IK_MAX_TOPK   16
#define IK_MAX_BLOCKS 64

/* A weight matrix in its ggml layout: nexp experts x out rows x `in` weights of `type`. */
typedef struct {
    int type, in, out, nexp;
    size_t rb;                       /* bytes per row */
    const unsigned char *p;
} IkMat;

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
    size_t bytes;                    /* resident weight bytes */
    IkGguf g;
} IkModel;

int  ik_model_load(IkModel *m, const char *path);
void ik_model_free(IkModel *m);

typedef struct IkState IkState;

IkState *ik_state_new(const IkModel *m, int ctx);
void     ik_state_free(IkState *s);
int      ik_state_pos(const IkState *s);
/* One token at the next position. Returns the logits [nv] when want_logits, else NULL. */
const float *ik_forward(const IkModel *m, IkState *s, int token, int want_logits);

/* INK_PROF=1: per-phase seconds, accumulated by thread 0 */
enum { IKP_EMBED, IKP_MIX, IKP_PROJ, IKP_QKV, IKP_ATTN, IKP_OUT, IKP_ROUTER, IKP_EXP_UP,
       IKP_EXP_DOWN, IKP_FFN_OUT, IKP_HEAD, IKP_N };
extern int ik_prof_on;
extern double ik_prof_s[IKP_N];
extern const char *const ik_prof_name[IKP_N];

#endif /* INK2_H */
