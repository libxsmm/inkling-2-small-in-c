/* SPDX-License-Identifier: Apache-2.0 */
/* gq.h - GEMV kernels for the ggml weight formats of unsloth's Inkling-2-Small UD-Q2_K_XL.
 *
 *   F32 / BF16  router, conv-tap projections / attention-sink projection
 *   Q8_0        k, v, rel projections; q/gate/out of the full-attention layers
 *   Q6_K        q/gate/out of the sliding-window layers; lm_head
 *   Q5_K        token embedding (row lookup only)
 *   IQ2_XS      expert gate_up, layers 0-39
 *   IQ3_XXS     expert down 0-39, gate_up 40-47
 *   IQ4_XS      expert down 40-47
 *
 * Every *_rows kernel forms each weight exactly as ggml's dequantize_row_* does and uses
 * ONE accumulation scheme: element i goes to lane i%16 of accumulator (i/16)%4, then a
 * fixed reduction tree. So a fused row equals dequantise-then-ik_f32_rows to the bit, and
 * results do not depend on how rows are split over threads or ranks. */
#ifndef IK_GQ_H
#define IK_GQ_H

#include <stddef.h>
#include <stdint.h>

/* ggml type ids, as stored in GGUF tensor infos */
enum { IK_F32 = 0, IK_F16 = 1, IK_Q8_0 = 8, IK_Q5_K = 13, IK_Q6_K = 14, IK_IQ2_XS = 17,
       IK_IQ3_XXS = 18, IK_IQ4_XS = 23, IK_BF16 = 30 };

#define IK_QK 256

/* Bytes of one row of `in` weights of ggml type t; 0 if unsupported or not a block multiple. */
static inline size_t ik_row_bytes(int t, int64_t in)
{
    switch (t) {
    case IK_F32:     return (size_t)in * 4;
    case IK_F16:
    case IK_BF16:    return (size_t)in * 2;
    case IK_Q8_0:    return in % 32 ? 0 : (size_t)in / 32 * 34;
    case IK_Q5_K:    return in % IK_QK ? 0 : (size_t)in / IK_QK * 176;
    case IK_Q6_K:    return in % IK_QK ? 0 : (size_t)in / IK_QK * 210;
    case IK_IQ2_XS:  return in % IK_QK ? 0 : (size_t)in / IK_QK * 74;
    case IK_IQ3_XXS: return in % IK_QK ? 0 : (size_t)in / IK_QK * 98;
    case IK_IQ4_XS:  return in % IK_QK ? 0 : (size_t)in / IK_QK * 136;
    default:         return 0;
    }
}

const char *ik_type_name(int t);

/* prefetch distances in bytes ahead of the weight stream; ik_gq_init reads INK_PF, INK_PF_IQ */
extern int ik_pf, ik_pf_iq;
void ik_gq_init(void);

/* Dequantise n weights (a block multiple) of type t to fp32, exactly as ggml does. */
void ik_dequant(int t, const void *src, float *dst, int64_t n);

/* y[o] = W[o] . x for o in [o0, o1); W points at row 0, rows of `in` weights of type t.
 * in must be a multiple of 64 (and of the type's block). */
void ik_rows(int t, float *y, const float *x, const void *W, int in, int o0, int o1);

/* T <= IK_MAXT tokens at once: Y[k][o] = W[o] . X[k], each row read once for all tokens; per
 * token bit-identical to ik_rows (the Kimi K3 *_rows_q8_P scheme) */
#define IK_MAXT 8
void ik_rows_P(int t, float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1);

/* fp32 to Q8_0 (n % 32 == 0): per 32 weights d = amax / 127 (fp16), q = round(x / d) */
void ik_quant_q80(const float *x, void *dst, int64_t n);

/* int8 activations (INK_ACT_Q8): xq[n] and one scale per 256 (dx[n/256]), n % 256 == 0.
 * Faster integer kernels, deterministic, NOT bit-identical to the fp32 ones. */
void ik_quant_x(int8_t *xq, float *dx, const float *x, int n);
/* 1 when ik_rows_q8 supports type t in this build (AVX-512 VNNI). */
int  ik_have_q8(int t);
void ik_rows_q8(int t, float *y, const int8_t *xq, const float *dx, const void *W, int in,
                int o0, int o1);
void ik_rows_q8_P(int t, float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                  const void *W, int in, int o0, int o1);

#endif /* IK_GQ_H */
