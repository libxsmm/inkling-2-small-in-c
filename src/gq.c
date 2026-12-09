/* SPDX-License-Identifier: Apache-2.0 */
/* gq.c - see gq.h. Q8_0 / IQ2_XS / IQ3_XXS kernels ported from the Kimi K3 engine
 * (libxsmm/kimi-k3-in-c, src/core/k3_gq.c); Q6_K, IQ4_XS, F32, BF16 rows new. */
#include "gq.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ggml_iq_grids.h"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
#define IK_AVX512 1
#include <immintrin.h>
#endif
#if defined(IK_AVX512) && defined(__AVX512VNNI__)
#define IK_VNNI 1
#endif

typedef struct { uint16_t d; int8_t qs[32]; } __attribute__((packed)) BQ80;
typedef struct { uint16_t d, dmin; uint8_t scales[12], qh[32], qs[128]; } __attribute__((packed)) BQ5K;
typedef struct { uint8_t ql[128], qh[64]; int8_t scales[16]; uint16_t d; } __attribute__((packed)) BQ6K;
typedef struct { uint16_t d; uint16_t qs[IK_QK / 8]; uint8_t sc[IK_QK / 32]; } __attribute__((packed)) BIQ2XS;
typedef struct { uint16_t d; uint8_t qs[3 * IK_QK / 8]; } __attribute__((packed)) BIQ3XXS;
typedef struct { uint16_t d, scales_h; uint8_t scales_l[4], qs[128]; } __attribute__((packed)) BIQ4XS;
_Static_assert(sizeof(BQ80) == 34, "q8_0");
_Static_assert(sizeof(BQ5K) == 176, "q5_K");
_Static_assert(sizeof(BQ6K) == 210, "q6_K");
_Static_assert(sizeof(BIQ2XS) == 74, "iq2_xs");
_Static_assert(sizeof(BIQ3XXS) == 98, "iq3_xxs");
_Static_assert(sizeof(BIQ4XS) == 136, "iq4_xs");

/* prefetch distances (bytes): dense rows, and the expert streams (short, scattered);
 * INK_PF / INK_PF_IQ override them (see ik_gq_init) */
int ik_pf = 1024, ik_pf_iq = 1024;   /* GNR sweep (job 423102) best */
#define IK_PF ik_pf
#define IK_PF_IQ ik_pf_iq

void ik_gq_init(void)
{
    if (getenv("INK_PF")) ik_pf = atoi(getenv("INK_PF"));
    if (getenv("INK_PF_IQ")) ik_pf_iq = atoi(getenv("INK_PF_IQ"));
}

const char *ik_type_name(int t)
{
    switch (t) {
    case IK_F32: return "F32"; case IK_F16: return "F16"; case IK_BF16: return "BF16";
    case IK_Q8_0: return "Q8_0"; case IK_Q5_K: return "Q5_K"; case IK_Q6_K: return "Q6_K";
    case IK_IQ2_XS: return "IQ2_XS"; case IK_IQ3_XXS: return "IQ3_XXS"; case IK_IQ4_XS: return "IQ4_XS";
    default: return "?";
    }
}

static inline float h2f(uint16_t h)
{
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    union { uint32_t u; float f; } v;
    if (e == 0) {
        v.f = ldexpf((float)m, -24);
        v.u |= s;
        return v.f;
    }
    v.u = s | (e == 31 ? 0x7f800000u | (m << 13) : ((e + 112) << 23) | (m << 13));
    return v.f;
#endif
}

static inline float bf2f(uint16_t h)
{
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)h << 16;
    return v.f;
}

/* ------------------------------------------------------------- reference dequant */
static void deq_q80(const BQ80 *b, float *y)
{
    const float d = h2f(b->d);
    for (int j = 0; j < 32; j++) y[j] = b->qs[j] * d;
}

static inline void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static void deq_q5k(const BQ5K *b, float *y)
{
    const uint8_t *ql = b->qs, *qh = b->qh;
    const float d = h2f(b->d), min = h2f(b->dmin);
    int is = 0;
    uint8_t sc, m, u1 = 1, u2 = 2;
    for (int j = 0; j < IK_QK; j += 64) {
        scale_min_k4(is + 0, b->scales, &sc, &m);
        const float d1 = d * sc, m1 = min * m;
        scale_min_k4(is + 1, b->scales, &sc, &m);
        const float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
        ql += 32; is += 2;
        u1 <<= 2; u2 <<= 2;
    }
}

static void deq_q6k(const BQ6K *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *ql = b->ql, *qh = b->qh;
    const int8_t *sc = b->scales;
    for (int n = 0; n < IK_QK; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128; ql += 64; qh += 32; sc += 8;
    }
}

static void deq_iq2xs(const BIQ2XS *b, float *y)
{
    const float d = h2f(b->d);
    float db[2];
    for (int ib32 = 0; ib32 < IK_QK / 32; ++ib32) {
        db[0] = d * (0.5f + (b->sc[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (b->sc[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = b->qs[4 * ib32 + l];
            const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (q & 511));
            const uint8_t signs = ksigns_iq2xs[q >> 9];
            for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
    }
}

static void deq_iq3xxs(const BIQ3XXS *b, float *y)
{
    const float d = h2f(b->d);
    const uint8_t *qs = b->qs, *sas = b->qs + IK_QK / 4;
    for (int ib32 = 0; ib32 < IK_QK / 32; ++ib32) {
        uint32_t aux;
        memcpy(&aux, sas + 4 * ib32, 4);
        const float db = d * (0.5f + (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux >> 7 * l) & 127];
            const uint8_t *g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

static inline float iq4xs_dl(const BIQ4XS *b, int ib)
{
    const int ls = ((b->scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4);
    return h2f(b->d) * (ls - 32);
}

static void deq_iq4xs(const BIQ4XS *b, float *y)
{
    const uint8_t *qs = b->qs;
    for (int ib = 0; ib < IK_QK / 32; ++ib) {
        const float dl = iq4xs_dl(b, ib);
        for (int j = 0; j < 16; ++j) {
            y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
        }
        y += 32;
        qs += 16;
    }
}

void ik_dequant(int t, const void *src, float *dst, int64_t n)
{
    const unsigned char *p = (const unsigned char *)src;
    switch (t) {
    case IK_F32: memcpy(dst, src, (size_t)n * 4); break;
    case IK_F16: for (int64_t i = 0; i < n; i++) dst[i] = h2f(((const uint16_t *)src)[i]); break;
    case IK_BF16: for (int64_t i = 0; i < n; i++) dst[i] = bf2f(((const uint16_t *)src)[i]); break;
    case IK_Q8_0: for (int64_t i = 0; i < n / 32; i++) deq_q80((const BQ80 *)p + i, dst + i * 32); break;
    case IK_Q5_K: for (int64_t i = 0; i < n / IK_QK; i++) deq_q5k((const BQ5K *)p + i, dst + i * IK_QK); break;
    case IK_Q6_K: for (int64_t i = 0; i < n / IK_QK; i++) deq_q6k((const BQ6K *)p + i, dst + i * IK_QK); break;
    case IK_IQ2_XS: for (int64_t i = 0; i < n / IK_QK; i++) deq_iq2xs((const BIQ2XS *)p + i, dst + i * IK_QK); break;
    case IK_IQ3_XXS: for (int64_t i = 0; i < n / IK_QK; i++) deq_iq3xxs((const BIQ3XXS *)p + i, dst + i * IK_QK); break;
    case IK_IQ4_XS: for (int64_t i = 0; i < n / IK_QK; i++) deq_iq4xs((const BIQ4XS *)p + i, dst + i * IK_QK); break;
    default: memset(dst, 0, (size_t)n * 4); break;
    }
}

/* ------------------------------------------- portable path: the same lane scheme */
/* acc[c][l] holds elements i with (i/16)%4 == c, i%16 == l; the reduction is v512_sum's tree. */
static float red64(float a[4][16])
{
    float s[16], h[8], q[4];
    for (int l = 0; l < 16; l++) s[l] = (a[0][l] + a[1][l]) + (a[2][l] + a[3][l]);
    for (int l = 0; l < 8; l++) h[l] = s[l] + s[l + 8];
    for (int l = 0; l < 4; l++) q[l] = h[l] + h[l + 4];
    return (q[0] + q[2]) + (q[1] + q[3]);
}

static void rows_scalar(int t, float *y, const float *x, const void *W, int in, int o0, int o1)
{
    const int blk = t == IK_F32 || t == IK_BF16 || t == IK_F16 ? 64 : t == IK_Q8_0 ? 32 : IK_QK;
    const size_t rb = ik_row_bytes(t, in), bb = rb / (size_t)(in / blk);
    float w[IK_QK];
    for (int o = o0; o < o1; o++) {
        const unsigned char *row = (const unsigned char *)W + (size_t)o * rb;
        float a[4][16] = { { 0 } };
        for (int i = 0; i < in; i += blk) {
            ik_dequant(t, row + (size_t)(i / blk) * bb, w, blk);
            for (int j = 0; j < blk; j++) a[((i + j) >> 4) & 3][(i + j) & 15] = fmaf(w[j], x[i + j], a[((i + j) >> 4) & 3][(i + j) & 15]);
        }
        y[o] = red64(a);
    }
}

#if defined(IK_AVX512)
static inline float v512_sum(const __m512 a[4])
{
    const __m512 s = _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3]));
    const __m256 h = _mm256_add_ps(_mm512_castps512_ps256(s),
        _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s), 1)));
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1));
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
    return _mm_cvtss_f32(q);
}

#define I8X16(w, k) _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32((w), (k))))

/* Multi-token rows (the Kimi K3 k3_*_rows_q8_P scheme): a *_row_g decodes one row once and
 * feeds G <= GMAX tokens' accumulators, per token in exactly the single-token order; the
 * single-token kernels are its G = 1 case, so any T gives the T = 1 result bit for bit. */
#define GMAX 4
#define AI static inline __attribute__((always_inline))
#define GDISPATCH(fn, ...) do { if (G == 4) fn(__VA_ARGS__, 4); else if (G == 3) fn(__VA_ARGS__, 3); \
                                else if (G == 2) fn(__VA_ARGS__, 2); else fn(__VA_ARGS__, 1); } while (0)
#define ZEROG(a) for (int g_ = 0; g_ < G; g_++) for (int k_ = 0; k_ < 4; k_++) (a)[g_][k_] = _mm512_setzero_ps()
#define DEF_ROWS_P(name, rowfn, RT, ty)                                                        \
static void name(float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1) \
{                                                                                              \
    const size_t rb = ik_row_bytes(ty, in);                                                    \
    for (int o = o0; o < o1; o++) {                                                            \
        const RT *r = (const RT *)((const unsigned char *)W + (size_t)o * rb);                 \
        for (int t = 0; t < T; t += GMAX) {                                                    \
            const int G = T - t < GMAX ? T - t : GMAX;                                         \
            GDISPATCH(rowfn, Y + t, X + t, r, in, o);                                          \
        }                                                                                      \
    }                                                                                          \
}

AI void f32_row_g(float *const *Y, const float *const *X, const float *w, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64) {
        _mm_prefetch((const char *)(w + i) + IK_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i) + IK_PF + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i) + IK_PF + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)(w + i) + IK_PF + 192, _MM_HINT_T0);
        for (int k = 0; k < 4; k++) {
            const __m512 wv = _mm512_loadu_ps(w + i + 16 * k);
            for (int g = 0; g < G; g++) a[g][k] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(X[g] + i + 16 * k), a[g][k]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void bf16_row_g(float *const *Y, const float *const *X, const uint16_t *w, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64)
        for (int k = 0; k < 4; k++) {
            const __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                _mm256_loadu_si256((const __m256i *)(w + i + 16 * k))), 16));
            for (int g = 0; g < G; g++) a[g][k] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(X[g] + i + 16 * k), a[g][k]);
        }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void q80_row_g(float *const *Y, const float *const *X, const BQ80 *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += 64, b += 2) {
        _mm_prefetch((const char *)b + IK_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 64, _MM_HINT_T0);
        for (int k = 0; k < 4; k++) {
            const BQ80 *bk = b + (k >> 1);
            const __m512 w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                _mm_loadu_si128((const __m128i *)(bk->qs + 16 * (k & 1))))), _mm512_set1_ps(h2f(bk->d)));
            for (int g = 0; g < G; g++) a[g][k] = _mm512_fmadd_ps(w, _mm512_loadu_ps(X[g] + i + 16 * k), a[g][k]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* 128 Q6_K codes (half a block) as two vectors of 64 int8 values q - 32, in order */
static inline void q6k_half(const uint8_t *ql, const uint8_t *qh, __m512i *q0, __m512i *q1)
{
    const __m512i m4 = _mm512_set1_epi8(0x0F), m2 = _mm512_set1_epi8(0x03), o32 = _mm512_set1_epi8(32);
    const __m512i L = _mm512_loadu_si512((const void *)ql);
    const __m256i h = _mm256_loadu_si256((const __m256i *)qh);
    const __m512i H = _mm512_inserti64x4(_mm512_castsi256_si512(h), h, 1);
    /* weights 0-31 take qh bits 0-1, 32-63 bits 2-3, 64-95 bits 4-5, 96-127 bits 6-7 */
    const __m512i c01 = _mm512_inserti64x4(_mm512_set1_epi16(0), _mm256_set1_epi16(2), 1);
    const __m512i c23 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    const __m512i hl = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(H, c01), m2), 4);
    const __m512i hh = _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(H, c23), m2), 4);
    *q0 = _mm512_sub_epi8(_mm512_or_si512(_mm512_and_si512(L, m4), hl), o32);
    *q1 = _mm512_sub_epi8(_mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(L, 4), m4), hh), o32);
}

AI void q6k_row_g(float *const *Y, const float *const *X, const BQ6K *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 192, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int h = 0; h < 2; h++) {
            __m512i q[2];
            q6k_half(b->ql + 64 * h, b->qh + 32 * h, &q[0], &q[1]);
#define Q6K_K(k) do {                                                                                     \
                const __m512 w = _mm512_mul_ps(I8X16(q[(k) >> 2], (k) & 3), _mm512_set1_ps(d * b->scales[8 * h + (k)])); \
                for (int g = 0; g < G; g++)                                                               \
                    a[g][(k) & 3] = _mm512_fmadd_ps(w, _mm512_loadu_ps(X[g] + i + 128 * h + 16 * (k)), a[g][(k) & 3]); \
            } while (0)
            Q6K_K(0); Q6K_K(1); Q6K_K(2); Q6K_K(3); Q6K_K(4); Q6K_K(5); Q6K_K(6); Q6K_K(7);
#undef Q6K_K
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void iq4xs_row_g(float *const *Y, const float *const *X, const BIQ4XS *b, int in, int o, const int G)
{
    const __m128i kv = _mm_loadu_si128((const __m128i *)kvalues_iq4nl), m4 = _mm_set1_epi8(0x0F);
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 128, _MM_HINT_T0);
        for (int ib = 0; ib < 8; ib++) {
            const __m128i q = _mm_loadu_si128((const __m128i *)(b->qs + 16 * ib));
            const __m128i vl = _mm_shuffle_epi8(kv, _mm_and_si128(q, m4));
            const __m128i vh = _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            const __m512 dl = _mm512_set1_ps(iq4xs_dl(b, ib));
            const __m512 wl = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vl)), dl);
            const __m512 wh = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vh)), dl);
            const int c = (2 * ib) & 3;
            for (int g = 0; g < G; g++) {
                const float *xb = X[g] + i + 32 * ib;
                a[g][c] = _mm512_fmadd_ps(wl, _mm512_loadu_ps(xb), a[g][c]);
                a[g][c + 1] = _mm512_fmadd_ps(wh, _mm512_loadu_ps(xb + 16), a[g][c + 1]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

/* 64 int8 weights from 8 iq2_xs words: grid magnitudes, negated where the sign bit
 * (7 stored, the 8th their parity) is set. */
static inline __m512i iq2xs_mag(const uint16_t *q)
{
    const __m128i qw = _mm_loadu_si128((const __m128i *)q);
    return _mm512_i32gather_epi64(_mm256_cvtepu16_epi32(_mm_and_si128(qw, _mm_set1_epi16(511))),
                                  (const void *)iq2xs_grid, 8);
}

#if defined(__GFNI__)
/* gf2p8affine: output bit i is the parity of (row i & byte), row i being matrix byte 7-i. */
#define IK_GF_ROW(i, r) ((uint64_t)(r) << (8 * (7 - (i))))
static const uint64_t GF_IQ2 = IK_GF_ROW(0, 0x02) | IK_GF_ROW(1, 0x04) | IK_GF_ROW(2, 0x08) |
    IK_GF_ROW(3, 0x10) | IK_GF_ROW(4, 0x20) | IK_GF_ROW(5, 0x40) | IK_GF_ROW(6, 0x80) | IK_GF_ROW(7, 0xFE);
static const uint64_t GF_SGN7 = IK_GF_ROW(0, 0x01) | IK_GF_ROW(1, 0x02) | IK_GF_ROW(2, 0x04) |
    IK_GF_ROW(3, 0x08) | IK_GF_ROW(4, 0x10) | IK_GF_ROW(5, 0x20) | IK_GF_ROW(6, 0x40) | IK_GF_ROW(7, 0x7F);
#endif

static inline __mmask64 iq2xs_neg(const uint16_t *q)
{
#if defined(__GFNI__)
    const __m128i hi = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)q),
                                        _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1));
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(
        _mm_gf2p8affine_epi64_epi8(hi, _mm_set1_epi64x((long long)GF_IQ2), 0)));
#else
    const __m128i s7 = _mm_srli_epi16(_mm_loadu_si128((const __m128i *)q), 9);
    __m128i p = _mm_xor_si128(s7, _mm_srli_epi16(s7, 4));
    p = _mm_xor_si128(p, _mm_srli_epi16(p, 2));
    p = _mm_xor_si128(p, _mm_srli_epi16(p, 1));
    const __m128i sb = _mm_or_si128(s7, _mm_slli_epi16(_mm_and_si128(p, _mm_set1_epi16(1)), 7));
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(_mm_cvtepi16_epi8(sb)));
#endif
}

static inline __m512i iq3xxs_mag(const uint8_t *qs)
{
    return _mm512_i32gather_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)qs)),
                                  (const void *)iq3xxs_grid, 4);
}

static inline __mmask64 iq3xxs_neg(uint32_t a0, uint32_t a1)
{
#if defined(__GFNI__) && defined(__BMI2__)
    const uint64_t s = _pdep_u64(a0 & 0x0FFFFFFFu, 0x7F7F7F7Full) |
                       (_pdep_u64(a1 & 0x0FFFFFFFu, 0x7F7F7F7Full) << 32);
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(
        _mm_gf2p8affine_epi64_epi8(_mm_cvtsi64_si128((long long)s), _mm_set1_epi64x((long long)GF_SGN7), 0)));
#else
    const __m256i s7 = _mm256_and_si256(
        _mm256_srlv_epi32(_mm256_setr_epi32(a0, a0, a0, a0, a1, a1, a1, a1),
                          _mm256_setr_epi32(0, 7, 14, 21, 0, 7, 14, 21)),
        _mm256_set1_epi32(127));
    __m256i p = _mm256_xor_si256(s7, _mm256_srli_epi32(s7, 4));
    p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 2));
    p = _mm256_xor_si256(p, _mm256_srli_epi32(p, 1));
    const __m256i sb = _mm256_or_si256(s7, _mm256_slli_epi32(_mm256_and_si256(p, _mm256_set1_epi32(1)), 7));
    return _cvtu64_mask64((uint64_t)_mm_cvtsi128_si64(_mm256_cvtepi32_epi8(sb)));
#endif
}

AI void iq2xs_row_g(float *const *Y, const float *const *X, const BIQ2XS *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        for (int j = 0; j < 4; j++) {
            const __m512i mag = iq2xs_mag(b->qs + 8 * j);
            const __m512i w = _mm512_mask_sub_epi8(mag, iq2xs_neg(b->qs + 8 * j), _mm512_setzero_si512(), mag);
            const uint8_t s0 = b->sc[2 * j], s1 = b->sc[2 * j + 1];
            const float db0 = d * (0.5f + (s0 & 0xf)) * 0.25f, db1 = d * (0.5f + (s0 >> 4)) * 0.25f;
            const float db2 = d * (0.5f + (s1 & 0xf)) * 0.25f, db3 = d * (0.5f + (s1 >> 4)) * 0.25f;
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db1));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db2)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db3));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

AI void iq3xxs_row_g(float *const *Y, const float *const *X, const BIQ3XXS *b, int in, int o, const int G)
{
    __m512 a[GMAX][4];
    ZEROG(a);
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 64, _MM_HINT_T0);
        const float d = h2f(b->d);
        const uint8_t *sas = b->qs + IK_QK / 4;
        for (int j = 0; j < 4; j++) {
            uint32_t a0, a1;
            memcpy(&a0, sas + 8 * j, 4);
            memcpy(&a1, sas + 8 * j + 4, 4);
            const __m512i mag = iq3xxs_mag(b->qs + 16 * j);
            const __m512i w = _mm512_mask_sub_epi8(mag, iq3xxs_neg(a0, a1), _mm512_setzero_si512(), mag);
            const float db0 = d * (0.5f + (a0 >> 28)) * 0.5f, db1 = d * (0.5f + (a1 >> 28)) * 0.5f;
            const __m512 w0 = _mm512_mul_ps(I8X16(w, 0), _mm512_set1_ps(db0)), w1 = _mm512_mul_ps(I8X16(w, 1), _mm512_set1_ps(db0));
            const __m512 w2 = _mm512_mul_ps(I8X16(w, 2), _mm512_set1_ps(db1)), w3 = _mm512_mul_ps(I8X16(w, 3), _mm512_set1_ps(db1));
            for (int g = 0; g < G; g++) {
                const float *xj = X[g] + i + 64 * j;
                a[g][0] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xj + 0), a[g][0]);
                a[g][1] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xj + 16), a[g][1]);
                a[g][2] = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xj + 32), a[g][2]);
                a[g][3] = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xj + 48), a[g][3]);
            }
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = v512_sum(a[g]);
}

static void f32_rows_P(float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1)
{
    for (int o = o0; o < o1; o++) {
        const float *r = (const float *)W + (size_t)o * in;
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(f32_row_g, Y + t, X + t, r, in, o);
        }
    }
}
DEF_ROWS_P(bf16_rows_P, bf16_row_g, uint16_t, IK_BF16)
DEF_ROWS_P(q80_rows_P, q80_row_g, BQ80, IK_Q8_0)
DEF_ROWS_P(q6k_rows_P, q6k_row_g, BQ6K, IK_Q6_K)
DEF_ROWS_P(iq4xs_rows_P, iq4xs_row_g, BIQ4XS, IK_IQ4_XS)
DEF_ROWS_P(iq2xs_rows_P, iq2xs_row_g, BIQ2XS, IK_IQ2_XS)
DEF_ROWS_P(iq3xxs_rows_P, iq3xxs_row_g, BIQ3XXS, IK_IQ3_XXS)
#endif /* IK_AVX512 */

void ik_rows_P(int t, float *const *Y, const float *const *X, int T, const void *W, int in, int o0, int o1)
{
#if defined(IK_AVX512)
    if (in % 64 == 0) switch (t) {
    case IK_F32:     f32_rows_P(Y, X, T, W, in, o0, o1); return;
    case IK_BF16:    bf16_rows_P(Y, X, T, W, in, o0, o1); return;
    case IK_Q8_0:    q80_rows_P(Y, X, T, W, in, o0, o1); return;
    case IK_Q6_K:    q6k_rows_P(Y, X, T, W, in, o0, o1); return;
    case IK_IQ2_XS:  iq2xs_rows_P(Y, X, T, W, in, o0, o1); return;
    case IK_IQ3_XXS: iq3xxs_rows_P(Y, X, T, W, in, o0, o1); return;
    case IK_IQ4_XS:  iq4xs_rows_P(Y, X, T, W, in, o0, o1); return;
    default: break;
    }
#endif
    for (int k = 0; k < T; k++) rows_scalar(t, Y[k], X[k], W, in, o0, o1);
}

void ik_rows(int t, float *y, const float *x, const void *W, int in, int o0, int o1)
{
    ik_rows_P(t, &y, &x, 1, W, in, o0, o1);
}

/* ------------------------------------------------------------ int8 activations */
void ik_quant_q80(const float *x, void *dst, int64_t n)
{
    BQ80 *b = (BQ80 *)dst;
    for (int64_t i = 0; i < n / 32; i++) {
        const float *xb = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(xb[j]));
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
#if defined(__F16C__)
        b[i].d = _cvtss_sh(d, 0);
#else
        b[i].d = 0;
#endif
        for (int j = 0; j < 32; j++) b[i].qs[j] = (int8_t)lrintf(xb[j] * id);
    }
}

void ik_quant_x(int8_t *xq, float *dx, const float *x, int n)
{
    for (int b = 0; b < n / IK_QK; b++) {
        const float *xb = x + (size_t)b * IK_QK;
#if defined(IK_AVX512)
        __m512 m = _mm512_setzero_ps();
        for (int j = 0; j < IK_QK; j += 16) m = _mm512_max_ps(m, _mm512_abs_ps(_mm512_loadu_ps(xb + j)));
        const float amax = _mm512_reduce_max_ps(m);
#else
        float amax = 0.0f;
        for (int j = 0; j < IK_QK; j++) amax = fmaxf(amax, fabsf(xb[j]));
#endif
        const float d = amax / 127.0f, id = d > 0.0f ? 1.0f / d : 0.0f;
        dx[b] = d;
#if defined(IK_AVX512)
        const __m512 vi = _mm512_set1_ps(id);
        for (int j = 0; j < IK_QK; j += 16)
            _mm_storeu_si128((__m128i *)(xq + (size_t)b * IK_QK + j),
                             _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + j), vi))));
#else
        for (int j = 0; j < IK_QK; j++) xq[(size_t)b * IK_QK + j] = (int8_t)lrintf(xb[j] * id);
#endif
    }
}

#if defined(IK_VNNI)
#define DEF_ROWS_Q8_P(name, rowfn, RT, ty)                                                     \
static void name(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,     \
                 const void *W, int in, int o0, int o1)                                       \
{                                                                                              \
    const size_t rb = ik_row_bytes(ty, in);                                                    \
    for (int o = o0; o < o1; o++) {                                                            \
        const RT *r = (const RT *)((const unsigned char *)W + (size_t)o * rb);                 \
        for (int t = 0; t < T; t += GMAX) {                                                    \
            const int G = T - t < GMAX ? T - t : GMAX;                                         \
            GDISPATCH(rowfn, Y + t, XQ + t, DX + t, r, in, o);                                 \
        }                                                                                      \
    }                                                                                          \
}

AI void iq2xs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ2XS *b,
                       int in, int o, const int G)
{
    const __m128i m4 = _mm_set1_epi8(0xf);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 64, _MM_HINT_T0);
        /* lane c: 2*s+1 of 16-weight chunk c */
        const __m128i s = _mm_loadl_epi64((const __m128i *)b->sc);
        const __m128i nib = _mm_unpacklo_epi8(_mm_and_si128(s, m4), _mm_and_si128(_mm_srli_epi16(s, 4), m4));
        const __m512i sc = _mm512_cvtepu8_epi32(_mm_add_epi8(_mm_add_epi8(nib, nib), _mm_set1_epi8(1)));
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const uint16_t *q = b->qs + 8 * j;
            const __mmask64 neg = iq2xs_neg(q);
            const __m512i mag = iq2xs_mag(q);
            const __m512i scj = _mm512_permutexvar_epi32(_mm512_setr_epi32(4*j, 4*j, 4*j, 4*j, 4*j+1, 4*j+1, 4*j+1, 4*j+1,
                                    4*j+2, 4*j+2, 4*j+2, 4*j+2, 4*j+3, 4*j+3, 4*j+3, 4*j+3), sc);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                /* |dp| <= 4*43*127 fits int16, so vpdpwssd with (scale, 0) is dp*scale */
                iacc[g] = _mm512_dpwssd_epi32(iacc[g], _mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), scj);
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / IK_QK] * 0.125f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

AI void iq3xxs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ3XXS *b,
                        int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 64, _MM_HINT_T0);
        const uint8_t *sas = b->qs + IK_QK / 4;
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            uint32_t a0, a1;
            memcpy(&a0, sas + 8 * j, 4);
            memcpy(&a1, sas + 8 * j + 4, 4);
            const __mmask64 neg = iq3xxs_neg(a0, a1);
            const __m512i mag = iq3xxs_mag(b->qs + 16 * j);
            const int s0 = 2 * (int)(a0 >> 28) + 1, s1 = 2 * (int)(a1 >> 28) + 1;
            const __m512i sv = _mm512_setr_epi32(s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_add_epi32(iacc[g], _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), mag, xs), sv));
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / IK_QK] * 0.25f), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* 64 weights (two 32-blocks) per step: codebook values by vpshufb, |w| x sign-applied x by
 * vpdpbusd, the 6-bit block scales (ls - 32) as integers, d * dx once per 256 */
AI void iq4xs_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BIQ4XS *b,
                       int in, int o, const int G)
{
    const __m512i kv = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *)kvalues_iq4nl));
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF_IQ, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF_IQ + 128, _MM_HINT_T0);
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int j = 0; j < 4; j++) {
            const __m256i q = _mm256_loadu_si256((const __m256i *)(b->qs + 32 * j));
            const __m512i lh = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(q, m4)),
                                                  _mm256_and_si256(_mm256_srli_epi16(q, 4), m4), 1);
            /* [lo0 lo1 hi0 hi1] -> [lo0 hi0 lo1 hi1]: weights 64j .. 64j+63 in order */
            const __m512i w = _mm512_shuffle_epi8(kv, _mm512_shuffle_i64x2(lh, lh, _MM_SHUFFLE(3, 1, 2, 0)));
            const __mmask64 neg = _mm512_movepi8_mask(w);
            const __m512i aw = _mm512_abs_epi8(w);
            const int ib = 2 * j;
            const int s0 = (((b->scales_l[ib / 2] >> 0) & 0xf) | (((b->scales_h >> 2 * ib) & 3) << 4)) - 32;
            const int s1 = (((b->scales_l[ib / 2] >> 4) & 0xf) | (((b->scales_h >> 2 * (ib + 1)) & 3) << 4)) - 32;
            const __m512i sv = _mm512_setr_epi32(s0, s0, s0, s0, s0, s0, s0, s0, s1, s1, s1, s1, s1, s1, s1, s1);
            for (int g = 0; g < G; g++) {
                const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i + 64 * j));
                const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
                iacc[g] = _mm512_add_epi32(iacc[g], _mm512_mullo_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, xs), sv));
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / IK_QK]), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* Q6_K: the codes u = q + 32 are unsigned 6-bit, so vpdpbusd takes them as they are; the
 * offset comes off per 4-lane group as 32 * (sum of those 4 x), precomputed once per call
 * (s32x). |sum (u - 32) x| per lane <= 4*32*128 fits int16, so the int8 per-16 scales go
 * through vpdpwssd with (scale, 0) pairs. */
#define Q6K_MAXIN 8192
AI void q6k_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const int32_t *const *S32,
                     const BQ6K *b, int in, int o, const int G)
{
    const __m512i m4 = _mm512_set1_epi8(0x0F), m2 = _mm512_set1_epi8(0x03), lo16 = _mm512_set1_epi32(0xFFFF);
    const __m512i c01 = _mm512_inserti64x4(_mm512_set1_epi16(0), _mm256_set1_epi16(2), 1);
    const __m512i c23 = _mm512_inserti64x4(_mm512_set1_epi16(4), _mm256_set1_epi16(6), 1);
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += IK_QK, b++) {
        _mm_prefetch((const char *)b + IK_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 64, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 128, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 192, _MM_HINT_T0);
        /* the 16 int8 scales as int32, high halves cleared for vpdpwssd */
        const __m512i sc = _mm512_and_si512(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)b->scales)), lo16);
        __m512i iacc[GMAX];
        for (int g = 0; g < G; g++) iacc[g] = _mm512_setzero_si512();
        for (int h = 0; h < 2; h++) {
            const __m512i L = _mm512_loadu_si512((const void *)(b->ql + 64 * h));
            const __m256i hq = _mm256_loadu_si256((const __m256i *)(b->qh + 32 * h));
            const __m512i Hq = _mm512_inserti64x4(_mm512_castsi256_si512(hq), hq, 1);
            const __m512i u[2] = {
                _mm512_or_si512(_mm512_and_si512(L, m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(Hq, c01), m2), 4)),
                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(L, 4), m4), _mm512_slli_epi16(_mm512_and_si512(_mm512_srlv_epi16(Hq, c23), m2), 4)) };
            for (int qi = 0; qi < 2; qi++) {
                const int j = 2 * h + qi, x0 = i + 64 * j;
                const __m512i scj = _mm512_permutexvar_epi32(_mm512_setr_epi32(4*j, 4*j, 4*j, 4*j, 4*j+1, 4*j+1, 4*j+1, 4*j+1,
                                        4*j+2, 4*j+2, 4*j+2, 4*j+2, 4*j+3, 4*j+3, 4*j+3, 4*j+3), sc);
                for (int g = 0; g < G; g++) {
                    const __m512i dp = _mm512_sub_epi32(
                        _mm512_dpbusd_epi32(_mm512_setzero_si512(), u[qi], _mm512_loadu_si512((const void *)(XQ[g] + x0))),
                        _mm512_load_si512((const void *)(S32[g] + x0 / 4)));
                    iacc[g] = _mm512_dpwssd_epi32(iacc[g], dp, scj);
                }
            }
        }
        const float d = h2f(b->d);
        for (int g = 0; g < G; g++)
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(iacc[g]), _mm512_set1_ps(d * DX[g][i / IK_QK]), facc[g]);
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

/* Q6_K: the codes u = q + 32 are unsigned 6-bit, so vpdpbusd takes them as they are; the
 * offset comes off per 4-lane group as 32 * (sum of those 4 x), precomputed once per call
 * and token (s32x). |sum (u - 32) x| per lane <= 4*32*128 fits int16, so the int8 per-16
 * scales go through vpdpwssd with (scale, 0) pairs. */
static void q6k_rows_q8_P(float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                          const void *W, int in, int o0, int o1)
{
    const size_t rb = ik_row_bytes(IK_Q6_K, in);
    int32_t s32x[IK_MAXT][Q6K_MAXIN / 4] __attribute__((aligned(64)));
    const int32_t *S32[IK_MAXT];
    for (int t = 0; t < T; t++) {
        for (int i = 0; i < in; i += 64)
            _mm512_store_si512((void *)(s32x[t] + i / 4), _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(32),
                                                                    _mm512_loadu_si512((const void *)(XQ[t] + i))));
        S32[t] = s32x[t];
    }
    for (int o = o0; o < o1; o++) {
        const BQ6K *r = (const BQ6K *)((const unsigned char *)W + (size_t)o * rb);
        for (int t = 0; t < T; t += GMAX) {
            const int G = T - t < GMAX ? T - t : GMAX;
            GDISPATCH(q6k_row_q8_g, Y + t, XQ + t, DX + t, S32 + t, r, in, o);
        }
    }
}

/* Q8_0: |w| x sign-applied x by vpdpbusd, two 32-blocks per 64, each block's d * dx in fp32 */
AI void q80_row_q8_g(float *const *Y, const int8_t *const *XQ, const float *const *DX, const BQ80 *b,
                     int in, int o, const int G)
{
    __m512 facc[GMAX];
    for (int g = 0; g < G; g++) facc[g] = _mm512_setzero_ps();
    for (int i = 0; i < in; i += 64, b += 2) {
        _mm_prefetch((const char *)b + IK_PF, _MM_HINT_T0);
        _mm_prefetch((const char *)b + IK_PF + 64, _MM_HINT_T0);
        const __m512i w = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i *)b[0].qs)),
                                             _mm256_loadu_si256((const __m256i *)b[1].qs), 1);
        const __mmask64 neg = _mm512_movepi8_mask(w);
        const __m512i aw = _mm512_abs_epi8(w);
        const float d0 = h2f(b[0].d), d1 = h2f(b[1].d);
        for (int g = 0; g < G; g++) {
            const __m512i xv = _mm512_loadu_si512((const void *)(XQ[g] + i));
            const __m512i xs = _mm512_mask_sub_epi8(xv, neg, _mm512_setzero_si512(), xv);
            const __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), aw, xs);
            const float s = DX[g][i / IK_QK];
            const __m512 dv = _mm512_insertf32x8(_mm512_set1_ps(d0 * s), _mm256_set1_ps(d1 * s), 1);
            facc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dp), dv, facc[g]);
        }
    }
    for (int g = 0; g < G; g++) Y[g][o] = _mm512_reduce_add_ps(facc[g]);
}

DEF_ROWS_Q8_P(iq2xs_rows_q8_P, iq2xs_row_q8_g, BIQ2XS, IK_IQ2_XS)
DEF_ROWS_Q8_P(iq3xxs_rows_q8_P, iq3xxs_row_q8_g, BIQ3XXS, IK_IQ3_XXS)
DEF_ROWS_Q8_P(iq4xs_rows_q8_P, iq4xs_row_q8_g, BIQ4XS, IK_IQ4_XS)
DEF_ROWS_Q8_P(q80_rows_q8_P, q80_row_q8_g, BQ80, IK_Q8_0)
#endif /* IK_VNNI */

int ik_have_q8(int t)
{
#if defined(IK_VNNI)
    return t == IK_IQ2_XS || t == IK_IQ3_XXS || t == IK_IQ4_XS || t == IK_Q6_K || t == IK_Q8_0;
#else
    (void)t;
    return 0;
#endif
}

void ik_rows_q8_P(int t, float *const *Y, const int8_t *const *XQ, const float *const *DX, int T,
                  const void *W, int in, int o0, int o1)
{
#if defined(IK_VNNI)
    if (t == IK_IQ2_XS) { iq2xs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == IK_IQ3_XXS) { iq3xxs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == IK_IQ4_XS) { iq4xs_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == IK_Q6_K && in <= Q6K_MAXIN) { q6k_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
    if (t == IK_Q8_0) { q80_rows_q8_P(Y, XQ, DX, T, W, in, o0, o1); return; }
#endif
    (void)t; (void)Y; (void)XQ; (void)DX; (void)T; (void)W; (void)in; (void)o0; (void)o1;
}

void ik_rows_q8(int t, float *y, const int8_t *xq, const float *dx, const void *W, int in, int o0, int o1)
{
    ik_rows_q8_P(t, &y, &xq, &dx, 1, W, in, o0, o1);
}
