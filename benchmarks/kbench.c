/* SPDX-License-Identifier: Apache-2.0 */
/* kbench.c - weight-streaming roofs for the engine's GEMV kernels (links src/gq.c).
 *
 *   kbench roof [GB]                 plain read, 4 zmm accumulators per thread
 *   kbench TYPE IN [GB] [q8]         TYPE rows of IN weights, GB of them, rows split evenly
 *   kbench l2 TYPE IN [q8]           one thread, 256 KB of rows re-read (L2 compute ceiling)
 *
 * TYPE: f32 bf16 q8_0 q6_k iq2_xs iq3_xxs iq4_xs. Every thread first-touches the rows it
 * streams, so run it under numactl/OMP binding to pick the scope (SNC, socket, node).
 * Prints the median GB/s of weight bytes over the timed passes. */
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gq.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int type_of(const char *s)
{
    static const struct { const char *n; int t; } tt[] = {
        { "f32", IK_F32 }, { "bf16", IK_BF16 }, { "q8_0", IK_Q8_0 }, { "q6_k", IK_Q6_K },
        { "iq2_xs", IK_IQ2_XS }, { "iq3_xxs", IK_IQ3_XXS }, { "iq4_xs", IK_IQ4_XS } };
    for (size_t i = 0; i < sizeof tt / sizeof *tt; i++) if (!strcmp(s, tt[i].n)) return tt[i].t;
    return -1;
}

/* valid blocks: random codes, small positive fp16 scales */
static void fill(int t, unsigned char *p, size_t bytes, unsigned seed)
{
    unsigned long long r = 0x9E3779B97F4A7C15ull ^ seed;
    for (size_t i = 0; i < bytes; i++) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; p[i] = (unsigned char)r; }
    int bb = 0, off = 0;
    switch (t) {
    case IK_Q8_0: bb = 34; break;
    case IK_Q6_K: bb = 210; off = 208; break;
    case IK_IQ2_XS: bb = 74; break;
    case IK_IQ3_XXS: bb = 98; break;
    case IK_IQ4_XS: bb = 136; break;
    case IK_F32: for (size_t i = 0; i + 4 <= bytes; i += 4) { const float f = 0.01f; memcpy(p + i, &f, 4); } return;
    case IK_BF16: for (size_t i = 0; i + 2 <= bytes; i += 2) { const uint16_t h = 0x3C23; memcpy(p + i, &h, 2); } return;
    }
    for (size_t b = 0; b + bb <= bytes; b += bb) { const uint16_t h = 0x2000; memcpy(p + b + off, &h, 2); }
}

static int cmpd(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: kbench roof [GB] | kbench TYPE IN [GB] [q8] | kbench l2 TYPE IN [q8]\n"); return 2; }
    const int nth = omp_get_max_threads(), passes = 20;
    double gbs[64];
    if (!strcmp(argv[1], "roof")) {
        const double gb = argc > 2 ? atof(argv[2]) : 8;
        const size_t n = (size_t)(gb * 1e9) / 64 * 16;   /* floats, multiple of 16 */
        float *a = (float *)aligned_alloc(2 << 20, n * 4);
        double sink = 0;
#pragma omp parallel
        {
            const size_t lo = n * omp_get_thread_num() / nth / 16 * 16, hi = n * (omp_get_thread_num() + 1) / nth / 16 * 16;
            for (size_t i = lo; i < hi; i++) a[i] = 1e-9f;
        }
        for (int p = 0; p <= passes; p++) {
            const double t0 = now();
            double s = 0;
#pragma omp parallel reduction(+ : s)
            {
                const size_t lo = n * omp_get_thread_num() / nth / 16 * 16, hi = n * (omp_get_thread_num() + 1) / nth / 16 * 16;
                __m512 c0 = _mm512_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
                for (size_t i = lo; i + 64 <= hi; i += 64) {
                    c0 = _mm512_add_ps(c0, _mm512_load_ps(a + i));
                    c1 = _mm512_add_ps(c1, _mm512_load_ps(a + i + 16));
                    c2 = _mm512_add_ps(c2, _mm512_load_ps(a + i + 32));
                    c3 = _mm512_add_ps(c3, _mm512_load_ps(a + i + 48));
                }
                s += _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(c0, c1), _mm512_add_ps(c2, c3)));
            }
            const double dt = now() - t0;
            sink += s;
            if (p) gbs[p - 1] = n * 4 / dt / 1e9;
        }
        qsort(gbs, passes, sizeof *gbs, cmpd);
        printf("roof           threads %3d  %7.1f GB/s  (%.2f GB, chk %g)\n", nth, gbs[passes / 2], n * 4 / 1e9, sink);
        return 0;
    }
    const int l2 = !strcmp(argv[1], "l2");
    const int ai = l2 ? 2 : 1;
    if (argc < ai + 2) return 2;
    const int t = type_of(argv[ai]), in = atoi(argv[ai + 1]);
    const int q8 = argc > ai + 2 && !strcmp(argv[argc - 1], "q8");
    const double gb = !l2 && argc > ai + 2 && strcmp(argv[ai + 2], "q8") ? atof(argv[ai + 2]) : 8;
    const size_t rb = t >= 0 ? ik_row_bytes(t, in) : 0;
    if (!rb || in % 256) { fprintf(stderr, "bad type/in\n"); return 2; }
    if (q8 && !ik_have_q8(t)) { fprintf(stderr, "no int8 kernel for %s\n", argv[ai]); return 2; }
    float *x = (float *)aligned_alloc(64, (size_t)in * 4);
    int8_t *xq = (int8_t *)aligned_alloc(64, (size_t)in);
    float dx[64];
    for (int i = 0; i < in; i++) x[i] = sinf((float)i);
    ik_quant_x(xq, dx, x, in);
    if (l2) {
        const long rows = (256 << 10) / (long)rb;
        unsigned char *W = (unsigned char *)aligned_alloc(64, (size_t)rows * rb + 64);
        float *y = (float *)malloc(sizeof(float) * rows);
        fill(t, W, (size_t)rows * rb, 1);
        int reps = 1;
        double dt = 0;
        for (;;) {
            const double t0 = now();
            for (int r = 0; r < reps; r++) {
                if (q8) ik_rows_q8(t, y, xq, dx, W, in, 0, (int)rows);
                else ik_rows(t, y, x, W, in, 0, (int)rows);
            }
            dt = now() - t0;
            if (dt > 0.5) break;
            reps *= 2;
        }
        const double w = (double)rows * in * reps;
        printf("l2   %-8s%s in %5d  %6.2f Gweights/s/core  %6.1f GB/s/core\n", argv[ai], q8 ? " q8" : "   ", in,
               w / dt / 1e9, (double)rows * rb * reps / dt / 1e9);
        return 0;
    }
    const long rows = (long)(gb * 1e9 / rb);
    unsigned char *W = (unsigned char *)aligned_alloc(2 << 20, ((size_t)rows * rb + (2 << 20)) / (2 << 20) * (2 << 20));
    float *y = (float *)malloc(sizeof(float) * rows);
#pragma omp parallel
    {
        const long lo = rows * omp_get_thread_num() / nth, hi = rows * (omp_get_thread_num() + 1) / nth;
        fill(t, W + (size_t)lo * rb, (size_t)(hi - lo) * rb, (unsigned)omp_get_thread_num());
    }
    for (int p = 0; p <= passes; p++) {
        const double t0 = now();
#pragma omp parallel
        {
            const long lo = rows * omp_get_thread_num() / nth, hi = rows * (omp_get_thread_num() + 1) / nth;
            if (q8) ik_rows_q8(t, y, xq, dx, W, in, (int)lo, (int)hi);
            else ik_rows(t, y, x, W, in, (int)lo, (int)hi);
        }
        const double dt = now() - t0;
        if (p) gbs[p - 1] = (double)rows * rb / dt / 1e9;
    }
    qsort(gbs, passes, sizeof *gbs, cmpd);
    printf("dram %-8s%s in %5d threads %3d  %7.1f GB/s  (%.2f GB)\n", argv[ai], q8 ? " q8" : "   ", in, nth,
           gbs[passes / 2], (double)rows * rb / 1e9);
    return 0;
}
