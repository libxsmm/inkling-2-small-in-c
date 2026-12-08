/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
/* bench_bcast.c - cost of consuming a small vector produced by threads on every SNC:
 *   a) all threads read it (384 floats, the router logits) and run the top-k scan
 *   b) thread 0 scans, publishes 16 values, barrier, all read those
 *   c) per group: the group's threads pull a replica into node-local memory, group barrier,
 *      then every thread scans its group's replica
 * plus the same for an 18 KB GEMV input (all read vs per-group replica). */
#include <math.h>
#include <numa.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "team.h"

#define NE 384
#define E 4608
static float rl[NE] __attribute__((aligned(64)));
static float x[E] __attribute__((aligned(64)));
static int sel_pub[16] __attribute__((aligned(64)));

static int topk(const float *v, int *sel)
{
    float best[8];
    for (int k = 0; k < 8; k++) { best[k] = -INFINITY; sel[k] = -1; }
    for (int e = 0; e < NE; e++) {
        const float s = 1.0f / (1.0f + expf(-v[e]));
        if (s <= best[7]) continue;
        int k = 7;
        while (k > 0 && s > best[k - 1]) { best[k] = best[k - 1]; sel[k] = sel[k - 1]; k--; }
        best[k] = s; sel[k] = e;
    }
    return sel[0];
}

int main(int argc, char **argv)
{
    const int it = argc > 1 ? atoi(argv[1]) : 2000, nt = omp_get_max_threads();
    int grp[1024], rank[1024], gn[16] = { 0 }, ng = 0, node[16];
    float *rep[16], *xrep[16];
#pragma omp parallel
    {
        const int nd = numa_node_of_cpu(sched_getcpu());
#pragma omp critical
        {
            int g = 0;
            while (g < ng && node[g] != nd) g++;
            if (g == ng) node[ng++] = nd;
            grp[omp_get_thread_num()] = g;
        }
    }
    for (int t = 0; t < nt; t++) rank[t] = gn[grp[t]]++;
    for (int g = 0; g < ng; g++) {
        rep[g] = (float *)numa_alloc_onnode(NE * 4, node[g]);
        xrep[g] = (float *)numa_alloc_onnode(E * 4, node[g]);
    }
    double ta = 0, tb = 0, tc = 0, txa = 0, txc = 0, sink = 0;
#pragma omp parallel reduction(+ : sink)
    {
        const int t = omp_get_thread_num(), g = grp[t], r = rank[t], n = gn[g];
        int sel[8];
        for (int pass = 0; pass < 2; pass++) {
            double a = 0, b = 0, c = 0, xa = 0, xc = 0;
            for (int i = 0; i < it; i++) {
                /* produce: thread t writes its rows of rl and x */
                for (int e = NE * t / nt; e < NE * (t + 1) / nt; e++) rl[e] = (float)((e * 7 + i) % 13) - 6.0f;
                for (int e = E * t / nt; e < E * (t + 1) / nt; e++) x[e] = (float)(e + i);
                ik_sync();
                double t0 = ik_now();
                sink += topk(rl, sel);                                     /* a */
                ik_sync();
                double t1 = ik_now();
                a += t1 - t0;
                for (int e = NE * t / nt; e < NE * (t + 1) / nt; e++) rl[e] += 1.0f;
                ik_sync();
                t0 = ik_now();
                if (t == 0) { topk(rl, sel); memcpy(sel_pub, sel, sizeof sel); }   /* b */
                ik_sync();
                sink += sel_pub[0];
                ik_sync();
                t1 = ik_now();
                b += t1 - t0;
                for (int e = NE * t / nt; e < NE * (t + 1) / nt; e++) rl[e] += 1.0f;
                ik_sync();
                t0 = ik_now();
                for (int e = NE * r / n; e < NE * (r + 1) / n; e++) rep[g][e] = rl[e];   /* c */
                ik_group_barrier(g, r, n);
                sink += topk(rep[g], sel);
                ik_sync();
                t1 = ik_now();
                c += t1 - t0;
                /* 18 KB input: every thread sums all of x, vs per-group replica */
                t0 = ik_now();
                float s = 0;
                for (int e = 0; e < E; e++) s += x[e];
                sink += s;
                ik_sync();
                t1 = ik_now();
                xa += t1 - t0;
                for (int e = E * t / nt; e < E * (t + 1) / nt; e++) x[e] += 1.0f;
                ik_sync();
                t0 = ik_now();
                for (int e = E * r / n; e < E * (r + 1) / n; e++) xrep[g][e] = x[e];
                ik_group_barrier(g, r, n);
                s = 0;
                for (int e = 0; e < E; e++) s += xrep[g][e];
                sink += s;
                ik_sync();
                t1 = ik_now();
                xc += t1 - t0;
            }
            if (pass == 1 && t == 0) { ta = a; tb = b; tc = c; txa = xa; txc = xc; }
        }
    }
    printf("threads %3d groups %d | top-k: all-read %6.1f us, one+bcast %6.1f us, group replica %6.1f us"
           " | 18KB input: all-read %6.1f us, group replica %6.1f us (%g)\n", nt, ng,
           ta / it * 1e6, tb / it * 1e6, tc / it * 1e6, txa / it * 1e6, txc / it * 1e6, sink > 0 ? 1.0 : 0.0);
    return 0;
}
