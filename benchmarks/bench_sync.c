/* SPDX-License-Identifier: Apache-2.0 */
/* bench_sync.c - cost of the team barrier and of the "every thread reads a shared vector
 * written by all threads" pattern, at the bound thread count (OMP_NUM_THREADS). */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

#include "team.h"

int main(int argc, char **argv)
{
    const int iters = argc > 1 ? atoi(argv[1]) : 20000, E = 4608;
    static float v[8 * 4608];
    double tb = 0, tr = 0, sink = 0;
#pragma omp parallel reduction(+ : sink)
    {
        for (int w = 0; w < 1000; w++) ik_sync();
        const double t0 = ik_now();
        for (int i = 0; i < iters; i++) ik_sync();
        const double t1 = ik_now();
        long lo, hi;
        /* write own slice of 8 vectors, sync, everybody reads all of them */
        for (int i = 0; i < iters / 10; i++) {
            ik_split(E, &lo, &hi);
            for (int s = 0; s < 8; s++) for (long k = lo; k < hi; k++) v[s * E + k] = (float)(i + k);
            ik_sync();
            float acc = 0;
            for (int k = 0; k < 8 * E; k++) acc += v[k];
            sink += acc;
            ik_sync();
        }
        const double t2 = ik_now();
        if (ik_tid() == 0) { tb = (t1 - t0) / iters; tr = (t2 - t1) / (iters / 10); }
    }
    printf("threads %3d  barrier %.2f us  write-slices+sync+read-all(8x%d)+sync %.2f us  (%g)\n",
           omp_get_max_threads(), tb * 1e6, E, tr * 1e6, sink > 0 ? 1.0 : 0.0);
    return 0;
}
