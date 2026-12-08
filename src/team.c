/* SPDX-License-Identifier: Apache-2.0 */
/* team.c - dissemination barrier (from the Kimi K3 engine): in round r thread i raises the
 * flag of thread (i + 2^r) mod n and waits for its own; log2(n) one-line handoffs instead
 * of a central counter (0.9 us at 64 threads vs 3.8 us for GOMP). Epochs only grow, so a
 * stale flag never releases a later barrier; every thread must call it equally often. */
#include "team.h"

#define BAR_MAXT   512
#define BAR_ROUNDS 9
typedef struct { unsigned v; char pad[60]; } BarLine;
static BarLine bar_flag[BAR_MAXT][BAR_ROUNDS];
static BarLine bar_epoch[BAR_MAXT];

void ik_team_barrier(void)
{
    const int n = omp_get_num_threads();
    if (n <= 1) return;
    if (n > BAR_MAXT || n != omp_get_max_threads()) {
#pragma omp barrier
        return;
    }
    const int me = omp_get_thread_num();
    const unsigned e = ++bar_epoch[me].v;
    for (int r = 0, d = 1; d < n; r++, d <<= 1) {
        __atomic_store_n(&bar_flag[(me + d) % n][r].v, e, __ATOMIC_RELEASE);
        while ((int)(__atomic_load_n(&bar_flag[me][r].v, __ATOMIC_ACQUIRE) - e) < 0)
            __builtin_ia32_pause();
    }
}

/* the same dissemination barrier among the n threads of one group (ranks 0..n-1) */
#define GBAR_MAXG 16
static BarLine gbar_flag[GBAR_MAXG][BAR_MAXT][BAR_ROUNDS];
static BarLine gbar_epoch[GBAR_MAXG][BAR_MAXT];

void ik_group_barrier(int g, int me, int n)
{
    if (n <= 1) return;
    const unsigned e = ++gbar_epoch[g][me].v;
    for (int r = 0, d = 1; d < n; r++, d <<= 1) {
        __atomic_store_n(&gbar_flag[g][(me + d) % n][r].v, e, __ATOMIC_RELEASE);
        while ((int)(__atomic_load_n(&gbar_flag[g][me][r].v, __ATOMIC_ACQUIRE) - e) < 0)
            __builtin_ia32_pause();
    }
}
