/* SPDX-License-Identifier: Apache-2.0 */
/* team.h - SPMD threading: one OpenMP region per forward step; every thread runs the same
 * code, takes its share of each loop by thread id (ik_split) and meets the others only at
 * ik_sync. Outside a region the team is one thread and the same code is the serial path. */
#ifndef IK_TEAM_H
#define IK_TEAM_H

#include <omp.h>
#include <time.h>

void ik_team_barrier(void);
/* barrier among the n threads of group g; me = rank in the group */
void ik_group_barrier(int g, int me, int n);

static inline int  ik_tid(void)  { return omp_get_thread_num(); }
static inline int  ik_nth(void)  { return omp_get_num_threads(); }
static inline void ik_sync(void) { ik_team_barrier(); }

/* this thread's contiguous, balanced part [lo, hi) of n items */
static inline void ik_split(long n, long *lo, long *hi)
{
    const int t = ik_tid(), p = ik_nth();
    *lo = n * t / p;
    *hi = n * (t + 1) / p;
}

static inline double ik_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

#endif /* IK_TEAM_H */
