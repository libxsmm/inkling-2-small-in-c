/* SPDX-License-Identifier: Apache-2.0 */
/* par.h - the thread-group machinery shared by the target forward and the DSpark drafter:
 * a thread's place in its group, group barriers, chunk ownership, GEMV jobs over the
 * group's row slices, and the flag-based gather of row-sliced results between groups. */
#ifndef IK_PAR_H
#define IK_PAR_H

#include <stdint.h>

#include "gq.h"
#include "ink2.h"
#include "team.h"

#define CH 256           /* elementwise work and int8 activation blocks: 256-element chunks */

typedef struct { int g, r, n; } Me;   /* group, rank in it, its size */

/* INK_SYNC_OFF=1: timing experiment only (wrong results): no group barriers, no gathers */
extern int ik_sync_off;
static inline void gsync(const Me *me) { if (!ik_sync_off) ik_group_barrier(me->g, me->r, me->n); }
static inline int own(int c, int nch, const Me *me) { return (int)((long)c * me->n / nch) == me->r; }
static inline Me ik_me(void)
{
    const int tid = ik_tid();
    const Me me = { ik_g.grp[tid], ik_g.rank[tid], ik_g.nth[ik_g.grp[tid]] };
    return me;
}

/* sum of the nch chunk partials of statistic s, in chunk order */
static inline float red(const float *st, int s, int nch)
{
    float a = 0.0f;
    for (int c = 0; c < nch; c++) a += st[(size_t)s * nch + c];
    return a;
}

/* deterministic dot: the GEMV lane scheme, n % 64 == 0 */
float ik_dotf(const float *a, const float *b, int n);

/* GEMV jobs over the group's slices for T tokens: thread r of the group computes the rows
 * whose first byte lies in its share of the slices' bytes, each row read once for all T;
 * token t's outputs land at Y[t][lo + local row], times sc[t] (sc NULL: 1). */
typedef struct {
    const IkMat *w; int e;
    const float *const *X; const int8_t *const *XQ; const float *const *XD;   /* XQ NULL: fp32 X */
    float *const *Y; const float *sc;
} Job;
void ik_run_jobs(const Job *j, int n, int T, const Me *me);

/* A gather: this group's slice of every segment is complete (callers gsync first); publish
 * it, then pull the other groups' slices (nseg segments [lo + j*stride, hi + j*stride)) from
 * their replicas buf[h] into ours, and gsync. seq increases with every gather of a flag. */
typedef struct { uint64_t v; char pad[56]; } IkFlag;
void ik_gather(IkFlag *flag, float *const *buf, const int *lo, const int *hi, int nseg, int stride,
               uint64_t seq, const Me *me);

/* The same for several buffers under one flag, without the barrier before: every thread of
 * the group calls it once its own writes are done; the arrival that brings arrive[g] to
 * target publishes (arrive[g] counts every such gather of the group, so target = calls so
 * far x group size). Ends with a group barrier. */
typedef struct { float *const *buf; const int *lo, *hi; int nseg, stride; } IkGSeg;
void ik_gather_v(IkFlag *flag, IkFlag *arrive, uint64_t target, const IkGSeg *sg, int ns, uint64_t seq,
                 const Me *me);

#endif /* IK_PAR_H */
