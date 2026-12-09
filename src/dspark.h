/* SPDX-License-Identifier: Apache-2.0 */
/* dspark.h - the DSpark draft model for speculative decode (see dspark.c). */
#ifndef IK_DSPARK_H
#define IK_DSPARK_H

#include "ink2.h"

typedef struct IkDraft IkDraft;

/* Load the draft GGUF (arch dflash, the Inkling2 DSpark) against target m; ctx positions. */
IkDraft *ik_draft_open(const IkModel *m, const char *path, int ctx);
/* The target layers whose inputs the draft reads (the final-norm output comes after them):
 * pass them to ik_forward_n as tap_l. Returns their count. */
int ik_draft_taps(const IkDraft *d, const int **layers);
/* tokens per trained block: at most block - 1 drafts per proposal */
int ik_draft_block(const IkDraft *d);
/* Feed n verified positions pos0.. : taps [n][ntap_l + 1][E] from ik_forward_n. 0 = ok. */
int ik_draft_context(IkDraft *d, const float *taps, int n, int pos0);
/* Draft nd tokens following anchor at position pos0 (positions < pos0 fed through
 * ik_draft_context); out[i] proposes position pos0 + 1 + i. Returns nd, or -1. */
int ik_draft_propose(IkDraft *d, int anchor, int pos0, int nd, int *out);
void ik_draft_stats(const IkDraft *d, long *blocks, long *drafted, double *t_ctx, double *t_draft);

#endif /* IK_DSPARK_H */
