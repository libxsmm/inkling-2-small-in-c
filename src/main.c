/* SPDX-License-Identifier: Apache-2.0 */
/* main.c - ink2 CLI: greedy decode from token ids.
 *
 *   ink2 MODEL.gguf --ids 1,2,3 [--gen N] [--ctx N] [--all OUT] [--logits OUT]
 *   ink2 MODEL.gguf --serve SOCKET [--serve-ctx N]
 *
 * --all OUT     OUT.all.f32: logits of every prompt position [n_prompt][n_vocab]
 * --logits OUT  OUT.f32: logits after the prompt; OUT.f32.<s>: after greedy step s
 * --serve       compute backend for llama-server (LLAMA_REMOTE_BACKEND=SOCKET), see serve.c
 * INK_PROF=1    per-phase decode profile; INK_EXPERT_Q8=1 / INK_TRUNK_Q8=1 int8 activations */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dspark.h"
#include "gq.h"
#include "ink2.h"
#include "team.h"

static void write_f32(const char *path, const float *p, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, sizeof(float), n, f) != n) fprintf(stderr, "write %s failed\n", path);
    if (f) fclose(f);
}

static int argmax(const float *x, int n)
{
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* weight bytes streamed per token, by profile phase, summed over the groups' slices */
static double mat_bytes(const IkMat *w, int nexp)
{
    double b = 0;
    for (int g = 0; g < w->ng && w->gp[g]; g++) b += (double)ik_mat_rows(w, g) * w->rb * nexp;
    return b;
}

static void phase_bytes(const IkModel *m, double *b)
{
    for (int k = 0; k < IKP_N; k++) b[k] = 0;
    for (int il = 0; il < m->L; il++) {
        const IkLayer *l = &m->layer[il];
        b[IKP_PROJ] += mat_bytes(&l->wq, 1) + mat_bytes(&l->wgate, 1) + mat_bytes(&l->wk, 1) + mat_bytes(&l->wv, 1) +
                       mat_bytes(&l->wrel, 1) + mat_bytes(&l->wsink, 1);
        if (!l->swa) b[IKP_PROJ] += mat_bytes(&l->wkcp, 1) + mat_bytes(&l->wvcp, 1);
        b[IKP_WO] += mat_bytes(&l->wo, 1);
        b[IKP_ROUTER] += mat_bytes(&l->router, 1);
        b[IKP_EXP_UP] += mat_bytes(&l->gate_up, m->K);
        b[IKP_EXP_DOWN] += mat_bytes(&l->down, m->K);
    }
    b[IKP_HEAD] = mat_bytes(&m->out, 1);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL.gguf (--ids 1,2,3 [--gen N] [--ctx N] [--all OUT] [--logits OUT] | --serve SOCKET [--serve-ctx N])\n", argv[0]);
        return 2;
    }
    const char *path = argv[1], *ids = NULL, *all = NULL, *lgo = NULL, *serve = NULL, *dsp = NULL;
    int gen = 8, ctx = 4096, serve_ctx = 8192, dsp_n = 3;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ids")) ids = argv[i + 1];
        else if (!strcmp(argv[i], "--gen")) gen = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--all")) all = argv[i + 1];
        else if (!strcmp(argv[i], "--logits")) lgo = argv[i + 1];
        else if (!strcmp(argv[i], "--serve")) serve = argv[i + 1];
        else if (!strcmp(argv[i], "--serve-ctx")) serve_ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--dspark")) dsp = argv[i + 1];
        else if (!strcmp(argv[i], "--dspark-n")) dsp_n = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (serve) {
        IkModel m;
        const double t0 = ik_now();
        if (ik_model_load(&m, path)) return 1;
        printf("load %.1f s, %d threads\n", ik_now() - t0, omp_get_max_threads());
        /* full-length sliding-window caches: a rewind may reach back to any checkpoint */
        IkState *s = ik_state_new_slack(&m, serve_ctx, serve_ctx);
        if (!s) return 1;
        IkDraft *dr = dsp ? ik_draft_open(&m, dsp, serve_ctx) : NULL;
        if (dsp && !dr) return 1;
        return ik_serve(&m, s, serve, dr, dsp_n);
    }
    if (!ids) { fprintf(stderr, "--ids or --serve is required\n"); return 2; }
    int np = 0, *tok = (int *)malloc(sizeof(int) * (strlen(ids) + 1));
    for (const char *p = ids; *p;) {
        tok[np++] = (int)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
    }
    ik_prof_on = getenv("INK_PROF") && atoi(getenv("INK_PROF")) > 0;

    IkModel m;
    const double t0 = ik_now();
    if (ik_model_load(&m, path)) return 1;
    const double t1 = ik_now();
    printf("load %.1f s, %d threads\n", t1 - t0, omp_get_max_threads());
    if (np + gen > ctx) ctx = np + gen;
    if (dsp) ctx += IK_MAXT;
    IkState *s = ik_state_new(&m, ctx);
    IkDraft *dr = NULL;
    const int *tapl = NULL;
    int ntapl = 0;
    if (dsp) {
        if (!(dr = ik_draft_open(&m, dsp, ctx))) return 1;
        ntapl = ik_draft_taps(dr, &tapl);
        if (dsp_n < 1) dsp_n = 1;
        if (dsp_n > ik_draft_block(dr) - 1) dsp_n = ik_draft_block(dr) - 1;
        if (dsp_n > IK_MAXT - 1) dsp_n = IK_MAXT - 1;
    }
    float *taps = dr ? (float *)malloc(sizeof(float) * (size_t)IK_MAXT * (ntapl + 1) * m.E) : NULL;
    float *alll = all ? (float *)malloc(sizeof(float) * (size_t)np * m.nv) : NULL;
    /* INK_PREFILL_T: prompt tokens per sweep (1..IK_MAXT); bit-identical for any value */
    int pt = getenv("INK_PREFILL_T") ? atoi(getenv("INK_PREFILL_T")) : IK_MAXT;
    if (pt < 1) pt = 1;
    if (pt > IK_MAXT) pt = IK_MAXT;
    float *rows = (float *)malloc(sizeof(float) * (size_t)IK_MAXT * m.nvp);

    const float *lg = NULL;
    const double t2 = ik_now();
    for (int i = 0; i < np; i += pt) {
        const int n = np - i < pt ? np - i : pt;
        float *lr[IK_MAXT];
        for (int t = 0; t < n; t++) lr[t] = all || i + t == np - 1 ? rows + (size_t)t * m.nvp : NULL;
        if (ik_forward_n(&m, s, tok + i, n, lr, taps, tapl, ntapl) != 0) { fprintf(stderr, "forward failed at %d\n", i); return 1; }
        if (dr && ik_draft_context(dr, taps, n, i) != 0) { fprintf(stderr, "draft context failed at %d\n", i); return 1; }
        for (int t = 0; t < n; t++) if (all) memcpy(alll + (size_t)(i + t) * m.nv, lr[t], sizeof(float) * m.nv);
        if (i + n == np) lg = lr[n - 1];
    }
    const double t3 = ik_now();
    if (all) {
        char p[1024];
        snprintf(p, sizeof p, "%s.all.f32", all);
        write_f32(p, alll, (size_t)np * m.nv);
    }
    if (lgo) {
        char p[1024];
        snprintf(p, sizeof p, "%s.f32", lgo);
        write_f32(p, lg, (size_t)m.nv);
    }
    printf("prompt %d tokens in %.3f s (%.1f ms/tok)\n", np, t3 - t2, 1e3 * (t3 - t2) / np);
    memset(ik_prof_work, 0, sizeof ik_prof_work);
    memset(ik_prof_wait, 0, sizeof ik_prof_wait);
    printf("greedy:");
    fflush(stdout);
    double td = 0;
    if (dr) {
        /* speculative greedy decode: draft from the pending token y at pos, verify [y, d...] in
         * one sweep, keep the agreeing prefix and the target's next token, feed the draft the
         * verified positions, rewind the rest (free: positional state) */
        int y = argmax(lg, m.nv), done = 1, pos = np;
        long nblk = 0, nacc = 0;
        double tsw = 0, tac = 0;
        printf(" %d", y);
        const double a = ik_now();
        while (done < gen) {
            int dft[IK_MAXT], tt[IK_MAXT];
            const int nd = ik_draft_propose(dr, y, pos, dsp_n, dft);
            const int n = nd > 0 ? nd : 0;
            float *lr[IK_MAXT];
            tt[0] = y;
            for (int t = 0; t < n; t++) tt[t + 1] = dft[t];
            for (int t = 0; t <= n; t++) lr[t] = rows + (size_t)t * m.nvp;
            const double ts = ik_now();
            if (ik_forward_n(&m, s, tt, n + 1, lr, taps, tapl, ntapl) != 0) { fprintf(stderr, "\nverify failed\n"); return 1; }
            const double tq = ik_now();
            int am[IK_MAXT], acc = 0;
            ik_argmax_rows(lr, n + 1, m.nv, am);
            while (acc < n && am[acc] == dft[acc]) acc++;
            tsw += tq - ts;
            tac += ik_now() - tq;
            if (ik_draft_context(dr, taps, acc + 1, pos) != 0) { fprintf(stderr, "\ndraft context failed\n"); return 1; }
            pos += acc + 1;
            ik_state_set_pos(s, pos);
            nblk++; nacc += acc;
            for (int t = 0; t < acc && done < gen; t++, done++) printf(" %d", dft[t]);
            y = am[acc];
            if (done < gen) { printf(" %d", y); done++; }
            fflush(stdout);
        }
        td = ik_now() - a;
        long bl, dd;
        double tc, tdr;
        ik_draft_stats(dr, &bl, &dd, &tc, &tdr);
        printf("\ndspark: %ld blocks of %d drafts, %.2f accepted/block (%.1f%%), %.2f tokens/sweep, "
               "draft %.2f ms/block, context %.2f ms/block, verify sweep %.2f ms/block, accept %.2f ms/block\n", nblk, dsp_n, (double)nacc / nblk,
               100.0 * nacc / ((double)nblk * dsp_n), (double)(nacc + nblk) / nblk, 1e3 * tdr / bl, 1e3 * tc / bl,
               1e3 * tsw / nblk, 1e3 * tac / nblk);
        gen = done;
    }
    for (int stp = 0; !dr && stp < gen; stp++) {
        const int nx = argmax(lg, m.nv);
        printf(" %d", nx);
        fflush(stdout);
        if (stp == gen - 1) break;
        const double a = ik_now();
        lg = ik_forward(&m, s, nx, 1);
        td += ik_now() - a;
        if (!lg) { fprintf(stderr, "\nforward failed\n"); return 1; }
        if (lgo) {
            char p[1024];
            snprintf(p, sizeof p, "%s.f32.%d", lgo, stp + 1);
            write_f32(p, lg, (size_t)m.nv);
        }
    }
    printf("\n");
    if (gen > 1) {
        const double ms = 1e3 * td / (gen - 1);
        printf("decode %d tokens: %.2f ms/tok (%.2f tok/s)\n", gen - 1, ms, 1e3 / ms);
        if (ik_prof_on) {
            const int nt = omp_get_max_threads(), n = gen - 1;
            double tw = 0, by[IKP_N], tb = 0;
            phase_bytes(&m, by);
            printf("profile (ms/tok): phase, wall = work+wait of thread 0, slowest thread's work (tid/group), mean work, mean wait,\n"
                   "  weight GB/token, GB/s over wall and over the slowest thread's work\n");
            for (int k = 0; k < IKP_N; k++) {
                double mx = 0, sw = 0, sx = 0;
                int at = 0;
                for (int t = 0; t < nt; t++) {
                    if (ik_prof_work[t][k] > mx) { mx = ik_prof_work[t][k]; at = t; }
                    sw += ik_prof_work[t][k];
                    sx += ik_prof_wait[t][k];
                }
                const double wall = ik_prof_work[0][k] + ik_prof_wait[0][k];
                tw += wall;
                tb += by[k];
                double gmn = 1e30, gmx = 0;
                for (int gg = 0; gg < ik_g.ng; gg++) {
                    double sg = 0;
                    for (int t = 0; t < nt; t++) if (ik_g.grp[t] == gg) sg += ik_prof_work[t][k];
                    sg /= ik_g.nth[gg];
                    if (sg < gmn) gmn = sg;
                    if (sg > gmx) gmx = sg;
                }
                printf("  %-16s wall %6.3f  max-work %6.3f (t%3d g%d)  mean-work %6.3f  mean-wait %6.3f  groups %6.3f-%6.3f", ik_prof_name[k],
                       1e3 * wall / n, 1e3 * mx / n, at, ik_g.grp[at], 1e3 * sw / nt / n, 1e3 * sx / nt / n, 1e3 * gmn / n, 1e3 * gmx / n);
                if (by[k] > 0) printf("  %5.3f GB  %6.0f / %6.0f GB/s", by[k] / 1e9, by[k] * n / wall / 1e9, by[k] * n / mx / 1e9);
                printf("\n");
            }
            printf("  %-16s wall %6.3f  %.3f GB/token  %.0f GB/s\n", "total", 1e3 * tw / n, tb / 1e9, tb * n / tw / 1e9);
        }
    }
    /* INK_BENCH_T=1: the cost of one sweep of T = 1..IK_MAXT tokens at the current position
     * (a speculative verify), each followed by a free rewind */
    if (getenv("INK_BENCH_T") && atoi(getenv("INK_BENCH_T")) > 0) {
        const int p0 = ik_state_pos(s), reps = 10;
        int tt[IK_MAXT];
        for (int t = 0; t < IK_MAXT; t++) tt[t] = tok[t % np];
        for (int T = 1; T <= IK_MAXT && p0 + T <= ik_state_ctx(s); T++) {
            float *lr[IK_MAXT];
            for (int t = 0; t < T; t++) lr[t] = rows + (size_t)t * m.nvp;
            double best = 1e30;
            for (int r = 0; r < reps; r++) {
                const double a = ik_now();
                ik_forward_n(&m, s, tt, T, lr, NULL, NULL, 0);
                const double d = ik_now() - a;
                if (d < best) best = d;
                ik_state_set_pos(s, p0);
            }
            printf("sweep T=%d: %.2f ms (%.2f ms/token)\n", T, 1e3 * best, 1e3 * best / T);
        }
    }
    ik_state_free(s);
    ik_model_free(&m);
    return 0;
}
