/* SPDX-License-Identifier: Apache-2.0 */
/* main.c - ink2 CLI: greedy decode from token ids.
 *
 *   ink2 MODEL.gguf --ids 1,2,3 [--gen N] [--ctx N] [--all OUT] [--logits OUT]
 *
 * --all OUT     OUT.all.f32: logits of every prompt position [n_prompt][n_vocab]
 * --logits OUT  OUT.f32: logits after the prompt; OUT.f32.<s>: after greedy step s
 * INK_PROF=1    per-phase decode profile; INK_EXPERT_Q8=1 int8 expert activations */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf --ids 1,2,3 [--gen N] [--ctx N] [--all OUT] [--logits OUT]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1], *ids = NULL, *all = NULL, *lgo = NULL;
    int gen = 8, ctx = 4096;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--ids")) ids = argv[i + 1];
        else if (!strcmp(argv[i], "--gen")) gen = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--all")) all = argv[i + 1];
        else if (!strcmp(argv[i], "--logits")) lgo = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    if (!ids) { fprintf(stderr, "--ids is required\n"); return 2; }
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
    IkState *s = ik_state_new(&m, ctx);
    float *alll = all ? (float *)malloc(sizeof(float) * (size_t)np * m.nv) : NULL;

    const float *lg = NULL;
    const double t2 = ik_now();
    for (int i = 0; i < np; i++) {
        lg = ik_forward(&m, s, tok[i], all || i == np - 1);
        if (!lg && (all || i == np - 1)) { fprintf(stderr, "forward failed at %d\n", i); return 1; }
        if (all) memcpy(alll + (size_t)i * m.nv, lg, sizeof(float) * m.nv);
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
    for (int k = 0; k < IKP_N; k++) ik_prof_s[k] = 0;
    printf("greedy:");
    fflush(stdout);
    double td = 0;
    for (int stp = 0; stp < gen; stp++) {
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
            double tot = 0;
            for (int k = 0; k < IKP_N; k++) tot += ik_prof_s[k];
            printf("profile (ms/tok):\n");
            for (int k = 0; k < IKP_N; k++)
                printf("  %-20s %8.3f  %5.1f%%\n", ik_prof_name[k], 1e3 * ik_prof_s[k] / (gen - 1), 100 * ik_prof_s[k] / tot);
        }
    }
    ik_state_free(s);
    ik_model_free(&m);
    return 0;
}
