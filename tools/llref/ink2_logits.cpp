// ink2_logits.cpp - reference logits (and intermediate tensors) from llama.cpp for comparing
// the C engine on the same GGUF.
//
//   ink2_logits MODEL.gguf OUT (--prompt TEXT | --ids 1,2,3) [--gen N] [--threads T]
//               [--all] [--dump name1,name2,...]
//
// Writes OUT.ids (prompt ids), OUT.f32 (logits of the last prompt position, n_vocab floats),
// OUT.f32.<s> (logits after greedy step s), and prints the greedy continuation.
// --all      OUT.all.f32: logits of every prompt position [n_prompt][n_vocab].
// --dump L   every graph tensor of the prompt pass whose name starts with one of the
//            comma-separated prefixes goes to OUT.t.<name>.f32 (fp32, ggml order), with
//            its shape in OUT.t.<name>.shape ("ne0 ne1 ne2 ne3").
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct DumpCtx {
    std::string out;
    std::vector<std::string> prefixes;
    bool on = true;
    std::vector<char> buf;
};

static bool want(const DumpCtx *d, const char *name)
{
    for (const auto &p : d->prefixes)
        if (!strncmp(name, p.c_str(), p.size())) return true;
    return false;
}

static bool dump_cb(struct ggml_tensor *t, bool ask, void *ud)
{
    DumpCtx *d = (DumpCtx *)ud;
    if (!d->on || !want(d, t->name)) return ask ? false : true;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        fprintf(stderr, "dump: skip %s (type %d, contiguous %d)\n", t->name, t->type, ggml_is_contiguous(t));
        return true;
    }
    const size_t nb = ggml_nbytes(t);
    d->buf.resize(nb);
    ggml_backend_tensor_get(t, d->buf.data(), 0, nb);
    const std::string base = d->out + ".t." + t->name;
    FILE *f = fopen((base + ".f32").c_str(), "wb");
    fwrite(d->buf.data(), 1, nb, f);
    fclose(f);
    f = fopen((base + ".shape").c_str(), "w");
    fprintf(f, "%lld %lld %lld %lld\n", (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2], (long long)t->ne[3]);
    fclose(f);
    return true;
}

static void top5(const float *lg, int nv)
{
    int best[5] = { -1, -1, -1, -1, -1 };
    for (int i = 0; i < nv; i++)
        for (int k = 0; k < 5; k++)
            if (best[k] < 0 || lg[i] > lg[best[k]]) {
                for (int j = 4; j > k; j--) best[j] = best[j - 1];
                best[k] = i;
                break;
            }
    printf("top5:");
    for (int k = 0; k < 5; k++) printf(" %d(%.4f)", best[k], lg[best[k]]);
    printf("\n");
}

static void write_f32(const std::string &path, const float *p, size_t n)
{
    FILE *f = fopen(path.c_str(), "wb");
    fwrite(p, sizeof(float), n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s MODEL.gguf OUT (--prompt TEXT | --ids 1,2,3) [--gen N] [--threads T] [--all] [--dump p1,p2]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    DumpCtx dc;
    dc.out = argv[2];
    std::string prompt, ids, dump;
    int gen = 8, threads = 0;
    bool all = false;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--all")) { all = true; continue; }
        if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", argv[i]); return 2; }
        if (!strcmp(argv[i], "--prompt")) prompt = argv[++i];
        else if (!strcmp(argv[i], "--ids")) ids = argv[++i];
        else if (!strcmp(argv[i], "--gen")) gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump")) dump = argv[++i];
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    for (size_t p = 0; !dump.empty() && p <= dump.size();) {
        const size_t q = dump.find(',', p);
        const std::string s = dump.substr(p, q == std::string::npos ? std::string::npos : q - p);
        if (!s.empty()) dc.prefixes.push_back(s);
        if (q == std::string::npos) break;
        p = q + 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    if (getenv("INK_LL_NO_REPACK")) mp.use_extra_bufts = false;
    llama_model *model = llama_model_load_from_file(path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);
    const int nv = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks;
    if (!ids.empty()) {
        for (const char *p = ids.c_str(); *p;) {
            toks.push_back((llama_token)strtol(p, (char **)&p, 10));
            if (*p == ',') p++;
        }
    } else {
        const int n = -llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), nullptr, 0, false, true);
        toks.resize(n);
        llama_tokenize(vocab, prompt.c_str(), (int)prompt.size(), toks.data(), n, false, true);
    }
    const int np = (int)toks.size();

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)(np + gen + 16);
    cp.n_batch = cp.n_ubatch = (uint32_t)np + 1;
    if (threads > 0) cp.n_threads = cp.n_threads_batch = threads;
    if (!dc.prefixes.empty()) {
        cp.cb_eval = dump_cb;
        cp.cb_eval_user_data = &dc;
    }
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context failed\n"); return 1; }

    FILE *f = fopen((dc.out + ".ids").c_str(), "w");
    for (llama_token t : toks) fprintf(f, "%d\n", t);
    fclose(f);
    printf("prompt ids (%d):", np);
    for (llama_token t : toks) printf(" %d", t);
    printf("\n");

    llama_batch batch = llama_batch_init(np, 0, 1);
    for (int i = 0; i < np; i++) {
        batch.token[i] = toks[i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = all || i == np - 1;
    }
    batch.n_tokens = np;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    dc.on = false;
    if (all) {
        std::vector<float> lg((size_t)np * nv);
        for (int i = 0; i < np; i++) memcpy(&lg[(size_t)i * nv], llama_get_logits_ith(ctx, i), sizeof(float) * nv);
        write_f32(dc.out + ".all.f32", lg.data(), lg.size());
    }
    const float *lg = llama_get_logits_ith(ctx, -1);
    write_f32(dc.out + ".f32", lg, (size_t)nv);
    top5(lg, nv);

    printf("greedy:");
    for (int s = 0; s < gen; s++) {
        lg = llama_get_logits_ith(ctx, -1);
        if (s > 0) write_f32(dc.out + ".f32." + std::to_string(s), lg, (size_t)nv);
        llama_token best = 0;
        for (int i = 1; i < nv; i++) if (lg[i] > lg[best]) best = i;
        char piece[256];
        const int n = llama_token_to_piece(vocab, best, piece, sizeof piece - 1, 0, true);
        piece[n > 0 ? n : 0] = 0;
        printf(" %d[%s]", best, piece);
        fflush(stdout);
        if (llama_vocab_is_eog(vocab, best)) break;
        if (llama_decode(ctx, llama_batch_get_one(&best, 1)) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
    }
    printf("\n");
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
