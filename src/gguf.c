/* SPDX-License-Identifier: Apache-2.0 */
/* gguf.c - see gguf.h. */
#define _GNU_SOURCE

#include "gguf.h"

#include <fcntl.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "gq.h"

#define MAXSHARD   1024
#define MAXSTR     ((int64_t)64 << 20)
#define MAXKEY     4096
#define MAXTENSORS (1 << 22)
#define MAXKV      (1 << 20)

/* ------------------------------------------------------------- buffered reader */
typedef struct {
    int            fd;
    int64_t        size, pos;
    unsigned char *buf;
    int64_t        b0, blen;
    int            bad;
} Rd;

#define RDCAP ((int64_t)4 << 20)

static int rd_need(Rd *r, int64_t n)
{
    if (r->bad) return 0;
    if (n > RDCAP || r->pos + n > r->size) { r->bad = 1; return 0; }
    if (r->pos >= r->b0 && r->pos + n <= r->b0 + r->blen) return 1;
    r->b0 = r->pos;
    r->blen = 0;
    const int64_t want = r->size - r->pos < RDCAP ? r->size - r->pos : RDCAP;
    while (r->blen < want) {
        const ssize_t got = pread(r->fd, r->buf + r->blen, (size_t)(want - r->blen), (off_t)(r->b0 + r->blen));
        if (got <= 0) break;
        r->blen += got;
    }
    if (r->blen < n) { r->bad = 1; return 0; }
    return 1;
}

static void rd_bytes(Rd *r, void *dst, int64_t n)
{
    if (!rd_need(r, n)) { memset(dst, 0, (size_t)n); return; }
    memcpy(dst, r->buf + (r->pos - r->b0), (size_t)n);
    r->pos += n;
}

static uint64_t rd_u64(Rd *r) { uint64_t v; rd_bytes(r, &v, 8); return v; }
static uint32_t rd_u32(Rd *r) { uint32_t v; rd_bytes(r, &v, 4); return v; }

static char *rd_str(Rd *r, int keep, int64_t maxlen)
{
    const uint64_t n = rd_u64(r);
    if (r->bad || n > (uint64_t)maxlen || (int64_t)n > r->size - r->pos) { r->bad = 1; return NULL; }
    if (!keep) { r->pos += (int64_t)n; return NULL; }
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) { r->bad = 1; return NULL; }
    for (int64_t done = 0; done < (int64_t)n;) {
        const int64_t c = (int64_t)n - done < RDCAP ? (int64_t)n - done : RDCAP;
        rd_bytes(r, s + done, c);
        done += c;
    }
    s[n] = 0;
    return s;
}

static int vt_size(int vt)
{
    switch (vt) {
    case IK_GV_U8: case IK_GV_I8: case IK_GV_BOOL: return 1;
    case IK_GV_U16: case IK_GV_I16: return 2;
    case IK_GV_U32: case IK_GV_I32: case IK_GV_F32: return 4;
    case IK_GV_U64: case IK_GV_I64: case IK_GV_F64: return 8;
    default: return 0;
    }
}

static void rd_num(Rd *r, int vt, int64_t *iv, double *fv)
{
    unsigned char b[8] = { 0 };
    rd_bytes(r, b, vt_size(vt));
    int64_t i = 0; double f = 0;
    switch (vt) {
    case IK_GV_U8: case IK_GV_BOOL: i = b[0]; break;
    case IK_GV_I8:  i = (int8_t)b[0]; break;
    case IK_GV_U16: { uint16_t v; memcpy(&v, b, 2); i = v; } break;
    case IK_GV_I16: { int16_t v;  memcpy(&v, b, 2); i = v; } break;
    case IK_GV_U32: { uint32_t v; memcpy(&v, b, 4); i = v; } break;
    case IK_GV_I32: { int32_t v;  memcpy(&v, b, 4); i = v; } break;
    case IK_GV_U64: { uint64_t v; memcpy(&v, b, 8); i = (int64_t)v; } break;
    case IK_GV_I64: { int64_t v;  memcpy(&v, b, 8); i = v; } break;
    case IK_GV_F32: { float v;    memcpy(&v, b, 4); f = v; i = (int64_t)v; } break;
    case IK_GV_F64: { double v;   memcpy(&v, b, 8); f = v; i = (int64_t)v; } break;
    }
    if (vt != IK_GV_F32 && vt != IK_GV_F64) f = (double)i;
    *iv = i; *fv = f;
}

static int rd_kv(Rd *r, IkKv *kv, int keep)
{
    memset(kv, 0, sizeof *kv);
    kv->key = rd_str(r, 1, MAXKEY);
    kv->vt = (int)rd_u32(r);
    if (r->bad) return -1;
    if (kv->vt == IK_GV_STR) {
        kv->s = rd_str(r, keep, MAXSTR);
    } else if (kv->vt == IK_GV_ARR) {
        kv->at = (int)rd_u32(r);
        const uint64_t n = rd_u64(r);
        if (r->bad || n > (uint64_t)1 << 40) return -1;
        kv->na = (int64_t)n;
        if (kv->at == IK_GV_STR) {
            for (uint64_t k = 0; k < n && !r->bad; k++) rd_str(r, 0, MAXSTR);
        } else {
            const int es = vt_size(kv->at);
            if (!es || (int64_t)n > (r->size - r->pos) / es) return -1;
            if (keep && n <= IK_GGUF_MAXARR) {
                kv->a = (int64_t *)malloc(sizeof(int64_t) * (n ? n : 1));
                if (!kv->a) return -1;
                for (uint64_t k = 0; k < n; k++) { double f; rd_num(r, kv->at, &kv->a[k], &f); }
            } else {
                r->pos += (int64_t)n * es;
            }
        }
    } else if (vt_size(kv->vt)) {
        rd_num(r, kv->vt, &kv->i, &kv->f);
    } else {
        return -1;
    }
    return r->bad ? -1 : 0;
}

/* ------------------------------------------------------------------------ index */
static uint64_t fnv1a(const char *s)
{
    uint64_t h = 1469598103934665603ull;
    for (; *s; s++) { h ^= (unsigned char)*s; h *= 1099511628211ull; }
    return h;
}

static int build_index(IkGguf *g)
{
    int nb = 1;
    while (nb < 2 * g->nt + 2) nb <<= 1;
    g->bucket = (int32_t *)malloc(sizeof(int32_t) * (size_t)nb);
    if (!g->bucket) return -1;
    for (int i = 0; i < nb; i++) g->bucket[i] = -1;
    g->nbucket = nb;
    for (int i = 0; i < g->nt; i++) {
        int j = (int)(fnv1a(g->t[i].name) & (uint64_t)(nb - 1));
        while (g->bucket[j] >= 0) {
            if (!strcmp(g->t[g->bucket[j]].name, g->t[i].name)) {
                fprintf(stderr, "gguf: duplicate tensor %s\n", g->t[i].name);
                return -1;
            }
            j = (j + 1) & (nb - 1);
        }
        g->bucket[j] = i;
    }
    return 0;
}

const IkTensor *ik_gguf_find(const IkGguf *g, const char *name)
{
    if (!g->bucket) return NULL;
    int j = (int)(fnv1a(name) & (uint64_t)(g->nbucket - 1));
    while (g->bucket[j] >= 0) {
        const IkTensor *t = &g->t[g->bucket[j]];
        if (!strcmp(t->name, name)) return t;
        j = (j + 1) & (g->nbucket - 1);
    }
    return NULL;
}

const IkKv *ik_gguf_kv(const IkGguf *g, const char *key)
{
    for (int i = 0; i < g->nkv; i++)
        if (g->kv[i].key && !strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

double ik_gguf_num(const IkGguf *g, const char *key, double def)
{
    char full[192];
    snprintf(full, sizeof full, "%s.%s", g->arch, key);
    const IkKv *v = ik_gguf_kv(g, full);
    return v && v->vt != IK_GV_STR && v->vt != IK_GV_ARR ? v->f : def;
}

/* ------------------------------------------------------------------------ open */
static int parse_shard(IkGguf *g, int shard, int keep_kv, int *cap)
{
    const char *path = g->path[shard];
    Rd r;
    memset(&r, 0, sizeof r);
    r.fd = g->fd[shard];
    struct stat sb;
    if (fstat(r.fd, &sb) != 0) { perror(path); return -1; }
    r.size = (int64_t)sb.st_size;
    r.buf = (unsigned char *)malloc((size_t)RDCAP);
    if (!r.buf) return -1;

    char magic[4];
    rd_bytes(&r, magic, 4);
    const uint32_t ver = rd_u32(&r);
    const uint64_t nt = rd_u64(&r), nkv = rd_u64(&r);
    if (r.bad || memcmp(magic, "GGUF", 4) || ver < 2 || ver > 3 || nt > MAXTENSORS || nkv > MAXKV) {
        fprintf(stderr, "gguf: %s is not a GGUF v2/v3 file\n", path);
        free(r.buf); return -1;
    }
    int64_t align = 32;
    IkKv *kv = keep_kv ? (IkKv *)calloc(nkv ? nkv : 1, sizeof(IkKv)) : NULL;
    if (keep_kv && !kv) { free(r.buf); return -1; }
    if (keep_kv) { g->kv = kv; g->nkv = (int)nkv; }
    for (uint64_t k = 0; k < nkv; k++) {
        IkKv tmp, *dst = keep_kv ? &kv[k] : &tmp;
        if (rd_kv(&r, dst, keep_kv) != 0) {
            fprintf(stderr, "gguf: %s: malformed metadata entry %llu\n", path, (unsigned long long)k);
            free(r.buf); return -1;
        }
        if (dst->key && !strcmp(dst->key, "general.alignment") && dst->i > 0 && dst->i <= 65536 && !(dst->i & (dst->i - 1)))
            align = dst->i;
        if (!keep_kv) { free(tmp.key); free(tmp.s); free(tmp.a); }
    }

    const int first = g->nt;
    if (g->nt + (int64_t)nt > *cap) {
        int nc = *cap ? *cap : 1024;
        while (nc < g->nt + (int64_t)nt) nc *= 2;
        IkTensor *t = (IkTensor *)realloc(g->t, sizeof(IkTensor) * (size_t)nc);
        if (!t) { free(r.buf); return -1; }
        g->t = t; *cap = nc;
    }
    for (uint64_t k = 0; k < nt; k++) {
        IkTensor *t = &g->t[g->nt];
        memset(t, 0, sizeof *t);
        t->name = rd_str(&r, 1, 1024);
        t->ndim = (int)rd_u32(&r);
        if (r.bad || !t->name || t->ndim < 1 || t->ndim > 4) {
            fprintf(stderr, "gguf: %s: malformed tensor info %llu\n", path, (unsigned long long)k);
            free(t->name); free(r.buf); return -1;
        }
        g->nt++;
        int64_t numel = 1;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        for (int d = 0; d < t->ndim; d++) {
            const uint64_t ne = rd_u64(&r);
            if (ne == 0 || ne > ((uint64_t)1 << 40) || numel > ((int64_t)1 << 42) / (int64_t)ne) {
                fprintf(stderr, "gguf: %s: tensor %s has an implausible shape\n", path, t->name);
                free(r.buf); return -1;
            }
            t->ne[d] = (int64_t)ne;
            numel *= (int64_t)ne;
        }
        t->type = (int)rd_u32(&r);
        t->off = (int64_t)rd_u64(&r);
        t->shard = shard;
        const size_t rb = ik_row_bytes(t->type, t->ne[0]);
        t->nbytes = rb ? (int64_t)rb * (numel / t->ne[0]) : -1;
    }
    if (r.bad) { fprintf(stderr, "gguf: %s: truncated header\n", path); free(r.buf); return -1; }
    const int64_t data = (r.pos + align - 1) / align * align;
    for (int i = first; i < g->nt; i++) {
        IkTensor *t = &g->t[i];
        if (t->off < 0 || t->off > r.size || (t->nbytes >= 0 && t->nbytes > r.size - data - t->off)) {
            fprintf(stderr, "gguf: %s: tensor %s lies outside the file\n", path, t->name);
            free(r.buf); return -1;
        }
        t->off += data;
    }
    free(r.buf);
    return 0;
}

/* NAME-00001-of-00006.gguf -> prefix "NAME-", count 6; else count 1 */
static int shard_pattern(const char *path, size_t *plen, int *count)
{
    const size_t n = strlen(path);
    const char *tail = "-00000-of-00000.gguf";
    const size_t tl = strlen(tail);
    *count = 1;
    if (n < tl) return 0;
    const char *s = path + n - tl;
    for (size_t i = 0; i < tl; i++) {
        const char want = tail[i];
        if (want == '0' ? (s[i] < '0' || s[i] > '9') : s[i] != want) return 0;
    }
    *plen = (size_t)(s - path) + 1;
    *count = atoi(s + 10);
    return *count >= 1 && *count <= MAXSHARD;
}

int ik_gguf_open(IkGguf *g, const char *path)
{
    memset(g, 0, sizeof *g);
    size_t plen = 0;
    int ns = 1;
    const int split = shard_pattern(path, &plen, &ns);
    g->nshard = ns;
    g->fd = (int *)malloc(sizeof(int) * (size_t)ns);
    g->path = (char **)calloc((size_t)ns, sizeof(char *));
    if (!g->fd || !g->path) { ik_gguf_close(g); return -1; }
    for (int i = 0; i < ns; i++) g->fd[i] = -1;
    int cap = 0;
    for (int i = 0; i < ns; i++) {
        const size_t len = (split ? plen : strlen(path)) + 32;
        g->path[i] = (char *)malloc(len);
        if (!g->path[i]) { ik_gguf_close(g); return -1; }
        if (split) snprintf(g->path[i], len, "%.*s%05d-of-%05d.gguf", (int)plen, path, i + 1, ns);
        else snprintf(g->path[i], len, "%s", path);
        g->fd[i] = open(g->path[i], O_RDONLY);
        if (g->fd[i] < 0) { perror(g->path[i]); ik_gguf_close(g); return -1; }
        if (parse_shard(g, i, i == 0, &cap) != 0) { ik_gguf_close(g); return -1; }
    }
    if (build_index(g) != 0) { ik_gguf_close(g); return -1; }
    const IkKv *a = ik_gguf_kv(g, "general.architecture");
    if (a && a->s) snprintf(g->arch, sizeof g->arch, "%s", a->s);
    return 0;
}

void ik_gguf_close(IkGguf *g)
{
    for (int i = 0; i < g->nt; i++) free(g->t[i].name);
    free(g->t);
    for (int i = 0; i < g->nkv; i++) { free(g->kv[i].key); free(g->kv[i].s); free(g->kv[i].a); }
    free(g->kv);
    free(g->bucket);
    for (int i = 0; g->fd && i < g->nshard; i++) if (g->fd[i] >= 0) close(g->fd[i]);
    for (int i = 0; g->path && i < g->nshard; i++) free(g->path[i]);
    free(g->fd);
    free(g->path);
    memset(g, 0, sizeof *g);
}

int ik_gguf_read(const IkGguf *g, int shard, int64_t off, int64_t n, void *dst)
{
    if (n <= 0) return 0;
    const int64_t chunk = (int64_t)64 << 20;
    const int64_t nc = (n + chunk - 1) / chunk;
    int bad = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(| : bad) if (nc > 1 && !omp_in_parallel())
    for (int64_t c = 0; c < nc; c++) {
        int64_t p = c * chunk;
        const int64_t e = p + chunk < n ? p + chunk : n;
        while (p < e) {
            const ssize_t got = pread(g->fd[shard], (char *)dst + p, (size_t)(e - p), (off_t)(off + p));
            if (got <= 0) { bad = 1; break; }
            p += got;
        }
    }
    return bad ? -1 : 0;
}
