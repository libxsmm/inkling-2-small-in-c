/* SPDX-License-Identifier: Apache-2.0 */
/* gguf.h - GGUF reader (multi-shard). Adapted from the Kimi K3 engine's k3_gguf.
 *
 * A file is [magic][u32 version][u64 n_tensors][u64 n_kv][kv...][tensor infos...][pad to
 * general.alignment][data]. NAME-0000k-of-0000N.gguf shards each have their own header.
 * ne[0] is the innermost axis: a matrix with ne = [in, out] is `out` rows of `in` weights.
 * Every count, length and offset read from a file is bounded before use. */
#ifndef IK_GGUF_H
#define IK_GGUF_H

#include <stdint.h>

typedef struct {
    char   *name;
    int     shard, type, ndim;
    int64_t ne[4];
    int64_t off;            /* absolute byte offset within its shard */
    int64_t nbytes;         /* -1 when the ggml type is not one this engine reads */
} IkTensor;

enum { IK_GV_U8, IK_GV_I8, IK_GV_U16, IK_GV_I16, IK_GV_U32, IK_GV_I32, IK_GV_F32,
       IK_GV_BOOL, IK_GV_STR, IK_GV_ARR, IK_GV_U64, IK_GV_I64, IK_GV_F64 };

typedef struct {
    char    *key;
    int      vt, at;        /* value type; element type of arrays */
    int64_t  i;
    double   f;             /* every numeric value, also integers */
    char    *s;
    int64_t *a;             /* numeric arrays of at most IK_GGUF_MAXARR elements */
    int64_t  na;
} IkKv;

#define IK_GGUF_MAXARR 65536

typedef struct {
    int        nshard;
    int       *fd;
    char     **path;
    IkTensor  *t;
    int        nt;
    int32_t   *bucket;
    int        nbucket;
    IkKv      *kv;          /* metadata of the first shard */
    int        nkv;
    char       arch[64];
} IkGguf;

int  ik_gguf_open(IkGguf *g, const char *path);   /* any shard; 0 = ok */
void ik_gguf_close(IkGguf *g);
const IkTensor *ik_gguf_find(const IkGguf *g, const char *name);
const IkKv     *ik_gguf_kv(const IkGguf *g, const char *key);
/* "<arch>.<key>": numeric value, or def when absent */
double ik_gguf_num(const IkGguf *g, const char *key, double def);
/* Bytes [off, off + n) of a shard into dst (parallel preads when called outside a team). 0 = ok. */
int ik_gguf_read(const IkGguf *g, int shard, int64_t off, int64_t n, void *dst);

#endif /* IK_GGUF_H */
