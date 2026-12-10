/* GMTR v1 portable C99 runtime for GEOMETRIA GRU policies.
 * - verifies magic, version, header bounds and SHA-256 before use
 * - parses the JSON header with a bounded parser (no recursion beyond GMTR_MAX_DEPTH, fixed node pool)
 * - binfactor matrices are executed from packed sign bits; no dense matrix is reconstructed
 * - int*_row / f16 / f32 tensors are decoded to float once at load (storage != compute precision)
 * MIT licence. */
#ifndef GMTR_RT_H
#define GMTR_RT_H
#include <stddef.h>
#include <stdint.h>

#define GMTR_OK 0
#define GMTR_E_FORMAT -1
#define GMTR_E_CHECKSUM -2
#define GMTR_E_UNSUPPORTED -3
#define GMTR_E_NOMEM -4
#define GMTR_E_SHAPE -5

#define GMTR_MAX_PATHS 8
#define GMTR_MAX_HIDDEN 4096

typedef struct {
    int kind; /* 0 dense float, 1 binfactor */
    int rows, cols;
    float *dense;                      /* kind 0 */
    int npaths;                        /* kind 1 */
    int rank[GMTR_MAX_PATHS];
    const uint8_t *U[GMTR_MAX_PATHS];  /* packed sign bits, rows x rank, row-major, MSB-first */
    const uint8_t *V[GMTR_MAX_PATHS];  /* packed sign bits, cols x rank */
    float *h[GMTR_MAX_PATHS], *l[GMTR_MAX_PATHS], *g[GMTR_MAX_PATHS];
} GmtrMat;

typedef struct {
    int hidden, in_dim;
    GmtrMat w_ih, w_hh, head_w;
    float *b_ih, *b_hh, *head_b;
    void *arena;      /* all float allocations live here */
    size_t arena_used, arena_cap;
} GmtrGru;

int gmtr_load_gru(GmtrGru *m, const uint8_t *data, size_t len);
void gmtr_free(GmtrGru *m);
/* h: hidden state (hidden floats, zero to reset); obs: in_dim floats; logits_out: 4 floats. Returns argmax action. */
int gmtr_gru_step(const GmtrGru *m, float *h, const float *obs, float *logits_out, float *scratch);
size_t gmtr_scratch_floats(const GmtrGru *m);
void gmtr_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
#endif
