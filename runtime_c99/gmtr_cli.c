/* gmtr_cli: verify a GMTR GRU model and replay observation traces.
 *   gmtr_cli info  model.gmtr
 *   gmtr_cli replay model.gmtr obs.bin      (obs.bin: u32 n_episodes, then per episode u32 T and T*in_dim float32 LE)
 * Prints one line per step: "<episode> <t> <action> <logit0> <logit1> <logit2> <logit3>". State resets per episode. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gmtr_rt.h"

static uint8_t *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); uint8_t *b; long n;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n <= 0 || n > (1L << 30)) { fclose(f); return NULL; }
    b = (uint8_t *)malloc((size_t)n);
    if (b && fread(b, 1, (size_t)n, f) != (size_t)n) { free(b); b = NULL; }
    fclose(f); *len = (size_t)n; return b;
}

int main(int argc, char **argv) {
    size_t len, olen, pos = 4;
    uint8_t *data, *obs;
    GmtrGru m;
    int rc, ep;
    uint32_t neps;
    float *h, *scratch, *x, lg[4];
    if (argc < 3) { fprintf(stderr, "usage: gmtr_cli info|replay model.gmtr [obs.bin]\n"); return 2; }
    data = slurp(argv[2], &len);
    if (!data) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    rc = gmtr_load_gru(&m, data, len);
    if (rc) { fprintf(stderr, "load failed: %d\n", rc); return 1; }
    if (!strcmp(argv[1], "info")) {
        printf("hidden=%d in_dim=%d w_ih=%s w_hh=%s file_bytes=%lu arena_bytes=%lu\n", m.hidden, m.in_dim,
               m.w_ih.kind ? "binfactor" : "dense", m.w_hh.kind ? "binfactor" : "dense", (unsigned long)len, (unsigned long)m.arena_used);
        return 0;
    }
    if (argc < 4 || !(obs = slurp(argv[3], &olen)) || olen < 4) { fprintf(stderr, "bad obs file\n"); return 2; }
    memcpy(&neps, obs, 4);
    h = (float *)calloc((size_t)m.hidden, sizeof(float));
    scratch = (float *)calloc(gmtr_scratch_floats(&m), sizeof(float));
    x = (float *)calloc((size_t)m.in_dim, sizeof(float));
    for (ep = 0; ep < (int)neps; ep++) {
        uint32_t T, t;
        if (pos + 4 > olen) return 3;
        memcpy(&T, obs + pos, 4); pos += 4;
        memset(h, 0, sizeof(float) * (size_t)m.hidden);
        for (t = 0; t < T; t++) {
            int a;
            if (pos + 4 * (size_t)m.in_dim > olen) return 3;
            memcpy(x, obs + pos, 4 * (size_t)m.in_dim); pos += 4 * (size_t)m.in_dim;
            a = gmtr_gru_step(&m, h, x, lg, scratch);
            printf("%d %u %d %.9g %.9g %.9g %.9g\n", ep, t, a, lg[0], lg[1], lg[2], lg[3]);
        }
    }
    gmtr_free(&m);
    return 0;
}
