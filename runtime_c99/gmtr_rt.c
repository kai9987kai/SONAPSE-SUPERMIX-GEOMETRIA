/* GMTR v1 C99 runtime. See gmtr_rt.h. MIT licence. */
#include "gmtr_rt.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ SHA-256 (FIPS 180-4) */
static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(uint32_t st[8], const uint8_t *p) {
    uint32_t w[64], a, b, c, d, e, f, g, h;
    int i;
    for (i = 0; i < 16; i++) w[i] = (uint32_t)p[4*i] << 24 | (uint32_t)p[4*i+1] << 16 | (uint32_t)p[4*i+2] << 8 | p[4*i+3];
    for (i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i-15], 7) ^ ROR(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = ROR(w[i-2], 17) ^ ROR(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    a = st[0]; b = st[1]; c = st[2]; d = st[3]; e = st[4]; f = st[5]; g = st[6]; h = st[7];
    for (i = 0; i < 64; i++) {
        uint32_t t1 = h + (ROR(e, 6) ^ ROR(e, 11) ^ ROR(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i];
        uint32_t t2 = (ROR(a, 2) ^ ROR(a, 13) ^ ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
        h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}
void gmtr_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    uint8_t buf[128];
    size_t i, full = len / 64, rem = len % 64;
    uint64_t bits = (uint64_t)len * 8;
    for (i = 0; i < full; i++) sha_block(st, data + 64 * i);
    memset(buf, 0, sizeof buf);
    memcpy(buf, data + 64 * full, rem);
    buf[rem] = 0x80;
    {
        size_t tot = rem + 1 + 8 <= 64 ? 64 : 128;
        for (i = 0; i < 8; i++) buf[tot - 1 - i] = (uint8_t)(bits >> (8 * i));
        sha_block(st, buf);
        if (tot == 128) sha_block(st, buf + 64);
    }
    for (i = 0; i < 8; i++) { out[4*i] = (uint8_t)(st[i] >> 24); out[4*i+1] = (uint8_t)(st[i] >> 16); out[4*i+2] = (uint8_t)(st[i] >> 8); out[4*i+3] = (uint8_t)st[i]; }
}

/* ------------------------------------------------------------------ helpers */
static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    float f;
    if (e == 0) {
        if (m == 0) u = s;
        else { f = ldexpf((float)m, -24); return (h >> 15) ? -f : f; }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }
static uint32_t rd32(const uint8_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24; }

static float *arena_alloc(GmtrGru *m, size_t n) {
    size_t bytes = n * sizeof(float);
    float *p;
    if (m->arena_used + bytes > m->arena_cap) return NULL;
    p = (float *)((char *)m->arena + m->arena_used);
    m->arena_used += (bytes + 15) & ~(size_t)15;
    return p;
}

/* ------------------------------------------------------------------ bounded JSON parser */
enum { J_OBJ, J_ARR, J_STR, J_NUM, J_LIT };
typedef struct { int type, first, next; const char *key; int klen; const char *s; int slen; double num; } JNode;
#define J_MAX 8192
#define J_DEPTH 16
typedef struct { const char *p, *end; JNode *n; int used; } JP;

static void ws(JP *j) { while (j->p < j->end && (*j->p == ' ' || *j->p == '\n' || *j->p == '\r' || *j->p == '\t')) j->p++; }
static int jnew(JP *j, int t) { if (j->used >= J_MAX) return -1; memset(&j->n[j->used], 0, sizeof(JNode)); j->n[j->used].type = t; j->n[j->used].first = j->n[j->used].next = -1; return j->used++; }
static int jstr(JP *j, const char **s, int *len) {
    if (j->p >= j->end || *j->p != '"') return -1;
    j->p++; *s = j->p;
    while (j->p < j->end && *j->p != '"') { if (*j->p == '\\') { j->p++; if (j->p >= j->end) return -1; } j->p++; }
    if (j->p >= j->end) return -1;
    *len = (int)(j->p - *s); j->p++;
    return 0;
}
static int jval(JP *j, int depth) {
    int id, prev = -1;
    if (depth > J_DEPTH) return -1;
    ws(j);
    if (j->p >= j->end) return -1;
    if (*j->p == '{' || *j->p == '[') {
        int obj = *j->p == '{';
        id = jnew(j, obj ? J_OBJ : J_ARR);
        if (id < 0) return -1;
        j->p++; ws(j);
        if (j->p < j->end && *j->p == (obj ? '}' : ']')) { j->p++; return id; }
        for (;;) {
            const char *k = NULL; int kl = 0, c;
            ws(j);
            if (obj) { if (jstr(j, &k, &kl)) return -1; ws(j); if (j->p >= j->end || *j->p != ':') return -1; j->p++; }
            c = jval(j, depth + 1);
            if (c < 0) return -1;
            j->n[c].key = k; j->n[c].klen = kl;
            if (prev < 0) j->n[id].first = c; else j->n[prev].next = c;
            prev = c;
            ws(j);
            if (j->p < j->end && *j->p == ',') { j->p++; continue; }
            if (j->p < j->end && *j->p == (obj ? '}' : ']')) { j->p++; return id; }
            return -1;
        }
    }
    if (*j->p == '"') { id = jnew(j, J_STR); if (id < 0 || jstr(j, &j->n[id].s, &j->n[id].slen)) return -1; return id; }
    if (*j->p == '-' || (*j->p >= '0' && *j->p <= '9')) {
        char tmp[64]; int k = 0; id = jnew(j, J_NUM); if (id < 0) return -1;
        while (j->p < j->end && k < 63 && strchr("+-0123456789.eE", *j->p)) tmp[k++] = *j->p++;
        tmp[k] = 0; j->n[id].num = strtod(tmp, NULL); return id;
    }
    id = jnew(j, J_LIT); if (id < 0) return -1;
    j->n[id].s = j->p;
    while (j->p < j->end && *j->p >= 'a' && *j->p <= 'z') j->p++;
    j->n[id].slen = (int)(j->p - j->n[id].s);
    return j->n[id].slen ? id : -1;
}
static int jget(const JP *j, int obj, const char *key) {
    int c;
    if (obj < 0 || j->n[obj].type != J_OBJ) return -1;
    for (c = j->n[obj].first; c >= 0; c = j->n[c].next)
        if ((int)strlen(key) == j->n[c].klen && !memcmp(key, j->n[c].key, (size_t)j->n[c].klen)) return c;
    return -1;
}
static int jint(const JP *j, int id, long *out) {
    if (id < 0 || j->n[id].type != J_NUM) return -1;
    if (j->n[id].num != floor(j->n[id].num) || j->n[id].num < 0 || j->n[id].num > 2147483647.0) return -1;
    *out = (long)j->n[id].num; return 0;
}
static int jstreq(const JP *j, int id, const char *s) { return id >= 0 && j->n[id].type == J_STR && (int)strlen(s) == j->n[id].slen && !memcmp(s, j->n[id].s, (size_t)j->n[id].slen); }

/* ------------------------------------------------------------------ tensor decoding */
typedef struct { const uint8_t *payload; size_t plen; } PL;

static int section(const JP *j, int t, const char *name, const PL *pl, size_t need, const uint8_t **out) {
    int secs = jget(j, t, "sections"), s = jget(j, secs, name);
    long off, nb;
    if (s < 0 || jint(j, jget(j, s, "offset"), &off) || jint(j, jget(j, s, "nbytes"), &nb)) return GMTR_E_FORMAT;
    if ((size_t)nb != need || (size_t)off + (size_t)nb > pl->plen) return GMTR_E_FORMAT;
    *out = pl->payload + off;
    return GMTR_OK;
}
static int int_bits(const JP *j, int enc) {
    if (jstreq(j, enc, "int8_row")) return 8;
    if (jstreq(j, enc, "int4_row")) return 4;
    if (jstreq(j, enc, "int3_row")) return 3;
    if (jstreq(j, enc, "int2_row") || jstreq(j, enc, "ternary_row")) return 2;
    return 0;
}
static int decode(GmtrGru *m, const JP *j, int t, const PL *pl, GmtrMat *M) {
    int enc = jget(j, t, "encoding"), shp = jget(j, t, "shape"), bits;
    long r, c;
    const uint8_t *d, *sc;
    size_t n, i;
    if (shp < 0 || j->n[shp].type != J_ARR || jint(j, j->n[shp].first, &r) || j->n[shp].first < 0 ||
        jint(j, j->n[j->n[shp].first].next, &c)) return GMTR_E_FORMAT;
    if (r <= 0 || c <= 0 || r > 65536 || c > 65536) return GMTR_E_SHAPE;
    M->rows = (int)r; M->cols = (int)c; n = (size_t)r * (size_t)c;
    if (jstreq(j, enc, "binfactor")) {
        int ranks = jget(j, t, "ranks"), k = 0, rk;
        M->kind = 1;
        for (rk = ranks >= 0 ? j->n[ranks].first : -1; rk >= 0; rk = j->n[rk].next, k++) {
            long R; char nm[16]; int q;
            const uint8_t *hb, *lb, *gb;
            if (k >= GMTR_MAX_PATHS || jint(j, rk, &R) || R <= 0 || R > 1024 || R > (r < c ? r : c)) return GMTR_E_FORMAT;
            M->rank[k] = (int)R;
            sprintf(nm, "p%d.U", k); if (section(j, t, nm, pl, ((size_t)r * (size_t)R + 7) / 8, &M->U[k])) return GMTR_E_FORMAT;
            sprintf(nm, "p%d.V", k); if (section(j, t, nm, pl, ((size_t)c * (size_t)R + 7) / 8, &M->V[k])) return GMTR_E_FORMAT;
            sprintf(nm, "p%d.h", k); if (section(j, t, nm, pl, 2 * (size_t)r, &hb)) return GMTR_E_FORMAT;
            sprintf(nm, "p%d.l", k); if (section(j, t, nm, pl, 2 * (size_t)R, &lb)) return GMTR_E_FORMAT;
            sprintf(nm, "p%d.g", k); if (section(j, t, nm, pl, 2 * (size_t)c, &gb)) return GMTR_E_FORMAT;
            M->h[k] = arena_alloc(m, (size_t)r); M->l[k] = arena_alloc(m, (size_t)R); M->g[k] = arena_alloc(m, (size_t)c);
            if (!M->h[k] || !M->l[k] || !M->g[k]) return GMTR_E_NOMEM;
            for (q = 0; q < r; q++) M->h[k][q] = f16_to_f32(rd16(hb + 2 * q));
            for (q = 0; q < R; q++) M->l[k][q] = f16_to_f32(rd16(lb + 2 * q));
            for (q = 0; q < c; q++) M->g[k][q] = f16_to_f32(rd16(gb + 2 * q));
        }
        if (k == 0) return GMTR_E_FORMAT;
        M->npaths = k;
        return GMTR_OK;
    }
    M->kind = 0;
    M->dense = arena_alloc(m, n);
    if (!M->dense) return GMTR_E_NOMEM;
    if (jstreq(j, enc, "f32")) {
        if (section(j, t, "data", pl, 4 * n, &d)) return GMTR_E_FORMAT;
        for (i = 0; i < n; i++) { uint32_t u = rd32(d + 4 * i); memcpy(&M->dense[i], &u, 4); }
        return GMTR_OK;
    }
    if (jstreq(j, enc, "f16")) {
        if (section(j, t, "data", pl, 2 * n, &d)) return GMTR_E_FORMAT;
        for (i = 0; i < n; i++) M->dense[i] = f16_to_f32(rd16(d + 2 * i));
        return GMTR_OK;
    }
    if (jstreq(j, enc, "binary_row")) {
        if (section(j, t, "data", pl, (n + 7) / 8, &d) || section(j, t, "scale", pl, 2 * (size_t)r, &sc)) return GMTR_E_FORMAT;
        for (i = 0; i < n; i++) M->dense[i] = ((d[i >> 3] >> (7 - (i & 7))) & 1 ? 1.0f : -1.0f) * f16_to_f32(rd16(sc + 2 * (i / (size_t)c)));
        return GMTR_OK;
    }
    bits = int_bits(j, enc);
    if (!bits) return GMTR_E_UNSUPPORTED;
    if (section(j, t, "data", pl, bits == 8 ? n : (n * (size_t)bits + 7) / 8, &d) || section(j, t, "scale", pl, 2 * (size_t)r, &sc)) return GMTR_E_FORMAT;
    for (i = 0; i < n; i++) {
        int v;
        if (bits == 8) v = (int8_t)d[i];
        else {
            size_t bp = i * (size_t)bits; int b; v = 0;
            for (b = 0; b < bits; b++) v |= ((d[(bp + (size_t)b) >> 3] >> ((bp + (size_t)b) & 7)) & 1) << b;
            if (v & (1 << (bits - 1))) v -= 1 << bits;
        }
        M->dense[i] = (float)v * f16_to_f32(rd16(sc + 2 * (i / (size_t)c)));
    }
    return GMTR_OK;
}

static int find_tensor(const JP *j, int tensors, const char *name) {
    int t;
    for (t = j->n[tensors].first; t >= 0; t = j->n[t].next) if (jstreq(j, jget(j, t, "name"), name)) return t;
    return -1;
}

int gmtr_load_gru(GmtrGru *m, const uint8_t *data, size_t len) {
    uint8_t dig[32];
    uint32_t hlen;
    size_t p0, i;
    JP j;
    PL pl;
    int root, tensors, rc;
    GmtrMat tmp;
    const char *names[6] = {"w_ih", "w_hh", "head_w", "b_ih", "b_hh", "head_b"};
    memset(m, 0, sizeof *m);
    if (len < 44 || memcmp(data, "GMTR", 4)) return GMTR_E_FORMAT;
    if (rd16(data + 4) != 1 || rd16(data + 6) != 0) return GMTR_E_UNSUPPORTED;
    hlen = rd32(data + 8);
    if (hlen > (1u << 20) || 12 + (size_t)hlen > len - 32) return GMTR_E_FORMAT;
    gmtr_sha256(data, len - 32, dig);
    if (memcmp(dig, data + len - 32, 32)) return GMTR_E_CHECKSUM;
    p0 = (12 + (size_t)hlen + 7) / 8 * 8;
    if (p0 > len - 32) return GMTR_E_FORMAT;
    pl.payload = data + p0; pl.plen = len - 32 - p0;
    j.p = (const char *)data + 12; j.end = j.p + hlen; j.used = 0;
    j.n = (JNode *)malloc(sizeof(JNode) * J_MAX);
    if (!j.n) return GMTR_E_NOMEM;
    root = jval(&j, 0);
    tensors = jget(&j, root, "tensors");
    if (root < 0 || tensors < 0 || j.n[tensors].type != J_ARR) { free(j.n); return GMTR_E_FORMAT; }
    m->arena_cap = len * 40 + (1u << 16);  /* generous bound: decoded floats <= 32x packed bits */
    m->arena = malloc(m->arena_cap);
    if (!m->arena) { free(j.n); return GMTR_E_NOMEM; }
    for (i = 0; i < 6; i++) {
        int t = find_tensor(&j, tensors, names[i]);
        GmtrMat *dst = i == 0 ? &m->w_ih : i == 1 ? &m->w_hh : i == 2 ? &m->head_w : &tmp;
        if (t < 0) { rc = GMTR_E_FORMAT; goto fail; }
        memset(dst, 0, sizeof *dst);
        rc = decode(m, &j, t, &pl, dst);
        if (rc) goto fail;
        if (i >= 3) {
            if (dst->kind != 0) { rc = GMTR_E_FORMAT; goto fail; }
            if (i == 3) m->b_ih = tmp.dense; else if (i == 4) m->b_hh = tmp.dense; else m->head_b = tmp.dense;
            if (i < 5 && (size_t)tmp.rows * (size_t)tmp.cols != (size_t)m->w_ih.rows) { rc = GMTR_E_SHAPE; goto fail; }
            if (i == 5 && tmp.rows * tmp.cols != 4) { rc = GMTR_E_SHAPE; goto fail; }
        }
    }
    m->hidden = m->w_hh.cols; m->in_dim = m->w_ih.cols;
    if (m->hidden <= 0 || m->hidden > GMTR_MAX_HIDDEN || m->w_ih.rows != 3 * m->hidden || m->w_hh.rows != 3 * m->hidden ||
        m->head_w.rows != 4 || m->head_w.cols != m->hidden || m->head_w.kind != 0) { rc = GMTR_E_SHAPE; goto fail; }
    free(j.n);
    return GMTR_OK;
fail:
    free(j.n);
    gmtr_free(m);
    return rc;
}

void gmtr_free(GmtrGru *m) { free(m->arena); m->arena = NULL; }

size_t gmtr_scratch_floats(const GmtrGru *m) { return (size_t)(6 * m->hidden) + 2 * 1024; }

/* y[rows] = M x[cols]; tmp needs max rank floats */
static void matvec(const GmtrMat *M, const float *x, float *y, float *tmp) {
    int i, k, p;
    if (M->kind == 0) {
        for (i = 0; i < M->rows; i++) { const float *w = M->dense + (size_t)i * (size_t)M->cols; float s = 0; for (k = 0; k < M->cols; k++) s += w[k] * x[k]; y[i] = s; }
        return;
    }
    for (i = 0; i < M->rows; i++) y[i] = 0;
    for (p = 0; p < M->npaths; p++) {
        int R = M->rank[p];
        for (k = 0; k < R; k++) tmp[k] = 0;
        for (i = 0; i < M->cols; i++) {           /* t = V^T (g . x) from packed signs */
            float gx = M->g[p][i] * x[i];
            size_t base = (size_t)i * (size_t)R;
            for (k = 0; k < R; k++) { size_t b = base + (size_t)k; tmp[k] += ((M->V[p][b >> 3] >> (7 - (b & 7))) & 1) ? gx : -gx; }
        }
        for (k = 0; k < R; k++) tmp[k] *= M->l[p][k];
        for (i = 0; i < M->rows; i++) {           /* y += h . (U t) */
            float s = 0; size_t base = (size_t)i * (size_t)R;
            for (k = 0; k < R; k++) { size_t b = base + (size_t)k; s += ((M->U[p][b >> 3] >> (7 - (b & 7))) & 1) ? tmp[k] : -tmp[k]; }
            y[i] += M->h[p][i] * s;
        }
    }
}

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

int gmtr_gru_step(const GmtrGru *m, float *h, const float *obs, float *logits, float *scratch) {
    int H = m->hidden, i, best = 0;
    float *gi = scratch, *gh = scratch + 3 * H, *tmp = scratch + 6 * H;
    matvec(&m->w_ih, obs, gi, tmp);
    matvec(&m->w_hh, h, gh, tmp);
    for (i = 0; i < 3 * H; i++) { gi[i] += m->b_ih[i]; gh[i] += m->b_hh[i]; }
    for (i = 0; i < H; i++) {
        float r = sigm(gi[i] + gh[i]), z = sigm(gi[H + i] + gh[H + i]);
        float n = tanhf(gi[2 * H + i] + r * gh[2 * H + i]);
        h[i] = (1 - z) * n + z * h[i];
    }
    matvec(&m->head_w, h, logits, tmp);
    for (i = 0; i < 4; i++) { logits[i] += m->head_b[i]; if (logits[i] > logits[best]) best = i; }
    return best;
}
