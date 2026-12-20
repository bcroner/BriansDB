/* IGDC live mode: the per-stripe coding kernel, in plain C so the same code
 * runs in BriansDB (C++) and bare-metal on BriansRISCV (rv64im, no FPU, no
 * vector unit). Integer adds, shifts, compares and table lookups only: no
 * multiply, divide or floating point in the inner loop.
 *
 * A stripe is rows y0..y1-1 of one 8-bit plane of width w. Stripes are
 * independent: nothing is read from rows above y0, and every stripe starts
 * with fresh statistics, so stripes can be coded and decoded in parallel.
 *
 * Prediction, per 16x16 block (16 columns of the stripe):
 *   0  MED (median edge detector) from the left, upper and upper-left samples
 *   1  temporal (video, frames after the first): previous frame at the same
 *      position plus the change already seen at the left neighbour
 *      (at the start of a row: the upper neighbour), clamped to 0..255
 * The encoder picks the mode with the smaller sum of absolute errors; the
 * mode bits of all blocks open the stripe (none without a previous frame).
 *
 * Errors e = x - p (mod 256) are mapped to v = 0, 1, 2, ... for 0, -1, 1, ...
 * and written as adaptive Golomb-Rice codes: k from the running mean of v in
 * one of 16 contexts (8 classes of local gradient |a-c| + |b-c| x mode),
 * q = v >> k ones and a zero, then the low k bits; q >= 24 escapes to 24
 * ones and v in 8 bits. Statistics halve every 64 samples per context.
 *
 * Run mode (still areas, where almost every error is 0): when the previous
 * error in the row was 0 and the current context predicts k = 0, the number
 * R of consecutive zero errors from here (up to the end of the row, at most
 * 65535) is written instead, as an adaptive Golomb-Rice code (escape: 24
 * ones and R in 16 bits). If the run stopped at a non-zero error before the
 * end of the row, that error follows as v - 1 (it cannot be 0).
 */
#ifndef IGDC_LIVE_KERNEL_H
#define IGDC_LIVE_KERNEL_H
#include <stddef.h>
#include <stdint.h>

#define LIVE_BLOCK 16
#define LIVE_ESC 24
#define LIVE_RMAX 65535u

static const uint8_t live_gclass[16] = {0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4};

static inline int live_ctx_class(int g) {
    if (g < 16) return live_gclass[g];
    if (g < 32) return 5;
    if (g < 64) return 6;
    return 7;
}

static inline int live_abs(int x) { return x < 0 ? -x : x; }

static inline int live_med(int a, int b, int c) {
    int mx = a > b ? a : b, mn = a < b ? a : b;
    if (c >= mx) return mn;
    if (c <= mn) return mx;
    return a + b - c;
}

typedef struct { uint64_t acc; int n; uint8_t* p; } live_bw;
static inline void live_put(live_bw* w, uint32_t v, int bits) {
    w->acc = (w->acc << bits) | v;
    w->n += bits;
    while (w->n >= 8) { w->n -= 8; *w->p++ = (uint8_t)(w->acc >> w->n); }
}
static inline void live_flush(live_bw* w) { if (w->n > 0) { *w->p++ = (uint8_t)(w->acc << (8 - w->n)); w->n = 0; } }

typedef struct { uint64_t acc; int n; const uint8_t* p; const uint8_t* end; } live_br;
static inline uint32_t live_get(live_br* r, int bits) {
    while (r->n < bits) { r->acc = (r->acc << 8) | (r->p < r->end ? *r->p++ : 0); r->n += 8; }
    r->n -= bits;
    return (uint32_t)(r->acc >> r->n) & ((1u << bits) - 1u);
}

typedef struct { uint32_t A[17], N[17]; } live_stats;   /* 16 contexts + the run-length context */
static inline void live_stats_init(live_stats* s) { for (int i = 0; i < 17; ++i) { s->A[i] = 4; s->N[i] = 1; } }
static inline int live_k(const live_stats* s, int ctx) {
    int k = 0;
    while ((s->N[ctx] << k) < s->A[ctx] && k < 7) ++k;
    return k;
}
static inline int live_krun(const live_stats* s) {
    int k = 0;
    while ((s->N[16] << k) < s->A[16] && k < 15) ++k;
    return k;
}
static inline void live_put_code(live_bw* bw, uint32_t v, int k, int escbits) {
    const uint32_t q = v >> k;
    if (q < LIVE_ESC) {
        live_put(bw, (1u << (q + 1)) - 2u, (int)q + 1);
        if (k) live_put(bw, v & ((1u << k) - 1u), k);
    } else {
        live_put(bw, (1u << LIVE_ESC) - 1u, LIVE_ESC);
        live_put(bw, v, escbits);
    }
}
static inline uint32_t live_get_code(live_br* br, int k, int escbits) {
    uint32_t q = 0;
    while (q < LIVE_ESC && live_get(br, 1)) ++q;
    if (q < LIVE_ESC) return (q << k) | (k ? live_get(br, k) : 0u);
    return live_get(br, escbits);
}
static inline void live_stats_update(live_stats* s, int ctx, uint32_t v) {
    s->A[ctx] += v;
    if (++s->N[ctx] == 64) { s->A[ctx] >>= 1; s->N[ctx] >>= 1; }
}

/* neighbours of (x, y) inside the stripe; missing ones are substituted */
#define LIVE_NEIGHBOURS(P, X, Y, I)                                         \
    int a, b, c;                                                            \
    if ((Y) > y0) {                                                         \
        b = (P)[(I) - w];                                                   \
        if ((X) > 0) { a = (P)[(I) - 1]; c = (P)[(I) - 1 - w]; }            \
        else { a = b; c = b; }                                              \
    } else if ((X) > 0) { a = (P)[(I) - 1]; b = a; c = a; }                 \
    else { a = 128; b = 128; c = 128; }

static inline int live_predict(const uint8_t* cur, const uint8_t* prev, uint32_t w, uint32_t y0, uint32_t x,
                               uint32_t y, size_t i, int mode, int* ctx) {
    LIVE_NEIGHBOURS(cur, x, y, i)
    *ctx = live_ctx_class(live_abs(a - c) + live_abs(b - c)) + (mode << 3);
    if (mode == 0) return live_med(a, b, c);
    int d;
    if (x > 0) d = a - prev[i - 1];
    else if (y > y0) d = b - prev[i - w];
    else d = 0;
    int p = prev[i] + d;
    return p < 0 ? 0 : p > 255 ? 255 : p;
}

/* Encodes rows y0..y1-1 of cur (prev: previous frame or NULL). out needs
 * room for 4 bytes per sample + w/16 + 16 bytes. Returns the bytes written. */
static inline size_t live_encode_stripe(const uint8_t* cur, const uint8_t* prev, uint32_t w, uint32_t y0, uint32_t y1,
                                        uint8_t* out, uint8_t* modes /* w/16 + 1 scratch */) {
    live_bw bw = {0, 0, out};
    const uint32_t nb = (w + LIVE_BLOCK - 1) / LIVE_BLOCK;
    if (prev) {
        for (uint32_t bx = 0; bx < nb; ++bx) {
            uint32_t s0 = 0, s1 = 0;
            const uint32_t x1 = (bx + 1) * LIVE_BLOCK < w ? (bx + 1) * LIVE_BLOCK : w;
            for (uint32_t y = y0; y < y1; ++y)
                for (uint32_t x = bx * LIVE_BLOCK; x < x1; ++x) {
                    const size_t i = (size_t)y * w + x;
                    int cx;
                    s0 += (uint32_t)live_abs((int8_t)(cur[i] - live_predict(cur, prev, w, y0, x, y, i, 0, &cx)));
                    s1 += (uint32_t)live_abs((int8_t)(cur[i] - live_predict(cur, prev, w, y0, x, y, i, 1, &cx)));
                }
            modes[bx] = s1 < s0;
            live_put(&bw, modes[bx], 1);
        }
    } else {
        for (uint32_t bx = 0; bx < nb; ++bx) modes[bx] = 0;
    }
    live_stats st;
    live_stats_init(&st);
    for (uint32_t y = y0; y < y1; ++y) {
        size_t i = (size_t)y * w;
        uint32_t last = 1;
        for (uint32_t x = 0; x < w; ++x, ++i) {
            int ctx;
            int p = live_predict(cur, prev, w, y0, x, y, i, modes[x >> 4], &ctx);
            int e = (int8_t)(uint8_t)(cur[i] - p);
            uint32_t v = (uint32_t)((e << 1) ^ (e >> 7)) & 255u;
            uint32_t sub1 = 0;
            if (last == 0 && live_k(&st, ctx) == 0) {
                uint32_t r = 0;
                int end_of_row = 0;
                for (;;) {
                    if (v != 0) break;                     /* stopped at a non-zero error */
                    ++r;
                    if (x + 1 >= w) { end_of_row = 1; break; }
                    ++x; ++i;
                    p = live_predict(cur, prev, w, y0, x, y, i, modes[x >> 4], &ctx);
                    e = (int8_t)(uint8_t)(cur[i] - p);
                    v = (uint32_t)((e << 1) ^ (e >> 7)) & 255u;
                    if (r == LIVE_RMAX) break;            /* cap: the sample at x is not in the run */
                }
                live_put_code(&bw, r, live_krun(&st), 16);
                st.A[16] += r; if (++st.N[16] == 64) { st.A[16] >>= 1; st.N[16] >>= 1; }
                if (end_of_row) { last = 0; continue; }
                sub1 = r < LIVE_RMAX ? 1u : 0u;
            }
            live_put_code(&bw, v - sub1, live_k(&st, ctx), 8);
            live_stats_update(&st, ctx, v);
            last = v;
        }
    }
    live_flush(&bw);
    return (size_t)(bw.p - out);
}

/* Decodes one stripe into rows y0..y1-1 of cur. */
static inline void live_decode_stripe(const uint8_t* in, size_t len, uint8_t* cur, const uint8_t* prev, uint32_t w,
                                      uint32_t y0, uint32_t y1, uint8_t* modes) {
    live_br br = {0, 0, in, in + len};
    const uint32_t nb = (w + LIVE_BLOCK - 1) / LIVE_BLOCK;
    for (uint32_t bx = 0; bx < nb; ++bx) modes[bx] = prev ? (uint8_t)live_get(&br, 1) : 0;
    live_stats st;
    live_stats_init(&st);
    for (uint32_t y = y0; y < y1; ++y) {
        size_t i = (size_t)y * w;
        uint32_t last = 1;
        for (uint32_t x = 0; x < w; ++x, ++i) {
            int ctx;
            int p = live_predict(cur, prev, w, y0, x, y, i, modes[x >> 4], &ctx);
            uint32_t sub1 = 0;
            if (last == 0 && live_k(&st, ctx) == 0) {
                const uint32_t r = live_get_code(&br, live_krun(&st), 16);
                st.A[16] += r; if (++st.N[16] == 64) { st.A[16] >>= 1; st.N[16] >>= 1; }
                uint32_t j = 0;
                int end_of_row = 0;
                for (;;) {
                    if (j == r) break;
                    cur[i] = (uint8_t)p;                   /* zero error */
                    ++j;
                    if (x + 1 >= w) { end_of_row = 1; break; }
                    ++x; ++i;
                    p = live_predict(cur, prev, w, y0, x, y, i, modes[x >> 4], &ctx);
                    if (j == LIVE_RMAX) break;
                }
                if (end_of_row) { last = 0; continue; }
                sub1 = r < LIVE_RMAX ? 1u : 0u;
            }
            const uint32_t v = live_get_code(&br, live_k(&st, ctx), 8) + sub1;
            const int e = (int)(v >> 1) ^ -(int)(v & 1u);
            cur[i] = (uint8_t)(p + e);
            live_stats_update(&st, ctx, v);
            last = v;
        }
    }
}

#endif
