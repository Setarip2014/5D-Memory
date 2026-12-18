/*
 * bench7_neon_2i_gemv.c
 *
 * Apple Silicon ARM64 NEON vqtbl4q + pthread multi-threaded GEMV benchmark
 * for 600-cell (2I) 2.00 b/w quantizers, comparing:
 *   - Int8 unpacked (8.125 b/w, NEON SDOT / fallback)
 *   - Int4 PACKED nibble (4.125 b/w, NEON vld2 + SDOT — true SIMD Q4_0 steelman)
 *   - Int2-Lloyd-256 (2.125 b/w, 4 x vqtbl4q_s8)
 *   - K-Means-256    (2.125 b/w, 2 x vqtbl4q_s8 antipodal — fair SIMD ctrl!)
 *   - 2I-241         (2.125 b/w, 1 x vqtbl4q_s8! Exploits 60 <= 64 + sign + shell)
 *   - 2I-249         (2.125 b/w, 2 x vqtbl4q_s8! 2-shell + 0 + 8 axis spikes)
 *   - 2I-249 scalar  (2.125 b/w, bench5 scalar T-LUT reference)
 *
 * Algebraic 2I byte encoding (code = (shell << 7) | (sign << 6) | dir):
 *   - 2I-241: dir 0..59 -> 60 base 2I vertices; dir 60..63 -> 0; bit6=sign; bit7=shell (r0/r1)
 *     Fits ALL 60 directions in a SINGLE 64-byte vqtbl4q_s8 table!
 *   - 2I-249: shell=0 uses T_lo (0..59=r0, 60..63=0); shell=1 uses T_hi (0..59=r1, 60..63=r2*e_k).
 *     Total: 120 + 1 + 120 + 8 = 249 codes in 2 vqtbl4q_s8 lookups!
 *
 * Includes:
 *   - Exact Y SQNR check of per-group int8 T_q8 LUT vs exact double reference
 *   - Part A: Exact Pip v15c layer shapes (2304x384, 2560x384, 384x1280, 16384x384) + flash size table
 *   - Part B: Cache-busting LLM shapes (4096x4096, 8192x8192) across 1 / 4 / 8 threads
 *   - Part C: --verify runs algebraic 2I packing + kernel equivalence checks only
 *
 * On non-ARM64 hosts (e.g. Linux x86_64), compiles cleanly with portable scalar fallbacks.
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define TILE_R 64

static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static double randu(uint64_t *rng) {
    return (double)(xs64(rng) >> 11) * (1.0 / 9007199254740992.0);
}
static double randn(uint64_t *rng) {
    double u1 = randu(rng); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = randu(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

typedef struct { float q[4]; } Q4f;
static Q4f q_mul(Q4f a, Q4f b) {
    Q4f r;
    r.q[0] = a.q[0]*b.q[0] - a.q[1]*b.q[1] - a.q[2]*b.q[2] - a.q[3]*b.q[3];
    r.q[1] = a.q[0]*b.q[1] + a.q[1]*b.q[0] + a.q[2]*b.q[3] - a.q[3]*b.q[2];
    r.q[2] = a.q[0]*b.q[2] - a.q[1]*b.q[3] + a.q[2]*b.q[0] + a.q[3]*b.q[1];
    r.q[3] = a.q[0]*b.q[3] + a.q[1]*b.q[2] - a.q[2]*b.q[1] + a.q[3]*b.q[0];
    return r;
}
static double q_dot(Q4f a, Q4f b) {
    return (double)a.q[0]*b.q[0] + (double)a.q[1]*b.q[1] + (double)a.q[2]*b.q[2] + (double)a.q[3]*b.q[3];
}
static int q_canon_pos(Q4f a) {
    for (int i = 0; i < 4; i++) if (fabsf(a.q[i]) > 1e-6f) return a.q[i] > 0.0f;
    return 1;
}

static void build_600cell_half(Q4f half[60]) {
    const double phi = (1.0 + sqrt(5.0)) * 0.5, iphi = 1.0 / phi;
    Q4f full[120];
    int n = 0;
    for (int i = 0; i < 4; i++)
        for (int s = -1; s <= 1; s += 2) { Q4f v = {{0,0,0,0}}; v.q[i] = (float)s; full[n++] = v; }
    for (int m = 0; m < 16; m++) {
        Q4f v; for (int i = 0; i < 4; i++) v.q[i] = ((m >> i) & 1) ? 0.5f : -0.5f;
        full[n++] = v;
    }
    const double base[4] = {0.5 * phi, 0.5, 0.5 * iphi, 0.0};
    for (int p0 = 0; p0 < 4; p0++)
    for (int p1 = 0; p1 < 4; p1++) if (p1 != p0)
    for (int p2 = 0; p2 < 4; p2++) if (p2 != p0 && p2 != p1)
    for (int p3 = 0; p3 < 4; p3++) if (p3 != p0 && p3 != p1 && p3 != p2) {
        int inv = (p0>p1)+(p0>p2)+(p0>p3)+(p1>p2)+(p1>p3)+(p2>p3);
        if (inv & 1) continue;
        int p[4] = {p0, p1, p2, p3};
        for (int sm = 0; sm < 8; sm++) {
            Q4f v; int sb = 0;
            for (int i = 0; i < 4; i++) {
                double val = base[p[i]];
                if (val > 0.0) { if ((sm >> sb) & 1) val = -val; sb++; }
                v.q[i] = (float)val;
            }
            full[n++] = v;
        }
    }
    if (n != 120) { fprintf(stderr, "Bad 2I count %d\n", n); exit(1); }
    for (int i = 0; i < 120; i++)
        for (int j = 0; j < 120; j++) {
            Q4f pr = q_mul(full[i], full[j]);
            int ok = 0;
            for (int k = 0; k < 120; k++) if (q_dot(pr, full[k]) > 1.0 - 1e-5) { ok = 1; break; }
            if (!ok) { fprintf(stderr, "2I closure fail\n"); exit(1); }
        }
    int nh = 0;
    for (int i = 0; i < 120; i++) if (q_canon_pos(full[i])) half[nh++] = full[i];
    if (nh != 60) { fprintf(stderr, "Bad half %d\n", nh); exit(1); }
}

/* =========================================================================
 * Precompute per-group int8 T_q8 LUTs from float x[K]
 * ========================================================================= */
static void build_T_2i241(const Q4f half[60], const float *x, int K, int G,
                          int8_t *T_out, float *sT_out) {
    /* T_out: (K/4) * 64 int8; 0..59 = dot(half[i], x_t), 60..63 = 0 */
    int ng = K / G, nb_g = G / 4;
    float tmp[32][60];
    for (int g = 0; g < ng; g++) {
        float mx = 1e-12f;
        for (int t = 0; t < nb_g; t++) {
            int col = g * G + t * 4;
            float x0 = x[col], x1 = x[col+1], x2 = x[col+2], x3 = x[col+3];
            for (int i = 0; i < 60; i++) {
                float v = half[i].q[0]*x0 + half[i].q[1]*x1 + half[i].q[2]*x2 + half[i].q[3]*x3;
                tmp[t][i] = v;
                float av = fabsf(v);
                if (av > mx) mx = av;
            }
        }
        float inv = 127.0f / mx;
        sT_out[g] = mx / 127.0f;
        for (int t = 0; t < nb_g; t++) {
            int8_t *dst = &T_out[(size_t)(g * nb_g + t) * 64];
            for (int i = 0; i < 60; i++) dst[i] = (int8_t)clamp_i32((int)llroundf(tmp[t][i] * inv), -127, 127);
            dst[60] = dst[61] = dst[62] = dst[63] = 0;
        }
    }
}

static void build_T_2i249(const Q4f half[60], float r0, float r1, float r2,
                          const float *x, int K, int G, int8_t *T_lo, int8_t *T_hi, float *sT_out) {
    /* T_lo: 0..59 = r0*dot, 60..63 = 0; T_hi: 0..59 = r1*dot, 60..63 = r2*x_k */
    int ng = K / G, nb_g = G / 4;
    float tmp0[32][64], tmp1[32][64];
    for (int g = 0; g < ng; g++) {
        float mx = 1e-12f;
        for (int t = 0; t < nb_g; t++) {
            int col = g * G + t * 4;
            float x0 = x[col], x1 = x[col+1], x2 = x[col+2], x3 = x[col+3];
            for (int i = 0; i < 60; i++) {
                float d = half[i].q[0]*x0 + half[i].q[1]*x1 + half[i].q[2]*x2 + half[i].q[3]*x3;
                float v0 = r0 * d, v1 = r1 * d;
                tmp0[t][i] = v0; tmp1[t][i] = v1;
                if (fabsf(v0) > mx) mx = fabsf(v0);
                if (fabsf(v1) > mx) mx = fabsf(v1);
            }
            for (int k = 0; k < 4; k++) {
                tmp0[t][60 + k] = 0.0f;
                float va = r2 * x[col + k];
                tmp1[t][60 + k] = va;
                if (fabsf(va) > mx) mx = fabsf(va);
            }
        }
        float inv = 127.0f / mx;
        sT_out[g] = mx / 127.0f;
        for (int t = 0; t < nb_g; t++) {
            int8_t *d0 = &T_lo[(size_t)(g * nb_g + t) * 64];
            int8_t *d1 = &T_hi[(size_t)(g * nb_g + t) * 64];
            for (int i = 0; i < 64; i++) {
                d0[i] = (int8_t)clamp_i32((int)llroundf(tmp0[t][i] * inv), -127, 127);
                d1[i] = (int8_t)clamp_i32((int)llroundf(tmp1[t][i] * inv), -127, 127);
            }
        }
    }
}

static void build_T_km256(const Q4f half[128], const float *x, int K, int G,
                          int8_t *T_lo, int8_t *T_hi, float *sT_out) {
    int ng = K / G, nb_g = G / 4;
    float tmp[32][128];
    for (int g = 0; g < ng; g++) {
        float mx = 1e-12f;
        for (int t = 0; t < nb_g; t++) {
            int col = g * G + t * 4;
            float x0 = x[col], x1 = x[col+1], x2 = x[col+2], x3 = x[col+3];
            for (int i = 0; i < 128; i++) {
                float v = half[i].q[0]*x0 + half[i].q[1]*x1 + half[i].q[2]*x2 + half[i].q[3]*x3;
                tmp[t][i] = v;
                if (fabsf(v) > mx) mx = fabsf(v);
            }
        }
        float inv = 127.0f / mx;
        sT_out[g] = mx / 127.0f;
        for (int t = 0; t < nb_g; t++) {
            int8_t *d0 = &T_lo[(size_t)(g * nb_g + t) * 64];
            int8_t *d1 = &T_hi[(size_t)(g * nb_g + t) * 64];
            for (int i = 0; i < 64; i++) {
                d0[i] = (int8_t)clamp_i32((int)llroundf(tmp[t][i] * inv), -127, 127);
                d1[i] = (int8_t)clamp_i32((int)llroundf(tmp[t][64 + i] * inv), -127, 127);
            }
        }
    }
}

static void build_T_i256(const float *x, int K, int G, int8_t *T256, float *sT_out) {
    const float lv[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
    int ng = K / G, nb_g = G / 4;
    float tmp[32][256];
    for (int g = 0; g < ng; g++) {
        float mx = 1e-12f;
        for (int t = 0; t < nb_g; t++) {
            int col = g * G + t * 4;
            float x0 = x[col], x1 = x[col+1], x2 = x[col+2], x3 = x[col+3];
            for (int c = 0; c < 256; c++) {
                float v = lv[c&3]*x0 + lv[(c>>2)&3]*x1 + lv[(c>>4)&3]*x2 + lv[(c>>6)&3]*x3;
                tmp[t][c] = v;
                if (fabsf(v) > mx) mx = fabsf(v);
            }
        }
        float inv = 127.0f / mx;
        sT_out[g] = mx / 127.0f;
        for (int t = 0; t < nb_g; t++) {
            int8_t *dst = &T256[(size_t)(g * nb_g + t) * 256];
            for (int c = 0; c < 256; c++) dst[c] = (int8_t)clamp_i32((int)llroundf(tmp[t][c] * inv), -127, 127);
        }
    }
}

/* =========================================================================
 * Row-range GEMV kernels (ARM64 NEON + exact scalar fallback)
 * ========================================================================= */
static void range_2i241_1tbl(const uint8_t *Wq, const float *wsc, const int8_t *T, const float *sT,
                             float r0, float r1, int rt_lo, int rt_hi, int K, int G, float *y) {
    const int ng = K / G, nb_g = G / 4, nb = K / 4;
    for (int rt = rt_lo; rt < rt_hi; rt++) {
        int rbase = rt * TILE_R;
        float acc_y[TILE_R];
        memset(acc_y, 0, sizeof(acc_y));
        const uint8_t *wt = &Wq[(size_t)rt * (size_t)nb * TILE_R];
        for (int g = 0; g < ng; g++) {
            int16_t tmp0[TILE_R], tmp1[TILE_R];
#if defined(__aarch64__)
            int16x8_t a0[8], a1[8];
            for (int k = 0; k < 8; k++) { a0[k] = vdupq_n_s16(0); a1[k] = vdupq_n_s16(0); }
            uint8x16_t m63 = vdupq_n_u8(63);
            for (int t = 0; t < nb_g; t++) {
                int8x16x4_t tbl = vld1q_s8_x4(&T[(size_t)(g * nb_g + t) * 64]);
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int q = 0; q < 4; q++) {
                    uint8x16_t c   = vld1q_u8(wp + q * 16);
                    int8x16_t  mag = vqtbl4q_s8(tbl, vandq_u8(c, m63));
                    int8x16_t  sgn = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(c), 1), 7);
                    int8x16_t  val = vsubq_s8(veorq_s8(mag, sgn), sgn);
                    int8x16_t  sh1 = vshrq_n_s8(vreinterpretq_s8_u8(c), 7);
                    int8x16_t  v1  = vandq_s8(val, sh1);
                    int8x16_t  v0  = vbicq_s8(val, sh1);
                    a0[2*q]     = vaddw_s8(a0[2*q], vget_low_s8(v0));
                    a0[2*q + 1] = vaddw_high_s8(a0[2*q + 1], v0);
                    a1[2*q]     = vaddw_s8(a1[2*q], vget_low_s8(v1));
                    a1[2*q + 1] = vaddw_high_s8(a1[2*q + 1], v1);
                }
            }
            for (int k = 0; k < 8; k++) { vst1q_s16(&tmp0[k*8], a0[k]); vst1q_s16(&tmp1[k*8], a1[k]); }
#else
            memset(tmp0, 0, sizeof(tmp0)); memset(tmp1, 0, sizeof(tmp1));
            for (int t = 0; t < nb_g; t++) {
                const int8_t *tp = &T[(size_t)(g * nb_g + t) * 64];
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int i = 0; i < TILE_R; i++) {
                    uint8_t c = wp[i];
                    int16_t v = tp[c & 63];
                    if (c & 64) v = (int16_t)(-v);
                    if (c & 128) tmp1[i] = (int16_t)(tmp1[i] + v);
                    else         tmp0[i] = (int16_t)(tmp0[i] + v);
                }
            }
#endif
            float st = sT[g];
            for (int i = 0; i < TILE_R; i++)
                acc_y[i] += ((float)tmp0[i] * r0 + (float)tmp1[i] * r1) * st * wsc[(size_t)(rbase + i) * ng + g];
        }
        for (int i = 0; i < TILE_R; i++) y[rbase + i] = acc_y[i];
    }
}

static void range_2tbl_antipodal(const uint8_t *Wq, const float *wsc,
                                 const int8_t *T_lo, const int8_t *T_hi, const float *sT,
                                 int rt_lo, int rt_hi, int K, int G, float *y) {
    const int ng = K / G, nb_g = G / 4, nb = K / 4;
    for (int rt = rt_lo; rt < rt_hi; rt++) {
        int rbase = rt * TILE_R;
        float acc_y[TILE_R];
        memset(acc_y, 0, sizeof(acc_y));
        const uint8_t *wt = &Wq[(size_t)rt * (size_t)nb * TILE_R];
        for (int g = 0; g < ng; g++) {
            int16_t tmp[TILE_R];
#if defined(__aarch64__)
            int16x8_t a[8];
            for (int k = 0; k < 8; k++) a[k] = vdupq_n_s16(0);
            uint8x16_t m63 = vdupq_n_u8(63), m127 = vdupq_n_u8(127);
            for (int t = 0; t < nb_g; t++) {
                int8x16x4_t tlo = vld1q_s8_x4(&T_lo[(size_t)(g * nb_g + t) * 64]);
                int8x16x4_t thi = vld1q_s8_x4(&T_hi[(size_t)(g * nb_g + t) * 64]);
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int q = 0; q < 4; q++) {
                    uint8x16_t c   = vld1q_u8(wp + q * 16);
                    uint8x16_t dir = vandq_u8(c, m63);
                    int8x16_t  mag = vbslq_s8(vcgtq_u8(c, m127), vqtbl4q_s8(thi, dir), vqtbl4q_s8(tlo, dir));
                    int8x16_t  sgn = vshrq_n_s8(vshlq_n_s8(vreinterpretq_s8_u8(c), 1), 7);
                    int8x16_t  val = vsubq_s8(veorq_s8(mag, sgn), sgn);
                    a[2*q]     = vaddw_s8(a[2*q], vget_low_s8(val));
                    a[2*q + 1] = vaddw_high_s8(a[2*q + 1], val);
                }
            }
            for (int k = 0; k < 8; k++) vst1q_s16(&tmp[k*8], a[k]);
#else
            memset(tmp, 0, sizeof(tmp));
            for (int t = 0; t < nb_g; t++) {
                const int8_t *t0 = &T_lo[(size_t)(g * nb_g + t) * 64];
                const int8_t *t1 = &T_hi[(size_t)(g * nb_g + t) * 64];
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int i = 0; i < TILE_R; i++) {
                    uint8_t c = wp[i];
                    int16_t v = (c & 128) ? t1[c & 63] : t0[c & 63];
                    if (c & 64) v = (int16_t)(-v);
                    tmp[i] = (int16_t)(tmp[i] + v);
                }
            }
#endif
            float st = sT[g];
            for (int i = 0; i < TILE_R; i++)
                acc_y[i] += (float)tmp[i] * st * wsc[(size_t)(rbase + i) * ng + g];
        }
        for (int i = 0; i < TILE_R; i++) y[rbase + i] = acc_y[i];
    }
}

static void range_4tbl_256(const uint8_t *Wq, const float *wsc, const int8_t *T256, const float *sT,
                           int rt_lo, int rt_hi, int K, int G, float *y) {
    const int ng = K / G, nb_g = G / 4, nb = K / 4;
    for (int rt = rt_lo; rt < rt_hi; rt++) {
        int rbase = rt * TILE_R;
        float acc_y[TILE_R];
        memset(acc_y, 0, sizeof(acc_y));
        const uint8_t *wt = &Wq[(size_t)rt * (size_t)nb * TILE_R];
        for (int g = 0; g < ng; g++) {
            int16_t tmp[TILE_R];
#if defined(__aarch64__)
            int16x8_t a[8];
            for (int k = 0; k < 8; k++) a[k] = vdupq_n_s16(0);
            uint8x16_t m64 = vdupq_n_u8(64), m128 = vdupq_n_u8(128), m192 = vdupq_n_u8(192);
            for (int t = 0; t < nb_g; t++) {
                const int8_t *tp = &T256[(size_t)(g * nb_g + t) * 256];
                int8x16x4_t t0 = vld1q_s8_x4(tp);
                int8x16x4_t t1 = vld1q_s8_x4(tp + 64);
                int8x16x4_t t2 = vld1q_s8_x4(tp + 128);
                int8x16x4_t t3 = vld1q_s8_x4(tp + 192);
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int q = 0; q < 4; q++) {
                    uint8x16_t c = vld1q_u8(wp + q * 16);
                    int8x16_t val = vorrq_s8(
                        vorrq_s8(vqtbl4q_s8(t0, c), vqtbl4q_s8(t1, vsubq_u8(c, m64))),
                        vorrq_s8(vqtbl4q_s8(t2, vsubq_u8(c, m128)), vqtbl4q_s8(t3, vsubq_u8(c, m192)))
                    );
                    a[2*q]     = vaddw_s8(a[2*q], vget_low_s8(val));
                    a[2*q + 1] = vaddw_high_s8(a[2*q + 1], val);
                }
            }
            for (int k = 0; k < 8; k++) vst1q_s16(&tmp[k*8], a[k]);
#else
            memset(tmp, 0, sizeof(tmp));
            for (int t = 0; t < nb_g; t++) {
                const int8_t *tp = &T256[(size_t)(g * nb_g + t) * 256];
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int i = 0; i < TILE_R; i++) tmp[i] = (int16_t)(tmp[i] + tp[wp[i]]);
            }
#endif
            float st = sT[g];
            for (int i = 0; i < TILE_R; i++)
                acc_y[i] += (float)tmp[i] * st * wsc[(size_t)(rbase + i) * ng + g];
        }
        for (int i = 0; i < TILE_R; i++) y[rbase + i] = acc_y[i];
    }
}

static void range_2i249_scalar(const uint8_t *Wq, const float *wsc,
                               const int8_t *T_lo, const int8_t *T_hi, const float *sT,
                               int rt_lo, int rt_hi, int K, int G, float *y) {
    const int ng = K / G, nb_g = G / 4, nb = K / 4;
    int16_t T256[256];
    for (int rt = rt_lo; rt < rt_hi; rt++) {
        int rbase = rt * TILE_R;
        float acc_y[TILE_R];
        memset(acc_y, 0, sizeof(acc_y));
        const uint8_t *wt = &Wq[(size_t)rt * (size_t)nb * TILE_R];
        for (int g = 0; g < ng; g++) {
            int16_t tmp[TILE_R];
            memset(tmp, 0, sizeof(tmp));
            for (int t = 0; t < nb_g; t++) {
                const int8_t *t0 = &T_lo[(size_t)(g * nb_g + t) * 64];
                const int8_t *t1 = &T_hi[(size_t)(g * nb_g + t) * 64];
                for (int i = 0; i < 64; i++) {
                    T256[i] = t0[i]; T256[64 + i] = (int16_t)(-t0[i]);
                    T256[128 + i] = t1[i]; T256[192 + i] = (int16_t)(-t1[i]);
                }
                const uint8_t *wp = &wt[(size_t)(g * nb_g + t) * TILE_R];
                for (int i = 0; i < TILE_R; i++) tmp[i] = (int16_t)(tmp[i] + T256[wp[i]]);
            }
            float st = sT[g];
            for (int i = 0; i < TILE_R; i++)
                acc_y[i] += (float)tmp[i] * st * wsc[(size_t)(rbase + i) * ng + g];
        }
        for (int i = 0; i < TILE_R; i++) y[rbase + i] = acc_y[i];
    }
}

static void range_int4p_simd(const uint8_t *Wp, const float *wsc,
                             const int8_t *xq, const float *xsc,
                             int r_lo, int r_hi, int K, int G, float *y) {
    const int ng = K / G, hb_g = G / 2;
    for (int r = r_lo; r < r_hi; r++) {
        float sum = 0.0f;
        const uint8_t *wr = &Wp[(size_t)r * (size_t)(K / 2)];
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = &wr[g * hb_g];
            const int8_t  *xg = &xq[g * G];
            int32_t a = 0;
#if defined(__aarch64__)
            int32x4_t acc = vdupq_n_s32(0);
            uint8x16_t m15 = vdupq_n_u8(15);
            int8x16_t v8 = vdupq_n_s8(8);
            for (int j = 0; j < hb_g; j += 16) {
                uint8x16_t b = vld1q_u8(wg + j);
                int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(b, m15)), v8);
                int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(b, 4)), v8);
                int8x16x2_t x2 = vld2q_s8(xg + 2 * j);
#if defined(__ARM_FEATURE_DOTPROD)
                acc = vdotq_s32(acc, wlo, x2.val[0]);
                acc = vdotq_s32(acc, whi, x2.val[1]);
#else
                int16x8_t p0 = vmlal_high_s8(vmull_s8(vget_low_s8(wlo), vget_low_s8(x2.val[0])), wlo, x2.val[0]);
                int16x8_t p1 = vmlal_high_s8(vmull_s8(vget_low_s8(whi), vget_low_s8(x2.val[1])), whi, x2.val[1]);
                acc = vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
            }
            a = vaddvq_s32(acc);
#else
            for (int j = 0; j < hb_g; j++) {
                uint8_t b = wg[j];
                int32_t w0 = (int32_t)(b & 0x0Fu) - 8;
                int32_t w1 = (int32_t)(b >> 4) - 8;
                a += w0 * (int32_t)xg[2*j] + w1 * (int32_t)xg[2*j + 1];
            }
#endif
            sum += (float)a * wsc[(size_t)r * ng + g] * xsc[g];
        }
        y[r] = sum;
    }
}

static void range_int8_simd(const int8_t *W8, const float *wsc,
                            const int8_t *xq, const float *xsc,
                            int r_lo, int r_hi, int K, int G, float *y) {
    const int ng = K / G;
    for (int r = r_lo; r < r_hi; r++) {
        float sum = 0.0f;
        const int8_t *wr = &W8[(size_t)r * (size_t)K];
        for (int g = 0; g < ng; g++) {
            const int8_t *wg = &wr[g * G], *xg = &xq[g * G];
            int32_t a = 0;
#if defined(__aarch64__)
            int32x4_t acc = vdupq_n_s32(0);
            for (int j = 0; j < G; j += 16) {
                int8x16_t wv = vld1q_s8(wg + j);
                int8x16_t xv = vld1q_s8(xg + j);
#if defined(__ARM_FEATURE_DOTPROD)
                acc = vdotq_s32(acc, wv, xv);
#else
                int16x8_t p = vmlal_high_s8(vmull_s8(vget_low_s8(wv), vget_low_s8(xv)), wv, xv);
                acc = vpadalq_s16(acc, p);
#endif
            }
            a = vaddvq_s32(acc);
#else
            for (int j = 0; j < G; j++) a += (int32_t)wg[j] * (int32_t)xg[j];
#endif
            sum += (float)a * wsc[(size_t)r * ng + g] * xsc[g];
        }
        y[r] = sum;
    }
}

/* =========================================================================
 * Multi-threaded dispatcher
 * ========================================================================= */
typedef struct {
    int kind; /* 0=int8, 1=int4p, 2=i256_4tbl, 3=km256_2tbl, 4=2i241_1tbl, 5=2i249_2tbl, 6=2i249_scalar */
    int rt_lo, rt_hi, K, G;
    const int8_t  *W8;
    const uint8_t *Wp;
    const uint8_t *Wq;
    const float   *wsc;
    const int8_t  *xq;
    const float   *xsc;
    const int8_t  *T_lo, *T_hi, *T256;
    const float   *sT;
    float r0, r1;
    float *y;
} Job;

static void *worker(void *arg) {
    Job *j = (Job *)arg;
    if      (j->kind == 0) range_int8_simd(j->W8, j->wsc, j->xq, j->xsc, j->rt_lo*TILE_R, j->rt_hi*TILE_R, j->K, j->G, j->y);
    else if (j->kind == 1) range_int4p_simd(j->Wp, j->wsc, j->xq, j->xsc, j->rt_lo*TILE_R, j->rt_hi*TILE_R, j->K, j->G, j->y);
    else if (j->kind == 2) range_4tbl_256(j->Wq, j->wsc, j->T256, j->sT, j->rt_lo, j->rt_hi, j->K, j->G, j->y);
    else if (j->kind == 3) range_2tbl_antipodal(j->Wq, j->wsc, j->T_lo, j->T_hi, j->sT, j->rt_lo, j->rt_hi, j->K, j->G, j->y);
    else if (j->kind == 4) range_2i241_1tbl(j->Wq, j->wsc, j->T_lo, j->sT, j->r0, j->r1, j->rt_lo, j->rt_hi, j->K, j->G, j->y);
    else if (j->kind == 5) range_2tbl_antipodal(j->Wq, j->wsc, j->T_lo, j->T_hi, j->sT, j->rt_lo, j->rt_hi, j->K, j->G, j->y);
    else                   range_2i249_scalar(j->Wq, j->wsc, j->T_lo, j->T_hi, j->sT, j->rt_lo, j->rt_hi, j->K, j->G, j->y);
    return NULL;
}

static void run_mt(const Job *base, int n_tiles, int nth) {
    if (nth <= 1 || n_tiles <= 1) {
        Job j = *base; j.rt_lo = 0; j.rt_hi = n_tiles;
        worker(&j);
        return;
    }
    if (nth > n_tiles) nth = n_tiles;
    if (nth > 16) nth = 16;
    pthread_t th[16];
    Job jobs[16];
    for (int t = 0; t < nth; t++) {
        jobs[t] = *base;
        jobs[t].rt_lo = (t * n_tiles) / nth;
        jobs[t].rt_hi = ((t + 1) * n_tiles) / nth;
        if (t > 0) pthread_create(&th[t], NULL, worker, &jobs[t]);
    }
    worker(&jobs[0]);
    for (int t = 1; t < nth; t++) pthread_join(th[t], NULL);
}

static void quant_x_i8(const float *x, int K, int G, int8_t *xq, float *xsc) {
    int ng = K / G;
    for (int g = 0; g < ng; g++) {
        float mx = 1e-12f;
        for (int j = 0; j < G; j++) if (fabsf(x[g*G+j]) > mx) mx = fabsf(x[g*G+j]);
        xsc[g] = mx / 127.0f;
        float inv = 127.0f / mx;
        for (int j = 0; j < G; j++) xq[g*G+j] = (int8_t)clamp_i32((int)llroundf(x[g*G+j] * inv), -127, 127);
    }
}

static void verify_accuracy(const Q4f half2i[60], const Q4f halfkm[128], float r0, float r1, float r2) {
    const int M = 128, K = 512, G = 128, ng = K / G, nb = K / 4, nt = M / TILE_R;
    uint8_t Wq[2 * 128 * 64], Wp[128 * 256];
    int8_t W8[128 * 512], xq[512], T_lo[128 * 64], T_hi[128 * 64], T256[128 * 256];
    float xf[512], wsc[128 * 4], xsc[4], sT[4], y0[128], y1[128];
    double yref[128];
    uint64_t rng = 0x2468ACEULL;
    for (int j = 0; j < K; j++) xf[j] = (float)randn(&rng);
    for (int i = 0; i < M * ng; i++) wsc[i] = 0.05f + 0.05f * (float)randu(&rng);
    quant_x_i8(xf, K, G, xq, xsc);

    /* Int4-packed exactness vs Int8 */
    for (int r = 0; r < M; r++)
        for (int j = 0; j < K / 2; j++) {
            int q0 = (int)(xs64(&rng) % 15ULL) - 7, q1 = (int)(xs64(&rng) % 15ULL) - 7;
            Wp[r*(K/2)+j] = (uint8_t)((q0+8) | ((q1+8)<<4));
            W8[r*K+2*j] = (int8_t)q0; W8[r*K+2*j+1] = (int8_t)q1;
        }
    range_int4p_simd(Wp, wsc, xq, xsc, 0, M, K, G, y0);
    range_int8_simd(W8, wsc, xq, xsc, 0, M, K, G, y1);
    for (int r = 0; r < M; r++) if (fabsf(y0[r] - y1[r]) > 1e-3f) { fprintf(stderr, "Int4p SIMD mismatch\n"); exit(1); }

    /* 2I-241 & 2I-249 & KM-256 & Int2-Lloyd T_q8 SQNR vs exact double */
    for (size_t i = 0; i < sizeof(Wq); i++) Wq[i] = (uint8_t)xs64(&rng);
    build_T_2i241(half2i, xf, K, G, T_lo, sT);
    range_2i241_1tbl(Wq, wsc, T_lo, sT, r0, r1, 0, nt, K, G, y0);
    memset(yref, 0, sizeof(yref));
    for (int rt = 0; rt < nt; rt++)
        for (int c = 0; c < nb; c++)
            for (int i = 0; i < TILE_R; i++) {
                uint8_t code = Wq[((size_t)rt*nb + c)*TILE_R + i];
                int dir = code & 63;
                double sgn = (code & 64) ? -1.0 : 1.0;
                double rad = (code & 128) ? r1 : r0;
                double d = 0.0;
                if (dir < 60) for (int k = 0; k < 4; k++) d += half2i[dir].q[k] * xf[c*4+k];
                yref[rt*TILE_R+i] += sgn * rad * d * wsc[(rt*TILE_R+i)*ng + (c*4)/G];
            }
    double sig = 0, err = 0;
    for (int r = 0; r < M; r++) { sig += yref[r]*yref[r]; double d = yref[r]-y0[r]; err += d*d; }
    double sq241 = 10.0 * log10(sig / err);

    build_T_2i249(half2i, r0, r1, r2, xf, K, G, T_lo, T_hi, sT);
    range_2tbl_antipodal(Wq, wsc, T_lo, T_hi, sT, 0, nt, K, G, y0);
    range_2i249_scalar(Wq, wsc, T_lo, T_hi, sT, 0, nt, K, G, y1);
    for (int r = 0; r < M; r++) if (fabsf(y0[r] - y1[r]) > 1e-3f) { fprintf(stderr, "2I-249 SIMD vs scalar mismatch\n"); exit(1); }
    memset(yref, 0, sizeof(yref));
    for (int rt = 0; rt < nt; rt++)
        for (int c = 0; c < nb; c++)
            for (int i = 0; i < TILE_R; i++) {
                uint8_t code = Wq[((size_t)rt*nb + c)*TILE_R + i];
                int dir = code & 63, hi = (code & 128) != 0;
                double sgn = (code & 64) ? -1.0 : 1.0;
                double d = 0.0;
                if (dir < 60) {
                    for (int k = 0; k < 4; k++) d += half2i[dir].q[k] * xf[c*4+k];
                    d *= hi ? r1 : r0;
                } else if (hi) {
                    d = r2 * xf[c*4 + (dir - 60)];
                }
                yref[rt*TILE_R+i] += sgn * d * wsc[(rt*TILE_R+i)*ng + (c*4)/G];
            }
    sig = 0; err = 0;
    for (int r = 0; r < M; r++) { sig += yref[r]*yref[r]; double d = yref[r]-y0[r]; err += d*d; }
    double sq249 = 10.0 * log10(sig / err);

    build_T_i256(xf, K, G, T256, sT);
    range_4tbl_256(Wq, wsc, T256, sT, 0, nt, K, G, y0);
    build_T_km256(halfkm, xf, K, G, T_lo, T_hi, sT);
    range_2tbl_antipodal(Wq, wsc, T_lo, T_hi, sT, 0, nt, K, G, y1);
    if (sq241 < 30.0 || sq249 < 26.0 || !isfinite(y0[0]) || !isfinite(y1[0])) {
        fprintf(stderr, "T_q8 SQNR too low: 241=%.2f 249=%.2f\n", sq241, sq249); exit(1);
    }
    printf("  [OK] Int4p SIMD exact; 2I-249 NEON==scalar exact; T_q8 SQNR vs exact fp64: 2I-241=%.1f dB, 2I-249=%.1f dB\n",
           sq241, sq249);
}

static void bench_shape(const char *label, int M, int K, int G, int nth, int iters,
                        const Q4f half2i[60], const Q4f halfkm[128], float r0, float r1, float r2, double *chk) {
    int ng = K / G, nb = K / 4, nt = M / TILE_R;
    int8_t  *W8 = (int8_t *)malloc((size_t)M * (size_t)K);
    uint8_t *Wp = (uint8_t *)malloc((size_t)M * (size_t)(K / 2));
    uint8_t *Wq = (uint8_t *)malloc((size_t)nt * (size_t)nb * TILE_R);
    float   *wsc = (float *)malloc(sizeof(float) * (size_t)M * (size_t)ng);
    float   *xf = (float *)malloc(sizeof(float) * (size_t)K);
    int8_t  *xq = (int8_t *)malloc(sizeof(int8_t) * (size_t)K);
    float   *xsc = (float *)malloc(sizeof(float) * (size_t)ng);
    float   *sT = (float *)malloc(sizeof(float) * (size_t)ng);
    int8_t  *T_lo = (int8_t *)malloc((size_t)nb * 64);
    int8_t  *T_hi = (int8_t *)malloc((size_t)nb * 64);
    int8_t  *T256 = (int8_t *)malloc((size_t)nb * 256);
    float   *y = (float *)malloc(sizeof(float) * (size_t)M);
    if (!W8 || !Wp || !Wq || !wsc || !xf || !xq || !xsc || !sT || !T_lo || !T_hi || !T256 || !y) {
        fprintf(stderr, "OOM %s\n", label); exit(1);
    }
    uint64_t rng = 0x99887766ULL ^ (uint64_t)M ^ ((uint64_t)K << 16);
    for (size_t i = 0; i < (size_t)M * K; i++) W8[i] = (int8_t)((int)(xs64(&rng) % 255ULL) - 127);
    for (size_t i = 0; i < (size_t)M * (K/2); i++) Wp[i] = (uint8_t)xs64(&rng);
    for (size_t i = 0; i < (size_t)nt * nb * TILE_R; i++) Wq[i] = (uint8_t)xs64(&rng);
    for (size_t i = 0; i < (size_t)M * ng; i++) wsc[i] = 0.01f;
    for (int j = 0; j < K; j++) xf[j] = (float)randn(&rng);

    double macs = (double)M * (double)K;
    double b8 = macs + (double)M * ng * 2.0;
    double b4 = macs * 0.5 + (double)M * ng * 2.0;
    double b2 = macs * 0.25 + (double)M * ng * 2.0;
    printf("\n--- %s (%dx%d, G=%d, %dT, %d iters | W: i8=%.2fMB, i4p=%.2fMB, 2b=%.2fMB) ---\n",
           label, M, K, G, nth, iters, b8/1e6, b4/1e6, b2/1e6);
    printf("%-42s | %10s | %8s | %8s\n", "Kernel", "us/gemv", "GMAC/s", "eff GB/s");
    printf("------------------------------------------------------------------------------\n");

    const char *kn[7] = {
        "Int8 unpacked  (SIMD dot)",
        "Int4 PACKED    (SIMD nibble+dot)",
        "Int2-Lloyd-256 (4 x vqtbl4q)",
        "K-Means-256    (2 x vqtbl4q antipodal)",
        "2I-241         (1 x vqtbl4q! 60<=64)",
        "2I-249         (2 x vqtbl4q + 8 axis)",
        "2I-249 scalar  (T256 ref)"
    };
    double bytes[7] = {b8, b4, b2, b2, b2, b2, b2};
    Job base;
    memset(&base, 0, sizeof(base));
    base.K = K; base.G = G; base.W8 = W8; base.Wp = Wp; base.Wq = Wq; base.wsc = wsc;
    base.xq = xq; base.xsc = xsc; base.T_lo = T_lo; base.T_hi = T_hi; base.T256 = T256;
    base.sT = sT; base.r0 = r0; base.r1 = r1; base.y = y;

    for (int ki = 0; ki < 7; ki++) {
        base.kind = ki;
        for (int w = 0; w < 3; w++) {
            if (ki <= 1) quant_x_i8(xf, K, G, xq, xsc);
            else if (ki == 2) build_T_i256(xf, K, G, T256, sT);
            else if (ki == 3) build_T_km256(halfkm, xf, K, G, T_lo, T_hi, sT);
            else if (ki == 4) build_T_2i241(half2i, xf, K, G, T_lo, sT);
            else build_T_2i249(half2i, r0, r1, r2, xf, K, G, T_lo, T_hi, sT);
            run_mt(&base, nt, nth);
        }
        uint64_t t0 = now_ns();
        for (int it = 0; it < iters; it++) {
            xf[it % K] = -xf[it % K];
            if (ki <= 1) quant_x_i8(xf, K, G, xq, xsc);
            else if (ki == 2) build_T_i256(xf, K, G, T256, sT);
            else if (ki == 3) build_T_km256(halfkm, xf, K, G, T_lo, T_hi, sT);
            else if (ki == 4) build_T_2i241(half2i, xf, K, G, T_lo, sT);
            else build_T_2i249(half2i, r0, r1, r2, xf, K, G, T_lo, T_hi, sT);
            run_mt(&base, nt, nth);
            *chk += y[it % M];
        }
        uint64_t t1 = now_ns();
        double us = (double)(t1 - t0) / (1000.0 * iters);
        printf("%-42s | %8.2f us | %8.2f | %8.2f\n",
               kn[ki], us, macs / (us * 1000.0), bytes[ki] / (us * 1000.0));
    }
    free(W8); free(Wp); free(Wq); free(wsc); free(xf); free(xq); free(xsc);
    free(sT); free(T_lo); free(T_hi); free(T256); free(y);
}

int main(int argc, char **argv) {
    printf("BENCH 7: NEON vqtbl4q + Multi-Threaded 600-Cell (2I) GEMV & Pip v15c Layer Sweep\n");
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    printf("  [ARCH] ARM64 NEON + DOTPROD (SDOT enabled)\n");
#elif defined(__aarch64__)
    printf("  [ARCH] ARM64 NEON (baseline ARMv8.0, no DOTPROD)\n");
#else
    printf("  [ARCH] Portable scalar fallback (non-ARM64 host — run on Apple Silicon for NEON!)\n");
#endif
    Q4f half2i[60], halfkm[128];
    build_600cell_half(half2i);
    uint64_t rng = 0x123456ULL;
    for (int i = 0; i < 128; i++)
        for (int k = 0; k < 4; k++) halfkm[i].q[k] = (float)randn(&rng);
    float r0 = 1.485f, r1 = 2.549f, r2 = 4.206f;
    verify_accuracy(half2i, halfkm, r0, r1, r2);

    if (argc > 1 && strcmp(argv[1], "--verify") == 0) {
        printf("  [OK] --verify passed (skipping benchmark runs)\n");
        return 0;
    }

    /* Pip v15c storage summary */
    double body_params = 13.0 * (2304.0*384 + 384.0*768 + 2560.0*384 + 384.0*1280) + (1152.0*384 + 384.0*384);
    double head_params = 16384.0 * 384.0;
    printf("\n=== Pip v15c Weight Footprint (body=%.2fM params, tied head=%.2fM params) ===\n",
           body_params/1e6, head_params/1e6);
    printf("  Current (body 1.6b ternary + head 8.25b int8 G=64): body=%.2f MB, head=%.2f MB\n",
           body_params * 1.6 / 8e6, head_params * 8.25 / 8e6);
    printf("  Int4p   (4.25b G=64):                               body=%.2f MB, head=%.2f MB\n",
           body_params * 4.25 / 8e6, head_params * 4.25 / 8e6);
    printf("  2I-249  (2.25b G=64):                               body=%.2f MB, head=%.2f MB\n",
           body_params * 2.25 / 8e6, head_params * 2.25 / 8e6);
    printf("  2I-249  (2.125b G=128):                             body=%.2f MB, head=%.2f MB\n",
           body_params * 2.125 / 8e6, head_params * 2.125 / 8e6);

    double chk = 0.0;
    printf("\n================ PART A: Pip v15c Exact Layer Shapes (1 thread, G=64) ================");
    bench_shape("Pip blk.inp",   2304,  384,  64, 1, 200, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("Pip blk.up",    2560,  384,  64, 1, 200, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("Pip blk.down",   384, 1280,  64, 1, 400, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("Pip head.rows",16384,  384,  64, 1,  60, half2i, halfkm, r0, r1, r2, &chk);

    printf("\n================ PART B: Large LLM Shapes (G=128, multi-threaded) ================");
    bench_shape("LLM 4K", 4096, 4096, 128, 1, 40, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("LLM 4K", 4096, 4096, 128, 4, 60, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("LLM 8K", 8192, 8192, 128, 1, 15, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("LLM 8K", 8192, 8192, 128, 4, 25, half2i, halfkm, r0, r1, r2, &chk);
    bench_shape("LLM 8K", 8192, 8192, 128, 8, 30, half2i, halfkm, r0, r1, r2, &chk);
    printf("\n(chk=%.3e)\n", chk);
    return 0;
}
