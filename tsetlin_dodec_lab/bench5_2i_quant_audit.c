/*
 * bench5_2i_quant_audit.c
 *
 * Ruthless peer-review follow-up to bench4_600cell_quant.c targeting all 3
 * confounders from bench4:
 *   1. D_4-169 unused byte slots (169/256): adds D_4-255 (169 + 48 of r^2=10
 *      (+-3,+-1,0,0) + 38 of r^2=10 (+-2,+-2,+-1,+-1), exact antipodal integer
 *      D_4) AND 4D antipodal K-Means-256 (128 pairs) & K-Means-255+0 (127p+0)
 *      trained on Gaussian N(0, I_4) as the theoretical 4D Gaussian VQ ceiling.
 *   2. Exact-zero block advantage on Student-t3 / Sparse-Laplace: gives the
 *      same (0,0,0,0) escape hatch to Scalar Int2-Lloyd (Int2-Lloyd-255+0,
 *      replacing 1 of 16 extreme corners), Random S^3 241, and K-Means-255+0.
 *      Also tests 600-cell 2I-249 (2-shell + 0 + 8 axis spikes using spare
 *      byte codes 241..248, zero extra bits).
 *   3. Fair GEMV speed: adds byte-PACKED Int4 (2 signed nibbles/byte, exact
 *      4.125 b/w in RAM) alongside unpacked Int4/Int8 (8.125 b/w in RAM) and
 *      sweeps L2-resident (1024x1024), mid (4096x4096), and cache-busting
 *      (8192x8192) matrices, reporting us/gemv, GMAC/s, and effective GB/s.
 *
 * Note:
 *   - ALL codebooks are calibrated on Gaussian N(0, I_4) ONLY (no overfitting
 *     to Student-t3 or Sparse-Laplace) and stored in uniform int8_t[256][4].
 *   - Pass --verify to run only algebraic/symmetry/kernel-equivalence checks.
 *
 * Portable across macOS (Apple Silicon / Intel) and Linux:
 *   cc -O3 -std=c99 -Wall -Wextra -Werror -o bench5_2i_quant_audit bench5_2i_quant_audit.c -lm
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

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
static float round_fp16(double v) {
    if (!(v > 0.0)) return 0.0f;
    if (v > 65504.0) return 65504.0f;
    if (v < 5.960464477539063e-8) return 0.0f;
    int exp2;
    double m = frexp(v, &exp2);
    int e = exp2 - 1;
    if (e >= -14) {
        double q = floor(m * 2048.0 + 0.5) / 2048.0;
        return (float)ldexp(q, exp2);
    }
    double step = ldexp(1.0, -24);
    return (float)(floor(v / step + 0.5) * step);
}

/* =========================================================================
 * 1. Exact 600-Cell (2I) & D_4-169 / D_4-255 Lattices
 * ========================================================================= */
typedef struct { double q[4]; } Q4;

static Q4 q_mul(Q4 a, Q4 b) {
    Q4 r;
    r.q[0] = a.q[0]*b.q[0] - a.q[1]*b.q[1] - a.q[2]*b.q[2] - a.q[3]*b.q[3];
    r.q[1] = a.q[0]*b.q[1] + a.q[1]*b.q[0] + a.q[2]*b.q[3] - a.q[3]*b.q[2];
    r.q[2] = a.q[0]*b.q[2] - a.q[1]*b.q[3] + a.q[2]*b.q[0] + a.q[3]*b.q[1];
    r.q[3] = a.q[0]*b.q[3] + a.q[1]*b.q[2] - a.q[2]*b.q[1] + a.q[3]*b.q[0];
    return r;
}
static double q_dot(Q4 a, Q4 b) {
    return a.q[0]*b.q[0] + a.q[1]*b.q[1] + a.q[2]*b.q[2] + a.q[3]*b.q[3];
}
static int q_canon_pos(Q4 a) {
    for (int i = 0; i < 4; i++) {
        if (fabs(a.q[i]) > 1e-9) return a.q[i] > 0.0;
    }
    return 1;
}

static void build_600cell(Q4 full[120], Q4 half[60]) {
    const double phi = (1.0 + sqrt(5.0)) * 0.5;
    const double iphi = 1.0 / phi;
    int n = 0;
    for (int i = 0; i < 4; i++)
        for (int s = -1; s <= 1; s += 2) { Q4 v = {{0,0,0,0}}; v.q[i] = (double)s; full[n++] = v; }
    for (int m = 0; m < 16; m++) {
        Q4 v; for (int i = 0; i < 4; i++) v.q[i] = ((m >> i) & 1) ? 0.5 : -0.5;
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
            Q4 v; int sb = 0;
            for (int i = 0; i < 4; i++) {
                double val = base[p[i]];
                if (val > 0.0) { if ((sm >> sb) & 1) val = -val; sb++; }
                v.q[i] = val;
            }
            full[n++] = v;
        }
    }
    if (n != 120) { fprintf(stderr, "Bad 600-cell count %d\n", n); exit(1); }
    for (int i = 0; i < 120; i++) {
        if (fabs(q_dot(full[i], full[i]) - 1.0) > 1e-12) { fprintf(stderr, "Non-unit 2I\n"); exit(1); }
        int nn = 0;
        for (int j = 0; j < 120; j++) {
            if (i == j) continue;
            double d = q_dot(full[i], full[j]);
            if (fabs(d - 0.5 * phi) < 1e-9) nn++;
            if (d > 1.0 - 1e-9) { fprintf(stderr, "Dup 2I\n"); exit(1); }
        }
        if (nn != 12) { fprintf(stderr, "Bad NN %d\n", nn); exit(1); }
    }
    for (int i = 0; i < 120; i++)
        for (int j = 0; j < 120; j++) {
            Q4 prod = q_mul(full[i], full[j]);
            int found = 0;
            for (int k = 0; k < 120; k++) if (q_dot(prod, full[k]) > 1.0 - 1e-12) { found = 1; break; }
            if (!found) { fprintf(stderr, "2I closure fail\n"); exit(1); }
        }
    int nh = 0;
    for (int i = 0; i < 120; i++) if (q_canon_pos(full[i])) half[nh++] = full[i];
    if (nh != 60) { fprintf(stderr, "Bad half %d\n", nh); exit(1); }
}

/* D_4-169: 84 antipodal pairs + 0. D_4-255: 84 + 24 of (+-3,+-1,0,0) + 19 of (+-2,+-2,+-1,+-1) = 127 pairs + 0. */
static void build_d4_pairs(int8_t half255[127][4]) {
    int n8 = 0, n10_a = 0, n10_b = 0;
    int8_t r10_a[24][4], r10_b[48][4];
    for (int a = -3; a <= 3; a++)
    for (int b = -3; b <= 3; b++)
    for (int c = -3; c <= 3; c++)
    for (int d = -3; d <= 3; d++) {
        if ((a + b + c + d) & 1) continue;
        int r2 = a*a + b*b + c*c + d*d;
        if (r2 == 0 || r2 > 10) continue;
        Q4 v = {{a, b, c, d}};
        if (!q_canon_pos(v)) continue;
        int maxa = abs(a);
        if (abs(b) > maxa) maxa = abs(b);
        if (abs(c) > maxa) maxa = abs(c);
        if (abs(d) > maxa) maxa = abs(d);
        if (r2 <= 8) {
            half255[n8][0]=(int8_t)a; half255[n8][1]=(int8_t)b;
            half255[n8][2]=(int8_t)c; half255[n8][3]=(int8_t)d;
            n8++;
        } else if (maxa == 3) {
            r10_a[n10_a][0]=(int8_t)a; r10_a[n10_a][1]=(int8_t)b;
            r10_a[n10_a][2]=(int8_t)c; r10_a[n10_a][3]=(int8_t)d;
            n10_a++;
        } else {
            r10_b[n10_b][0]=(int8_t)a; r10_b[n10_b][1]=(int8_t)b;
            r10_b[n10_b][2]=(int8_t)c; r10_b[n10_b][3]=(int8_t)d;
            n10_b++;
        }
    }
    if (n8 != 84 || n10_a != 24 || n10_b != 48) {
        fprintf(stderr, "Bad D4 counts: %d %d %d\n", n8, n10_a, n10_b); exit(1);
    }
    int n = n8;
    for (int i = 0; i < 24; i++) memcpy(half255[n++], r10_a[i], 4);
    /* Pick 19 well-spread pairs from the 48 (+-2,+-2,+-1,+-1) pairs using deterministic stride */
    for (int i = 0; i < 19; i++) memcpy(half255[n++], r10_b[(i * 48) / 19], 4);
    if (n != 127) { fprintf(stderr, "Bad D4-255 count %d\n", n); exit(1); }
    /* Verify distinctness and even sum */
    for (int i = 0; i < 127; i++) {
        int s = half255[i][0] + half255[i][1] + half255[i][2] + half255[i][3];
        if (s & 1) { fprintf(stderr, "D4 parity fail\n"); exit(1); }
        for (int j = i + 1; j < 127; j++) {
            int same = 1, opp = 1;
            for (int k = 0; k < 4; k++) {
                if (half255[i][k] !=  half255[j][k]) same = 0;
                if (half255[i][k] != -half255[j][k]) opp = 0;
            }
            if (same || opp) { fprintf(stderr, "D4 dup/opp fail\n"); exit(1); }
        }
    }
}

static void build_random_s3_half(Q4 half[60], uint64_t seed) {
    uint64_t rng = seed ^ 0x13579BDFULL;
    for (int i = 0; i < 60; i++) {
        Q4 v; double n2 = 0.0;
        for (int k = 0; k < 4; k++) { v.q[k] = randn(&rng); n2 += v.q[k]*v.q[k]; }
        double inv = 1.0 / sqrt(n2);
        for (int k = 0; k < 4; k++) v.q[k] *= inv;
        half[i] = v;
    }
}

/* =========================================================================
 * 2. Gaussian Calibration: chi_4 Lloyd-Max Shells & 4D Antipodal K-Means
 * ========================================================================= */
static void fit_2shell_radii(int with_zero, double *out_r0, double *out_r1) {
    const int NS = 16384;
    double *rad = (double *)malloc(sizeof(double) * NS);
    uint64_t rng = 0x424242ULL;
    for (int i = 0; i < NS; i++) {
        double s = 0.0;
        for (int k = 0; k < 4; k++) { double g = randn(&rng); s += g * g; }
        rad[i] = sqrt(s);
    }
    double r0 = with_zero ? 1.55 : 1.40;
    double r1 = with_zero ? 2.60 : 2.45;
    for (int it = 0; it < 30; it++) {
        double s0 = 0, s1 = 0; int c0 = 0, c1 = 0;
        for (int i = 0; i < NS; i++) {
            double r = rad[i];
            double d0 = (r - r0)*(r - r0), d1 = (r - r1)*(r - r1);
            if (with_zero && r*r < d0 && r*r < d1) continue;
            if (d0 <= d1) { s0 += r; c0++; } else { s1 += r; c1++; }
        }
        if (c0 > 0) r0 = s0 / c0;
        if (c1 > 0) r1 = s1 / c1;
    }
    *out_r0 = r0; *out_r1 = r1;
    free(rad);
}

static void fit_kmeans_antipodal(int nh, int with_zero, int8_t half_q[128][4], double *out_init_div) {
    const int NS = 32768;
    const int ITERS = 25;
    Q4 *pts = (Q4 *)malloc(sizeof(Q4) * NS);
    uint64_t rng = 0x777777ULL ^ (uint64_t)nh;
    for (int i = 0; i < NS; i++)
        for (int k = 0; k < 4; k++) pts[i].q[k] = randn(&rng);

    Q4 cen[128], sum[128];
    int cnt[128];
    for (int i = 0; i < nh; i++) cen[i] = pts[i * (NS / nh)];

    for (int it = 0; it < ITERS; it++) {
        double cn2[128];
        for (int i = 0; i < nh; i++) {
            cn2[i] = q_dot(cen[i], cen[i]);
            sum[i] = (Q4){{0,0,0,0}}; cnt[i] = 0;
        }
        for (int s = 0; s < NS; s++) {
            Q4 p = pts[s];
            int best = with_zero ? -1 : 0;
            double best_e = with_zero ? 0.0 : 1e30;
            double best_sgn = 1.0;
            for (int i = 0; i < nh; i++) {
                double d = q_dot(p, cen[i]);
                double e = -2.0 * fabs(d) + cn2[i];
                if (e < best_e) { best_e = e; best = i; best_sgn = (d >= 0.0) ? 1.0 : -1.0; }
            }
            if (best >= 0) {
                for (int k = 0; k < 4; k++) sum[best].q[k] += best_sgn * p.q[k];
                cnt[best]++;
            }
        }
        for (int i = 0; i < nh; i++) {
            if (cnt[i] > 0) {
                double inv = 1.0 / (double)cnt[i];
                for (int k = 0; k < 4; k++) cen[i].q[k] = sum[i].q[k] * inv;
            } else {
                cen[i] = pts[xs64(&rng) % (uint64_t)NS];
            }
        }
    }
    double max_c = 0.0;
    for (int i = 0; i < nh; i++)
        for (int k = 0; k < 4; k++) if (fabs(cen[i].q[k]) > max_c) max_c = fabs(cen[i].q[k]);
    double sc = (max_c > 1e-9) ? (127.0 / max_c) : 1.0;
    for (int i = 0; i < nh; i++)
        for (int k = 0; k < 4; k++)
            half_q[i][k] = (int8_t)clamp_i32((int)llround(cen[i].q[k] * sc), -127, 127);
    *out_init_div = sc; /* N(0,1) rms=1 corresponds to int8 scale sc */
    free(pts);
}

/* =========================================================================
 * 3. Uniform int8_t[256][4] Codebook & Exact Antipodal Encoder
 * ========================================================================= */
/* tmode:
 *   0 = generic 0..n_codes-1 (Scalar Int2-Lloyd / +0 / Ternary)
 *   1 = 1-shell antipodal: 0..nh-1 = +, nh..2*nh-1 = -, optional 2*nh = 0
 *   2 = 2-shell antipodal: 0..59 = +r0, 60..119 = -r0, 120..179 = +r1, 180..239 = -r1, 240 = 0
 *   3 = mode 2 + 241..248 = +-127 * e_k (8 axis outlier codes)
 */
typedef struct {
    int8_t lut[256][4];
    double cn2[256];
    int    n_codes;
    int    tmode;
    int    nh;
    double init_div;
} CB4;

static void cb_finalize(CB4 *cb) {
    for (int i = 0; i < 256; i++) {
        double s = 0.0;
        for (int k = 0; k < 4; k++) { double v = (double)cb->lut[i][k]; s += v * v; }
        cb->cn2[i] = s;
    }
}

static void gen_weights(double *W, int M, int K, int dist, uint64_t seed) {
    uint64_t rng = seed;
    int N = M * K;
    for (int i = 0; i < N; i++) {
        if (dist == 0) {
            W[i] = randn(&rng);
        } else if (dist == 1) {
            double z = randn(&rng);
            double c1 = randn(&rng), c2 = randn(&rng), c3 = randn(&rng);
            double chi = sqrt((c1*c1 + c2*c2 + c3*c3) / 3.0);
            if (chi < 1e-3) chi = 1e-3;
            W[i] = (z / chi) / sqrt(3.0);
        } else {
            if (xs64(&rng) & 1ULL) {
                W[i] = 0.0;
            } else {
                double u = randu(&rng); if (u < 1e-12) u = 1e-12;
                double e = -log(u) / sqrt(2.0);
                W[i] = (xs64(&rng) & 1ULL) ? e : -e;
            }
        }
    }
}

static double compute_sqnr(const double *ref, const double *est, int N) {
    double sig = 0.0, err = 0.0;
    for (int i = 0; i < N; i++) {
        sig += ref[i] * ref[i];
        double d = ref[i] - est[i];
        err += d * d;
    }
    if (err < 1e-18) return 99.9;
    return 10.0 * log10(sig / err);
}

/* Exact nearest-code encoder against cb->lut with 2-iter MSE group-scale fitting */
static void quant_cb4_exact(
    const double *W, int M, int K, int G, const CB4 *cb,
    uint8_t *Wq, float *sc, double *W_hat
) {
    /* Build pair list once for 2x speedup on antipodal codebooks */
    int pos_idx[256], neg_idx[256], np = 0, zero_idx = -1;
    if (cb->tmode == 1) {
        for (int i = 0; i < cb->nh; i++) { pos_idx[np] = i; neg_idx[np] = cb->nh + i; np++; }
        if (cb->n_codes > 2 * cb->nh) zero_idx = 2 * cb->nh;
    } else if (cb->tmode == 2 || cb->tmode == 3) {
        for (int i = 0; i < 60; i++) { pos_idx[np] = i; neg_idx[np] = 60 + i; np++; }
        for (int i = 0; i < 60; i++) { pos_idx[np] = 120 + i; neg_idx[np] = 180 + i; np++; }
        if (cb->n_codes > 240) zero_idx = 240;
        if (cb->tmode == 3) {
            for (int k = 0; k < 4; k++) { pos_idx[np] = 241 + 2*k; neg_idx[np] = 242 + 2*k; np++; }
        }
    } else {
        for (int i = 0; i < cb->n_codes; i++) {
            if (cb->cn2[i] == 0.0) { zero_idx = i; continue; }
            pos_idx[np] = i; neg_idx[np] = -1; np++;
        }
    }
    const int ng = K / G;
    const int nb_g = G / 4;
    double dots[32][256]; /* G <= 128 -> nb_g <= 32 */
    for (int r = 0; r < M; r++) {
        const double *wr = &W[r * K];
        double *whr = &W_hat[r * K];
        for (int g = 0; g < ng; g++) {
            const double *wg = &wr[g * G];
            double s2 = 0.0;
            for (int j = 0; j < G; j++) s2 += wg[j] * wg[j];
            double rms = sqrt(s2 / (double)G);
            if (rms < 1e-8) rms = 1e-8;
            for (int t = 0; t < nb_g; t++) {
                double w0 = wg[t*4], w1 = wg[t*4+1], w2 = wg[t*4+2], w3 = wg[t*4+3];
                for (int p = 0; p < np; p++) {
                    const int8_t *q = cb->lut[pos_idx[p]];
                    dots[t][p] = w0*q[0] + w1*q[1] + w2*q[2] + w3*q[3];
                }
            }
            double s = rms / cb->init_div;
            for (int it = 0; it < 2; it++) {
                double num = 0.0, den = 0.0;
                for (int t = 0; t < nb_g; t++) {
                    double best_e = (zero_idx >= 0) ? 0.0 : 1e30;
                    int code = (zero_idx >= 0) ? zero_idx : pos_idx[0];
                    for (int p = 0; p < np; p++) {
                        int pi = pos_idx[p];
                        double d = dots[t][p];
                        if (neg_idx[p] >= 0) {
                            double e = -2.0 * s * fabs(d) + s * s * cb->cn2[pi];
                            if (e < best_e) { best_e = e; code = (d >= 0.0) ? pi : neg_idx[p]; }
                        } else {
                            double e = -2.0 * s * d + s * s * cb->cn2[pi];
                            if (e < best_e) { best_e = e; code = pi; }
                        }
                    }
                    const int8_t *q = cb->lut[code];
                    for (int k = 0; k < 4; k++) {
                        double qv = (double)q[k];
                        num += wg[t*4+k] * qv; den += qv * qv;
                    }
                }
                if (den > 1e-12 && num > 0.0) s = num / den;
            }
            float sf = round_fp16(s);
            sc[r * ng + g] = sf;
            double sd = (double)sf;
            for (int t = 0; t < nb_g; t++) {
                double best_e = (zero_idx >= 0) ? 0.0 : 1e30;
                int code = (zero_idx >= 0) ? zero_idx : pos_idx[0];
                for (int p = 0; p < np; p++) {
                    int pi = pos_idx[p];
                    double d = dots[t][p];
                    if (neg_idx[p] >= 0) {
                        double e = -2.0 * sd * fabs(d) + sd * sd * cb->cn2[pi];
                        if (e < best_e) { best_e = e; code = (d >= 0.0) ? pi : neg_idx[p]; }
                    } else {
                        double e = -2.0 * sd * d + sd * sd * cb->cn2[pi];
                        if (e < best_e) { best_e = e; code = pi; }
                    }
                }
                Wq[(g * nb_g + t) * M + r] = (uint8_t)code;
                const int8_t *q = cb->lut[code];
                for (int k = 0; k < 4; k++) whr[g*G + t*4 + k] = (double)q[k] * sd;
            }
        }
    }
}

/* Fast scalar encoder for Int2-Lloyd (exact match to 256-code cb_i2l) */
static void quant_int2_lloyd(
    const double *W, int M, int K, int G, int with_zero,
    uint8_t *Wq, float *sc, double *W_hat, const CB4 *cb
) {
    const double lv[4] = {-127.0, -38.0, 38.0, 127.0};
    const double thr = 0.5 * (38.0 + 127.0);
    const int ng = K / G, nb_g = G / 4;
    for (int r = 0; r < M; r++) {
        const double *wr = &W[r * K];
        double *whr = &W_hat[r * K];
        for (int g = 0; g < ng; g++) {
            const double *wg = &wr[g * G];
            double s2 = 0.0;
            for (int j = 0; j < G; j++) s2 += wg[j] * wg[j];
            double rms = sqrt(s2 / (double)G);
            if (rms < 1e-8) rms = 1e-8;
            double s = rms / cb->init_div;
            for (int it = 0; it < 2; it++) {
                double num = 0.0, den = 0.0;
                for (int t = 0; t < nb_g; t++) {
                    double sd = s < 1e-12 ? 1e-12 : s;
                    uint8_t code = 0;
                    double eq = 0.0, ez = 0.0;
                    for (int k = 0; k < 4; k++) {
                        double wv = wg[t*4+k], u = wv / sd;
                        int idx = (u < -thr) ? 0 : ((u < 0.0) ? 1 : ((u < thr) ? 2 : 3));
                        code |= (uint8_t)(idx << (2*k));
                        double d = wv - lv[idx] * s;
                        eq += d * d; ez += wv * wv;
                    }
                    if (with_zero && code == 0) code = 1; /* code 0 reserved for (0,0,0,0) */
                    if (with_zero && ez < eq) code = 0;
                    const int8_t *q = cb->lut[code];
                    for (int k = 0; k < 4; k++) { num += wg[t*4+k] * q[k]; den += (double)q[k] * q[k]; }
                }
                if (den > 1e-12 && num > 0.0) s = num / den;
            }
            float sf = round_fp16(s);
            sc[r * ng + g] = sf;
            double sd = (double)sf, sdiv = sd < 1e-12 ? 1e-12 : sd;
            for (int t = 0; t < nb_g; t++) {
                uint8_t code = 0;
                double eq = 0.0, ez = 0.0;
                for (int k = 0; k < 4; k++) {
                    double wv = wg[t*4+k], u = wv / sdiv;
                    int idx = (u < -thr) ? 0 : ((u < 0.0) ? 1 : ((u < thr) ? 2 : 3));
                    code |= (uint8_t)(idx << (2*k));
                    double d = wv - lv[idx] * sd;
                    eq += d * d; ez += wv * wv;
                }
                if (with_zero && code == 0) code = 1;
                if (with_zero && ez < eq) code = 0;
                Wq[(g * nb_g + t) * M + r] = code;
                const int8_t *q = cb->lut[code];
                for (int k = 0; k < 4; k++) whr[g*G + t*4 + k] = (double)q[k] * sd;
            }
        }
    }
}

static void quant_ternary(const double *W, int M, int K, int G, uint8_t *Wq, float *sc, double *W_hat, const CB4 *cb) {
    const int ng = K / G, nb_g = G / 4;
    for (int r = 0; r < M; r++) {
        const double *wr = &W[r * K]; double *whr = &W_hat[r * K];
        for (int g = 0; g < ng; g++) {
            const double *wg = &wr[g * G];
            double s2 = 0.0; for (int j = 0; j < G; j++) s2 += wg[j]*wg[j];
            double rms = sqrt(s2 / (double)G); if (rms < 1e-8) rms = 1e-8;
            double s = rms * 1.15;
            for (int it = 0; it < 2; it++) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < G; j++) {
                    double u = wg[j] / s;
                    double qv = (u > 0.5) ? 1.0 : ((u < -0.5) ? -1.0 : 0.0);
                    num += wg[j]*qv; den += qv*qv;
                }
                if (den > 1e-12 && num > 0.0) s = num / den;
            }
            float sf = round_fp16(s); sc[r * ng + g] = sf;
            double sd = (double)sf, sdiv = sd < 1e-12 ? 1e-12 : sd;
            for (int t = 0; t < nb_g; t++) {
                uint8_t code = 0;
                for (int k = 0; k < 4; k++) {
                    double u = wg[t*4+k] / sdiv;
                    int idx = (u > 0.5) ? 2 : ((u < -0.5) ? 0 : 1);
                    code |= (uint8_t)(idx << (2*k));
                }
                Wq[(g * nb_g + t) * M + r] = code;
                const int8_t *q = cb->lut[code];
                for (int k = 0; k < 4; k++) whr[g*G + t*4 + k] = (double)q[k] * sd;
            }
        }
    }
}

static void quant_int4_packed(const double *W, int M, int K, int G, uint8_t *Wp, float *sc, double *W_hat) {
    const int ng = K / G;
    for (int r = 0; r < M; r++) {
        for (int g = 0; g < ng; g++) {
            const double *wg = &W[r*K + g*G];
            double mx = 0.0;
            for (int j = 0; j < G; j++) if (fabs(wg[j]) > mx) mx = fabs(wg[j]);
            float sf = round_fp16(mx / 7.0);
            sc[r*ng + g] = sf;
            double sd = (double)sf, sdiv = sd < 1e-12 ? 1e-12 : sd;
            for (int j = 0; j < G / 2; j++) {
                int q0 = clamp_i32((int)llround(wg[2*j]   / sdiv), -7, 7);
                int q1 = clamp_i32((int)llround(wg[2*j+1] / sdiv), -7, 7);
                Wp[r*(K/2) + g*(G/2) + j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
                W_hat[r*K + g*G + 2*j]   = (double)q0 * sd;
                W_hat[r*K + g*G + 2*j+1] = (double)q1 * sd;
            }
        }
    }
}

/* =========================================================================
 * 4. Pure-Integer GEMV Kernels
 * ========================================================================= */
static void gemv_tlut(
    const uint8_t *Wq, const float *wsc, const CB4 *cb,
    const int8_t *xq, const float *xsc, int M, int K, int G,
    float *y, int32_t *acc
) {
    const int ng = K / G, nb_g = G / 4;
    memset(y, 0, sizeof(float) * (size_t)M);
    int32_t T[256];
    for (int g = 0; g < ng; g++) {
        memset(acc, 0, sizeof(int32_t) * (size_t)M);
        for (int t = 0; t < nb_g; t++) {
            int col = g * G + t * 4;
            int32_t x0 = xq[col], x1 = xq[col+1], x2 = xq[col+2], x3 = xq[col+3];
            if (cb->tmode == 2 || cb->tmode == 3) {
                for (int i = 0; i < 60; i++) {
                    const int8_t *q0 = cb->lut[i];
                    int32_t v0 = q0[0]*x0 + q0[1]*x1 + q0[2]*x2 + q0[3]*x3;
                    T[i] = v0; T[60 + i] = -v0;
                    const int8_t *q1 = cb->lut[120 + i];
                    int32_t v1 = q1[0]*x0 + q1[1]*x1 + q1[2]*x2 + q1[3]*x3;
                    T[120 + i] = v1; T[180 + i] = -v1;
                }
                T[240] = 0;
                if (cb->tmode == 3) {
                    int32_t a0 = 127 * x0, a1 = 127 * x1, a2 = 127 * x2, a3 = 127 * x3;
                    T[241] = a0; T[242] = -a0; T[243] = a1; T[244] = -a1;
                    T[245] = a2; T[246] = -a2; T[247] = a3; T[248] = -a3;
                }
            } else if (cb->tmode == 1) {
                int nh = cb->nh;
                for (int i = 0; i < nh; i++) {
                    const int8_t *q = cb->lut[i];
                    int32_t v = q[0]*x0 + q[1]*x1 + q[2]*x2 + q[3]*x3;
                    T[i] = v; T[nh + i] = -v;
                }
                if (cb->n_codes > 2 * nh) T[2 * nh] = 0;
            } else {
                for (int i = 0; i < cb->n_codes; i++) {
                    const int8_t *q = cb->lut[i];
                    T[i] = q[0]*x0 + q[1]*x1 + q[2]*x2 + q[3]*x3;
                }
            }
            const uint8_t *wp = &Wq[(size_t)(g * nb_g + t) * M];
            for (int r = 0; r < M; r++) acc[r] += T[wp[r]];
        }
        float xs = xsc[g];
        for (int r = 0; r < M; r++) y[r] += (float)acc[r] * wsc[(size_t)r * ng + g] * xs;
    }
}

static void gemv_int4_packed(
    const uint8_t *Wp, const float *wsc,
    const int8_t *xq, const float *xsc, int M, int K, int G, float *y
) {
    const int ng = K / G, hb_g = G / 2;
    for (int r = 0; r < M; r++) {
        float sum = 0.0f;
        const uint8_t *wr = &Wp[(size_t)r * (K / 2)];
        for (int g = 0; g < ng; g++) {
            int32_t a = 0;
            const uint8_t *wg = &wr[g * hb_g];
            const int8_t  *xg = &xq[g * G];
            for (int j = 0; j < hb_g; j++) {
                uint8_t b = wg[j];
                int32_t w0 = (int32_t)(b & 0x0Fu) - 8;
                int32_t w1 = (int32_t)(b >> 4) - 8;
                a += w0 * (int32_t)xg[2*j] + w1 * (int32_t)xg[2*j + 1];
            }
            sum += (float)a * wsc[(size_t)r * ng + g] * xsc[g];
        }
        y[r] = sum;
    }
}

static void gemv_int8(
    const int8_t *W8, const float *wsc,
    const int8_t *xq, const float *xsc, int M, int K, int G, float *y
) {
    const int ng = K / G;
    for (int r = 0; r < M; r++) {
        float sum = 0.0f;
        const int8_t *wr = &W8[(size_t)r * K];
        for (int g = 0; g < ng; g++) {
            int32_t a = 0;
            const int8_t *wg = &wr[g * G], *xg = &xq[g * G];
            for (int j = 0; j < G; j++) a += (int32_t)wg[j] * (int32_t)xg[j];
            sum += (float)a * wsc[(size_t)r * ng + g] * xsc[g];
        }
        y[r] = sum;
    }
}

static void gemv_fp32(const float *Wf, const float *xf, int M, int K, float *y) {
    for (int r = 0; r < M; r++) {
        float s = 0.0f;
        const float *wr = &Wf[(size_t)r * K];
        for (int j = 0; j < K; j++) s += wr[j] * xf[j];
        y[r] = s;
    }
}

static void verify_kernels(const CB4 *cbs, int ncb) {
    const int M = 16, K = 128, G = 128;
    uint8_t Wq[32 * 16];
    int8_t xq[128];
    float wsc[16], xsc[1] = {0.02f}, y0[16], y1[16];
    int32_t acc[16];
    uint64_t rng = 0x55AAULL;
    for (int j = 0; j < K; j++) xq[j] = (int8_t)((int)(xs64(&rng) % 255ULL) - 127);
    for (int r = 0; r < M; r++) wsc[r] = 0.01f * (float)(r + 1);
    for (int ci = 0; ci < ncb; ci++) {
        const CB4 *cb = &cbs[ci];
        for (int i = 0; i < 32 * 16; i++) Wq[i] = (uint8_t)(xs64(&rng) % (uint64_t)cb->n_codes);
        gemv_tlut(Wq, wsc, cb, xq, xsc, M, K, G, y0, acc);
        /* Direct reference using cb->lut */
        for (int r = 0; r < M; r++) {
            int32_t a = 0;
            for (int t = 0; t < 32; t++) {
                const int8_t *q = cb->lut[Wq[t * M + r]];
                for (int k = 0; k < 4; k++) a += (int32_t)q[k] * (int32_t)xq[t*4 + k];
            }
            y1[r] = (float)a * wsc[r] * xsc[0];
            if (fabsf(y0[r] - y1[r]) > 1e-4f) {
                fprintf(stderr, "T-LUT mismatch cb=%d row=%d: %.6f vs %.6f\n", ci, r, y0[r], y1[r]);
                exit(1);
            }
        }
    }
    /* Packed Int4 roundtrip check */
    uint8_t Wp[16 * 64];
    int8_t W8[16 * 128];
    for (int r = 0; r < M; r++) {
        for (int j = 0; j < K / 2; j++) {
            int q0 = (int)(xs64(&rng) % 15ULL) - 7;
            int q1 = (int)(xs64(&rng) % 15ULL) - 7;
            Wp[r*64 + j] = (uint8_t)((q0 + 8) | ((q1 + 8) << 4));
            W8[r*128 + 2*j] = (int8_t)q0;
            W8[r*128 + 2*j + 1] = (int8_t)q1;
        }
    }
    gemv_int4_packed(Wp, wsc, xq, xsc, M, K, G, y0);
    gemv_int8(W8, wsc, xq, xsc, M, K, G, y1);
    for (int r = 0; r < M; r++) {
        if (fabsf(y0[r] - y1[r]) > 1e-4f) { fprintf(stderr, "Int4-packed mismatch\n"); exit(1); }
    }
}

static void bench_gemv_size(int M, int K, int G, int iters, const CB4 *cbs_spd, const char **names_spd, int n_lut, double *chk) {
    int ng = K / G;
    float   *Wf = (float *)malloc(sizeof(float) * (size_t)M * K);
    int8_t  *W8 = (int8_t *)malloc((size_t)M * K);
    uint8_t *Wp = (uint8_t *)malloc((size_t)M * (K / 2));
    uint8_t *Wq = (uint8_t *)malloc((size_t)(K / 4) * M);
    float   *wsc = (float *)malloc(sizeof(float) * (size_t)M * ng);
    float   *xf = (float *)malloc(sizeof(float) * K);
    int8_t  *xq = (int8_t *)malloc(sizeof(int8_t) * K);
    float   *xsc = (float *)malloc(sizeof(float) * ng);
    float   *yf = (float *)malloc(sizeof(float) * M);
    int32_t *acc = (int32_t *)malloc(sizeof(int32_t) * M);
    if (!Wf || !W8 || !Wp || !Wq || !wsc || !xf || !xq || !xsc || !yf || !acc) {
        fprintf(stderr, "OOM at %dx%d\n", M, K); exit(1);
    }
    uint64_t rng = 0x11223344ULL ^ (uint64_t)M;
    for (size_t i = 0; i < (size_t)M * K; i++) {
        int8_t v = (int8_t)((int)(xs64(&rng) % 255ULL) - 127);
        W8[i] = v; Wf[i] = (float)v * 0.01f;
    }
    for (size_t i = 0; i < (size_t)M * (K / 2); i++) Wp[i] = (uint8_t)xs64(&rng);
    for (size_t i = 0; i < (size_t)M * ng; i++) wsc[i] = 0.005f;
    for (int j = 0; j < K; j++) { xq[j] = (int8_t)((int)(xs64(&rng) % 255ULL) - 127); xf[j] = (float)xq[j] * 0.01f; }
    for (int g = 0; g < ng; g++) xsc[g] = 0.01f;

    double macs = (double)M * (double)K;
    double mb_fp32 = macs * 4.0 / (1024.0 * 1024.0);
    double mb_i8   = (macs + (double)M * ng * 2.0) / (1024.0 * 1024.0);
    double mb_i4p  = (macs * 0.5 + (double)M * ng * 2.0) / (1024.0 * 1024.0);
    double mb_2b   = (macs * 0.25 + (double)M * ng * 2.0) / (1024.0 * 1024.0);

    printf("\n--- GEMV %d x %d (%.2fM MACs, G=%d, %d iters | W bytes: FP32=%.1fMB, Int8=%.1fMB, Int4p=%.1fMB, 2b=%.1fMB) ---\n",
           M, K, macs / 1e6, G, iters, mb_fp32, mb_i8, mb_i4p, mb_2b);
    printf("%-40s | %10s | %8s | %8s\n", "Kernel", "us/gemv", "GMAC/s", "eff GB/s");
    printf("----------------------------------------------------------------------------\n");

    const char *base_n[3] = {
        "FP32 scalar ref (32.000 b/w)",
        "Int8 unpacked dot (8.125 b/w in RAM)",
        "Int4 PACKED nibble (4.125 b/w in RAM)"
    };
    double base_bytes[3] = { macs * 4.0, macs + (double)M * ng * 2.0, macs * 0.5 + (double)M * ng * 2.0 };
    for (int bi = 0; bi < 3; bi++) {
        for (int w = 0; w < 3; w++) {
            if (bi == 0) gemv_fp32(Wf, xf, M, K, yf);
            else if (bi == 1) gemv_int8(W8, wsc, xq, xsc, M, K, G, yf);
            else gemv_int4_packed(Wp, wsc, xq, xsc, M, K, G, yf);
        }
        uint64_t t0 = now_ns();
        for (int it = 0; it < iters; it++) {
            xq[it & (K - 1)] ^= 1; xf[it & (K - 1)] = (float)xq[it & (K - 1)] * 0.01f;
            if (bi == 0) gemv_fp32(Wf, xf, M, K, yf);
            else if (bi == 1) gemv_int8(W8, wsc, xq, xsc, M, K, G, yf);
            else gemv_int4_packed(Wp, wsc, xq, xsc, M, K, G, yf);
            *chk += yf[it & (M - 1)];
        }
        uint64_t t1 = now_ns();
        double us = (double)(t1 - t0) / (1000.0 * iters);
        printf("%-40s | %8.2f us | %8.2f | %8.2f\n",
               base_n[bi], us, macs / (us * 1000.0), base_bytes[bi] / (us * 1000.0));
    }

    double b2 = macs * 0.25 + (double)M * ng * 2.0;
    for (int li = 0; li < n_lut; li++) {
        const CB4 *cb = &cbs_spd[li];
        for (size_t i = 0; i < (size_t)(K / 4) * M; i++) Wq[i] = (uint8_t)(xs64(&rng) % (uint64_t)cb->n_codes);
        for (int w = 0; w < 3; w++) gemv_tlut(Wq, wsc, cb, xq, xsc, M, K, G, yf, acc);
        uint64_t t0 = now_ns();
        for (int it = 0; it < iters; it++) {
            xq[it & (K - 1)] ^= 1;
            gemv_tlut(Wq, wsc, cb, xq, xsc, M, K, G, yf, acc);
            *chk += yf[it & (M - 1)];
        }
        uint64_t t1 = now_ns();
        double us = (double)(t1 - t0) / (1000.0 * iters);
        printf("%-40s | %8.2f us | %8.2f | %8.2f\n",
               names_spd[li], us, macs / (us * 1000.0), b2 / (us * 1000.0));
    }
    free(Wf); free(W8); free(Wp); free(Wq); free(wsc); free(xf); free(xq); free(xsc); free(yf); free(acc);
}

int main(int argc, char **argv) {
    printf("BENCH 5: 600-Cell (2I) 3-Confounder Audit (D_4-255, 4D K-Means-256, +0 Ctrls, Packed Int4 & Cache-Bust)\n");
    Q4 full2i[120], half2i[60], halfrnd[60];
    int8_t halfd4[127][4];
    build_600cell(full2i, half2i);
    build_d4_pairs(halfd4);
    build_random_s3_half(halfrnd, 2026ULL);

    double r0_2 = 1.415, r1_2 = 2.514, r0_z = 1.485, r1_z = 2.549;
    int verify_only = (argc > 1 && strcmp(argv[1], "--verify") == 0);
    if (!verify_only) {
        fit_2shell_radii(0, &r0_2, &r1_2);
        fit_2shell_radii(1, &r0_z, &r1_z);
    }
    double r2_9 = 1.65 * r1_z; /* outer 8-axis outlier shell for 2I-249 */

    /* Build codebooks (all uniform int8_t[256][4]) */
    enum { NCB = 11 };
    CB4 cbs[NCB];
    memset(cbs, 0, sizeof(cbs));
    const int8_t lt[4] = {-1, 0, 1, 0};
    const int8_t ll[4] = {-127, -38, 38, 127};
    /* 0: Ternary */
    cbs[0].n_codes = 256; cbs[0].tmode = 0; cbs[0].init_div = 0.87;
    /* 1: Int2-Lloyd (256) */
    cbs[1].n_codes = 256; cbs[1].tmode = 0; cbs[1].init_div = 84.0;
    /* 2: Int2-Lloyd-255+0 (code 0 replaced with (0,0,0,0)) */
    cbs[2].n_codes = 256; cbs[2].tmode = 0; cbs[2].init_div = 84.0;
    for (int c = 0; c < 256; c++) {
        for (int k = 0; k < 4; k++) {
            int idx = (c >> (2*k)) & 3;
            cbs[0].lut[c][k] = lt[idx];
            cbs[1].lut[c][k] = ll[idx];
            cbs[2].lut[c][k] = (c == 0) ? 0 : ll[idx];
        }
    }
    /* 3: Random S^3 240; 4: Random S^3 241 (+0) */
    cbs[3].n_codes = 240; cbs[3].tmode = 2; cbs[3].init_div = 127.0 / r1_2;
    cbs[4].n_codes = 241; cbs[4].tmode = 2; cbs[4].init_div = 127.0 / r1_z;
    for (int i = 0; i < 60; i++) {
        for (int k = 0; k < 4; k++) {
            int8_t qr1 = (int8_t)clamp_i32((int)llround(127.0 * halfrnd[i].q[k]), -127, 127);
            int8_t qr0 = (int8_t)clamp_i32((int)llround(127.0 * (r0_2 / r1_2) * halfrnd[i].q[k]), -127, 127);
            int8_t qrz = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r1_z) * halfrnd[i].q[k]), -127, 127);
            cbs[3].lut[i][k] = qr0; cbs[3].lut[60+i][k] = (int8_t)(-qr0);
            cbs[3].lut[120+i][k] = qr1; cbs[3].lut[180+i][k] = (int8_t)(-qr1);
            cbs[4].lut[i][k] = qrz; cbs[4].lut[60+i][k] = (int8_t)(-qrz);
            cbs[4].lut[120+i][k] = qr1; cbs[4].lut[180+i][k] = (int8_t)(-qr1);
        }
    }
    /* 5: D_4-169 (84 pairs + 0 at index 168); 6: D_4-255 (127 pairs + 0 at index 254) */
    cbs[5].n_codes = 169; cbs[5].tmode = 1; cbs[5].nh = 84;  cbs[5].init_div = 0.90;
    cbs[6].n_codes = 255; cbs[6].tmode = 1; cbs[6].nh = 127; cbs[6].init_div = 1.05;
    for (int i = 0; i < 84; i++)
        for (int k = 0; k < 4; k++) { cbs[5].lut[i][k] = halfd4[i][k]; cbs[5].lut[84+i][k] = (int8_t)(-halfd4[i][k]); }
    for (int i = 0; i < 127; i++)
        for (int k = 0; k < 4; k++) { cbs[6].lut[i][k] = halfd4[i][k]; cbs[6].lut[127+i][k] = (int8_t)(-halfd4[i][k]); }
    /* 7: K-Means-256 (128 pairs); 8: K-Means-255+0 (127 pairs + 0 at 254) */
    cbs[7].n_codes = 256; cbs[7].tmode = 1; cbs[7].nh = 128; cbs[7].init_div = 50.0;
    cbs[8].n_codes = 255; cbs[8].tmode = 1; cbs[8].nh = 127; cbs[8].init_div = 50.0;
    if (!verify_only) {
        int8_t km256[128][4], km255[128][4];
        fit_kmeans_antipodal(128, 0, km256, &cbs[7].init_div);
        fit_kmeans_antipodal(127, 1, km255, &cbs[8].init_div);
        for (int i = 0; i < 128; i++)
            for (int k = 0; k < 4; k++) { cbs[7].lut[i][k] = km256[i][k]; cbs[7].lut[128+i][k] = (int8_t)(-km256[i][k]); }
        for (int i = 0; i < 127; i++)
            for (int k = 0; k < 4; k++) { cbs[8].lut[i][k] = km255[i][k]; cbs[8].lut[127+i][k] = (int8_t)(-km255[i][k]); }
    } else {
        for (int i = 0; i < 128; i++) { cbs[7].lut[i][i&3] = 50; cbs[7].lut[128+i][i&3] = -50; }
        for (int i = 0; i < 127; i++) { cbs[8].lut[i][i&3] = 50; cbs[8].lut[127+i][i&3] = -50; }
    }
    /* 9: 600-cell 2I-241 (2-shell+0); 10: 600-cell 2I-249 (2-shell+0+8 axis) */
    cbs[9].n_codes = 241;  cbs[9].tmode = 2;  cbs[9].init_div = 127.0 / r1_z;
    cbs[10].n_codes = 249; cbs[10].tmode = 3; cbs[10].init_div = 127.0 / r2_9;
    for (int i = 0; i < 60; i++) {
        for (int k = 0; k < 4; k++) {
            int8_t q1  = (int8_t)clamp_i32((int)llround(127.0 * half2i[i].q[k]), -127, 127);
            int8_t q0  = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r1_z) * half2i[i].q[k]), -127, 127);
            int8_t p1  = (int8_t)clamp_i32((int)llround(127.0 * (r1_z / r2_9) * half2i[i].q[k]), -127, 127);
            int8_t p0  = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r2_9) * half2i[i].q[k]), -127, 127);
            cbs[9].lut[i][k] = q0;     cbs[9].lut[60+i][k] = (int8_t)(-q0);
            cbs[9].lut[120+i][k] = q1; cbs[9].lut[180+i][k] = (int8_t)(-q1);
            cbs[10].lut[i][k] = p0;     cbs[10].lut[60+i][k] = (int8_t)(-p0);
            cbs[10].lut[120+i][k] = p1; cbs[10].lut[180+i][k] = (int8_t)(-p1);
        }
    }
    for (int k = 0; k < 4; k++) {
        cbs[10].lut[241 + 2*k][k] =  127;
        cbs[10].lut[242 + 2*k][k] = -127;
    }
    for (int i = 0; i < NCB; i++) cb_finalize(&cbs[i]);

    verify_kernels(cbs, NCB);
    printf("  [OK] 2I (120v, 14,400-pair closure), D_4-255 (127 distinct even-sum pairs+0), all T-LUT & Int4p kernels exact\n");
    if (verify_only) {
        printf("  [OK] --verify passed (skipping benchmark runs)\n");
        return 0;
    }
    printf("  [OK] Gaussian-only chi_4 shells: 2-sh=(%.3f, %.3f), 2-sh+0=(%.3f, %.3f), 2I-249 r2=%.3f\n",
           r0_2, r1_2, r0_z, r1_z, r2_9);

    /* Part A: SQNR audit (1024 x 1024, G in {32, 128}, 3 distributions) */
    const int M = 1024, K = 1024;
    double  *W = (double *)malloc(sizeof(double) * (size_t)M * K);
    double  *W_hat = (double *)malloc(sizeof(double) * (size_t)M * K);
    uint8_t *Wq = (uint8_t *)malloc((size_t)(K / 4) * M);
    uint8_t *Wp = (uint8_t *)malloc((size_t)M * (K / 2));
    float   *wsc = (float *)malloc(sizeof(float) * (size_t)M * (K / 32));
    double  *xd = (double *)malloc(sizeof(double) * K);
    int8_t  *xq = (int8_t *)malloc(sizeof(int8_t) * K);
    float   *xsc = (float *)malloc(sizeof(float) * (K / 32));
    double  *y_ref = (double *)malloc(sizeof(double) * M);
    double  *y_est = (double *)malloc(sizeof(double) * M);
    float   *yf = (float *)malloc(sizeof(float) * M);
    int32_t *acc = (int32_t *)malloc(sizeof(int32_t) * M);
    if (!W || !W_hat || !Wq || !Wp || !wsc || !xd || !xq || !xsc || !y_ref || !y_est || !yf || !acc) {
        fprintf(stderr, "OOM\n"); exit(1);
    }
    uint64_t xrng = 0xCAFEBABEULL;
    for (int j = 0; j < K; j++) xd[j] = randn(&xrng);

    const char *mnames[NCB] = {
        "1.  Scalar Ternary (81 codes)",
        "2a. Scalar Int2-Lloyd (256)",
        "2b. Scalar Int2-Lloyd-255+0 (256)",
        "3a. Random S^3 240 (2-shell)",
        "3b. Random S^3 241 (2-shell+0)",
        "4a. D_4 Lattice (169 pts)",
        "4b. D_4 Lattice (255 pts, full)",
        "5a. 4D K-Means-256 (128 pairs)",
        "5b. 4D K-Means-255+0 (127p+0)",
        "6a. 600-cell 2I-241 (2-shell+0)",
        "6b. 600-cell 2I-249 (2-sh+0+8ax)"
    };
    const char *dnames[3] = {
        "Gaussian N(0, 1) (rotated LLM weights)",
        "Student-t df=3 (heavy-tailed outliers)",
        "Sparse-Laplace (50% exact zeros)"
    };
    const int gs[2] = {32, 128};
    double checksum = 0.0;

    for (int gi = 0; gi < 2; gi++) {
        int G = gs[gi], ng = K / G;
        double scale_bw = 16.0 / (double)G;
        for (int g = 0; g < ng; g++) {
            double mx = 0.0;
            for (int j = 0; j < G; j++) if (fabs(xd[g*G+j]) > mx) mx = fabs(xd[g*G+j]);
            float sf = round_fp16(mx / 127.0);
            xsc[g] = sf;
            for (int j = 0; j < G; j++) xq[g*G+j] = (int8_t)clamp_i32((int)llround(xd[g*G+j] / sf), -127, 127);
        }
        printf("\n================ SQNR AUDIT: G = %d (+%.3f b/w fp16 scale, %dx%d) ================\n",
               G, scale_bw, M, K);
        for (int dist = 0; dist < 3; dist++) {
            gen_weights(W, M, K, dist, 100ULL + (uint64_t)dist * 777ULL);
            for (int r = 0; r < M; r++) {
                double s = 0.0; for (int j = 0; j < K; j++) s += W[r*K+j] * xd[j];
                y_ref[r] = s;
            }
            printf("\n--- Dist: %s ---\n", dnames[dist]);
            printf("%-34s | %7s | %5s | %8s | %8s\n", "Quantizer (uniform int8 LUT)", "eff b/w", "codes", "W SQNR", "Y SQNR");
            printf("----------------------------------------------------------------------------\n");
            for (int mi = 0; mi < NCB; mi++) {
                if      (mi == 0) quant_ternary(W, M, K, G, Wq, wsc, W_hat, &cbs[0]);
                else if (mi == 1) quant_int2_lloyd(W, M, K, G, 0, Wq, wsc, W_hat, &cbs[1]);
                else if (mi == 2) quant_int2_lloyd(W, M, K, G, 1, Wq, wsc, W_hat, &cbs[2]);
                else              quant_cb4_exact(W, M, K, G, &cbs[mi], Wq, wsc, W_hat);
                gemv_tlut(Wq, wsc, &cbs[mi], xq, xsc, M, K, G, yf, acc);
                for (int r = 0; r < M; r++) y_est[r] = (double)yf[r];
                checksum += y_est[0];
                int show_codes = (mi == 0) ? 81 : cbs[mi].n_codes;
                printf("%-34s | %6.3fb | %5d | %6.2f dB | %6.2f dB\n",
                       mnames[mi], 2.0 + scale_bw, show_codes,
                       compute_sqnr(W, W_hat, M * K), compute_sqnr(y_ref, y_est, M));
            }
            quant_int4_packed(W, M, K, G, Wp, wsc, W_hat);
            gemv_int4_packed(Wp, wsc, xq, xsc, M, K, G, yf);
            for (int r = 0; r < M; r++) y_est[r] = (double)yf[r];
            printf("%-34s | %6.3fb | %5s | %6.2f dB | %6.2f dB\n",
                   "7.  Scalar Int4-PACKED (ceiling)", 4.0 + scale_bw, "15^4",
                   compute_sqnr(W, W_hat, M * K), compute_sqnr(y_ref, y_est, M));
        }
    }
    free(W); free(W_hat); free(Wq); free(Wp); free(wsc); free(xd); free(xq); free(xsc); free(y_ref); free(y_est); free(yf); free(acc);

    /* Part B: Cache-busting GEMV speed sweep (G = 128) */
    printf("\n================ CACHE-BUSTING GEMV SPEED SWEEP (G = 128, single core) ================\n");
    CB4 cbs_spd[5] = { cbs[1], cbs[6], cbs[7], cbs[9], cbs[10] };
    const char *names_spd[5] = {
        "Int2-Lloyd 0-mul T256 LUT (2.125 b/w)",
        "D_4-255    0-mul T255 LUT (2.125 b/w)",
        "KMeans-256 0-mul T256 LUT (2.125 b/w)",
        "2I-241     0-mul T241 LUT (2.125 b/w)",
        "2I-249     0-mul T249 LUT (2.125 b/w)"
    };
    bench_gemv_size(1024, 1024, 128, 200, cbs_spd, names_spd, 5, &checksum);
    bench_gemv_size(4096, 4096, 128,  40, cbs_spd, names_spd, 5, &checksum);
    bench_gemv_size(8192, 8192, 128,  10, cbs_spd, names_spd, 5, &checksum);
    printf("\n(chk=%.3e)\n", checksum);
    return 0;
}
