/*
 * bench4_600cell_quant.c
 *
 * Pure-C99, zero-dependency benchmark of the 4D regular 600-cell (binary
 * icosahedral group 2I subset SU(2) ~= S^3, 120 vertices; 2I/{+-1} ~= A_5)
 * as an ultra-low-bit (~2.00 b/w) vector quantizer & 0-mul LUT-GEMV kernel.
 *
 * Honest steelman comparisons (all billed with fp16-rounded per-group scales):
 *   - Scalar Ternary {-1, 0, +1}       (1.58 b/w entropy / 2.00 b/w packed)
 *   - Scalar Int2-Sym {-3,-1,+1,+3}    (2.00 b/w)
 *   - Scalar Int2-Lloyd (1D Max-Lloyd) (2.00 b/w)
 *   - Scalar Int4-Sym (16-level)       (4.00 b/w reference ceiling)
 *   - Random S^3 240 (2-shell, 120 dir)(2.00 b/w — control for 2I symmetry!)
 *   - D_4 lattice (169 pts, ||x||^2<=8)(2.00 b/w — densest 4D sphere packing!)
 *   - 600-cell 2I (1-shell, 120)       (1.75 b/w packed / 2.00 b/w byte-aligned)
 *   - 600-cell 2I (2-shell, 240)       (2.00 b/w exact, 1 byte / 4 weights)
 *   - 600-cell 2I (2-shell+0, 241)     (2.00 b/w exact, adds exact zero block)
 *
 * Tested on 3 weight distributions (M = 1024, K = 1024, group G in {32, 128}):
 *   A. Gaussian N(0, 1)                (like Hadamard-rotated LLM weights)
 *   B. Heavy-tailed Student-t (df = 3) (like raw un-rotated LLM weights)
 *   C. Sparse-Laplace (50% zero)       (like pruned weights)
 *
 * Note:
 *   - GEMV timing gives ALL 2-bit quantizers (Int2-Lloyd, D_4-169, 2I-120/240/241)
 *     the exact same pure-integer 0-mul precomputed T-LUT inner loop over
 *     tile-major W[K/4][M] so speed comparisons are strictly apples-to-apples,
 *     plus reports an int8 dot-product kernel for 2I-240 and an FP32 baseline.
 *   - Pass --verify to run only the exact 120-vertex 2I Hamilton group closure
 *     and D_4 shell-count assertions.
 *
 * Portable across macOS (Apple Silicon / Intel) and Linux:
 *   cc -O3 -std=c99 -Wall -Wextra -Werror -o bench4_600cell_quant bench4_600cell_quant.c -lm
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

/* Round a positive double to IEEE-754 binary16 (fp16) precision for honest scale billing */
static float round_fp16(double v) {
    if (!(v > 0.0)) return 0.0f;
    if (v > 65504.0) return 65504.0f;
    if (v < 5.960464477539063e-8) return 0.0f;
    int exp2;
    double m = frexp(v, &exp2); /* m in [0.5, 1.0), v = m * 2^exp2 */
    int e = exp2 - 1;
    if (e >= -14) {
        double q = floor(m * 2048.0 + 0.5) / 2048.0;
        return (float)ldexp(q, exp2);
    }
    double step = ldexp(1.0, -24);
    return (float)(floor(v / step + 0.5) * step);
}

/* =========================================================================
 * 1. Exact 120-Vertex 600-Cell (Binary Icosahedral Group 2I) + Verification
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
    /* 8 axis vertices */
    for (int i = 0; i < 4; i++) {
        for (int s = -1; s <= 1; s += 2) {
            Q4 v = {{0, 0, 0, 0}};
            v.q[i] = (double)s;
            full[n++] = v;
        }
    }
    /* 16 hypercube vertices */
    for (int m = 0; m < 16; m++) {
        Q4 v;
        for (int i = 0; i < 4; i++) v.q[i] = ((m >> i) & 1) ? 0.5 : -0.5;
        full[n++] = v;
    }
    /* 96 golden-ratio vertices: all 12 even permutations of (+-phi/2, +-1/2, +-1/(2*phi), 0) */
    const double base[4] = {0.5 * phi, 0.5, 0.5 * iphi, 0.0};
    for (int p0 = 0; p0 < 4; p0++)
    for (int p1 = 0; p1 < 4; p1++) if (p1 != p0)
    for (int p2 = 0; p2 < 4; p2++) if (p2 != p0 && p2 != p1)
    for (int p3 = 0; p3 < 4; p3++) if (p3 != p0 && p3 != p1 && p3 != p2) {
        int inv = (p0>p1)+(p0>p2)+(p0>p3)+(p1>p2)+(p1>p3)+(p2>p3);
        if (inv & 1) continue;
        int p[4] = {p0, p1, p2, p3};
        for (int sm = 0; sm < 8; sm++) {
            Q4 v;
            int sb = 0;
            for (int i = 0; i < 4; i++) {
                double val = base[p[i]];
                if (val > 0.0) {
                    if ((sm >> sb) & 1) val = -val;
                    sb++;
                }
                v.q[i] = val;
            }
            full[n++] = v;
        }
    }
    if (n != 120) { fprintf(stderr, "Bad 600-cell count %d\n", n); exit(1); }

    /* Verify unit norms, distinctness, max dot == phi/2, 12 nearest neighbors, and exact 2I closure */
    double max_dot = -2.0;
    for (int i = 0; i < 120; i++) {
        if (fabs(q_dot(full[i], full[i]) - 1.0) > 1e-12) {
            fprintf(stderr, "Non-unit 600-cell vertex %d\n", i); exit(1);
        }
        int nn = 0;
        for (int j = 0; j < 120; j++) {
            if (i == j) continue;
            double d = q_dot(full[i], full[j]);
            if (d > max_dot) max_dot = d;
            if (fabs(d - 0.5 * phi) < 1e-9) nn++;
            if (d > 1.0 - 1e-9) { fprintf(stderr, "Duplicate 600-cell vertex\n"); exit(1); }
        }
        if (nn != 12) { fprintf(stderr, "Expected 12 nearest neighbors, got %d\n", nn); exit(1); }
    }
    if (fabs(max_dot - 0.5 * phi) > 1e-9) {
        fprintf(stderr, "Bad max_dot %.9f\n", max_dot); exit(1);
    }
    for (int i = 0; i < 120; i++) {
        for (int j = 0; j < 120; j++) {
            Q4 prod = q_mul(full[i], full[j]);
            int found = 0;
            for (int k = 0; k < 120; k++) {
                if (q_dot(prod, full[k]) > 1.0 - 1e-12) { found = 1; break; }
            }
            if (!found) { fprintf(stderr, "2I closure failed at (%d,%d)\n", i, j); exit(1); }
        }
    }
    /* Partition into 60 canonical antipodal representatives */
    int nh = 0;
    for (int i = 0; i < 120; i++) if (q_canon_pos(full[i])) half[nh++] = full[i];
    if (nh != 60) { fprintf(stderr, "Bad antipodal half count %d\n", nh); exit(1); }
}

/* Exact D_4 lattice ball ||x||^2 <= 8: 1 + 24 + 24 + 96 + 24 = 169 integer points */
static void build_d4_half(int8_t half[84][4]) {
    int n = 0;
    int cnt_r2[9];
    memset(cnt_r2, 0, sizeof(cnt_r2));
    for (int a = -2; a <= 2; a++)
    for (int b = -2; b <= 2; b++)
    for (int c = -2; c <= 2; c++)
    for (int d = -2; d <= 2; d++) {
        if ((a + b + c + d) & 1) continue;
        int r2 = a*a + b*b + c*c + d*d;
        if (r2 > 8) continue;
        cnt_r2[r2]++;
        if (r2 == 0) continue;
        Q4 v = {{a, b, c, d}};
        if (q_canon_pos(v)) {
            half[n][0] = (int8_t)a; half[n][1] = (int8_t)b;
            half[n][2] = (int8_t)c; half[n][3] = (int8_t)d;
            n++;
        }
    }
    if (n != 84 || cnt_r2[0] != 1 || cnt_r2[2] != 24 || cnt_r2[4] != 24 || cnt_r2[6] != 96 || cnt_r2[8] != 24) {
        fprintf(stderr, "Bad D4 counts: n=%d (%d,%d,%d,%d,%d)\n",
                n, cnt_r2[0], cnt_r2[2], cnt_r2[4], cnt_r2[6], cnt_r2[8]);
        exit(1);
    }
}

static void build_random_s3_half(Q4 half[60], uint64_t seed) {
    uint64_t rng = seed ^ 0x13579BDFULL;
    for (int i = 0; i < 60; i++) {
        Q4 v;
        double n2 = 0.0;
        for (int k = 0; k < 4; k++) { v.q[k] = randn(&rng); n2 += v.q[k] * v.q[k]; }
        double inv = 1.0 / sqrt(n2);
        for (int k = 0; k < 4; k++) v.q[k] *= inv;
        half[i] = v;
    }
}

/* =========================================================================
 * 2. Calibration: Optimal 1D Lloyd-Max Radii for 4D Spherical Shells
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
            double d0 = (r - r0) * (r - r0);
            double d1 = (r - r1) * (r - r1);
            if (with_zero && r * r < d0 && r * r < d1) continue;
            if (d0 <= d1) { s0 += r; c0++; } else { s1 += r; c1++; }
        }
        if (c0 > 0) r0 = s0 / c0;
        if (c1 > 0) r1 = s1 / c1;
    }
    *out_r0 = r0;
    *out_r1 = r1;
    free(rad);
}

/* =========================================================================
 * 3. Distributions & Packed 4D Integer Codebooks (0..255 -> 4 x int8)
 * ========================================================================= */
static void gen_weights(double *W, int M, int K, int dist, uint64_t seed) {
    uint64_t rng = seed;
    int N = M * K;
    for (int i = 0; i < N; i++) {
        if (dist == 0) {
            /* Standard Gaussian N(0, 1) */
            W[i] = randn(&rng);
        } else if (dist == 1) {
            /* Heavy-tailed Student-t (df = 3), unit-variance scaled */
            double z = randn(&rng);
            double c1 = randn(&rng), c2 = randn(&rng), c3 = randn(&rng);
            double chi = sqrt((c1*c1 + c2*c2 + c3*c3) / 3.0);
            if (chi < 1e-3) chi = 1e-3;
            W[i] = (z / chi) / sqrt(3.0);
        } else {
            /* Sparse-Laplace: 50% exact zero, 50% Laplace(0, 1/sqrt(2)) */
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

/* Quantize 4D-block codebook into int8_t[256][4] + float dequant scale helper */
typedef struct {
    int8_t lut[256][4];
    int    n_codes;
    double init_div; /* initial divisor: s = group_rms / init_div */
} CB4;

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

/* Pack quantized 1-byte/4-weight matrix into tile-major Wq[K/4 * M] + fp16 scales sc[M * (K/G)] */
static void quant_scalar_4w(
    const double *W, int M, int K, int G, int mode, /* 0=tern, 1=int2-sym, 2=int2-lloyd */
    uint8_t *Wq, float *sc, double *W_hat, const CB4 *cb
) {
    /* Levels in int8 units (matches cb->lut for exact consistency!) */
    const double lev_t[3]  = {-1.0, 0.0, 1.0};
    const double lev_s[4]  = {-127.0, -42.0, 42.0, 127.0};
    const double lev_l[4]  = {-127.0, -38.0, 38.0, 127.0}; /* exact ratio 0.4528/1.5104 = 0.2998 */
    const int ng = K / G;
    const int nb_g = G / 4;
    for (int r = 0; r < M; r++) {
        const double *wr = &W[r * K];
        double *whr = &W_hat[r * K];
        for (int g = 0; g < ng; g++) {
            const double *wg = &wr[g * G];
            double s2 = 0.0;
            for (int j = 0; j < G; j++) s2 += wg[j] * wg[j];
            double rms = sqrt(s2 / (double)G);
            if (rms < 1e-8) rms = 1e-8;
            double s = (mode == 0) ? (rms * 1.15) : (rms / cb->init_div);
            for (int it = 0; it < 2; it++) {
                double num = 0.0, den = 0.0;
                for (int j = 0; j < G; j++) {
                    double u = wg[j] / s, qv;
                    if (mode == 0) {
                        qv = (u > 0.5) ? 1.0 : ((u < -0.5) ? -1.0 : 0.0);
                    } else {
                        const double *lv = (mode == 1) ? lev_s : lev_l;
                        double thr = 0.5 * (lv[2] + lv[3]);
                        if (u < -thr) qv = lv[0];
                        else if (u < 0.0) qv = lv[1];
                        else if (u < thr) qv = lv[2];
                        else qv = lv[3];
                    }
                    num += wg[j] * qv; den += qv * qv;
                }
                if (den > 1e-12 && num > 0.0) s = num / den;
            }
            float sf = round_fp16(s);
            sc[r * ng + g] = sf;
            double sd = (double)sf;
            if (sd < 1e-12) sd = 1e-12;
            for (int t = 0; t < nb_g; t++) {
                uint8_t code = 0;
                for (int k = 0; k < 4; k++) {
                    double u = wg[t * 4 + k] / sd;
                    int idx;
                    if (mode == 0) {
                        idx = (u > 0.5) ? 2 : ((u < -0.5) ? 0 : 1);
                        whr[g * G + t * 4 + k] = lev_t[idx] * sd;
                    } else {
                        const double *lv = (mode == 1) ? lev_s : lev_l;
                        double thr = 0.5 * (lv[2] + lv[3]);
                        idx = (u < -thr) ? 0 : ((u < 0.0) ? 1 : ((u < thr) ? 2 : 3));
                        whr[g * G + t * 4 + k] = lv[idx] * sd;
                    }
                    code |= (uint8_t)(idx << (2 * k));
                }
                Wq[(g * nb_g + t) * M + r] = code;
            }
        }
    }
}

static void quant_int4(
    const double *W, int M, int K, int G,
    int8_t *Wq4, float *sc, double *W_hat
) {
    const int ng = K / G;
    for (int r = 0; r < M; r++) {
        for (int g = 0; g < ng; g++) {
            const double *wg = &W[r * K + g * G];
            double mx = 0.0;
            for (int j = 0; j < G; j++) if (fabs(wg[j]) > mx) mx = fabs(wg[j]);
            float sf = round_fp16(mx / 7.0);
            sc[r * ng + g] = sf;
            double sd = (double)sf;
            if (sd < 1e-12) sd = 1e-12;
            for (int j = 0; j < G; j++) {
                int q = clamp_i32((int)llround(wg[j] / sd), -7, 7);
                Wq4[r * K + g * G + j] = (int8_t)q;
                W_hat[r * K + g * G + j] = (double)q * sd;
            }
        }
    }
}

static void quant_sph_4w(
    const double *W, int M, int K, int G,
    const Q4 half[60], int n_shells, int with_zero, double r_ratio,
    uint8_t *Wq, float *sc, double *W_hat, const CB4 *cb
) {
    /* Fast antipodal encoding: 60 dot products per 4D block, then sign + shell + optional zero */
    const double c0 = (n_shells == 1) ? 127.0 : (double)llround(127.0 * r_ratio);
    const double c1 = 127.0;
    const int ng = K / G;
    const int nb_g = G / 4;
    for (int r = 0; r < M; r++) {
        const double *wr = &W[r * K];
        double *whr = &W_hat[r * K];
        for (int g = 0; g < ng; g++) {
            const double *wg = &wr[g * G];
            double s2 = 0.0;
            for (int j = 0; j < G; j++) s2 += wg[j] * wg[j];
            double rms = sqrt(s2 / (double)G);
            if (rms < 1e-8) rms = 1e-8;
            /* Precompute best antipodal direction index (0..59), sign, and dot for each 4D block */
            uint8_t bdir[32]; /* G <= 128 -> nb_g <= 32 */
            uint8_t bsgn[32];
            double  bdot[32];
            double  bn2[32];
            for (int t = 0; t < nb_g; t++) {
                double w0 = wg[t*4], w1 = wg[t*4+1], w2 = wg[t*4+2], w3 = wg[t*4+3];
                bn2[t] = w0*w0 + w1*w1 + w2*w2 + w3*w3;
                int bi = 0; double ba = -1.0, bd = 0.0;
                for (int i = 0; i < 60; i++) {
                    double d = w0*half[i].q[0] + w1*half[i].q[1] + w2*half[i].q[2] + w3*half[i].q[3];
                    double ad = fabs(d);
                    if (ad > ba) { ba = ad; bd = d; bi = i; }
                }
                bdir[t] = (uint8_t)bi;
                bsgn[t] = (bd < 0.0) ? 1u : 0u;
                bdot[t] = ba;
            }
            double s = rms / cb->init_div;
            for (int it = 0; it < 2; it++) {
                double num = 0.0, den = 0.0;
                for (int t = 0; t < nb_g; t++) {
                    int code;
                    if (n_shells == 1) {
                        code = bdir[t] + (bsgn[t] ? 60 : 0);
                    } else {
                        /* Minimize ||w - s * rad * dir||^2 = bn2 - 2*s*rad*bdot + s^2*rad^2 */
                        double e0 = -2.0 * s * c0 * bdot[t] + s * s * c0 * c0;
                        double e1 = -2.0 * s * c1 * bdot[t] + s * s * c1 * c1;
                        if (with_zero && 0.0 < e0 && 0.0 < e1) code = 240;
                        else if (e0 <= e1) code = bdir[t] + (bsgn[t] ? 60 : 0);
                        else               code = 120 + bdir[t] + (bsgn[t] ? 60 : 0);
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
                int code;
                if (n_shells == 1) {
                    code = bdir[t] + (bsgn[t] ? 60 : 0);
                } else {
                    double e0 = -2.0 * sd * c0 * bdot[t] + sd * sd * c0 * c0;
                    double e1 = -2.0 * sd * c1 * bdot[t] + sd * sd * c1 * c1;
                    if (with_zero && 0.0 < e0 && 0.0 < e1) code = 240;
                    else if (e0 <= e1) code = bdir[t] + (bsgn[t] ? 60 : 0);
                    else               code = 120 + bdir[t] + (bsgn[t] ? 60 : 0);
                }
                (void)bn2[t];
                Wq[(g * nb_g + t) * M + r] = (uint8_t)code;
                const int8_t *q = cb->lut[code];
                for (int k = 0; k < 4; k++) whr[g*G + t*4 + k] = (double)q[k] * sd;
            }
        }
    }
}

static void quant_d4_169(
    const double *W, int M, int K, int G,
    const int8_t half[84][4],
    uint8_t *Wq, float *sc, double *W_hat, const CB4 *cb
) {
    /* Codes: 0 = (0,0,0,0), 1..84 = +half, 85..168 = -half */
    double hn2[84];
    for (int i = 0; i < 84; i++) {
        hn2[i] = (double)(half[i][0]*half[i][0] + half[i][1]*half[i][1] +
                          half[i][2]*half[i][2] + half[i][3]*half[i][3]);
    }
    const int ng = K / G;
    const int nb_g = G / 4;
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
                    double w0 = wg[t*4], w1 = wg[t*4+1], w2 = wg[t*4+2], w3 = wg[t*4+3];
                    double best_e = 0.0; int code = 0;
                    for (int i = 0; i < 84; i++) {
                        double d = w0*half[i][0] + w1*half[i][1] + w2*half[i][2] + w3*half[i][3];
                        double e = -2.0 * s * fabs(d) + s * s * hn2[i];
                        if (e < best_e) { best_e = e; code = (d >= 0.0) ? (1 + i) : (85 + i); }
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
                double w0 = wg[t*4], w1 = wg[t*4+1], w2 = wg[t*4+2], w3 = wg[t*4+3];
                double best_e = 0.0; int code = 0;
                for (int i = 0; i < 84; i++) {
                    double d = w0*half[i][0] + w1*half[i][1] + w2*half[i][2] + w3*half[i][3];
                    double e = -2.0 * sd * fabs(d) + sd * sd * hn2[i];
                    if (e < best_e) { best_e = e; code = (d >= 0.0) ? (1 + i) : (85 + i); }
                }
                Wq[(g * nb_g + t) * M + r] = (uint8_t)code;
                const int8_t *q = cb->lut[code];
                for (int k = 0; k < 4; k++) whr[g*G + t*4 + k] = (double)q[k] * sd;
            }
        }
    }
}

/* =========================================================================
 * 4. Pure-Integer GEMV Kernels (0-mul T-LUT vs int8 dot vs FP32 ref)
 * ========================================================================= */
static void gemv_tlut(
    const uint8_t *Wq, const float *wsc, const CB4 *cb,
    const int8_t *xq, const float *xsc, int M, int K, int G,
    float *y, int32_t *acc, int n_half_sym, int n_shells
) {
    const int ng = K / G;
    const int nb_g = G / 4;
    memset(y, 0, sizeof(float) * (size_t)M);
    int32_t T[256];
    for (int g = 0; g < ng; g++) {
        memset(acc, 0, sizeof(int32_t) * (size_t)M);
        for (int t = 0; t < nb_g; t++) {
            int col = g * G + t * 4;
            int32_t x0 = xq[col], x1 = xq[col+1], x2 = xq[col+2], x3 = xq[col+3];
            if (n_half_sym > 0 && n_shells == 2) {
                for (int i = 0; i < n_half_sym; i++) {
                    const int8_t *q0 = cb->lut[i];
                    int32_t v0 = q0[0]*x0 + q0[1]*x1 + q0[2]*x2 + q0[3]*x3;
                    T[i] = v0; T[i + n_half_sym] = -v0;
                    const int8_t *q1 = cb->lut[2*n_half_sym + i];
                    int32_t v1 = q1[0]*x0 + q1[1]*x1 + q1[2]*x2 + q1[3]*x3;
                    T[2*n_half_sym + i] = v1; T[3*n_half_sym + i] = -v1;
                }
                T[4 * n_half_sym] = 0;
            } else if (n_half_sym > 0 && n_shells == 1) {
                for (int i = 0; i < n_half_sym; i++) {
                    const int8_t *q0 = cb->lut[i];
                    int32_t v0 = q0[0]*x0 + q0[1]*x1 + q0[2]*x2 + q0[3]*x3;
                    T[i] = v0; T[i + n_half_sym] = -v0;
                }
            } else {
                for (int i = 0; i < cb->n_codes; i++) {
                    const int8_t *q = cb->lut[i];
                    T[i] = q[0]*x0 + q[1]*x1 + q[2]*x2 + q[3]*x3;
                }
            }
            const uint8_t *wp = &Wq[(g * nb_g + t) * M];
            for (int r = 0; r < M; r++) acc[r] += T[wp[r]];
        }
        float xs = xsc[g];
        for (int r = 0; r < M; r++) y[r] += (float)acc[r] * wsc[r * ng + g] * xs;
    }
}

static void gemv_int8_dot(
    const uint8_t *Wq_rm, const float *wsc, const CB4 *cb,
    const int8_t *xq, const float *xsc, int M, int K, int G, float *y
) {
    const int ng = K / G;
    const int nb_g = G / 4;
    for (int r = 0; r < M; r++) {
        float sum = 0.0f;
        const uint8_t *wr = &Wq_rm[r * (K / 4)];
        for (int g = 0; g < ng; g++) {
            int32_t a = 0;
            for (int t = 0; t < nb_g; t++) {
                const int8_t *q = cb->lut[wr[g * nb_g + t]];
                int col = g * G + t * 4;
                a += q[0]*xq[col] + q[1]*xq[col+1] + q[2]*xq[col+2] + q[3]*xq[col+3];
            }
            sum += (float)a * wsc[r * ng + g] * xsc[g];
        }
        y[r] = sum;
    }
}

static void gemv_int4(
    const int8_t *Wq4, const float *wsc,
    const int8_t *xq, const float *xsc, int M, int K, int G, float *y
) {
    const int ng = K / G;
    for (int r = 0; r < M; r++) {
        float sum = 0.0f;
        const int8_t *wr = &Wq4[r * K];
        for (int g = 0; g < ng; g++) {
            int32_t a = 0;
            for (int j = 0; j < G; j++) a += (int32_t)wr[g*G+j] * (int32_t)xq[g*G+j];
            sum += (float)a * wsc[r * ng + g] * xsc[g];
        }
        y[r] = sum;
    }
}

static void gemv_fp32(const float *Wf, const float *xf, int M, int K, float *y) {
    for (int r = 0; r < M; r++) {
        float s = 0.0f;
        const float *wr = &Wf[r * K];
        for (int j = 0; j < K; j++) s += wr[j] * xf[j];
        y[r] = s;
    }
}

int main(int argc, char **argv) {
    printf("BENCH 4: 4D 600-Cell (2I) Lattice Quantizer vs. Int2-Lloyd, D_4, & Random S^3 (C99, 0 deps)\n");
    Q4 full2i[120], half2i[60], halfrnd[60];
    int8_t halfd4[84][4];
    build_600cell(full2i, half2i);
    build_d4_half(halfd4);
    printf("  [OK] 600-cell (2I): 120 unit vertices, 12 NN each, max_dot=phi/2, exact 14,400-pair group closure\n");
    printf("  [OK] D_4 ball (||x||^2<=8): 169 exact integer points (1 + 24 + 24 + 96 + 24)\n");
    if (argc > 1 && strcmp(argv[1], "--verify") == 0) {
        printf("  [OK] --verify passed (skipping benchmark runs)\n");
        return 0;
    }

    build_random_s3_half(halfrnd, 2026ULL);
    double r0_2, r1_2, r0_z, r1_z;
    fit_2shell_radii(0, &r0_2, &r1_2);
    fit_2shell_radii(1, &r0_z, &r1_z);
    printf("  [OK] Calibrated chi_4 Lloyd-Max shells: 2-shell=(%.3f, %.3f), 2-shell+0=(%.3f, %.3f)\n",
           r0_2, r1_2, r0_z, r1_z);

    /* Build all packed 4D int8 codebooks */
    CB4 cb_tern, cb_i2s, cb_i2l, cb_d4, cb_rnd, cb_2i1, cb_2i2, cb_2iz;
    memset(&cb_tern, 0, sizeof(cb_tern)); cb_tern.n_codes = 256; cb_tern.init_div = 0.87;
    memset(&cb_i2s,  0, sizeof(cb_i2s));  cb_i2s.n_codes  = 256; cb_i2s.init_div  = 84.0;
    memset(&cb_i2l,  0, sizeof(cb_i2l));  cb_i2l.n_codes  = 256; cb_i2l.init_div  = 84.0;
    const int8_t lt[4] = {-1, 0, 1, 0};
    const int8_t ls[4] = {-127, -42, 42, 127};
    const int8_t ll[4] = {-127, -38, 38, 127};
    for (int c = 0; c < 256; c++) {
        for (int k = 0; k < 4; k++) {
            int idx = (c >> (2 * k)) & 3;
            cb_tern.lut[c][k] = lt[idx];
            cb_i2s.lut[c][k]  = ls[idx];
            cb_i2l.lut[c][k]  = ll[idx];
        }
    }
    memset(&cb_d4, 0, sizeof(cb_d4)); cb_d4.n_codes = 169; cb_d4.init_div = 0.90;
    for (int i = 0; i < 84; i++) {
        for (int k = 0; k < 4; k++) {
            cb_d4.lut[1 + i][k]  = halfd4[i][k];
            cb_d4.lut[85 + i][k] = (int8_t)(-halfd4[i][k]);
        }
    }
    /* Spherical codebooks */
    memset(&cb_rnd, 0, sizeof(cb_rnd)); cb_rnd.n_codes = 240; cb_rnd.init_div = 127.0 / r1_2;
    memset(&cb_2i1, 0, sizeof(cb_2i1)); cb_2i1.n_codes = 120; cb_2i1.init_div = 127.0 / 1.88;
    memset(&cb_2i2, 0, sizeof(cb_2i2)); cb_2i2.n_codes = 240; cb_2i2.init_div = 127.0 / r1_2;
    memset(&cb_2iz, 0, sizeof(cb_2iz)); cb_2iz.n_codes = 241; cb_2iz.init_div = 127.0 / r1_z;
    for (int i = 0; i < 60; i++) {
        for (int k = 0; k < 4; k++) {
            int8_t q1 = (int8_t)clamp_i32((int)llround(127.0 * half2i[i].q[k]), -127, 127);
            int8_t q0 = (int8_t)clamp_i32((int)llround(127.0 * (r0_2 / r1_2) * half2i[i].q[k]), -127, 127);
            int8_t qz = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r1_z) * half2i[i].q[k]), -127, 127);
            int8_t qr1 = (int8_t)clamp_i32((int)llround(127.0 * halfrnd[i].q[k]), -127, 127);
            int8_t qr0 = (int8_t)clamp_i32((int)llround(127.0 * (r0_2 / r1_2) * halfrnd[i].q[k]), -127, 127);
            cb_2i1.lut[i][k] = q1;      cb_2i1.lut[60+i][k] = (int8_t)(-q1);
            cb_2i2.lut[i][k] = q0;      cb_2i2.lut[60+i][k] = (int8_t)(-q0);
            cb_2i2.lut[120+i][k] = q1;  cb_2i2.lut[180+i][k] = (int8_t)(-q1);
            cb_2iz.lut[i][k] = qz;      cb_2iz.lut[60+i][k] = (int8_t)(-qz);
            cb_2iz.lut[120+i][k] = q1;  cb_2iz.lut[180+i][k] = (int8_t)(-q1);
            cb_rnd.lut[i][k] = qr0;     cb_rnd.lut[60+i][k] = (int8_t)(-qr0);
            cb_rnd.lut[120+i][k] = qr1; cb_rnd.lut[180+i][k] = (int8_t)(-qr1);
        }
    }

    const int M = 1024, K = 1024;
    double *W = (double *)malloc(sizeof(double) * (size_t)M * K);
    double *W_hat = (double *)malloc(sizeof(double) * (size_t)M * K);
    float  *Wf = (float *)malloc(sizeof(float) * (size_t)M * K);
    uint8_t *Wq = (uint8_t *)malloc((size_t)(K / 4) * M);
    uint8_t *Wq_rm = (uint8_t *)malloc((size_t)(K / 4) * M);
    int8_t  *Wq4 = (int8_t *)malloc((size_t)M * K);
    float   *wsc = (float *)malloc(sizeof(float) * (size_t)M * (K / 32));
    double  *xd = (double *)malloc(sizeof(double) * K);
    float   *xf = (float *)malloc(sizeof(float) * K);
    int8_t  *xq = (int8_t *)malloc(sizeof(int8_t) * K);
    float   *xsc = (float *)malloc(sizeof(float) * (K / 32));
    double  *y_ref = (double *)malloc(sizeof(double) * M);
    double  *y_est = (double *)malloc(sizeof(double) * M);
    float   *yf = (float *)malloc(sizeof(float) * M);
    int32_t *acc = (int32_t *)malloc(sizeof(int32_t) * M);
    if (!W || !W_hat || !Wf || !Wq || !Wq_rm || !Wq4 || !wsc || !xd || !xf || !xq || !xsc || !y_ref || !y_est || !yf || !acc) {
        fprintf(stderr, "OOM\n"); exit(1);
    }

    uint64_t xrng = 0xCAFEBABEULL;
    for (int j = 0; j < K; j++) { xd[j] = randn(&xrng); xf[j] = (float)xd[j]; }

    const char *dnames[3] = {
        "Gaussian N(0, 1) (rotated LLM weights)",
        "Student-t df=3 (heavy-tailed outliers)",
        "Sparse-Laplace (50% exact zeros)"
    };
    const int gs[2] = {32, 128};
    double checksum = 0.0;

    for (int gi = 0; gi < 2; gi++) {
        int G = gs[gi];
        int ng = K / G;
        double scale_bw = 16.0 / (double)G;
        for (int g = 0; g < ng; g++) {
            double mx = 0.0;
            for (int j = 0; j < G; j++) if (fabs(xd[g*G+j]) > mx) mx = fabs(xd[g*G+j]);
            float sf = round_fp16(mx / 127.0);
            xsc[g] = sf;
            for (int j = 0; j < G; j++) xq[g*G+j] = (int8_t)clamp_i32((int)llround(xd[g*G+j] / sf), -127, 127);
        }
        printf("\n================ GROUP SIZE G = %d (fp16 scale overhead = +%.3f b/w, %dx%d) ================\n",
               G, scale_bw, M, K);
        for (int dist = 0; dist < 3; dist++) {
            gen_weights(W, M, K, dist, 100ULL + (uint64_t)dist * 777ULL);
            for (int i = 0; i < M * K; i++) Wf[i] = (float)W[i];
            for (int r = 0; r < M; r++) {
                double s = 0.0;
                for (int j = 0; j < K; j++) s += W[r*K+j] * xd[j];
                y_ref[r] = s;
            }
            printf("\n--- Dist: %s ---\n", dnames[dist]);
            printf("%-34s | %7s | %8s | %8s\n", "Quantizer (W*x uses int8 acts)", "eff b/w", "W SQNR", "Y SQNR");
            printf("---------------------------------------------------------------------\n");

            for (int mi = 0; mi < 9; mi++) {
                const char *nm = "";
                double bw = 2.0 + scale_bw;
                if (mi == 0) {
                    nm = "1.  Scalar Ternary {-1,0,+1}";
                    quant_scalar_4w(W, M, K, G, 0, Wq, wsc, W_hat, &cb_tern);
                    gemv_tlut(Wq, wsc, &cb_tern, xq, xsc, M, K, G, yf, acc, 0, 0);
                } else if (mi == 1) {
                    nm = "2.  Scalar Int2-Sym {-3,-1,+1,+3}";
                    quant_scalar_4w(W, M, K, G, 1, Wq, wsc, W_hat, &cb_i2s);
                    gemv_tlut(Wq, wsc, &cb_i2s, xq, xsc, M, K, G, yf, acc, 0, 0);
                } else if (mi == 2) {
                    nm = "3.  Scalar Int2-Lloyd (1D opt)";
                    quant_scalar_4w(W, M, K, G, 2, Wq, wsc, W_hat, &cb_i2l);
                    gemv_tlut(Wq, wsc, &cb_i2l, xq, xsc, M, K, G, yf, acc, 0, 0);
                } else if (mi == 3) {
                    nm = "4.  Scalar Int4-Sym (ceiling)";
                    bw = 4.0 + scale_bw;
                    quant_int4(W, M, K, G, Wq4, wsc, W_hat);
                    gemv_int4(Wq4, wsc, xq, xsc, M, K, G, yf);
                } else if (mi == 4) {
                    nm = "5.  Random S^3 240 (2-shell ctrl)";
                    quant_sph_4w(W, M, K, G, halfrnd, 2, 0, r0_2 / r1_2, Wq, wsc, W_hat, &cb_rnd);
                    gemv_tlut(Wq, wsc, &cb_rnd, xq, xsc, M, K, G, yf, acc, 60, 2);
                } else if (mi == 5) {
                    nm = "6.  D_4 Lattice (169 int pts)";
                    quant_d4_169(W, M, K, G, halfd4, Wq, wsc, W_hat, &cb_d4);
                    gemv_tlut(Wq, wsc, &cb_d4, xq, xsc, M, K, G, yf, acc, 0, 0);
                } else if (mi == 6) {
                    nm = "7a. 600-cell 2I (1-shell, 120)";
                    bw = 1.75 + scale_bw; /* 7-bit packed; 2.00 + scale_bw if byte-aligned */
                    quant_sph_4w(W, M, K, G, half2i, 1, 0, 1.0, Wq, wsc, W_hat, &cb_2i1);
                    gemv_tlut(Wq, wsc, &cb_2i1, xq, xsc, M, K, G, yf, acc, 60, 1);
                } else if (mi == 7) {
                    nm = "7b. 600-cell 2I (2-shell, 240)";
                    quant_sph_4w(W, M, K, G, half2i, 2, 0, r0_2 / r1_2, Wq, wsc, W_hat, &cb_2i2);
                    gemv_tlut(Wq, wsc, &cb_2i2, xq, xsc, M, K, G, yf, acc, 60, 2);
                } else {
                    nm = "7c. 600-cell 2I (2-shell+0, 241)";
                    quant_sph_4w(W, M, K, G, half2i, 2, 1, r0_z / r1_z, Wq, wsc, W_hat, &cb_2iz);
                    gemv_tlut(Wq, wsc, &cb_2iz, xq, xsc, M, K, G, yf, acc, 60, 2);
                }
                for (int r = 0; r < M; r++) y_est[r] = (double)yf[r];
                checksum += y_est[0];
                printf("%-34s | %6.3fb | %6.2f dB | %6.2f dB\n",
                       nm, bw, compute_sqnr(W, W_hat, M * K), compute_sqnr(y_ref, y_est, M));
            }
        }
    }

    /* GEMV microbenchmark (1024 x 1024, G = 128, 300 iterations after warmup) */
    const int G = 128, ITERS = 300;
    gen_weights(W, M, K, 0, 100ULL);
    for (int i = 0; i < M * K; i++) Wf[i] = (float)W[i];
    for (int g = 0; g < K / G; g++) {
        double mx = 0.0;
        for (int j = 0; j < G; j++) if (fabs(xd[g*G+j]) > mx) mx = fabs(xd[g*G+j]);
        float sf = round_fp16(mx / 127.0);
        xsc[g] = sf;
        for (int j = 0; j < G; j++) xq[g*G+j] = (int8_t)clamp_i32((int)llround(xd[g*G+j] / sf), -127, 127);
    }
    quant_int4(W, M, K, G, Wq4, wsc, W_hat);
    uint8_t *Wq_i2 = (uint8_t *)malloc((size_t)(K / 4) * M);
    uint8_t *Wq_d4 = (uint8_t *)malloc((size_t)(K / 4) * M);
    uint8_t *Wq_2i1 = (uint8_t *)malloc((size_t)(K / 4) * M);
    uint8_t *Wq_2i2 = (uint8_t *)malloc((size_t)(K / 4) * M);
    quant_scalar_4w(W, M, K, G, 2, Wq_i2, wsc, W_hat, &cb_i2l);
    quant_d4_169(W, M, K, G, halfd4, Wq_d4, wsc, W_hat, &cb_d4);
    quant_sph_4w(W, M, K, G, half2i, 1, 0, 1.0, Wq_2i1, wsc, W_hat, &cb_2i1);
    quant_sph_4w(W, M, K, G, half2i, 2, 0, r0_2 / r1_2, Wq_2i2, wsc, W_hat, &cb_2i2);
    for (int r = 0; r < M; r++)
        for (int c = 0; c < K / 4; c++) Wq_rm[r * (K / 4) + c] = Wq_2i2[c * M + r];

    printf("\n================ GEMV SPEED (1024 x 1024 = 1.05M MACs, G = 128, %d iters) ================\n", ITERS);
    printf("%-40s | %9s | %9s\n", "Kernel", "us/gemv", "GMAC/s");
    printf("--------------------------------------------------------------------\n");
    for (int ki = 0; ki < 7; ki++) {
        for (int w = 0; w < 10; w++) {
            if      (ki == 0) gemv_fp32(Wf, xf, M, K, yf);
            else if (ki == 1) gemv_int4(Wq4, wsc, xq, xsc, M, K, G, yf);
            else if (ki == 2) gemv_tlut(Wq_i2, wsc, &cb_i2l, xq, xsc, M, K, G, yf, acc, 0, 0);
            else if (ki == 3) gemv_tlut(Wq_d4, wsc, &cb_d4, xq, xsc, M, K, G, yf, acc, 0, 0);
            else if (ki == 4) gemv_tlut(Wq_2i1, wsc, &cb_2i1, xq, xsc, M, K, G, yf, acc, 60, 1);
            else if (ki == 5) gemv_tlut(Wq_2i2, wsc, &cb_2i2, xq, xsc, M, K, G, yf, acc, 60, 2);
            else              gemv_int8_dot(Wq_rm, wsc, &cb_2i2, xq, xsc, M, K, G, yf);
        }
        uint64_t t0 = now_ns();
        for (int it = 0; it < ITERS; it++) {
            xq[it & (K - 1)] ^= 1; xf[it & (K - 1)] = (float)xq[it & (K - 1)];
            if      (ki == 0) gemv_fp32(Wf, xf, M, K, yf);
            else if (ki == 1) gemv_int4(Wq4, wsc, xq, xsc, M, K, G, yf);
            else if (ki == 2) gemv_tlut(Wq_i2, wsc, &cb_i2l, xq, xsc, M, K, G, yf, acc, 0, 0);
            else if (ki == 3) gemv_tlut(Wq_d4, wsc, &cb_d4, xq, xsc, M, K, G, yf, acc, 0, 0);
            else if (ki == 4) gemv_tlut(Wq_2i1, wsc, &cb_2i1, xq, xsc, M, K, G, yf, acc, 60, 1);
            else if (ki == 5) gemv_tlut(Wq_2i2, wsc, &cb_2i2, xq, xsc, M, K, G, yf, acc, 60, 2);
            else              gemv_int8_dot(Wq_rm, wsc, &cb_2i2, xq, xsc, M, K, G, yf);
            checksum += yf[it & (M - 1)];
        }
        uint64_t t1 = now_ns();
        double us = (double)(t1 - t0) / (1000.0 * ITERS);
        double gmac = ((double)M * K) / (us * 1000.0);
        const char *kn[7] = {
            "FP32 scalar ref (32 b/w)",
            "Int4 unpacked int8 dot (4.125 b/w)",
            "Int2-Lloyd 0-mul T256 LUT (2.125 b/w)",
            "D_4-169    0-mul T169 LUT (2.125 b/w)",
            "2I-120     0-mul T120 LUT (2.125 b/w*)",
            "2I-240     0-mul T240 LUT (2.125 b/w)",
            "2I-240     int8 gather-dot (2.125 b/w)"
        };
        printf("%-40s | %7.2f us | %8.2f\n", kn[ki], us, gmac);
    }
    printf("(*2I-120 stored 1 byte/4w here for zero-unpack timing; 1.875 b/w when 7-bit packed. chk=%.3e)\n", checksum);

    free(Wq_i2); free(Wq_d4); free(Wq_2i1); free(Wq_2i2);
    free(W); free(W_hat); free(Wf); free(Wq); free(Wq_rm); free(Wq4);
    free(wsc); free(xd); free(xf); free(xq); free(xsc); free(y_ref); free(y_est); free(yf); free(acc);
    return 0;
}
