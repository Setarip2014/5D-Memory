/*
 * libquant2i.c
 *
 * Portable C99 shared library backing bench6_real_weights.py.
 * Implements 10 uniform-int8-LUT 2-bit/4-bit quantizers calibrated on
 * Gaussian N(0, I_4) ONLY, with optional orthonormal block-FWHT rotation
 * (QuIP#-style incoherence processing) and fp16-rounded per-group scales.
 *
 * Methods:
 *   0: Scalar Ternary {-1, 0, +1}       (81 codes, 2.00 b/w packed)
 *   1: Scalar Int2-Lloyd (256)          (256 codes, 2.00 b/w)
 *   2: Scalar Int2-Lloyd-255+0 (256)    (256 codes, 2.00 b/w)
 *   3: Random S^3 241 (2-shell+0)       (241 codes, 2.00 b/w)
 *   4: D_4 Lattice (255 pts, r^2<=10)   (255 codes, 2.00 b/w)
 *   5: 4D K-Means-255+0 (127p+0)        (255 codes, 2.00 b/w)
 *   6: 4D K-Means-255 (123p+0+8ax)      (255 codes, 2.00 b/w — fairness ctrl for 2I-249!)
 *   7: 600-cell 2I-241 (2-shell+0)      (241 codes, 2.00 b/w)
 *   8: 600-cell 2I-249 (2-sh+0+8ax)     (249 codes, 2.00 b/w)
 *   9: Scalar Int4-PACKED (ceiling)     (15^4, 4.00 b/w)
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>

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
    for (int i = 0; i < 4; i++) if (fabs(a.q[i]) > 1e-9) return a.q[i] > 0.0;
    return 1;
}

typedef struct {
    int8_t lut[256][4];
    double cn2[256];
    int    pos_idx[256];
    int    neg_idx[256];
    int    np;
    int    zero_idx;
    int    n_codes;
    double init_div;
} CB4;

static int g_inited = 0;
static CB4 g_cbs[9];

static int build_600cell(Q4 full[120], Q4 half[60]) {
    const double phi = (1.0 + sqrt(5.0)) * 0.5, iphi = 1.0 / phi;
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
    if (n != 120) return -1;
    for (int i = 0; i < 120; i++)
        for (int j = 0; j < 120; j++) {
            Q4 prod = q_mul(full[i], full[j]);
            int found = 0;
            for (int k = 0; k < 120; k++) if (q_dot(prod, full[k]) > 1.0 - 1e-12) { found = 1; break; }
            if (!found) return -2;
        }
    int nh = 0;
    for (int i = 0; i < 120; i++) if (q_canon_pos(full[i])) half[nh++] = full[i];
    return (nh == 60) ? 0 : -3;
}

static int build_d4_pairs(int8_t half255[127][4]) {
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
            half255[n8][2]=(int8_t)c; half255[n8][3]=(int8_t)d; n8++;
        } else if (maxa == 3) {
            r10_a[n10_a][0]=(int8_t)a; r10_a[n10_a][1]=(int8_t)b;
            r10_a[n10_a][2]=(int8_t)c; r10_a[n10_a][3]=(int8_t)d; n10_a++;
        } else {
            r10_b[n10_b][0]=(int8_t)a; r10_b[n10_b][1]=(int8_t)b;
            r10_b[n10_b][2]=(int8_t)c; r10_b[n10_b][3]=(int8_t)d; n10_b++;
        }
    }
    if (n8 != 84 || n10_a != 24 || n10_b != 48) return -1;
    int n = n8;
    for (int i = 0; i < 24; i++) memcpy(half255[n++], r10_a[i], 4);
    for (int i = 0; i < 19; i++) memcpy(half255[n++], r10_b[(i * 48) / 19], 4);
    return (n == 127) ? 0 : -2;
}

static void fit_2shell_radii(double *out_r0, double *out_r1) {
    const int NS = 16384;
    double *rad = (double *)malloc(sizeof(double) * NS);
    uint64_t rng = 0x424242ULL;
    for (int i = 0; i < NS; i++) {
        double s = 0.0;
        for (int k = 0; k < 4; k++) { double g = randn(&rng); s += g * g; }
        rad[i] = sqrt(s);
    }
    double r0 = 1.55, r1 = 2.60;
    for (int it = 0; it < 30; it++) {
        double s0 = 0, s1 = 0; int c0 = 0, c1 = 0;
        for (int i = 0; i < NS; i++) {
            double r = rad[i], d0 = (r - r0)*(r - r0), d1 = (r - r1)*(r - r1);
            if (r*r < d0 && r*r < d1) continue;
            if (d0 <= d1) { s0 += r; c0++; } else { s1 += r; c1++; }
        }
        if (c0 > 0) r0 = s0 / c0;
        if (c1 > 0) r1 = s1 / c1;
    }
    *out_r0 = r0; *out_r1 = r1;
    free(rad);
}

static void fit_kmeans_antipodal(int nh, double r_axis, Q4 cen_out[128]) {
    const int NS = 32768, ITERS = 25;
    Q4 *pts = (Q4 *)malloc(sizeof(Q4) * NS);
    uint64_t rng = 0x777777ULL ^ (uint64_t)nh;
    for (int i = 0; i < NS; i++)
        for (int k = 0; k < 4; k++) pts[i].q[k] = randn(&rng);
    Q4 sum[128]; int cnt[128];
    for (int i = 0; i < nh; i++) cen_out[i] = pts[i * (NS / nh)];
    for (int it = 0; it < ITERS; it++) {
        double cn2[128];
        for (int i = 0; i < nh; i++) {
            cn2[i] = q_dot(cen_out[i], cen_out[i]);
            sum[i] = (Q4){{0,0,0,0}}; cnt[i] = 0;
        }
        for (int s = 0; s < NS; s++) {
            Q4 p = pts[s];
            int best = -1; double best_e = 0.0, best_sgn = 1.0; /* fixed zero */
            if (r_axis > 0.0) {
                for (int k = 0; k < 4; k++) {
                    double e = -2.0 * r_axis * fabs(p.q[k]) + r_axis * r_axis;
                    if (e < best_e) { best_e = e; best = -2; } /* assigned to fixed axis spike */
                }
            }
            for (int i = 0; i < nh; i++) {
                double d = q_dot(p, cen_out[i]);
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
                for (int k = 0; k < 4; k++) cen_out[i].q[k] = sum[i].q[k] * inv;
            } else {
                cen_out[i] = pts[xs64(&rng) % (uint64_t)NS];
            }
        }
    }
    free(pts);
}

static void cb_set_antipodal(CB4 *cb, int nh, int has_zero, int has_axis) {
    cb->np = 0; cb->zero_idx = -1;
    for (int i = 0; i < nh; i++) { cb->pos_idx[cb->np] = i; cb->neg_idx[cb->np] = nh + i; cb->np++; }
    int cur = 2 * nh;
    if (has_zero) { cb->zero_idx = cur++; }
    if (has_axis) {
        for (int k = 0; k < 4; k++) { cb->pos_idx[cb->np] = cur; cb->neg_idx[cb->np] = cur + 1; cb->np++; cur += 2; }
    }
    cb->n_codes = cur;
    for (int i = 0; i < 256; i++) {
        double s = 0.0;
        for (int k = 0; k < 4; k++) { double v = (double)cb->lut[i][k]; s += v * v; }
        cb->cn2[i] = s;
    }
}

int quant2i_init(void) {
    if (g_inited) return 0;
    Q4 full2i[120], half2i[60], halfrnd[60];
    int8_t halfd4[127][4];
    if (build_600cell(full2i, half2i) != 0) return -1;
    if (build_d4_pairs(halfd4) != 0) return -2;
    uint64_t rng = 0x13579BDFULL;
    for (int i = 0; i < 60; i++) {
        double n2 = 0.0;
        for (int k = 0; k < 4; k++) { halfrnd[i].q[k] = randn(&rng); n2 += halfrnd[i].q[k]*halfrnd[i].q[k]; }
        double inv = 1.0 / sqrt(n2);
        for (int k = 0; k < 4; k++) halfrnd[i].q[k] *= inv;
    }
    double r0_z = 1.485, r1_z = 2.549;
    fit_2shell_radii(&r0_z, &r1_z);
    double r2_ax = 1.65 * r1_z;

    memset(g_cbs, 0, sizeof(g_cbs));
    const int8_t lt[4] = {-1, 0, 1, 0};
    const int8_t ll[4] = {-127, -38, 38, 127};
    for (int c = 0; c < 256; c++) {
        for (int k = 0; k < 4; k++) {
            int idx = (c >> (2*k)) & 3;
            g_cbs[0].lut[c][k] = lt[idx];
            g_cbs[1].lut[c][k] = ll[idx];
            g_cbs[2].lut[c][k] = (c == 0) ? 0 : ll[idx];
        }
    }
    g_cbs[0].init_div = 0.87; g_cbs[1].init_div = 84.0; g_cbs[2].init_div = 84.0;

    /* 3: Random S^3 241 (120 pairs + 0) */
    for (int i = 0; i < 60; i++) {
        for (int k = 0; k < 4; k++) {
            int8_t q1 = (int8_t)clamp_i32((int)llround(127.0 * halfrnd[i].q[k]), -127, 127);
            int8_t q0 = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r1_z) * halfrnd[i].q[k]), -127, 127);
            g_cbs[3].lut[i][k] = q0;     g_cbs[3].lut[120+i][k] = (int8_t)(-q0);
            g_cbs[3].lut[60+i][k] = q1;  g_cbs[3].lut[180+i][k] = (int8_t)(-q1);
        }
    }
    g_cbs[3].init_div = 127.0 / r1_z;
    cb_set_antipodal(&g_cbs[3], 120, 1, 0);

    /* 4: D_4-255 (127 pairs + 0) */
    for (int i = 0; i < 127; i++)
        for (int k = 0; k < 4; k++) { g_cbs[4].lut[i][k] = halfd4[i][k]; g_cbs[4].lut[127+i][k] = (int8_t)(-halfd4[i][k]); }
    g_cbs[4].init_div = 1.05;
    cb_set_antipodal(&g_cbs[4], 127, 1, 0);

    /* 5: K-Means-255+0 (127 pairs + 0) */
    Q4 km[128];
    fit_kmeans_antipodal(127, 0.0, km);
    double mx = 0.0;
    for (int i = 0; i < 127; i++) for (int k = 0; k < 4; k++) if (fabs(km[i].q[k]) > mx) mx = fabs(km[i].q[k]);
    double sc5 = 127.0 / mx;
    for (int i = 0; i < 127; i++)
        for (int k = 0; k < 4; k++) {
            int8_t v = (int8_t)clamp_i32((int)llround(km[i].q[k] * sc5), -127, 127);
            g_cbs[5].lut[i][k] = v; g_cbs[5].lut[127+i][k] = (int8_t)(-v);
        }
    g_cbs[5].init_div = sc5;
    cb_set_antipodal(&g_cbs[5], 127, 1, 0);

    /* 6: K-Means-255 (123 pairs + 0 + 8 axis spikes at r2_ax — exact fairness control!) */
    fit_kmeans_antipodal(123, r2_ax, km);
    mx = r2_ax;
    for (int i = 0; i < 123; i++) for (int k = 0; k < 4; k++) if (fabs(km[i].q[k]) > mx) mx = fabs(km[i].q[k]);
    double sc6 = 127.0 / mx;
    for (int i = 0; i < 123; i++)
        for (int k = 0; k < 4; k++) {
            int8_t v = (int8_t)clamp_i32((int)llround(km[i].q[k] * sc6), -127, 127);
            g_cbs[6].lut[i][k] = v; g_cbs[6].lut[123+i][k] = (int8_t)(-v);
        }
    int8_t ax6 = (int8_t)clamp_i32((int)llround(r2_ax * sc6), -127, 127);
    for (int k = 0; k < 4; k++) { g_cbs[6].lut[247 + 2*k][k] = ax6; g_cbs[6].lut[248 + 2*k][k] = (int8_t)(-ax6); }
    g_cbs[6].init_div = sc6;
    cb_set_antipodal(&g_cbs[6], 123, 1, 1);

    /* 7: 600-cell 2I-241 (120 pairs + 0) */
    for (int i = 0; i < 60; i++) {
        for (int k = 0; k < 4; k++) {
            int8_t q1 = (int8_t)clamp_i32((int)llround(127.0 * half2i[i].q[k]), -127, 127);
            int8_t q0 = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r1_z) * half2i[i].q[k]), -127, 127);
            g_cbs[7].lut[i][k] = q0;    g_cbs[7].lut[120+i][k] = (int8_t)(-q0);
            g_cbs[7].lut[60+i][k] = q1; g_cbs[7].lut[180+i][k] = (int8_t)(-q1);
        }
    }
    g_cbs[7].init_div = 127.0 / r1_z;
    cb_set_antipodal(&g_cbs[7], 120, 1, 0);

    /* 8: 600-cell 2I-249 (120 pairs + 0 + 8 axis spikes at r2_ax) */
    for (int i = 0; i < 60; i++) {
        for (int k = 0; k < 4; k++) {
            int8_t p1 = (int8_t)clamp_i32((int)llround(127.0 * (r1_z / r2_ax) * half2i[i].q[k]), -127, 127);
            int8_t p0 = (int8_t)clamp_i32((int)llround(127.0 * (r0_z / r2_ax) * half2i[i].q[k]), -127, 127);
            g_cbs[8].lut[i][k] = p0;    g_cbs[8].lut[120+i][k] = (int8_t)(-p0);
            g_cbs[8].lut[60+i][k] = p1; g_cbs[8].lut[180+i][k] = (int8_t)(-p1);
        }
    }
    for (int k = 0; k < 4; k++) { g_cbs[8].lut[241 + 2*k][k] = 127; g_cbs[8].lut[242 + 2*k][k] = -127; }
    g_cbs[8].init_div = 127.0 / r2_ax;
    cb_set_antipodal(&g_cbs[8], 120, 1, 1);

    if (g_cbs[6].n_codes != 255 || g_cbs[7].n_codes != 241 || g_cbs[8].n_codes != 249) return -4;
    g_inited = 1;
    return 0;
}

static void fwht_inplace(double *a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += len << 1) {
            for (int j = 0; j < len; j++) {
                double u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
    double inv = 1.0 / sqrt((double)n);
    for (int i = 0; i < n; i++) a[i] *= inv;
}

static void quant_group(const double *wg, double *whg, int G, int method) {
    double s2 = 0.0;
    for (int j = 0; j < G; j++) s2 += wg[j] * wg[j];
    double rms = sqrt(s2 / (double)G);
    if (rms < 1e-12) { memset(whg, 0, sizeof(double) * (size_t)G); return; }

    if (method == 9) { /* Int4-packed */
        double mx = 0.0;
        for (int j = 0; j < G; j++) if (fabs(wg[j]) > mx) mx = fabs(wg[j]);
        double sd = (double)round_fp16(mx / 7.0);
        if (sd < 1e-12) { memset(whg, 0, sizeof(double) * (size_t)G); return; }
        for (int j = 0; j < G; j++) whg[j] = (double)clamp_i32((int)llround(wg[j] / sd), -7, 7) * sd;
        return;
    }
    if (method == 0) { /* Ternary */
        double s = rms * 1.15;
        for (int it = 0; it < 2; it++) {
            double num = 0.0, den = 0.0;
            for (int j = 0; j < G; j++) {
                double u = wg[j] / s;
                double qv = (u > 0.5) ? 1.0 : ((u < -0.5) ? -1.0 : 0.0);
                num += wg[j] * qv; den += qv * qv;
            }
            if (den > 1e-12 && num > 0.0) s = num / den;
        }
        double sd = (double)round_fp16(s);
        if (sd < 1e-12) { memset(whg, 0, sizeof(double) * (size_t)G); return; }
        for (int j = 0; j < G; j++) {
            double u = wg[j] / sd;
            whg[j] = ((u > 0.5) ? 1.0 : ((u < -0.5) ? -1.0 : 0.0)) * sd;
        }
        return;
    }
    if (method == 1 || method == 2) { /* Int2-Lloyd / +0 */
        int wz = (method == 2);
        const double lv[4] = {-127.0, -38.0, 38.0, 127.0};
        const double thr = 82.5;
        const CB4 *cb = &g_cbs[method];
        double s = rms / cb->init_div;
        int nb = G / 4;
        for (int it = 0; it < 2; it++) {
            double num = 0.0, den = 0.0, sdiv = s < 1e-12 ? 1e-12 : s;
            for (int t = 0; t < nb; t++) {
                uint8_t code = 0; double eq = 0.0, ez = 0.0;
                for (int k = 0; k < 4; k++) {
                    double wv = wg[t*4+k], u = wv / sdiv;
                    int idx = (u < -thr) ? 0 : ((u < 0.0) ? 1 : ((u < thr) ? 2 : 3));
                    code |= (uint8_t)(idx << (2*k));
                    double d = wv - lv[idx] * s;
                    eq += d*d; ez += wv*wv;
                }
                if (wz && code == 0) code = 1;
                if (wz && ez < eq) code = 0;
                const int8_t *q = cb->lut[code];
                for (int k = 0; k < 4; k++) { num += wg[t*4+k]*q[k]; den += (double)q[k]*q[k]; }
            }
            if (den > 1e-12 && num > 0.0) s = num / den;
        }
        double sd = (double)round_fp16(s), sdiv = sd < 1e-12 ? 1e-12 : sd;
        for (int t = 0; t < nb; t++) {
            uint8_t code = 0; double eq = 0.0, ez = 0.0;
            for (int k = 0; k < 4; k++) {
                double wv = wg[t*4+k], u = wv / sdiv;
                int idx = (u < -thr) ? 0 : ((u < 0.0) ? 1 : ((u < thr) ? 2 : 3));
                code |= (uint8_t)(idx << (2*k));
                double d = wv - lv[idx] * sd;
                eq += d*d; ez += wv*wv;
            }
            if (wz && code == 0) code = 1;
            if (wz && ez < eq) code = 0;
            const int8_t *q = cb->lut[code];
            for (int k = 0; k < 4; k++) whg[t*4+k] = (double)q[k] * sd;
        }
        return;
    }

    const CB4 *cb = &g_cbs[method];
    int nb = G / 4;
    double dots[32][136]; /* G <= 128, np <= 128 */
    for (int t = 0; t < nb; t++) {
        double w0 = wg[t*4], w1 = wg[t*4+1], w2 = wg[t*4+2], w3 = wg[t*4+3];
        for (int p = 0; p < cb->np; p++) {
            const int8_t *q = cb->lut[cb->pos_idx[p]];
            dots[t][p] = w0*q[0] + w1*q[1] + w2*q[2] + w3*q[3];
        }
    }
    double s = rms / cb->init_div;
    for (int it = 0; it < 2; it++) {
        double num = 0.0, den = 0.0;
        for (int t = 0; t < nb; t++) {
            double best_e = (cb->zero_idx >= 0) ? 0.0 : 1e30;
            int code = (cb->zero_idx >= 0) ? cb->zero_idx : cb->pos_idx[0];
            for (int p = 0; p < cb->np; p++) {
                int pi = cb->pos_idx[p];
                double d = dots[t][p];
                double e = -2.0 * s * fabs(d) + s * s * cb->cn2[pi];
                if (e < best_e) { best_e = e; code = (d >= 0.0) ? pi : cb->neg_idx[p]; }
            }
            const int8_t *q = cb->lut[code];
            for (int k = 0; k < 4; k++) { num += wg[t*4+k]*q[k]; den += (double)q[k]*q[k]; }
        }
        if (den > 1e-12 && num > 0.0) s = num / den;
    }
    double sd = (double)round_fp16(s);
    for (int t = 0; t < nb; t++) {
        double best_e = (cb->zero_idx >= 0) ? 0.0 : 1e30;
        int code = (cb->zero_idx >= 0) ? cb->zero_idx : cb->pos_idx[0];
        for (int p = 0; p < cb->np; p++) {
            int pi = cb->pos_idx[p];
            double d = dots[t][p];
            double e = -2.0 * sd * fabs(d) + sd * sd * cb->cn2[pi];
            if (e < best_e) { best_e = e; code = (d >= 0.0) ? pi : cb->neg_idx[p]; }
        }
        const int8_t *q = cb->lut[code];
        for (int k = 0; k < 4; k++) whg[t*4+k] = (double)q[k] * sd;
    }
}

/* Quantize & dequantize W (M x K float32, row-major) into W_hat.
 * Supports G in {32, 64, 128} and K divisible by G.
 * use_rht=1 applies deterministic orthonormal randomized FWHT per group G (and inverts it). */
int quant_dequant_f32(const float *W, float *W_hat, int M, int K, int G, int method, int use_rht) {
    if (quant2i_init() != 0) return -1;
    if (method < 0 || method > 9) return -2;
    if (G != 32 && G != 64 && G != 128) return -3;
    if (K % G != 0) return -4;

    double sgn[128];
    uint64_t srng = 0xD0DEC2026ULL;
    for (int j = 0; j < G; j++) sgn[j] = (xs64(&srng) & 1ULL) ? 1.0 : -1.0;

    double wg[128], whg[128];
    int ng = K / G;
    for (int r = 0; r < M; r++) {
        const float *wr = &W[(size_t)r * K];
        float *whr = &W_hat[(size_t)r * K];
        for (int g = 0; g < ng; g++) {
            for (int j = 0; j < G; j++) wg[j] = (double)wr[g*G + j];
            if (use_rht) {
                for (int j = 0; j < G; j++) wg[j] *= sgn[j];
                fwht_inplace(wg, G);
            }
            quant_group(wg, whg, G, method);
            if (use_rht) {
                fwht_inplace(whg, G);
                for (int j = 0; j < G; j++) whg[j] *= sgn[j];
            }
            for (int j = 0; j < G; j++) whr[g*G + j] = (float)whg[j];
        }
    }
    return 0;
}
