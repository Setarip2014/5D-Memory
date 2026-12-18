/*
 * bench3_so3_nonlinear_ta.c
 *
 * Pure-C99, zero-dependency, 0-FP-engine benchmark probing where an
 * A_5-invariant 62-cell Hodge-VEF Tsetlin Machine (with REAL online
 * CoTM-style Type Ia/Ib/II Tsetlin Automaton literal learning) can beat
 * I-Linear Moments (clamped) — and how it compares to a richer 20-feature
 * linear steelman and a tiny pure-integer 2-layer MLP (I-MLP).
 *
 * 6 nonlinear / relational / fault-discriminating spherical classes (NC=6):
 *   0: CW  + CW  Adjacent   (two CW vortices separated by dodec dihedral 63.4 deg)
 *   1: CW  + CW  Antipodal  (two CW vortices at +a and -a)
 *   2: CW  + CCW Adjacent   (smooth opposite-sign adjacent dipole)
 *   3: CW  + CCW Antipodal  (smooth opposite-sign antipodal dipole)
 *   4: Single CW Monopole   (true single vortex at +a)
 *   5: Single Stuck-Edge    (noise + 1 random edge rail; fake adjacent dipole!)
 *
 * Note:
 *   - Floating point (double + -lm) is used ONLY in mesh setup, dataset
 *     synthesis, and final timing/percentage printing.
 *   - ALL model feature extraction, training, and inference are 100% integer.
 *   - Pass --verify to run only the exact topology assertion (B_1 @ B_2 == 0).
 *
 * Portable across macOS (Apple Silicon / Intel) and Linux:
 *   cc -O3 -std=c99 -Wall -Wextra -Werror -o bench3_so3_nonlinear_ta bench3_so3_nonlinear_ta.c -lm
 */

#define _POSIX_C_SOURCE 200809L

#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define NV 20
#define NE 30
#define NF 12
#define NC 6

/* =========================================================================
 * 1. Integer Helpers & RNG (0 FP, zero signed-shift UB)
 * ========================================================================= */
static inline int32_t iabs32(int32_t x) { return x < 0 ? -x : x; }
static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline int32_t rshift_i32(int32_t x, int s) {
    return (x >= 0) ? (x >> s) : -((-x) >> s);
}
static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * 2. Exact Regular Dodecahedron Topology (20V, 30E, 12F, B_1 @ B_2 == 0)
 * ========================================================================= */
typedef struct { double x, y, z; } Vec3;

typedef struct {
    Vec3 V[NV];
    int  eu[NE], ev[NE];
    Vec3 emid[NE], edir[NE];
    int  fv[NF][5];
    int  fe[NF][5];
    int8_t fs[NF][5];
    Vec3 fn[NF];
    int  fopp[NF];
    int  fadj[NF][5];
} Complex62;

static Vec3 v_norm(Vec3 a) {
    double n = sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    if (n < 1e-12) return (Vec3){0, 0, 0};
    return (Vec3){a.x / n, a.y / n, a.z / n};
}
static double v_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static Vec3 v_cross(Vec3 a, Vec3 b) {
    return (Vec3){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Vec3 v_sub(Vec3 a, Vec3 b) { return (Vec3){a.x - b.x, a.y - b.y, a.z - b.z}; }
static Vec3 v_add(Vec3 a, Vec3 b) { return (Vec3){a.x + b.x, a.y + b.y, a.z + b.z}; }
static Vec3 v_scale(Vec3 a, double s) { return (Vec3){a.x * s, a.y * s, a.z * s}; }

static void build_dodecahedron(Complex62 *c) {
    const double phi = (1.0 + sqrt(5.0)) * 0.5;
    const double iphi = 1.0 / phi;
    int idx = 0;
    for (int sx = -1; sx <= 1; sx += 2)
        for (int sy = -1; sy <= 1; sy += 2)
            for (int sz = -1; sz <= 1; sz += 2)
                c->V[idx++] = v_norm((Vec3){sx, sy, sz});
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2)
            c->V[idx++] = v_norm((Vec3){0, s1 * phi, s2 * iphi});
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2)
            c->V[idx++] = v_norm((Vec3){s2 * iphi, 0, s1 * phi});
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2)
            c->V[idx++] = v_norm((Vec3){s1 * phi, s2 * iphi, 0});

    int ec = 0;
    int emap[NV][NV];
    memset(emap, -1, sizeof(emap));
    for (int i = 0; i < NV; i++) {
        for (int j = i + 1; j < NV; j++) {
            Vec3 d = v_sub(c->V[j], c->V[i]);
            if (sqrt(v_dot(d, d)) < 0.85) {
                c->eu[ec] = i; c->ev[ec] = j;
                c->emid[ec] = v_norm(v_add(c->V[i], c->V[j]));
                c->edir[ec] = v_norm(d);
                emap[i][j] = ec; emap[j][i] = ec;
                ec++;
            }
        }
    }
    if (ec != NE) { fprintf(stderr, "Bad edge count %d\n", ec); exit(1); }

    int fc = 0;
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2)
            c->fn[fc++] = v_norm((Vec3){0, s1, s2 * phi});
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2)
            c->fn[fc++] = v_norm((Vec3){s2 * phi, 0, s1});
    for (int s1 = -1; s1 <= 1; s1 += 2)
        for (int s2 = -1; s2 <= 1; s2 += 2)
            c->fn[fc++] = v_norm((Vec3){s1, s2 * phi, 0});

    for (int f = 0; f < NF; f++) {
        Vec3 n = c->fn[f];
        int picked[5];
        double bestd[5];
        for (int k = 0; k < 5; k++) { picked[k] = -1; bestd[k] = -1e9; }
        for (int i = 0; i < NV; i++) {
            double d = v_dot(c->V[i], n);
            for (int k = 0; k < 5; k++) {
                if (d > bestd[k]) {
                    for (int m = 4; m > k; m--) { bestd[m] = bestd[m - 1]; picked[m] = picked[m - 1]; }
                    bestd[k] = d; picked[k] = i; break;
                }
            }
        }
        Vec3 ref = (fabs(n.x) < 0.9) ? (Vec3){1, 0, 0} : (Vec3){0, 1, 0};
        Vec3 b1 = v_norm(v_cross(n, ref));
        Vec3 b2 = v_cross(n, b1);
        double ang[5];
        for (int k = 0; k < 5; k++) {
            ang[k] = atan2(v_dot(c->V[picked[k]], b2), v_dot(c->V[picked[k]], b1));
        }
        for (int i = 0; i < 5; i++) {
            for (int j = i + 1; j < 5; j++) {
                if (ang[j] < ang[i]) {
                    double ta = ang[i]; ang[i] = ang[j]; ang[j] = ta;
                    int tv = picked[i]; picked[i] = picked[j]; picked[j] = tv;
                }
            }
        }
        for (int k = 0; k < 5; k++) c->fv[f][k] = picked[k];
        for (int k = 0; k < 5; k++) {
            int u = c->fv[f][k], v = c->fv[f][(k + 1) % 5];
            int e = emap[u][v];
            if (e < 0) { fprintf(stderr, "Missing face edge\n"); exit(1); }
            c->fe[f][k] = e;
            c->fs[f][k] = (c->eu[e] == u && c->ev[e] == v) ? 1 : -1;
        }
    }

    int b1b2_err = 0, edge_sum_err = 0;
    for (int v = 0; v < NV; v++) {
        for (int f = 0; f < NF; f++) {
            int s = 0;
            for (int k = 0; k < 5; k++) {
                int e = c->fe[f][k];
                int b1 = (c->ev[e] == v) ? 1 : ((c->eu[e] == v) ? -1 : 0);
                s += b1 * c->fs[f][k];
            }
            if (s != 0) b1b2_err++;
        }
    }
    for (int e = 0; e < NE; e++) {
        int s = 0;
        for (int f = 0; f < NF; f++)
            for (int k = 0; k < 5; k++)
                if (c->fe[f][k] == e) s += c->fs[f][k];
        if (s != 0) edge_sum_err++;
    }
    if (b1b2_err || edge_sum_err) {
        fprintf(stderr, "Topology check failed: B1B2=%d edge_sum=%d\n", b1b2_err, edge_sum_err);
        exit(1);
    }

    for (int f = 0; f < NF; f++) {
        int opp = 0; double md = 1e9;
        for (int g = 0; g < NF; g++) {
            double d = v_dot(c->fn[f], c->fn[g]);
            if (d < md) { md = d; opp = g; }
        }
        c->fopp[f] = opp;
        for (int k = 0; k < 5; k++) {
            int e = c->fe[f][k];
            c->fadj[f][k] = f;
            for (int g = 0; g < NF; g++) {
                if (g == f) continue;
                for (int m = 0; m < 5; m++) if (c->fe[g][m] == e) c->fadj[f][k] = g;
            }
        }
    }
}

static void build_random_complex(const Complex62 *src, Complex62 *dst, uint64_t seed) {
    *dst = *src;
    uint64_t rng = seed ^ 0xDEADBEEFULL;
    for (int f = 0; f < NF; f++) {
        for (int k = 0; k < 5; k++) {
            dst->fv[f][k] = (int)(xs64(&rng) % NV);
            dst->fe[f][k] = (int)(xs64(&rng) % NE);
            dst->fs[f][k] = (xs64(&rng) & 1ULL) ? 1 : -1;
            dst->fadj[f][k] = (int)(xs64(&rng) % NF);
        }
        dst->fopp[f] = (int)(xs64(&rng) % NF);
    }
}

/* =========================================================================
 * 3. Synthetic 6-Class Nonlinear & Fault-Discriminating Dataset (FP harness)
 * ========================================================================= */
typedef struct {
    int16_t e[NE];
    int     y;
} Frame;

static double randu(uint64_t *rng) {
    return (double)(xs64(rng) >> 11) * (1.0 / 9007199254740992.0);
}
static double randn(uint64_t *rng) {
    double u1 = randu(rng); if (u1 < 1e-12) u1 = 1e-12;
    double u2 = randu(rng);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586 * u2);
}
static int16_t q_i16(double x) {
    double s = x * 1000.0;
    if (s > 30000.0) s = 30000.0;
    if (s < -30000.0) s = -30000.0;
    return (int16_t)llround(s);
}

static void add_vortex(const Complex62 *c, double ef[NE], Vec3 u, double sign_ccw, double amp) {
    /* sign_ccw = +1 -> CCW viewed from +u; -1 -> CW viewed from +u */
    for (int ei = 0; ei < NE; ei++) {
        Vec3 p = c->emid[ei];
        Vec3 t = c->edir[ei];
        double z = v_dot(p, u);
        double k = exp(-3.5 * (1.0 - z));
        double wt = v_dot(v_cross(u, p), t);
        ef[ei] += amp * 1.8 * k * sign_ccw * wt;
    }
}

static void gen_dataset(
    const Complex62 *c, Frame *ds, int N,
    int full_so3, double noise_sd, double rail_lo, double rail_hi, uint64_t seed
) {
    /* Exact dodecahedron adjacent-face center angle: cos = 1/sqrt(5), sin = 2/sqrt(5) */
    const double ca = 1.0 / sqrt(5.0);
    const double sa = 2.0 / sqrt(5.0);
    uint64_t rng = seed;
    for (int i = 0; i < N; i++) {
        int y = i % NC;
        ds[i].y = y;
        Vec3 a, b;
        if (full_so3) {
            a = v_norm((Vec3){randn(&rng), randn(&rng), randn(&rng)});
            Vec3 r = {randn(&rng), randn(&rng), randn(&rng)};
            b = v_norm(v_sub(r, v_scale(a, v_dot(r, a))));
        } else {
            /* Canonical north-pole frame (a ~ +z, b ~ +x) with ~5 deg jitter */
            a = v_norm((Vec3){0.08 * randn(&rng), 0.08 * randn(&rng), 1.0});
            Vec3 r = {1.0, 0.08 * randn(&rng), 0.0};
            b = v_norm(v_sub(r, v_scale(a, v_dot(r, a))));
        }
        Vec3 a_adj = v_norm(v_add(v_scale(a, ca), v_scale(b, sa)));
        Vec3 a_opp = v_scale(a, -1.0);
        double amp1 = 0.85 + 0.35 * randu(&rng);
        double amp2 = 0.85 + 0.35 * randu(&rng);

        double ef[NE];
        memset(ef, 0, sizeof(ef));
        if (y == 0) {
            add_vortex(c, ef, a,     -1.0, amp1);
            add_vortex(c, ef, a_adj, -1.0, amp2);
        } else if (y == 1) {
            add_vortex(c, ef, a,     -1.0, amp1);
            add_vortex(c, ef, a_opp, -1.0, amp2);
        } else if (y == 2) {
            add_vortex(c, ef, a,     -1.0, amp1);
            add_vortex(c, ef, a_adj, +1.0, amp2);
        } else if (y == 3) {
            add_vortex(c, ef, a,     -1.0, amp1);
            add_vortex(c, ef, a_opp, +1.0, amp2);
        } else if (y == 4) {
            add_vortex(c, ef, a,     -1.0, 0.85 + 0.50 * randu(&rng));
        } else {
            /* Single stuck-edge fault (fake adjacent dipole with zero smooth ring) */
            int ei = full_so3 ? (int)(xs64(&rng) % NE) : c->fe[0][0];
            double rail = rail_lo + (rail_hi - rail_lo) * randu(&rng);
            if (xs64(&rng) & 1ULL) rail = -rail;
            ef[ei] = rail;
        }
        for (int ei = 0; ei < NE; ei++) ds[i].e[ei] = q_i16(ef[ei] + noise_sd * randn(&rng));
    }
}

/* =========================================================================
 * 4. PURE-INTEGER (0-FP) HODGE OPERATORS & 48-BIT A_5-EQUIVARIANT ENCODING
 * ========================================================================= */
typedef struct {
    int32_t curl[NF];
    int32_t fdiv[NF];
    int32_t vdiv[NV];
    int32_t vdiv_fmax[NF];
    int32_t e1[NF]; /* largest  |e| on face boundary */
    int32_t e2[NF]; /* 2nd-most |e| on face boundary */
} HodgeState;

static inline void compute_hodge_int(const Complex62 *c, const Frame *fr, int clamp_lim, HodgeState *hs) {
    for (int v = 0; v < NV; v++) hs->vdiv[v] = 0;
    int32_t ev[NE];
    for (int e = 0; e < NE; e++) {
        int32_t val = fr->e[e];
        if (clamp_lim > 0) val = clamp_i32(val, -clamp_lim, clamp_lim);
        ev[e] = val;
        hs->vdiv[c->ev[e]] += val;
        hs->vdiv[c->eu[e]] -= val;
    }
    for (int f = 0; f < NF; f++) {
        int32_t cs = 0, ds = 0, vm = 0, e1 = 0, e2 = 0;
        for (int k = 0; k < 5; k++) {
            int32_t val = ev[c->fe[f][k]];
            int32_t av = iabs32(val);
            cs += (int32_t)c->fs[f][k] * val;
            int32_t vd = hs->vdiv[c->fv[f][k]];
            ds += vd;
            int32_t avd = iabs32(vd);
            if (avd > vm) vm = avd;
            if (av > e1) { e2 = e1; e1 = av; } else if (av > e2) e2 = av;
        }
        hs->curl[f] = cs;
        hs->fdiv[f] = ds;
        hs->vdiv_fmax[f] = vm;
        hs->e1[f] = e1;
        hs->e2[f] = e2;
    }
}

/* 48 positive boolean literals per face (0 FP, NO hard sensor clamp, strictly A_5-equivariant) */
#define FACE_BITS 48
#define FACE_LITS 96
static inline uint64_t encode_face_bits(const Complex62 *c, int f, const HodgeState *hs) {
    int32_t cf = hs->curl[f];
    int32_t co = hs->curl[c->fopp[f]];
    int32_t df = hs->fdiv[f];
    int32_t vm = hs->vdiv_fmax[f];
    int32_t e2 = hs->e2[f];
    int32_t eg = hs->e1[f] - hs->e2[f];
    int32_t c_min = 1000000, c_max = -1000000;
    for (int k = 0; k < 5; k++) {
        int32_t cn = hs->curl[c->fadj[f][k]];
        if (cn < c_min) c_min = cn;
        if (cn > c_max) c_max = cn;
    }
    uint64_t m = 0;
    int b = 0;
    const int32_t tc[8]  = {-2200, -1400, -800, -300, 300, 800, 1400, 2200};
    const int32_t ta[6]  = {-1800, -900, -300, 300, 900, 1800};
    const int32_t td[6]  = {-2000, -900, -300, 300, 900, 2000};
    const int32_t tv[6]  = {300, 600, 1000, 1500, 2200, 3200};
    const int32_t te2[4] = {150, 300, 480, 700};
    const int32_t teg[4] = {200, 500, 900, 1500};
    for (int i = 0; i < 8; i++) { if (cf > tc[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 8; i++) { if (co > tc[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 6; i++) { if (c_min > ta[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 6; i++) { if (c_max > ta[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 6; i++) { if (df > td[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 6; i++) { if (vm > tv[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 4; i++) { if (e2 > te2[i]) m |= (1ULL << b); b++; }
    for (int i = 0; i < 4; i++) { if (eg > teg[i]) m |= (1ULL << b); b++; }
    return m;
}

/* =========================================================================
 * 5. MODEL 1: Flat Un-Pooled 62-Cell Tsetlin (no A_5 face sharing)
 * ========================================================================= */
#define FTM_C    256
#define FTM_BITS 192
#define FTM_LITS 384
typedef struct {
    uint16_t lit0[FTM_C], lit1[FTM_C];
    int8_t   W[FTM_C][NC];
    int32_t  b[NC];
    uint64_t rng;
} FlatTM;

static void ftm_init(FlatTM *m, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->rng = seed ^ 0x5678ULL;
    for (int c = 0; c < FTM_C; c++) {
        m->lit0[c] = (uint16_t)(xs64(&m->rng) % FTM_LITS);
        m->lit1[c] = (uint16_t)(xs64(&m->rng) % FTM_LITS);
    }
}
static size_t ftm_bytes(void) { return (size_t)FTM_C * (4u + NC) + NC * sizeof(int32_t); }

static void ftm_encode(const Complex62 *cx, const Frame *fr, uint64_t w[3]) {
    w[0] = w[1] = w[2] = 0;
    HodgeState hs;
    compute_hodge_int(cx, fr, 0, &hs);
    int b = 0;
    const int32_t tc[4] = {-1400, -400, 400, 1400};
    for (int f = 0; f < NF; f++)
        for (int t = 0; t < 4; t++) { if (hs.curl[f] > tc[t]) w[b >> 6] |= (1ULL << (b & 63)); b++; }
    const int32_t td[4] = {-1200, -350, 350, 1200};
    for (int f = 0; f < NF; f++)
        for (int t = 0; t < 4; t++) { if (hs.fdiv[f] > td[t]) w[b >> 6] |= (1ULL << (b & 63)); b++; }
    const int32_t tv[4] = {400, 900, 1500, 2400};
    for (int f = 0; f < NF; f++)
        for (int t = 0; t < 4; t++) { if (hs.vdiv_fmax[f] > tv[t]) w[b >> 6] |= (1ULL << (b & 63)); b++; }
    for (int f = 0; f < NF; f++) {
        if (hs.e2[f] > 280) w[b >> 6] |= (1ULL << (b & 63));
        b++;
        if (hs.e1[f] - hs.e2[f] > 600) w[b >> 6] |= (1ULL << (b & 63));
        b++;
    }
    const int32_t te[2] = {-400, 400};
    for (int e = 0; e < 12; e++)
        for (int t = 0; t < 2; t++) { if (fr->e[e] > te[t]) w[b >> 6] |= (1ULL << (b & 63)); b++; }
}

static inline int get_lit192(const uint64_t w[3], int l) {
    int b = (l < FTM_BITS) ? l : (l - FTM_BITS);
    int bit = (int)((w[b >> 6] >> (b & 63)) & 1ULL);
    return (l < FTM_BITS) ? bit : (1 - bit);
}

static int ftm_predict(const FlatTM *m, const Complex62 *cx, const Frame *fr) {
    uint64_t w[3];
    ftm_encode(cx, fr, w);
    int32_t sc[NC];
    for (int y = 0; y < NC; y++) sc[y] = m->b[y];
    for (int c = 0; c < FTM_C; c++) {
        if (get_lit192(w, m->lit0[c]) && get_lit192(w, m->lit1[c]))
            for (int y = 0; y < NC; y++) sc[y] += m->W[c][y];
    }
    int best = 0;
    for (int y = 1; y < NC; y++) if (sc[y] > sc[best]) best = y;
    return best;
}

static void ftm_train_step(FlatTM *m, const Complex62 *cx, const Frame *fr) {
    uint64_t w[3];
    ftm_encode(cx, fr, w);
    int32_t sc[NC];
    for (int y = 0; y < NC; y++) sc[y] = m->b[y];
    for (int c = 0; c < FTM_C; c++) {
        if (get_lit192(w, m->lit0[c]) && get_lit192(w, m->lit1[c]))
            for (int y = 0; y < NC; y++) sc[y] += m->W[c][y];
    }
    int y = fr->y, pred = 0;
    for (int k = 1; k < NC; k++) if (sc[k] > sc[pred]) pred = k;
    int runner = -1000000, r_idx = (y + 1) % NC;
    for (int k = 0; k < NC; k++) if (k != y && sc[k] > runner) { runner = sc[k]; r_idx = k; }
    if (pred == y && (sc[y] - runner) > 48) return;
    int neg = (pred != y) ? pred : r_idx;
    m->b[y] += 1; m->b[neg] -= 1;
    for (int c = 0; c < FTM_C; c++) {
        if (get_lit192(w, m->lit0[c]) && get_lit192(w, m->lit1[c])) {
            m->W[c][y]   = (int8_t)clamp_i32(m->W[c][y]   + 2, -127, 127);
            m->W[c][neg] = (int8_t)clamp_i32(m->W[c][neg] - 2, -127, 127);
        }
    }
}

/* =========================================================================
 * 6. I-Invariant Global Hodge Moments (14f bench2-clamped & 20f rich-clamped)
 * ========================================================================= */
#define MOM_MAX 20
static void compute_moments(const Complex62 *cx, const Frame *fr, int nf_out, int32_t x[MOM_MAX]) {
    HodgeState hs;
    compute_hodge_int(cx, fr, 1200, &hs);
    int32_t c_min = 1000000000, c_max = -1000000000, c_2min = 1000000000, c_2max = -1000000000;
    int32_t c_l1 = 0, d_l1 = 0, d_max = 0, copp = 0, cd = 0, c_neg = 0, c_pos = 0;
    int32_t cadj = 0, e1_sum = 0, e2_sum = 0, eg_max = 0, vd_l1 = 0, vd_max = 0;
    for (int f = 0; f < NF; f++) {
        int32_t cf = hs.curl[f], df = hs.fdiv[f];
        if (cf < c_min) { c_2min = c_min; c_min = cf; } else if (cf < c_2min) c_2min = cf;
        if (cf > c_max) { c_2max = c_max; c_max = cf; } else if (cf > c_2max) c_2max = cf;
        c_l1 += iabs32(cf);
        d_l1 += iabs32(df);
        if (iabs32(df) > d_max) d_max = iabs32(df);
        copp += rshift_i32(clamp_i32(cf, -2000, 2000) * clamp_i32(hs.curl[cx->fopp[f]], -2000, 2000), 12);
        cd   += rshift_i32(clamp_i32(cf, -2000, 2000) * clamp_i32(df, -2000, 2000), 12);
        if (cf < -800) c_neg++;
        if (cf >  800) c_pos++;
        if (nf_out > 14) {
            for (int k = 0; k < 5; k++) {
                int32_t cn = hs.curl[cx->fadj[f][k]];
                cadj += rshift_i32(clamp_i32(cf, -2000, 2000) * clamp_i32(cn, -2000, 2000), 12);
            }
            e1_sum += hs.e1[f];
            e2_sum += hs.e2[f];
            if (hs.e1[f] - hs.e2[f] > eg_max) eg_max = hs.e1[f] - hs.e2[f];
        }
    }
    /* First 14: exact bench2 clamped global moment layout (v_l1=v_l2=0 here since edge-only) */
    x[0]  = rshift_i32(c_min, 4);
    x[1]  = rshift_i32(c_max, 4);
    x[2]  = rshift_i32(c_2min, 4);
    x[3]  = rshift_i32(c_2max, 4);
    x[4]  = rshift_i32(c_l1, 7);
    x[5]  = rshift_i32(c_l1, 5);
    x[6]  = rshift_i32(d_l1, 7);
    x[7]  = rshift_i32(d_max, 4);
    x[8]  = 0;
    x[9]  = 0;
    x[10] = rshift_i32(copp, 5);
    x[11] = rshift_i32(cd, 5);
    x[12] = c_neg * 32;
    x[13] = c_pos * 32;
    if (nf_out > 14) {
        for (int v = 0; v < NV; v++) {
            int32_t av = iabs32(hs.vdiv[v]);
            vd_l1 += av;
            if (av > vd_max) vd_max = av;
        }
        x[14] = rshift_i32(cadj, 6);
        x[15] = rshift_i32(e1_sum, 6);
        x[16] = rshift_i32(e2_sum, 6);
        x[17] = rshift_i32(eg_max, 3);
        x[18] = rshift_i32(vd_l1, 7);
        x[19] = rshift_i32(vd_max, 4);
    }
    for (int j = 0; j < nf_out; j++) x[j] = clamp_i32(x[j], -1024, 1024);
}

/* =========================================================================
 * 7. MODEL 2a / 2b: I-Invariant Integer Linear Moments (14f & 20f clamped)
 * ========================================================================= */
typedef struct {
    int32_t W[NC][MOM_MAX];
    int32_t b[NC];
    int     nf;
} InvLinMom;

static void ilm_init(InvLinMom *m, int nf) { memset(m, 0, sizeof(*m)); m->nf = nf; }
static size_t ilm_bytes(const InvLinMom *m) { return (size_t)NC * ((size_t)m->nf + 1u) * sizeof(int32_t); }

static int ilm_predict(const InvLinMom *m, const Complex62 *cx, const Frame *fr) {
    int32_t x[MOM_MAX];
    compute_moments(cx, fr, m->nf, x);
    int best = 0; int64_t bs = INT64_MIN;
    for (int y = 0; y < NC; y++) {
        int64_t s = (int64_t)m->b[y] * 256;
        for (int j = 0; j < m->nf; j++) s += (int64_t)m->W[y][j] * x[j];
        if (s > bs) { bs = s; best = y; }
    }
    return best;
}

static void ilm_train_step(InvLinMom *m, const Complex62 *cx, const Frame *fr) {
    int32_t x[MOM_MAX];
    compute_moments(cx, fr, m->nf, x);
    int y = fr->y;
    int pred = ilm_predict(m, cx, fr);
    if (pred == y) return;
    m->b[y] += 1; m->b[pred] -= 1;
    for (int j = 0; j < m->nf; j++) {
        int32_t dx = rshift_i32(x[j], 2);
        m->W[y][j]    = clamp_i32(m->W[y][j]    + dx, -65535, 65535);
        m->W[pred][j] = clamp_i32(m->W[pred][j] - dx, -65535, 65535);
    }
}

/* =========================================================================
 * 8. MODEL 3: Pure-Integer 2-Layer MLP (20f -> 32 -> 6, ReLU, 0-FP Q8 SGD)
 * ========================================================================= */
#define MLP_H 32
typedef struct {
    int32_t W1m[MLP_H][MOM_MAX]; /* master Q12 weights during training */
    int32_t b1[MLP_H];
    int32_t W2m[NC][MLP_H];
    int32_t b2[NC];
    int16_t W1[MLP_H][MOM_MAX];  /* inference Q8 weights */
    int16_t W2[NC][MLP_H];
    int     nf;
} IntMLP;

static void imlp_init(IntMLP *m, int nf, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->nf = nf;
    uint64_t rng = seed ^ 0xA5A5ULL;
    for (int i = 0; i < MLP_H; i++) {
        for (int j = 0; j < nf; j++) {
            int32_t w = (int32_t)(xs64(&rng) % 97ULL) - 48;
            m->W1[i][j] = (int16_t)w;
            m->W1m[i][j] = w * 16;
        }
    }
    for (int y = 0; y < NC; y++) {
        for (int i = 0; i < MLP_H; i++) {
            int32_t w = (int32_t)(xs64(&rng) % 81ULL) - 40;
            m->W2[y][i] = (int16_t)w;
            m->W2m[y][i] = w * 16;
        }
    }
}
static size_t imlp_bytes(const IntMLP *m) {
    return (size_t)MLP_H * (size_t)m->nf * sizeof(int16_t)
         + (size_t)NC * MLP_H * sizeof(int16_t)
         + (MLP_H + NC) * sizeof(int32_t);
}

static void imlp_forward(const IntMLP *m, const int32_t x[MOM_MAX], int32_t h[MLP_H], int32_t s[NC]) {
    for (int i = 0; i < MLP_H; i++) {
        int32_t z = m->b1[i];
        for (int j = 0; j < m->nf; j++) z += (int32_t)m->W1[i][j] * x[j];
        h[i] = (z > 0) ? clamp_i32(z >> 8, 0, 1024) : 0;
    }
    for (int y = 0; y < NC; y++) {
        int32_t z = m->b2[y];
        for (int i = 0; i < MLP_H; i++) z += (int32_t)m->W2[y][i] * h[i];
        s[y] = rshift_i32(z, 8);
    }
}

static int imlp_predict(const IntMLP *m, const Complex62 *cx, const Frame *fr) {
    int32_t x[MOM_MAX], h[MLP_H], s[NC];
    compute_moments(cx, fr, m->nf, x);
    imlp_forward(m, x, h, s);
    int best = 0;
    for (int y = 1; y < NC; y++) if (s[y] > s[best]) best = y;
    return best;
}

static void imlp_train_step(IntMLP *m, const Complex62 *cx, const Frame *fr) {
    int32_t x[MOM_MAX], h[MLP_H], s[NC];
    compute_moments(cx, fr, m->nf, x);
    imlp_forward(m, x, h, s);
    int y = fr->y, pred = 0;
    for (int k = 1; k < NC; k++) if (s[k] > s[pred]) pred = k;
    int32_t runner = -1000000000; int r_idx = (y + 1) % NC;
    for (int k = 0; k < NC; k++) if (k != y && s[k] > runner) { runner = s[k]; r_idx = k; }
    if (pred == y && (s[y] - runner) > 128) return;
    int neg = (pred != y) ? pred : r_idx;

    int32_t dh[MLP_H];
    for (int i = 0; i < MLP_H; i++) dh[i] = (h[i] > 0) ? ((int32_t)m->W2[y][i] - (int32_t)m->W2[neg][i]) : 0;

    m->b2[y]   = clamp_i32(m->b2[y]   + 64, -1000000, 1000000);
    m->b2[neg] = clamp_i32(m->b2[neg] - 64, -1000000, 1000000);
    for (int i = 0; i < MLP_H; i++) {
        if (h[i] > 0) {
            int32_t d2 = (h[i] + 1) >> 1;
            m->W2m[y][i]   = clamp_i32(m->W2m[y][i]   + d2, -65536, 65536);
            m->W2m[neg][i] = clamp_i32(m->W2m[neg][i] - d2, -65536, 65536);
            m->W2[y][i]    = (int16_t)rshift_i32(m->W2m[y][i], 4);
            m->W2[neg][i]  = (int16_t)rshift_i32(m->W2m[neg][i], 4);

            m->b1[i] = clamp_i32(m->b1[i] + rshift_i32(dh[i], 1), -1000000, 1000000);
            for (int j = 0; j < m->nf; j++) {
                int32_t d1 = rshift_i32(dh[i] * x[j], 9);
                m->W1m[i][j] = clamp_i32(m->W1m[i][j] + d1, -65536, 65536);
                m->W1[i][j]  = (int16_t)rshift_i32(m->W1m[i][j], 4);
            }
        }
    }
}

/* =========================================================================
 * 9. MODEL 4 / 5a / 5b / 5c: A_5 Face-Shared I-Hodge-TM
 *    use_ta == 0: bench2 dead-clause re-seeding + integer margin perceptron
 *    use_ta == 1: real online CoTM-style Type Ia / Ib / II TA literal learning
 *                 with top-l_max literal selection (so high-index bits aren't starved)
 * ========================================================================= */
#define HTM_C 192
#define HTM_MAXL 8
typedef struct {
    uint64_t pm[HTM_C];
    uint64_t nm[HTM_C];
    int8_t   ta[HTM_C][FACE_LITS];
    int8_t   W1[HTM_C][NC]; /* cnt >= 1 */
    int8_t   W2[HTM_C][NC]; /* cnt >= 2 */
    int8_t   W4[HTM_C][NC]; /* cnt >= 4 */
    int32_t  b[NC];
    uint32_t age[HTM_C];
    uint32_t hits[HTM_C];
    uint8_t  n_inc[HTM_C];
    int      l_max;
    int      use_ta;
    uint64_t rng;
} HodgeTM;

static void htm_sync_one(HodgeTM *m, int c) {
    int best_l[HTM_MAXL];
    int best_v[HTM_MAXL];
    int lim = (m->l_max > HTM_MAXL) ? HTM_MAXL : m->l_max;
    int ni = 0;
    for (int l = 0; l < FACE_LITS; l++) {
        int v = m->ta[c][l];
        if (v <= 0) continue;
        if (ni < lim) {
            int p = ni++;
            while (p > 0 && v > best_v[p - 1]) {
                best_v[p] = best_v[p - 1]; best_l[p] = best_l[p - 1]; p--;
            }
            best_v[p] = v; best_l[p] = l;
        } else if (v > best_v[lim - 1]) {
            int p = lim - 1;
            while (p > 0 && v > best_v[p - 1]) {
                best_v[p] = best_v[p - 1]; best_l[p] = best_l[p - 1]; p--;
            }
            best_v[p] = v; best_l[p] = l;
        }
    }
    uint64_t pm = 0, nm = 0;
    for (int k = 0; k < ni; k++) {
        int l = best_l[k];
        if (l < FACE_BITS) pm |= (1ULL << l);
        else               nm |= (1ULL << (l - FACE_BITS));
    }
    m->n_inc[c] = (uint8_t)ni;
    m->pm[c] = pm;
    m->nm[c] = nm;
}

static void htm_init(HodgeTM *m, int l_max, int use_ta, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->l_max = l_max;
    m->use_ta = use_ta;
    m->rng = seed ^ (use_ta ? 0x2468ULL : 0x1234ULL);
    for (int c = 0; c < HTM_C; c++) {
        if (use_ta) {
            for (int l = 0; l < FACE_LITS; l++) m->ta[c][l] = -2;
            /* Symmetry-breaking initial seed: 2 random literals included + mild class preference */
            for (int k = 0; k < 2; k++) m->ta[c][xs64(&m->rng) % FACE_LITS] = 2;
            m->W1[c][c % NC] = 4;
        } else {
            for (int l = 0; l < FACE_LITS; l++) m->ta[c][l] = -8;
            int k0 = (l_max <= 2) ? 2 : (3 + (c % 3));
            for (int k = 0; k < k0; k++) m->ta[c][xs64(&m->rng) % FACE_LITS] = 4;
        }
        htm_sync_one(m, c);
    }
}

static size_t htm_bytes(const HodgeTM *m) {
    /* Packed inference: l_max uint8 literal IDs + 3*NC int8 weights per clause + NC biases */
    return (size_t)HTM_C * ((size_t)m->l_max + 3u * NC) + NC * sizeof(int32_t);
}

static void htm_scores(const HodgeTM *m, const uint64_t fm[NF], int32_t sc[NC], uint8_t fcnt[HTM_C]) {
    for (int y = 0; y < NC; y++) sc[y] = m->b[y];
    for (int c = 0; c < HTM_C; c++) {
        uint64_t pm = m->pm[c], nm = m->nm[c];
        if ((pm | nm) == 0ULL) { fcnt[c] = 0; continue; }
        int cnt = 0;
        for (int f = 0; f < NF; f++) {
            uint64_t bits = fm[f];
            cnt += (((bits & pm) == pm) & ((~bits & nm) == nm));
        }
        fcnt[c] = (uint8_t)cnt;
        if (cnt >= 1) { for (int y = 0; y < NC; y++) sc[y] += m->W1[c][y]; }
        if (cnt >= 2) { for (int y = 0; y < NC; y++) sc[y] += m->W2[c][y]; }
        if (cnt >= 4) { for (int y = 0; y < NC; y++) sc[y] += m->W4[c][y]; }
    }
}

static int htm_predict(const HodgeTM *m, const Complex62 *cx, const Frame *fr) {
    HodgeState hs;
    compute_hodge_int(cx, fr, 0, &hs);
    uint64_t fm[NF];
    for (int f = 0; f < NF; f++) fm[f] = encode_face_bits(cx, f, &hs);
    int32_t sc[NC]; uint8_t fcnt[HTM_C];
    htm_scores(m, fm, sc, fcnt);
    int best = 0;
    for (int y = 1; y < NC; y++) if (sc[y] > sc[best]) best = y;
    return best;
}

static void htm_train_step(HodgeTM *m, const Complex62 *cx, const Frame *fr, int allow_struct) {
    HodgeState hs;
    compute_hodge_int(cx, fr, 0, &hs);
    uint64_t fm[NF];
    for (int f = 0; f < NF; f++) fm[f] = encode_face_bits(cx, f, &hs);
    int32_t sc[NC]; uint8_t fcnt[HTM_C];
    htm_scores(m, fm, sc, fcnt);

    int y = fr->y, pred = 0;
    for (int k = 1; k < NC; k++) if (sc[k] > sc[pred]) pred = k;
    int32_t runner = -1000000; int r_idx = (y + 1) % NC;
    for (int k = 0; k < NC; k++) if (k != y && sc[k] > runner) { runner = sc[k]; r_idx = k; }

    int f_hot = 0; int32_t hot_e = -1;
    for (int f = 0; f < NF; f++) {
        int32_t en = iabs32(hs.curl[f]) + iabs32(hs.vdiv_fmax[f]);
        if (en > hot_e) { hot_e = en; f_hot = f; }
    }

    if (!m->use_ta) {
        for (int c = 0; c < HTM_C; c++) {
            m->age[c]++;
            if (fcnt[c] >= 1 && fcnt[c] < NF) m->hits[c]++;
        }
        if (pred == y && (sc[y] - runner) > 96) return;
        int neg = (pred != y) ? pred : r_idx;
        m->b[y] += 1; m->b[neg] -= 1;
        for (int c = 0; c < HTM_C; c++) {
            int cnt = fcnt[c];
            if (cnt >= 1 && cnt < NF) {
                m->W1[c][y]   = (int8_t)clamp_i32(m->W1[c][y]   + 2, -127, 127);
                m->W1[c][neg] = (int8_t)clamp_i32(m->W1[c][neg] - 2, -127, 127);
            }
            if (cnt >= 2) {
                m->W2[c][y]   = (int8_t)clamp_i32(m->W2[c][y]   + 2, -127, 127);
                m->W2[c][neg] = (int8_t)clamp_i32(m->W2[c][neg] - 2, -127, 127);
            }
            if (cnt >= 4) {
                m->W4[c][y]   = (int8_t)clamp_i32(m->W4[c][y]   + 2, -127, 127);
                m->W4[c][neg] = (int8_t)clamp_i32(m->W4[c][neg] - 2, -127, 127);
            }
            if (allow_struct && m->age[c] >= 128 && m->hits[c] == 0 && (xs64(&m->rng) & 3ULL) == 0) {
                for (int l = 0; l < FACE_LITS; l++) m->ta[c][l] = -8;
                int k0 = (m->l_max <= 2) ? 2 : (3 + (c % 3));
                for (int k = 0; k < k0; k++) {
                    int b = (int)(xs64(&m->rng) % FACE_BITS);
                    int l = ((fm[f_hot] >> b) & 1ULL) ? b : (b + FACE_BITS);
                    m->ta[c][l] = 4;
                }
                for (int k = 0; k < NC; k++) { m->W1[c][k] = 0; m->W2[c][k] = 0; m->W4[c][k] = 0; }
                m->age[c] = 0; m->hits[c] = 0;
                htm_sync_one(m, c);
            }
        }
        return;
    }

    /* Real online CoTM-style Type Ia / Ib / II Tsetlin Automaton feedback */
    const int32_t T = 192;
    int neg = (pred != y) ? pred : r_idx;
    if (pred == y && (sc[y] - runner) > T) return;

    int32_t py_num = T - clamp_i32(sc[y],   -T, T); /* [0, 2T] */
    int32_t pn_num = T + clamp_i32(sc[neg], -T, T); /* [0, 2T] */
    int do_y   = ((int32_t)(xs64(&m->rng) % (uint64_t)(2 * T)) <= py_num) || (pred != y);
    int do_neg = ((int32_t)(xs64(&m->rng) % (uint64_t)(2 * T)) <= pn_num) || (pred != y);

    if (do_y)   m->b[y] += 1;
    if (do_neg) m->b[neg] -= 1;

    for (int c = 0; c < HTM_C; c++) {
        int cnt = fcnt[c];
        int empty = (m->n_inc[c] == 0);

        /* Integer weight updates */
        if (cnt >= 1 && cnt < NF) {
            if (do_y)   m->W1[c][y]   = (int8_t)clamp_i32(m->W1[c][y]   + 2, -127, 127);
            if (do_neg) m->W1[c][neg] = (int8_t)clamp_i32(m->W1[c][neg] - 2, -127, 127);
        }
        if (cnt >= 2) {
            if (do_y)   m->W2[c][y]   = (int8_t)clamp_i32(m->W2[c][y]   + 2, -127, 127);
            if (do_neg) m->W2[c][neg] = (int8_t)clamp_i32(m->W2[c][neg] - 2, -127, 127);
        }
        if (cnt >= 4) {
            if (do_y)   m->W4[c][y]   = (int8_t)clamp_i32(m->W4[c][y]   + 2, -127, 127);
            if (do_neg) m->W4[c][neg] = (int8_t)clamp_i32(m->W4[c][neg] - 2, -127, 127);
        }
        if (!allow_struct) continue;

        /* Pick a firing face (random reservoir over matching faces; f_hot if empty) */
        int f_fire = f_hot;
        if (cnt >= 1 && !empty) {
            uint64_t pm = m->pm[c], nm = m->nm[c];
            int pick = (int)(xs64(&m->rng) % (uint64_t)cnt);
            for (int f = 0; f < NF; f++) {
                uint64_t bits = fm[f];
                if (((bits & pm) == pm) && ((~bits & nm) == nm)) {
                    if (pick-- == 0) { f_fire = f; break; }
                }
            }
        }
        uint64_t fb = fm[f_fire];
        int changed = 0;

        /* Type I feedback on positive target y (s = 5; only if clause has non-negative affinity for y) */
        if (do_y && m->W1[c][y] >= 0 && (xs64(&m->rng) & 3ULL) == 0) {
            if (cnt >= 1 || empty) {
                /* Type Ia: reinforce true literals on f_fire, weaken false literals */
                for (int l = 0; l < FACE_LITS; l++) {
                    int bit = (l < FACE_BITS) ? (int)((fb >> l) & 1ULL) : (1 - (int)((fb >> (l - FACE_BITS)) & 1ULL));
                    uint64_t r = xs64(&m->rng) % 5ULL;
                    int8_t v = m->ta[c][l];
                    if (bit) {
                        if (r != 0 && v < 63) { m->ta[c][l] = (int8_t)(v + 1); changed = 1; }
                    } else {
                        if (r == 0 && v > -64) { m->ta[c][l] = (int8_t)(v - 1); changed = 1; }
                    }
                }
            } else {
                /* Type Ib: shrink non-firing clause to combat overfitting */
                for (int l = 0; l < FACE_LITS; l++) {
                    if ((xs64(&m->rng) % 5ULL) == 0 && m->ta[c][l] > -64) {
                        m->ta[c][l]--; changed = 1;
                    }
                }
            }
        }

        /* Type II feedback: clause fired on wrong class neg with positive weight -> include a false literal */
        if (do_neg && cnt >= 1 && m->W1[c][neg] > 0 && (xs64(&m->rng) & 1ULL) == 0) {
            for (int l = 0; l < FACE_LITS; l++) {
                int bit = (l < FACE_BITS) ? (int)((fb >> l) & 1ULL) : (1 - (int)((fb >> (l - FACE_BITS)) & 1ULL));
                if (!bit && m->ta[c][l] <= 0) {
                    m->ta[c][l]++; changed = 1;
                }
            }
        }

        if (changed) htm_sync_one(m, c);
    }
}

/* =========================================================================
 * 10. Main Benchmark Suite (5 Seeds, Canonical-Train & SO(3)-Aug-Train)
 * ========================================================================= */
static void run_suite(const Complex62 *dodec, int train_so3) {
    const int N_TR = 600, N_TE = 1200, EPOCHS = 20, SEEDS = 5;
    Frame *tr    = (Frame *)malloc(sizeof(Frame) * N_TR);
    Frame *te_al = (Frame *)malloc(sizeof(Frame) * N_TE);
    Frame *te_r  = (Frame *)malloc(sizeof(Frame) * N_TE);
    Frame *te_n  = (Frame *)malloc(sizeof(Frame) * N_TE);
    Frame *te_sh = (Frame *)malloc(sizeof(Frame) * N_TE);
    if (!tr || !te_al || !te_r || !te_n || !te_sh) { fprintf(stderr, "OOM\n"); exit(1); }

    enum { NM = 8 };
    const char *names[NM] = {
        "1.  Flat-62V Tsetlin (no A5 share)",
        "2a. I-Linear Moments (14f clamped)",
        "2b. I-Linear Moments (20f rich)",
        "3.  I-MLP (20f->32->6, 0-FP int16)",
        "4.  Rand2Complex-TM (L<=5, TA)",
        "5a. I-Hodge-TM (L<=5, re-seed)",
        "5b. I-Hodge-TM (L<=5, Type Ia/II)",
        "5c. I-Hodge-TM (L<=8, Type Ia/II)"
    };
    double acc[NM][4], us_inf[NM], kb[NM];
    memset(acc, 0, sizeof(acc));
    memset(us_inf, 0, sizeof(us_inf));

    for (int s = 0; s < SEEDS; s++) {
        uint64_t sd = 42ULL + (uint64_t)s * 101ULL;
        Complex62 rcx;
        build_random_complex(dodec, &rcx, sd);
        gen_dataset(dodec, tr,    N_TR, train_so3, 0.10, 1.5, 2.8, sd);
        gen_dataset(dodec, te_al, N_TE, 0,         0.10, 1.5, 2.8, sd + 1000);
        gen_dataset(dodec, te_r,  N_TE, 1,         0.10, 1.5, 2.8, sd + 2000);
        gen_dataset(dodec, te_n,  N_TE, 1,         0.25, 1.5, 2.8, sd + 3000);
        gen_dataset(dodec, te_sh, N_TE, 1,         0.10, 0.9, 5.0, sd + 4000);

        FlatTM m0; InvLinMom m1, m2; IntMLP m3; HodgeTM m4, m5, m6, m7;
        ftm_init(&m0, sd);
        ilm_init(&m1, 14);
        ilm_init(&m2, 20);
        imlp_init(&m3, 20, sd);
        htm_init(&m4, 5, 1, sd);
        htm_init(&m5, 5, 0, sd);
        htm_init(&m6, 5, 1, sd);
        htm_init(&m7, 8, 1, sd);

        uint64_t shuf = sd ^ 0x9999ULL;
        for (int ep = 0; ep < EPOCHS; ep++) {
            int allow_struct = (ep < EPOCHS - 3);
            for (int i = 0; i < N_TR; i++) {
                const Frame *f = &tr[xs64(&shuf) % (uint64_t)N_TR];
                ftm_train_step(&m0, dodec, f);
                ilm_train_step(&m1, dodec, f);
                ilm_train_step(&m2, dodec, f);
                imlp_train_step(&m3, dodec, f);
                htm_train_step(&m4, &rcx,  f, allow_struct);
                htm_train_step(&m5, dodec, f, allow_struct);
                htm_train_step(&m6, dodec, f, allow_struct);
                htm_train_step(&m7, dodec, f, allow_struct);
            }
        }
        kb[0] = (double)ftm_bytes() / 1024.0;
        kb[1] = (double)ilm_bytes(&m1) / 1024.0;
        kb[2] = (double)ilm_bytes(&m2) / 1024.0;
        kb[3] = (double)imlp_bytes(&m3) / 1024.0;
        kb[4] = (double)htm_bytes(&m4) / 1024.0;
        kb[5] = (double)htm_bytes(&m5) / 1024.0;
        kb[6] = (double)htm_bytes(&m6) / 1024.0;
        kb[7] = (double)htm_bytes(&m7) / 1024.0;

        Frame *sets[4] = {te_al, te_r, te_n, te_sh};
        for (int ti = 0; ti < 4; ti++) {
            for (int mi = 0; mi < NM; mi++) {
                int ok = 0;
                uint64_t t0 = now_ns();
                for (int i = 0; i < N_TE; i++) {
                    int p = 0;
                    if      (mi == 0) p = ftm_predict(&m0, dodec, &sets[ti][i]);
                    else if (mi == 1) p = ilm_predict(&m1, dodec, &sets[ti][i]);
                    else if (mi == 2) p = ilm_predict(&m2, dodec, &sets[ti][i]);
                    else if (mi == 3) p = imlp_predict(&m3, dodec, &sets[ti][i]);
                    else if (mi == 4) p = htm_predict(&m4, &rcx,  &sets[ti][i]);
                    else if (mi == 5) p = htm_predict(&m5, dodec, &sets[ti][i]);
                    else if (mi == 6) p = htm_predict(&m6, dodec, &sets[ti][i]);
                    else              p = htm_predict(&m7, dodec, &sets[ti][i]);
                    if (p == sets[ti][i].y) ok++;
                }
                uint64_t t1 = now_ns();
                acc[mi][ti] += 100.0 * ok / N_TE;
                if (ti == 1) us_inf[mi] += (double)(t1 - t0) / (1000.0 * N_TE);
            }
        }
    }

    printf("\n=== TRAIN REGIME: %s (6 nonlinear classes, chance=16.7%%, %d seeds, N_tr=%d, N_te=%d) ===\n",
           train_so3 ? "Full SO(3) Rot-Aug Train" : "Canonical R~I Train (ZERO SO(3) aug!)", SEEDS, N_TR, N_TE);
    printf("%-35s | %6s | %7s | %7s | %9s | %11s | %7s\n",
           "Model (0-FP Pure-Integer Engine)", "KB", "Aligned", "SO(3)", "SO(3)+N25", "SO(3)+Shift", "us/frm");
    printf("-------------------------------------------------------------------------------------------------------\n");
    for (int mi = 0; mi < NM; mi++) {
        printf("%-35s | %5.2fK | %6.1f%% | %6.1f%% | %8.1f%% | %10.1f%% | %7.2f\n",
               names[mi], kb[mi], acc[mi][0] / SEEDS, acc[mi][1] / SEEDS,
               acc[mi][2] / SEEDS, acc[mi][3] / SEEDS, us_inf[mi] / SEEDS);
    }

    free(tr); free(te_al); free(te_r); free(te_n); free(te_sh);
}

int main(int argc, char **argv) {
    printf("BENCH 3: Nonlinear SO(3) & Stuck-Edge Faults — Type Ia/II Hodge-TM vs I-Linear & I-MLP (C99, 0-FP)\n");
    Complex62 dodec;
    build_dodecahedron(&dodec);
    printf("  [OK] Exact regular dodecahedron: 20V, 30E, 12F (B_1 @ B_2 == 0, sum(B_2) == 0)\n");
    if (argc > 1 && strcmp(argv[1], "--verify") == 0) {
        printf("  [OK] --verify passed (skipping benchmark runs)\n");
        return 0;
    }
    run_suite(&dodec, 0);
    run_suite(&dodec, 1);
    return 0;
}
