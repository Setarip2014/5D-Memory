/*
 * bench2_hodge_tsetlin_so3.c
 *
 * Pure-Integer, Zero-FP (in the engine) A_5-Invariant 62-Cell Hodge-VEF
 * Tsetlin Machine (I-Hodge-TM) vs. strong 0-FP controls (and L<=5 ablation) on
 * 6-class 3D spherical vector-field & chiral-vortex sensing under unseen
 * Haar-uniform 3D SO(3) rotations, sensor noise, and stuck-high faults.
 *
 * Portable across macOS (Apple Silicon / Intel) and Linux:
 *   cc -O3 -std=c99 -Wall -Wextra -Werror -o bench2_hodge_tsetlin_so3 bench2_hodge_tsetlin_so3.c -lm
 *
 * Note:
 *   - Floating point (double + -lm) is used ONLY in the synthetic 3D spherical
 *     dataset generator and topology setup/printing.
 *   - ALL model feature extraction (B_1 divergence, B_2^T curl, thermometer
 *     booleanization), training (dead-clause re-seeding + integer margin weights), and
 *     inference (SWAR uint64_t / uint16_t clauses) are 100% pure integer (0 FP).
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
#define NC 6   /* 6 spherical field classes */

/* =========================================================================
 * 1. Exact Regular Dodecahedron Topology (20V, 30E, 12F, B_1 @ B_2 == 0)
 * ========================================================================= */
typedef struct { double x, y, z; } Vec3;

typedef struct {
    Vec3 V[NV];
    int  eu[NE], ev[NE];           /* oriented edges eu -> ev */
    Vec3 emid[NE], edir[NE];       /* midpoint and unit tangent */
    int  fv[NF][5];                /* 5 vertices CCW around outward normal */
    int  fe[NF][5];                /* 5 boundary edges */
    int8_t fs[NF][5];              /* +1 if eu->ev aligns with CCW, else -1 */
    Vec3 fn[NF];                   /* outward unit normal */
    int  fopp[NF];                 /* antipodal face index */
    int  fadj[NF][5];              /* 5 edge-adjacent faces */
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
        /* Pick top-5 vertices by dot(V[i], n) */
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
        /* Sort 5 vertices CCW around outward normal n */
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

    /* Verify exact discrete Stokes / boundary identity: B_1 @ B_2 == 0 and closed-sphere sum(B_2)==0 */
    int b1b2_err = 0;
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
    int edge_sum_err = 0;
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

    /* Antipodal faces & 5 edge-adjacent neighbors */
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

static inline uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static void build_random_complex(const Complex62 *src, Complex62 *dst, uint64_t seed) {
    *dst = *src;
    uint64_t rng = seed ^ 0xDEADBEEFULL;
    /* Keep exact same 20V & 30E signals, shuffle each face's 5 vertices, 5 edges, signs, opp, adj */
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
 * 2. Synthetic 6-Class Spherical Vector-Field Generator (Test Harness Only)
 * ========================================================================= */
typedef struct {
    int16_t v[NV]; /* quantized [-1000, 1000] (outliers up to +/-2500) */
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

static void gen_dataset(const Complex62 *c, Frame *ds, int N, int full_so3, double noise_sd, int n_stuck, uint64_t seed) {
    uint64_t rng = seed;
    for (int i = 0; i < N; i++) {
        int y = i % NC;
        ds[i].y = y;
        Vec3 a;
        if (full_so3) {
            /* Haar-uniform unit axis on S^2 */
            a = v_norm((Vec3){randn(&rng), randn(&rng), randn(&rng)});
        } else {
            /* Canonical north-pole frame with tiny ~5 deg jitter (NO full SO(3) aug!) */
            a = v_norm((Vec3){0.08 * randn(&rng), 0.08 * randn(&rng), 1.0});
        }
        double amp = 0.8 + 0.4 * randu(&rng); /* +/-20% amplitude variation */

        double vf[NV], ef[NE];
        for (int vi = 0; vi < NV; vi++) {
            double z = v_dot(c->V[vi], a);
            vf[vi] = (y == 2 || y == 5) ? (amp * z) : 0.0;
        }
        for (int ei = 0; ei < NE; ei++) {
            Vec3 p = c->emid[ei];
            Vec3 t = c->edir[ei];
            double z = v_dot(p, a);
            Vec3 w = v_cross(a, p); /* CCW viewed from +a, CW viewed from -a */
            double wt = v_dot(w, t);
            double kn = exp(-3.0 * (1.0 - z));
            double ks = exp(-3.0 * (1.0 + z));
            double val = 0.0;
            if (y == 0)      val = amp * kn * (-wt) * 1.4;                 /* CW monopole at +a */
            else if (y == 1) val = amp * kn * (+wt) * 1.4;                 /* CCW monopole at +a */
            else if (y == 2) val = (vf[c->ev[ei]] - vf[c->eu[ei]]) * 1.1;  /* Pure gradient (zero curl) */
            else if (y == 3) val = amp * (kn * (+wt) + ks * (+wt)) * 1.4;  /* CCW(+a) + CW(-a) dipole */
            else if (y == 4) val = amp * (kn * (-wt) + ks * (+wt)) * 1.4;  /* CW(+a) + CW(-a) double */
            else             val = amp * kn * (-wt) * 1.4 + (vf[c->ev[ei]] - vf[c->eu[ei]]) * 1.1; /* Spiral-source */
            ef[ei] = val;
        }
        for (int vi = 0; vi < NV; vi++) ds[i].v[vi] = q_i16(vf[vi] + noise_sd * randn(&rng));
        for (int ei = 0; ei < NE; ei++) ds[i].e[ei] = q_i16(ef[ei] + noise_sd * randn(&rng));
        for (int k = 0; k < n_stuck; k++) {
            int pos = (int)(xs64(&rng) % (NV + NE));
            int16_t rail = (xs64(&rng) & 1ULL) ? 2500 : -2500;
            if (pos < NV) ds[i].v[pos] = rail;
            else          ds[i].e[pos - NV] = rail;
        }
    }
}

/* =========================================================================
 * 3. PURE-INTEGER (0-FP) HODGE OPERATORS & THERMOMETER ENCODING
 * ========================================================================= */
static inline int32_t iabs32(int32_t x) { return x < 0 ? -x : x; }
static inline int32_t clamp_i32(int32_t x, int32_t lo, int32_t hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline void compute_hodge_int(
    const Complex62 *c, const Frame *fr,
    int32_t curl[NF], int32_t fdiv[NF], int32_t fvmean[NF], int32_t vdiv[NV]
) {
    for (int v = 0; v < NV; v++) vdiv[v] = 0;
    for (int e = 0; e < NE; e++) {
        int32_t ev = fr->e[e];
        vdiv[c->ev[e]] += ev;
        vdiv[c->eu[e]] -= ev;
    }
    for (int f = 0; f < NF; f++) {
        int32_t cs = 0, ds = 0, vs = 0;
        for (int k = 0; k < 5; k++) {
            cs += (int32_t)c->fs[f][k] * (int32_t)fr->e[c->fe[f][k]];
            ds += vdiv[c->fv[f][k]];
            vs += fr->v[c->fv[f][k]];
        }
        curl[f] = cs;
        fdiv[f] = ds;
        fvmean[f] = vs;
    }
}

/* 40 positive boolean literals per face (0 FP, strictly A_5-equivariant!) */
#define FACE_BITS 40
#define FACE_LITS 80
static inline uint64_t encode_face_bits(
    const Complex62 *c, int f,
    const int32_t curl[NF], const int32_t fdiv[NF], const int32_t fvmean[NF]
) {
    int32_t cf = curl[f];
    int32_t co = curl[c->fopp[f]];
    int32_t df = fdiv[f];
    int32_t vf = fvmean[f];
    int32_t c_min = 1000000, c_max = -1000000;
    for (int k = 0; k < 5; k++) {
        int32_t cn = curl[c->fadj[f][k]];
        if (cn < c_min) c_min = cn;
        if (cn > c_max) c_max = cn;
    }
    uint64_t m = 0;
    int b = 0;
    const int32_t tc[8] = {-1800, -1100, -600, -250, 250, 600, 1100, 1800};
    for (int i = 0; i < 8; i++) if (cf > tc[i]) m |= (1ULL << b++); else b++;
    for (int i = 0; i < 8; i++) if (co > tc[i]) m |= (1ULL << b++); else b++;
    const int32_t td[6] = {-2500, -1200, -400, 400, 1200, 2500};
    for (int i = 0; i < 6; i++) if (df > td[i]) m |= (1ULL << b++); else b++;
    const int32_t tv[6] = {-3000, -1600, -500, 500, 1600, 3000};
    for (int i = 0; i < 6; i++) if (vf > tv[i]) m |= (1ULL << b++); else b++;
    const int32_t ta[6] = {-1100, -500, -150, 150, 500, 1100};
    for (int i = 0; i < 6; i++) if (c_min > ta[i]) m |= (1ULL << b++); else b++;
    for (int i = 0; i < 6; i++) if (c_max > ta[i]) m |= (1ULL << b++); else b++;
    return m;
}

/* =========================================================================
 * 4. MODEL A: A_5 Face-Shared I-Hodge-TM (also used for Rand2Complex & L=5)
 *    Pools each shared clause across all 12 faces via bounded boolean
 *    count thresholds (cnt >= 1, cnt >= 2, cnt >= 4) — exact A_5 invariance!
 * ========================================================================= */
#define HTM_C 192  /* 192 shared clauses; packed lit IDs + 3*NC int8 weights + biases -> 3.77-4.34 KB */
typedef struct {
    uint64_t pm[HTM_C];     /* positive 40-bit literal mask */
    uint64_t nm[HTM_C];     /* negated  40-bit literal mask */
    uint8_t  lit[HTM_C][5]; /* included literal IDs (0..79) */
    int8_t   ta[HTM_C][FACE_LITS];
    int8_t   W1[HTM_C][NC]; /* weight for (cnt >= 1) */
    int8_t   W2[HTM_C][NC]; /* weight for (cnt >= 2) */
    int8_t   W4[HTM_C][NC]; /* weight for (cnt >= 4) */
    int32_t  b[NC];
    uint32_t age[HTM_C];    /* steps since init/recycle */
    uint32_t hits[HTM_C];   /* times fired with 1 <= cnt < NF */
    int      n_inc[HTM_C];
    int      l_max;
    uint64_t rng;
} HodgeTM;

static void htm_sync_one(HodgeTM *m, int c) {
    int ni = 0;
    uint64_t pm = 0, nm = 0;
    for (int l = 0; l < FACE_LITS && ni < m->l_max; l++) {
        if (m->ta[c][l] > 0) {
            m->lit[c][ni++] = (uint8_t)l;
            if (l < FACE_BITS) pm |= (1ULL << l);
            else               nm |= (1ULL << (l - FACE_BITS));
        }
    }
    m->n_inc[c] = ni;
    m->pm[c] = pm;
    m->nm[c] = nm;
}

static void htm_sync(HodgeTM *m) {
    for (int c = 0; c < HTM_C; c++) htm_sync_one(m, c);
}

static void htm_init(HodgeTM *m, int l_max, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->l_max = l_max;
    m->rng = seed ^ 0x1234ULL;
    for (int c = 0; c < HTM_C; c++) {
        for (int l = 0; l < FACE_LITS; l++) m->ta[c][l] = -8;
        int k0 = (l_max <= 2) ? ((c % 4 == 0) ? 1 : 2) : (3 + (c % 3));
        for (int k = 0; k < k0; k++) {
            int l = (int)(xs64(&m->rng) % FACE_LITS);
            m->ta[c][l] = 4;
        }
    }
    htm_sync(m);
}

static size_t htm_bytes(const HodgeTM *m) {
    /* Packed inference: l_max uint8 literal IDs + 3*NC int8 weights per clause + NC biases */
    /* (10B/clause for unpacked 40-bit pm/nm masks adds <= 1.5 KB in SRAM at load time) */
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
    int32_t curl[NF], fdiv[NF], fvmean[NF], vdiv[NV], sc[NC];
    uint64_t fm[NF];
    uint8_t fcnt[HTM_C];
    compute_hodge_int(cx, fr, curl, fdiv, fvmean, vdiv);
    for (int f = 0; f < NF; f++) fm[f] = encode_face_bits(cx, f, curl, fdiv, fvmean);
    htm_scores(m, fm, sc, fcnt);
    int best = 0;
    for (int y = 1; y < NC; y++) if (sc[y] > sc[best]) best = y;
    return best;
}

static void htm_train_step(HodgeTM *m, const Complex62 *cx, const Frame *fr, int allow_recycle) {
    int32_t curl[NF], fdiv[NF], fvmean[NF], vdiv[NV], sc[NC];
    uint64_t fm[NF];
    uint8_t fcnt[HTM_C];
    compute_hodge_int(cx, fr, curl, fdiv, fvmean, vdiv);
    for (int f = 0; f < NF; f++) fm[f] = encode_face_bits(cx, f, curl, fdiv, fvmean);
    htm_scores(m, fm, sc, fcnt);
    for (int c = 0; c < HTM_C; c++) {
        m->age[c]++;
        if (fcnt[c] >= 1 && fcnt[c] < NF) m->hits[c]++;
    }
    int y = fr->y;
    int pred = 0;
    for (int k = 1; k < NC; k++) if (sc[k] > sc[pred]) pred = k;
    int runner = -1000000, r_idx = (y + 1) % NC;
    for (int k = 0; k < NC; k++) {
        if (k != y && sc[k] > runner) { runner = sc[k]; r_idx = k; }
    }
    if (pred == y && (sc[y] - runner) > 96) return; /* integer margin gate */
    int neg = (pred != y) ? pred : r_idx;

    m->b[y] += 1;
    m->b[neg] -= 1;
    /* Find the most energetic face (|curl| + |div|) for dead-clause re-seeding */
    int f_hot = 0; int32_t hot_e = -1;
    for (int f = 0; f < NF; f++) {
        int32_t en = iabs32(curl[f]) + iabs32(fdiv[f]);
        if (en > hot_e) { hot_e = en; f_hot = f; }
    }
    for (int c = 0; c < HTM_C; c++) {
        int cnt = fcnt[c];
        if (cnt >= 1 && cnt < NF) {
            m->W1[c][y]   = (int8_t)clamp_i32(m->W1[c][y] + 2, -127, 127);
            m->W1[c][neg] = (int8_t)clamp_i32(m->W1[c][neg] - 2, -127, 127);
        }
        if (cnt >= 2) {
            m->W2[c][y]   = (int8_t)clamp_i32(m->W2[c][y] + 2, -127, 127);
            m->W2[c][neg] = (int8_t)clamp_i32(m->W2[c][neg] - 2, -127, 127);
        }
        if (cnt >= 4) {
            m->W4[c][y]   = (int8_t)clamp_i32(m->W4[c][y] + 2, -127, 127);
            m->W4[c][neg] = (int8_t)clamp_i32(m->W4[c][neg] - 2, -127, 127);
        }
        /* Only recycle clauses that stayed genuinely dead/trivial over >=128 frames
         * (never destroy a selective, trained clause just because it missed 1 frame). */
        if (allow_recycle && m->age[c] >= 128 && m->hits[c] == 0 && (xs64(&m->rng) & 3ULL) == 0) {
            for (int l = 0; l < FACE_LITS; l++) m->ta[c][l] = -8;
            int k0 = (m->l_max <= 2) ? 2 : (3 + (c % 3));
            for (int k = 0; k < k0; k++) {
                int b = (int)(xs64(&m->rng) % FACE_BITS);
                int l = ((fm[f_hot] >> b) & 1ULL) ? b : (b + FACE_BITS);
                m->ta[c][l] = 4;
            }
            for (int k = 0; k < NC; k++) { m->W1[c][k] = 0; m->W2[c][k] = 0; m->W4[c][k] = 0; }
            m->age[c] = 0;
            m->hits[c] = 0;
            htm_sync_one(m, c);
        }
    }
}

/* =========================================================================
 * 5. MODEL B: Flat Un-Pooled Tsetlin (20V-only or 62-cell without A_5 share)
 * ========================================================================= */
#define FTM_C    256
#define FTM_BITS 256
#define FTM_LITS 512
typedef struct {
    uint16_t lit0[FTM_C], lit1[FTM_C];
    int8_t   W[FTM_C][NC];
    int32_t  b[NC];
    int      use_hodge;
    uint64_t rng;
} FlatTM;

static void ftm_init(FlatTM *m, int use_hodge, uint64_t seed) {
    memset(m, 0, sizeof(*m));
    m->use_hodge = use_hodge;
    m->rng = seed ^ 0x5678ULL;
    for (int c = 0; c < FTM_C; c++) {
        m->lit0[c] = (uint16_t)(xs64(&m->rng) % FTM_LITS);
        m->lit1[c] = (uint16_t)(xs64(&m->rng) % FTM_LITS);
    }
}
static size_t ftm_bytes(void) { return (size_t)FTM_C * (4u + NC) + NC * sizeof(int32_t); }

static void ftm_encode(const Complex62 *cx, const Frame *fr, int use_hodge, uint64_t w[4]) {
    w[0] = w[1] = w[2] = w[3] = 0;
    int b = 0;
    const int32_t th[4] = {-700, -200, 200, 700};
    for (int i = 0; i < NV; i++)
        for (int t = 0; t < 4; t++) {
            if (fr->v[i] > th[t]) w[b >> 6] |= (1ULL << (b & 63));
            b++;
        }
    if (!use_hodge) return;
    int32_t curl[NF], fdiv[NF], fvmean[NF], vdiv[NV];
    compute_hodge_int(cx, fr, curl, fdiv, fvmean, vdiv);
    const int32_t tc[4] = {-1100, -300, 300, 1100};
    for (int f = 0; f < NF; f++)
        for (int t = 0; t < 4; t++) {
            if (curl[f] > tc[t]) w[b >> 6] |= (1ULL << (b & 63));
            b++;
        }
    const int32_t td[4] = {-1500, -400, 400, 1500};
    for (int f = 0; f < NF; f++)
        for (int t = 0; t < 4; t++) {
            if (fdiv[f] > td[t]) w[b >> 6] |= (1ULL << (b & 63));
            b++;
        }
    for (int e = 0; e < NE && b < 256; e++)
        for (int t = 1; t <= 2 && b < 256; t++) {
            if (fr->e[e] > th[t]) w[b >> 6] |= (1ULL << (b & 63));
            b++;
        }
}

static inline int get_lit256(const uint64_t w[4], int l) {
    int b = l & 255;
    int bit = (int)((w[b >> 6] >> (b & 63)) & 1ULL);
    return (l < 256) ? bit : (1 - bit);
}

static int ftm_predict(const FlatTM *m, const Complex62 *cx, const Frame *fr) {
    uint64_t w[4];
    ftm_encode(cx, fr, m->use_hodge, w);
    int32_t sc[NC];
    for (int y = 0; y < NC; y++) sc[y] = m->b[y];
    for (int c = 0; c < FTM_C; c++) {
        if (get_lit256(w, m->lit0[c]) && get_lit256(w, m->lit1[c])) {
            for (int y = 0; y < NC; y++) sc[y] += m->W[c][y];
        }
    }
    int best = 0;
    for (int y = 1; y < NC; y++) if (sc[y] > sc[best]) best = y;
    return best;
}

static void ftm_train_step(FlatTM *m, const Complex62 *cx, const Frame *fr) {
    uint64_t w[4];
    ftm_encode(cx, fr, m->use_hodge, w);
    int32_t sc[NC];
    for (int y = 0; y < NC; y++) sc[y] = m->b[y];
    for (int c = 0; c < FTM_C; c++) {
        if (get_lit256(w, m->lit0[c]) && get_lit256(w, m->lit1[c])) {
            for (int y = 0; y < NC; y++) sc[y] += m->W[c][y];
        }
    }
    int y = fr->y, pred = 0;
    for (int k = 1; k < NC; k++) if (sc[k] > sc[pred]) pred = k;
    int runner = -1000000, r_idx = (y + 1) % NC;
    for (int k = 0; k < NC; k++) {
        if (k != y && sc[k] > runner) { runner = sc[k]; r_idx = k; }
    }
    if (pred == y && (sc[y] - runner) > 48) return;
    int neg = (pred != y) ? pred : r_idx;
    m->b[y] += 1; m->b[neg] -= 1;
    for (int c = 0; c < FTM_C; c++) {
        if (get_lit256(w, m->lit0[c]) && get_lit256(w, m->lit1[c])) {
            m->W[c][y]   = (int8_t)clamp_i32(m->W[c][y]   + 2, -127, 127);
            m->W[c][neg] = (int8_t)clamp_i32(m->W[c][neg] - 2, -127, 127);
        }
    }
}

/* =========================================================================
 * 6. MODEL C: I-Invariant Integer Linear Moment Classifier (Raw & Clamped)
 * ========================================================================= */
#define ILM_F 14
typedef struct {
    int32_t W[NC][ILM_F];
    int32_t b[NC];
    int     robust; /* 1 = clamp sensor inputs to [-1200,1200] & drop L2 squaring */
} InvLinMom;

static void ilm_init(InvLinMom *m, int robust) { memset(m, 0, sizeof(*m)); m->robust = robust; }
static size_t ilm_bytes(void) { return (size_t)NC * (ILM_F + 1) * sizeof(int32_t); }

static void ilm_feats(const Complex62 *cx, const Frame *fr, int robust, int32_t x[ILM_F]) {
    Frame tmp;
    const Frame *use = fr;
    if (robust) {
        tmp = *fr;
        for (int i = 0; i < NV; i++) tmp.v[i] = (int16_t)clamp_i32(tmp.v[i], -1200, 1200);
        for (int i = 0; i < NE; i++) tmp.e[i] = (int16_t)clamp_i32(tmp.e[i], -1200, 1200);
        use = &tmp;
    }
    int32_t curl[NF], fdiv[NF], fvmean[NF], vdiv[NV];
    compute_hodge_int(cx, use, curl, fdiv, fvmean, vdiv);
    int32_t c_min = 1000000000, c_max = -1000000000, c_l1 = 0, c_l2 = 0, c_2nd_min = 1000000000, c_2nd_max = -1000000000;
    int32_t d_l1 = 0, d_max = -1000000000, v_l1 = 0, copp_prod = 0, cd_prod = 0, c_neg_cnt = 0, c_pos_cnt = 0, v_l2 = 0;
    for (int f = 0; f < NF; f++) {
        int32_t cf = curl[f];
        int32_t df = fdiv[f];
        int32_t vf = fvmean[f];
        if (cf < c_min) { c_2nd_min = c_min; c_min = cf; } else if (cf < c_2nd_min) c_2nd_min = cf;
        if (cf > c_max) { c_2nd_max = c_max; c_max = cf; } else if (cf > c_2nd_max) c_2nd_max = cf;
        c_l1 += iabs32(cf);
        c_l2 += robust ? iabs32(cf) : ((cf * cf) >> 12);
        d_l1 += iabs32(df);
        if (iabs32(df) > d_max) d_max = iabs32(df);
        v_l1 += iabs32(vf);
        v_l2 += robust ? iabs32(vf) : ((vf * vf) >> 12);
        copp_prod += robust ? ((clamp_i32(cf, -2000, 2000) * clamp_i32(curl[cx->fopp[f]], -2000, 2000)) >> 12)
                            : ((cf * curl[cx->fopp[f]]) >> 12);
        cd_prod += robust ? ((clamp_i32(cf, -2000, 2000) * clamp_i32(df, -2000, 2000)) >> 12)
                          : ((cf * df) >> 12);
        if (cf < -800) c_neg_cnt++;
        if (cf >  800) c_pos_cnt++;
    }
    x[0] = c_min >> 4;
    x[1] = c_max >> 4;
    x[2] = c_2nd_min >> 4;
    x[3] = c_2nd_max >> 4;
    x[4] = c_l1 >> 7;
    x[5] = c_l2 >> 5;
    x[6] = d_l1 >> 7;
    x[7] = d_max >> 4;
    x[8] = v_l1 >> 7;
    x[9] = v_l2 >> 5;
    x[10] = copp_prod >> 5;
    x[11] = cd_prod >> 5;
    x[12] = c_neg_cnt * 32;
    x[13] = c_pos_cnt * 32;
}

static int ilm_predict(const InvLinMom *m, const Complex62 *cx, const Frame *fr) {
    int32_t x[ILM_F];
    ilm_feats(cx, fr, m->robust, x);
    int best = 0; int64_t bs = INT64_MIN;
    for (int y = 0; y < NC; y++) {
        int64_t s = (int64_t)m->b[y] << 8;
        for (int j = 0; j < ILM_F; j++) s += (int64_t)m->W[y][j] * x[j];
        if (s > bs) { bs = s; best = y; }
    }
    return best;
}

static void ilm_train_step(InvLinMom *m, const Complex62 *cx, const Frame *fr) {
    int32_t x[ILM_F];
    ilm_feats(cx, fr, m->robust, x);
    int y = fr->y;
    int pred = ilm_predict(m, cx, fr);
    if (pred == y) return;
    m->b[y] += 1; m->b[pred] -= 1;
    for (int j = 0; j < ILM_F; j++) {
        m->W[y][j]    = clamp_i32(m->W[y][j]    + (x[j] >> 2), -65535, 65535);
        m->W[pred][j] = clamp_i32(m->W[pred][j] - (x[j] >> 2), -65535, 65535);
    }
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* =========================================================================
 * 7. Main Benchmark Suite (5 Seeds, Canonical-Train & SO(3)-Aug-Train)
 * ========================================================================= */
static void run_suite(const Complex62 *dodec, int train_so3, int print_faces) {
    if (print_faces) {
        printf("Verified exact 12 pentagonal faces (B_1 @ B_2 == 0, sum(B_2) == 0):\n");
        for (int f = 0; f < NF; f++) {
            printf("  f%02d: {%2d,%2d,%2d,%2d,%2d}\n", f,
                   dodec->fv[f][0], dodec->fv[f][1], dodec->fv[f][2], dodec->fv[f][3], dodec->fv[f][4]);
        }
    }
    const int N_TR = 600, N_TE = 1200, EPOCHS = 25;
    Frame *tr = (Frame *)malloc(sizeof(Frame) * N_TR);
    Frame *te_al = (Frame *)malloc(sizeof(Frame) * N_TE);
    Frame *te_r  = (Frame *)malloc(sizeof(Frame) * N_TE);
    Frame *te_n  = (Frame *)malloc(sizeof(Frame) * N_TE);
    Frame *te_s  = (Frame *)malloc(sizeof(Frame) * N_TE);

    enum { NM = 7 };
    const char *names[NM] = {
        "1. Flat-20V Tsetlin (no Hodge/A5)",
        "2. Flat-62V Tsetlin (no A5 share)",
        "3. Rand2Complex-TM (L<=5, shared)",
        "4a. I-Linear Moments (raw)",
        "4b. I-Linear Moments (clamped)",
        "5. I-Hodge-TM (L<=2, A5 shared)",
        "6. I-Hodge-TM (L<=5, A5 shared)"
    };
    double acc[NM][4];
    double us_inf[NM];
    double kb[NM];
    memset(acc, 0, sizeof(acc));
    memset(us_inf, 0, sizeof(us_inf));
    const int SEEDS = 5;

    for (int s = 0; s < SEEDS; s++) {
        uint64_t sd = 42ULL + (uint64_t)s * 101ULL;
        Complex62 rcx;
        build_random_complex(dodec, &rcx, sd);
        gen_dataset(dodec, tr,    N_TR, train_so3, 0.12, 0, sd);
        gen_dataset(dodec, te_al, N_TE, 0,         0.12, 0, sd + 1000);
        gen_dataset(dodec, te_r,  N_TE, 1,         0.12, 0, sd + 2000);
        gen_dataset(dodec, te_n,  N_TE, 1,         0.30, 0, sd + 3000);
        gen_dataset(dodec, te_s,  N_TE, 1,         0.12, 3, sd + 4000);

        FlatTM m0, m1; HodgeTM m2, m4, m5; InvLinMom m3a, m3b;
        ftm_init(&m0, 0, sd);
        ftm_init(&m1, 1, sd);
        htm_init(&m2, 5, sd);
        ilm_init(&m3a, 0);
        ilm_init(&m3b, 1);
        htm_init(&m4, 2, sd);
        htm_init(&m5, 5, sd);

        uint64_t shuf = sd ^ 0x9999ULL;
        for (int ep = 0; ep < EPOCHS; ep++) {
            int allow_rec = (ep < EPOCHS - 5);
            for (int i = 0; i < N_TR; i++) {
                int j = (int)(xs64(&shuf) % (uint64_t)N_TR);
                const Frame *f = &tr[j];
                ftm_train_step(&m0, dodec, f);
                ftm_train_step(&m1, dodec, f);
                htm_train_step(&m2, &rcx,  f, allow_rec);
                ilm_train_step(&m3a, dodec, f);
                ilm_train_step(&m3b, dodec, f);
                htm_train_step(&m4, dodec, f, allow_rec);
                htm_train_step(&m5, dodec, f, allow_rec);
            }
        }
        kb[0] = (double)ftm_bytes() / 1024.0;
        kb[1] = (double)ftm_bytes() / 1024.0;
        kb[2] = (double)htm_bytes(&m2) / 1024.0;
        kb[3] = (double)ilm_bytes() / 1024.0;
        kb[4] = (double)ilm_bytes() / 1024.0;
        kb[5] = (double)htm_bytes(&m4) / 1024.0;
        kb[6] = (double)htm_bytes(&m5) / 1024.0;

        Frame *sets[4] = {te_al, te_r, te_n, te_s};
        for (int ti = 0; ti < 4; ti++) {
            for (int mi = 0; mi < NM; mi++) {
                int ok = 0;
                uint64_t t0 = now_ns();
                for (int i = 0; i < N_TE; i++) {
                    int p = 0;
                    if (mi == 0) p = ftm_predict(&m0, dodec, &sets[ti][i]);
                    else if (mi == 1) p = ftm_predict(&m1, dodec, &sets[ti][i]);
                    else if (mi == 2) p = htm_predict(&m2, &rcx,  &sets[ti][i]);
                    else if (mi == 3) p = ilm_predict(&m3a, dodec, &sets[ti][i]);
                    else if (mi == 4) p = ilm_predict(&m3b, dodec, &sets[ti][i]);
                    else if (mi == 5) p = htm_predict(&m4, dodec, &sets[ti][i]);
                    else              p = htm_predict(&m5, dodec, &sets[ti][i]);
                    if (p == sets[ti][i].y) ok++;
                }
                uint64_t t1 = now_ns();
                acc[mi][ti] += 100.0 * ok / N_TE;
                if (ti == 1) us_inf[mi] += (double)(t1 - t0) / (1000.0 * N_TE);
            }
        }
    }

    printf("\n=== TRAIN REGIME: %s (6 classes, chance=16.7%%, %d seeds, N_tr=%d, N_te=%d) ===\n",
           train_so3 ? "Full SO(3) Rot-Aug Train" : "Canonical R~I Train (ZERO SO(3) aug!)", SEEDS, N_TR, N_TE);
    printf("%-35s | %6s | %7s | %7s | %9s | %9s | %7s\n",
           "Model (0-FP Pure-Integer Engine)", "KB", "Aligned", "SO(3)", "SO(3)+N30", "SO(3)+Stk", "us/frm");
    printf("-----------------------------------------------------------------------------------------------------\n");
    for (int mi = 0; mi < NM; mi++) {
        printf("%-35s | %5.2fK | %6.1f%% | %6.1f%% | %8.1f%% | %8.1f%% | %7.2f\n",
               names[mi], kb[mi], acc[mi][0] / SEEDS, acc[mi][1] / SEEDS,
               acc[mi][2] / SEEDS, acc[mi][3] / SEEDS, us_inf[mi] / SEEDS);
    }

    free(tr); free(te_al); free(te_r); free(te_n); free(te_s);
}

int main(void) {
    printf("BENCH 2: Pure-Integer A_5-Invariant 62-Cell Hodge-VEF Tsetlin Machine (0-FP engine, portable C99)\n");
    Complex62 dodec;
    build_dodecahedron(&dodec);
    printf("  [OK] Built exact regular dodecahedron: 20V, 30E, 12F, verified B_1 @ B_2 == 0 & sum(B_2) == 0\n");
    run_suite(&dodec, 0, 1);
    run_suite(&dodec, 1, 0);
    return 0;
}
