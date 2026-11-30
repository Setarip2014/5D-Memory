#!/usr/bin/env python3
"""
PILLAR 2C: Exact Odd-Parity Wigner-3j Chiral Bispectrum (2,3,4) & Trispectrum
vs. Full End-to-End 2-Stage I-60 LUT + Gauss-Newton (Accuracy & C++ Timing)
=============================================================================
Directly addresses two crucial peer-review critiques of Pillar 2B:
  1. MATHEMATICAL CORRECTION: Claiming "spherical harmonic bispectra are blind to
     chirality" is FALSE in general. Only pointwise real triple integrals (which
     vanish for odd l1+l2+l3) are blind. The general Wigner-3j SO(3) bispectrum
     B(l1, l2, l3) with three distinct degrees and ODD sum — starting at (2, 3, 4),
     2+3+4 = 9 — is pure imaginary and FLIPS SIGN under reflection f(r) -> f(-r)!
     Furthermore, coupling pairs (l1, l2) -> L with odd l1+l2+L against even pairs
     (l3, l4) -> L yields a full bank of odd-parity L<=4 chiral trispectra.
  2. FULL END-TO-END TIMING: Earlier timing reported only Stage-1 (1.08 us I-60 LUT).
     Here we benchmark FULL end-to-end compiled C++ (-O3 -march=native) latency for:
       (a) SH L=0..4 projection + Wigner-3j (2,3,4) chiral bispectrum
       (b) SH L=0..4 projection + full odd-parity Wigner-3j chiral bank (bispectrum + trispectra)
       (c) Full 2-Stage I-60 LUT + 4-Step Gauss-Newton (Stage-1 + Stage-2 total!)
       (d) Full 2-Stage Dense-60 RBF + 4-Step Gauss-Newton (Stage-1 + Stage-2 total!)

Note on geometry: IcosaDodec-32 == Thomson-32 up to a global SO(3) rotation (verified to
9.44e-16). We treat it as ONE unified 32-sensor spherical 9-design array, never comparing
it against itself.
"""

import math
import os
import statistics
import subprocess
import tempfile
import time

import numpy as np

from benchmark_3d_dodec_vs_thomson import (
    build_dodec_20,
    build_icosa_12,
    rand_so3_batch,
    perturb_physical_array,
    sample_objects_rotated,
    paired_stats,
)
from benchmark_pillar2_i60_matching import (
    build_icosahedral_group_60,
    build_vertex_permutations,
    rotation_geodesic_deg,
    generate_chiral_pairs,
)
from benchmark_pillar2b_9design_and_pose import (
    refine_pose_rbf,
)


# =====================================================================
#  1. EXACT COMPLEX SPHERICAL HARMONICS (CONDON-SHORTLEY) & WIGNER-3J
# =====================================================================
def assoc_legendre_cs(l: int, m: int, x: np.ndarray) -> np.ndarray:
    """Associated Legendre P_l^m(x) WITH Condon-Shortley phase (-1)^m, m >= 0."""
    pmm = np.ones_like(x, dtype=np.float64)
    if m > 0:
        somx2 = np.sqrt(np.maximum(0.0, 1.0 - x * x))
        fact = 1.0
        for _ in range(m):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    pmmp1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmmp1
    pll = pmmp1
    for ll in range(m + 2, l + 1):
        pll = ((2 * ll - 1) * x * pmmp1 - (ll + m - 1) * pmm) / (ll - m)
        pmm, pmmp1 = pmmp1, pll
    return pll


def build_complex_sh(V: np.ndarray, l_max: int = 4):
    """
    Exact orthonormal complex spherical harmonics Y_l^m(v) with Condon-Shortley phase:
      Y_l^{-m} = (-1)^m conj(Y_l^m),   Y_l^m(-v) = (-1)^l Y_l^m(v).
    Returns Y_c of shape (N, (l_max+1)^2) complex128, and dict lm_idx[(l, m)] -> col.
    """
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    phi = np.arctan2(y, x)
    cols = []
    lm_idx = {}
    col = 0
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            P = assoc_legendre_cs(l, am, z)
            if m >= 0:
                Ylm = norm * P * np.exp(1j * m * phi)
            else:
                Ylm = ((-1) ** am) * norm * P * np.exp(1j * m * phi)
            cols.append(Ylm)
            lm_idx[(l, m)] = col
            col += 1
    return np.stack(cols, axis=1), lm_idx


def wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Exact Racah formula for Wigner 3-j symbol (j1 j2 j3; m1 m2 m3)."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    t_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    if t_min > t_max:
        return 0.0
    tri_num = math.factorial(j1 + j2 - j3) * math.factorial(j1 - j2 + j3) * math.factorial(-j1 + j2 + j3)
    tri_den = math.factorial(j1 + j2 + j3 + 1)
    tri = math.sqrt(tri_num / tri_den)
    m_fac = math.sqrt(
        math.factorial(j1 + m1) * math.factorial(j1 - m1)
        * math.factorial(j2 + m2) * math.factorial(j2 - m2)
        * math.factorial(j3 + m3) * math.factorial(j3 - m3)
    )
    s = 0.0
    for t in range(t_min, t_max + 1):
        den = (
            math.factorial(t)
            * math.factorial(j3 - j2 + t + m1)
            * math.factorial(j3 - j1 + t - m2)
            * math.factorial(j1 + j2 - j3 - t)
            * math.factorial(j1 - t - m1)
            * math.factorial(j2 - t + m2)
        )
        s += ((-1.0) ** t) / den
    sign = -1.0 if ((j1 - j2 - m3) & 1) else 1.0
    return sign * tri * m_fac * s


def precompute_bispectrum_entries(l1: int, l2: int, l3: int, lm_idx: dict):
    """Returns sparse list of (idx1, idx2, idx3, w3j) for non-zero Wigner-3j entries."""
    entries = []
    for m1 in range(-l1, l1 + 1):
        for m2 in range(-l2, l2 + 1):
            m3 = -(m1 + m2)
            if abs(m3) <= l3:
                w = wigner_3j(l1, l2, l3, m1, m2, m3)
                if abs(w) > 1e-15:
                    entries.append((lm_idx[(l1, m1)], lm_idx[(l2, m2)], lm_idx[(l3, m3)], w))
    return entries


def build_chiral_wigner_bank(lm_idx: dict, l_max: int = 4):
    """
    Precomputes ALL SO(3)-invariant descriptors up to l_max=4:
      - Power spectrum P_l (l=0..4)
      - Even-parity Wigner-3j bispectra B(l1, l2, l3) (l1 <= l2 <= l3, even sum -> real!)
      - Odd-parity chiral Wigner-3j bispectrum Im B(2, 3, 4) (2+3+4 = 9 -> pure imaginary!)
      - Odd-parity chiral Wigner-3j trispectra:
          Couple (l1, l2) -> L with ODD l1+l2+L (must have l1 < l2, parity = -(-1)^L)
          Contract with coupled (l3, l4) -> L with EVEN l3+l4+L (l3 <= l4, parity = +(-1)^L)
          Result is PURE IMAGINARY, SO(3)-invariant, and FLIPS SIGN under inversion!
    """
    even_bispec = []
    odd_bispec = []
    for l1 in range(l_max + 1):
        for l2 in range(l1, l_max + 1):
            for l3 in range(l2, l_max + 1):
                if l3 <= l1 + l2:
                    entries = precompute_bispectrum_entries(l1, l2, l3, lm_idx)
                    if not entries:
                        continue
                    if (l1 + l2 + l3) % 2 == 0:
                        even_bispec.append(((l1, l2, l3), entries))
                    else:
                        if l1 < l2 < l3:  # distinct degrees required for non-vanishing odd bispectrum
                            odd_bispec.append(((l1, l2, l3), entries))

    # Build coupled tensors T^{(l1, l2)}_{L, M} = (-1)^{L-M} sqrt(2L+1) sum w3j(l1,l2,L; m1,m2,-M) a_{l1,m1} a_{l2,m2}
    odd_couplings = []   # (l1, l2, L, entries_per_M)
    even_couplings = []
    for L in range(1, l_max + 1):
        for l1 in range(1, l_max + 1):
            for l2 in range(l1, l_max + 1):
                if not (abs(l1 - l2) <= L <= l1 + l2):
                    continue
                is_odd = ((l1 + l2 + L) % 2 == 1)
                if is_odd and l1 == l2:
                    continue  # antisymmetric coupling vanishes identically
                # Precompute CG-like sparse matrix per M in [-L, L]
                by_M = []
                for M in range(-L, L + 1):
                    terms = []
                    pref = ((-1.0) ** (L - M)) * math.sqrt(2 * L + 1)
                    for m1 in range(-l1, l1 + 1):
                        m2 = M - m1
                        if abs(m2) <= l2:
                            w = wigner_3j(l1, l2, L, m1, m2, -M)
                            if abs(w) > 1e-15:
                                terms.append((lm_idx[(l1, m1)], lm_idx[(l2, m2)], pref * w))
                    by_M.append(terms)
                if is_odd:
                    odd_couplings.append((l1, l2, L, by_M))
                else:
                    even_couplings.append((l1, l2, L, by_M))

    # Pair each odd coupling with each even coupling sharing the same L
    trispec_pairs = []
    for oi, (a1, a2, L1, _) in enumerate(odd_couplings):
        for ei, (b1, b2, L2, _) in enumerate(even_couplings):
            if L1 == L2:
                trispec_pairs.append((oi, ei, L1, (a1, a2, b1, b2, L1)))

    return {
        "even_bispec": even_bispec,
        "odd_bispec": odd_bispec,
        "odd_couplings": odd_couplings,
        "even_couplings": even_couplings,
        "trispec_pairs": trispec_pairs,
    }


def eval_wigner_features(X: np.ndarray, W_c: np.ndarray, bank: dict, lm_idx: dict):
    """
    Computes exact complex SH coefficients A = X @ W_c^T (M, 25) and returns:
      - feat_even: power spectrum + even Wigner-3j bispectra (parity-even, chiral-blind)
      - feat_b234: single odd-parity Wigner-3j bispectrum Im B(2, 3, 4) (M, 1)
      - feat_odd_all: Im B(2, 3, 4) + all odd-parity L<=4 Wigner-3j trispectra (M, K)
    """
    A = X @ W_c.T  # (M, 25) complex128
    M = A.shape[0]

    # Power spectrum l=0..4
    even_cols = []
    for l in range(5):
        idxs = [lm_idx[(l, m)] for m in range(-l, l + 1)]
        pl = np.sum(np.abs(A[:, idxs]) ** 2, axis=1)
        even_cols.append(pl)
        even_cols.append(np.sqrt(pl + 1e-12))

    # Even bispectra (real)
    for (_, entries) in bank["even_bispec"]:
        i1 = np.array([e[0] for e in entries])
        i2 = np.array([e[1] for e in entries])
        i3 = np.array([e[2] for e in entries])
        w = np.array([e[3] for e in entries])
        val = np.sum(A[:, i1] * A[:, i2] * A[:, i3] * w[None, :], axis=1)
        # Signed cube root stabilizes dynamic range across objects while preserving exact sign!
        r = np.real(val)
        even_cols.append(np.sign(r) * (np.abs(r) ** (1.0 / 3.0)))

    # Odd bispectrum B(2, 3, 4) (pure imaginary!)
    odd_b_cols = []
    for (_, entries) in bank["odd_bispec"]:
        i1 = np.array([e[0] for e in entries])
        i2 = np.array([e[1] for e in entries])
        i3 = np.array([e[2] for e in entries])
        w = np.array([e[3] for e in entries])
        val = np.sum(A[:, i1] * A[:, i2] * A[:, i3] * w[None, :], axis=1)
        im = np.imag(val)
        odd_b_cols.append(im)

    # Coupled tensors for odd trispectra
    def eval_couplings(couplings):
        out = []
        for (_, _, L, by_M) in couplings:
            T = np.zeros((M, 2 * L + 1), dtype=np.complex128)
            for mi, terms in enumerate(by_M):
                if not terms:
                    continue
                i1 = np.array([t[0] for t in terms])
                i2 = np.array([t[1] for t in terms])
                c = np.array([t[2] for t in terms])
                T[:, mi] = np.sum(A[:, i1] * A[:, i2] * c[None, :], axis=1)
            out.append(T)
        return out

    T_odd = eval_couplings(bank["odd_couplings"])
    T_even = eval_couplings(bank["even_couplings"])

    # Invariant scalar contraction of two rank-L spherical tensors:
    # sum_{M=-L}^L (-1)^M T1_{L,M} T2_{L,-M}  (pure imaginary for odd x even!)
    trispec_cols = []
    for (oi, ei, L, _) in bank["trispec_pairs"]:
        T1 = T_odd[oi]
        T2 = T_even[ei]
        signs = np.array([(-1.0) ** M for M in range(-L, L + 1)])
        # T2[:, ::-1] corresponds to -M
        val = np.sum(signs[None, :] * T1 * T2[:, ::-1], axis=1)
        trispec_cols.append(np.imag(val))

    feat_even = np.stack(even_cols, axis=1)
    feat_b234 = np.stack(odd_b_cols, axis=1)           # (M, 1) raw Im B(2,3,4)
    feat_odd_tri = np.stack(trispec_cols, axis=1)      # (M, n_tri) raw odd trispectra
    return feat_even, feat_b234, feat_odd_tri


# =====================================================================
#  2. FULL END-TO-END COMPILED C++ (-O3) TIMING BENCHMARK
# =====================================================================
CPP_END2END_SRC = r'''
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct W3Entry { int i1, i2, i3; double w; };
struct CplEntry { int i1, i2, out_m; double c; };

// Rodrigues exp on so(3)
static inline void so3_exp(const double w[3], double R[9]) {
    double th = std::sqrt(w[0]*w[0] + w[1]*w[1] + w[2]*w[2]);
    if (th < 1e-10) {
        R[0]=1; R[1]=0; R[2]=0; R[3]=0; R[4]=1; R[5]=0; R[6]=0; R[7]=0; R[8]=1;
        return;
    }
    double inv = 1.0 / th;
    double kx = w[0]*inv, ky = w[1]*inv, kz = w[2]*inv;
    double s = std::sin(th), c = 1.0 - std::cos(th);
    R[0] = 1.0 + c*(-ky*ky - kz*kz);
    R[1] = -s*kz + c*(kx*ky);
    R[2] =  s*ky + c*(kx*kz);
    R[3] =  s*kz + c*(kx*ky);
    R[4] = 1.0 + c*(-kx*kx - kz*kz);
    R[5] = -s*kx + c*(ky*kz);
    R[6] = -s*ky + c*(kx*kz);
    R[7] =  s*kx + c*(ky*kz);
    R[8] = 1.0 + c*(-kx*kx - ky*ky);
}

static inline void mat3_mul(const double A[9], const double B[9], double C[9]) {
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            C[r*3+c] = A[r*3+0]*B[0*3+c] + A[r*3+1]*B[1*3+c] + A[r*3+2]*B[2*3+c];
}

// Evaluate RBF rotated prediction on N=32 vertices
static inline void eval_pred32(const double V[32*3], const double alpha[32],
                               const double R[9], double kappa, double out[32]) {
    double Vb[32*3];
    for (int j = 0; j < 32; ++j) {
        double vx = V[j*3+0], vy = V[j*3+1], vz = V[j*3+2];
        Vb[j*3+0] = vx*R[0] + vy*R[3] + vz*R[6];
        Vb[j*3+1] = vx*R[1] + vy*R[4] + vz*R[7];
        Vb[j*3+2] = vx*R[2] + vy*R[5] + vz*R[8];
    }
    double n2 = 0.0;
    for (int j = 0; j < 32; ++j) {
        double s = 0.0;
        double bx = Vb[j*3+0], by = Vb[j*3+1], bz = Vb[j*3+2];
        for (int i = 0; i < 32; ++i) {
            double dot = bx*V[i*3+0] + by*V[i*3+1] + bz*V[i*3+2];
            s += std::exp(kappa * (dot - 1.0)) * alpha[i];
        }
        out[j] = s;
        n2 += s * s;
    }
    double inv = 1.0 / (std::sqrt(n2) + 1e-8);
    for (int j = 0; j < 32; ++j) out[j] *= inv;
}

static double run_gn4(const double V[32*3], const double alpha[32], const double qn[32],
                      const double R_init[9], double kappa) {
    double R[9];
    for (int i = 0; i < 9; ++i) R[i] = R_init[i];
    const double eps = 0.03;
    double dirs[3][9];
    double w0[3] = {eps, 0, 0}, w1[3] = {0, eps, 0}, w2[3] = {0, 0, eps};
    so3_exp(w0, dirs[0]); so3_exp(w1, dirs[1]); so3_exp(w2, dirs[2]);

    double f0[32], fd[32], J[32*3], Rd[9], Rnew[9], fnew[32];
    for (int it = 0; it < 4; ++it) {
        eval_pred32(V, alpha, R, kappa, f0);
        for (int d = 0; d < 3; ++d) {
            mat3_mul(dirs[d], R, Rd);
            eval_pred32(V, alpha, Rd, kappa, fd);
            for (int j = 0; j < 32; ++j) J[j*3+d] = (fd[j] - f0[j]) / eps;
        }
        // 3x3 normal equations H = J^T J + 0.05 I, g = J^T (qn - f0)
        double H[3][3] = {{0.05,0,0},{0,0.05,0},{0,0,0.05}};
        double g[3] = {0,0,0};
        for (int j = 0; j < 32; ++j) {
            double r = qn[j] - f0[j];
            double j0 = J[j*3+0], j1 = J[j*3+1], j2 = J[j*3+2];
            H[0][0] += j0*j0; H[0][1] += j0*j1; H[0][2] += j0*j2;
            H[1][1] += j1*j1; H[1][2] += j1*j2; H[2][2] += j2*j2;
            g[0] += j0*r; g[1] += j1*r; g[2] += j2*r;
        }
        H[1][0] = H[0][1]; H[2][0] = H[0][2]; H[2][1] = H[1][2];
        // Cramer / Gaussian elimination 3x3
        double a=H[0][0], b=H[0][1], c=H[0][2], d=H[1][1], e=H[1][2], f=H[2][2];
        double det = a*(d*f-e*e) - b*(b*f-c*e) + c*(b*e-c*d);
        if (std::abs(det) < 1e-14) break;
        double invd = 1.0 / det;
        double dw[3];
        dw[0] = ((d*f-e*e)*g[0] + (c*e-b*f)*g[1] + (b*e-c*d)*g[2]) * invd;
        dw[1] = ((c*e-b*f)*g[0] + (a*f-c*c)*g[1] + (b*c-a*e)*g[2]) * invd;
        dw[2] = ((b*e-c*d)*g[0] + (b*c-a*e)*g[1] + (a*d-b*b)*g[2]) * invd;
        double nrm = std::sqrt(dw[0]*dw[0] + dw[1]*dw[1] + dw[2]*dw[2]);
        if (nrm > 0.45) { double sc = 0.45 / nrm; dw[0]*=sc; dw[1]*=sc; dw[2]*=sc; }
        double dR[9];
        so3_exp(dw, dR);
        mat3_mul(dR, R, Rnew);
        eval_pred32(V, alpha, Rnew, kappa, fnew);
        double sim0 = 0.0, sim1 = 0.0;
        for (int j = 0; j < 32; ++j) { sim0 += f0[j]*qn[j]; sim1 += fnew[j]*qn[j]; }
        if (sim1 > sim0) { for (int i = 0; i < 9; ++i) R[i] = Rnew[i]; }
        else break;
    }
    eval_pred32(V, alpha, R, kappa, f0);
    double sim = 0.0;
    for (int j = 0; j < 32; ++j) sim += f0[j]*qn[j];
    return sim;
}

int main() {
    // Load generated benchmark arrays from stdin
    double V[32*3], G60[60*9], W_re[25*32], W_im[25*32], x_db[32], x_q[32], alpha[32];
    uint8_t perms[60*32];
    std::vector<float> dense(60 * 32 * 32);
    for (int i = 0; i < 32*3; ++i) std::scanf("%lf", &V[i]);
    for (int i = 0; i < 60*9; ++i) std::scanf("%lf", &G60[i]);
    for (int i = 0; i < 60*32; ++i) { int v; std::scanf("%d", &v); perms[i] = (uint8_t)v; }
    for (int i = 0; i < 25*32; ++i) std::scanf("%lf", &W_re[i]);
    for (int i = 0; i < 25*32; ++i) std::scanf("%lf", &W_im[i]);
    for (int i = 0; i < 32; ++i) std::scanf("%lf", &x_db[i]);
    for (int i = 0; i < 32; ++i) std::scanf("%lf", &x_q[i]);
    for (int i = 0; i < 32; ++i) std::scanf("%lf", &alpha[i]);
    for (int i = 0; i < 60*32*32; ++i) { double v; std::scanf("%lf", &v); dense[i] = (float)v; }

    int n_b234; std::scanf("%d", &n_b234);
    std::vector<W3Entry> b234(n_b234);
    for (int i = 0; i < n_b234; ++i) std::scanf("%d %d %d %lf", &b234[i].i1, &b234[i].i2, &b234[i].i3, &b234[i].w);

    int n_odd_c, n_even_c;
    std::scanf("%d %d", &n_odd_c, &n_even_c);
    std::vector<int> odd_L(n_odd_c), even_L(n_even_c);
    std::vector<std::vector<CplEntry>> odd_c(n_odd_c), even_c(n_even_c);
    for (int c = 0; c < n_odd_c; ++c) {
        int L, nt; std::scanf("%d %d", &L, &nt); odd_L[c] = L; odd_c[c].resize(nt);
        for (int t = 0; t < nt; ++t) std::scanf("%d %d %d %lf", &odd_c[c][t].i1, &odd_c[c][t].i2, &odd_c[c][t].out_m, &odd_c[c][t].c);
    }
    for (int c = 0; c < n_even_c; ++c) {
        int L, nt; std::scanf("%d %d", &L, &nt); even_L[c] = L; even_c[c].resize(nt);
        for (int t = 0; t < nt; ++t) std::scanf("%d %d %d %lf", &even_c[c][t].i1, &even_c[c][t].i2, &even_c[c][t].out_m, &even_c[c][t].c);
    }
    int n_tri; std::scanf("%d", &n_tri);
    std::vector<int> tri_o(n_tri), tri_e(n_tri), tri_L(n_tri);
    for (int i = 0; i < n_tri; ++i) std::scanf("%d %d %d", &tri_o[i], &tri_e[i], &tri_L[i]);

    // Float versions for Stage-1 alignment
    float xf_db[32], xf_q[32];
    double qn[32], qnorm = 0.0;
    for (int i = 0; i < 32; ++i) { xf_db[i] = (float)x_db[i]; xf_q[i] = (float)x_q[i]; qnorm += x_q[i]*x_q[i]; }
    qnorm = std::sqrt(qnorm) + 1e-8;
    for (int i = 0; i < 32; ++i) qn[i] = x_q[i] / qnorm;

    volatile double sink = 0.0;

    // --- BENCH A: SH L=0..4 projection + Wigner-3j B(2,3,4) chiral bispectrum ---
    const int REPS_SH = 200000;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int rep = 0; rep < REPS_SH; ++rep) {
        double a_re[25], a_im[25];
        for (int k = 0; k < 25; ++k) {
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < 32; ++j) {
                double x = x_q[j] + 1e-9 * (rep & 7);
                sr += W_re[k*32+j] * x;
                si += W_im[k*32+j] * x;
            }
            a_re[k] = sr; a_im[k] = si;
        }
        double im_b = 0.0;
        for (int e = 0; e < n_b234; ++e) {
            int i1 = b234[e].i1, i2 = b234[e].i2, i3 = b234[e].i3;
            double r12 = a_re[i1]*a_re[i2] - a_im[i1]*a_im[i2];
            double i12 = a_re[i1]*a_im[i2] + a_im[i1]*a_re[i2];
            im_b += b234[e].w * (r12*a_im[i3] + i12*a_re[i3]);
        }
        sink += im_b;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double us_b234 = std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS_SH;

    // --- BENCH B: SH L=0..4 projection + Full Odd Chiral Bank (B(2,3,4) + odd trispectra) ---
    const int REPS_BANK = 50000;
    t0 = std::chrono::high_resolution_clock::now();
    double To_re[32][9], To_im[32][9], Te_re[32][9], Te_im[32][9];
    for (int rep = 0; rep < REPS_BANK; ++rep) {
        double a_re[25], a_im[25];
        for (int k = 0; k < 25; ++k) {
            double sr = 0.0, si = 0.0;
            for (int j = 0; j < 32; ++j) {
                double x = x_q[j] + 1e-9 * (rep & 7);
                sr += W_re[k*32+j] * x;
                si += W_im[k*32+j] * x;
            }
            a_re[k] = sr; a_im[k] = si;
        }
        double acc = 0.0;
        for (int e = 0; e < n_b234; ++e) {
            int i1 = b234[e].i1, i2 = b234[e].i2, i3 = b234[e].i3;
            double r12 = a_re[i1]*a_re[i2] - a_im[i1]*a_im[i2];
            double i12 = a_re[i1]*a_im[i2] + a_im[i1]*a_re[i2];
            acc += b234[e].w * (r12*a_im[i3] + i12*a_re[i3]);
        }
        for (int c = 0; c < n_odd_c; ++c) {
            int dim = 2*odd_L[c] + 1;
            for (int m = 0; m < dim; ++m) { To_re[c][m] = 0.0; To_im[c][m] = 0.0; }
            for (const auto& t : odd_c[c]) {
                To_re[c][t.out_m] += t.c * (a_re[t.i1]*a_re[t.i2] - a_im[t.i1]*a_im[t.i2]);
                To_im[c][t.out_m] += t.c * (a_re[t.i1]*a_im[t.i2] + a_im[t.i1]*a_re[t.i2]);
            }
        }
        for (int c = 0; c < n_even_c; ++c) {
            int dim = 2*even_L[c] + 1;
            for (int m = 0; m < dim; ++m) { Te_re[c][m] = 0.0; Te_im[c][m] = 0.0; }
            for (const auto& t : even_c[c]) {
                Te_re[c][t.out_m] += t.c * (a_re[t.i1]*a_re[t.i2] - a_im[t.i1]*a_im[t.i2]);
                Te_im[c][t.out_m] += t.c * (a_re[t.i1]*a_im[t.i2] + a_im[t.i1]*a_re[t.i2]);
            }
        }
        for (int k = 0; k < n_tri; ++k) {
            int oi = tri_o[k], ei = tri_e[k], L = tri_L[k], dim = 2*L + 1;
            double s = 0.0;
            for (int m = 0; m < dim; ++m) {
                double sg = ((m - L) & 1) ? -1.0 : 1.0;
                int rm = dim - 1 - m;
                s += sg * (To_re[oi][m]*Te_im[ei][rm] + To_im[oi][m]*Te_re[ei][rm]);
            }
            acc += s;
        }
        sink += acc;
    }
    t1 = std::chrono::high_resolution_clock::now();
    double us_bank = std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS_BANK;

    // --- BENCH C1: Stage-1 I-60 LUT only ---
    const int REPS_S1 = 200000;
    t0 = std::chrono::high_resolution_clock::now();
    int best_g = 0;
    for (int rep = 0; rep < REPS_S1; ++rep) {
        float best = -1e30f; int bg = 0;
        for (int g = 0; g < 60; ++g) {
            const uint8_t* p = &perms[g*32];
            float d = 0.0f;
            for (int j = 0; j < 32; ++j) d += xf_db[p[j]] * xf_q[j];
            if (d > best) { best = d; bg = g; }
        }
        best_g = bg; sink += best;
    }
    t1 = std::chrono::high_resolution_clock::now();
    double us_i60_s1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS_S1;

    // --- BENCH D1: Stage-1 Dense-60 RBF only ---
    const int REPS_D1 = 50000;
    t0 = std::chrono::high_resolution_clock::now();
    for (int rep = 0; rep < REPS_D1; ++rep) {
        float best = -1e30f; int bg = 0;
        for (int g = 0; g < 60; ++g) {
            const float* M = &dense[g * 1024];
            float d = 0.0f;
            for (int r = 0; r < 32; ++r) {
                float pred = 0.0f;
                const float* Mr = &M[r*32];
                for (int c = 0; c < 32; ++c) pred += Mr[c] * xf_db[c];
                d += pred * xf_q[r];
            }
            if (d > best) { best = d; bg = g; }
        }
        best_g = bg; sink += best;
    }
    t1 = std::chrono::high_resolution_clock::now();
    double us_dense_s1 = std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS_D1;

    // --- BENCH C2: Stage-2 4-Step Gauss-Newton Refinement (full end-to-end cost!) ---
    const int REPS_GN = 2000;
    t0 = std::chrono::high_resolution_clock::now();
    for (int rep = 0; rep < REPS_GN; ++rep) {
        sink += run_gn4(V, alpha, qn, &G60[best_g*9], 8.0);
    }
    t1 = std::chrono::high_resolution_clock::now();
    double us_gn4 = std::chrono::duration<double, std::micro>(t1 - t0).count() / REPS_GN;

    std::printf("CPP_TIMING %.4f %.4f %.4f %.4f %.4f %.6e\n",
                us_b234, us_bank, us_i60_s1, us_dense_s1, us_gn4, (double)sink);
    return 0;
}
'''


def run_cpp_end2end_timing(V, G60, perms, W_c, x_db, x_q, K_inv, bank):
    alpha = K_inv @ x_db
    # Build dense 60-rot interpolation matrices M_g = exp(8 * ((V @ G_g) @ V^T - 1)) @ K_inv
    dense = np.empty((60, 32, 32), dtype=np.float64)
    for g in range(60):
        Vb = V @ G60[g]
        dense[g] = np.exp(8.0 * (Vb @ V.T - 1.0)) @ K_inv

    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "bench_p2c.cpp")
        exe = os.path.join(td, "bench_p2c")
        with open(src, "w") as f:
            f.write(CPP_END2END_SRC)
        subprocess.run(["g++", "-O3", "-march=native", src, "-o", exe], check=True)

        lines = []
        lines.append(" ".join(f"{v:.12g}" for v in V.ravel()))
        lines.append(" ".join(f"{v:.12g}" for v in G60.ravel()))
        lines.append(" ".join(str(int(v)) for v in perms.ravel()))
        lines.append(" ".join(f"{v:.12g}" for v in np.real(W_c).ravel()))
        lines.append(" ".join(f"{v:.12g}" for v in np.imag(W_c).ravel()))
        lines.append(" ".join(f"{v:.12g}" for v in x_db))
        lines.append(" ".join(f"{v:.12g}" for v in x_q))
        lines.append(" ".join(f"{v:.12g}" for v in alpha))
        lines.append(" ".join(f"{v:.12g}" for v in dense.ravel()))

        b234 = bank["odd_bispec"][0][1]
        lines.append(str(len(b234)))
        for i1, i2, i3, w in b234:
            lines.append(f"{i1} {i2} {i3} {w:.12g}")

        lines.append(f"{len(bank['odd_couplings'])} {len(bank['even_couplings'])}")
        for (_, _, L, by_M) in bank["odd_couplings"]:
            flat = [(i1, i2, mi, c) for mi, terms in enumerate(by_M) for (i1, i2, c) in terms]
            lines.append(f"{L} {len(flat)}")
            for i1, i2, mi, c in flat:
                lines.append(f"{i1} {i2} {mi} {c:.12g}")
        for (_, _, L, by_M) in bank["even_couplings"]:
            flat = [(i1, i2, mi, c) for mi, terms in enumerate(by_M) for (i1, i2, c) in terms]
            lines.append(f"{L} {len(flat)}")
            for i1, i2, mi, c in flat:
                lines.append(f"{i1} {i2} {mi} {c:.12g}")

        lines.append(str(len(bank["trispec_pairs"])))
        for oi, ei, L, _ in bank["trispec_pairs"]:
            lines.append(f"{oi} {ei} {L}")

        inp = "\n".join(lines) + "\n"
        out = subprocess.check_output([exe], input=inp.encode("utf-8")).decode("utf-8")
        for line in out.splitlines():
            if line.startswith("CPP_TIMING"):
                toks = line.split()
                return tuple(float(x) for x in toks[1:6])
    raise RuntimeError("CPP_TIMING not found")


# =====================================================================
#  3. MAIN VERIFICATION & 20-SET CHIRAL ENANTIOMER SHOWDOWN
# =====================================================================
def main():
    print("======================================================================================================")
    print("  PILLAR 2C: EXACT ODD-PARITY WIGNER-3J CHIRAL BISPECTRUM (2,3,4) & TRISPECTRA")
    print("             vs. FULL END-TO-END 2-STAGE I-60 LUT + GAUSS-NEWTON (ACCURACY + C++ TIMING)")
    print("======================================================================================================")
    G60 = build_icosahedral_group_60()
    V32 = np.vstack([build_dodec_20(), build_icosa_12()])  # IcosaDodec-32 == Thomson-32 (one unified layout!)
    w32 = np.array([27.0 / 840.0] * 20 + [25.0 / 840.0] * 12, dtype=np.float64)
    perms32 = build_vertex_permutations(V32, G60)

    # Exact complex spherical harmonics up to L=4 and Sobolev 9-design projection W_c
    Y_c, lm_idx = build_complex_sh(V32, l_max=4)
    gram_err = float(np.max(np.abs(4.0 * math.pi * (Y_c.conj().T * w32[None, :]) @ Y_c - np.eye(25))))
    W_c = 4.0 * math.pi * (Y_c.conj().T * w32[None, :])  # (25, 32) complex128
    bank = build_chiral_wigner_bank(lm_idx, l_max=4)

    print(f"\nUnified 32-Sensor Layout: IcosaDodec-32 == Thomson-32 (Sobolev 9-design weights 27/840 & 25/840)")
    print(f"  Exact complex SH L=0..4 Gram error ||4pi Y^H W Y - I_25||_max = {gram_err:.3e}")
    print(f"  Even bispectra (L<=4): {len(bank['even_bispec'])}")
    print(f"  Odd bispectra  (L<=4): {len(bank['odd_bispec'])} -> {[t[0] for t in bank['odd_bispec']]}")
    print(f"  Odd trispectra (L<=4): {len(bank['trispec_pairs'])} distinct (l1,l2; l3,l4; L) odd-parity contractions")

    # --- MATHEMATICAL SANITY PROOF: Exact SO(3) invariance & Inversion parity flip on bandlimited L<=4 field! ---
    rng_test = np.random.default_rng(12345)
    # Construct a random real bandlimited L<=4 field from real random complex a_lm satisfying a_{l,-m} = (-1)^m conj(a_{l,m})
    a_true = np.zeros(25, dtype=np.complex128)
    for l in range(5):
        a_true[lm_idx[(l, 0)]] = rng_test.normal()
        for m in range(1, l + 1):
            z = rng_test.normal() + 1j * rng_test.normal()
            a_true[lm_idx[(l, m)]] = z
            a_true[lm_idx[(l, -m)]] = ((-1) ** m) * np.conj(z)
    f_orig = np.real(Y_c @ a_true)
    # Sample the exact SAME bandlimited function at rotated points R^T v AND inverted points -v
    R_rand = rand_so3_batch(rng_test, 1)[0]
    Y_rot, _ = build_complex_sh(V32 @ R_rand, l_max=4)  # f(R^T v) -> exact rotated field!
    f_rot = np.real(Y_rot @ a_true)
    Y_inv, _ = build_complex_sh(-V32, l_max=4)          # f(-v) -> exact mirror/inverted enantiomer!
    f_inv = np.real(Y_inv @ a_true)

    ev_o, b_o, tr_o = eval_wigner_features(f_orig[None, :], W_c, bank, lm_idx)
    ev_r, b_r, tr_r = eval_wigner_features(f_rot[None, :], W_c, bank, lm_idx)
    ev_i, b_i, tr_i = eval_wigner_features(f_inv[None, :], W_c, bank, lm_idx)

    print("\n--- Exact Mathematical Verification on Bandlimited L<=4 Field (Machine Precision) ---")
    print(f"  1. SO(3) Rotation Invariance:")
    print(f"     Even Bispectrum max|rot - orig| = {np.max(np.abs(ev_r - ev_o)):.3e}")
    print(f"     Odd  B(2,3,4)   |rot - orig|    = {np.max(np.abs(b_r - b_o)):.3e}  (value = {b_o[0,0]:+.6f})")
    print(f"     Odd  Trispectra max|rot - orig| = {np.max(np.abs(tr_r - tr_o)):.3e}")
    print(f"  2. Spatial Inversion f(r) -> f(-r) Parity Check:")
    print(f"     Even Bispectrum max|inv - orig| = {np.max(np.abs(ev_i - ev_o)):.3e}  (BLIND: +1 parity)")
    print(f"     Odd  B(2,3,4)   |inv + orig|    = {np.max(np.abs(b_i + b_o)):.3e}  (CHIRAL: -1 parity! inv={b_i[0,0]:+.6f})")
    print(f"     Odd  Trispectra max|inv + orig| = {np.max(np.abs(tr_i + tr_o)):.3e}  (CHIRAL: -1 parity!)")

    assert np.max(np.abs(b_r - b_o)) < 1e-12, "B(2,3,4) not SO(3)-invariant!"
    assert np.max(np.abs(b_i + b_o)) < 1e-12, "B(2,3,4) did not flip sign under inversion!"
    assert abs(b_o[0, 0]) > 1e-4, "B(2,3,4) vanished unexpectedly!"
    assert np.max(np.abs(tr_r - tr_o)) < 1e-11, "Odd trispectra not SO(3)-invariant!"
    assert np.max(np.abs(tr_i + tr_o)) < 1e-11, "Odd trispectra did not flip sign under inversion!"

    # --- 20-SET CHIRAL ENANTIOMER SHOWDOWN (IDEAL & PHYSICAL HARDWARE ERRORS) ---
    # Exact same chiral pair generator & physical noise as Pillar 2B (20 sets x 25 pairs x 25 rots x 2 hands = 25,000 probes)
    K_mat = np.exp(8.0 * (V32 @ V32.T - 1.0)) + 1e-4 * np.eye(32)
    K_inv = np.linalg.inv(K_mat)

    print("\n--- 20-Set Chiral Enantiomer Discrimination Showdown (20 sets x 25 pairs x 10 rots x 2 hands = 10,000 probes) ---")
    print("  Testing BOTH Ideal sensors AND Physical Array (2.0 deg pos err, +/-10% gain err, 0.08 noise)")
    print("  Same chiral pair generator as Pillar 2B (generate_chiral_pairs(25, 6.0, 10.0), both DB & query sampled on array).")

    for mode_name, is_phys in [("IDEAL SENSORS (No Hardware Error)", False),
                               ("PHYSICAL ARRAY (2 deg pos, +/-10% gain, 0.08 noise)", True)]:
        scores_even = []
        scores_b234 = []
        scores_odd_bank = []
        scores_i60_s1 = []
        scores_i60_gn1 = []
        scores_i60_gn2 = []
        pose_errs_gn2 = []

        t_start = time.perf_counter()
        n_rots = 10
        for set_idx in range(20):
            rng = np.random.default_rng(7000 + set_idx)
            pairs = generate_chiral_pairs(rng, 25, 6.0, 10.0)
            flat_objs = [obj for pair in pairs for obj in pair]
            r0 = rand_so3_batch(rng, 50)
            rq = rand_so3_batch(rng, 50 * n_rots).reshape(50, n_rots, 3, 3)

            V_act, gains = perturb_physical_array(V32, rng, 2.0, 0.10) if is_phys else (V32, np.ones(32))
            sigma_n = 0.08 if is_phys else 0.0
            X_db = sample_objects_rotated(V_act, gains, flat_objs, r0, sigma_n, rng)
            X_q = sample_objects_rotated(V_act, gains, flat_objs, rq, sigma_n, rng)

            def pack_odd(b_arr, tr_arr):
                b_s = np.sign(b_arr) * (np.abs(b_arr) ** (1.0 / 3.0))
                t_s = np.sign(tr_arr) * (np.abs(tr_arr) ** (1.0 / 4.0))
                return np.concatenate([b_s, t_s], axis=1)

            c_even = c_b234 = c_bank = c_s1 = c_gn1 = c_gn2 = 0
            tot = 0
            for p in range(25):
                db_pair = X_db[2 * p : 2 * p + 2]  # (2, 32)
                ev_db, b_db, tr_db = eval_wigner_features(db_pair, W_c, bank, lm_idx)
                ev_db_n = ev_db / (np.linalg.norm(ev_db, axis=1, keepdims=True) + 1e-12)
                odd_db = pack_odd(b_db, tr_db)
                odd_db_n = odd_db / (np.linalg.norm(odd_db, axis=1, keepdims=True) + 1e-12)

                db_L, db_R = db_pair[0], db_pair[1]
                db_Ln = db_L / (np.linalg.norm(db_L) + 1e-8)
                db_Rn = db_R / (np.linalg.norm(db_R) + 1e-8)
                pL = db_Ln[perms32]  # (60, 32)
                pR = db_Rn[perms32]

                for side in (0, 1):
                    true_idx = 2 * p + side
                    Xq = X_q[true_idx]  # (n_rots, 32)
                    ev_q, b_q, tr_q = eval_wigner_features(Xq, W_c, bank, lm_idx)
                    ev_q_n = ev_q / (np.linalg.norm(ev_q, axis=1, keepdims=True) + 1e-12)
                    odd_q = pack_odd(b_q, tr_q)
                    odd_q_n = odd_q / (np.linalg.norm(odd_q, axis=1, keepdims=True) + 1e-12)

                    # 1. Even-only SH L=0..4
                    pred_ev = np.argmax(ev_q_n @ ev_db_n.T, axis=1)
                    c_even += int(np.sum(pred_ev == side))

                    # 2. Odd Wigner-3j B(2,3,4) alone
                    dL = np.abs(b_q[:, 0] - b_db[0, 0])
                    dR = np.abs(b_q[:, 0] - b_db[1, 0])
                    pred_b = (dR < dL).astype(np.int64)
                    c_b234 += int(np.sum(pred_b == side))

                    # 3. Full Odd Wigner-3j Chiral Bank (B(2,3,4) + 41 odd trispectra)
                    pred_bk = np.argmax(odd_q_n @ odd_db_n.T, axis=1)
                    c_bank += int(np.sum(pred_bk == side))

                    # 4, 5, 6: Stage-1 I-60 LUT, Top-1 GN, Top-2 GN (exact Pillar 2B protocol!)
                    for ri in range(n_rots):
                        xq = Xq[ri]
                        xq_n = xq / (np.linalg.norm(xq) + 1e-8)
                        sL = pL @ xq_n
                        sR = pR @ xq_n
                        topL = np.argsort(sL)[-2:]
                        topR = np.argsort(sR)[-2:]
                        gL1, gR1 = int(topL[-1]), int(topR[-1])
                        if (0 if sL[gL1] >= sR[gR1] else 1) == side:
                            c_s1 += 1

                        # Top-1 GN
                        R_L1, sim_L1 = refine_pose_rbf(db_L, xq, V32, G60[gL1], K_inv, kappa=8.0, steps=4)
                        R_R1, sim_R1 = refine_pose_rbf(db_R, xq, V32, G60[gR1], K_inv, kappa=8.0, steps=4)
                        if (0 if sim_L1 >= sim_R1 else 1) == side:
                            c_gn1 += 1

                        # Top-2 GN
                        R_L2, sim_L2 = refine_pose_rbf(db_L, xq, V32, G60[int(topL[0])], K_inv, kappa=8.0, steps=4)
                        if sim_L2 > sim_L1:
                            R_L1, sim_L1 = R_L2, sim_L2
                        R_R2, sim_R2 = refine_pose_rbf(db_R, xq, V32, G60[int(topR[0])], K_inv, kappa=8.0, steps=4)
                        if sim_R2 > sim_R1:
                            R_R1, sim_R1 = R_R2, sim_R2
                        if (0 if sim_L1 >= sim_R1 else 1) == side:
                            c_gn2 += 1
                            R_use = R_L1 if side == 0 else R_R1
                            pose_errs_gn2.append(rotation_geodesic_deg(R_use @ r0[true_idx], rq[true_idx, ri]))
                    tot += n_rots

            scores_even.append(100.0 * c_even / tot)
            scores_b234.append(100.0 * c_b234 / tot)
            scores_odd_bank.append(100.0 * c_bank / tot)
            scores_i60_s1.append(100.0 * c_s1 / tot)
            scores_i60_gn1.append(100.0 * c_gn1 / tot)
            scores_i60_gn2.append(100.0 * c_gn2 / tot)

        dt = time.perf_counter() - t_start
        print(f"\n  [{mode_name}] ({dt:.1f}s, 20 sets x 500 = 10,000 probes/method):")
        print(f"    1. SH L=0..4 Even Bispectrum Only            : {statistics.mean(scores_even):5.2f} +/- {statistics.stdev(scores_even):.2f}%  (blind to chirality)")
        print(f"    2. SH L=0..4 + Wigner-3j Odd B(2,3,4) ONLY   : {statistics.mean(scores_b234):5.2f} +/- {statistics.stdev(scores_b234):.2f}%  (1 chiral scalar, 0 search!)")
        print(f"    3. SH L=0..4 + Full Odd Wigner-3j Bank       : {statistics.mean(scores_odd_bank):5.2f} +/- {statistics.stdev(scores_odd_bank):.2f}%  (B(2,3,4)+{len(bank['trispec_pairs'])} odd trispec, 0 search!)")
        print(f"    4. 1-Stage I-60 Perm LUT Only                : {statistics.mean(scores_i60_s1):5.2f} +/- {statistics.stdev(scores_i60_s1):.2f}%")
        print(f"    5. 2-Stage I-60 LUT + Top-1 4-Step GN        : {statistics.mean(scores_i60_gn1):5.2f} +/- {statistics.stdev(scores_i60_gn1):.2f}%")
        print(f"    6. 2-Stage I-60 LUT + Top-2 4-Step GN        : {statistics.mean(scores_i60_gn2):5.2f} +/- {statistics.stdev(scores_i60_gn2):.2f}%  (Med 3D Pose Err = {float(np.median(pose_errs_gn2)):.2f} deg)")

        md, sd, t_stat, w = paired_stats(scores_i60_gn2, scores_odd_bank)
        d_eff = md / sd if sd > 1e-12 else 0.0
        print(f"       Paired (2-Stage I-60+Top2GN minus Full Odd Bank): {md:+.2f} +/- {sd:.2f}% | wins={w}/20 | d={d_eff:+.2f} | t={t_stat:+.2f}")
        md2, sd2, t2, w2 = paired_stats(scores_odd_bank, scores_b234)
        d2 = md2 / sd2 if sd2 > 1e-12 else 0.0
        print(f"       Paired (Full Odd Bank minus B(2,3,4) alone)     : {md2:+.2f} +/- {sd2:.2f}% | wins={w2}/20 | d={d2:+.2f} | t={t2:+.2f}")

    # --- FULL END-TO-END COMPILED C++ (-O3 -march=native) TIMING ---
    print("\n--- Full End-to-End Compiled C++ (-O3 -march=native) Timing (N=32 Unified Layout) ---")
    rng_t = np.random.default_rng(42)
    pair0 = generate_chiral_pairs(rng_t, 1, 6.0, 10.0)[0]
    R0 = rand_so3_batch(rng_t, 1)
    Rq = rand_so3_batch(rng_t, 1)
    x_db = sample_objects_rotated(V32, np.ones(32), [pair0[0]], R0, 0.0, rng_t)[0]
    x_q = sample_objects_rotated(V32, np.ones(32), [pair0[0]], Rq, 0.0, rng_t)[0]

    us_b234, us_bank, us_i60_s1, us_dense_s1, us_gn4 = run_cpp_end2end_timing(
        V32, G60, perms32, W_c, x_db, x_q, K_inv, bank
    )
    us_i60_1v1_t1 = us_i60_s1 + us_gn4
    us_i60_1v1_t2 = us_i60_s1 + 2.0 * us_gn4
    us_i60_pair_t2 = 2.0 * us_i60_s1 + 4.0 * us_gn4
    us_dense_1v1_t1 = us_dense_s1 + us_gn4
    us_dense_pair_t2 = 2.0 * us_dense_s1 + 4.0 * us_gn4
    print(f"  1. SH L=0..4 + Wigner-3j B(2,3,4) (End-to-End, 1 query)        : {us_b234:7.2f} us  (invariant, no pose)")
    print(f"  2. SH L=0..4 + Full Odd Wigner-3j Bank (End-to-End, 1 query)   : {us_bank:7.2f} us  (invariant, no pose)")
    print(f"  3. Stage-1 I-60 Perm LUT Only (1v1, 1.9 KB LUT)                : {us_i60_s1:7.2f} us")
    print(f"  4. Stage-1 Dense-60 RBF Only (1v1, 246 KB LUT)                 : {us_dense_s1:7.2f} us")
    print(f"  5. Stage-2 4-Step Gauss-Newton Refinement (1 start, cont. R)   : {us_gn4:7.2f} us")
    print(f"  6. FULL END-TO-END I-60 + Top-1 GN (1v1 template)              : {us_i60_1v1_t1:7.2f} us  (vs Dense-60: {us_dense_1v1_t1:7.2f} us -> {us_dense_1v1_t1/us_i60_1v1_t1:.2f}x)")
    print(f"  7. FULL END-TO-END I-60 + Top-2 GN (1v1 template)              : {us_i60_1v1_t2:7.2f} us")
    print(f"  8. FULL END-TO-END I-60 + Top-2 GN (L vs R Chiral Pair = 4xGN) : {us_i60_pair_t2:7.2f} us  (vs Dense-60: {us_dense_pair_t2:7.2f} us -> {us_dense_pair_t2/us_i60_pair_t2:.2f}x)")
    print(f"  --> Stage-2 GN fraction of full 1v1 (Top-1) runtime            : {100.0 * us_gn4 / us_i60_1v1_t1:.1f}%  (Pair Top-2: {100.0 * 4*us_gn4 / us_i60_pair_t2:.1f}%)")
    print(f"  --> Pure chiral invariant speedup vs Chiral Pair Top-2 GN      : Full Bank = {us_i60_pair_t2 / us_bank:.1f}x faster | B(2,3,4) = {us_i60_pair_t2 / us_b234:.1f}x faster")


if __name__ == "__main__":
    main()
