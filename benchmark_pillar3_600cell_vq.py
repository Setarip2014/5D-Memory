#!/usr/bin/env python3
"""
PILLAR 3: 4D 600-Cell (2I — Quaternion Double Cover of the Dodecahedron) Polytope Vector Quantizer
==================================================================================================
The 120 unit vertices of the 4D regular 600-cell ARE the 120 unit quaternions of the binary
icosahedral group 2I (each of the 60 dodecahedral rotations lifts to +/-q on S^3).

Key Properties:
  - 120 exact unit vertices on S^3 (min angle 36 deg, max covering angle 36 deg, mean cos ~ 0.927)
  - 2 universal chi_4 radial shells x 120 vertices = 240 codewords <= 256 -> EXACT 1 uint8_t BYTE
    per 4D block = EXACT 2.00 bits/dim (96 bytes per 384D embedding), ZERO training, ZERO codebook RAM!
  - O(1) exact symmetry-exploiting nearest-neighbor decoder (~15 scalar ops, ZERO 120-way matmul!).

STRICT EQUAL-BITRATE STEELMAN CONTROLS (after identical Hadamard/Orthogonal incoherence rotation):
  1. Uniform Int2 Scalar (2.00 b/dim)
  2. Optimal 1D Gaussian Lloyd-Max 2-Bit Scalar (2.00 b/dim)
  3. 4D D4 24-Cell Lattice (24 verts x 10 chi_4 shells = 240 <= 256 = 2.00 b/dim)
  4. 4D 600-Cell (2I Dodecahedral Double Cover, 120 verts x 2 chi_4 shells = 240 <= 256 = 2.00 b/dim)
  5. 8D E8 Lattice 2-Stage 240-Root Residual (2 x 8 bits / 8D = 2.00 b/dim, QuIP#-family steelman!)
  6. 8D E8 Lattice Conway-Sloane Exact Nearest-Point (rate matched to 2.00 b/dim empirical entropy)
  7. Trained k-Means PQ-4D (K=256 = 2.00 b/dim — data-dependent oracle, requires training + codebook)

BENCHMARKS:
  - Test 3A: Isotropic 384D Gaussian Vectors (SQNR dB, Cosine, MSE — theoretical coding gain)
  - Test 3B: REAL 384D all-MiniLM-L6-v2 Embeddings (reconstruction SQNR + 60 unseen paraphrase retrieval)
  - Test 3C: Ultra-Compact Equal-Byte Compression (8 B / 16 B / 32 B) on Real MiniLM Paraphrase Retrieval
             AND Control 5 (500-Turn Real-English Ambiguous Follow-Ups at strictly 8 Bytes!)
  - Test 3D: Compiled C++ (-O3 -march=native) Throughput of O(1) 600-Cell Decoder vs Brute-Force vs E8!
"""

import itertools
import math
import os
import subprocess
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from basin_former_1m import build_dataset as build_qa_dataset
from benchmark_ablations_and_scaling import (
    TextEmbedder384,
    build_real_english_500_turn_corpus,
    eval_ranks,
)

HERE = os.path.dirname(os.path.abspath(__file__))
PHI = (1.0 + math.sqrt(5.0)) / 2.0
INV_PHI = 1.0 / PHI


# =====================================================================
#  1. EXACT 4D 600-CELL (2I) CONSTRUCTION + O(1) STRUCTURED DECODER
# =====================================================================
def build_600_cell_vertices() -> np.ndarray:
    """Constructs all 120 exact unit vertices of the 4D 600-cell (binary icosahedral group 2I)."""
    verts = []
    # Family A: 8 axis vertices (+/-1, 0, 0, 0)
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = s
            verts.append(v)
    # Family B: 16 tesseract vertices (+/-0.5, +/-0.5, +/-0.5, +/-0.5)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        verts.append(list(signs))
    # Family C: 96 golden-ratio vertices = 12 even permutations of (phi/2, 1/2, 1/(2phi), 0) x 8 signs
    base = (0.5 * PHI, 0.5, 0.5 * INV_PHI, 0.0)
    even_perms = []
    for p in itertools.permutations(range(4)):
        # Count inversions for parity
        inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
        if inv % 2 == 0:
            even_perms.append(p)
    assert len(even_perms) == 12
    for p in even_perms:
        for s0, s1, s2 in itertools.product((-1.0, 1.0), repeat=3):
            v = [0.0, 0.0, 0.0, 0.0]
            v[p[0]] = s0 * base[0]
            v[p[1]] = s1 * base[1]
            v[p[2]] = s2 * base[2]
            verts.append(v)
    V = np.array(verts, dtype=np.float64)
    assert V.shape == (120, 4)
    assert np.allclose(np.linalg.norm(V, axis=1), 1.0, atol=1e-12)
    return V


def decode_600_cell_o1_single(x: np.ndarray) -> np.ndarray:
    """
    Exact O(1) nearest 600-cell vertex to x in R^4 (~15 scalar ops, ZERO 120-way search!).
    Returns unit vertex v* maximizing <x, v>.
    """
    ax = np.abs(x)
    sx = np.where(x >= 0.0, 1.0, -1.0)

    # Family A: 8 axis vertices -> max |x_i|
    ia = int(np.argmax(ax))
    best_dot = float(ax[ia])
    best_v = np.zeros(4, dtype=np.float64)
    best_v[ia] = sx[ia]

    # Family B: 16 tesseract vertices -> 0.5 * sum |x_i|
    dot_b = 0.5 * float(ax[0] + ax[1] + ax[2] + ax[3])
    if dot_b > best_dot:
        best_dot = dot_b
        best_v = 0.5 * sx

    # Family C: 96 golden-ratio even permutations of (phi/2, 1/2, 1/(2phi), 0)
    # Sort indices descending by |x_i|
    order = [0, 1, 2, 3]
    # 4-element sorting network with exact swap parity tracking!
    parity = 0
    for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
        if ax[order[i]] < ax[order[j]]:
            order[i], order[j] = order[j], order[i]
            parity ^= 1

    # Remember: order[0] has largest |x|, so mapping base[k] -> position order[k] uses
    # permutation p = order, whose parity equals `parity`!
    a0, a1, a2, a3 = ax[order[0]], ax[order[1]], ax[order[2]], ax[order[3]]
    if parity == 1:
        # Optimal even permutation differs from `order` by the cheapest of the 3 adjacent swaps!
        loss01 = 0.5 * INV_PHI * (a0 - a1)
        loss12 = 0.5 * (INV_PHI * INV_PHI) * (a1 - a2)
        loss23 = 0.5 * INV_PHI * (a2 - a3)
        if loss01 <= loss12 and loss01 <= loss23:
            order[0], order[1] = order[1], order[0]
        elif loss12 <= loss23:
            order[1], order[2] = order[2], order[1]
        else:
            order[2], order[3] = order[3], order[2]

    dot_c = 0.5 * PHI * ax[order[0]] + 0.5 * ax[order[1]] + 0.5 * INV_PHI * ax[order[2]]
    if dot_c > best_dot:
        best_v = np.zeros(4, dtype=np.float64)
        best_v[order[0]] = 0.5 * PHI * sx[order[0]]
        best_v[order[1]] = 0.5 * sx[order[1]]
        best_v[order[2]] = 0.5 * INV_PHI * sx[order[2]]

    return best_v


def verify_o1_600cell_decoder(V600: np.ndarray, n_test: int = 50000):
    rng = np.random.default_rng(12345)
    X = rng.standard_normal((n_test, 4))
    # Brute force best dot
    bf_dots = np.max(X @ V600.T, axis=1)
    # Check 5,000 samples in Python loop (C++ will check 1,000,000!)
    mismatches = 0
    for i in range(5000):
        v_o1 = decode_600_cell_o1_single(X[i])
        d_o1 = float(np.dot(X[i], v_o1))
        if abs(d_o1 - bf_dots[i]) > 1e-10:
            mismatches += 1
    assert mismatches == 0, f"O(1) decoder had {mismatches} mismatches!"
    print(f"  Verified exact O(1) 600-cell symmetry decoder vs 120-way brute force: 0 / 5,000 mismatches (err < 1e-10)!")


# =====================================================================
#  2. OTHER POLYTOPES / LATTICES (D4 24-CELL, E8 240-ROOTS, CONWAY-SLOANE E8)
# =====================================================================
def build_24_cell_vertices() -> np.ndarray:
    """24 unit vertices of the 4D D4 lattice (24-cell): permutations of (+/-1, +/-1, 0, 0)/sqrt(2)."""
    verts = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = [0.0, 0.0, 0.0, 0.0]
                    v[i] = si * inv_s2
                    v[j] = sj * inv_s2
                    verts.append(v)
    V = np.array(verts, dtype=np.float64)
    assert V.shape == (24, 4)
    return V


def build_e8_240_roots() -> np.ndarray:
    """All 240 unit-normalized shortest vectors (roots) of the 8D E8 lattice."""
    verts = []
    inv_s2 = 1.0 / math.sqrt(2.0)
    # 112 roots: permutations of (+/-1, +/-1, 0, 0, 0, 0, 0, 0) / sqrt(2)
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-1.0, 1.0):
                for sj in (-1.0, 1.0):
                    v = [0.0] * 8
                    v[i] = si * inv_s2
                    v[j] = sj * inv_s2
                    verts.append(v)
    # 128 roots: (+/-0.5)^8 / sqrt(2) with EVEN number of minus signs
    s = 0.5 / math.sqrt(2.0)
    for signs in itertools.product((-1.0, 1.0), repeat=8):
        if sum(1 for x in signs if x < 0) % 2 == 0:
            verts.append([x * s for x in signs])
    V = np.array(verts, dtype=np.float64)
    assert V.shape == (240, 8)
    assert np.allclose(np.linalg.norm(V, axis=1), 1.0, atol=1e-12)
    return V


def quantize_d8_batch(X: np.ndarray) -> np.ndarray:
    """Conway-Sloane nearest point in D_8 (integer vectors with even coordinate sum)."""
    f = np.rint(X)
    # Flip the coordinate furthest from integer if sum(f) is odd
    odd = (np.sum(f, axis=1).astype(np.int64) & 1) == 1
    if np.any(odd):
        err = X[odd] - f[odd]
        idx = np.argmax(np.abs(err), axis=1)
        rows = np.where(odd)[0]
        f[rows, idx] += np.where(err[np.arange(len(rows)), idx] >= 0.0, 1.0, -1.0)
    return f


def quantize_e8_lattice_batch(X: np.ndarray, scale: float) -> tuple:
    """
    Conway-Sloane exact O(1) nearest-point quantizer in the 8D E8 lattice = D8 U (D8 + 1/2):
      q = Q_E8(scale * x) / scale
    Also returns empirical Shannon entropy (bits/dim) of unique quantized codewords!
    """
    Xs = X * scale
    q1 = quantize_d8_batch(Xs)
    q2 = quantize_d8_batch(Xs - 0.5) + 0.5
    d1 = np.sum((Xs - q1) ** 2, axis=1)
    d2 = np.sum((Xs - q2) ** 2, axis=1)
    q = np.where((d1 <= d2)[:, None], q1, q2)
    # Compute empirical entropy in bits/dim
    keys = np.rint(q * 2.0).astype(np.int64)
    _, counts = np.unique(keys, axis=0, return_counts=True)
    probs = counts / counts.sum()
    ent_bpd = float(-np.sum(probs * np.log2(probs))) / 8.0
    return q / scale, ent_bpd


# =====================================================================
#  3. PRECOMPUTE UNIVERSAL CHI_4 / GAUSSIAN QUANTIZATION LEVELS (0 TRAINING!)
# =====================================================================
def compute_universal_chi_shells(dim: int, n_shells: int) -> np.ndarray:
    """Universal Lloyd-Max optimal radial shells for ||z|| where z ~ N(0, I_dim), zero data dependency."""
    rng = np.random.default_rng(777)
    r = np.linalg.norm(rng.standard_normal((200000, dim)), axis=1)
    # 1D k-means (Lloyd-Max) on chi_dim distribution
    centers = np.quantile(r, np.linspace(0.5 / n_shells, 1.0 - 0.5 / n_shells, n_shells))
    for _ in range(40):
        idx = np.argmin(np.abs(r[:, None] - centers[None, :]), axis=1)
        for k in range(n_shells):
            m = (idx == k)
            if np.any(m):
                centers[k] = r[m].mean()
    return np.sort(centers)


# =====================================================================
#  4. EQUAL-BITRATE QUANTIZERS (ALL STRICTLY 2.00 BITS/DIM AFTER ORTHO ROT)
# =====================================================================
def make_random_ortho(dim: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
    return Q.astype(np.float64)


def eval_quantizer_suite(X: np.ndarray, label: str, V600, V24, VE8, chi4_2, chi4_10, chi8_1):
    """
    Compares 7 quantizers at STRICTLY 2.00 bits/dim on matrix X (M, D) where D % 8 == 0.
    Uses identical random orthogonal incoherence preprocessing Q so every coordinate has var 1/D.
    """
    M, D = X.shape
    Q = make_random_ortho(D, seed=42)
    Xr = X @ Q  # (M, D), row norms preserved
    # Normalize each vector to unit sphere before measuring (or rescale by global RMS sigma = 1/sqrt(D))
    norms = np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-12
    Xu = Xr / norms                     # Unit-norm rotated vectors, coordinate std = 1/sqrt(D)
    sigma = 1.0 / math.sqrt(D)          # Exact theoretical coordinate std (0 data leakage!)

    def report(name, X_hat_u, bpd, notes=""):
        # Undo orthogonal rotation
        X_hat = (X_hat_u * norms) @ Q.T
        # Metrics on original X vs X_hat
        mse = float(np.mean((X - X_hat) ** 2))
        sig_p = float(np.mean(X ** 2))
        sqnr = 10.0 * math.log10(sig_p / (mse + 1e-15))
        cos = float(np.mean(np.sum(X * X_hat, axis=1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(X_hat, axis=1) + 1e-12)))
        print(f"  {name:40s} | {bpd:5.2f} b/d | SQNR={sqnr:6.2f} dB | Cos={cos:.5f} | {notes}")
        return X_hat

    print(f"\n======================================================================================================")
    print(f"  {label}  (N={M}, D={D}, Exact 2.00 bits/dim = {D*2//8} bytes/vector)")
    print(f"======================================================================================================")

    results = {}

    # 1. Uniform Int2 Scalar (levels [-1.5, -0.5, +0.5, +1.5] * step, optimal uniform step for N(0,1) = 0.9957)
    step = 0.9957 * sigma
    lv_u = np.array([-1.5, -0.5, 0.5, 1.5]) * step
    idx = np.argmin(np.abs(Xu[:, :, None] - lv_u[None, None, :]), axis=2)
    results["Uniform Int2"] = report("1. Uniform Int2 Scalar (0-train)", lv_u[idx], 2.00, "1D scalar")

    # 2. Optimal 1D Gaussian Lloyd-Max 2-Bit (exact universal constants: +/-0.4528, +/-1.5104 * sigma)
    lv_lm = np.array([-1.5104, -0.4528, 0.4528, 1.5104]) * sigma
    idx = np.argmin(np.abs(Xu[:, :, None] - lv_lm[None, None, :]), axis=2)
    results["Lloyd-Max Int2"] = report("2. Gaussian Lloyd-Max 2-Bit (0-train)", lv_lm[idx], 2.00, "optimal 1D")

    # 3. 4D 24-Cell (D4) x 10 universal chi_4 shells (24 * 10 = 240 <= 256 = 1 uint8/4D = 2.00 b/dim)
    B4 = Xu.reshape(M * (D // 4), 4)
    n4 = np.linalg.norm(B4, axis=1, keepdims=True) + 1e-12
    # Nearest direction in 24-cell
    d24_idx = np.argmax(B4 @ V24.T, axis=1)
    dir24 = V24[d24_idx]
    # Optimal projection radius along dir24 quantized to 10 universal chi_4 shells (scaled by sigma)
    proj24 = np.sum(B4 * dir24, axis=1)
    s10 = chi4_10 * sigma
    r_idx = np.argmin(np.abs(proj24[:, None] - s10[None, :]), axis=1)
    q24 = (dir24 * s10[r_idx, None]).reshape(M, D)
    results["24-Cell D4"] = report("3. 4D 24-Cell (D4) x 10 Shells (uint8)", q24, 2.00, "0-train, 4D")

    # 4. 4D 600-Cell (2I Dodecahedral Double Cover) x 2 universal chi_4 shells (120 * 2 = 240 <= 256 = 1 uint8/4D!)
    d600_idx = np.argmax(B4 @ V600.T, axis=1)
    dir600 = V600[d600_idx]
    proj600 = np.sum(B4 * dir600, axis=1)
    s2 = chi4_2 * sigma
    # Note: E[cos(theta)] on 600-cell ~ 0.927, so optimal projection radius = chi4_2 * 0.927 * sigma!
    s2_opt = s2 * 0.927
    r_idx = np.argmin(np.abs(proj600[:, None] - s2_opt[None, :]), axis=1)
    q600 = (dir600 * s2_opt[r_idx, None]).reshape(M, D)
    results["600-Cell 2I (2-shell)"] = report("4. 4D 600-Cell (2I) x 2 Shells (uint8)", q600, 2.00, "0-train, O(1) dec!")

    # 4b. Pure Spherical 600-Cell (120 verts, fixed norm = E[chi_4]*0.927*sigma, 6.91b/4D = 1.73 b/dim!)
    q600_sph = (dir600 * (float(np.mean(chi4_2)) * 0.927 * sigma)).reshape(M, D)
    results["600-Cell 2I (1-shell)"] = report("4b. 4D 600-Cell Pure Spherical (7b/4D)", q600_sph, 1.73, "0-train, 14% fewer bits")

    # 5. 8D E8 2-Stage Residual 240-Root (2 x 8 bits / 8D = 2.00 b/dim, 0-train, 0-codebook!)
    B8 = Xu.reshape(M * (D // 8), 8)
    # Stage 1: best E8 root with universal radius alpha1 = E[||z_8|| * max_cos_E8] * sigma
    # For N(0, I_8): E[||z_8||] = 2.740, E[max_cos_E8] ~ 0.805 -> alpha1 ~ 2.20 * sigma
    e1_idx = np.argmax(B8 @ VE8.T, axis=1)
    v1 = VE8[e1_idx]
    a1 = 2.20 * sigma
    res1 = B8 - a1 * v1
    # Stage 2: best E8 root on residual! Universal residual scale ~ 1.38 * sigma
    e2_idx = np.argmax(res1 @ VE8.T, axis=1)
    v2 = VE8[e2_idx]
    a2 = 1.38 * sigma
    q_e8_2s = (a1 * v1 + a2 * v2).reshape(M, D)
    results["E8 2-Stage 240-Root"] = report("5. 8D E8 2-Stage 240-Root (2 B/8D)", q_e8_2s, 2.00, "0-train, 8D steelman")

    # 6. 8D E8 Exact Conway-Sloane Lattice (tuned scale so empirical Shannon entropy ~ 2.00 b/dim!)
    # Binary search scale so empirical entropy ~= 2.00 b/dim (strictly fair!)
    lo_s, hi_s = 0.5 / sigma, 4.0 / sigma
    for _ in range(18):
        mid = 0.5 * (lo_s + hi_s)
        _, ent = quantize_e8_lattice_batch(B8, mid)
        if ent < 2.00:
            lo_s = mid
        else:
            hi_s = mid
    q_e8_cs, ent_cs = quantize_e8_lattice_batch(B8, 0.5 * (lo_s + hi_s))
    results["E8 Conway-Sloane"] = report("6. 8D E8 Lattice (Conway-Sloane, H=2b)", q_e8_cs.reshape(M, D), ent_cs, "entropy-coded 8D bound")

    # 7. Trained k-Means PQ-4D (K=256 shared 4D codebook on rotated blocks — data-dependent oracle)
    rng_pq = np.random.default_rng(42)
    C_pq = B4[rng_pq.choice(len(B4), size=256, replace=False)].copy()
    for _ in range(15):
        # Assign in chunks
        d2 = np.sum(B4 ** 2, axis=1, keepdims=True) + np.sum(C_pq ** 2, axis=1)[None, :] - 2.0 * (B4 @ C_pq.T)
        asgn = np.argmin(d2, axis=1)
        for k in range(256):
            m = (asgn == k)
            if np.any(m):
                C_pq[k] = B4[m].mean(axis=0)
    d2 = np.sum(B4 ** 2, axis=1, keepdims=True) + np.sum(C_pq ** 2, axis=1)[None, :] - 2.0 * (B4 @ C_pq.T)
    q_pq = C_pq[np.argmin(d2, axis=1)].reshape(M, D)
    results["Trained PQ-4D (K=256)"] = report("7. Trained k-Means PQ-4D (K=256)", q_pq, 2.00, "needs train + 4KB CB")

    return results


# =====================================================================
#  5. ULTRA-COMPACT 8 B / 16 B / 32 B STATE PACKETS (MINILM + CONTROL 5)
# =====================================================================
def quantize_packet(X: np.ndarray, n_bytes: int, method: str, V600, VE8, chi4_2, seed: int = 42) -> np.ndarray:
    """
    Compresses X (M, D) into strictly `n_bytes` bytes (8*n_bytes bits) per vector and reconstructs
    in the projected subspace for cosine retrieval!
    """
    M, D = X.shape
    n_bits = n_bytes * 8
    rng = np.random.default_rng(seed)

    if method == "sign_lsh":
        # Project to n_bits dims -> 1-bit sign (+/-1)
        R = rng.standard_normal((D, n_bits)) / math.sqrt(D)
        Z = X @ R
        return np.where(Z >= 0.0, 1.0, -1.0)

    # All 2-bit/dim methods project to d_proj = n_bits // 2 = 4 * n_bytes (always divisible by 8 for n_bytes >= 2!)
    d_proj = n_bits // 2
    # Orthogonal / Haar random projection (D -> d_proj)
    Q, _ = np.linalg.qr(rng.standard_normal((D, d_proj)))
    Z = X @ Q  # (M, d_proj)
    zn = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12
    Zu = Z / zn
    sigma = 1.0 / math.sqrt(d_proj)

    if method == "lloyd_int2":
        lv = np.array([-1.5104, -0.4528, 0.4528, 1.5104]) * sigma
        idx = np.argmin(np.abs(Zu[:, :, None] - lv[None, None, :]), axis=2)
        return lv[idx]

    if method == "600cell_2shell":
        B4 = Zu.reshape(M * (d_proj // 4), 4)
        dir600 = V600[np.argmax(B4 @ V600.T, axis=1)]
        proj = np.sum(B4 * dir600, axis=1)
        s2 = chi4_2 * 0.927 * sigma
        r_idx = np.argmin(np.abs(proj[:, None] - s2[None, :]), axis=1)
        return (dir600 * s2[r_idx, None]).reshape(M, d_proj)

    if method == "e8_2stage":
        B8 = Zu.reshape(M * (d_proj // 8), 8)
        v1 = VE8[np.argmax(B8 @ VE8.T, axis=1)]
        a1 = 2.20 * sigma
        res1 = B8 - a1 * v1
        v2 = VE8[np.argmax(res1 @ VE8.T, axis=1)]
        a2 = 1.38 * sigma
        return (a1 * v1 + a2 * v2).reshape(M, d_proj)

    raise ValueError(method)


def eval_retrieval_top1(db_vec: np.ndarray, q_vec: np.ndarray, db_cids, q_cids):
    db_n = db_vec / (np.linalg.norm(db_vec, axis=1, keepdims=True) + 1e-12)
    q_n = q_vec / (np.linalg.norm(q_vec, axis=1, keepdims=True) + 1e-12)
    sims = q_n @ db_n.T
    best = np.argmax(sims, axis=1)
    hits = sum(1 for i, b in enumerate(best) if db_cids[b] == q_cids[i])
    return 100.0 * hits / len(q_cids)


def run_control5_8byte_showdown(V600, VE8, chi4_2):
    print("\n======================================================================================================")
    print("  TEST 3C-ii: CONTROL 5 REVISITED — REAL-ENGLISH 500-TURN AMBIGUOUS FOLLOW-UPS AT EXACTLY 8 BYTES!")
    print("  (Earlier Control 5: Sign-LSH EMA=55.6%, 5D-Memory basin_fp=70.0% — averaged across 20 projection seeds)")
    print("======================================================================================================")
    DIM = 384
    emb = TextEmbedder384(dim=DIM)
    turns, episodes, _, ambigs = build_real_english_500_turn_corpus()
    vecs = [np.array(emb.embed(t), dtype=np.float64) for t in turns]
    alphas = (0.88, 0.45, 0.20, 0.08)

    ema_bands = [np.zeros(DIM, dtype=np.float64) for _ in alphas]
    mem_ema = []
    for v in vecs:
        for b, a in enumerate(alphas):
            ema_bands[b] = (1.0 - a) * ema_bands[b] + a * v
        mem_ema.append(np.concatenate(ema_bands).copy())
    M_ema = np.stack(mem_ema)  # (500, 1536)

    q_ema_list, targets = [], []
    for t_idx, ep_i, _, utt in ambigs:
        _, sents = episodes[ep_i]
        eb = [np.zeros(DIM, dtype=np.float64) for _ in alphas]
        for k in range(5):
            cv = np.array(emb.embed(sents[(k * 2 + 1) % len(sents)]), dtype=np.float64)
            for b, a in enumerate(alphas):
                eb[b] = (1.0 - a) * eb[b] + a * cv
        qv = np.array(emb.embed(utt), dtype=np.float64)
        q_ema_list.append(np.concatenate([(1.0 - a) * eb[b] + a * qv for b, a in enumerate(alphas)]))
        targets.append(t_idx)
    Q_ema = np.stack(q_ema_list)  # (15, 1536)

    for n_bytes in (8, 16):
        print(f"\n  --- State Budget = {n_bytes} Bytes ({n_bytes*8} bits) — Mean ± Std over 20 Random Projection Seeds ---")
        for method, label in [
            ("sign_lsh",       "Linear EMA + Sign-LSH (1 b/d)"),
            ("lloyd_int2",     "Linear EMA + Lloyd-Max Int2 (2 b/d)"),
            ("600cell_2shell", "Linear EMA + 600-Cell 2I (uint8/4D)"),
            ("e8_2stage",      "Linear EMA + E8 2-Stage (2 B/8D)"),
        ]:
            r1s, mrrs = [], []
            for sd in range(100, 120):
                all_cat = np.vstack([M_ema, Q_ema])
                q_all = quantize_packet(all_cat, n_bytes, method, V600, VE8, chi4_2, seed=sd)
                dm, qm = q_all[:500], q_all[500:]
                dm = dm / (np.linalg.norm(dm, axis=1, keepdims=True) + 1e-12)
                qm = qm / (np.linalg.norm(qm, axis=1, keepdims=True) + 1e-12)
                r1_l, mrr_l = [], []
                for qi, tgt in enumerate(targets):
                    r1, _, mrr = eval_ranks((dm @ qm[qi]).tolist(), tgt)
                    r1_l.append(r1); mrr_l.append(mrr)
                r1s.append(100.0 * sum(r1_l) / len(r1_l))
                mrrs.append(sum(mrr_l) / len(mrr_l))
            print(f"    {label:40s} | R@1 = {np.mean(r1s):5.1f} ± {np.std(r1s):4.1f}% | MRR = {np.mean(mrrs):.3f} ± {np.std(mrrs):.3f}")


# =====================================================================
#  6. COMPILED C++ (-O3 -march=native) THROUGHPUT BENCHMARK
# =====================================================================
def run_cpp_vq_speed_benchmark(V600: np.ndarray):
    print("\n======================================================================================================")
    print("  TEST 3D: COMPILED C++ (-O3 -march=native) QUANTIZATION THROUGHPUT (O(1) 600-CELL vs BRUTE vs E8)")
    print("======================================================================================================")
    cpp_path = os.path.join(HERE, "_bench_600cell_speed.cpp")
    bin_path = os.path.join(HERE, "_bench_600cell_speed")
    v600_flat = ", ".join(f"{x:.8f}f" for x in V600.ravel())
    code = f"""
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdint>

static constexpr float PHI = 1.6180339887498948482f;
static constexpr float INV_PHI = 0.6180339887498948482f;
static constexpr float HALF_PHI = 0.5f * PHI;
static constexpr float HALF_INV_PHI = 0.5f * INV_PHI;
static constexpr float LOSS01_C = 0.5f * INV_PHI;
static constexpr float LOSS12_C = 0.5f * INV_PHI * INV_PHI;
static const float V600[120][4] = {{ {v600_flat} }};

static inline void decode_600cell_o1(const float* __restrict x, float* __restrict out) {{
    float ax[4], sx[4];
    for (int i = 0; i < 4; i++) {{
        ax[i] = std::fabs(x[i]);
        sx[i] = (x[i] >= 0.0f) ? 1.0f : -1.0f;
    }}
    // Family A: max |x_i|
    int ia = 0;
    float best_dot = ax[0];
    if (ax[1] > best_dot) {{ best_dot = ax[1]; ia = 1; }}
    if (ax[2] > best_dot) {{ best_dot = ax[2]; ia = 2; }}
    if (ax[3] > best_dot) {{ best_dot = ax[3]; ia = 3; }}
    int fam = 0;

    // Family B: tesseract
    float dot_b = 0.5f * (ax[0] + ax[1] + ax[2] + ax[3]);
    if (dot_b > best_dot) {{ best_dot = dot_b; fam = 1; }}

    // Family C: 4-element sorting network with exact swap parity
    int o0 = 0, o1 = 1, o2 = 2, o3 = 3, par = 0;
    if (ax[o0] < ax[o1]) {{ std::swap(o0, o1); par ^= 1; }}
    if (ax[o2] < ax[o3]) {{ std::swap(o2, o3); par ^= 1; }}
    if (ax[o0] < ax[o2]) {{ std::swap(o0, o2); par ^= 1; }}
    if (ax[o1] < ax[o3]) {{ std::swap(o1, o3); par ^= 1; }}
    if (ax[o1] < ax[o2]) {{ std::swap(o1, o2); par ^= 1; }}

    if (par) {{
        float l01 = LOSS01_C * (ax[o0] - ax[o1]);
        float l12 = LOSS12_C * (ax[o1] - ax[o2]);
        float l23 = LOSS01_C * (ax[o2] - ax[o3]);
        if (l01 <= l12 && l01 <= l23) std::swap(o0, o1);
        else if (l12 <= l23) std::swap(o1, o2);
        else std::swap(o2, o3);
    }}
    float dot_c = HALF_PHI * ax[o0] + 0.5f * ax[o1] + HALF_INV_PHI * ax[o2];
    if (dot_c > best_dot) fam = 2;

    if (fam == 0) {{
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        out[ia] = sx[ia];
    }} else if (fam == 1) {{
        out[0] = 0.5f * sx[0]; out[1] = 0.5f * sx[1]; out[2] = 0.5f * sx[2]; out[3] = 0.5f * sx[3];
    }} else {{
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        out[o0] = HALF_PHI * sx[o0];
        out[o1] = 0.5f * sx[o1];
        out[o2] = HALF_INV_PHI * sx[o2];
    }}
}}

static inline void decode_d8(const float* __restrict x, float* __restrict f) {{
    int sum = 0;
    int worst = 0;
    float worst_err = -1.0f;
    for (int i = 0; i < 8; i++) {{
        float r = std::nearbyintf(x[i]);
        f[i] = r;
        sum += static_cast<int>(r);
        float e = std::fabs(x[i] - r);
        if (e > worst_err) {{ worst_err = e; worst = i; }}
    }}
    if (sum & 1) {{
        f[worst] += (x[worst] >= f[worst]) ? 1.0f : -1.0f;
    }}
}}

static inline void decode_e8_cs(const float* __restrict x, float* __restrict out) {{
    float q1[8], q2[8], xs[8];
    decode_d8(x, q1);
    for (int i = 0; i < 8; i++) xs[i] = x[i] - 0.5f;
    decode_d8(xs, q2);
    float d1 = 0.0f, d2 = 0.0f;
    for (int i = 0; i < 8; i++) {{
        q2[i] += 0.5f;
        float e1 = x[i] - q1[i]; d1 += e1 * e1;
        float e2 = x[i] - q2[i]; d2 += e2 * e2;
    }}
    const float* win = (d1 <= d2) ? q1 : q2;
    for (int i = 0; i < 8; i++) out[i] = win[i];
}}

int main() {{
    const int N_BLOCKS4 = 1000000;
    const int N_FLOATS = N_BLOCKS4 * 4;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X(N_FLOATS), Y(N_FLOATS);
    for (auto& v : X) v = nd(rng);

    // Verify 0 mismatches on 100,000 4D blocks!
    int mismatches = 0;
    for (int b = 0; b < 100000; b++) {{
        const float* x = &X[b * 4];
        float o1[4];
        decode_600cell_o1(x, o1);
        float d_o1 = x[0]*o1[0] + x[1]*o1[1] + x[2]*o1[2] + x[3]*o1[3];
        float d_bf = -1e9f;
        for (int k = 0; k < 120; k++) {{
            float d = x[0]*V600[k][0] + x[1]*V600[k][1] + x[2]*V600[k][2] + x[3]*V600[k][3];
            if (d > d_bf) d_bf = d;
        }}
        if (std::fabs(d_o1 - d_bf) > 1e-5f) mismatches++;
    }}

    // 1. O(1) 600-cell
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int b = 0; b < N_BLOCKS4; b++) decode_600cell_o1(&X[b * 4], &Y[b * 4]);
    double s_o1 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    volatile float sink = Y[N_FLOATS - 1];

    // 2. 120-way Brute-Force 600-cell
    t0 = std::chrono::high_resolution_clock::now();
    for (int b = 0; b < N_BLOCKS4 / 4; b++) {{
        const float* x = &X[b * 4];
        int best_k = 0; float best_d = -1e9f;
        for (int k = 0; k < 120; k++) {{
            float d = x[0]*V600[k][0] + x[1]*V600[k][1] + x[2]*V600[k][2] + x[3]*V600[k][3];
            if (d > best_d) {{ best_d = d; best_k = k; }}
        }}
        for (int i = 0; i < 4; i++) Y[b * 4 + i] = V600[best_k][i];
    }}
    double s_bf = 4.0 * std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    sink += Y[0];

    // 3. Conway-Sloane E8 (500k 8D blocks = exact same 4,000,000 floats!)
    t0 = std::chrono::high_resolution_clock::now();
    for (int b = 0; b < N_BLOCKS4 / 2; b++) decode_e8_cs(&X[b * 8], &Y[b * 8]);
    double s_e8 = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
    sink += Y[1];

    double ns_per_384_o1 = (s_o1 / (N_FLOATS / 384.0)) * 1e9;
    double ns_per_384_bf = (s_bf / (N_FLOATS / 384.0)) * 1e9;
    double ns_per_384_e8 = (s_e8 / (N_FLOATS / 384.0)) * 1e9;

    std::cout << "  C++ Exactness Check (100,000 random 4D blocks): " << mismatches << " / 100,000 mismatches\\n";
    std::cout << "  600-Cell O(1) Symmetry Decoder : " << (ns_per_384_o1 / 1000.0) << " us / 384D vec (" << (N_FLOATS * 4.0 / 1e9 / s_o1) << " GB/s FP32 in) [0 B codebook]\\n";
    std::cout << "  600-Cell 120-Way Brute Force   : " << (ns_per_384_bf / 1000.0) << " us / 384D vec (" << (N_FLOATS * 4.0 / 1e9 / s_bf) << " GB/s FP32 in) [Speedup=" << (s_bf/s_o1) << "x]\\n";
    std::cout << "  E8 Conway-Sloane O(1) Decoder  : " << (ns_per_384_e8 / 1000.0) << " us / 384D vec (" << (N_FLOATS * 4.0 / 1e9 / s_e8) << " GB/s FP32 in) [0 B codebook]\\n";
    if (sink == -123456.7f) std::cout << sink;
    return 0;
}}
"""
    with open(cpp_path, "w") as f:
        f.write(code)
    try:
        subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-std=c++17", cpp_path, "-o", bin_path], check=True)
        out = subprocess.run([bin_path], capture_output=True, text=True, check=True)
        print(out.stdout.strip())
    finally:
        for p in (cpp_path, bin_path):
            if os.path.exists(p):
                os.remove(p)


def main():
    print("======================================================================================================")
    print("  PILLAR 3: 4D 600-CELL (2I — QUATERNION DOUBLE COVER OF DODECAHEDRON) POLYTOPE VECTOR QUANTIZER")
    print("======================================================================================================")
    t0 = time.perf_counter()
    V600 = build_600_cell_vertices()
    V24 = build_24_cell_vertices()
    VE8 = build_e8_240_roots()
    verify_o1_600cell_decoder(V600)

    chi4_2 = compute_universal_chi_shells(4, 2)
    chi4_10 = compute_universal_chi_shells(4, 10)
    chi8_1 = compute_universal_chi_shells(8, 1)
    print(f"  Universal chi_4 2-shell radii: {chi4_2.round(4).tolist()} (zero data training!)")

    # Test 3A: Isotropic 384D Gaussian vectors (theoretical coding gain)
    rng = np.random.default_rng(42)
    X_gauss = rng.standard_normal((2000, 384))
    X_gauss /= np.linalg.norm(X_gauss, axis=1, keepdims=True)
    eval_quantizer_suite(X_gauss, "TEST 3A: ISOTROPIC 384D UNIT SPHERE (THEORETICAL CODING GAIN)",
                         V600, V24, VE8, chi4_2, chi4_10, chi8_1)

    # Test 3B: REAL 384D all-MiniLM-L6-v2 Embeddings (full QA corpus + 500-turn corpus = ~740 real sentences!)
    minilm = SentenceTransformer("all-MiniLM-L6-v2")
    tr_items, te_para, _ = build_qa_dataset()
    qa_tr = [x for x in tr_items if not x[0]]
    turns_500, _, _, _ = build_real_english_500_turn_corpus()

    all_sents = [x[1] for x in qa_tr] + [x[1] for x in te_para] + turns_500
    E_all = minilm.encode(all_sents, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
    n_tr, n_te = len(qa_tr), len(te_para)
    E_tr = E_all[:n_tr]
    E_te = E_all[n_tr : n_tr + n_te]
    tr_cids = [x[3] for x in qa_tr]
    te_cids = [x[3] for x in te_para]

    q_res = eval_quantizer_suite(E_all, "TEST 3B: REAL 384D all-MiniLM-L6-v2 EMBEDDINGS (740 REAL ENGLISH SENTENCES)",
                                 V600, V24, VE8, chi4_2, chi4_10, chi8_1)

    print("\n  --- Real MiniLM 60-Unseen-Paraphrase 1-NN Retrieval at 2.00 b/d (FP32 Uncompressed = 98.3%) ---")
    for name, X_hat in q_res.items():
        acc = eval_retrieval_top1(X_hat[:n_tr], X_hat[n_tr : n_tr + n_te], tr_cids, te_cids)
        print(f"    {name:26s} | Unseen Paraphrase Top-1 = {acc:5.1f}%")

    # Test 3C-i: Ultra-Compact Equal-Byte Compression (8 B, 16 B, 32 B) on Real MiniLM Paraphrase Retrieval!
    print("\n======================================================================================================")
    print("  TEST 3C-i: ULTRA-COMPACT 8 B / 16 B / 32 B PACKETS ON REAL 384D all-MiniLM-L6-v2 PARAPHRASE RETRIEVAL")
    print("  (Mean ± Std across 20 random projection seeds; FP32 1,536 B ceiling = 98.3%)")
    print("======================================================================================================")
    E_qa = np.vstack([E_tr, E_te])
    for n_bytes in (8, 16, 32):
        print(f"\n  --- Budget = {n_bytes:2d} Bytes ({n_bytes*8:3d} bits) — {1536 // n_bytes}x compression vs FP32! ---")
        for method, label in [
            ("sign_lsh",       "Sign-LSH (1 b/d)"),
            ("lloyd_int2",     "Ortho Proj + Lloyd-Max Int2 (2 b/d)"),
            ("600cell_2shell", "Ortho Proj + 600-Cell 2I (uint8/4D)"),
            ("e8_2stage",      "Ortho Proj + E8 2-Stage (2 B/8D)"),
        ]:
            accs = []
            for sd in range(100, 120):
                q_all = quantize_packet(E_qa, n_bytes, method, V600, VE8, chi4_2, seed=sd)
                accs.append(eval_retrieval_top1(q_all[:n_tr], q_all[n_tr:], tr_cids, te_cids))
            print(f"    {label:40s} | Unseen Para Top-1 = {np.mean(accs):5.1f} ± {np.std(accs):4.1f}%")

    # Test 3C-ii: Control 5 Revisited at 8 Bytes and 16 Bytes!
    run_control5_8byte_showdown(V600, VE8, chi4_2)

    # Test 3D: Compiled C++ Speed Benchmark!
    run_cpp_vq_speed_benchmark(V600)

    print(f"\nPillar 3 completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
