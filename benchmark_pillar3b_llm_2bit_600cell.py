#!/usr/bin/env python3
"""
PILLAR 3B: Zero-Calibration 2.00-Bit/Weight Real Transformer Quantization (all-MiniLM-L6-v2)
============================================================================================
Quantizes ALL 36 Transformer Linear weight layers (6 layers x {Q, K, V, Out, FFN-up, FFN-down}
= 10.62M weights) of the real 22.7M-parameter `all-MiniLM-L6-v2` Transformer down to
STRICT FIXED-RATE 2.00 bits/weight (16x compression!) with ZERO calibration data and
ZERO fine-tuning, using randomized Hadamard/Orthogonal incoherence preprocessing (QuIP# style).

STRICT FIXED-RATE 2.00 BITS/WEIGHT SHOWDOWN:
  1. FP32 Uncompressed Baseline (32.00 b/w)
  2. Uniform Int2 Scalar (2.00 b/w)
  3. Optimal 1D Gaussian Lloyd-Max 2-Bit Scalar (2.00 b/w)
  4. 4D 600-Cell (2I) 2-Shell (120 x 2 = 240 <= 256 uint8/4w, 2.00 b/w, 0-train)
  5. 4D 600-Cell (2I) 3-Shell Full-256 (16 tesseract + 120 mid + 120 outer = EXACT 256 uint8/4w,
     2.00 b/w, 4 KB universal LUT shared across ALL layers, 0-train!)
  6. 8D E8 2-Stage 240-Root (2 bytes / 8w = 2.00 b/w, 0-train)
  7. 8D E8 Fixed-Rate 16-Bit Lattice (QuIP# E8P family: norm^2 <= 10 -> 56,881 <= 65,536
     codewords = 2 bytes / 8w = 2.00 b/w, 0-train — THE SOTA FIXED-RATE STEELMAN!)

EVALUATED ON REAL END-TO-END MODEL OUTPUTS (740 REAL ENGLISH SENTENCES):
  - Mean Weight Matrix SQNR (dB) across all 36 Linear layers
  - Output Embedding Cosine Similarity vs. FP32 MiniLM (740 sentences)
  - Pairwise Cosine Similarity Pearson r vs. FP32 MiniLM (5,000 sentence pairs)
  - Unseen Paraphrase 1-NN Retrieval Top-1 Accuracy (60 unseen paraphrases, FP32 = 98.3%)
"""

import copy
import itertools
import math
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from basin_former_1m import build_dataset as build_qa_dataset
from benchmark_ablations_and_scaling import build_real_english_500_turn_corpus
from benchmark_pillar3_600cell_vq import (
    build_600_cell_vertices,
    build_e8_240_roots,
    quantize_d8_batch,
    compute_universal_chi_shells,
    make_random_ortho,
    eval_retrieval_top1,
)


def compute_universal_600cell_3shell_radii(V600: np.ndarray):
    """Exact universal 3-shell radii for 16 tesseract + 120 600-cell + 120 600-cell = 256 on N(0, I_4)."""
    V16 = np.array(list(itertools.product((-0.5, 0.5), repeat=4)), dtype=np.float64)
    rng = np.random.default_rng(777)
    Z = rng.standard_normal((150000, 4))
    r0, r1, r2 = 0.76, 1.59, 2.57
    for _ in range(15):
        C = np.vstack([r0 * V16, r1 * V600, r2 * V600])
        c2 = np.sum(C * C, axis=1)
        idx = np.argmin(c2[None, :] - 2.0 * (Z @ C.T), axis=1)
        for k, sl, Vb in [(0, slice(0, 16), V16), (1, slice(16, 136), V600), (2, slice(136, 256), V600)]:
            m = (idx >= sl.start) & (idx < sl.stop)
            if np.any(m):
                v_sel = Vb[idx[m] - sl.start]
                r_new = float(np.mean(np.sum(Z[m] * v_sel, axis=1)))
                if k == 0: r0 = r_new
                elif k == 1: r1 = r_new
                else: r2 = r_new
    return np.vstack([r0 * V16, r1 * V600, r2 * V600]), (r0, r1, r2)


def quantize_e8_fixed16_batch(X: np.ndarray, alpha: float) -> np.ndarray:
    """
    Fixed-rate 16-bit E8 lattice quantizer (QuIP# E8P family: norm^2 <= 10 has 56,881 <= 65,536 points).
    Uses Conway-Sloane nearest lattice point; any vector landing outside norm^2 <= 10 is iteratively
    scaled inward until its nearest E8 point satisfies norm^2 <= 10 (strictly <= 16 bits / 8D!).
    """
    Xs = X * alpha
    def nearest_e8(Z):
        q1 = quantize_d8_batch(Z)
        q2 = quantize_d8_batch(Z - 0.5) + 0.5
        d1 = np.sum((Z - q1) ** 2, axis=1)
        d2 = np.sum((Z - q2) ** 2, axis=1)
        return np.where((d1 <= d2)[:, None], q1, q2)

    q = nearest_e8(Xs)
    n2 = np.sum(q * q, axis=1)
    bad = n2 > 10.01
    shrink = 0.88
    for _ in range(12):
        if not np.any(bad):
            break
        q_try = nearest_e8(Xs[bad] * shrink)
        q[bad] = q_try
        n2 = np.sum(q * q, axis=1)
        bad = n2 > 10.01
        shrink *= 0.88
    # Safety fallback onto 240-root shell norm^2=2 if anything still > 10
    if np.any(bad):
        bn = np.linalg.norm(Xs[bad], axis=1, keepdims=True) + 1e-12
        q[bad] = nearest_e8(Xs[bad] / bn * math.sqrt(2.0))
    return q / alpha


def find_optimal_e8_fixed16_alpha() -> float:
    """Finds universal optimal scale alpha for fixed-rate 16-bit E8 (norm^2 <= 10) on N(0, I_8)."""
    rng = np.random.default_rng(777)
    Z = rng.standard_normal((40000, 8))
    best_a, best_mse = 1.0, 1e9
    for a in np.linspace(0.65, 1.35, 15):
        qh = quantize_e8_fixed16_batch(Z, float(a))
        mse = float(np.mean((Z - qh) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_a = float(a)
    # Fine search around best_a
    for a in np.linspace(best_a - 0.06, best_a + 0.06, 13):
        qh = quantize_e8_fixed16_batch(Z, float(a))
        mse = float(np.mean((Z - qh) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_a = float(a)
    sqnr = 10.0 * math.log10(1.0 / best_mse)
    print(f"  Universal E8 Fixed-Rate 16-bit (norm^2<=10) optimal alpha = {best_a:.4f} (Gaussian SQNR = {sqnr:.2f} dB)")
    return best_a


def quantize_weight_matrix_2bit(W: np.ndarray, method: str, Q_cache: dict,
                                C256: np.ndarray, V600: np.ndarray, chi4_2: np.ndarray,
                                VE8: np.ndarray, e8_alpha: float) -> tuple:
    """
    Quantizes a real Transformer weight matrix W (out_f, in_f) at STRICTLY 2.00 bits/weight
    using QuIP#-style double-sided orthogonal incoherence (Q_L W Q_R^T) + per-row FP16 scale!
    """
    R_dim, C_dim = W.shape
    if R_dim not in Q_cache:
        Q_cache[R_dim] = make_random_ortho(R_dim, seed=1000 + R_dim)
    if C_dim not in Q_cache:
        Q_cache[C_dim] = make_random_ortho(C_dim, seed=2000 + C_dim)
    QL, QR = Q_cache[R_dim], Q_cache[C_dim]

    # Double-sided incoherence rotation (matches QuIP#!)
    Wr = QL @ W @ QR.T
    # Per-row RMS scale (1 FP16 scalar per output channel = 0.01-0.04 b/w negligible overhead, identical for ALL methods!)
    row_rms = np.sqrt(np.mean(Wr * Wr, axis=1, keepdims=True) + 1e-12)
    Z = Wr / row_rms  # Unit-variance rotated weights ~ N(0, 1)!

    if method == "uniform_int2":
        lv = np.array([-1.5, -0.5, 0.5, 1.5]) * 0.9957
        idx = np.argmin(np.abs(Z[:, :, None] - lv[None, None, :]), axis=2)
        Zh = lv[idx]
    elif method == "lloyd_int2":
        lv = np.array([-1.5104, -0.4528, 0.4528, 1.5104])
        idx = np.argmin(np.abs(Z[:, :, None] - lv[None, None, :]), axis=2)
        Zh = lv[idx]
    elif method == "600cell_2shell":
        B4 = Z.reshape(-1, 4)
        dir600 = V600[np.argmax(B4 @ V600.T, axis=1)]
        proj = np.sum(B4 * dir600, axis=1)
        s2 = chi4_2 * 0.927
        r_idx = np.argmin(np.abs(proj[:, None] - s2[None, :]), axis=1)
        Zh = (dir600 * s2[r_idx, None]).reshape(R_dim, C_dim)
    elif method == "600cell_3shell_256":
        B4 = Z.reshape(-1, 4)
        c2 = np.sum(C256 * C256, axis=1)
        # Chunked nearest neighbor to keep peak memory tiny
        out = np.empty_like(B4)
        for s in range(0, len(B4), 32768):
            blk = B4[s : s + 32768]
            idx = np.argmin(c2[None, :] - 2.0 * (blk @ C256.T), axis=1)
            out[s : s + 32768] = C256[idx]
        Zh = out.reshape(R_dim, C_dim)
    elif method == "e8_2stage":
        B8 = Z.reshape(-1, 8)
        out = np.empty_like(B8)
        for s in range(0, len(B8), 16384):
            blk = B8[s : s + 16384]
            v1 = VE8[np.argmax(blk @ VE8.T, axis=1)]
            res1 = blk - 2.20 * v1
            v2 = VE8[np.argmax(res1 @ VE8.T, axis=1)]
            out[s : s + 16384] = 2.20 * v1 + 1.38 * v2
        Zh = out.reshape(R_dim, C_dim)
    elif method == "e8_fixed16":
        B8 = Z.reshape(-1, 8)
        Zh = quantize_e8_fixed16_batch(B8, e8_alpha).reshape(R_dim, C_dim)
    else:
        raise ValueError(method)

    Wh = QL.T @ (Zh * row_rms) @ QR
    mse = float(np.mean((W - Wh) ** 2))
    sqnr = 10.0 * math.log10(float(np.mean(W ** 2)) / (mse + 1e-15))
    return Wh, sqnr


def main():
    print("=========================================================================================================")
    print("  PILLAR 3B: ZERO-CALIBRATION 2.00-BIT/WEIGHT REAL TRANSFORMER QUANTIZATION (all-MiniLM-L6-v2)")
    print("  All 36 Linear Weight Matrices (10.62M Weights) -> Fixed-Rate 2.00 bits/weight (16x Compression!)")
    print("=========================================================================================================")
    t0 = time.perf_counter()

    V600 = build_600_cell_vertices()
    VE8 = build_e8_240_roots()
    chi4_2 = compute_universal_chi_shells(4, 2)
    C256, radii = compute_universal_600cell_3shell_radii(V600)
    print(f"  Universal 600-Cell 3-Shell Full-256 radii: {[round(x, 4) for x in radii]} (16+120+120=256 = 1 uint8/4w!)")
    e8_alpha = find_optimal_e8_fixed16_alpha()

    # Load real all-MiniLM-L6-v2 & sentences
    base_model = SentenceTransformer("all-MiniLM-L6-v2")
    tr_items, te_para, _ = build_qa_dataset()
    qa_tr = [x for x in tr_items if not x[0]]
    turns_500, _, _, _ = build_real_english_500_turn_corpus()
    all_sents = [x[1] for x in qa_tr] + [x[1] for x in te_para] + turns_500[:200]
    n_tr, n_te = len(qa_tr), len(te_para)
    tr_cids = [x[3] for x in qa_tr]
    te_cids = [x[3] for x in te_para]

    # FP32 reference embeddings
    E_fp32 = base_model.encode(all_sents, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
    fp32_acc = eval_retrieval_top1(E_fp32[:n_tr], E_fp32[n_tr : n_tr + n_te], tr_cids, te_cids)
    # 5,000 random sentence pairs for pairwise similarity preservation (Pearson r)
    rng_p = np.random.default_rng(42)
    p_i = rng_p.integers(0, len(all_sents), size=5000)
    p_j = rng_p.integers(0, len(all_sents), size=5000)
    sim_fp32 = np.sum(E_fp32[p_i] * E_fp32[p_j], axis=1)

    # Identify all 36 Transformer encoder Linear layers (leave token embedding table FP32, standard LLM W2A16 eval)
    transformer = base_model[0].auto_model
    target_names = []
    orig_weights = {}
    total_w = 0
    for name, mod in transformer.named_modules():
        if isinstance(mod, torch.nn.Linear) and "encoder.layer" in name:
            target_names.append(name)
            w_np = mod.weight.detach().cpu().numpy().astype(np.float64)
            orig_weights[name] = w_np
            total_w += w_np.size
    print(f"  Target layers: {len(target_names)} Transformer Linear matrices ({total_w/1e6:.2f}M weights)\n")

    Q_cache = {}
    methods = [
        ("uniform_int2",       "1. Uniform Int2 Scalar (2.00 b/w)",        "1D, 0 B CB"),
        ("lloyd_int2",         "2. Gaussian Lloyd-Max 2-Bit (2.00 b/w)",  "opt 1D, 0 B CB"),
        ("600cell_2shell",     "3. 4D 600-Cell (2I) 2-Shell (240/uint8)", "4D, 0 B CB"),
        ("600cell_3shell_256", "4. 4D 600-Cell (2I) 3-Shell (256/uint8)", "4D, 4 KB LUT"),
        ("e8_2stage",          "5. 8D E8 2-Stage 240-Root (2 B/8w)",      "8D, 0 B CB"),
        ("e8_fixed16",         "6. 8D E8 Fixed-16b (QuIP# E8P, 2 B/8w)",  "8D, 56.9k CB"),
    ]

    print(f"  {'Method (Zero Calibration, Fixed 2.00 b/w)':42s} | {'Wt SQNR':>8s} | {'Emb Cos':>8s} | {'Sim r':>7s} | {'Para R@1':>8s} | {'Notes'}")
    print("  " + "-" * 102)
    print(f"  {'0. FP32 Uncompressed Baseline (32.00 b/w)':42s} | {'   inf  ':>8s} | {'1.00000':>8s} | {'1.0000':>7s} | {fp32_acc:7.1f}% | reference")

    for mkey, label, note in methods:
        sqnrs = []
        # Restore & quantize each of the 36 layers
        for name, mod in transformer.named_modules():
            if name in orig_weights:
                Wh, sq = quantize_weight_matrix_2bit(orig_weights[name], mkey, Q_cache, C256, V600, chi4_2, VE8, e8_alpha)
                sqnrs.append(sq)
                with torch.no_grad():
                    mod.weight.copy_(torch.from_numpy(Wh.astype(np.float32)))

        E_q = base_model.encode(all_sents, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float64)
        emb_cos = float(np.mean(np.sum(E_fp32 * E_q, axis=1)))
        sim_q = np.sum(E_q[p_i] * E_q[p_j], axis=1)
        pear_r = float(np.corrcoef(sim_fp32, sim_q)[0, 1])
        acc = eval_retrieval_top1(E_q[:n_tr], E_q[n_tr : n_tr + n_te], tr_cids, te_cids)
        print(f"  {label:42s} | {np.mean(sqnrs):6.2f}dB | {emb_cos:8.5f} | {pear_r:7.4f} | {acc:7.1f}% | {note}")

    print(f"\nPillar 3B completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
