#!/usr/bin/env python3
"""
PILLAR 2: Zero-Trig 60-Permutation Icosahedral Group (I = A5) 3D Matcher & Pose Estimator
=========================================================================================
In §4.12, Dodec-20 lost to Thomson-20 when used ONLY as a static point sampler for
rotation-invariant features (SH L=0..2), ignoring its 60-element exact symmetry group I in SO(3).

Here we ACTUALLY USE the dodecahedron's 60-element exact rotation group:
    sim_I(x, y) = max_{g in I}  cos(x, P_g y)
    g*          = argmax_{g in I} cos(x, P_g y)   --> recovers 3D orientation R_{g*} in SO(3)!

On Dodec-20, Icosa-12, and IcosaDodec-32 (20 dodec vertices + 12 face centers = zero pentagonal holes),
every one of the 60 rotations is an EXACT integer permutation P_g (1.2 KB LUT, ZERO trig, ZERO matrix mul).
On Thomson-20 / Thomson-32 (which only has 6 proper symmetries), rotating across 60 orientations requires
dense N x N spherical interpolation matrices T_g (20x-32x more FLOPs + interpolation blur).

PREREGISTERED TESTS (20 Independent Object Sets x 25 Objects x 100 Unseen SO(3) Rotations):
  1. Regime 1 (Ideal, kappa 4.5-8.5): 1-Shot Recall + 3D Pose Error (deg)
  2. Regime 2 (Physical Array: 2.0 deg pos err, +/-10% gain, 0.08 noise): 1-Shot Recall + Pose Error
  3. Regime 3 (Sharp Lobes kappa 10-16 + Physical Array): 1-Shot Recall + Pose Error
  4. Regime 4 (3D CHIRAL ENANTIOMERS — Left vs. Right Mirror-Image 3D Constellations, 20 sets x 25 pairs
               x 50 unseen SO(3) rotations = 25,000 probes, Physical Array):
               Static AngleBins & Real SH Power+Bispectrum are mathematically 50.0% BLIND to chirality!
  5. Equal-Sensor N=32 Showdown: IcosaDodec-32 (Exact 60-Perm & SH L=0..3) vs Thomson-32 (SH L=0..3 & 60-Rot RBF)
  6. Compiled C++ (-O3 -march=native) microsecond wall-clock latency benchmark!
"""

import math
import os
import statistics
import subprocess
import time

import numpy as np

from benchmark_3d_dodec_vs_thomson import (
    PHI,
    build_dodec_20,
    build_icosa_12,
    build_thomson_20,
    build_real_sh,
    feat_sh_batch,
    build_pure_angle_bins,
    feat_angle_bins_batch,
    rand_so3_batch,
    perturb_physical_array,
    generate_object_set,
    sample_objects_rotated,
    eval_1shot_recall_and_jitter,
    paired_stats,
)

HERE = os.path.dirname(os.path.abspath(__file__))


# =====================================================================
#  1. EXACT 60-ELEMENT ROTATION GROUP I (= A5) OF THE DODECAHEDRON
# =====================================================================
def axis_angle(axis, angle_rad):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    x, y, z = a
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = 1.0 - c
    return np.array([
        [t*x*x + c,   t*x*y - s*z, t*x*z + s*y],
        [t*x*y + s*z, t*y*y + c,   t*y*z - s*x],
        [t*x*z - s*y, t*y*z + s*x, t*z*z + c],
    ], dtype=np.float64)


def build_icosahedral_group_60():
    """Generates all 60 exact 3x3 proper rotation matrices of the regular dodecahedron (I = A5)."""
    r5 = axis_angle([0.0, 1.0, PHI], 2.0 * math.pi / 5.0)
    r3 = axis_angle([1.0, 1.0, 1.0], 2.0 * math.pi / 3.0)
    gens = [r5, r5.T, r3, r3.T]

    group = [np.eye(3, dtype=np.float64)]
    seen = {tuple(np.round(group[0].ravel(), 5))}
    queue = [group[0]]
    while queue:
        cur = queue.pop(0)
        for g in gens:
            nxt = cur @ g
            key = tuple(np.round(nxt.ravel(), 5))
            if key not in seen:
                seen.add(key)
                group.append(nxt)
                queue.append(nxt)
    G = np.stack(group, axis=0)
    assert G.shape == (60, 3, 3), f"Expected 60 rotations, got {G.shape}"
    # Verify det = +1 and orthogonality
    dets = np.linalg.det(G)
    assert np.allclose(dets, 1.0, atol=1e-9)
    return G


def build_vertex_permutations(V: np.ndarray, G: np.ndarray) -> np.ndarray:
    """
    For an I-symmetric layout V (N, 3), returns exact integer permutation table perm (60, N)
    such that V[perm[g, i]] == G[g] @ V[i], i.e., if a signal f(v) is rotated by G[g],
    its new readings at V are x_rot[j] = f(G[g]^T v_j) = x[perm_inv[g, j]].
    Specifically, perm[g, j] gives the source index i such that G[g] @ V[i] == V[j],
    so x_rot = x[perm[g]] corresponds to rotating the 3D object by G[g]!
    """
    N = V.shape[0]
    perm = np.empty((60, N), dtype=np.int64)
    max_err = 0.0
    for g in range(60):
        # Rotate vertices: V_rot[i] = G[g] @ V[i]
        V_rot = V @ G[g].T  # (N, 3)
        # For each target vertex j, find source i with V_rot[i] == V[j]
        dots = V @ V_rot.T  # (N, N): dots[j, i] = V[j] . (G[g] V[i])
        src = np.argmax(dots, axis=1)
        err = float(np.max(1.0 - dots[np.arange(N), src]))
        max_err = max(max_err, err)
        perm[g] = src
    assert max_err < 1e-10, f"Layout is not closed under I-60 (max_err={max_err})"
    return perm


def build_thomson_n(n: int, steps: int = 2500) -> np.ndarray:
    best_E = 1e18
    best_P = None
    for seed in (1, 7, 42):
        rng = np.random.default_rng(seed)
        P = rng.standard_normal((n, 3))
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        for st in range(steps):
            diff = P[:, None, :] - P[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1) + np.eye(n)
            inv_d3 = (1.0 / (dist2 * np.sqrt(dist2))) * (1.0 - np.eye(n))
            forces = np.sum(diff * inv_d3[:, :, None], axis=1)
            forces -= np.sum(forces * P, axis=1, keepdims=True) * P
            lr = 0.04 * (0.05 + 0.95 * (1.0 - st / steps))
            P = P + lr * forces
            P /= np.linalg.norm(P, axis=1, keepdims=True)
        diff = P[:, None, :] - P[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + np.eye(n))
        E = 0.5 * np.sum((1.0 / dist) * (1.0 - np.eye(n)))
        if E < best_E:
            best_E = E
            best_P = P.copy()
    return best_P


def build_rbf_rotation_matrices(V: np.ndarray, G: np.ndarray, kappa: float = 6.0, reg: float = 1e-3) -> np.ndarray:
    """
    STEELMAN control for non-symmetric Thomson-N:
    Builds 60 dense N x N spherical RBF interpolation matrices T[g] so that T[g] @ x
    approximates rotating signal x on V by G[g].
    """
    N = V.shape[0]
    K_vv = np.exp(kappa * (V @ V.T - 1.0)) + reg * np.eye(N)
    K_inv = np.linalg.inv(K_vv)
    T = np.empty((60, N, N), dtype=np.float64)
    for g in range(60):
        # We want f_rot(v_j) = f(G[g]^T v_j)
        V_back = V @ G[g]  # (N, 3): row j is G[g]^T v_j
        K_qv = np.exp(kappa * (V_back @ V.T - 1.0))
        T[g] = K_qv @ K_inv
    return T


# =====================================================================
#  2. EXACT 60-PERM & DENSE 60-ROT MATCHING + 3D POSE RECOVERY
# =====================================================================
def rotation_geodesic_deg(R_pred: np.ndarray, R_true: np.ndarray) -> np.ndarray:
    """Geodesic angle (degrees) between batches of 3x3 rotation matrices (..., 3, 3)."""
    # trace(R_pred^T R_true) = 1 + 2 cos(theta)
    tr = np.einsum("...ij,...ij->...", R_pred, R_true)
    cos_th = np.clip(0.5 * (tr - 1.0), -1.0, 1.0)
    return np.degrees(np.arccos(cos_th))


def eval_group_perm_matching(X_db: np.ndarray, X_q: np.ndarray, perm: np.ndarray, G: np.ndarray, r0: np.ndarray, rq: np.ndarray):
    """
    Exact zero-trig 60-permutation matching:
      X_db: (n_obj, N), X_q: (n_obj, n_rot, N), perm: (60, N)
    For each stored object i, pre-permute into 60 orientations (zero FLOPs, pure indexing):
      DB_rot[i, g, :] = X_db[i, perm[g, :]]  (normalized)
    Query q finds max_{i, g} <q, DB_rot[i, g]>.
    Returns (top1_acc_pct, median_pose_err_deg, mean_pose_err_deg).
    """
    n_obj, n_rot, N = X_q.shape
    # Center-and-normalize? Keep raw L2-norm to preserve zero-background lobe polarity!
    db_n = X_db / (np.linalg.norm(X_db, axis=1, keepdims=True) + 1e-8)
    # Apply exact 60 integer permutations: (n_obj, 60, N)
    db_perm = db_n[:, perm]  # fancy indexing: ZERO FLOPs!
    db_flat = db_perm.reshape(n_obj * 60, N)

    q_flat = X_q.reshape(n_obj * n_rot, N)
    q_n = q_flat / (np.linalg.norm(q_flat, axis=1, keepdims=True) + 1e-8)

    # All correlations: (n_obj*n_rot, n_obj*60)
    sims = q_n @ db_flat.T
    best_flat = np.argmax(sims, axis=1)
    pred_obj = best_flat // 60
    pred_g = best_flat % 60

    targets = np.repeat(np.arange(n_obj), n_rot)
    correct = (pred_obj == targets)
    acc = 100.0 * float(np.mean(correct))

    # 3D Pose error (on all probes where object is correctly identified, and overall)
    # True relative rotation from db orientation r0[i] to query orientation rq[i, r] is R_rel = rq @ r0^T
    # Wait: if X_db was sampled at r0[i] and X_q at rq[i, r], then rotating object by G[g] maps
    # centers r0[i] c -> G[g] r0[i] c, so predicted query rotation is G[pred_g] @ r0[target]!
    r0_rep = np.repeat(r0, n_rot, axis=0)            # (M, 3, 3)
    rq_flat = rq.reshape(n_obj * n_rot, 3, 3)        # (M, 3, 3)
    R_pred = np.einsum("mij,mjk->mik", G[pred_g], r0_rep)
    errs = rotation_geodesic_deg(R_pred, rq_flat)
    med_err = float(np.median(errs[correct])) if np.any(correct) else 180.0
    mean_err = float(np.mean(errs[correct])) if np.any(correct) else 180.0
    return acc, med_err, mean_err


def eval_group_dense_matching(X_db: np.ndarray, X_q: np.ndarray, T: np.ndarray, G: np.ndarray, r0: np.ndarray, rq: np.ndarray):
    """
    Dense 60-rotation RBF-interpolated matching for non-symmetric layouts (Thomson-20 / Thomson-32):
      DB_rot[i, g, :] = T[g] @ X_db[i]  (dense N x N matmul per rotation!)
    """
    n_obj, n_rot, N = X_q.shape
    # (n_obj, 60, N)
    db_rot = np.einsum("gjk,ik->igj", T, X_db)
    db_rot /= (np.linalg.norm(db_rot, axis=2, keepdims=True) + 1e-8)
    db_flat = db_rot.reshape(n_obj * 60, N)

    q_flat = X_q.reshape(n_obj * n_rot, N)
    q_n = q_flat / (np.linalg.norm(q_flat, axis=1, keepdims=True) + 1e-8)

    sims = q_n @ db_flat.T
    best_flat = np.argmax(sims, axis=1)
    pred_obj = best_flat // 60
    pred_g = best_flat % 60

    targets = np.repeat(np.arange(n_obj), n_rot)
    correct = (pred_obj == targets)
    acc = 100.0 * float(np.mean(correct))

    r0_rep = np.repeat(r0, n_rot, axis=0)
    rq_flat = rq.reshape(n_obj * n_rot, 3, 3)
    R_pred = np.einsum("mij,mjk->mik", G[pred_g], r0_rep)
    errs = rotation_geodesic_deg(R_pred, rq_flat)
    med_err = float(np.median(errs[correct])) if np.any(correct) else 180.0
    mean_err = float(np.mean(errs[correct])) if np.any(correct) else 180.0
    return acc, med_err, mean_err


# =====================================================================
#  3. CHIRAL ENANTIOMER DISCRIMINATION (LEFT vs RIGHT MIRROR IMAGES!)
# =====================================================================
def generate_chiral_pairs(rng: np.random.Generator, n_pairs: int, kappa_lo: float, kappa_hi: float):
    """
    Generates n_pairs truly chiral 3D constellations (4 asymmetric lobes forming a non-planar
    handed tetrahedron with distinct amplitudes/kappas) + their exact mirror reflection (-centers).
    """
    pairs = []
    for _ in range(n_pairs):
        while True:
            c = rng.standard_normal((4, 3))
            c /= np.linalg.norm(c, axis=1, keepdims=True)
            # Ensure strong non-coplanarity (high chiral volume |det([c1-c0, c2-c0, c3-c0])|)
            vol = abs(float(np.linalg.det(c[1:] - c[0])))
            if vol > 0.65:
                break
        amps = np.array([1.4, 1.0, -0.9, 0.7], dtype=np.float64)
        kappas = rng.uniform(kappa_lo, kappa_hi, size=4)
        # Left-handed (original) and Right-handed (spatial inversion -c, det=-1!)
        pairs.append(((c, amps, kappas), (-c, amps, kappas)))
    return pairs


def run_chiral_benchmark(G, layouts_20, perms_20, T_thom20, sh2_thom20, bins_dodec20):
    print("\n======================================================================================================")
    print("  REGIME 4: 3D CHIRAL ENANTIOMER DISCRIMINATION (LEFT vs. RIGHT MIRROR-IMAGE CONSTELLATIONS)")
    print("  20 Sets x 25 Chiral Pairs x 50 Unseen SO(3) Rotations = 25,000 Probes (Physical Array Errors)")
    print("======================================================================================================")
    N_SETS, N_PAIRS, N_ROT = 20, 25, 50
    scores = {
        "Dodec-20 (60-Perm Exact I)": [],
        "Thomson-20 (60-Rot RBF Interp)": [],
        "Icosa-12 (60-Perm Exact I)": [],
        "Thomson-20 (SH L=0..2 Pinv)": [],
        "Dodec-20 (AngleBins-Pure)": [],
    }
    Y2_t, W2p_t, sl2_t = sh2_thom20

    for s_idx in range(N_SETS):
        rng_obj = np.random.default_rng(70000 + s_idx)
        pairs = generate_chiral_pairs(rng_obj, N_PAIRS, 5.5, 9.5)
        # Flatten into 2*N_PAIRS objects: [L_0, R_0, L_1, R_1, ...]
        flat_objs = [obj for pair in pairs for obj in pair]
        r0 = rand_so3_batch(rng_obj, 2 * N_PAIRS)
        rq = rand_so3_batch(rng_obj, 2 * N_PAIRS * N_ROT).reshape(2 * N_PAIRS, N_ROT, 3, 3)

        # Sample all layouts with Physical Array imperfections (2 deg, +/-10% gain, 0.08 noise)
        sampled = {}
        for lname, V_nom in layouts_20.items():
            rng_hw = np.random.default_rng(80000 + s_idx * 31 + abs(hash(lname)) % 1000)
            V_act, gains = perturb_physical_array(V_nom, rng_hw, pos_deg=2.0, gain_spread=0.10)
            X_db = sample_objects_rotated(V_act, gains, flat_objs, r0, 0.08, rng_hw)
            X_q = sample_objects_rotated(V_act, gains, flat_objs, rq, 0.08, rng_hw)
            sampled[lname] = (X_db, X_q)

        # Binary discrimination within each pair (given query from L_p or R_p, decide L_p vs R_p!)
        def pair_acc_perm(X_db, X_q, perm):
            hits = 0
            total = 2 * N_PAIRS * N_ROT
            for p in range(N_PAIRS):
                db2 = X_db[2*p : 2*p+2]
                db2_n = db2 / (np.linalg.norm(db2, axis=1, keepdims=True) + 1e-8)
                db2_p = db2_n[:, perm].reshape(120, -1)  # 0..59 = L, 60..119 = R
                q2 = X_q[2*p : 2*p+2].reshape(2 * N_ROT, -1)
                q2_n = q2 / (np.linalg.norm(q2, axis=1, keepdims=True) + 1e-8)
                best = np.argmax(q2_n @ db2_p.T, axis=1) // 60
                tgt = np.repeat([0, 1], N_ROT)
                hits += int(np.sum(best == tgt))
            return 100.0 * hits / total

        def pair_acc_dense(X_db, X_q, T):
            hits = 0
            total = 2 * N_PAIRS * N_ROT
            for p in range(N_PAIRS):
                db2 = X_db[2*p : 2*p+2]
                db2_r = np.einsum("gjk,ik->igj", T, db2)
                db2_r /= (np.linalg.norm(db2_r, axis=2, keepdims=True) + 1e-8)
                db2_f = db2_r.reshape(120, -1)
                q2 = X_q[2*p : 2*p+2].reshape(2 * N_ROT, -1)
                q2_n = q2 / (np.linalg.norm(q2, axis=1, keepdims=True) + 1e-8)
                best = np.argmax(q2_n @ db2_f.T, axis=1) // 60
                tgt = np.repeat([0, 1], N_ROT)
                hits += int(np.sum(best == tgt))
            return 100.0 * hits / total

        def pair_acc_feat(F_db, F_q):
            mu = F_db.mean(axis=0, keepdims=True)
            sd = F_db.std(axis=0, keepdims=True) + 1e-6
            F_db = (F_db - mu) / sd
            F_db /= (np.linalg.norm(F_db, axis=1, keepdims=True) + 1e-8)
            hits = 0
            total = 2 * N_PAIRS * N_ROT
            for p in range(N_PAIRS):
                db2 = F_db[2*p : 2*p+2]
                q2 = (F_q[2*p : 2*p+2].reshape(2 * N_ROT, -1) - mu) / sd
                q2 /= (np.linalg.norm(q2, axis=1, keepdims=True) + 1e-8)
                best = np.argmax(q2 @ db2.T, axis=1)
                tgt = np.repeat([0, 1], N_ROT)
                hits += int(np.sum(best == tgt))
            return 100.0 * hits / total

        scores["Dodec-20 (60-Perm Exact I)"].append(pair_acc_perm(*sampled["Dodec-20"], perms_20["Dodec-20"]))
        scores["Thomson-20 (60-Rot RBF Interp)"].append(pair_acc_dense(*sampled["Thomson-20"], T_thom20))
        scores["Icosa-12 (60-Perm Exact I)"].append(pair_acc_perm(*sampled["Icosa-12"], perms_20["Icosa-12"]))

        Xdb_t, Xq_t = sampled["Thomson-20"]
        Fdb_sh = feat_sh_batch(Xdb_t, Y2_t, W2p_t, sl2_t, l_max=2)
        Fq_sh = feat_sh_batch(Xq_t.reshape(-1, 20), Y2_t, W2p_t, sl2_t, l_max=2).reshape(2 * N_PAIRS, N_ROT, -1)
        scores["Thomson-20 (SH L=0..2 Pinv)"].append(pair_acc_feat(Fdb_sh, Fq_sh))

        Xdb_d, Xq_d = sampled["Dodec-20"]
        Fdb_ab = feat_angle_bins_batch(Xdb_d, bins_dodec20)
        Fq_ab = feat_angle_bins_batch(Xq_d.reshape(-1, 20), bins_dodec20).reshape(2 * N_PAIRS, N_ROT, -1)
        scores["Dodec-20 (AngleBins-Pure)"].append(pair_acc_feat(Fdb_ab, Fq_ab))

    print(f"  {'Method (Binary L vs R Enantiomer, Chance = 50.0%)':42s} | {'Mean ± Std':>14s} | {'Min..Max':>13s}")
    print("  " + "-" * 78)
    for k, vals in scores.items():
        print(f"  {k:42s} | {statistics.mean(vals):6.2f} ± {statistics.stdev(vals):4.2f}% | {min(vals):5.1f}..{max(vals):5.1f}%")
    dm, ds, tv, w = paired_stats(scores["Dodec-20 (60-Perm Exact I)"], scores["Thomson-20 (60-Rot RBF Interp)"])
    print(f"  Paired Dodec-20 (60-Perm) minus Thomson-20 (60-Rot RBF): {dm:+.2f} ± {ds:.2f}% (t={tv:+.2f}, wins={w}/20)")


# =====================================================================
#  4. COMPILED C++ (-O3 -march=native) MICROSECOND LATENCY BENCHMARK
# =====================================================================
def run_cpp_speed_benchmark(perm20: np.ndarray, perm32: np.ndarray, T20: np.ndarray, T32: np.ndarray):
    print("\n======================================================================================================")
    print("  COMPILED C++ (-O3 -march=native) WALL-CLOCK SPEED: ZERO-TRIG 60-PERM vs DENSE 60-ROT INTERPOLATION")
    print("======================================================================================================")
    cpp_path = os.path.join(HERE, "_bench_i60_speed.cpp")
    bin_path = os.path.join(HERE, "_bench_i60_speed")
    p20_flat = ", ".join(str(int(x)) for x in perm20.ravel())
    p32_flat = ", ".join(str(int(x)) for x in perm32.ravel())
    code = f"""
#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <random>
#include <cstdint>

static const uint8_t PERM20[60][20] = {{ {p20_flat} }};
static const uint8_t PERM32[60][32] = {{ {p32_flat} }};

int main() {{
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int N_OBJ = 25;
    const int N_Q = 10000;

    // --- N = 20 ---
    std::vector<float> db20(N_OBJ * 20), q20(N_Q * 20), T20(60 * 20 * 20);
    for (auto& v : db20) v = nd(rng);
    for (auto& v : q20) v = nd(rng);
    for (auto& v : T20) v = nd(rng) * 0.1f;

    // Benchmark 1a: Dodec-20 ON-THE-FLY 60-perm correlation (ZERO pre-expanded DB, 1.2 KB LUT!)
    auto t0 = std::chrono::high_resolution_clock::now();
    volatile int sink = 0;
    for (int qi = 0; qi < N_Q; qi++) {{
        const float* q = &q20[qi * 20];
        // Pre-permute query 60 times (just 1,200 float copies, ZERO FLOPs!)
        float qp[60][20];
        for (int g = 0; g < 60; g++)
            for (int k = 0; k < 20; k++) qp[g][k] = q[PERM20[g][k]];
        float best = -1e9f; int best_id = 0;
        for (int o = 0; o < N_OBJ; o++) {{
            const float* d = &db20[o * 20];
            for (int g = 0; g < 60; g++) {{
                float s = 0.0f;
                for (int k = 0; k < 20; k++) s += qp[g][k] * d[k];
                if (s > best) {{ best = s; best_id = o * 60 + g; }}
            }}
        }}
        sink += best_id;
    }}
    double us_d20 = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / N_Q;

    // Benchmark 1b: Thomson-20 ON-THE-FLY dense 60-rot RBF matmul + correlation (requires 96 KB T20!)
    t0 = std::chrono::high_resolution_clock::now();
    for (int qi = 0; qi < N_Q; qi++) {{
        const float* q = &q20[qi * 20];
        float qr[60][20];
        for (int g = 0; g < 60; g++) {{
            const float* Tg = &T20[g * 400];
            for (int j = 0; j < 20; j++) {{
                float s = 0.0f;
                const float* row = Tg + j * 20;
                for (int k = 0; k < 20; k++) s += row[k] * q[k];
                qr[g][j] = s;
            }}
        }}
        float best = -1e9f; int best_id = 0;
        for (int o = 0; o < N_OBJ; o++) {{
            const float* d = &db20[o * 20];
            for (int g = 0; g < 60; g++) {{
                float s = 0.0f;
                for (int k = 0; k < 20; k++) s += qr[g][k] * d[k];
                if (s > best) {{ best = s; best_id = o * 60 + g; }}
            }}
        }}
        sink += best_id;
    }}
    double us_t20 = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / N_Q;

    // Benchmark 1c: Single-Pair Alignment (1 query vs 1 template, e.g., 3D odometry / pose lock!)
    t0 = std::chrono::high_resolution_clock::now();
    for (int qi = 0; qi < N_Q * 10; qi++) {{
        const float* q = &q20[(qi % N_Q) * 20];
        const float* d = &db20[0];
        float best = -1e9f; int best_g = 0;
        for (int g = 0; g < 60; g++) {{
            float s = 0.0f;
            for (int k = 0; k < 20; k++) s += q[PERM20[g][k]] * d[k];
            if (s > best) {{ best = s; best_g = g; }}
        }}
        sink += best_g;
    }}
    double us_d20_1v1 = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / (N_Q * 10);

    t0 = std::chrono::high_resolution_clock::now();
    for (int qi = 0; qi < N_Q * 10; qi++) {{
        const float* q = &q20[(qi % N_Q) * 20];
        const float* d = &db20[0];
        float best = -1e9f; int best_g = 0;
        for (int g = 0; g < 60; g++) {{
            const float* Tg = &T20[g * 400];
            float s = 0.0f;
            for (int j = 0; j < 20; j++) {{
                float rj = 0.0f;
                const float* row = Tg + j * 20;
                for (int k = 0; k < 20; k++) rj += row[k] * q[k];
                s += rj * d[j];
            }}
            if (s > best) {{ best = s; best_g = g; }}
        }}
        sink += best_g;
    }}
    double us_t20_1v1 = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / (N_Q * 10);

    // --- N = 32 ---
    std::vector<float> db32(N_OBJ * 32), q32(N_Q * 32), T32(60 * 32 * 32);
    for (auto& v : db32) v = nd(rng);
    for (auto& v : q32) v = nd(rng);
    for (auto& v : T32) v = nd(rng) * 0.1f;

    t0 = std::chrono::high_resolution_clock::now();
    for (int qi = 0; qi < N_Q * 5; qi++) {{
        const float* q = &q32[(qi % N_Q) * 32];
        const float* d = &db32[0];
        float best = -1e9f; int best_g = 0;
        for (int g = 0; g < 60; g++) {{
            float s = 0.0f;
            for (int k = 0; k < 32; k++) s += q[PERM32[g][k]] * d[k];
            if (s > best) {{ best = s; best_g = g; }}
        }}
        sink += best_g;
    }}
    double us_d32_1v1 = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / (N_Q * 5);

    t0 = std::chrono::high_resolution_clock::now();
    for (int qi = 0; qi < N_Q * 5; qi++) {{
        const float* q = &q32[(qi % N_Q) * 32];
        const float* d = &db32[0];
        float best = -1e9f; int best_g = 0;
        for (int g = 0; g < 60; g++) {{
            const float* Tg = &T32[g * 1024];
            float s = 0.0f;
            for (int j = 0; j < 32; j++) {{
                float rj = 0.0f;
                const float* row = Tg + j * 32;
                for (int k = 0; k < 32; k++) rj += row[k] * q[k];
                s += rj * d[j];
            }}
            if (s > best) {{ best = s; best_g = g; }}
        }}
        sink += best_g;
    }}
    double us_t32_1v1 = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / (N_Q * 5);

    std::cout << "  N=20 (1v1 60-Pose Align) : Dodec-20 Perm = " << us_d20_1v1 << " us (1.2 KB LUT) | Thomson-20 Dense = " << us_t20_1v1 << " us (96 KB) | Speedup = " << (us_t20_1v1/us_d20_1v1) << "x\\n";
    std::cout << "  N=20 (25-Obj Query)      : Dodec-20 Perm = " << us_d20     << " us (1.2 KB LUT) | Thomson-20 Dense = " << us_t20     << " us (96 KB) | Speedup = " << (us_t20/us_d20)         << "x\\n";
    std::cout << "  N=32 (1v1 60-Pose Align) : IcosaDodec-32 = " << us_d32_1v1 << " us (1.9 KB LUT) | Thomson-32 Dense = " << us_t32_1v1 << " us (246 KB)| Speedup = " << (us_t32_1v1/us_d32_1v1) << "x\\n";
    if (sink == -123456789) std::cout << sink;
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
    print("  PILLAR 2: ZERO-TRIG 60-PERMUTATION I-EQUIVARIANT 3D MATCHER & POSE ESTIMATOR")
    print("  20 Independent Object Sets x 25 Objects x 100 Unseen SO(3) Rotations = 50,000 Probes / Cell")
    print("======================================================================================================")
    t_all = time.perf_counter()

    G = build_icosahedral_group_60()
    V_d20 = build_dodec_20()
    V_i12 = build_icosa_12()
    V_t20 = build_thomson_20(steps=2500)
    V_id32 = np.vstack([V_d20, V_i12])         # Exact 32-vertex I-symmetric compound (zero pentagonal holes!)
    V_t32 = build_thomson_n(32, steps=2500)

    perm_d20 = build_vertex_permutations(V_d20, G)
    perm_i12 = build_vertex_permutations(V_i12, G)
    perm_id32 = build_vertex_permutations(V_id32, G)
    T_t20 = build_rbf_rotation_matrices(V_t20, G, kappa=6.0)
    T_t32 = build_rbf_rotation_matrices(V_t32, G, kappa=8.0)

    # Check theoretical covering radius of the 60-element group I in SO(3)
    rng_cov = np.random.default_rng(99)
    rand_R = rand_so3_batch(rng_cov, 5000)
    # Min geodesic angle from random R in SO(3) to nearest element of I
    min_angs = []
    for r in rand_R:
        ang = rotation_geodesic_deg(G, r[None, :, :])
        min_angs.append(float(ang.min()))
    print(f"  Verified exact group |I|=60 on Dodec-20, Icosa-12, IcosaDodec-32 (max vertex closure err < 1e-10).")
    print(f"  Theoretical 60-element I-group SO(3) quantization error: median={np.median(min_angs):.2f} deg, max={np.max(min_angs):.2f} deg\n")

    # Precompute SH operators for Thomson-20 (L=0..2, L=0..3) and N=32 (L=0..3, L=0..4)
    Y2_t20, sl2_t20 = build_real_sh(V_t20, l_max=2)
    W2p_t20 = np.linalg.pinv(Y2_t20)
    Y3_t20, sl3_t20 = build_real_sh(V_t20, l_max=3)
    W3p_t20 = np.linalg.pinv(Y3_t20)

    Y3_id32, sl3_id32 = build_real_sh(V_id32, l_max=3)
    W3p_id32 = np.linalg.pinv(Y3_id32)
    Y3_t32, sl3_t32 = build_real_sh(V_t32, l_max=3)
    W3p_t32 = np.linalg.pinv(Y3_t32)

    bins_d20 = build_pure_angle_bins(V_d20)

    N_SETS, N_OBJ, N_ROT = 20, 25, 100
    regimes = [
        ("REGIME 1: IDEAL SENSORS (kappa 4.5-8.5, zero hardware error)",          4.5,  8.5, 0.0, 0.0,  0.0),
        ("REGIME 2: PHYSICAL ARRAY (2.0 deg pos err, +/-10% gain, 0.08 noise)",   4.5,  8.5, 2.0, 0.10, 0.08),
        ("REGIME 3: SHARP LOBES + PHYSICAL ARRAY (kappa 10-16 + same hw errors)", 10.0, 16.0, 2.0, 0.10, 0.08),
    ]

    all_layouts = {
        "Dodec-20": V_d20, "Thomson-20": V_t20, "Icosa-12": V_i12,
        "IcosaDodec-32": V_id32, "Thomson-32": V_t32,
    }

    for reg_name, klo, khi, pos_deg, gain_sp, n_std in regimes:
        print("======================================================================================================")
        print(f"  {reg_name}")
        print("======================================================================================================")
        acc_m = {
            "Dodec-20: Exact 60-Perm (LUT)": [],
            "Thomson-20: 60-Rot RBF (Dense)": [],
            "Thomson-20: SH L=0..2 (No Pose)": [],
            "Thomson-20: SH L=0..3 (No Pose)": [],
            "Icosa-12: Exact 60-Perm (LUT)": [],
            "IcosaDodec-32: Exact 60-Perm": [],
            "Thomson-32: 60-Rot RBF (Dense)": [],
            "IcosaDodec-32: SH L=0..3": [],
            "Thomson-32: SH L=0..3": [],
        }
        pose_m = {k: [] for k in acc_m}

        for s_idx in range(N_SETS):
            rng_obj = np.random.default_rng(10000 + s_idx)
            objs = generate_object_set(rng_obj, N_OBJ, klo, khi)
            r0 = rand_so3_batch(rng_obj, N_OBJ)
            rq = rand_so3_batch(rng_obj, N_OBJ * N_ROT).reshape(N_OBJ, N_ROT, 3, 3)

            sampled = {}
            for lname, V_nom in all_layouts.items():
                rng_hw = np.random.default_rng(50000 + s_idx * 31 + abs(hash(lname)) % 1000)
                if pos_deg > 0 or gain_sp > 0:
                    V_act, gains = perturb_physical_array(V_nom, rng_hw, pos_deg=pos_deg, gain_spread=gain_sp)
                else:
                    V_act, gains = V_nom, np.ones(V_nom.shape[0], dtype=np.float64)
                X_db = sample_objects_rotated(V_act, gains, objs, r0, n_std, rng_hw)
                X_q = sample_objects_rotated(V_act, gains, objs, rq, n_std, rng_hw)
                sampled[lname] = (X_db, X_q)

            # N = 20 & N = 12
            a, med_p, _ = eval_group_perm_matching(*sampled["Dodec-20"], perm_d20, G, r0, rq)
            acc_m["Dodec-20: Exact 60-Perm (LUT)"].append(a); pose_m["Dodec-20: Exact 60-Perm (LUT)"].append(med_p)

            a, med_p, _ = eval_group_dense_matching(*sampled["Thomson-20"], T_t20, G, r0, rq)
            acc_m["Thomson-20: 60-Rot RBF (Dense)"].append(a); pose_m["Thomson-20: 60-Rot RBF (Dense)"].append(med_p)

            Xdb_t20, Xq_t20 = sampled["Thomson-20"]
            f_db = feat_sh_batch(Xdb_t20, Y2_t20, W2p_t20, sl2_t20, l_max=2)
            f_q = feat_sh_batch(Xq_t20.reshape(-1, 20), Y2_t20, W2p_t20, sl2_t20, l_max=2).reshape(N_OBJ, N_ROT, -1)
            a, _ = eval_1shot_recall_and_jitter(f_db, f_q)
            acc_m["Thomson-20: SH L=0..2 (No Pose)"].append(a)

            f_db = feat_sh_batch(Xdb_t20, Y3_t20, W3p_t20, sl3_t20, l_max=3)
            f_q = feat_sh_batch(Xq_t20.reshape(-1, 20), Y3_t20, W3p_t20, sl3_t20, l_max=3).reshape(N_OBJ, N_ROT, -1)
            a, _ = eval_1shot_recall_and_jitter(f_db, f_q)
            acc_m["Thomson-20: SH L=0..3 (No Pose)"].append(a)

            a, med_p, _ = eval_group_perm_matching(*sampled["Icosa-12"], perm_i12, G, r0, rq)
            acc_m["Icosa-12: Exact 60-Perm (LUT)"].append(a); pose_m["Icosa-12: Exact 60-Perm (LUT)"].append(med_p)

            # N = 32
            a, med_p, _ = eval_group_perm_matching(*sampled["IcosaDodec-32"], perm_id32, G, r0, rq)
            acc_m["IcosaDodec-32: Exact 60-Perm"].append(a); pose_m["IcosaDodec-32: Exact 60-Perm"].append(med_p)

            a, med_p, _ = eval_group_dense_matching(*sampled["Thomson-32"], T_t32, G, r0, rq)
            acc_m["Thomson-32: 60-Rot RBF (Dense)"].append(a); pose_m["Thomson-32: 60-Rot RBF (Dense)"].append(med_p)

            Xdb_id32, Xq_id32 = sampled["IcosaDodec-32"]
            f_db = feat_sh_batch(Xdb_id32, Y3_id32, W3p_id32, sl3_id32, l_max=3)
            f_q = feat_sh_batch(Xq_id32.reshape(-1, 32), Y3_id32, W3p_id32, sl3_id32, l_max=3).reshape(N_OBJ, N_ROT, -1)
            a, _ = eval_1shot_recall_and_jitter(f_db, f_q)
            acc_m["IcosaDodec-32: SH L=0..3"].append(a)

            Xdb_t32, Xq_t32 = sampled["Thomson-32"]
            f_db = feat_sh_batch(Xdb_t32, Y3_t32, W3p_t32, sl3_t32, l_max=3)
            f_q = feat_sh_batch(Xq_t32.reshape(-1, 32), Y3_t32, W3p_t32, sl3_t32, l_max=3).reshape(N_OBJ, N_ROT, -1)
            a, _ = eval_1shot_recall_and_jitter(f_db, f_q)
            acc_m["Thomson-32: SH L=0..3"].append(a)

        print(f"  {'Method':34s} | {'1-Shot R@1':>13s} | {'Med Pose Err':>12s}")
        print("  " + "-" * 66)
        for k, vals in acc_m.items():
            p_str = f"{statistics.mean(pose_m[k]):6.2f} deg" if pose_m[k] else "    N/A   "
            print(f"  {k:34s} | {statistics.mean(vals):5.1f} ± {statistics.stdev(vals):4.1f}% | {p_str:>12s}")

        # Key paired comparisons
        for a_k, b_k in [
            ("Dodec-20: Exact 60-Perm (LUT)", "Thomson-20: SH L=0..2 (No Pose)"),
            ("Dodec-20: Exact 60-Perm (LUT)", "Thomson-20: 60-Rot RBF (Dense)"),
            ("IcosaDodec-32: Exact 60-Perm",  "Thomson-32: SH L=0..3"),
            ("IcosaDodec-32: Exact 60-Perm",  "Thomson-32: 60-Rot RBF (Dense)"),
        ]:
            dm, ds, tv, w = paired_stats(acc_m[a_k], acc_m[b_k])
            print(f"    Paired ({a_k} - {b_k}): {dm:+6.2f}±{ds:4.2f}% (t={tv:+6.2f}, {w:2d}/20)")

    # Regime 4: 3D Chirality
    run_chiral_benchmark(
        G,
        {"Dodec-20": V_d20, "Thomson-20": V_t20, "Icosa-12": V_i12},
        {"Dodec-20": perm_d20, "Icosa-12": perm_i12},
        T_t20,
        (Y2_t20, W2p_t20, sl2_t20),
        bins_d20,
    )

    # Compiled C++ wall-clock latency
    run_cpp_speed_benchmark(perm_d20, perm_id32, T_t20, T_t32)

    print(f"\nPillar 2 completed in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
