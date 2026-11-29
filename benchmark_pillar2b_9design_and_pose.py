#!/usr/bin/env python3
"""
Pillar 2B: Exact Sobolev/McLaren 9-Design (IcosaDodec-32 = 20 Dodec + 12 Face Centers)
vs. Thomson-32 + 2-Stage Coarse-to-Fine I-60 Pose & Chirality Alignment
=====================================================================================
Tests two sharp hypotheses discovered from Pillar 2A:
  1. Plugging the dodecahedron's 12 pentagonal holes with its 12 dual icosahedron vertices
     and weighting them (w_20 = 27/840, w_12 = 25/840) yields an EXACT SPHERICAL 9-DESIGN
     (zero quadrature error through l=9 -> exact orthonormality through L=4 = 25 harmonics!)
     while remaining 100% closed under the 60 exact integer permutations I = A5.
     Does IcosaDodec-32 beat Coulomb-optimal Thomson-32 across 20 object sets on SH L=0..3 & L=0..4?
  2. Does 2-stage Coarse-to-Fine Alignment (Stage 1: 1.08 us zero-trig I-60 permutation lock
     -> Stage 2: 3 iterations of continuous SO(3) Gauss-Newton refinement in SH L=0..4) achieve
     high-accuracy 3D chiral enantiomer discrimination (~90%+) AND sub-5-deg 3D pose recovery?
"""

import math
import statistics
import time

import numpy as np

from benchmark_3d_dodec_vs_thomson import (
    build_dodec_20,
    build_icosa_12,
    build_real_sh,
    feat_sh_batch,
    rand_so3_batch,
    perturb_physical_array,
    generate_object_set,
    sample_objects_rotated,
    eval_1shot_recall_and_jitter,
    paired_stats,
)
from benchmark_pillar2_i60_matching import (
    build_icosahedral_group_60,
    build_vertex_permutations,
    build_thomson_n,
    rotation_geodesic_deg,
    generate_chiral_pairs,
)


def verify_design_degree(V: np.ndarray, weights: np.ndarray, max_l: int = 10):
    Y, slices = build_real_sh(V, l_max=max_l)
    errs = {}
    for l, s, e in slices:
        if l == 0:
            continue
        # Weighted integral of Y_l^m over S^2 (exact = 0)
        integ = weights @ Y[:, s:e]
        errs[l] = float(np.max(np.abs(integ)))
    return errs


def feat_sh4_batch(X: np.ndarray, Y: np.ndarray, W_proj: np.ndarray, slices, weights: np.ndarray) -> np.ndarray:
    """Identical SO(3)-invariant SH L=0..4 descriptor (power spectrum + weighted S^2 bispectrum, 25D)."""
    C = X @ W_proj.T  # (M, 25)
    cols = []
    band_fields = []
    for l, s, e in slices:
        cl = C[:, s:e]
        pl = np.sum(cl * cl, axis=1)
        cols.append(pl)
        cols.append(np.sqrt(pl + 1e-12))
        band_fields.append(cl @ Y[:, s:e].T)  # (M, N)
    triples = [
        (0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 3), (0, 4, 4),
        (1, 1, 2), (1, 2, 3), (1, 3, 4),
        (2, 2, 2), (2, 2, 4), (2, 3, 3), (2, 4, 4),
        (3, 3, 4), (4, 4, 4),
    ]
    for a, b, d in triples:
        cols.append((band_fields[a] * band_fields[b] * band_fields[d]) @ weights)
    cols.append(X.std(axis=1))
    return np.stack(cols, axis=1)


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rodrigues matrix exponential from so(3) axis-angle vector w (3,)."""
    th = float(np.linalg.norm(w))
    if th < 1e-10:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)


def refine_pose_rbf(x_db: np.ndarray, x_q: np.ndarray, V: np.ndarray, R_init: np.ndarray,
                    K_inv: np.ndarray, kappa: float = 8.0, steps: int = 4):
    """
    Fast continuous SO(3) Gauss-Newton refinement starting from the 1.08 us I-60 coarse lock R_init!
    Evaluates the RBF interpolant of x_db rotated by R at V, maximizing correlation with x_q.
    """
    alpha = K_inv @ x_db  # (N,) RBF weights of stored template
    q_norm = np.linalg.norm(x_q) + 1e-8
    qn = x_q / q_norm
    R = R_init.copy()

    # Finite-difference / analytic tangent gradient on so(3)
    eps = 0.03
    dirs = [so3_exp(np.array([eps, 0, 0])), so3_exp(np.array([0, eps, 0])), so3_exp(np.array([0, 0, eps]))]

    def eval_pred(Rm):
        # f_rot(v_j) = sum_i alpha_i exp(kappa * ((R^T v_j).v_i - 1))
        Vb = V @ Rm  # (N, 3) = R^T v_j
        pred = np.exp(kappa * (Vb @ V.T - 1.0)) @ alpha
        return pred / (np.linalg.norm(pred) + 1e-8)

    for _ in range(steps):
        f0 = eval_pred(R)
        r = qn - f0
        J = np.empty((V.shape[0], 3), dtype=np.float64)
        for d in range(3):
            fd = eval_pred(dirs[d] @ R)
            J[:, d] = (fd - f0) / eps
        # Damped Gauss-Newton step on so(3)
        H = J.T @ J + 0.05 * np.eye(3)
        dw = np.linalg.solve(H, J.T @ r)
        # Clamp max single step to 25 deg
        nrm = float(np.linalg.norm(dw))
        if nrm > 0.45:
            dw *= (0.45 / nrm)
        R_new = so3_exp(dw) @ R
        if float(np.dot(eval_pred(R_new), qn)) > float(np.dot(f0, qn)):
            R = R_new
        else:
            break
    final_sim = float(np.dot(eval_pred(R), qn))
    return R, final_sim


def main():
    print("======================================================================================================")
    print("  PILLAR 2B: SOBOLEV/McLAREN 9-DESIGN (ICOSADODEC-32) vs THOMSON-32 + 2-STAGE I-60 POSE & CHIRALITY")
    print("======================================================================================================")
    G = build_icosahedral_group_60()
    V_d20 = build_dodec_20()
    V_i12 = build_icosa_12()
    V_id32 = np.vstack([V_d20, V_i12])  # 20 dodec + 12 icosa
    V_t32 = build_thomson_n(32, steps=3000)

    # Exact McLaren/Sobolev 9-design weights: 27/840 on the 20 dodec vertices, 25/840 on the 12 icosa vertices!
    w_id32 = np.array([27.0 / 840.0] * 20 + [25.0 / 840.0] * 12, dtype=np.float64)
    w_unif = np.full(32, 1.0 / 32.0, dtype=np.float64)

    print("\n--- Exact Spherical Design Degree Verification (Max Integral Error of Y_l^m, l=1..10) ---")
    for name, V, w in [
        ("IcosaDodec-32 (Sobolev 9-design w)", V_id32, w_id32),
        ("IcosaDodec-32 (Uniform weights)",    V_id32, w_unif),
        ("Thomson-32 (Uniform weights)",       V_t32,  w_unif),
    ]:
        errs = verify_design_degree(V, w, max_l=10)
        Gdot = V @ V.T; np.fill_diagonal(Gdot, -2.0)
        min_ang = math.degrees(math.acos(min(1.0, float(Gdot.max()))))
        s = " ".join(f"l{l}:{errs[l]:.1e}" for l in [2, 4, 5, 6, 8, 9, 10])
        print(f"  {name:35s} | min={min_ang:5.2f} deg | {s}")

    # Verify exact L=0..4 orthonormality (4*pi * Y^T diag(w) Y == I_25!)
    Y4_id, sl4_id = build_real_sh(V_id32, l_max=4)
    gram_id = 4.0 * math.pi * (Y4_id.T * w_id32[None, :]) @ Y4_id
    ortho_err_id = float(np.max(np.abs(gram_id - np.eye(25))))

    Y4_t, sl4_t = build_real_sh(V_t32, l_max=4)
    gram_t = 4.0 * math.pi * (Y4_t.T * w_unif[None, :]) @ Y4_t
    ortho_err_t = float(np.max(np.abs(gram_t - np.eye(25))))
    print(f"  Exact L=0..4 Gram Orthonormality Error |4pi Y^T W Y - I_25|: IcosaDodec-32 = {ortho_err_id:.2e} | Thomson-32 = {ortho_err_t:.2e}\n")

    # Precompute quadrature & pinv operators for L=0..3 and L=0..4
    Y3_id, sl3_id = build_real_sh(V_id32, l_max=3)
    W3q_id = 4.0 * math.pi * (Y3_id.T * w_id32[None, :])
    W3p_id = np.linalg.pinv(Y3_id)
    W4q_id = 4.0 * math.pi * (Y4_id.T * w_id32[None, :])
    W4p_id = np.linalg.pinv(Y4_id)

    Y3_t, sl3_t = build_real_sh(V_t32, l_max=3)
    W3q_t = 4.0 * math.pi * (Y3_t.T * w_unif[None, :])
    W3p_t = np.linalg.pinv(Y3_t)
    W4q_t = 4.0 * math.pi * (Y4_t.T * w_unif[None, :])
    W4p_t = np.linalg.pinv(Y4_t)

    N_SETS, N_OBJ, N_ROT = 20, 25, 100
    regimes = [
        ("REGIME 1: IDEAL (kappa 4.5-8.5)",                     4.5,  8.5, 0.0, 0.0,  0.0),
        ("REGIME 2: PHYSICAL ARRAY (2 deg, +/-10%, 0.08 noise)",4.5,  8.5, 2.0, 0.10, 0.08),
        ("REGIME 3: SHARP LOBES + PHYSICAL (kappa 10-16)",     10.0, 16.0, 2.0, 0.10, 0.08),
    ]

    for reg_name, klo, khi, pos_deg, gain_sp, n_std in regimes:
        print("======================================================================================================")
        print(f"  N=32 SHOWDOWN — {reg_name}")
        print("======================================================================================================")
        res = {k: [] for k in [
            "ID32 SH3 Quad", "Thom32 SH3 Quad",
            "ID32 SH3 Pinv", "Thom32 SH3 Pinv",
            "ID32 SH4 Quad", "Thom32 SH4 Quad",
            "ID32 SH4 Pinv", "Thom32 SH4 Pinv",
        ]}
        for s_idx in range(N_SETS):
            rng_obj = np.random.default_rng(10000 + s_idx)
            objs = generate_object_set(rng_obj, N_OBJ, klo, khi)
            r0 = rand_so3_batch(rng_obj, N_OBJ)
            rq = rand_so3_batch(rng_obj, N_OBJ * N_ROT).reshape(N_OBJ, N_ROT, 3, 3)

            sampled = {}
            for lname, V_nom in [("ID32", V_id32), ("Thom32", V_t32)]:
                rng_hw = np.random.default_rng(50000 + s_idx * 31 + abs(hash(lname)) % 1000)
                if pos_deg > 0 or gain_sp > 0:
                    V_act, gains = perturb_physical_array(V_nom, rng_hw, pos_deg=pos_deg, gain_spread=gain_sp)
                else:
                    V_act, gains = V_nom, np.ones(32, dtype=np.float64)
                sampled[lname] = (
                    sample_objects_rotated(V_act, gains, objs, r0, n_std, rng_hw),
                    sample_objects_rotated(V_act, gains, objs, rq, n_std, rng_hw),
                )

            Xdb_i, Xq_i = sampled["ID32"]
            Xdb_t, Xq_t = sampled["Thom32"]

            for tag, Y, Wp, sl, Xdb, Xq in [
                ("ID32 SH3 Quad",   Y3_id, W3q_id, sl3_id, Xdb_i, Xq_i),
                ("Thom32 SH3 Quad", Y3_t,  W3q_t,  sl3_t,  Xdb_t, Xq_t),
                ("ID32 SH3 Pinv",   Y3_id, W3p_id, sl3_id, Xdb_i, Xq_i),
                ("Thom32 SH3 Pinv", Y3_t,  W3p_t,  sl3_t,  Xdb_t, Xq_t),
            ]:
                fdb = feat_sh_batch(Xdb, Y, Wp, sl, l_max=3)
                fq = feat_sh_batch(Xq.reshape(-1, 32), Y, Wp, sl, l_max=3).reshape(N_OBJ, N_ROT, -1)
                res[tag].append(eval_1shot_recall_and_jitter(fdb, fq)[0])

            for tag, Y, Wp, sl, w, Xdb, Xq in [
                ("ID32 SH4 Quad",   Y4_id, W4q_id, sl4_id, w_id32, Xdb_i, Xq_i),
                ("Thom32 SH4 Quad", Y4_t,  W4q_t,  sl4_t,  w_unif, Xdb_t, Xq_t),
                ("ID32 SH4 Pinv",   Y4_id, W4p_id, sl4_id, w_id32, Xdb_i, Xq_i),
                ("Thom32 SH4 Pinv", Y4_t,  W4p_t,  sl4_t,  w_unif, Xdb_t, Xq_t),
            ]:
                fdb = feat_sh4_batch(Xdb, Y, Wp, sl, w)
                fq = feat_sh4_batch(Xq.reshape(-1, 32), Y, Wp, sl, w).reshape(N_OBJ, N_ROT, -1)
                res[tag].append(eval_1shot_recall_and_jitter(fdb, fq)[0])

        print(f"  {'Pipeline (N=32)':18s} | {'IcosaDodec-32':>13s} | {'Thomson-32':>13s} | {'Paired ID32-Thom32 (t, W/20)':>28s} | {'Verdict':>10s}")
        print("  " + "-" * 94)
        for p in ["SH3 Quad", "SH3 Pinv", "SH4 Quad", "SH4 Pinv"]:
            a = res[f"ID32 {p}"]; b = res[f"Thom32 {p}"]
            dm, ds, tv, w = paired_stats(a, b)
            verd = "ID32 WIN" if (dm >= 2.0 and tv >= 2.86 and w >= 15) else ("THOM WIN" if (dm <= -2.0 and tv <= -2.86 and w <= 5) else "TIE/LEVEL")
            print(f"  {p:18s} | {statistics.mean(a):5.1f} ± {statistics.stdev(a):4.1f}% | "
                  f"{statistics.mean(b):5.1f} ± {statistics.stdev(b):4.1f}% | "
                  f"{dm:+6.2f} ± {ds:4.2f} (t={tv:+6.2f}, {w:2d}/20) | {verd:>10s}")

    # --- 2-Stage Coarse-to-Fine I-60 Pose & Chirality Test on IcosaDodec-32 ---
    print("\n======================================================================================================")
    print("  2-STAGE COARSE-TO-FINE POSE & CHIRALITY ON ICOSADODEC-32 (Physical Array: 2 deg, +/-10%, 0.08 noise)")
    print("  Stage 1: 1.08 us Zero-Trig I-60 Coarse Lock -> Stage 2: 4-Step Continuous SO(3) Gauss-Newton")
    print("======================================================================================================")
    perm32 = build_vertex_permutations(V_id32, G)
    K_inv_32 = np.linalg.inv(np.exp(8.0 * (V_id32 @ V_id32.T - 1.0)) + 1e-3 * np.eye(32))

    rng = np.random.default_rng(4242)
    pairs = generate_chiral_pairs(rng, 25, 6.0, 10.0)
    flat_objs = [obj for pair in pairs for obj in pair]
    r0 = rand_so3_batch(rng, 50)
    rq = rand_so3_batch(rng, 50 * 20).reshape(50, 20, 3, 3)

    V_act, gains = perturb_physical_array(V_id32, rng, pos_deg=2.0, gain_spread=0.10)
    X_db = sample_objects_rotated(V_act, gains, flat_objs, r0, 0.08, rng)
    X_q = sample_objects_rotated(V_act, gains, flat_objs, rq, 0.08, rng)

    # Test both 1-stage (coarse I-60 only) and 2-stage (I-60 top-3 -> Gauss-Newton refine)
    coarse_hits = refine_hits = 0
    coarse_errs, refine_errs = [], []
    total = 0
    for p in range(25):
        for side in (0, 1):
            true_idx = 2 * p + side
            db_L, db_R = X_db[2 * p], X_db[2 * p + 1]
            db_Ln = db_L / (np.linalg.norm(db_L) + 1e-8)
            db_Rn = db_R / (np.linalg.norm(db_R) + 1e-8)
            pL = db_Ln[perm32]  # (60, 32)
            pR = db_Rn[perm32]  # (60, 32)
            for ri in range(20):
                q = X_q[true_idx, ri]
                qn = q / (np.linalg.norm(q) + 1e-8)
                sL = pL @ qn
                sR = pR @ qn
                gL = int(np.argmax(sL))
                gR = int(np.argmax(sR))
                pred_c = 0 if sL[gL] >= sR[gR] else 1
                if pred_c == side:
                    coarse_hits += 1
                    g_use = gL if side == 0 else gR
                    err_c = float(rotation_geodesic_deg(G[g_use] @ r0[true_idx], rq[true_idx, ri]))
                    coarse_errs.append(err_c)

                # Stage 2: refine top-2 coarse I-60 hypotheses on L and R!
                best_L_sim, best_L_R = -1e9, None
                for g in np.argsort(sL)[-2:]:
                    Rm, sm = refine_pose_rbf(db_L, q, V_id32, G[g], K_inv_32, kappa=8.0, steps=4)
                    if sm > best_L_sim:
                        best_L_sim, best_L_R = sm, Rm
                best_R_sim, best_R_R = -1e9, None
                for g in np.argsort(sR)[-2:]:
                    Rm, sm = refine_pose_rbf(db_R, q, V_id32, G[g], K_inv_32, kappa=8.0, steps=4)
                    if sm > best_R_sim:
                        best_R_sim, best_R_R = sm, Rm
                pred_r = 0 if best_L_sim >= best_R_sim else 1
                if pred_r == side:
                    refine_hits += 1
                    R_use = best_L_R if side == 0 else best_R_R
                    err_r = float(rotation_geodesic_deg(R_use @ r0[true_idx], rq[true_idx, ri]))
                    refine_errs.append(err_r)
                total += 1

    print(f"  Stage 1 Only (Zero-Trig I-60 LUT)         : Chiral Acc = {100*coarse_hits/total:5.1f}% | Median 3D Pose Err = {np.median(coarse_errs):5.2f} deg")
    print(f"  Stage 1+2 (I-60 Coarse -> 4-Step GN)      : Chiral Acc = {100*refine_hits/total:5.1f}% | Median 3D Pose Err = {np.median(refine_errs):5.2f} deg")


if __name__ == "__main__":
    main()
