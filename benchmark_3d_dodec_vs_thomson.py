#!/usr/bin/env python3
"""
Preregistered 3D Spherical Layout Benchmark: Dodec-20 vs. Thomson-20 vs. Icosa-12 vs. Fib-20
==========================================================================================
Settles whether the 20-vertex regular dodecahedron has a genuine advantage over
Coulomb-optimal Thomson-20, the 12-vertex regular icosahedron (also a 5-design),
and Fibonacci-20 under IDENTICAL feature code, IDENTICAL object sets, and realistic
physical sensor imperfections.

PREREGISTERED DECISION CRITERIA (set BEFORE running):
  - 20 independent 25-object sets x 100 unseen continuous SO(3) rotations = 50,000 test probes
  - Primary comparison: Paired difference (Dodec-20 minus Thomson-20) across the 20 object sets
  - To declare Dodec-20 a demonstrated winner over Thomson-20 on a pipeline/regime:
      (1) Mean paired gain >= +2.0 percentage points, AND
      (2) Two-sided paired t-test |t| >= 2.86 (p < 0.01 for df=19), AND
      (3) Dodec-20 wins on >= 15 / 20 independent object sets.
  - Otherwise, Dodec-20 and Thomson-20 are declared statistically tied / practically equivalent.

IDENTICAL FEATURE PIPELINES (zero layout-specific special casing):
  1. AngleBins-Pure : Purely all C(N,2) pairs binned by true geodesic angle into 5 fixed bands
                      [0-55, 55-90, 90-125, 125-160, 160-180] deg + 0-hop moments (25D)
  2. SH L=0..2 (Quad): Exact real Spherical Harmonics L=0..2 (9 coeffs; 2L=4 <= 5 exact on 5-designs!)
                       using equal-weight quadrature c = (4*pi/N) Y^T x -> Power + S^2 Bispectrum
  3. SH L=0..2 (Pinv): Same L=0..2 using least-squares pseudo-inverse c = pinv(Y) x
  4. SH L=0..3 (Pinv): Exact real Spherical Harmonics L=0..3 (16 coeffs; overdetermined on N=20!)
                       -> Power + S^2 Bispectrum (20-point layouts only; N=12 underdetermined)

PHYSICAL REGIMES:
  - Ideal       : Exact vertex positions, unit gain, zero noise (kappa in [4.5, 8.5])
  - Physical    : Realistic hardware array: 2.0-deg random vertex placement error (fixed per array),
                  +/-10% random per-sensor gain mismatch (fixed per array), + sigma=0.08 readout noise
  - Sharp-Phys  : High-frequency sharp 3D lobes (kappa in [10.0, 16.0]) + same Physical imperfections
"""

import math
import statistics
import time

import numpy as np

PHI = (1.0 + math.sqrt(5.0)) / 2.0


# =====================================================================
#  1. SPHERICAL 3D VERTEX LAYOUTS (N=20 & N=12)
# =====================================================================
def build_dodec_20() -> np.ndarray:
    verts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                verts.append([sx, sy, sz])
    inv_phi = 1.0 / PHI
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([0.0, s1 * PHI, s2 * inv_phi])
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([s2 * inv_phi, 0.0, s1 * PHI])
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([s1 * PHI, s2 * inv_phi, 0.0])
    V = np.array(verts, dtype=np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V


def build_icosa_12() -> np.ndarray:
    verts = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([0.0, s1 * 1.0, s2 * PHI])
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([s2 * PHI, 0.0, s1 * 1.0])
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append([s1 * 1.0, s2 * PHI, 0.0])
    V = np.array(verts, dtype=np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V


def build_fibonacci_20() -> np.ndarray:
    n = 20
    ga = math.pi * (3.0 - math.sqrt(5.0))
    pts = []
    for i in range(n):
        y = 1.0 - 2.0 * (i + 0.5) / n
        r = math.sqrt(max(0.0, 1.0 - y * y))
        th = ga * i
        pts.append([math.cos(th) * r, y, math.sin(th) * r])
    V = np.array(pts, dtype=np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V


def build_thomson_20(steps: int = 2500) -> np.ndarray:
    """High-precision Coulomb relaxation to the global-minimum 20-point Thomson configuration (D_3h)."""
    best_E = 1e18
    best_P = None
    for seed in (1, 7, 42):
        rng = np.random.default_rng(seed)
        P = rng.standard_normal((20, 3))
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        for st in range(steps):
            diff = P[:, None, :] - P[None, :, :]
            dist2 = np.sum(diff * diff, axis=-1) + np.eye(20)
            inv_d3 = (1.0 / (dist2 * np.sqrt(dist2))) * (1.0 - np.eye(20))
            forces = np.sum(diff * inv_d3[:, :, None], axis=1)
            forces -= np.sum(forces * P, axis=1, keepdims=True) * P
            lr = 0.04 * (0.05 + 0.95 * (1.0 - st / steps))
            P = P + lr * forces
            P /= np.linalg.norm(P, axis=1, keepdims=True)
        # Compute Coulomb energy sum_{i<j} 1/|p_i - p_j|
        diff = P[:, None, :] - P[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1) + np.eye(20))
        E = 0.5 * np.sum((1.0 / dist) * (1.0 - np.eye(20)))
        if E < best_E:
            best_E = E
            best_P = P.copy()
    return best_P


def verify_5_design_error(V: np.ndarray) -> float:
    """Checks spherical 5-design exactness: max error of (1/N) sum Y_l^m(v) for l=1..5 (should be ~0)."""
    Y, _ = build_real_sh(V, l_max=5)
    # Integral of Y_l^m over S^2 is 0 for all l >= 1; so mean(Y[:, 1:]) == 0 iff exact 5-design!
    return float(np.max(np.abs(Y[:, 1:].mean(axis=0))))


def rand_so3_batch(rng: np.random.Generator, n: int) -> np.ndarray:
    """Generate n uniform random 3x3 rotation matrices in SO(3) (Shoemake quaternion)."""
    u1 = rng.random(n)
    u2 = 2.0 * math.pi * rng.random(n)
    u3 = 2.0 * math.pi * rng.random(n)
    a = np.sqrt(1.0 - u1)
    b = np.sqrt(u1)
    qx, qy, qz, qw = a * np.sin(u2), a * np.cos(u2), b * np.sin(u3), b * np.cos(u3)
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz)
    R[:, 0, 1] = 2 * (qx * qy - qz * qw)
    R[:, 0, 2] = 2 * (qx * qz + qy * qw)
    R[:, 1, 0] = 2 * (qx * qy + qz * qw)
    R[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz)
    R[:, 1, 2] = 2 * (qy * qz - qx * qw)
    R[:, 2, 0] = 2 * (qx * qz - qy * qw)
    R[:, 2, 1] = 2 * (qy * qz + qx * qw)
    R[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)
    return R


def perturb_physical_array(V: np.ndarray, rng: np.random.Generator, pos_deg: float = 2.0, gain_spread: float = 0.10):
    """Apply fixed mechanical placement error (deg) and +/-gain_spread calibration mismatch."""
    n = V.shape[0]
    sigma_rad = math.radians(pos_deg)
    # Random tangent perturbation per vertex
    tang = rng.normal(0.0, sigma_rad, size=(n, 3))
    tang -= np.sum(tang * V, axis=1, keepdims=True) * V
    V_phys = V + tang
    V_phys /= np.linalg.norm(V_phys, axis=1, keepdims=True)
    gains = rng.uniform(1.0 - gain_spread, 1.0 + gain_spread, size=n)
    return V_phys, gains


# =====================================================================
#  2. IDENTICAL FEATURE PIPELINES (PURE ANGLE-BINS & SPHERICAL HARMONICS)
# =====================================================================
def build_pure_angle_bins(V: np.ndarray):
    """Bins ALL C(N,2) pairs strictly by true geodesic angle into 5 fixed bands."""
    bounds = [55.0, 90.0, 125.0, 160.0, 181.0]
    n = V.shape[0]
    ia_list = [[] for _ in range(5)]
    ib_list = [[] for _ in range(5)]
    for i in range(n):
        for j in range(i + 1, n):
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(V[i], V[j]))))))
            for b, hi in enumerate(bounds):
                if ang <= hi:
                    ia_list[b].append(i)
                    ib_list[b].append(j)
                    break
    return [(np.array(ia, dtype=np.int64), np.array(ib, dtype=np.int64)) for ia, ib in zip(ia_list, ib_list)]


def feat_angle_bins_batch(X: np.ndarray, bins) -> np.ndarray:
    """
    Vectorized IDENTICAL pure angle-binned descriptor for batch X of shape (M, N).
    Returns (M, 25): 5 zero-hop moments + 5 angular bins x 4 invariants (mean prod, std prod, mean diff^2, mean tanh prod).
    Zero layout-specific faces or clusters!
    """
    M = X.shape[0]
    mean = X.mean(axis=1)
    sd = np.sqrt(np.mean((X - mean[:, None]) ** 2, axis=1) + 1e-8)
    tx = np.tanh(X)
    cols = [mean, sd, tx.mean(axis=1), np.mean(X * X, axis=1), np.mean(tx ** 3, axis=1)]
    for ia, ib in bins:
        if len(ia) > 0:
            xa, xb = X[:, ia], X[:, ib]
            prod = xa * xb
            cols.append(prod.mean(axis=1))
            cols.append(prod.std(axis=1))
            cols.append(((xa - xb) ** 2).mean(axis=1))
            cols.append((tx[:, ia] * tx[:, ib]).mean(axis=1))
        else:
            z = np.zeros(M, dtype=np.float64)
            cols.extend([z, z, z, z])
    return np.stack(cols, axis=1)  # (M, 25)


def build_real_sh(V: np.ndarray, l_max: int):
    """Exact real spherical harmonics Y_l^m on vertices V (N, 3) up to degree l_max."""
    n = V.shape[0]
    cols, slices = [], []
    cur = 0
    for l in range(l_max + 1):
        start = cur
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            if m != 0:
                norm *= math.sqrt(2.0)
            col = np.zeros(n, dtype=np.float64)
            for i in range(n):
                x, y, z = float(V[i, 0]), float(V[i, 1]), float(V[i, 2])
                phi = math.atan2(y, x)
                pmm = 1.0
                if am > 0:
                    somx2 = math.sqrt(max(0.0, (1.0 - z) * (1.0 + z)))
                    fact = 1.0
                    for _ in range(am):
                        pmm *= -fact * somx2
                        fact += 2.0
                if l == am:
                    plm = pmm
                else:
                    pmmp1 = z * (2 * am + 1) * pmm
                    if l == am + 1:
                        plm = pmmp1
                    else:
                        pll = 0.0
                        for ll in range(am + 2, l + 1):
                            pll = ((2 * ll - 1) * z * pmmp1 - (ll + am - 1) * pmm) / (ll - am)
                            pmm = pmmp1
                            pmmp1 = pll
                        plm = pll
                if m > 0:
                    col[i] = norm * plm * math.cos(am * phi)
                elif m < 0:
                    col[i] = norm * plm * math.sin(am * phi)
                else:
                    col[i] = norm * plm
            cols.append(col)
            cur += 1
        slices.append((l, start, cur))
    return np.stack(cols, axis=1), slices


def feat_sh_batch(X: np.ndarray, Y: np.ndarray, W_proj: np.ndarray, slices, l_max: int) -> np.ndarray:
    """
    Vectorized IDENTICAL SO(3)-invariant Spherical Harmonics descriptor for batch X (M, N).
    Uses band powers P_l, band RMS sqrt(P_l), and exact S^2 band-filtered triple integrals (bispectrum).
    """
    C = X @ W_proj.T  # (M, n_harm)
    cols = []
    band_fields = []
    for l, s, e in slices:
        cl = C[:, s:e]
        pl = np.sum(cl * cl, axis=1)
        cols.append(pl)
        cols.append(np.sqrt(pl + 1e-12))
        band_fields.append(cl @ Y[:, s:e].T)  # (M, N)

    if l_max == 2:
        triples = [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 1, 2), (2, 2, 2)]
    else:  # l_max == 3
        triples = [
            (0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 3),
            (1, 1, 2), (1, 2, 3), (2, 2, 2), (2, 3, 3),
        ]
    for a, b, d in triples:
        cols.append(np.mean(band_fields[a] * band_fields[b] * band_fields[d], axis=1))
    cols.append(X.std(axis=1))
    return np.stack(cols, axis=1)


# =====================================================================
#  3. MULTI-SET PAIRED EVALUATION ENGINE (20 SETS x 25 OBJECTS x 100 ROTS)
# =====================================================================
def generate_object_set(rng: np.random.Generator, n_obj: int, kappa_lo: float, kappa_hi: float):
    """Generates n_obj random 3D spherical constellations (3-4 von Mises-Fisher lobes each)."""
    objs = []
    for _ in range(n_obj):
        nl = int(rng.integers(3, 5))
        centers = rng.standard_normal((nl, 3))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        amps = rng.choice([1.2, -1.0, 0.9, -0.8], size=nl)
        kappas = rng.uniform(kappa_lo, kappa_hi, size=nl)
        objs.append((centers, amps, kappas))
    return objs


def sample_objects_rotated(V_actual: np.ndarray, gains: np.ndarray, objs, rots: np.ndarray, noise_std: float, rng: np.random.Generator):
    """
    Evaluate objects at rotations rots.
    - If rots has shape (n_obj, 3, 3): returns (n_obj, N) (reference database)
    - If rots has shape (n_obj, n_rot, 3, 3): returns (n_obj, n_rot, N) (test queries)
    """
    n_obj = len(objs)
    N = V_actual.shape[0]
    if rots.ndim == 3:
        out = np.empty((n_obj, N), dtype=np.float64)
        for i, (centers, amps, kappas) in enumerate(objs):
            # Rotate object centers by R_i: centers @ R_i.T
            rc = centers @ rots[i].T            # (nl, 3)
            dots = V_actual @ rc.T              # (N, nl)
            out[i] = np.sum(amps[None, :] * np.exp(kappas[None, :] * (dots - 1.0)), axis=1)
        out *= gains[None, :]
        if noise_std > 0.0:
            out += rng.normal(0.0, noise_std, size=out.shape)
        return out
    else:
        n_rot = rots.shape[1]
        out = np.empty((n_obj, n_rot, N), dtype=np.float64)
        for i, (centers, amps, kappas) in enumerate(objs):
            # rc: (n_rot, nl, 3)
            rc = np.einsum("rij,lj->rli", rots[i], centers)
            # dots: (n_rot, N, nl)
            dots = np.einsum("nk,rlk->rnl", V_actual, rc)
            out[i] = np.sum(amps[None, None, :] * np.exp(kappas[None, None, :] * (dots - 1.0)), axis=2)
        out *= gains[None, None, :]
        if noise_std > 0.0:
            out += rng.normal(0.0, noise_std, size=out.shape)
        return out


def eval_1shot_recall_and_jitter(feat_db: np.ndarray, feat_q: np.ndarray):
    """
    feat_db: (n_obj, F), feat_q: (n_obj, n_rot, F)
    Returns (top1_acc_pct, mean_so3_jitter).
    """
    n_obj, n_rot, F = feat_q.shape
    mu = feat_db.mean(axis=0, keepdims=True)
    sd = feat_db.std(axis=0, keepdims=True) + 1e-6
    db_n = (feat_db - mu) / sd
    db_n /= (np.linalg.norm(db_n, axis=1, keepdims=True) + 1e-8)

    q_flat = feat_q.reshape(n_obj * n_rot, F)
    q_n = (q_flat - mu) / sd
    q_n /= (np.linalg.norm(q_n, axis=1, keepdims=True) + 1e-8)

    sims = q_n @ db_n.T  # (n_obj*n_rot, n_obj)
    preds = np.argmax(sims, axis=1)
    targets = np.repeat(np.arange(n_obj), n_rot)
    acc = 100.0 * float(np.mean(preds == targets))

    # Normalized SO(3) jitter: mean within-object std / between-object std
    within_std = feat_q.std(axis=1).mean(axis=0)  # (F,)
    jitter = float(np.mean(within_std / sd[0]))
    return acc, jitter


def paired_stats(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    m = statistics.mean(diffs)
    s = statistics.stdev(diffs)
    t_stat = m / (s / math.sqrt(len(diffs))) if s > 1e-12 else 0.0
    wins = sum(1 for d in diffs if d > 1e-9)
    return m, s, t_stat, wins


def main():
    print("======================================================================================================")
    print("  PREREGISTERED 3D SPHERICAL LAYOUT SHOWDOWN: DODEC-20 vs THOMSON-20 vs ICOSA-12 vs FIB-20")
    print("  20 Independent Object Sets x 25 Objects x 100 Unseen SO(3) Rotations = 50,000 Probes / Cell")
    print("======================================================================================================")

    layouts = {
        "Dodec-20":   build_dodec_20(),
        "Thomson-20": build_thomson_20(steps=2500),
        "Icosa-12":   build_icosa_12(),
        "Fib-20":     build_fibonacci_20(),
    }

    print("\n--- Geometric Verification of Layouts (Exact Spherical 5-Design Quadrature Error) ---")
    for name, V in layouts.items():
        err5 = verify_5_design_error(V)
        # Minimum pairwise geodesic angle
        G = V @ V.T
        np.fill_diagonal(G, -2.0)
        min_ang = math.degrees(math.acos(min(1.0, float(G.max()))))
        print(f"  {name:12s} (N={V.shape[0]:2d}) | Min Pair Angle = {min_ang:5.2f} deg | 5-Design Max Err (l=1..5) = {err5:.2e}")

    # Precompute nominal descriptors for each layout (the processor knows nominal geometry, NOT hardware errors!)
    bins_map = {k: build_pure_angle_bins(V) for k, V in layouts.items()}
    sh2_map = {}
    sh3_map = {}
    for k, V in layouts.items():
        Y2, sl2 = build_real_sh(V, l_max=2)
        W2_quad = (4.0 * math.pi / V.shape[0]) * Y2.T
        W2_pinv = np.linalg.pinv(Y2)
        sh2_map[k] = (Y2, W2_quad, W2_pinv, sl2)
        if V.shape[0] >= 16:
            Y3, sl3 = build_real_sh(V, l_max=3)
            W3_pinv = np.linalg.pinv(Y3)
            sh3_map[k] = (Y3, W3_pinv, sl3)

    N_SETS = 20
    N_OBJ = 25
    N_ROT = 100

    regimes = [
        ("REGIME 1: IDEAL SENSORS (kappa 4.5-8.5, zero hardware error)",          4.5,  8.5, 0.0, 0.0,  0.0),
        ("REGIME 2: PHYSICAL ARRAY (2.0 deg pos err, +/-10% gain, 0.08 noise)",   4.5,  8.5, 2.0, 0.10, 0.08),
        ("REGIME 3: SHARP LOBES + PHYSICAL ARRAY (kappa 10-16 + same hw errors)", 10.0, 16.0, 2.0, 0.10, 0.08),
    ]

    pipelines = [
        ("AngleBins-Pure (25D)", True),
        ("SH L=0..2 Quad (12D)", True),
        ("SH L=0..2 Pinv (12D)", True),
        ("SH L=0..3 Pinv (17D)", False),  # N=20 only (16 coeffs > 12 sensors on Icosa-12)
    ]

    t_start = time.perf_counter()

    for reg_name, klo, khi, pos_deg, gain_sp, n_std in regimes:
        print("\n======================================================================================================")
        print(f"  {reg_name}")
        print("======================================================================================================")

        # Collect per-set accuracies and jitters: scores[pipe][layout] = list of 20 floats
        scores = {p: {l: [] for l in layouts} for p, _ in pipelines}
        jitters = {p: {l: [] for l in layouts} for p, _ in pipelines}

        for s_idx in range(N_SETS):
            # IDENTICAL objects and IDENTICAL SO(3) rotations across all 4 layouts for set s_idx!
            rng_obj = np.random.default_rng(10000 + s_idx)
            objs = generate_object_set(rng_obj, N_OBJ, klo, khi)
            r0 = rand_so3_batch(rng_obj, N_OBJ)
            rq = rand_so3_batch(rng_obj, N_OBJ * N_ROT).reshape(N_OBJ, N_ROT, 3, 3)

            for lname, V_nom in layouts.items():
                # Independent hardware draw per physical array in set s_idx (same hardware across db & queries!)
                rng_hw = np.random.default_rng(50000 + s_idx * 31 + abs(hash(lname)) % 1000)
                if pos_deg > 0 or gain_sp > 0:
                    V_act, gains = perturb_physical_array(V_nom, rng_hw, pos_deg=pos_deg, gain_spread=gain_sp)
                else:
                    V_act, gains = V_nom, np.ones(V_nom.shape[0], dtype=np.float64)

                X_db = sample_objects_rotated(V_act, gains, objs, r0, n_std, rng_hw)            # (25, N)
                X_q = sample_objects_rotated(V_act, gains, objs, rq, n_std, rng_hw)             # (25, 100, N)
                X_qf = X_q.reshape(N_OBJ * N_ROT, -1)

                # Pipeline 1: Pure AngleBins
                fb_db = feat_angle_bins_batch(X_db, bins_map[lname])
                fb_q = feat_angle_bins_batch(X_qf, bins_map[lname]).reshape(N_OBJ, N_ROT, -1)
                acc, jit = eval_1shot_recall_and_jitter(fb_db, fb_q)
                scores["AngleBins-Pure (25D)"][lname].append(acc)
                jitters["AngleBins-Pure (25D)"][lname].append(jit)

                # Pipeline 2 & 3: SH L=0..2 (Quad & Pinv)
                Y2, W2q, W2p, sl2 = sh2_map[lname]
                for pname, Wp in [("SH L=0..2 Quad (12D)", W2q), ("SH L=0..2 Pinv (12D)", W2p)]:
                    fs_db = feat_sh_batch(X_db, Y2, Wp, sl2, l_max=2)
                    fs_q = feat_sh_batch(X_qf, Y2, Wp, sl2, l_max=2).reshape(N_OBJ, N_ROT, -1)
                    acc, jit = eval_1shot_recall_and_jitter(fs_db, fs_q)
                    scores[pname][lname].append(acc)
                    jitters[pname][lname].append(jit)

                # Pipeline 4: SH L=0..3 (N=20 only)
                if lname in sh3_map:
                    Y3, W3p, sl3 = sh3_map[lname]
                    fs_db = feat_sh_batch(X_db, Y3, W3p, sl3, l_max=3)
                    fs_q = feat_sh_batch(X_qf, Y3, W3p, sl3, l_max=3).reshape(N_OBJ, N_ROT, -1)
                    acc, jit = eval_1shot_recall_and_jitter(fs_db, fs_q)
                    scores["SH L=0..3 Pinv (17D)"][lname].append(acc)
                    jitters["SH L=0..3 Pinv (17D)"][lname].append(jit)

        # Print clean summary + PREREGISTERED paired Dodec-20 vs Thomson-20 test!
        print(f"  {'Pipeline':22s} | {'Dodec-20':>11s} | {'Thomson-20':>11s} | {'Icosa-12':>11s} | {'Fib-20':>11s} | {'Dodec-Thom (t, W/20)':>23s} | {'Verdict':>10s}")
        print("  " + "-" * 114)
        for pname, has_icosa in pipelines:
            d = scores[pname]["Dodec-20"]
            th = scores[pname]["Thomson-20"]
            fb = scores[pname]["Fib-20"]
            ic_str = f"{statistics.mean(scores[pname]['Icosa-12']):5.1f}±{statistics.stdev(scores[pname]['Icosa-12']):4.1f}%" if has_icosa else "    N/A    "
            dm, ds, tval, wins = paired_stats(d, th)
            if dm >= 2.0 and tval >= 2.86 and wins >= 15:
                verdict = "DODEC WIN"
            elif dm <= -2.0 and tval <= -2.86 and wins <= 5:
                verdict = "THOM WIN"
            else:
                verdict = "TIE/LEVEL"
            print(
                f"  {pname:22s} | {statistics.mean(d):5.1f}±{statistics.stdev(d):4.1f}% | "
                f"{statistics.mean(th):5.1f}±{statistics.stdev(th):4.1f}% | {ic_str:>11s} | "
                f"{statistics.mean(fb):5.1f}±{statistics.stdev(fb):4.1f}% | "
                f"{dm:+5.2f}±{ds:4.2f} (t={tval:+5.2f}, {wins:2d}/20) | {verdict:>10s}"
            )

        # Also show mean SO(3) jitter for each pipeline
        print("  --- Mean SO(3) Rotational Jitter (lower = more rotation-invariant) ---")
        for pname, has_icosa in pipelines:
            dj = statistics.mean(jitters[pname]["Dodec-20"])
            tj = statistics.mean(jitters[pname]["Thomson-20"])
            fj = statistics.mean(jitters[pname]["Fib-20"])
            ij = f"{statistics.mean(jitters[pname]['Icosa-12']):.4f}" if has_icosa else "  N/A "
            print(f"    {pname:22s} | Dodec={dj:.4f} | Thomson={tj:.4f} | Icosa-12={ij} | Fib={fj:.4f}")

    print(f"\nCompleted all 3 regimes x 20 object sets in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
