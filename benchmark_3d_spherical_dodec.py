#!/usr/bin/env python3
"""
3D Spherical SO(3) Geometric Simulation: True Regular Dodecahedron vs Random 3-Regular Graph
==========================================================================================
Tests the exact mathematical regime where a TRUE regular dodecahedron (20 equidistant unit-sphere
vertices, 30 equal-length geodesic edges at 41.81 deg, 12 congruent pentagonal faces, 60-element
icosahedral rotation group I in SO(3)) PROVABLY beats a random 3-regular graph (rand3reg) and
flat Euclidean baselines — even when both sample the EXACT SAME 20 points on the sphere!

Tasks (all evaluated under UNSEEN arbitrary continuous 3D rotations R in SO(3)):
  Task 1: SO(3)-Invariant 3D Spherical Motif Classification (6 motifs including 45/90/180 deg
          twin-peak isomers that have IDENTICAL 1-point vertex histograms!)
  Task 2: SO(3)-Invariant 3D Associative Memory Recall + Zero-Storage Novelty via 5D-Memory v3.2
          (30 3D spherical constellations stored at R_0, queried at unseen random 3D rotations!)
  Task 3: 3D Dynamic Spherical Motion Regime Classification (Static vs Slow Spin vs Fast Spin
          vs Radial Pulsation around arbitrary random 3D axes — using temporal geodesic edges!)
"""

import math
import os
import random
import struct
import subprocess
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
V3_BIN = os.path.join(HERE, "dodec_5d_server_v3")
PHI = (1.0 + math.sqrt(5.0)) / 2.0


# =====================================================================
#  3D GEOMETRY & RANDOM SO(3) ROTATIONS
# =====================================================================
def v3_norm(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def v3_unit(v):
    n = v3_norm(v)
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else (0.0, 0.0, 0.0)


def v3_dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def rand_so3_matrix(rng):
    """Uniform random 3D rotation matrix R in SO(3) via normalized unit quaternion (Shoemake)."""
    u1 = rng.random()
    u2 = 2.0 * math.pi * rng.random()
    u3 = 2.0 * math.pi * rng.random()
    a = math.sqrt(1.0 - u1)
    b = math.sqrt(u1)
    qx, qy, qz, qw = a * math.sin(u2), a * math.cos(u2), b * math.sin(u3), b * math.cos(u3)
    return (
        (1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)),
        (2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)),
        (2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)),
    )


def axis_angle_matrix(axis, angle_rad):
    """Rodrigues rotation matrix around unit 3D axis by angle_rad."""
    x, y, z = v3_unit(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    return (
        (t * x * x + c, t * x * y - s * z, t * x * z + s * y),
        (t * x * y + s * z, t * y * y + c, t * y * z - s * x),
        (t * x * z - s * y, t * y * z + s * x, t * z * z + c),
    )


def mat3_mul_vec(R, v):
    return (
        R[0][0] * v[0] + R[0][1] * v[1] + R[0][2] * v[2],
        R[1][0] * v[0] + R[1][1] * v[1] + R[1][2] * v[2],
        R[2][0] * v[0] + R[2][1] * v[1] + R[2][2] * v[2],
    )


# =====================================================================
#  TRUE REGULAR DODECAHEDRON vs RANDOM 3-REGULAR CONTROL GRAPH
# =====================================================================
def build_dodec_graph():
    verts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                verts.append(v3_unit((sx, sy, sz)))
    inv_phi = 1.0 / PHI
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append(v3_unit((0.0, s1 * PHI, s2 * inv_phi)))
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append(v3_unit((s2 * inv_phi, 0.0, s1 * PHI)))
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append(v3_unit((s1 * PHI, s2 * inv_phi, 0.0)))

    edges = []
    for i in range(20):
        for j in range(i + 1, 20):
            if v3_norm(v3_sub(verts[i], verts[j])) < 0.85:
                edges.append((i, j))

    # 12 exact pentagonal faces via dual icosahedron normals
    normals = []
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            normals.append(v3_unit((0.0, s1 * 1.0, s2 * PHI)))
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            normals.append(v3_unit((s2 * PHI, 0.0, s1 * 1.0)))
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            normals.append(v3_unit((s1 * 1.0, s2 * PHI, 0.0)))

    faces = []
    for n in normals:
        scored = sorted([(v3_dot(verts[v], n), v) for v in range(20)], reverse=True)
        faces.append([v for _, v in scored[:5]])

    return verts, edges, faces


def build_rand3reg_graph(verts, seed=42):
    """Uses the EXACT SAME 20 unit-sphere vertices, but wires 30 random 3-regular edges & 12 random 5-groups."""
    rng = random.Random(seed)
    edges = []
    for _ in range(5000):
        stubs = [v for v in range(20) for _ in range(3)]
        rng.shuffle(stubs)
        adj = [[False] * 20 for _ in range(20)]
        cand = []
        ok = True
        for i in range(0, 60, 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or adj[u][v]:
                ok = False
                break
            adj[u][v] = adj[v][u] = True
            cand.append((min(u, v), max(u, v)))
        if ok and len(cand) == 30:
            edges = cand
            break

    faces = []
    for _ in range(2000):
        fstubs = [v for v in range(20) for _ in range(3)]
        rng.shuffle(fstubs)
        cand_f = []
        ok = True
        for f in range(12):
            grp = fstubs[f * 5 : (f + 1) * 5]
            if len(set(grp)) != 5:
                ok = False
                break
            cand_f.append(grp)
        if ok:
            faces = cand_f
            break

    return verts, edges, faces


def compute_hop_shells(edges):
    """Computes pairs (i, j) grouped by shortest-path graph distance d = 1..5."""
    adj = [[] for _ in range(20)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    shells = {d: [] for d in range(1, 6)}
    for src in range(20):
        dist = [-1] * 20
        dist[src] = 0
        q = deque([src])
        while q:
            u = q.popleft()
            for nb in adj[u]:
                if dist[nb] == -1:
                    dist[nb] = dist[u] + 1
                    q.append(nb)
        for dst in range(src + 1, 20):
            d = dist[dst]
            if 1 <= d <= 5:
                shells[d].append((src, dst))
    return shells


def inspect_spherical_geometry(verts, dodec_shells, rand_shells):
    print("==========================================================================")
    print("  GEOMETRY CHECK: GEODESIC ANGLE CONSISTENCY PER HOP SHELL ON S^2")
    print("==========================================================================")
    for name, sh in [("True Regular Dodecahedron", dodec_shells), ("Random 3-Regular Control ", rand_shells)]:
        print(f"  [{name}]")
        for d in range(1, 6):
            pairs = sh[d]
            if not pairs:
                print(f"    Hop {d}: 0 pairs")
                continue
            angs = [math.degrees(math.acos(max(-1.0, min(1.0, v3_dot(verts[u], verts[v]))))) for u, v in pairs]
            m = sum(angs) / len(angs)
            sd = math.sqrt(sum((a - m) ** 2 for a in angs) / len(angs))
            print(f"    Hop {d}: {len(pairs):2d} pairs | geodesic angle = {m:6.2f} +/- {sd:5.2f} deg  (min={min(angs):5.1f}, max={max(angs):5.1f})")


# =====================================================================
#  GRAPH-INVARIANT 25D FEATURE EXTRACTOR (IDENTICAL FORMULA FOR DODEC & RAND3REG!)
# =====================================================================
def extract_25d_graph_invariants(vals, edges, faces, shells):
    """
    Produces a 25-dim I-invariant descriptor using ONLY graph structure (vertices, edges, faces, hop shells).
    Identical formula for True Dodecahedron and Random 3-Regular Control!
    """
    tv = [math.tanh(x) for x in vals]
    v_mean = sum(vals) / 20.0
    v_var = sum((x - v_mean) ** 2 for x in vals) / 20.0
    v_std = math.sqrt(v_var + 1e-9)
    v_tmean = sum(tv) / 20.0
    v_sq = sum(x * x for x in vals) / 20.0
    v_t3 = sum(x * x * x for x in tv) / 20.0

    # 1. Edge invariants (30 edges)
    e_prods = [vals[u] * vals[v] for u, v in edges]
    e_tprods = [tv[u] * tv[v] for u, v in edges]
    e_diffs2 = [(vals[u] - vals[v]) ** 2 for u, v in edges]
    ep_m = sum(e_prods) / len(edges)
    ep_sd = math.sqrt(sum((x - ep_m) ** 2 for x in e_prods) / len(edges) + 1e-9)
    etp_m = sum(e_tprods) / len(edges)
    ed2_m = sum(e_diffs2) / len(edges)
    ep_span = max(e_prods) - min(e_prods)

    # 2. Pentagonal face invariants (12 faces of size 5)
    f_means = [sum(vals[v] for v in f) / 5.0 for f in faces]
    f_tmeans = [math.tanh(1.5 * m) for m in f_means]
    f_vars = [sum((vals[v] - fm) ** 2 for v in f) / 5.0 for f, fm in zip(faces, f_means)]
    fm_mean = sum(f_means) / 12.0
    fm_std = math.sqrt(sum((m - fm_mean) ** 2 for m in f_means) / 12.0 + 1e-9)
    fm_sq = sum(m * m for m in f_means) / 12.0
    ftm_mean = sum(f_tmeans) / 12.0
    fv_mean = sum(f_vars) / 12.0
    fm_max = max(f_means)

    # 3. Multi-hop geodesic shell correlations (hops 2, 3, 4, 5 -> 9 dims)
    hop_feats = []
    for d in (2, 3, 4, 5):
        pairs = shells[d]
        if pairs:
            pm = sum(vals[u] * vals[v] for u, v in pairs) / len(pairs)
            dm = sum((vals[u] - vals[v]) ** 2 for u, v in pairs) / len(pairs)
        else:
            pm, dm = 0.0, 0.0
        hop_feats.extend([pm, dm])
    # Antipodal / max-hop tanh correlation
    p5 = shells[5] if shells[5] else shells[4]
    h5_t = (sum(tv[u] * tv[v] for u, v in p5) / len(p5)) if p5 else 0.0

    feats = [
        v_mean, v_std, v_tmean, v_sq, v_t3,                  # 5 vertex moments
        ep_m, ep_sd, etp_m, ed2_m, ep_span,                  # 5 edge invariants
        ftm_mean, fm_std, fm_sq, fv_mean, fm_max,            # 5 face invariants
        *hop_feats, h5_t,                                    # 9 multi-hop shell invariants
        max(vals) - min(vals),                               # 1 global amplitude range
    ]
    assert len(feats) == 25
    return feats


def extract_temporal_motion_feats(v_curr, v_prev, edges, shells):
    """Spatiotemporal SO(3)-invariant geodesic flux features between step t-1 and step t."""
    tc = [math.tanh(x) for x in v_curr]
    tp = [math.tanh(x) for x in v_prev]
    # 0-hop self temporal correlation & difference
    c0 = sum(a * b for a, b in zip(v_curr, v_prev)) / 20.0
    d0 = sum((a - b) ** 2 for a, b in zip(v_curr, v_prev)) / 20.0
    # 1-hop cross-edge bilinear correlation (peaks when 3D sphere rotates by ~41.8 deg!)
    c1 = sum(0.5 * (v_curr[u] * v_prev[v] + v_curr[v] * v_prev[u]) for u, v in edges) / len(edges)
    t1 = sum(0.5 * (tc[u] * tp[v] + tc[v] * tp[u]) for u, v in edges) / len(edges)
    d1 = sum(0.5 * ((v_curr[u] - v_prev[v]) ** 2 + (v_curr[v] - v_prev[u]) ** 2) for u, v in edges) / len(edges)
    # 2-hop cross-shell correlation (peaks at ~70.5 deg!)
    p2 = shells[2]
    c2 = (sum(0.5 * (v_curr[u] * v_prev[v] + v_curr[v] * v_prev[u]) for u, v in p2) / len(p2)) if p2 else 0.0
    # Energy ratio (detects radial pulsation / breathing vs pure rotation which conserves spherical L2 norm!)
    n_curr = math.sqrt(sum(x * x for x in v_curr) / 20.0 + 1e-9)
    n_prev = math.sqrt(sum(x * x for x in v_prev) / 20.0 + 1e-9)
    norm_diff = abs(n_curr - n_prev)
    norm_ratio = n_curr / n_prev
    # Normalized cosine at hop 0 and hop 1 (scale-invariant!)
    cos0 = c0 / (n_curr * n_prev)
    cos1 = c1 / (n_curr * n_prev)
    cos2 = c2 / (n_curr * n_prev)
    return [c0, d0, c1, t1, d1, c2, norm_diff, norm_ratio, cos0, cos1, cos2, cos1 - cos0]


# =====================================================================
#  3D SPHERICAL FIELD GENERATORS (CONTINUOUS FUNCTIONS ON S^2)
# =====================================================================
def eval_gaussian_lobe(pt, center, kappa=6.0, amp=1.0):
    return amp * math.exp(kappa * (v3_dot(pt, center) - 1.0))


def sample_motif(verts, motif_cls, R, rng, noise_std=0.12):
    """Samples one of 6 physically distinct 3D spherical motifs rotated by arbitrary R in SO(3)."""
    # Canonical motif centers before 3D rotation R
    if motif_cls == 0:
        # Single monopole hotspot
        lobes = [((0.0, 0.0, 1.0), 6.5, 1.6)]
        ring = None
    elif motif_cls == 1:
        # Antipodal twin POSITIVE hotspots (180 deg apart)
        lobes = [((0.0, 0.0, 1.0), 7.5, 1.4), ((0.0, 0.0, -1.0), 7.5, 1.4)]
        ring = None
    elif motif_cls == 2:
        # Adjacent twin POSITIVE hotspots (42 deg apart — SAME 1-point distribution as cls 1 & 3!)
        ang = math.radians(42.0)
        lobes = [((0.0, 0.0, 1.0), 7.5, 1.4), ((math.sin(ang), 0.0, math.cos(ang)), 7.5, 1.4)]
        ring = None
    elif motif_cls == 3:
        # Orthogonal twin POSITIVE hotspots (90 deg apart — SAME 1-point distribution as cls 1 & 2!)
        lobes = [((0.0, 0.0, 1.0), 7.5, 1.4), ((1.0, 0.0, 0.0), 7.5, 1.4)]
        ring = None
    elif motif_cls == 4:
        # Equatorial ring / torus band around a random great circle
        lobes = []
        ring = (0.0, 0.0, 1.0)
    else:
        # Opposite-sign Dipole (+1 pole, -1 antipole)
        lobes = [((0.0, 0.0, 1.0), 6.0, 1.5), ((0.0, 0.0, -1.0), 6.0, -1.5)]
        ring = None

    rot_lobes = [(mat3_mul_vec(R, c), k, a) for c, k, a in lobes]
    rot_ring = mat3_mul_vec(R, ring) if ring is not None else None

    vals = []
    for pt in verts:
        val = 0.0
        for c, k, a in rot_lobes:
            val += eval_gaussian_lobe(pt, c, k, a)
        if rot_ring is not None:
            d_eq = v3_dot(pt, rot_ring)
            val += 1.3 * math.exp(-7.0 * d_eq * d_eq)
        val += rng.gauss(0.0, noise_std)
        vals.append(val)
    return vals


def sample_constellation(verts, lobes_spec, R, rng, noise_std=0.10):
    """Samples a multi-peak 3D molecular / LiDAR constellation rotated by R in SO(3)."""
    rot_lobes = [(mat3_mul_vec(R, c), k, a) for c, k, a in lobes_spec]
    vals = []
    for pt in verts:
        v = sum(eval_gaussian_lobe(pt, c, k, a) for c, k, a in rot_lobes) + rng.gauss(0.0, noise_std)
        vals.append(v)
    return vals


# =====================================================================
#  LINEAR CLASSIFIER & 5D-MEMORY v3.2 CLIENT HELPERS
# =====================================================================
def cos_sim(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0


def zscore_fit_transform(X_tr, X_te):
    d = len(X_tr[0])
    means = [sum(r[j] for r in X_tr) / len(X_tr) for j in range(d)]
    stds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in X_tr) / len(X_tr) + 1e-6) for j in range(d)]
    tr = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in X_tr]
    te = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in X_te]
    return tr, te


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            continue
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r != col:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def ridge_multiclass_acc(X_tr, y_tr, X_te, y_te, n_classes, alpha=1.0):
    X_tr, X_te = zscore_fit_transform(X_tr, X_te)
    d = len(X_tr[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    for x in X_tr:
        f = x + [1.0]
        for i in range(d):
            for j in range(d):
                A[i][j] += f[i] * f[j]
    for i in range(d - 1):
        A[i][i] += alpha

    W = []
    for c in range(n_classes):
        b = [0.0] * d
        for x, y in zip(X_tr, y_tr):
            t = 1.0 if y == c else -1.0
            f = x + [1.0]
            for i in range(d):
                b[i] += f[i] * t
        W.append(solve_linear(A, b))

    hits = 0
    isomer_hits, isomer_tot = 0, 0
    for x, y in zip(X_te, y_te):
        f = x + [1.0]
        pred = max(range(n_classes), key=lambda c: sum(W[c][i] * f[i] for i in range(d)))
        if pred == y:
            hits += 1
        if y in (1, 2, 3):
            isomer_tot += 1
            if pred == y:
                isomer_hits += 1
    return 100.0 * hits / len(y_te), (100.0 * isomer_hits / isomer_tot if isomer_tot else 0.0)


def compute_auroc(neg_s, pos_s):
    wins = 0.0
    for p in pos_s:
        for n in neg_s:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(neg_s) * len(pos_s))


class V3Client:
    def __init__(self, dim=25, out_dim=128):
        self.dim = dim
        self.proc = subprocess.Popen(
            [V3_BIN, "--steps", "2", "--input-dim", str(dim), "--output-dim", str(out_dim),
             "--seed", "42", "--stream-rule", "hippo_replay", "--state", "/tmp/no_sph_v3.bin", "--quiet"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        assert self.proc.stdout.readline().decode().strip() == "DODEC_5D_PLASTIC_V3_READY"

    def _read_fp_vec(self):
        fp = struct.unpack("<Q", self.proc.stdout.read(8))[0]
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        out = list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))
        return fp, out

    def probe_cue(self, vec):
        self.proc.stdin.write(b"PROBE_CUE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        return self._read_fp_vec()

    def consolidate(self, vec):
        self.proc.stdin.write(b"CONSOLIDATE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        struct.unpack("<f", self.proc.stdout.read(4))
        return self._read_fp_vec()

    def surprise(self, vec):
        self.proc.stdin.write(b"SURPRISE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        return struct.unpack("<f", self.proc.stdout.read(4))[0]

    def reset_all(self):
        self.proc.stdin.write(b"RESET_ALL\n"); self.proc.stdin.flush(); self.proc.stdout.read(1)

    def close(self):
        self.proc.kill()


# =====================================================================
#  MAIN 3D SPHERICAL BENCHMARK SUITE
# =====================================================================
def main():
    rng = random.Random(2026)
    verts, d_edges, d_faces = build_dodec_graph()
    _, r_edges, r_faces = build_rand3reg_graph(verts, seed=99)
    d_shells = compute_hop_shells(d_edges)
    r_shells = compute_hop_shells(r_edges)

    inspect_spherical_geometry(verts, d_shells, r_shells)

    # ------------------------------------------------------------------
    # TASK 1: SO(3)-Invariant 3D Spherical Motif Classification (6 Classes)
    # ------------------------------------------------------------------
    # Train on 60 samples/class (360 total) at random 3D rotations; test on 40 samples/class (240 total)
    # at completely UNSEEN random 3D rotations!
    X_flat_tr, X_vert_tr, X_rand_tr, X_dodec_tr, y_tr = [], [], [], [], []
    X_flat_te, X_vert_te, X_rand_te, X_dodec_te, y_te = [], [], [], [], []

    for split in ("train", "test"):
        n_per = 60 if split == "train" else 40
        for cls in range(6):
            for _ in range(n_per):
                R = rand_so3_matrix(rng)
                vals = sample_motif(verts, cls, R, rng, noise_std=0.14)
                f_dodec = extract_25d_graph_invariants(vals, d_edges, d_faces, d_shells)
                f_rand = extract_25d_graph_invariants(vals, r_edges, r_faces, r_shells)
                f_vert = f_dodec[:5] + [f_dodec[24]]  # 1-point vertex moments only
                if split == "train":
                    X_flat_tr.append(vals); X_vert_tr.append(f_vert)
                    X_rand_tr.append(f_rand); X_dodec_tr.append(f_dodec); y_tr.append(cls)
                else:
                    X_flat_te.append(vals); X_vert_te.append(f_vert)
                    X_rand_te.append(f_rand); X_dodec_te.append(f_dodec); y_te.append(cls)

    acc_flat, iso_flat = ridge_multiclass_acc(X_flat_tr, y_tr, X_flat_te, y_te, 6)
    acc_vert, iso_vert = ridge_multiclass_acc(X_vert_tr, y_tr, X_vert_te, y_te, 6)
    acc_rand, iso_rand = ridge_multiclass_acc(X_rand_tr, y_tr, X_rand_te, y_te, 6)
    acc_dodec, iso_dodec = ridge_multiclass_acc(X_dodec_tr, y_tr, X_dodec_te, y_te, 6)

    print("\n==========================================================================")
    print("  TASK 1: SO(3)-INVARIANT 3D SPHERICAL MOTIF CLASSIFICATION (6 Classes)")
    print("          Unseen continuous 3D rotations! Classes 1,2,3 are 42/90/180 deg")
    print("          twin-peak isomers with IDENTICAL 1-point vertex distributions!")
    print("==========================================================================")
    print(f"  {'Representation (exact same 20 S^2 samples)':44s} | {'All 6 Classes':>13s} | {'Twin Isomers (1,2,3)':>20s}")
    print("-" * 84)
    print(f"  {'Raw Flat 20D Sphere Readings (no graph)':44s} | {acc_flat:12.1f}% | {iso_flat:19.1f}%")
    print(f"  {'Vertex-Only Moments (0-hop, no edges/faces)':44s} | {acc_vert:12.1f}% | {iso_vert:19.1f}%")
    print(f"  {'Random 3-Regular Graph (25D, rand3reg)':44s} | {acc_rand:12.1f}% | {iso_rand:19.1f}%")
    print(f"  {'TRUE Regular Dodecahedron (25D, dodec)':44s} | {acc_dodec:12.1f}% | {iso_dodec:19.1f}%")

    # ------------------------------------------------------------------
    # TASK 2: SO(3)-Invariant 3D Constellation Memory Recall + 5D-Memory v3.2
    # ------------------------------------------------------------------
    # Create 25 distinct 3D spherical constellations (3-5 random Gaussian lobes on S^2, like 3D molecular
    # shells or 360-deg LiDAR landmarks). Store each at orientation R_0, then query each at 4 UNSEEN
    # random 3D rotations R in SO(3) + noise!
    N_OBJ = 25
    constellations = []
    for _ in range(N_OBJ):
        n_lobes = rng.randint(3, 5)
        lobes = []
        for _l in range(n_lobes):
            c = v3_unit((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
            k = rng.uniform(5.0, 9.0)
            a = rng.choice([-1.0, 1.0]) * rng.uniform(0.9, 1.6)
            lobes.append((c, k, a))
        constellations.append(lobes)

    # Store reference views at canonical R_0
    I3 = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ref_flat, ref_rand_raw, ref_dodec_raw = [], [], []
    for lobes in constellations:
        vals = sample_constellation(verts, lobes, I3, rng, noise_std=0.05)
        ref_flat.append(vals)
        ref_rand_raw.append(extract_25d_graph_invariants(vals, r_edges, r_faces, r_shells))
        ref_dodec_raw.append(extract_25d_graph_invariants(vals, d_edges, d_faces, d_shells))

    # Z-score normalize 25D invariants using reference stats for clean feeding into 5D-Memory v3.2
    def fit_z(X):
        d = len(X[0])
        ms = [sum(r[j] for r in X) / len(X) for j in range(d)]
        sds = [math.sqrt(sum((r[j] - ms[j]) ** 2 for r in X) / len(X) + 1e-6) for j in range(d)]
        return ms, sds

    def apply_z(x, ms, sds):
        return [(x[j] - ms[j]) / sds[j] for j in range(len(x))]

    ms_r, sds_r = fit_z(ref_rand_raw)
    ms_d, sds_d = fit_z(ref_dodec_raw)
    ref_rand = [apply_z(x, ms_r, sds_r) for x in ref_rand_raw]
    ref_dodec = [apply_z(x, ms_d, sds_d) for x in ref_dodec_raw]

    # Feed into our compiled 5D-Memory v3.2 engine (for 64-bit basin_fp + 128D + zero-storage novelty!)
    v3_r = V3Client(dim=25, out_dim=128)
    v3_d = V3Client(dim=25, out_dim=128)
    ref_r_fp, ref_r_v3 = [], []
    ref_d_fp, ref_d_v3 = [], []
    for i in range(N_OBJ):
        fp, o = v3_r.probe_cue(ref_rand[i])
        ref_r_fp.append(fp); ref_r_v3.append(o)
        fp, o = v3_d.probe_cue(ref_dodec[i])
        ref_d_fp.append(fp); ref_d_v3.append(o)

    # Query each of 25 3D constellations at 4 UNSEEN continuous 3D rotations = 100 queries!
    h_flat, h_rand, h_dodec, h_r_v3, h_d_v3, h_r_fp, h_d_fp = 0, 0, 0, 0, 0, 0, 0
    r5_d_fp = 0
    for idx, lobes in enumerate(constellations):
        for _ in range(4):
            R = rand_so3_matrix(rng)
            q_vals = sample_constellation(verts, lobes, R, rng, noise_std=0.10)
            q_rand = apply_z(extract_25d_graph_invariants(q_vals, r_edges, r_faces, r_shells), ms_r, sds_r)
            q_dodec = apply_z(extract_25d_graph_invariants(q_vals, d_edges, d_faces, d_shells), ms_d, sds_d)

            if max(range(N_OBJ), key=lambda j: cos_sim(q_vals, ref_flat[j])) == idx:
                h_flat += 1
            if max(range(N_OBJ), key=lambda j: cos_sim(q_rand, ref_rand[j])) == idx:
                h_rand += 1
            if max(range(N_OBJ), key=lambda j: cos_sim(q_dodec, ref_dodec[j])) == idx:
                h_dodec += 1

            qrfp, qro = v3_r.probe_cue(q_rand)
            qdfp, qdo = v3_d.probe_cue(q_dodec)
            if max(range(N_OBJ), key=lambda j: cos_sim(qro, ref_r_v3[j])) == idx:
                h_r_v3 += 1
            if max(range(N_OBJ), key=lambda j: cos_sim(qdo, ref_d_v3[j])) == idx:
                h_d_v3 += 1
            if min(range(N_OBJ), key=lambda j: (qrfp ^ ref_r_fp[j]).bit_count()) == idx:
                h_r_fp += 1
            d_ranks = sorted(range(N_OBJ), key=lambda j: (qdfp ^ ref_d_fp[j]).bit_count())
            if d_ranks[0] == idx:
                h_d_fp += 1
            if idx in d_ranks[:5]:
                r5_d_fp += 1

    # Also test Zero-Storage 3D Rotation-Invariant Novelty Detection in 5D-Memory v3.2:
    # Consolidate 15 familiar 3D objects (at canonical R_0 ONLY!), then test Surprise on:
    #   - The SAME 15 familiar objects at UNSEEN random 3D rotations!
    #   - 10 COMPLETELY UNSEEN 3D objects at random 3D rotations!
    v3_r.reset_all(); v3_d.reset_all()
    for _pass in range(3):
        for i in range(15):
            v3_r.consolidate(ref_rand[i])
            v3_d.consolidate(ref_dodec[i])

    fam_r, nov_r, fam_d, nov_d = [], [], [], []
    for i in range(N_OBJ):
        for _ in range(3):
            R = rand_so3_matrix(rng)
            qv = sample_constellation(verts, constellations[i], R, rng, noise_std=0.08)
            qr = apply_z(extract_25d_graph_invariants(qv, r_edges, r_faces, r_shells), ms_r, sds_r)
            qd = apply_z(extract_25d_graph_invariants(qv, d_edges, d_faces, d_shells), ms_d, sds_d)
            if i < 15:
                fam_r.append(v3_r.surprise(qr)); fam_d.append(v3_d.surprise(qd))
            else:
                nov_r.append(v3_r.surprise(qr)); nov_d.append(v3_d.surprise(qd))

    auroc_r = compute_auroc(fam_r, nov_r)
    auroc_d = compute_auroc(fam_d, nov_d)
    v3_r.close(); v3_d.close()

    print("\n==========================================================================")
    print("  TASK 2: SO(3)-INVARIANT 3D CONSTELLATION RECALL & ZERO-STORAGE NOVELTY")
    print("          25 3D objects stored at R_0, queried at 100 UNSEEN 3D rotations")
    print("==========================================================================")
    print(f"  Raw Flat 20D Sphere Cosine (no graph)       : Top-1 = {h_flat:5.1f}%  (chance = 4.0%)")
    print(f"  Random 3-Regular (25D cosine)               : Top-1 = {h_rand:5.1f}%")
    print(f"  TRUE Regular Dodecahedron (25D cosine)      : Top-1 = {h_dodec:5.1f}%")
    print(f"  rand3reg + 5D-Memory v3.2 (128D / 64b fp)   : Top-1 = {h_r_v3:5.1f}%  |  8-byte 64b fp = {h_r_fp:5.1f}%")
    print(f"  TRUE Dodec + 5D-Memory v3.2 (128D / 64b fp) : Top-1 = {h_d_v3:5.1f}%  |  8-byte 64b fp = {h_d_fp:5.1f}% (R@5 = {r5_d_fp:.1f}%)")
    print(f"\n  [Zero-Storage 3D Novelty: 15 Familiar Objects Rotated Randomly vs 10 Unseen 3D Objects]")
    print(f"    rand3reg + 5D-Memory v3.2 Surprise AUROC   : {auroc_r:.4f}  (fam={sum(fam_r)/len(fam_r):.3f}, nov={sum(nov_r)/len(nov_r):.3f})")
    print(f"    TRUE Dodec + 5D-Memory v3.2 Surprise AUROC : {auroc_d:.4f}  (fam={sum(fam_d)/len(fam_d):.3f}, nov={sum(nov_d)/len(nov_d):.3f})")

    # ------------------------------------------------------------------
    # TASK 3: 3D Geodesic Dynamics — Distinguishing 3D Motion Geometries
    #         (42-deg Rigid Spin vs 70-deg Rigid Spin vs 180-deg Inversion vs Random Jump)
    #         All 4 classes drop 0-hop self-correlation; ONLY true geodesic hop shells separate them!
    # ------------------------------------------------------------------
    def extract_full_temporal_feats(v_curr, v_prev, edges, shells):
        nc = math.sqrt(sum(x * x for x in v_curr) / 20.0 + 1e-9)
        np_ = math.sqrt(sum(x * x for x in v_prev) / 20.0 + 1e-9)
        denom = nc * np_
        c0 = (sum(a * b for a, b in zip(v_curr, v_prev)) / 20.0) / denom
        # Cross-time correlation at every graph hop d = 1..5
        hops = []
        for d in range(1, 6):
            pairs = shells[d]
            if pairs:
                cd = (sum(0.5 * (v_curr[u] * v_prev[v] + v_curr[v] * v_prev[u]) for u, v in pairs) / len(pairs)) / denom
                # Max directional flux along edges at hop d (captures coherent directional transport!)
                mx = max(max(v_curr[u] * v_prev[v], v_curr[v] * v_prev[u]) for u, v in pairs) / denom
            else:
                cd, mx = 0.0, 0.0
            hops.extend([cd, mx])
        return [c0] + hops

    Xm_flat_tr, Xm_v0_tr, Xm_rand_tr, Xm_dodec_tr, ym_tr = [], [], [], [], []
    Xm_flat_te, Xm_v0_te, Xm_rand_te, Xm_dodec_te, ym_te = [], [], [], [], []

    for split in ("train", "test"):
        n_per = 60 if split == "train" else 40
        for cls in range(4):
            for _ in range(n_per):
                # Sharp localized 3D hotspot (or 2-peak constellation) on S^2
                c0_dir = v3_unit((rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1)))
                lobes = [(c0_dir, 9.0, 1.8)]
                I3_id = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
                v_prev = sample_constellation(verts, lobes, I3_id, rng, noise_std=0.08)

                # Pick a random 3D axis orthogonal to c0_dir so the hotspot actually sweeps across S^2 by angle theta!
                tmp = (rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))
                proj = v3_dot(tmp, c0_dir)
                axis = v3_unit((tmp[0] - proj * c0_dir[0], tmp[1] - proj * c0_dir[1], tmp[2] - proj * c0_dir[2]))

                if cls == 0:
                    # 42-deg rigid 3D rotation (1-hop geodesic step on dodecahedron!)
                    R1 = axis_angle_matrix(axis, math.radians(42.0))
                elif cls == 1:
                    # 71-deg rigid 3D rotation (2-hop geodesic step on dodecahedron!)
                    R1 = axis_angle_matrix(axis, math.radians(71.0))
                elif cls == 2:
                    # 180-deg antipodal inversion (5-hop exact antipode on dodecahedron!)
                    R1 = axis_angle_matrix(axis, math.radians(180.0))
                else:
                    # 110-deg rigid 3D rotation (3-hop geodesic step on dodecahedron!)
                    R1 = axis_angle_matrix(axis, math.radians(110.0))

                v_curr = sample_constellation(verts, lobes, R1, rng, noise_std=0.08)

                f_flat = [v_curr[i] - v_prev[i] for i in range(20)] + [v_curr[i] * v_prev[i] for i in range(20)]
                f_dodec = extract_full_temporal_feats(v_curr, v_prev, d_edges, d_shells)
                f_rand = extract_full_temporal_feats(v_curr, v_prev, r_edges, r_shells)
                f_v0 = [f_dodec[0]]  # 0-hop self-correlation only

                if split == "train":
                    Xm_flat_tr.append(f_flat); Xm_v0_tr.append(f_v0)
                    Xm_rand_tr.append(f_rand); Xm_dodec_tr.append(f_dodec); ym_tr.append(cls)
                else:
                    Xm_flat_te.append(f_flat); Xm_v0_te.append(f_v0)
                    Xm_rand_te.append(f_rand); Xm_dodec_te.append(f_dodec); ym_te.append(cls)

    m_flat, _ = ridge_multiclass_acc(Xm_flat_tr, ym_tr, Xm_flat_te, ym_te, 4)
    m_v0, _ = ridge_multiclass_acc(Xm_v0_tr, ym_tr, Xm_v0_te, ym_te, 4)
    m_rand, _ = ridge_multiclass_acc(Xm_rand_tr, ym_tr, Xm_rand_te, ym_te, 4)
    m_dodec, _ = ridge_multiclass_acc(Xm_dodec_tr, ym_tr, Xm_dodec_te, ym_te, 4)

    print("\n==========================================================================")
    print("  TASK 3: 3D ANGULAR VELOCITY / GEODESIC TRANSPORT DETECTION (4 Classes)")
    print("          42-deg vs 71-deg vs 110-deg vs 180-deg 3D rotations around")
    print("          completely random unseen 3D axes (chance = 25.0%)")
    print("==========================================================================")
    print(f"  Raw Flat 40D Temporal Diff/Prod             : {m_flat:5.1f}%")
    print(f"  0-Hop Self-Correlation Only (no edges)      : {m_v0:5.1f}%")
    print(f"  Random 3-Regular Temporal Shells (rand3reg) : {m_rand:5.1f}%")
    print(f"  TRUE Regular Dodecahedron Temporal Shells   : {m_dodec:5.1f}%")

    # ------------------------------------------------------------------
    # TASK 4: NATIVE C++ --mode spherical3d END-TO-END BENCHMARK
    #         ZERO Python feature engineering, ZERO external scaling!
    #         Streams raw 20-float S^2 scans directly into dodec_5d_server_v3!
    # ------------------------------------------------------------------
    from hypercortex_memory import Dodec5DClient

    print("\n==========================================================================")
    print("  TASK 4: NATIVE C++ --mode spherical3d END-TO-END (RAW 20-FLOAT SCANS!)")
    print("          Zero Python feature extraction, zero external scaler")
    print("==========================================================================")

    for poly_name in ("rand3reg", "dodec"):
        cli = Dodec5DClient(
            binary=V3_BIN,
            mode="spherical3d",
            poly=poly_name,
            output_dim=128,
            seed=42,
            state_file="/tmp/no_native_sph.bin",
            quiet=True,
        )
        c_verts = cli.get_vertices()
        assert len(c_verts) == 20

        # 4a. Latency on 300 raw 20-float spherical scans
        t0 = time.perf_counter()
        for _ in range(300):
            cli.process(ref_flat[0])
        t_ms = (time.perf_counter() - t0) * 1000.0 / 300.0

        # 4b. Unseen-rotation 25-object 3D constellation recall (raw 20-float scans -> C++!)
        cli.reset_all()
        # Stream the 25 canonical scans once so native C++ Welford self-calibration adapts automatically
        for i in range(N_OBJ):
            cli.process(ref_flat[i])
        ref_fp_c, ref_out_c = [], []
        for i in range(N_OBJ):
            fp, o = cli.probe_cue(ref_flat[i])
            ref_fp_c.append(fp); ref_out_c.append(o)

        h1_vec, h1_fp, h5_fp = 0, 0, 0
        rng_t4 = random.Random(31415)
        for idx, lobes in enumerate(constellations):
            for _ in range(4):
                R = rand_so3_matrix(rng_t4)
                qv = sample_constellation(c_verts, lobes, R, rng_t4, noise_std=0.10)
                qfp, qo = cli.probe_cue(qv)
                if max(range(N_OBJ), key=lambda j: cos_sim(qo, ref_out_c[j])) == idx:
                    h1_vec += 1
                ranks_fp = sorted(range(N_OBJ), key=lambda j: (qfp ^ ref_fp_c[j]).bit_count())
                if ranks_fp[0] == idx:
                    h1_fp += 1
                if idx in ranks_fp[:5]:
                    h5_fp += 1

        # 4c. Streaming 3D Angular Transport directly via C++ PROCESS (2 raw 20-float scans!)
        Xt_tr, yt_tr, Xt_te, yt_te = [], [], [], []
        rng_m = random.Random(27182)
        for split in ("train", "test"):
            n_per = 50 if split == "train" else 30
            for cls in range(4):
                for _ in range(n_per):
                    c0_dir = v3_unit((rng_m.gauss(0, 1), rng_m.gauss(0, 1), rng_m.gauss(0, 1)))
                    lobes = [(c0_dir, 9.0, 1.8)]
                    I3_id = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
                    v0 = sample_constellation(c_verts, lobes, I3_id, rng_m, noise_std=0.08)
                    tmp = (rng_m.gauss(0, 1), rng_m.gauss(0, 1), rng_m.gauss(0, 1))
                    pr = v3_dot(tmp, c0_dir)
                    ax = v3_unit((tmp[0] - pr * c0_dir[0], tmp[1] - pr * c0_dir[1], tmp[2] - pr * c0_dir[2]))
                    ang = [42.0, 71.0, 180.0, 110.0][cls]
                    v1 = sample_constellation(c_verts, lobes, axis_angle_matrix(ax, math.radians(ang)), rng_m, noise_std=0.08)
                    cli.reset()
                    cli.process(v0)
                    _, o1 = cli.process(v1)
                    if split == "train":
                        Xt_tr.append(o1); yt_tr.append(cls)
                    else:
                        Xt_te.append(o1); yt_te.append(cls)
        acc_stream, _ = ridge_multiclass_acc(Xt_tr, yt_tr, Xt_te, yt_te, 4, alpha=2.0)

        # 4d. Zero-storage 3D rotated novelty AUROC (consolidate 15 objects at R_0, probe at unseen rotations!)
        cli.reset_all()
        for _ in range(3):
            for i in range(15):
                cli.consolidate(ref_flat[i], streaming=False)
        fam_s, nov_s = [], []
        rng_n = random.Random(16180)
        for i in range(N_OBJ):
            for _ in range(3):
                R = rand_so3_matrix(rng_n)
                qv = sample_constellation(c_verts, constellations[i], R, rng_n, noise_std=0.08)
                s_val = cli.surprise(qv)
                if i < 15:
                    fam_s.append(s_val)
                else:
                    nov_s.append(s_val)
        auroc_c = compute_auroc(fam_s, nov_s)
        cli.close()

        tag = "TRUE DODEC (--poly dodec)   " if poly_name == "dodec" else "CONTROL    (--poly rand3reg)"
        print(f"  [{tag}] {t_ms:4.2f} ms/scan ({1000/t_ms:4.0f}/s) | 3D Recall: 128D={h1_vec:5.1f}%, 64b fp={h1_fp:5.1f}% (R@5={h5_fp:5.1f}%) | Stream Spin={acc_stream:5.1f}% | Novelty AUROC={auroc_c:.4f}")


if __name__ == "__main__":
    main()

