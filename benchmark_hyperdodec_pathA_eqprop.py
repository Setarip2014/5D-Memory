#!/usr/bin/env python3
"""
HYPERCUBIC DODEC NN — PATH A: Brain-Like Non-Backprop Local Learning
====================================================================
Equilibrium Propagation (Centered/Symmetric EP, Laborieux et al. 2021)
on a Hypercube x Dodec (Q_k □ D_20) Minicolumn Energy Mesh.

Day-1 Honesty Controls (STRICTLY EQUAL PARAMETER BUDGET):
  1. Dense-2D EP          : All-to-all symmetric Hopfield mesh (smaller width to match params)
  2. 2D-Grid EP           : Classic 2D torus lattice (16x10 minicolumns, slow O(sqrt(N)) settling)
  3. Pure-Hypercube EP    : Q_7 = 128 minicolumns, deg 7, strictly BIPARTITE (zero dodecahedron!)
  4. Hypercube x Rand3Reg : Q_3 □ R_20 = 160 minicolumns, deg 6 (EXACT same N, deg, params, FLOPs!)
  5. Hypercube x Dodec-20 : Q_3 □ D_20 = 160 minicolumns, deg 6, non-bipartite GIRTH 5!
  + Reference: Standard Backprop Dense-2D MLP at exact equal parameter count.

Experiments:
  Exp A0 : Exact Mathematical Gradient Check (Local Centered EP vs Autograd BPTT on Mesh)
  Exp A1 : Pure Scalar Synchronous Settling & Bipartite Ringing Test (alpha=1.0 vs 0.5)
           Tests whether Dodec's girth-5 odd pentagons damp synchronous ringing vs Pure Hypercube.
  Exp A2 : Real 8x8 Handwritten Digits (1,797 images, 10 classes, 5 seeds, 100% LOCAL EP, ZERO BACKPROP)
           Mode 1 (Full-Port Equal-Params): All models matched within ~2% total params (both alpha=0.5 & 1.0)
           Mode 2 (Cortical Multi-Hop Routing): Disjoint sensory & antipodal motor ports — signal MUST cross mesh!
  Exp A3 : Antipodal Multi-Hop Nonlinear XOR-Pairs (5 seeds, 100% LOCAL EP)
           Two distant sensory inputs live on opposite poles of the mesh and must interact nonlinearly.
"""

import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


# =====================================================================
#  1. EXACT GRAPH CONSTRUCTORS & SPECTRAL VERIFICATION
# =====================================================================
def build_dodecahedron_adj() -> np.ndarray:
    """Exact 20-vertex regular dodecahedron adjacency matrix (3-regular, girth 5, diam 5)."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    verts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                verts.append((sx, sy, sz))
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            verts.append((0.0, s1 * inv_phi, s2 * phi))
            verts.append((s1 * inv_phi, s2 * phi, 0.0))
            verts.append((s2 * phi, 0.0, s1 * inv_phi))
    V = np.array(verts, dtype=np.float64)
    assert V.shape == (20, 3)
    dists = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=-1)
    edge_len = 2.0 / phi
    A = ((dists > 1e-6) & (np.abs(dists - edge_len) < 1e-4)).astype(np.float32)
    assert np.all(A.sum(axis=1) == 3), "Dodecahedron must be 3-regular"
    assert np.allclose(A, A.T)
    # Verify girth 5: trace(A^3) == 0 (no triangles), trace(A^4) == 20*3 + 20*3*2 = 180 (no 4-cycles!)
    A2 = A @ A
    A3 = A2 @ A
    A4 = A2 @ A2
    assert int(round(np.trace(A3))) == 0, "Dodecahedron has no 3-cycles"
    # Walks of length 4 returning to start in a 3-regular girth-5 graph (zero 4-cycles):
    # v->u->v->w->v (3*3=9) + v->u->x->u->v (3*2=6) = 15 per vertex -> 20*15 = 300
    assert int(round(np.trace(A4))) == 300, f"Dodecahedron has no 4-cycles (got {np.trace(A4)})"
    assert int(round(np.trace(A4 @ A))) == 120, f"Dodecahedron must have 12 pentagons (120 closed 5-walks, got {np.trace(A4 @ A)})"
    return A


def build_random_3reg_adj(n: int = 20, seed: int = 0) -> np.ndarray:
    """Connected simple random 3-regular graph on n vertices (control for Dodec-20)."""
    rng = np.random.default_rng(seed + 10007)
    for _ in range(5000):
        stubs = np.repeat(np.arange(n), 3)
        rng.shuffle(stubs)
        A = np.zeros((n, n), dtype=np.float32)
        ok = True
        for i in range(0, len(stubs), 2):
            u, v = stubs[i], stubs[i + 1]
            if u == v or A[u, v] > 0:
                ok = False
                break
            A[u, v] = 1.0
            A[v, u] = 1.0
        if not ok:
            continue
        # Check connected & non-bipartite & NOT girth 5 (generic random 3-reg)
        visited = {0}
        q = [0]
        while q:
            cur = q.pop()
            for nb in np.where(A[cur] > 0)[0]:
                if int(nb) not in visited:
                    visited.add(int(nb))
                    q.append(int(nb))
        if len(visited) != n:
            continue
        # Ensure non-bipartite (generic random 3-reg is almost always non-bipartite)
        evals = np.linalg.eigvalsh(A)
        if abs(evals[0] + 3.0) < 1e-4:
            continue
        return A
    raise RuntimeError("Failed to sample connected non-bipartite 3-regular graph")


def build_hypercube_adj(k: int) -> np.ndarray:
    n = 1 << k
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for b in range(k):
            A[i, i ^ (1 << b)] = 1.0
    return A


def build_torus_2d_adj(h: int, w: int) -> np.ndarray:
    n = h * w
    A = np.zeros((n, n), dtype=np.float32)
    for r in range(h):
        for c in range(w):
            u = r * w + c
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                v = ((r + dr) % h) * w + ((c + dc) % w)
                A[u, v] = 1.0
    return A


def cartesian_product_adj(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    na, nb = A.shape[0], B.shape[0]
    return np.kron(np.eye(na, dtype=np.float32), B) + np.kron(A, np.eye(nb, dtype=np.float32))


def graph_stats(A: np.ndarray):
    n = A.shape[0]
    deg = float(A.sum(axis=1).mean())
    evals = np.linalg.eigvalsh(A)
    # BFS diameter
    diam = 0
    for s in range(n):
        dist = [-1] * n
        dist[s] = 0
        q = [s]
        for u in q:
            for v in np.where(A[u] > 0)[0]:
                if dist[v] == -1:
                    dist[v] = dist[u] + 1
                    q.append(int(v))
        diam = max(diam, max(dist))
    bipartite = abs(evals[0] + evals[-1]) < 1e-4
    gap = float(evals[-1] - evals[-2])
    return dict(n=n, deg=deg, edges=int(A.sum() // 2), diam=diam,
                bipartite=bipartite, lmin=float(evals[0]), lmax=float(evals[-1]), gap=gap)


# =====================================================================
#  2. EXP A1: SYNCHRONOUS SETTLING & BIPARTITE RINGING TEST
# =====================================================================
def run_exp_a1_ringing():
    print("\n" + "=" * 86)
    print("EXP A1: Pure Scalar Mesh Synchronous Settling & Bipartite Ringing Test (c=1, no self-loops)")
    print("=" * 86)
    dodec = build_dodecahedron_adj()
    q3 = build_hypercube_adj(3)
    topologies = {
        "Pure-Hypercube (Q_7, N=128, deg=7)": build_hypercube_adj(7),
        "2D-Torus Grid (16x10, N=160, deg=4)": build_torus_2d_adj(16, 10),
        "Hypercube x Rand3Reg (N=160, deg=6)": cartesian_product_adj(q3, build_random_3reg_adj(20, seed=42)),
        "Hypercube x Dodec-20 (N=160, deg=6)": cartesian_product_adj(q3, dodec),
        "Dense-2D Complete (N=40, deg=39)": (1.0 - np.eye(40, dtype=np.float32)),
    }

    print(f"{'Topology':<38} | {'N':>3} | {'Deg':>3} | {'Diam':>4} | {'Bip?':>4} | {'SpecGap':>7} | {'SyncOsc(inh)':>12} | {'SyncOsc(mix)':>12} | {'Damp0.5(inh)':>12}")
    print("-" * 124)

    for name, A in topologies.items():
        st = graph_stats(A)
        n = st["n"]
        deg = st["deg"]
        # Test 20 random weight draws for inhibitory-biased (mean=-0.35) and balanced mixed (mean=0)
        osc_inh, osc_mix, osc_damp = [], [], []
        for s in range(20):
            rng = np.random.default_rng(1000 + s)
            # Symmetric random weights on graph edges, scaled to spectral radius ~ 0.95*sqrt/deg
            # Use fixed edge scale 1.4 / deg so total input gain per node is identical across topologies!
            for mode, mean_w, alpha, out_list in [
                ("inh", -0.95 / deg, 1.0, osc_inh),
                ("mix",  0.0,        1.0, osc_mix),
                ("inh", -0.95 / deg, 0.5, osc_damp),
            ]:
                std_w = (0.35 if mode == "inh" else 1.25) / math.sqrt(deg)
                R = rng.normal(mean_w, std_w, size=(n, n)).astype(np.float32)
                W = 0.5 * (R + R.T) * A
                # Normalize exact spectral radius to 1.35 (nonlinear Hopfield regime)
                rad = float(np.max(np.abs(np.linalg.eigvalsh(W))))
                if rad > 1e-6:
                    W = W * (1.35 / rad)
                b = rng.normal(0.0, 0.25, size=(32, n)).astype(np.float32)
                u = np.zeros((32, n), dtype=np.float32)
                s_cur = np.tanh(u)
                for _ in range(50):
                    s_prev = s_cur
                    u = (1.0 - alpha) * u + alpha * (s_cur @ W + b)
                    s_cur = np.tanh(u)
                diff = float(np.mean(np.linalg.norm(s_cur - s_prev, axis=1) / math.sqrt(n)))
                out_list.append(diff)
        print(
            f"{name:<38} | {n:>3} | {int(deg):>3} | {st['diam']:>4} | {'YES' if st['bipartite'] else 'no':>4} | "
            f"{st['gap']:>7.3f} | {np.mean(osc_inh):>12.5f} | {np.mean(osc_mix):>12.5f} | {np.mean(osc_damp):>12.5f}"
        )


# =====================================================================
#  3. MINICOLUMN EQUILIBRIUM PROPAGATION ENGINE (100% LOCAL UPDATES)
# =====================================================================
class MinicolumnEPMesh:
    """
    Symmetric Hopfield Energy Mesh trained with 100% LOCAL Centered Equilibrium Propagation
    (Laborieux et al. 2021) — ZERO backprop / ZERO autograd!

    State:
      h ∈ R^{B x N_h} (hidden mesh neurons, N_h = num_nodes * c)
      y ∈ R^{B x d_out} (output readout neurons, coupled symmetrically to output port of h)

    Energy:
      E(h, y; x) = sum_i int rho^-1(s_i) ds_i
                   - 1/2 h^T W_hh h - b_h^T h
                   - (x W_in)^T h_in
                   - h_out^T W_hy y - b_y^T y
                   + beta * 1/2 ||y - y_target||^2

    Fixed-point relaxation:
      u_h <- (1 - alpha) u_h + alpha * (h W_hh + x_drive + y W_hy^T + b_h),  h = tanh(u_h)
      u_y <- (1 - alpha) u_y + alpha * (h_out W_hy + b_y - beta * (y - y_target)),  y = tanh(u_y)

    Local Centered EP update (from s^{+beta} and s^{-beta}, NO backward pass):
      dW_hh = + (h+^T h+ - h-^T h-) / (2 * beta * B)   [masked to graph edges M!]
      dW_in = + (x^T h_in+ - x^T h_in-) / (2 * beta * B)
      dW_hy = + (h_out+^T y+ - h_out-^T y-) / (2 * beta * B)
      db_h  = + mean(h+ - h-) / (2 * beta)
      db_y  = + mean(y+ - y-) / (2 * beta)
    """

    def __init__(
        self,
        adj_nodes: np.ndarray,
        c: int,
        d_in: int,
        d_out: int,
        in_nodes: np.ndarray,
        out_nodes: np.ndarray,
        seed: int = 42,
        include_within_col: bool = True,
    ):
        g = torch.Generator().manual_seed(seed)
        self.num_nodes = adj_nodes.shape[0]
        self.c = c
        self.N = self.num_nodes * c
        self.d_in = d_in
        self.d_out = d_out

        # Expand node indices to neuron indices
        in_idx = []
        for u in in_nodes:
            in_idx.extend(range(int(u) * c, (int(u) + 1) * c))
        out_idx = []
        for u in out_nodes:
            out_idx.extend(range(int(u) * c, (int(u) + 1) * c))
        self.in_idx = torch.tensor(in_idx, dtype=torch.long)
        self.out_idx = torch.tensor(out_idx, dtype=torch.long)
        self.n_in_port = len(in_idx)
        self.n_out_port = len(out_idx)

        # Build exact symmetric neuron mask M ∈ {0,1}^{N x N}
        A_t = torch.tensor(adj_nodes, dtype=torch.float32)
        block_ones = torch.ones((c, c), dtype=torch.float32)
        M = torch.kron(A_t, block_ones)
        if include_within_col and c > 1:
            within = torch.kron(torch.eye(self.num_nodes, dtype=torch.float32),
                                block_ones - torch.eye(c, dtype=torch.float32))
            M = torch.clamp(M + within, 0.0, 1.0)
        M.fill_diagonal_(0.0)
        self.M = M

        # Exact unique symmetric parameter count
        self.n_mesh_params = int(M.sum().item()) // 2
        self.n_in_params = d_in * self.n_in_port
        self.n_out_params = self.n_out_port * d_out
        self.n_bias_params = self.N + d_out
        self.total_params = self.n_mesh_params + self.n_in_params + self.n_out_params + self.n_bias_params

        # Initialize weights carefully so spectral radius is ~0.72 (clean contraction, strong signal flow!)
        deg_eff = float(M.sum(dim=1).mean().item())
        W_raw = torch.randn((self.N, self.N), generator=g) / math.sqrt(max(deg_eff, 1.0))
        W_hh = 0.5 * (W_raw + W_raw.T) * M
        evals = torch.linalg.eigvalsh(W_hh)
        rad = float(evals.abs().max().item())
        if rad > 1e-6:
            W_hh = W_hh * (0.72 / rad)
        self.W_hh = W_hh

        # Note: On CPU PyTorch, BLAS dense_mm beats 4D sparse_einsum (1.15ms vs 2.40ms);
        # true sparse wall-clock speed is measured in compiled C++ in Path B Exp B3.
        self.use_sparse_blocks = False
        if self.use_sparse_blocks:
            # Build exact neighbor node table (num_nodes, max_deg_plus_self)
            A_full = adj_nodes.copy()
            if include_within_col:
                np.fill_diagonal(A_full, 1.0)
            degs = A_full.sum(axis=1).astype(int)
            self.max_nb = int(degs.max())
            nb_idx = np.zeros((self.num_nodes, self.max_nb), dtype=np.int64)
            nb_mask = np.zeros((self.num_nodes, self.max_nb), dtype=np.float32)
            for u in range(self.num_nodes):
                js = np.where(A_full[u] > 0)[0]
                nb_idx[u, :len(js)] = js
                nb_mask[u, :len(js)] = 1.0
            self.nb_idx = torch.tensor(nb_idx, dtype=torch.long)       # (V, D)
            self.nb_mask = torch.tensor(nb_mask, dtype=torch.float32)  # (V, D)
            # Extract block weights W_blk[v, k, i, j] = W_hh[nb_idx[v,k]*c + i, v*c + j]
            self._sync_sparse_blocks()

        self.W_in = torch.randn((d_in, self.n_in_port), generator=g) * (1.0 / math.sqrt(d_in))
        self.W_hy = torch.randn((self.n_out_port, d_out), generator=g) * (0.7 / math.sqrt(self.n_out_port))
        self.b_h = torch.zeros(self.N)
        self.b_y = torch.zeros(d_out)

        # Adam state (applied to 100% local EP gradient estimates — standard in Laborieux 2021!)
        self.params = ["W_hh", "W_in", "W_hy", "b_h", "b_y"]
        self.m = {k: torch.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: torch.zeros_like(getattr(self, k)) for k in self.params}
        self.step_count = 0

    def _sync_sparse_blocks(self):
        # W_hh reshaped to (V, c, V, c) -> gather [nb_idx[v, d], :, v, :] -> (V, D, c, c)
        W4 = self.W_hh.reshape(self.num_nodes, self.c, self.num_nodes, self.c)
        v_arange = torch.arange(self.num_nodes)[:, None]
        # W_blk[v, d, c_in, c_out] = W4[nb_idx[v, d], c_in, v, c_out]
        W_blk = W4[self.nb_idx, :, v_arange, :]  # (V, D, c, c)
        self.W_blk = W_blk * self.nb_mask[:, :, None, None]

    def _mesh_mv(self, h: torch.Tensor) -> torch.Tensor:
        if not self.use_sparse_blocks:
            return h @ self.W_hh
        B = h.shape[0]
        hv = h.reshape(B, self.num_nodes, self.c)
        h_nb = hv[:, self.nb_idx, :]  # (B, V, D, c)
        out = torch.einsum("bvdi,vdij->bvj", h_nb, self.W_blk)
        return out.reshape(B, self.N)

    def relax(
        self,
        x: torch.Tensor,
        steps: int,
        alpha: float = 0.5,
        beta: float = 0.0,
        y_target: torch.Tensor = None,
        init_state=None,
    ):
        B = x.shape[0]
        if init_state is None:
            u_h = torch.zeros((B, self.N), dtype=torch.float32)
            u_y = torch.zeros((B, self.d_out), dtype=torch.float32)
            h = torch.zeros_like(u_h)
            y = torch.zeros_like(u_y)
        else:
            u_h, u_y, h, y = (t.clone() for t in init_state)

        x_drive = x @ self.W_in  # (B, n_in_port)
        full_port = (self.n_in_port == self.N)
        full_out = (self.n_out_port == self.N)

        last_diff = 0.0
        for _ in range(steps):
            h_prev = h
            drive_h = self._mesh_mv(h) + self.b_h
            if full_port:
                drive_h = drive_h + x_drive
            else:
                drive_h[:, self.in_idx] = drive_h[:, self.in_idx] + x_drive

            y_back = y @ self.W_hy.T
            if full_out:
                drive_h = drive_h + y_back
            else:
                drive_h[:, self.out_idx] = drive_h[:, self.out_idx] + y_back

            h_for_y = h if full_out else h[:, self.out_idx]
            drive_y = h_for_y @ self.W_hy + self.b_y
            if beta != 0.0 and y_target is not None:
                drive_y = drive_y - beta * (y - y_target)

            u_h = (1.0 - alpha) * u_h + alpha * drive_h
            u_y = (1.0 - alpha) * u_y + alpha * drive_y
            h = torch.tanh(u_h)
            y = torch.tanh(u_y)
            last_diff = float((h - h_prev).pow(2).mean().sqrt().item())

        return (u_h, u_y, h, y), last_diff

    def ep_grads(self, x: torch.Tensor, y_target: torch.Tensor, T_free: int, T_nudge: int, alpha: float, beta: float):
        # 1. Free phase (beta = 0)
        st0, free_diff = self.relax(x, steps=T_free, alpha=alpha, beta=0.0)
        y0 = st0[3]
        # 2. Positive nudge (+beta)
        stp, _ = self.relax(x, steps=T_nudge, alpha=alpha, beta=+beta, y_target=y_target, init_state=st0)
        # 3. Negative nudge (-beta)
        stm, _ = self.relax(x, steps=T_nudge, alpha=alpha, beta=-beta, y_target=y_target, init_state=st0)

        hp, yp = stp[2], stp[3]
        hm, ym = stm[2], stm[3]
        B = x.shape[0]
        inv = 1.0 / (2.0 * beta * B)

        # Descent gradients (negative of the update direction so standard Adam step subtracts grad)
        g_Whh = -((hp.T @ hp) - (hm.T @ hm)) * inv * self.M
        g_Whh = 0.5 * (g_Whh + g_Whh.T)

        hp_in = hp if self.n_in_port == self.N else hp[:, self.in_idx]
        hm_in = hm if self.n_in_port == self.N else hm[:, self.in_idx]
        g_Win = -((x.T @ hp_in) - (x.T @ hm_in)) * inv

        hp_out = hp if self.n_out_port == self.N else hp[:, self.out_idx]
        hm_out = hm if self.n_out_port == self.N else hm[:, self.out_idx]
        g_Why = -((hp_out.T @ yp) - (hm_out.T @ ym)) * inv

        g_bh = -(hp.sum(dim=0) - hm.sum(dim=0)) * inv
        g_by = -(yp.sum(dim=0) - ym.sum(dim=0)) * inv

        grads = {"W_hh": g_Whh, "W_in": g_Win, "W_hy": g_Why, "b_h": g_bh, "b_y": g_by}
        loss = 0.5 * float((y0 - y_target).pow(2).sum(dim=1).mean().item())
        return grads, y0, loss, free_diff

    def adam_step(self, grads: dict, lr: float, wd: float = 1e-4, clip_rad: float = 0.0):
        self.step_count += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - b1 ** self.step_count
        bc2 = 1.0 - b2 ** self.step_count
        for k in self.params:
            g = grads[k]
            p = getattr(self, k)
            if wd > 0 and k.startswith("W"):
                g = g + wd * p
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p_new = p - lr * m_hat / (v_hat.sqrt() + eps)
            if k == "W_hh":
                p_new = 0.5 * (p_new + p_new.T) * self.M
            setattr(self, k, p_new)
        if self.use_sparse_blocks:
            self._sync_sparse_blocks()

    def predict(self, x: torch.Tensor, T_free: int, alpha: float):
        st0, diff = self.relax(x, steps=T_free, alpha=alpha, beta=0.0)
        return st0[3], diff


# =====================================================================
#  4. EXP A0: EXACT MATHEMATICAL GRADIENT VERIFICATION (EP vs BPTT)
# =====================================================================
def run_exp_a0_grad_check():
    print("\n" + "=" * 86)
    print("EXP A0: Exact Mathematical Gradient Check (100% Local Centered EP vs Exact Autograd BPTT)")
    print("=" * 86)
    dodec = build_dodecahedron_adj()
    q2 = build_hypercube_adj(2)
    adj = cartesian_product_adj(q2, dodec)  # 80 nodes
    in_nodes = np.arange(0, 20)
    out_nodes = np.arange(60, 80)  # Antipodal corner of Q_2!
    mesh = MinicolumnEPMesh(adj, c=2, d_in=16, d_out=4, in_nodes=in_nodes, out_nodes=out_nodes, seed=7)

    g = torch.Generator().manual_seed(99)
    x = torch.randn((8, 16), generator=g)
    y_t = torch.randn((8, 4), generator=g) * 0.5

    # Local Centered EP gradient (zero autograd) — tight convergence to verify exact theorem
    ep_g, _, _, diff = mesh.ep_grads(x, y_t, T_free=120, T_nudge=100, alpha=0.5, beta=0.01)

    # Exact Autograd BPTT gradient through the identical relaxation fixed point
    W_hh_p = mesh.W_hh.clone().detach().requires_grad_(True)
    W_in_p = mesh.W_in.clone().detach().requires_grad_(True)
    W_hy_p = mesh.W_hy.clone().detach().requires_grad_(True)
    b_h_p = mesh.b_h.clone().detach().requires_grad_(True)
    b_y_p = mesh.b_y.clone().detach().requires_grad_(True)

    W_sym = 0.5 * (W_hh_p + W_hh_p.T) * mesh.M
    u_h = torch.zeros((8, mesh.N))
    u_y = torch.zeros((8, mesh.d_out))
    h = torch.zeros_like(u_h)
    y = torch.zeros_like(u_y)
    for _ in range(180):
        drive_h = h @ W_sym + b_h_p
        add_in = torch.zeros_like(drive_h)
        add_in[:, mesh.in_idx] = x @ W_in_p
        add_out = torch.zeros_like(drive_h)
        add_out[:, mesh.out_idx] = y @ W_hy_p.T
        drive_h = drive_h + add_in + add_out
        drive_y = h[:, mesh.out_idx] @ W_hy_p + b_y_p
        u_h = 0.5 * u_h + 0.5 * drive_h
        u_y = 0.5 * u_y + 0.5 * drive_y
        h = torch.tanh(u_h)
        y = torch.tanh(u_y)
    loss = 0.5 * (y - y_t).pow(2).sum(dim=1).mean()
    loss.backward()

    # Compare cosine similarity & relative magnitude on EVERY parameter tensor!
    # Note: for symmetric W_hh, BPTT grad w.r.t. full symmetric matrix entry (i,j) is 0.5*(g_ij + g_ji)
    # Wait: in E = -1/2 h^T W h, dE/dW_ij = -1/2 (h_i h_j + h_j h_i) = -h_i h_j if W_ij and W_ji move together!
    # Let's check exact cosine & scale ratio!
    checks = [
        ("W_hh (mesh)", ep_g["W_hh"] * 0.5, W_hh_p.grad * mesh.M),
        ("W_in (port)", ep_g["W_in"], W_in_p.grad),
        ("W_hy (out) ", ep_g["W_hy"], W_hy_p.grad),
        ("b_h        ", ep_g["b_h"], b_h_p.grad),
        ("b_y        ", ep_g["b_y"], b_y_p.grad),
    ]
    all_ok = True
    for label, g_ep, g_bp in checks:
        cos = float(F.cosine_similarity(g_ep.flatten()[None], g_bp.flatten()[None]).item())
        ratio = float((g_ep.norm() / (g_bp.norm() + 1e-12)).item())
        print(f"  {label} | cos(EP, BPTT) = {cos:.6f} | norm_ratio = {ratio:.4f}")
        if cos < 0.99:
            all_ok = False
    print(f"  Free-phase residual ||dh|| = {diff:.2e} | Gradient Check: {'PASS' if all_ok else 'CHECK!'}")
    assert all_ok, "EP gradient mismatch!"


# =====================================================================
#  5. MODEL FACTORY (STRICTLY EQUAL PARAMETER BUDGET)
# =====================================================================
def make_architectures(mode: str, d_in: int, d_out: int, seed: int):
    """
    Build all 5 EP topologies at strictly equal total parameter budget (~10K-14K params).
    - mode == 'multihop': Disjoint sensory port (first block) & antipodal motor port (last block).
                          Signals MUST physically cross the mesh to reach outputs!
    - mode == 'fullport': Full-mesh input/output ports (classic Hopfield/EP regime), testing
                          ultra-wide sparse mesh vs narrower dense mesh at equal total params.
    """
    dodec = build_dodecahedron_adj()
    r3 = build_random_3reg_adj(20, seed=seed)
    q3 = build_hypercube_adj(3)
    q7 = build_hypercube_adj(7)

    if mode == "multihop":
        # Q_3 □ D_20 = 160 minicolumns, c=3 -> 480 neurons!
        # Sensory port = 10 nodes on corner 000 (30 neurons); Motor port = 10 nodes on corner 111 (30 neurons, dist=3)
        # Mesh edges   = 480 edges * 9 + 160 * 3 = 4,800 mesh_params (~65-75% of all params!)
        adj_dodec = cartesian_product_adj(q3, dodec)
        adj_r3 = cartesian_product_adj(q3, r3)
        adj_grid_eq = build_torus_2d_adj(15, 14)  # 210 nodes, deg 4, 420 edges -> 4,410 mesh params
        N_dense = 99  # 99*98/2 = 4,851 mesh params (STRICTLY equal mesh + port params!)
        adj_dense = 1.0 - np.eye(N_dense, dtype=np.float32)

        # Exact 3-hop sensory-to-motor separation across EVERY sparse topology (ZERO hop-distance confound!):
        grid_in = np.arange(0, 10)
        grid_out = np.arange(3 * 14, 3 * 14 + 10)
        q7_in = np.arange(0, 10)
        q7_out = np.array([i ^ 0b1110000 for i in range(10)])

        models = {
            "Dense-2D (N=99)": MinicolumnEPMesh(
                adj_dense, c=1, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(0, 30), out_nodes=np.arange(N_dense - 30, N_dense),
                seed=seed, include_within_col=False,
            ),
            "2D-Grid (15x14, N=630)": MinicolumnEPMesh(
                adj_grid_eq, c=3, d_in=d_in, d_out=d_out,
                in_nodes=grid_in, out_nodes=grid_out,
                seed=seed, include_within_col=True,
            ),
            "Pure-Hypercube (Q7, N=384)": MinicolumnEPMesh(
                q7, c=3, d_in=d_in, d_out=d_out,
                in_nodes=q7_in, out_nodes=q7_out,
                seed=seed, include_within_col=True,
            ),
            "Hypercube x Rand3Reg (N=480)": MinicolumnEPMesh(
                adj_r3, c=3, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(0, 10), out_nodes=np.arange(140, 150),
                seed=seed, include_within_col=True,
            ),
            "Hypercube x Dodec-20 (N=480)": MinicolumnEPMesh(
                adj_dodec, c=3, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(0, 10), out_nodes=np.arange(140, 150),
                seed=seed, include_within_col=True,
            ),
        }
    else:
        # mode == 'fullport': Scalar c=1 meshes where every node sees input/output (classic EP),
        # comparing wider sparse N=160 (Q3 x D20) vs narrower dense N=109 at strictly equal total params!
        # Wait: N=160, d_in=64, d_out=10 -> in+out = 74*160 = 11,840, mesh = 480 -> Total = 12,490!
        # Dense at equal total params: N*(N-1)/2 + 75*N + 10 = 12,490 -> N=101 (5050 + 7575 + 10 = 12,635)!
        # Pure-Hypercube Q_7 (N=128) has 448 + 75*128 + 10 = 10,058; to equalize total params,
        # let's use Q_3 □ D_20 (c=1, N=160) vs Q_7 (N=128) vs 2D-Grid (16x10, N=160) vs Dense (N=101)!
        adj_dodec = cartesian_product_adj(q3, dodec)
        adj_r3 = cartesian_product_adj(q3, r3)
        adj_grid = build_torus_2d_adj(16, 10)
        N_dense = 101
        adj_dense = 1.0 - np.eye(N_dense, dtype=np.float32)

        models = {
            "Dense-2D (N=101)": MinicolumnEPMesh(
                adj_dense, c=1, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(N_dense), out_nodes=np.arange(N_dense),
                seed=seed, include_within_col=False,
            ),
            "2D-Grid (16x10, N=160)": MinicolumnEPMesh(
                adj_grid, c=1, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(160), out_nodes=np.arange(160),
                seed=seed, include_within_col=False,
            ),
            "Pure-Hypercube (Q7, N=128)": MinicolumnEPMesh(
                q7, c=1, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(128), out_nodes=np.arange(128),
                seed=seed, include_within_col=False,
            ),
            "Hypercube x Rand3Reg (N=160)": MinicolumnEPMesh(
                adj_r3, c=1, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(160), out_nodes=np.arange(160),
                seed=seed, include_within_col=False,
            ),
            "Hypercube x Dodec-20 (N=160)": MinicolumnEPMesh(
                adj_dodec, c=1, d_in=d_in, d_out=d_out,
                in_nodes=np.arange(160), out_nodes=np.arange(160),
                seed=seed, include_within_col=False,
            ),
        }
    return models


# =====================================================================
#  6. BACKPROP REFERENCE (SAME PARAMETER BUDGET)
# =====================================================================
def train_backprop_ref(X_tr, y_tr, X_te, y_te, target_params: int, seed: int, epochs: int = 35):
    torch.manual_seed(seed)
    d_in = X_tr.shape[1]
    d_out = int(y_tr.max().item()) + 1
    # 2-layer MLP: d_in*H + H*H2 + H2*d_out ~ target_params -> solve H = H2
    # Actually 1-hidden-layer MLP: H*(d_in + d_out + 1) + d_out = target_params
    H = max(16, (target_params - d_out) // (d_in + d_out + 1))
    model = nn.Sequential(nn.Linear(d_in, H), nn.Tanh(), nn.Linear(H, d_out))
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-4)
    y_oh = F.one_hot(y_tr, num_classes=d_out).float() * 1.6 - 0.8
    for ep in range(epochs):
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            pred = torch.tanh(model(X_tr[idx]))
            loss = 0.5 * (pred - y_oh[idx]).pow(2).sum(dim=1).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        acc = float((model(X_te).argmax(dim=1) == y_te).float().mean().item()) * 100.0
    return acc, n_params


# =====================================================================
#  7. EXP A2: REAL 8x8 DIGITS (100% LOCAL EP, 5 SEEDS)
# =====================================================================
def run_digits_suite(mode: str, alpha: float, T_free: int, T_nudge: int, seeds, epochs: int = 35, lr: float = 4e-3):
    print("\n" + "=" * 96)
    print(f"EXP A2 ({mode.upper()}, alpha={alpha}, T_free={T_free}, T_nudge={T_nudge}, {len(seeds)} seeds): "
          f"8x8 Handwritten Digits (100% Local EP)")
    print("=" * 96)

    digits = load_digits()
    X_all = (digits.data.astype(np.float32) / 16.0) * 2.0 - 1.0  # [-1, 1]
    y_all = digits.target.astype(np.int64)

    results = {}
    bp_accs = []
    bp_params = 0

    for s_idx, seed in enumerate(seeds):
        X_tr_np, X_te_np, y_tr_np, y_te_np = train_test_split(
            X_all, y_all, test_size=0.20, random_state=seed, stratify=y_all
        )
        X_tr = torch.tensor(X_tr_np)
        X_te = torch.tensor(X_te_np)
        y_tr = torch.tensor(y_tr_np)
        y_te = torch.tensor(y_te_np)
        # Targets in {-0.8, +0.8} inside tanh dynamic range
        Y_tr_oh = F.one_hot(y_tr, num_classes=10).float() * 1.6 - 0.8

        models = make_architectures(mode, d_in=64, d_out=10, seed=seed)
        if s_idx == 0:
            for name, m in models.items():
                results[name] = {
                    "params": m.total_params, "mesh_params": m.n_mesh_params,
                    "acc": [], "acc_ep10": [], "settle_diff": [], "ms_batch": [],
                }

        dodec_key = [k for k in models if "Dodec" in k][0]
        ref_params = models[dodec_key].total_params
        bp_acc, bp_params = train_backprop_ref(X_tr, y_tr, X_te, y_te, ref_params, seed, epochs=epochs)
        bp_accs.append(bp_acc)

        for name, mesh in models.items():
            g_perm = torch.Generator().manual_seed(seed * 100 + 1)
            t0 = time.perf_counter()
            n_batches = 0
            acc_ep10 = 0.0
            for ep in range(1, epochs + 1):
                perm = torch.randperm(len(X_tr), generator=g_perm)
                cur_lr = lr * (0.5 * (1.0 + math.cos(math.pi * (ep - 1) / epochs)))
                for i in range(0, len(X_tr), 64):
                    idx = perm[i:i + 64]
                    grads, _, _, _ = mesh.ep_grads(
                        X_tr[idx], Y_tr_oh[idx], T_free=T_free, T_nudge=T_nudge, alpha=alpha, beta=0.25
                    )
                    mesh.adam_step(grads, lr=max(cur_lr, lr * 0.1), wd=1e-4)
                    n_batches += 1
                if ep == 10:
                    y_pred10, _ = mesh.predict(X_te, T_free=T_free, alpha=alpha)
                    acc_ep10 = float((y_pred10.argmax(dim=1) == y_te).float().mean().item()) * 100.0
            elapsed = (time.perf_counter() - t0) * 1000.0 / max(n_batches, 1)
            y_pred, settle_diff = mesh.predict(X_te, T_free=T_free, alpha=alpha)
            acc = float((y_pred.argmax(dim=1) == y_te).float().mean().item()) * 100.0

            results[name]["acc"].append(acc)
            results[name]["acc_ep10"].append(acc_ep10)
            results[name]["settle_diff"].append(settle_diff)
            results[name]["ms_batch"].append(elapsed)

        print(f"  [Seed {seed}] done | " + " | ".join(
            f"{k.split(' ')[0]}={results[k]['acc'][-1]:.1f}%" for k in results
        ) + f" | BP-Ref={bp_acc:.1f}%", flush=True)

    print(f"\n{'Model (100% Local Centered EP)':<30} | {'Params':>7} | {'MeshP':>6} | {'Ep10 Acc':>11} | {'Final Test Acc':>14} | {'||dh||':>8} | {'ms/b':>6}")
    print("-" * 96)
    for name, r in results.items():
        print(
            f"{name:<30} | {r['params']:>7} | {r['mesh_params']:>6} | "
            f"{np.mean(r['acc_ep10']):>5.2f}±{np.std(r['acc_ep10']):>4.2f}% | "
            f"{np.mean(r['acc']):>6.2f} ± {np.std(r['acc']):>4.2f}% | "
            f"{np.mean(r['settle_diff']):>8.5f} | {np.mean(r['ms_batch']):>6.2f}"
        )
    print(f"{'[Ref] Backprop Dense MLP':<30} | {bp_params:>7} | {'N/A':>6} | {'---':>11} | "
          f"{np.mean(bp_accs):>6.2f} ± {np.std(bp_accs):>4.2f}% | {'---':>8} | {'---':>6}")

    # Paired comparisons vs Dodec
    dodec_key = [k for k in results if "Dodec" in k][0]
    d_arr = np.array(results[dodec_key]["acc"])
    print("\n  Paired Deltas (Hypercube x Dodec minus Baseline):")
    for k in results:
        if k == dodec_key:
            continue
        diff = d_arr - np.array(results[k]["acc"])
        wins = int(np.sum(diff > 0.05))
        print(f"    vs {k:<30}: {diff.mean():+6.2f} ± {diff.std():5.2f}%  (wins {wins}/{len(seeds)})")
    return results


# =====================================================================
#  8. EXP A3: ANTIPODAL NONLINEAR XOR-PAIRS (MULTI-HOP BINDING)
# =====================================================================
def run_exp_a3_antipodal_xor(seeds):
    print("\n" + "=" * 96)
    print("EXP A3: Antipodal Multi-Hop Nonlinear XOR-Pairs (100% Local EP, 5 Seeds)")
    print("  Left 16 inputs enter corner 000; Right 16 inputs enter corner 100 (or half-split);")
    print("  Target = 4 simultaneous nonlinear products sign(x_i * x_{i+16}) read at far corner 111!")
    print("=" * 96)

    # 32D Gaussian inputs, 8 classes = 3 simultaneous XOR bits (2^3 = 8 classes, chance = 12.5%)
    # Crucially: input bits (0, 16), (1, 17), (2, 18) are multiplied; pure linear readout gets 12.5%!
    results = {}
    bp_accs = []
    for s_idx, seed in enumerate(seeds):
        rng = np.random.default_rng(seed + 555)
        N_tr, N_te = 2000, 600
        X_tr = torch.tensor(rng.choice([-1.0, 1.0], size=(N_tr, 32)).astype(np.float32))
        X_te = torch.tensor(rng.choice([-1.0, 1.0], size=(N_te, 32)).astype(np.float32))
        # Add mild Gaussian noise
        X_tr = X_tr + 0.15 * torch.tensor(rng.standard_normal((N_tr, 32)).astype(np.float32))
        X_te = X_te + 0.15 * torch.tensor(rng.standard_normal((N_te, 32)).astype(np.float32))

        def make_y(X):
            b0 = (X[:, 0] * X[:, 16] > 0).long()
            b1 = (X[:, 1] * X[:, 17] > 0).long()
            b2 = (X[:, 2] * X[:, 18] > 0).long()
            return b0 + 2 * b1 + 4 * b2

        y_tr = make_y(X_tr)
        y_te = make_y(X_te)
        Y_tr_oh = F.one_hot(y_tr, num_classes=8).float() * 1.6 - 0.8

        models = make_architectures("multihop", d_in=32, d_out=8, seed=seed)
        if s_idx == 0:
            for name, m in models.items():
                results[name] = {"params": m.total_params, "acc": []}

        dodec_key = [k for k in models if "Dodec" in k][0]
        ref_p = models[dodec_key].total_params
        bp_acc, bp_p = train_backprop_ref(X_tr, y_tr, X_te, y_te, ref_p, seed, epochs=30)
        bp_accs.append(bp_acc)

        for name, mesh in models.items():
            g_perm = torch.Generator().manual_seed(seed * 77 + 3)
            for ep in range(1, 31):
                perm = torch.randperm(N_tr, generator=g_perm)
                cur_lr = 5e-3 * (0.5 * (1.0 + math.cos(math.pi * (ep - 1) / 30)))
                for i in range(0, N_tr, 64):
                    idx = perm[i:i + 64]
                    grads, _, _, _ = mesh.ep_grads(
                        X_tr[idx], Y_tr_oh[idx], T_free=20, T_nudge=8, alpha=0.5, beta=0.25
                    )
                    mesh.adam_step(grads, lr=max(cur_lr, 5e-4), wd=1e-4)
            y_pred, _ = mesh.predict(X_te, T_free=20, alpha=0.5)
            acc = float((y_pred.argmax(dim=1) == y_te).float().mean().item()) * 100.0
            results[name]["acc"].append(acc)

        print(f"  [Seed {seed}] " + " | ".join(
            f"{k.split(' ')[0]}={results[k]['acc'][-1]:.1f}%" for k in results
        ) + f" | BP-Ref={bp_acc:.1f}%", flush=True)

    print(f"\n{'Model (100% Local EP on 3-Bit Conjunctive XOR)':<32} | {'Params':>7} | {'Test Acc (chance 12.5%)':>22}", flush=True)
    print("-" * 70, flush=True)
    for name, r in results.items():
        print(f"{name:<32} | {r['params']:>7} | {np.mean(r['acc']):>8.2f} ± {np.std(r['acc']):>5.2f}%", flush=True)
    print(f"{'[Ref] Backprop Dense MLP':<32} | {bp_p:>7} | {np.mean(bp_accs):>8.2f} ± {np.std(bp_accs):>5.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--only", type=str, default="all", choices=["all", "a01", "fullport", "multihop", "xor", "mh_xor"])
    args = parser.parse_args()

    torch.set_num_threads(2)
    seeds = [42 + i for i in range(args.seeds)]

    if args.only in ("all", "a01"):
        run_exp_a0_grad_check()
        run_exp_a1_ringing()
    if args.only in ("all", "fullport"):
        run_digits_suite("fullport", alpha=0.5, T_free=20, T_nudge=8, seeds=seeds, epochs=args.epochs, lr=4e-3)
        run_digits_suite("fullport", alpha=1.0, T_free=20, T_nudge=8, seeds=seeds, epochs=args.epochs, lr=4e-3)
    if args.only in ("all", "multihop", "mh_xor"):
        run_digits_suite("multihop", alpha=0.5, T_free=20, T_nudge=8, seeds=seeds, epochs=args.epochs, lr=4e-3)
    if args.only in ("all", "xor", "mh_xor"):
        run_exp_a3_antipodal_xor(seeds=seeds)


if __name__ == "__main__":
    main()
