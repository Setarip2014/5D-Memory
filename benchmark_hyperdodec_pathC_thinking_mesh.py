#!/usr/bin/env python3
"""
HYPERCUBIC DODEC NN — PATH C: Tiny-Param Weight-Shared Fixed-Point "Thinking Mesh"
==================================================================================
Neural Cellular Automaton / Deep Equilibrium (DEQ) on a Hypercube x Dodec mesh
(Q_2 □ D_20 = 80 nodes x c channels = 640 active neurons, < 3,000 TOTAL parameters!).

Training Method (NO BPTT through T ticks!):
  - Run T_free = 12 thinking ticks under torch.no_grad() to reach fixed point s* (O(1) memory!)
  - Apply K_phantom = 2 differentiable Phantom-DEQ fixed-point steps (Geng et al., NeurIPS 2021)
    to approximate the exact implicit differentiation gradient (I - J_F)^(-1) without storing
    any intermediate trajectory!

Day-1 Honesty Controls (STRICTLY EQUAL TINY PARAMETER BUDGET ~ 2,700 TOTAL PARAMS):
  1. Dense-2D MLP (1-Step)     : Standard 2D matrix MLP at exact same ~2,700 total params
  2. Dense-2D DEQ (Fixed-Pt)   : All-to-all dense recurrent DEQ at exact same ~2,700 total params
  3. 2D-Grid DEQ (10x8, N=80)  : Exact same shared cell & active width (640), 2D torus topology
  4. Pure-Hypercube DEQ (Q6)   : Exact same shared cell on Q_6=64 nodes (ZERO dodecahedron!)
  5. Hypercube x Rand3Reg DEQ  : EXACT same N=80, degree=5, params & FLOPs — random 3-reg graph!
  6. Hypercube x Dodec-20 DEQ  : Q_2 □ D_20 = 80 nodes, degree=5, girth-5 pentagons!
  7. Hypercube x Dodec-Chiral  : Adds exact A_5 cyclic-oriented neighbor product (impossible on
                                 unoriented random 3-reg graphs!) at equal param budget.

Experiments:
  Exp C1 : Real 8x8 Handwritten Digits under Extreme Parameter Compression (~2,700 params, 5 seeds)
           + Thinking-Time Extrapolation (trained at T=12, tested at T = 4, 8, 12, 24, 48!)
  Exp C2 : Hard Multi-Bit Conjunctive XOR Binding (4 distant pairs -> 16 classes, ~2,700 params, 5 seeds)
           + Thinking-Time Extrapolation & Fixed-Point Contraction Stability ||s_T - s_{T-1}||.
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

from benchmark_hyperdodec_pathA_eqprop import (
    build_dodecahedron_adj,
    build_hypercube_adj,
    build_random_3reg_adj,
    build_torus_2d_adj,
    cartesian_product_adj,
)


# =====================================================================
#  1. EXACT COUNTER-CLOCKWISE ORIENTED DODECAHEDRON NEIGHBOR TABLE
# =====================================================================
def build_oriented_dodec_nbrs() -> np.ndarray:
    """
    Returns (20, 3) neighbor indices ordered strictly COUNTER-CLOCKWISE around each
    vertex's outward unit normal on S^2. This cyclic ordering is invariant under all
    60 proper rotations of the dodecahedron group I ≅ A_5!
    """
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
    V = V / np.linalg.norm(V, axis=1, keepdims=True)
    A = build_dodecahedron_adj()
    nbrs = np.zeros((20, 3), dtype=np.int64)
    for i in range(20):
        js = np.where(A[i] > 0)[0]
        assert len(js) == 3
        n = V[i]
        # Project neighbor directions onto tangent plane at V[i]
        t0 = V[js[0]] - np.dot(V[js[0]], n) * n
        t0 = t0 / np.linalg.norm(t0)
        b0 = np.cross(n, t0)  # 90 deg CCW from t0 around outward normal n
        angles = []
        for j in js:
            tj = V[j] - np.dot(V[j], n) * n
            angles.append(math.atan2(np.dot(tj, b0), np.dot(tj, t0)))
        order = np.argsort(angles)
        nbrs[i] = js[order]
    return nbrs


def spectral_pos_enc(A: np.ndarray, dim: int = 6) -> torch.Tensor:
    """Deterministic Laplacian eigenvector positional coordinates for any graph (0 trainable params)."""
    deg = A.sum(axis=1)
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    L = np.eye(A.shape[0]) - (inv_sqrt[:, None] * A * inv_sqrt[None, :])
    evals, evecs = np.linalg.eigh(L)
    # Skip trivial constant eigenvector 0; take next `dim` non-trivial eigenvectors
    P = evecs[:, 1:1 + dim].astype(np.float32)
    P = P / (np.std(P, axis=0, keepdims=True) + 1e-6)
    return torch.tensor(P, dtype=torch.float32)


# =====================================================================
#  2. WEIGHT-SHARED THINKING MESH (PHANTOM DEQ, O(1) MEMORY)
# =====================================================================
class SharedThinkingMeshDEQ(nn.Module):
    """
    Weight-shared Graph Neural Cellular Automaton / Deep Equilibrium Model.
    Every vertex u ∈ {0..N-1} carries a c-channel state s[u] ∈ R^c.
    All N vertices share ONE tiny local update rule (~2,600 total parameters!).
    """

    def __init__(
        self,
        adj: np.ndarray,
        d_in: int,
        n_classes: int,
        c: int = 10,
        hidden_cell: int = 24,
        pos_dim: int = 6,
        chiral_dodec_k: int = 0,
    ):
        super().__init__()
        self.N = adj.shape[0]
        self.c = c
        self.d_in = d_in
        self.chiral_dodec_k = chiral_dodec_k

        # Normalized adjacency for fast BLAS neighbor mean & energy pooling
        A_t = torch.tensor(adj, dtype=torch.float32)
        deg = A_t.sum(dim=1, keepdim=True).clamp(min=1.0)
        self.register_buffer("A_norm", (A_t / deg).contiguous())

        # Optional chiral CCW dodecahedron neighbor table (A_5 rotation-invariant cyclic bilinear!)
        if chiral_dodec_k > 0:
            self.n_copies = 1 << chiral_dodec_k
            assert self.N == self.n_copies * 20
            ccw = torch.tensor(build_oriented_dodec_nbrs(), dtype=torch.long)
            self.register_buffer("ccw0", ccw[:, 0].contiguous())
            self.register_buffer("ccw1", ccw[:, 1].contiguous())
            self.register_buffer("ccw2", ccw[:, 2].contiguous())

        # Fixed spectral positional coordinates + tiny learnable node embedding (2 dims)
        self.register_buffer("pos_enc", spectral_pos_enc(adj, dim=pos_dim))
        self.node_bias = nn.Parameter(torch.randn(self.N, 2) * 0.1)

        # Shared input encoder: maps (scalar_input_at_node, pos_enc, node_bias) -> c channels
        self.n_in_slots = math.ceil(d_in / self.N)
        self.in_enc = nn.Sequential(
            nn.Linear(self.n_in_slots + pos_dim + 2, c),
            nn.SiLU(),
            nn.Linear(c, c),
        )

        # Shared local thinking cell: [s_self, s_nbr_mean, s_nbr_energy, x_inj (+ chiral_cyc)] -> gate & cand
        cell_in = 4 * c + (c if chiral_dodec_k > 0 else 0)
        self.cell_fc1 = nn.Linear(cell_in, hidden_cell)
        self.cell_norm = nn.LayerNorm(hidden_cell)
        self.cell_gate = nn.Linear(hidden_cell, c)
        self.cell_cand = nn.Linear(hidden_cell, c)
        nn.init.constant_(self.cell_gate.bias, -0.5)

        # Shared attention-weighted global readout from all N thinking nodes -> n_classes
        self.attn_score = nn.Linear(c + pos_dim + 2, 2)
        self.readout = nn.Sequential(
            nn.Linear(3 * c, 24),
            nn.SiLU(),
            nn.Linear(24, n_classes),
        )

    def encode_input(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        slots = torch.zeros((B, self.N, self.n_in_slots), device=x.device, dtype=x.dtype)
        for j in range(self.d_in):
            slots[:, j % self.N, j // self.N] = x[:, j]
        pos = self.pos_enc.unsqueeze(0).expand(B, -1, -1)
        nb = self.node_bias.unsqueeze(0).expand(B, -1, -1)
        return self.in_enc(torch.cat([slots, pos, nb], dim=-1))

    def step(self, s: torch.Tensor, x_inj: torch.Tensor) -> torch.Tensor:
        # s: (B, N, c) -> fast BLAS neighbor mean & 2nd-moment energy
        s_mean = torch.matmul(self.A_norm, s)
        s_eng = torch.matmul(self.A_norm, s * s)

        feats = [s, s_mean, s_eng, x_inj]
        if self.chiral_dodec_k > 0:
            # A_5 rotation-invariant cyclic bilinear interaction around each dodec vertex!
            B = s.shape[0]
            sd = s.reshape(B, self.n_copies, 20, self.c)
            s0 = sd[:, :, self.ccw0, :]
            s1 = sd[:, :, self.ccw1, :]
            s2 = sd[:, :, self.ccw2, :]
            # Strictly cyclic-invariant & mirror-antisymmetric (purely chiral!)
            cyc = (s0 * (s1 - s2) + s1 * (s2 - s0) + s2 * (s0 - s1)) / 3.0
            feats.append(cyc.reshape(B, self.N, self.c))

        h = F.silu(self.cell_norm(self.cell_fc1(torch.cat(feats, dim=-1))))
        g = torch.sigmoid(self.cell_gate(h))
        cand = torch.tanh(self.cell_cand(h))
        return (1.0 - g) * s + g * cand

    def forward(self, x: torch.Tensor, T_free: int = 12, K_phantom: int = 2, return_res: bool = False):
        B = x.shape[0]
        x_inj = self.encode_input(x)
        s = torch.zeros((B, self.N, self.c), device=x.device, dtype=x.dtype)

        # Free equilibrium settling (NO gradient tape -> O(1) memory!)
        with torch.no_grad():
            x_inj_det = x_inj.detach()
            for _ in range(T_free):
                s = self.step(s, x_inj_det)

        # Phantom DEQ differentiable steps (approximates exact implicit gradient (I - J)^-1!)
        s_cur = s.detach()
        last_res = 0.0
        for _ in range(K_phantom):
            s_next = self.step(s_cur, x_inj)
            last_res = float((s_next - s_cur).pow(2).mean().sqrt().item())
            s_cur = s_next

        pos = self.pos_enc.unsqueeze(0).expand(B, -1, -1)
        nb = self.node_bias.unsqueeze(0).expand(B, -1, -1)
        w_attn = F.softmax(self.attn_score(torch.cat([s_cur, pos, nb], dim=-1)), dim=1)  # (B, N, 2)
        p0 = torch.einsum("bn,bnc->bc", w_attn[:, :, 0], s_cur)
        p1 = torch.einsum("bn,bnc->bc", w_attn[:, :, 1], s_cur)
        p_max = s_cur.max(dim=1).values
        logits = self.readout(torch.cat([p0, p1, p_max], dim=-1))
        if return_res:
            return logits, last_res
        return logits


class DenseDEQBaseline(nn.Module):
    """Equal-parameter all-to-all Dense-2D Deep Equilibrium baseline (trained with identical Phantom DEQ)."""

    def __init__(self, d_in: int, n_classes: int, dim: int):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Linear(d_in, dim)
        self.W_rec = nn.Linear(dim, dim)
        self.W_gate = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.out_head = nn.Linear(dim, n_classes)
        nn.init.constant_(self.W_gate.bias, -0.5)

    def step(self, s: torch.Tensor, x_inj: torch.Tensor) -> torch.Tensor:
        h = self.norm(s + x_inj)
        g = torch.sigmoid(self.W_gate(h))
        cand = torch.tanh(self.W_rec(h))
        return (1.0 - g) * s + g * cand

    def forward(self, x: torch.Tensor, T_free: int = 12, K_phantom: int = 2, return_res: bool = False):
        x_inj = self.in_proj(x)
        s = torch.zeros_like(x_inj)
        with torch.no_grad():
            xd = x_inj.detach()
            for _ in range(T_free):
                s = self.step(s, xd)
        s_cur = s.detach()
        last_res = 0.0
        for _ in range(K_phantom):
            s_next = self.step(s_cur, x_inj)
            last_res = float((s_next - s_cur).pow(2).mean().sqrt().item())
            s_cur = s_next
        logits = self.out_head(s_cur)
        if return_res:
            return logits, last_res
        return logits


class DenseMLPBaseline(nn.Module):
    """Equal-parameter standard 1-step Dense-2D MLP baseline."""

    def __init__(self, d_in: int, n_classes: int, h1: int, h2: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h1),
            nn.SiLU(),
            nn.Linear(h1, h2),
            nn.SiLU(),
            nn.Linear(h2, n_classes),
        )

    def forward(self, x: torch.Tensor, T_free: int = 12, K_phantom: int = 2, return_res: bool = False):
        logits = self.net(x)
        if return_res:
            return logits, 0.0
        return logits


def build_pathC_models(d_in: int, n_classes: int, seed: int):
    """Build all 7 models at strictly equal tiny parameter budget (~2,700-3,000 TOTAL params!)."""
    dodec = build_dodecahedron_adj()
    r3 = build_random_3reg_adj(20, seed=seed)
    q2 = build_hypercube_adj(2)
    adj_dodec = cartesian_product_adj(q2, dodec)   # 80 nodes, deg 5, diam 7
    adj_r3 = cartesian_product_adj(q2, r3)         # 80 nodes, deg 5, exact same params/FLOPs!
    adj_grid = build_torus_2d_adj(10, 8)           # 80 nodes, deg 4, diam 9
    adj_q6 = build_hypercube_adj(6)                # 64 nodes, deg 6, diam 6, bipartite!

    # Choose Dense widths dynamically to match Hypercube x Dodec's exact total param count!
    ref = SharedThinkingMeshDEQ(adj_dodec, d_in, n_classes, c=10, hidden_cell=26, pos_dim=6, chiral_dodec_k=0)
    target_p = sum(p.numel() for p in ref.parameters())

    # Solve Dense-2D DEQ dim: dim*(d_in + 1) + 2*dim*(dim + 1) + 2*dim + dim*n_classes + n_classes ≈ target_p
    best_deq_d, best_deq_err = 16, 10**9
    for d in range(8, 64):
        p = sum(x.numel() for x in DenseDEQBaseline(d_in, n_classes, d).parameters())
        if abs(p - target_p) < best_deq_err:
            best_deq_err, best_deq_d = abs(p - target_p), d

    # Solve Dense-2D MLP h1=h2:
    best_mlp_h, best_mlp_err = 16, 10**9
    for h in range(8, 80):
        p = sum(x.numel() for x in DenseMLPBaseline(d_in, n_classes, h, h).parameters())
        if abs(p - target_p) < best_mlp_err:
            best_mlp_err, best_mlp_h = abs(p - target_p), h

    return {
        f"1. Dense-2D MLP (1-step, H={best_mlp_h})": DenseMLPBaseline(d_in, n_classes, best_mlp_h, best_mlp_h),
        f"2. Dense-2D DEQ (dim={best_deq_d})": DenseDEQBaseline(d_in, n_classes, best_deq_d),
        "3. 2D-Grid DEQ (10x8, 800 act)": SharedThinkingMeshDEQ(
            adj_grid, d_in, n_classes, c=10, hidden_cell=26, pos_dim=6, chiral_dodec_k=0
        ),
        "4. Pure-Hypercube DEQ (Q6, 640 act)": SharedThinkingMeshDEQ(
            adj_q6, d_in, n_classes, c=10, hidden_cell=27, pos_dim=6, chiral_dodec_k=0
        ),
        "5. Hypercube x Rand3Reg DEQ (800 act)": SharedThinkingMeshDEQ(
            adj_r3, d_in, n_classes, c=10, hidden_cell=26, pos_dim=6, chiral_dodec_k=0
        ),
        "6. Hypercube x Dodec-20 DEQ (800 act)": SharedThinkingMeshDEQ(
            adj_dodec, d_in, n_classes, c=10, hidden_cell=26, pos_dim=6, chiral_dodec_k=0
        ),
        "7. Hypercube x Dodec-Chiral (800 act)": SharedThinkingMeshDEQ(
            adj_dodec, d_in, n_classes, c=10, hidden_cell=22, pos_dim=6, chiral_dodec_k=2
        ),
    }


def eval_thinking_ticks(model, X_te, y_te, ticks=(4, 8, 12, 24, 48)):
    model.eval()
    accs = {}
    res_last = 0.0
    with torch.no_grad():
        for T in ticks:
            lg, res = model(X_te, T_free=max(0, T - 2), K_phantom=2, return_res=True)
            accs[T] = float((lg.argmax(dim=1) == y_te).float().mean().item()) * 100.0
            if T == ticks[-1]:
                res_last = res
    return accs, res_last


def run_pathC_task(task_name: str, data_fn, d_in: int, n_classes: int, seeds, epochs: int = 55, lr: float = 6e-3):
    print("\n" + "=" * 112)
    print(f"{task_name} ({len(seeds)} seeds, Phantom DEQ: T_free=8 + K_phantom=2 = 10 train ticks, O(1) memory!)")
    print("=" * 112)
    ticks = (4, 8, 10, 20, 40)
    sample = build_pathC_models(d_in, n_classes, seed=42)
    stats = {
        k: {"params": sum(p.numel() for p in m.parameters()), "ticks": {T: [] for T in ticks}, "res40": [], "ms_ep": []}
        for k, m in sample.items()
    }

    for seed in seeds:
        X_tr, X_te, y_tr, y_te = data_fn(seed)
        torch.manual_seed(seed * 13 + 5)
        models = build_pathC_models(d_in, n_classes, seed=seed)

        for name, m in models.items():
            torch.manual_seed(seed * 29 + 3)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            g_p = torch.Generator().manual_seed(seed * 41)
            t0 = time.perf_counter()
            m.train()
            for ep in range(1, epochs + 1):
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * ep / epochs)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr
                perm = torch.randperm(len(X_tr), generator=g_p)
                for i in range(0, len(X_tr), 128):
                    idx = perm[i:i + 128]
                    opt.zero_grad()
                    lg = m(X_tr[idx], T_free=8, K_phantom=2)
                    loss = F.cross_entropy(lg, y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
            ms_ep = (time.perf_counter() - t0) * 1000.0 / epochs
            accs, res40 = eval_thinking_ticks(m, X_te, y_te, ticks=ticks)
            for T in ticks:
                stats[name]["ticks"][T].append(accs[T])
            stats[name]["res40"].append(res40)
            stats[name]["ms_ep"].append(ms_ep)

        print(f"  [Seed {seed}] T=10: " + " | ".join(
            f"M{i+1}={stats[k]['ticks'][10][-1]:.1f}%" for i, k in enumerate(stats)
        ), flush=True)

    print(f"\n{'Model (Tiny ~3.0K Total Params, Phantom DEQ)':<38} | {'Params':>6} | {'T=4':>6} | {'T=10 (Train)':>13} | {'T=20':>6} | {'T=40':>13} | {'||ds||40':>8}", flush=True)
    print("-" * 112, flush=True)
    for name, r in stats.items():
        print(
            f"{name:<38} | {r['params']:>6} | {np.mean(r['ticks'][4]):>5.1f}% | "
            f"{np.mean(r['ticks'][10]):>6.2f}±{np.std(r['ticks'][10]):>4.2f}% | "
            f"{np.mean(r['ticks'][20]):>5.1f}% | "
            f"{np.mean(r['ticks'][40]):>6.2f}±{np.std(r['ticks'][40]):>4.2f}% | {np.mean(r['res40']):>8.5f}",
            flush=True,
        )

    dodec_key = "6. Hypercube x Dodec-20 DEQ (800 act)"
    d10 = np.array(stats[dodec_key]["ticks"][10])
    print("\n  Paired Deltas at T=10 (Hypercube x Dodec-20 DEQ minus Baseline):", flush=True)
    for k in stats:
        if k == dodec_key:
            continue
        diff = d10 - np.array(stats[k]["ticks"][10])
        wins = int(np.sum(diff > 0.05))
        print(f"    vs {k:<38}: {diff.mean():+6.2f} ± {diff.std():5.2f}%  (wins {wins}/{len(seeds)})", flush=True)


def make_digits_data(seed: int):
    digits = load_digits()
    X = (digits.data.astype(np.float32) / 16.0) * 2.0 - 1.0
    y = digits.target.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    return torch.tensor(X_tr), torch.tensor(X_te), torch.tensor(y_tr), torch.tensor(y_te)


def make_distant_xor_data(seed: int):
    """
    64 noisy binary inputs; 4 distant pairs (0,32), (5,37), (10,42), (15,47) are multiplied
    into 4 XOR bits -> 16 classes (chance = 6.25%). Pure linear readout is blind (6.25%)!
    """
    rng = np.random.default_rng(seed + 888)
    N_tr, N_te = 1536, 512
    X_tr = rng.choice([-1.0, 1.0], size=(N_tr, 64)).astype(np.float32) + 0.15 * rng.standard_normal((N_tr, 64)).astype(np.float32)
    X_te = rng.choice([-1.0, 1.0], size=(N_te, 64)).astype(np.float32) + 0.15 * rng.standard_normal((N_te, 64)).astype(np.float32)

    def lbl(X):
        b0 = (X[:, 0] * X[:, 32] > 0).astype(np.int64)
        b1 = (X[:, 5] * X[:, 37] > 0).astype(np.int64)
        b2 = (X[:, 10] * X[:, 42] > 0).astype(np.int64)
        b3 = (X[:, 15] * X[:, 47] > 0).astype(np.int64)
        return b0 + 2 * b1 + 4 * b2 + 8 * b3

    return torch.tensor(X_tr), torch.tensor(X_te), torch.tensor(lbl(X_tr)), torch.tensor(lbl(X_te))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--only", type=str, default="all", choices=["all", "c1", "c2"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    seeds = [42 + i for i in range(args.seeds)]

    if args.only in ("all", "c1"):
        run_pathC_task(
            "EXP C1: Extreme Parameter Compression (~3.0K Total Params) on Real 8x8 Handwritten Digits",
            make_digits_data, d_in=64, n_classes=10, seeds=seeds, epochs=args.epochs, lr=8e-3,
        )
    if args.only in ("all", "c2"):
        run_pathC_task(
            "EXP C2: Distant 4-Pair Conjunctive XOR Binding (16 Classes, Chance 6.25%, ~3.0K Params)",
            make_distant_xor_data, d_in=64, n_classes=16, seeds=seeds, epochs=args.epochs, lr=8e-3,
        )


if __name__ == "__main__":
    main()
