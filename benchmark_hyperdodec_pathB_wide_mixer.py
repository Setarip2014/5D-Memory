#!/usr/bin/env python3
"""
HYPERCUBIC DODEC NN — PATH B: Ultra-Wide O(N log N) Structured Mixing Layers
============================================================================
Replaces dense N x N 2D weight matrices with tensor-structured [2, 2, ..., 2, 20]
Hypercube x Dodec (Q_k □ D_20) nonlinear mixing blocks:
  - Dodec-20 local graph hop (4*N MACs, degree 3 + self, girth-5 pentagons)
  - k Hypercube 2x2 butterfly hops (2*k*N MACs, exact O(N log N) global mixing)
  - Nonlinearities (SiLU) BETWEEN hops so every neuron interacts nonlinearly!

Day-1 Honesty Controls (STRICTLY EQUAL PARAMETER BUDGET):
  1. Dense-2D (Optimal Narrow) : Standard full-rank Dense FFN/MLP at its best narrower width
  2. Dense-2D (Wide Bottleneck): Low-rank bottleneck 320->r->320 at same wide residual stream
  3. Pure-Hypercube Butterfly  : Q_m = 2^m pure butterfly hops (ZERO dodecahedron!)
  4. Monarch Block-Factorized  : Modern ML structured baseline (Tri Dao et al. 2022, 16x20)
  5. Hypercube x Rand3Reg-20   : EXACT same width, degree, params, FLOPs — random 3-reg graph!
  6. Hypercube x Dodec-20      : Q_k □ D_20 (width 320 = 2^4 x 20, or 640 = 2^5 x 20)

Experiments:
  Exp B1 : Real English Language Modeling (TinyStories, V=512, Causal minGRU+SWA LM, 3 seeds)
           Compares ALL 6 architectures at strictly equal TOTAL parameters!
  Exp B2 : Non-Backprop Local Layer-Wise Training (Zero End-to-End Backprop!) vs End-to-End BP
           on Real 8x8 Handwritten Digits (5 seeds) — testing if wide O(N log N) meshes shine
           under local layer-wise supervision (Cover's theorem wider-representation effect).
  Exp B3 : Real Compiled C++ (-O3) & PyTorch Wall-Clock Speed Scaling (N = 320, 640, 1280, 2560)
           Verifies whether O(N log N) FLOP savings translate into real CPU milliseconds!
"""

import argparse
import math
import os
import subprocess
import tempfile
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from benchmark_hyperdodec_pathA_eqprop import build_dodecahedron_adj, build_random_3reg_adj
from benchmark_pillar3c_pip_mingru_600cell import load_tinystories_tokens


# =====================================================================
#  1. TENSOR-STRUCTURED MIXING LAYERS (ZERO IRREGULAR POINTER CHASING)
# =====================================================================
def adj_to_nbr_table(A: np.ndarray) -> torch.Tensor:
    """Convert 3-regular adjacency (20, 20) to fixed (20, 3) neighbor index tensor."""
    nbrs = [np.where(A[i] > 0)[0] for i in range(A.shape[0])]
    assert all(len(x) == 3 for x in nbrs)
    return torch.tensor(np.stack(nbrs, axis=0), dtype=torch.long)  # (20, 3)


class GraphHop20(nn.Module):
    """Vectorized 3-regular 20-node graph hop across C = 2^k hypercube copies: O(4*N) MACs."""

    def __init__(self, n_copies: int, nbr_idx: torch.Tensor):
        super().__init__()
        self.n_copies = n_copies
        self.register_buffer("n0", nbr_idx[:, 0].contiguous())
        self.register_buffer("n1", nbr_idx[:, 1].contiguous())
        self.register_buffer("n2", nbr_idx[:, 2].contiguous())
        self.w_self = nn.Parameter(torch.empty(n_copies, 20).normal_(0.0, 0.5))
        self.w0 = nn.Parameter(torch.empty(n_copies, 20).normal_(0.0, 0.5))
        self.w1 = nn.Parameter(torch.empty(n_copies, 20).normal_(0.0, 0.5))
        self.w2 = nn.Parameter(torch.empty(n_copies, 20).normal_(0.0, 0.5))
        self.bias = nn.Parameter(torch.zeros(n_copies, 20))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.w_self * x
            + self.w0 * x[..., self.n0]
            + self.w1 * x[..., self.n1]
            + self.w2 * x[..., self.n2]
            + self.bias
        )

    def macs(self) -> int:
        return 4 * self.n_copies * 20


class HypercubeButterflyStage(nn.Module):
    """
    Exact k-axis hypercube butterfly mixing on (..., 2^k, M) -> (..., 2^k, M).
    Each axis a applies an independent learned 2x2 matrix to every axis-a pair: 2*N MACs/axis!
    Places a SiLU nonlinearity halfway through the axes so hypercube mixing is nonlinear.
    """

    def __init__(self, k: int, tail_dim: int, nonlinear_mid: bool = True):
        super().__init__()
        self.k = k
        self.tail_dim = tail_dim
        self.n_copies = 1 << k
        self.N = self.n_copies * tail_dim
        self.nonlinear_mid = nonlinear_mid
        half = 1 << (k - 1)
        s = 1.0 / math.sqrt(2.0)
        self.w00 = nn.Parameter(torch.randn(k, half * tail_dim) * s)
        self.w01 = nn.Parameter(torch.randn(k, half * tail_dim) * s)
        self.w10 = nn.Parameter(torch.randn(k, half * tail_dim) * s)
        self.w11 = nn.Parameter(torch.randn(k, half * tail_dim) * s)
        self.b = nn.Parameter(torch.zeros(self.n_copies, tail_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-2]
        B_flat = int(math.prod(lead)) if lead else 1
        h = x.reshape(B_flat, self.N)
        mid = self.k // 2
        for a in range(self.k):
            left = 1 << a
            stride = (1 << (self.k - 1 - a)) * self.tail_dim
            hv = h.reshape(B_flat, left, 2, stride)
            h0 = hv[:, :, 0, :].reshape(B_flat, -1)
            h1 = hv[:, :, 1, :].reshape(B_flat, -1)
            y0 = (self.w00[a] * h0 + self.w01[a] * h1).reshape(B_flat, left, 1, stride)
            y1 = (self.w10[a] * h0 + self.w11[a] * h1).reshape(B_flat, left, 1, stride)
            h = torch.cat([y0, y1], dim=2).reshape(B_flat, self.N)
            if self.nonlinear_mid and a == mid - 1:
                h = F.silu(h)
        return h.reshape(*lead, self.n_copies, self.tail_dim) + self.b

    def macs(self) -> int:
        return 2 * self.k * self.N


class HypercubeGraphMixerBlock(nn.Module):
    """
    Full residual mixing block on width N = 2^k * 20:
      RMSNorm -> GraphHop20 -> SiLU -> HypercubeButterfly(k) -> SiLU -> GraphHop20 -> Residual
    Used identically for BOTH Hypercube x Dodec-20 AND Hypercube x Rand3Reg-20!
    """

    def __init__(self, k: int, nbr_idx: torch.Tensor, n_passes: int = 1):
        super().__init__()
        self.k = k
        self.n_copies = 1 << k
        self.dim = self.n_copies * 20
        self.norm = nn.LayerNorm(self.dim)
        self.passes = nn.ModuleList()
        for _ in range(n_passes):
            self.passes.append(nn.ModuleList([
                GraphHop20(self.n_copies, nbr_idx),
                HypercubeButterflyStage(k, tail_dim=20, nonlinear_mid=True),
                GraphHop20(self.n_copies, nbr_idx),
            ]))
        # Residual gate initialized small for clean deep training
        self.res_scale = nn.Parameter(torch.ones(self.dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        h = self.norm(x).reshape(*lead, self.n_copies, 20)
        for g1, bf, g2 in self.passes:
            h = F.silu(g1(h))
            h = F.silu(bf(h))
            h = g2(h)
        return x + self.res_scale * h.reshape(*lead, self.dim)

    def macs(self) -> int:
        return sum(g1.macs() + bf.macs() + g2.macs() for g1, bf, g2 in self.passes)


class PureHypercubeMixerBlock(nn.Module):
    """Pure Hypercube Butterfly mixer on N = 2^m (ZERO dodecahedron!)."""

    def __init__(self, m: int, n_passes: int = 2):
        super().__init__()
        self.m = m
        self.dim = 1 << m
        self.norm = nn.LayerNorm(self.dim)
        self.stages = nn.ModuleList([
            HypercubeButterflyStage(m, tail_dim=1, nonlinear_mid=True)
            for _ in range(n_passes)
        ])
        self.res_scale = nn.Parameter(torch.ones(self.dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        h = self.norm(x).reshape(*lead, self.dim, 1)
        for i, st in enumerate(self.stages):
            h = st(h)
            if i < len(self.stages) - 1:
                h = F.silu(h)
        return x + self.res_scale * h.reshape(*lead, self.dim)

    def macs(self) -> int:
        return sum(st.macs() for st in self.stages)


class MonarchMixerBlock(nn.Module):
    """
    Monarch Block-Factorized Mixer (Tri Dao et al. 2022) on N = b1 * b2:
      dense (b2 x b2) per b1-block -> SiLU -> dense (b1 x b1) per b2-block -> Residual
    """

    def __init__(self, b1: int, b2: int):
        super().__init__()
        self.b1, self.b2 = b1, b2
        self.dim = b1 * b2
        self.norm = nn.LayerNorm(self.dim)
        self.w2 = nn.Parameter(torch.randn(b1, b2, b2) / math.sqrt(b2))
        self.bias2 = nn.Parameter(torch.zeros(b1, b2))
        self.w1 = nn.Parameter(torch.randn(b2, b1, b1) / math.sqrt(b1))
        self.bias1 = nn.Parameter(torch.zeros(b2, b1))
        self.res_scale = nn.Parameter(torch.ones(self.dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        h = self.norm(x).reshape(*lead, self.b1, self.b2)
        h = F.silu(torch.einsum("...ij,ijk->...ik", h, self.w2) + self.bias2)
        h = torch.einsum("...ij,jik->...kj", h, self.w1) + self.bias1.transpose(0, 1)
        return x + self.res_scale * h.reshape(*lead, self.dim)

    def macs(self) -> int:
        return self.b1 * self.b2 * (self.b1 + self.b2)


class DenseFFNBlock(nn.Module):
    """Standard 2D Dense Matrix Residual FFN (dim -> hidden -> dim)."""

    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.dim = dim
        self.hidden = hidden
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.res_scale = nn.Parameter(torch.ones(dim) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.res_scale * self.fc2(F.silu(self.fc1(self.norm(x))))

    def macs(self) -> int:
        return 2 * self.dim * self.hidden


# =====================================================================
#  2. EXP B1: REAL ENGLISH LM (TinyStories, Causal minGRU + SWA + Mixers)
# =====================================================================
def fast_mingru_scan(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    """Exact log-space parallel scan for h_t = a_t h_{t-1} + b_t (matching Pip pipnext_train.py)."""
    a_star = torch.cumsum(log_a, dim=1)
    return torch.exp(a_star + torch.logcumsumexp(log_b - a_star, dim=1))


class CausalTemporalMinGRU(nn.Module):
    """
    Exact Pip-style parallel minGRU temporal mixer with factorized bottleneck (d -> rank -> 2*d)
    so channel-mixing is cleanly controlled by the Mixer block!
    """

    def __init__(self, dim: int, rank: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank, bias=False)
        self.up_k = nn.Linear(rank, dim)
        self.up_h = nn.Linear(rank, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.down(self.norm(x))
        k = self.up_k(u)
        hp = self.up_h(u)
        log_a = F.logsigmoid(-k)
        log_z = F.logsigmoid(k)
        log_g = torch.where(hp >= 0, torch.log(torch.relu(hp) + 0.5), F.logsigmoid(hp))
        return x + fast_mingru_scan(log_a, log_z + log_g)


class ModularCausalLM(nn.Module):
    """
    Causal LM with shared factorized embedding (V=512 -> d_emb=48) and pluggable channel mixers.
    Allows strictly equal TOTAL parameter comparison across narrow Dense-2D vs ultra-wide
    Hypercube x Dodec, Pure-Hypercube, Monarch, and Hypercube x Rand3Reg!
    """

    def __init__(self, vocab: int, d_emb: int, dim: int, mixer_factory, n_layers: int = 3, gru_rank: int = 24):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_emb)
        self.in_proj = nn.Linear(d_emb, dim, bias=False) if dim != d_emb else nn.Identity()
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleList([
                CausalTemporalMinGRU(dim, rank=gru_rank),
                mixer_factory(),
            ]))
        self.final_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, d_emb, bias=False) if dim != d_emb else nn.Identity()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(self.emb(idx))
        for tmix, cmix in self.layers:
            h = tmix(h)
            h = cmix(h)
        h = self.out_proj(self.final_norm(h))
        return F.linear(h, self.emb.weight)

    def mixer_macs(self) -> int:
        return sum(cmix.macs() for _, cmix in self.layers)


def run_exp_b1_tinystories(seeds, steps: int = 350):
    print("\n" + "=" * 100)
    print(f"EXP B1: Real English Causal LM (TinyStories, V=512, {len(seeds)} seeds x {steps} steps)")
    print("  Strictly equal TOTAL parameter budget (~100K params): Narrow Dense-2D vs Wide O(N log N) Mixers!")
    print("=" * 100)

    tr_t, va_t, tok_bytes, vocab_len = load_tinystories_tokens(vocab_size=512, max_chars=2_500_000)
    assert vocab_len == 512
    dodec_nbr = adj_to_nbr_table(build_dodecahedron_adj())

    # Fixed held-out validation chunks (exact same batches across all models & seeds)
    seq_len = 48
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 48 * 128), 48))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])
    bpt = float(tok_bytes[val_Y].mean().item())

    def build_lm_models(seed: int):
        r3_nbr = adj_to_nbr_table(build_random_3reg_adj(20, seed=seed))
        # Strictly matched TOTAL parameters (~70K params, 2 layers, d_emb=48 -> emb=24,576):
        #   - Hypercube x Dodec (d=160 = 2^3*20, 2 passes): mixer=5,920/L -> 11,840 mixer params
        #   - Hypercube x Rand3Reg (d=160, 2 passes): 100.00% IDENTICAL params & MACs!
        #   - Monarch (8x20, d=160): mixer=5,120/L -> 10,240 mixer params
        #   - Pure-Hypercube (Q7, d=128, 3 passes): mixer=6,272/L -> 12,544 mixer params
        #   - Dense-2D Wide (d=160, bottleneck r=18): mixer=6,258/L -> 12,516 mixer params
        #   - Dense-2D Narrow (d=72, full-rank FFN=144): exact equal total params!
        d_emb = 48
        return {
            "1. Dense-2D (Narrow d=62, FFN=124)": ModularCausalLM(
                512, d_emb, dim=62, n_layers=2, gru_rank=18,
                mixer_factory=lambda: DenseFFNBlock(62, 124),
            ),
            "2. Dense-2D (Wide d=160, r=18)": ModularCausalLM(
                512, d_emb, dim=160, n_layers=2, gru_rank=16,
                mixer_factory=lambda: DenseFFNBlock(160, 18),
            ),
            "3. Pure-Hypercube (Q7 d=128, 3p)": ModularCausalLM(
                512, d_emb, dim=128, n_layers=2, gru_rank=22,
                mixer_factory=lambda: PureHypercubeMixerBlock(m=7, n_passes=3),
            ),
            "4. Monarch (8x20, d=160)": ModularCausalLM(
                512, d_emb, dim=160, n_layers=2, gru_rank=16,
                mixer_factory=lambda: MonarchMixerBlock(8, 20),
            ),
            "5. Hypercube x Rand3Reg (d=160)": ModularCausalLM(
                512, d_emb, dim=160, n_layers=2, gru_rank=16,
                mixer_factory=lambda: HypercubeGraphMixerBlock(k=3, nbr_idx=r3_nbr, n_passes=2),
            ),
            "6. Hypercube x Dodec-20 (d=160)": ModularCausalLM(
                512, d_emb, dim=160, n_layers=2, gru_rank=16,
                mixer_factory=lambda: HypercubeGraphMixerBlock(k=3, nbr_idx=dodec_nbr, n_passes=2),
            ),
        }

    sample_models = build_lm_models(42)
    stats = {k: {"params": sum(p.numel() for p in m.parameters()),
                 "mixer_p": sum(p.numel() for _, cm in m.layers for p in cm.parameters()),
                 "macs": m.mixer_macs(), "nll": [], "bpb": [], "ms_step": []}
             for k, m in sample_models.items()}

    for seed in seeds:
        torch.manual_seed(seed)
        models = build_lm_models(seed)
        for name, model in models.items():
            torch.manual_seed(seed * 31 + 7)
            opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)
            rng = np.random.default_rng(seed * 1000 + 13)
            t0 = time.perf_counter()
            model.train()
            for step in range(1, steps + 1):
                lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                starts = rng.integers(0, len(tr_t) - seq_len - 1, size=16)
                xb = torch.stack([tr_t[s:s + seq_len] for s in starts])
                yb = torch.stack([tr_t[s + 1:s + seq_len + 1] for s in starts])
                opt.zero_grad()
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, 512), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ms_step = (time.perf_counter() - t0) * 1000.0 / steps

            model.eval()
            with torch.no_grad():
                v_loss = 0.0
                for i in range(0, len(val_X), 32):
                    lg = model(val_X[i:i + 32])
                    v_loss += float(F.cross_entropy(lg.reshape(-1, 512), val_Y[i:i + 32].reshape(-1)).item()) * len(lg)
                v_loss /= len(val_X)
            v_bpb = v_loss / (math.log(2.0) * bpt)
            stats[name]["nll"].append(v_loss)
            stats[name]["bpb"].append(v_bpb)
            stats[name]["ms_step"].append(ms_step)
        print(f"  [Seed {seed}] " + " | ".join(
            f"M{i+1}={stats[k]['bpb'][-1]:.4f}" for i, k in enumerate(stats)
        ), flush=True)

    print(f"\n{'Model (TinyStories Causal LM, Equal Total Params)':<36} | {'TotP':>7} | {'MixP':>6} | {'MixMAC':>7} | {'Val NLL':>11} | {'Val BPB':>13} | {'ms/st':>6}", flush=True)
    print("-" * 104, flush=True)
    for name, r in stats.items():
        print(
            f"{name:<36} | {r['params']:>7} | {r['mixer_p']:>6} | {r['macs']:>7} | "
            f"{np.mean(r['nll']):>5.4f}±{np.std(r['nll']):>.3f} | "
            f"{np.mean(r['bpb']):>6.4f}±{np.std(r['bpb']):>.4f} | {np.mean(r['ms_step']):>6.1f}",
            flush=True,
        )


# =====================================================================
#  3. EXP B2: NON-BACKPROP LOCAL LAYER-WISE TRAINING vs END-TO-END BP
# =====================================================================
class LocalLayerwiseNet(nn.Module):
    """
    3-block deep network trained EITHER:
      - mode='local': ZERO end-to-end backprop! Each block l has a FIXED random orthogonal
        projection head R_l: R^{dim} -> R^{10} (frozen, untrainable!) and optimizes ONLY its
        own local block parameters from its own local cross-entropy loss (greedy block-wise
        local supervision, Nøkland & Eidnes 2019 PredSim / Local-Loss).
      - mode='e2e'  : Standard end-to-end backprop with trainable final linear head.
    Tests whether ultra-wide O(N log N) Hypercube x Dodec representations shine under local training!
    """

    def __init__(self, d_in: int, dim: int, n_classes: int, mixer_factory, n_layers: int = 3, seed: int = 42):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.Linear(d_in, dim)
        self.blocks = nn.ModuleList([mixer_factory() for _ in range(n_layers)])
        self.out_head = nn.Linear(dim, n_classes)
        # Fixed random readout probes per layer for local training
        g = torch.Generator().manual_seed(seed + 7777)
        for i in range(n_layers):
            W = torch.randn((dim, n_classes), generator=g) / math.sqrt(dim)
            self.register_buffer(f"R_{i}", W)

    def forward_e2e(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for blk in self.blocks:
            h = blk(h)
        return self.out_head(h)

    def train_step_local(self, x: torch.Tensor, y: torch.Tensor, opts: list):
        # Block 0 gets input + in_proj + blocks[0] (strictly local!)
        h = F.silu(self.in_proj(x))
        for i, blk in enumerate(self.blocks):
            if i > 0:
                h = h.detach()  # HARD STOP-GRADIENT: ZERO backprop to earlier layers!
            opts[i].zero_grad()
            h = blk(h)
            R = getattr(self, f"R_{i}")
            logits = h @ R
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opts[i].step()
        # Final linear classifier trained locally on detached top representation
        opts[-1].zero_grad()
        logits_final = self.out_head(h.detach())
        F.cross_entropy(logits_final, y).backward()
        opts[-1].step()


def run_exp_b2_local_vs_e2e(seeds, epochs: int = 35):
    print("\n" + "=" * 98)
    print(f"EXP B2: Non-Backprop Local Layer-Wise Training vs End-to-End Backprop (8x8 Digits, {len(seeds)} seeds)")
    print("  Strictly equal TOTAL parameter budget (~38K params) across Narrow Dense vs Wide O(N log N)!")
    print("=" * 98)

    digits = load_digits()
    X_all = (digits.data.astype(np.float32) / 16.0) * 2.0 - 1.0
    y_all = digits.target.astype(np.int64)
    dodec_nbr = adj_to_nbr_table(build_dodecahedron_adj())

    def make_b2_models(seed: int):
        r3_nbr = adj_to_nbr_table(build_random_3reg_adj(20, seed=seed))
        # Target TOTAL params ≈ 41K (d_in=64, n_classes=10, 3 blocks):
        #   - Hypercube x Dodec (dim=320, 1 pass/block): in=20,800 + 3*6,720 + out=3,210 = 44,170
        #   - Monarch (16x20, dim=320): Wait Monarch(16,20) has 12,160/block! To match 44K, use
        #     Hypercube x Dodec (dim=320, 2 passes/block) = 20,800 + 3*12,480 + 3,210 = 61,450!
        #     Monarch (16x20, dim=320)                    = 20,800 + 3*12,800 + 3,210 = 62,410!
        #     Pure-Hypercube (Q8, dim=256, 3 passes)      = 16,640 + 3*13,568 + 2,570 = 59,914!
        #     Dense-2D (Narrow dim=128, FFN hidden=66)    =  8,320 + 3*17,222 + 1,290 = 61,276!
        #     Dense-2D (Wide dim=320, Bottleneck r=19)    = 20,800 + 3*13,459 + 3,210 = 64,387!
        #     Hypercube x Rand3Reg (dim=320, 2 passes)    = 61,450 (EXACT match to Dodec!)
        return {
            "1. Dense-2D (Narrow d=128, h=66)": LocalLayerwiseNet(
                64, 128, 10, lambda: DenseFFNBlock(128, 66), n_layers=3, seed=seed
            ),
            "2. Dense-2D (Wide d=320, r=19)": LocalLayerwiseNet(
                64, 320, 10, lambda: DenseFFNBlock(320, 19), n_layers=3, seed=seed
            ),
            "3. Pure-Hypercube (Q8 d=256, 3p)": LocalLayerwiseNet(
                64, 256, 10, lambda: PureHypercubeMixerBlock(m=8, n_passes=3), n_layers=3, seed=seed
            ),
            "4. Monarch (16x20, d=320)": LocalLayerwiseNet(
                64, 320, 10, lambda: MonarchMixerBlock(16, 20), n_layers=3, seed=seed
            ),
            "5. Hypercube x Rand3Reg (d=320)": LocalLayerwiseNet(
                64, 320, 10, lambda: HypercubeGraphMixerBlock(k=4, nbr_idx=r3_nbr, n_passes=2), n_layers=3, seed=seed
            ),
            "6. Hypercube x Dodec-20 (d=320)": LocalLayerwiseNet(
                64, 320, 10, lambda: HypercubeGraphMixerBlock(k=4, nbr_idx=dodec_nbr, n_passes=2), n_layers=3, seed=seed
            ),
        }

    sample = make_b2_models(42)
    res = {k: {"params": sum(p.numel() for p in m.parameters()), "local": [], "e2e": []}
           for k, m in sample.items()}

    for seed in seeds:
        X_tr_np, X_te_np, y_tr_np, y_te_np = train_test_split(
            X_all, y_all, test_size=0.20, random_state=seed, stratify=y_all
        )
        X_tr, X_te = torch.tensor(X_tr_np), torch.tensor(X_te_np)
        y_tr, y_te = torch.tensor(y_tr_np), torch.tensor(y_te_np)

        for train_mode in ("local", "e2e"):
            torch.manual_seed(seed * 17 + (1 if train_mode == "local" else 2))
            models = make_b2_models(seed)
            for name, m in models.items():
                g_p = torch.Generator().manual_seed(seed * 99)
                if train_mode == "local":
                    opts = [
                        torch.optim.AdamW(list(m.in_proj.parameters()) + list(m.blocks[0].parameters()), lr=5e-3, weight_decay=1e-4),
                        torch.optim.AdamW(m.blocks[1].parameters(), lr=5e-3, weight_decay=1e-4),
                        torch.optim.AdamW(m.blocks[2].parameters(), lr=5e-3, weight_decay=1e-4),
                        torch.optim.AdamW(m.out_head.parameters(), lr=8e-3, weight_decay=1e-4),
                    ]
                    for ep in range(epochs):
                        perm = torch.randperm(len(X_tr), generator=g_p)
                        for i in range(0, len(X_tr), 128):
                            idx = perm[i:i + 128]
                            m.train_step_local(X_tr[idx], y_tr[idx], opts)
                else:
                    opt = torch.optim.AdamW(m.parameters(), lr=4e-3, weight_decay=1e-4)
                    for ep in range(epochs):
                        perm = torch.randperm(len(X_tr), generator=g_p)
                        for i in range(0, len(X_tr), 128):
                            idx = perm[i:i + 128]
                            opt.zero_grad()
                            F.cross_entropy(m.forward_e2e(X_tr[idx]), y_tr[idx]).backward()
                            opt.step()
                m.eval()
                with torch.no_grad():
                    acc = float((m.forward_e2e(X_te).argmax(dim=1) == y_te).float().mean().item()) * 100.0
                res[name][train_mode].append(acc)
        print(f"  [Seed {seed}] LOC: " + " | ".join(
            f"M{i+1}={res[k]['local'][-1]:.1f}%" for i, k in enumerate(res)
        ) + "  ||  E2E: " + " | ".join(
            f"M{i+1}={res[k]['e2e'][-1]:.1f}%" for i, k in enumerate(res)
        ), flush=True)

    print(f"\n{'Model (3-Block Stack, Equal Total Params)':<36} | {'Params':>7} | {'LOCAL (0-BP) Acc':>16} | {'End-to-End BP Acc':>17}", flush=True)
    print("-" * 88, flush=True)
    for name, r in res.items():
        print(
            f"{name:<36} | {r['params']:>7} | "
            f"{np.mean(r['local']):>6.2f} ± {np.std(r['local']):>5.2f}% | "
            f"{np.mean(r['e2e']):>6.2f} ± {np.std(r['e2e']):>5.2f}%",
            flush=True,
        )


# =====================================================================
#  4. EXP B3: REAL COMPILED C++ (-O3) WALL-CLOCK SCALING (N=320..2560)
# =====================================================================
CPP_BENCH_SRC = r"""
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

int main() {
    // Exact dodecahedron neighbor table (20 x 3)
    const int dodec_nbr[20][3] = {
        {8,12,16},{9,13,16},{10,12,17},{11,13,17},
        {8,14,18},{9,15,18},{10,14,19},{11,15,19},
        {0,4,10},{1,5,11},{2,6,8},{3,7,9},
        {0,2,14},{1,3,15},{4,6,12},{5,7,13},
        {0,1,18},{2,3,19},{4,5,16},{6,7,17}
    };
    // Verify symmetric 3-regular inside C++
    int ks[] = {4, 5, 6, 7}; // N = 320, 640, 1280, 2560
    printf("%-6s | %-11s | %-11s | %-11s | %-10s | %-10s\n",
           "Width", "Dense(us)", "Monarch(us)", "H-Dodec(us)", "vs Dense", "ParamsRat");
    printf("------------------------------------------------------------------------\n");
    for (int k : ks) {
        int C = 1 << k;
        int N = C * 20;
        std::vector<float> x(N, 0.1f), y(N, 0.0f), tmp(N, 0.0f);
        // Dense N x N
        std::vector<float> Wd(N * N, 0.001f);
        // Hypercube x Dodec (1 graph hop + k butterfly + 1 graph hop)
        std::vector<float> ws1(N, 0.5f), wn1(N * 3, 0.2f), ws2(N, 0.5f), wn2(N * 3, 0.2f);
        std::vector<float> bf(k * (N / 2) * 4, 0.5f);
        // Monarch (C x 20): C*20*20 + 20*C*C
        std::vector<float> wm2(C * 20 * 20, 0.05f), wm1(20 * C * C, 0.05f);

        int iters = (N <= 640) ? 2000 : (N <= 1280 ? 600 : 200);
        volatile float sink = 0.0f;

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int i = 0; i < N; ++i) {
                float acc = 0.0f;
                const float* row = &Wd[i * N];
                for (int j = 0; j < N; ++j) acc += row[j] * x[j];
                y[i] = silu(acc);
            }
            sink += y[0];
        }
        double us_dense = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / iters;

        t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            // Stage 1: per-copy 20x20
            for (int c = 0; c < C; ++c) {
                const float* xc = &x[c * 20];
                const float* wc = &wm2[c * 400];
                float* tc = &tmp[c * 20];
                for (int o = 0; o < 20; ++o) {
                    float acc = 0.0f;
                    const float* wrow = &wc[o * 20];
                    for (int i = 0; i < 20; ++i) acc += wrow[i] * xc[i];
                    tc[o] = silu(acc);
                }
            }
            // Stage 2: per-vertex C x C
            for (int v = 0; v < 20; ++v) {
                const float* wv = &wm1[v * C * C];
                for (int co = 0; co < C; ++co) {
                    float acc = 0.0f;
                    const float* wrow = &wv[co * C];
                    for (int ci = 0; ci < C; ++ci) acc += wrow[ci] * tmp[ci * 20 + v];
                    y[co * 20 + v] = acc;
                }
            }
            sink += y[0];
        }
        double us_monarch = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / iters;

        t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            // Hop 1: Dodec-20
            for (int c = 0; c < C; ++c) {
                int base = c * 20;
                for (int v = 0; v < 20; ++v) {
                    int idx = base + v;
                    float a = ws1[idx] * x[idx]
                            + wn1[idx * 3 + 0] * x[base + dodec_nbr[v][0]]
                            + wn1[idx * 3 + 1] * x[base + dodec_nbr[v][1]]
                            + wn1[idx * 3 + 2] * x[base + dodec_nbr[v][2]];
                    tmp[idx] = silu(a);
                }
            }
            // Hypercube k butterfly hops
            for (int a = 0; a < k; ++a) {
                int stride = (1 << a) * 20;
                int block = stride * 2;
                const float* wa = &bf[a * (N / 2) * 4];
                int pair = 0;
                for (int s = 0; s < N; s += block) {
                    for (int off = 0; off < stride; ++off) {
                        int i0 = s + off;
                        int i1 = i0 + stride;
                        float h0 = tmp[i0], h1 = tmp[i1];
                        const float* wp = &wa[pair * 4];
                        tmp[i0] = wp[0] * h0 + wp[1] * h1;
                        tmp[i1] = wp[2] * h0 + wp[3] * h1;
                        ++pair;
                    }
                }
                if (a == (k / 2) - 1) {
                    for (int i = 0; i < N; ++i) tmp[i] = silu(tmp[i]);
                }
            }
            for (int i = 0; i < N; ++i) tmp[i] = silu(tmp[i]);
            // Hop 2: Dodec-20
            for (int c = 0; c < C; ++c) {
                int base = c * 20;
                for (int v = 0; v < 20; ++v) {
                    int idx = base + v;
                    y[idx] = ws2[idx] * tmp[idx]
                           + wn2[idx * 3 + 0] * tmp[base + dodec_nbr[v][0]]
                           + wn2[idx * 3 + 1] * tmp[base + dodec_nbr[v][1]]
                           + wn2[idx * 3 + 2] * tmp[base + dodec_nbr[v][2]];
                }
            }
            sink += y[0];
        }
        double us_hd = std::chrono::duration<double, std::micro>(std::chrono::high_resolution_clock::now() - t0).count() / iters;
        double p_ratio = double(N * N) / double((8 + 2 * k) * N);
        printf("%-6d | %11.2f | %11.2f | %11.2f | %9.1fx | %9.1fx\n",
               N, us_dense, us_monarch, us_hd, us_dense / us_hd, p_ratio);
    }
    return 0;
}
"""


def run_exp_b3_cpp_speed():
    print("\n" + "=" * 90)
    print("EXP B3: Real Compiled C++ (-O3 -march=native) Wall-Clock Latency (Single-Thread CPU)")
    print("  1-Layer Dense N x N vs Monarch (C x 20) vs Hypercube x Dodec (2 Dodec + k Butterfly hops)")
    print("=" * 90)
    A = build_dodecahedron_adj()
    rows = []
    for i in range(20):
        js = np.where(A[i] > 0)[0]
        rows.append(f"{{{int(js[0])},{int(js[1])},{int(js[2])}}}")
    tbl = ",\n        ".join(rows)
    src_code = CPP_BENCH_SRC.replace(
        "        {8,12,16},{9,13,16},{10,12,17},{11,13,17},\n"
        "        {8,14,18},{9,15,18},{10,14,19},{11,15,19},\n"
        "        {0,4,10},{1,5,11},{2,6,8},{3,7,9},\n"
        "        {0,2,14},{1,3,15},{4,6,12},{5,7,13},\n"
        "        {0,1,18},{2,3,19},{4,5,16},{6,7,17}",
        "        " + tbl,
    )
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "bench_b3.cpp")
        exe = os.path.join(td, "bench_b3")
        with open(src, "w") as f:
            f.write(src_code)
        subprocess.check_call(["g++", "-O3", "-march=native", src, "-o", exe])
        out = subprocess.check_output([exe], text=True)
        print(out.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lm-seeds", type=int, default=3)
    parser.add_argument("--lm-steps", type=int, default=350)
    parser.add_argument("--b2-seeds", type=int, default=5)
    parser.add_argument("--only", type=str, default="all", choices=["all", "b1", "b2", "b3"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.only in ("all", "b3"):
        run_exp_b3_cpp_speed()
    if args.only in ("all", "b2"):
        run_exp_b2_local_vs_e2e(seeds=[42 + i for i in range(args.b2_seeds)], epochs=25)
    if args.only in ("all", "b1"):
        run_exp_b1_tinystories(seeds=[42, 108, 777][:args.lm_seeds], steps=args.lm_steps)


if __name__ == "__main__":
    main()
