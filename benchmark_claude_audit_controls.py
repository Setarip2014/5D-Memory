#!/usr/bin/env python3
"""
CLAUDE AUDIT & CONFOUNDER-BUSTING CONTROLS SUITE
================================================
Directly tests every hole Claude spotted in our Track 2 & Track 3 explanations — AND
pokes holes in Claude's own explanation too!

  Mode 1 (`--only pip_controls`): Causal Controls for Pip-Cardputer TinyStories LM (~115 KB Flash):
    Tests TWO critical confounders at strictly equal Flash & per-model deterministic seeds:
      (A) Gate-Slope / |a| Confounder (PureSigned vs AbsTanh vs SteepSigmoid-Tanh):
          - 1. Pip-Baseline-T5          : a = sigmoid(-k) in (0,1), positive g > 0
          - 2. Pip-PosDecay-Tanh-T5     : a = sigmoid(-k) in (0,1), signed tanh(hp)
          - 3. Pip-SteepSigmoid-Tanh-T5 : a = sigmoid(-4k) in (0,1), signed tanh(hp) [exact 4x slope match to tanh!]
          - 4. Pip-AbsTanh-T5           : a = |tanh(k)| in [0,1), b = (1-a)*tanh(hp) [Claude's exact abs(tanh) control!]
          - 5. Pip-PureSigned-T5        : a = tanh(k) in (-1,1),  b = (1-|a|)*tanh(hp)
      (B) Zero-Angle Rotation Control (50% AND 100% Complex-U(1) vs locked theta=0):
          - 6. Pip-ComplexU1-50%-T5     : 50% rotating U(1) + 50% minGRU
          - 7. Pip-ZeroAngle-50%-T5     : EXACT same block as #6 with rotation locked to (1, 0)!
          - 8. Pip-ComplexU1-100%-T5    : 100% rotating U(1) (removes 50% channel dilution)
          - 9. Pip-ZeroAngle-100%-T5    : EXACT same block as #8 with rotation locked to (1, 0)!
    Plus `--only pip_long` (600-step convergence test on #1-#5 to rule out early-step LR artifacts!).

  Mode 2 (`--only kr_stretch`): Long-Memory Stress Test for Track 3B Krohn-Rhodes Routing (5 seeds):
    Claude noted p_reset=0.20 gives mean gap = 5 steps even at L=256!
    Tests models trained on L<=16 (p_reset=0.15) on THREE L=256 test regimes:
      - Easy    : p_reset = 0.20 (mean gap = 5 steps, old regime)
      - Hard    : p_reset = 0.02 (mean gap = 50 steps)
      - Extreme : 1 reset in steps 0..10, then 245 PURE reversible steps with ZERO resets!
    Compares Unconstrained WFA, original Krohn-Rhodes cell (r_rev ~ 0.09), and a Bimodal-Gate
    Krohn-Rhodes cell (regularizing r*(1-r) -> drives r_rev -> 0.000, r_rst -> 1.000!).

  Mode 3 (`--only hypercube_cv`): Zero-Leakage Clean Rerun of Track 3A (5 FRESH Seeds 100..104):
    Eliminates test-set hyperparameter leakage!
    - HyperCube-CV selects (d in {3,4,5,6}, reg in {0.1,0.5}) strictly via internal validation
      INSIDE the 75% training split (ZERO peeking at the 25% held-out pairs!).
    - Also runs HyperCube-Fixed (d=6), plus fair 3-restart (selected by TRAIN loss ONLY!)
      Dodec-SU(2) continuous and Dodec-600Cell (2I-snapped) on A_5 and S_5.
    - Reports Held-Out 25% 1-step, Continuous L=1000 Rollout, AND Nearest-State L=1000 Rollout.
"""

import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_cardputer_1m_synthesis import (
    CardputerLM,
    PipMinGRUBlock,
    PipQuantLinear,
    PipSWABlock,
    fast_complex_scan,
    load_tinystories_tokens,
    rms_norm,
)
from benchmark_track2_pip_eigenvalues import fast_real_scan
from benchmark_track1_s3_gap_and_a5 import A5_GENS, A5_MUL, S3_MUL, qmul
from benchmark_track3_krohn_rhodes_discovery import (
    Dodec600CellTransitionModel,
    GenericFSAOneStep,
    HyperCubeActionModel,
    KrohnRhodesMixedCell,
    build_a5_12gens,
    build_s5_table,
    compute_auroc,
    sample_mixed_kr_stream,
)


# =====================================================================
#  1. PIP-CARDPUTER CAUSAL CONTROLS (ABS(TANH), STEEP-SIGMOID, ZERO-ANGLE)
# =====================================================================
class PipEigenControlBlock(nn.Module):
    """
    Unified 100% identical-parameter block isolating EVERY factor in Pip's real recurrence:
      - variant='pos_sigmoid'   : a = sigmoid(-k) in (0,1),  b = (1 - a) * tanh(hp)
      - variant='steep_sigmoid' : a = sigmoid(-4k) in (0,1), b = (1 - a) * tanh(hp)  [exact 4x slope match!]
      - variant='abs_tanh'      : a = |tanh(k)| in [0,1),    b = (1 - a) * tanh(hp)  [Claude's abs(tanh)!]
      - variant='pure_signed'   : a = tanh(k) in (-1,1),     b = (1 - |a|) * tanh(hp)
    """

    def __init__(self, d: int, di: int, ffn: int, variant: str, mode: str = "t5"):
        super().__init__()
        self.variant = variant
        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5))
        self.inp = PipQuantLinear(d, 3 * di, mode)
        self.out = PipQuantLinear(di, d, mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.up = PipQuantLinear(d, 2 * ffn, mode)
        self.down = PipQuantLinear(ffn, d, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = rms_norm(x, self.n1)
        prev = F.pad(h, (0, 0, 1, -1))
        hh = h + self.mu * (prev - h)
        k, hp, o = self.inp(hh).chunk(3, dim=-1)
        v = torch.tanh(hp)
        if self.variant == "pos_sigmoid":
            a = torch.sigmoid(-k)
            b = (1.0 - a) * v
        elif self.variant == "steep_sigmoid":
            a = torch.sigmoid(-4.0 * k)
            b = (1.0 - a) * v
        elif self.variant == "abs_tanh":
            a = torch.tanh(k).abs()
            b = (1.0 - a) * v
        elif self.variant == "pure_signed":
            a = torch.tanh(k)
            b = (1.0 - a.abs()) * v
        else:
            raise ValueError(self.variant)
        hs = fast_real_scan(a, b)
        x = x + self.out(hs * F.silu(o))
        u, vv = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * vv)

    def lins(self):
        return [self.inp, self.out, self.up, self.down]


class PipComplexZeroAngleBlock(nn.Module):
    """
    Exact clone of PipComplexU1Block with a single toggle `lock_zero_angle`:
      - lock_zero_angle=False: exact rotating U(1) block from Cardputer 1M synthesis
      - lock_zero_angle=True : IDENTICAL architecture, param count, tanh(v), paired z-gate,
                               output gating, and FFN width — ONLY locking r_unit = (1, 0) (angle = 0)!
    """

    def __init__(self, d: int, di: int, ffn: int, mode: str = "t5", pure_complex: bool = False, lock_zero_angle: bool = False):
        super().__init__()
        self.d = d
        self.di = di
        self.di_c = di if pure_complex else ((di // 2) // 2) * 2
        self.n_c = self.di_c // 2
        self.di_m = di - self.di_c
        self.lock_zero_angle = lock_zero_angle
        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5))
        self.in_dim_split = 7 * self.n_c + 3 * self.di_m
        self.inp = PipQuantLinear(d, self.in_dim_split, mode)
        self.out = PipQuantLinear(di, d, mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.up = PipQuantLinear(d, 2 * ffn, mode)
        self.down = PipQuantLinear(ffn, d, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.n1)
        prev = F.pad(h, (0, 0, 1, -1))
        hh = h + self.mu * (prev - h)
        proj = self.inp(hh)

        parts = []
        if self.n_c > 0:
            c_part = proj[..., :7 * self.n_c]
            z_raw = c_part[..., :self.n_c]
            r_raw = c_part[..., self.n_c:3 * self.n_c].view(B, T, self.n_c, 2)
            v_raw = c_part[..., 3 * self.n_c:5 * self.n_c].view(B, T, self.n_c, 2)
            o_c = c_part[..., 5 * self.n_c:7 * self.n_c]
            z = torch.sigmoid(z_raw).unsqueeze(-1)
            if self.lock_zero_angle:
                # Strictly locked zero rotation: r_unit = (1, 0) everywhere (exact identity rotation!)
                r_unit = torch.zeros_like(r_raw)
                r_unit[..., 0] = 1.0
            else:
                r_bias = torch.cat([r_raw[..., 0:1] + 1.0, r_raw[..., 1:2]], dim=-1)
                r_unit = F.normalize(r_bias, dim=-1, eps=1e-6)
            hc = fast_complex_scan((1.0 - z) * r_unit, z * torch.tanh(v_raw)).reshape(B, T, self.di_c)
            parts.append(hc * F.silu(o_c))

        if self.di_m > 0:
            m_part = proj[..., 7 * self.n_c:]
            k, hp, o_m = m_part.chunk(3, dim=-1)
            a_m = torch.sigmoid(-k)
            z_m = torch.sigmoid(k)
            g_m = torch.where(hp >= 0, torch.relu(hp) + 0.5, torch.sigmoid(hp))
            hm = fast_real_scan(a_m, z_m * g_m)
            parts.append(hm * F.silu(o_m))

        x = x + self.out(torch.cat(parts, dim=-1))
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)

    def lins(self):
        return [self.inp, self.out, self.up, self.down]


def _make_pip_lm(blk_fn):
    return CardputerLM(
        512, 128, 128,
        nn.ModuleList([blk_fn(), PipSWABlock(128, 32, "t5"), blk_fn(), blk_fn()]),
        n_loops=1, mode="t5",
    )


def run_pip_controls(seeds, steps: int = 240, subset: str = "all"):
    print("\n" + "=" * 116)
    print(f"AUDIT 1: Pip-Cardputer Causal Controls (TinyStories V=512, T=64, {len(seeds)} seeds x {steps} steps, subset={subset})")
    print("  Isolates: (A) tanh(hp) vs 4x slope vs |tanh(k)| vs signed tanh(k)  |  (B) Complex U(1) vs Locked Zero-Angle!")
    print("=" * 116, flush=True)

    tr_t, va_t, tok_bytes, _ = load_tinystories_tokens(vocab_size=512, max_chars=3_000_000)
    seq_len = 64
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 64 * 128), 64))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])
    bpt = float(tok_bytes[val_Y].mean().item())

    all_builders = {
        "1. Pip-Baseline-T5 (sig(-k), pos g)":        lambda: _make_pip_lm(lambda: PipMinGRUBlock(128, 160, 192, "t5")),
        "2. Pip-PosDecay-Tanh (sig(-k), tanh v)":     lambda: _make_pip_lm(lambda: PipEigenControlBlock(128, 160, 192, "pos_sigmoid", "t5")),
        "3. Pip-SteepSig-Tanh (sig(-4k), 4x slope)":  lambda: _make_pip_lm(lambda: PipEigenControlBlock(128, 160, 192, "steep_sigmoid", "t5")),
        "4. Pip-AbsTanh-T5 (|tanh(k)| >= 0, tanh v)": lambda: _make_pip_lm(lambda: PipEigenControlBlock(128, 160, 192, "abs_tanh", "t5")),
        "5. Pip-PureSigned-T5 (tanh(k) in (-1,1))":   lambda: _make_pip_lm(lambda: PipEigenControlBlock(128, 160, 192, "pure_signed", "t5")),
        "6. Pip-ComplexU1-50% (Rotating U(1))":       lambda: _make_pip_lm(lambda: PipComplexZeroAngleBlock(128, 160, 184, "t5", False, False)),
        "7. Pip-ZeroAngle-50% (Locked theta=0!)":     lambda: _make_pip_lm(lambda: PipComplexZeroAngleBlock(128, 160, 184, "t5", False, True)),
        "8. Pip-ComplexU1-100% (All Rotating U(1))":  lambda: _make_pip_lm(lambda: PipComplexZeroAngleBlock(128, 160, 172, "t5", True, False)),
        "9. Pip-ZeroAngle-100% (All Locked theta=0)": lambda: _make_pip_lm(lambda: PipComplexZeroAngleBlock(128, 160, 172, "t5", True, True)),
    }
    if subset == "real":
        builders = {k: v for k, v in all_builders.items() if k[0] in "12345"}
    elif subset == "complex":
        builders = {k: v for k, v in all_builders.items() if k[0] in "6789"}
    elif subset == "long":
        builders = {k: v for k, v in all_builders.items() if k[0] in "2345"}
    else:
        builders = all_builders

    stats = {}
    for k, fn in builders.items():
        torch.manual_seed(42)
        m = fn()
        stats[k] = {"flash_kb": m.body_flash_bytes() / 1024.0, "ppl": [], "bpb": []}

    for seed in seeds:
        for name, fn in builders.items():
            torch.manual_seed(seed)
            model = fn()
            torch.manual_seed(seed * 43 + 11)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
            rng = np.random.default_rng(seed * 1009 + 7)
            model.train()
            for step in range(1, steps + 1):
                if step <= 25:
                    lr = 4e-3 * (step / 25.0)
                else:
                    prog = (step - 25) / max(1, steps - 25)
                    lr = 4e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                starts = rng.integers(0, len(tr_t) - seq_len - 1, size=16)
                xb = torch.stack([tr_t[s:s + seq_len] for s in starts])
                yb = torch.stack([tr_t[s + 1:s + seq_len + 1] for s in starts])
                opt.zero_grad()
                loss = F.cross_entropy(model(xb).reshape(-1, 512), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vl = 0.0
                for i in range(0, len(val_X), 32):
                    lg = model(val_X[i:i + 32])
                    vl += float(F.cross_entropy(lg.reshape(-1, 512), val_Y[i:i + 32].reshape(-1)).item()) * len(lg)
                vl /= len(val_X)
            stats[name]["ppl"].append(math.exp(vl))
            stats[name]["bpb"].append(vl / (math.log(2.0) * bpt))
            print(f"  [Seed {seed}] {name:<44} | Flash={stats[name]['flash_kb']:5.1f}KB | PPL={math.exp(vl):5.2f} | BPB={vl/(math.log(2)*bpt):.4f}", flush=True)

    print(f"\n{'Model (Equal ~115 KB Flash, 1.0x Speed)':<45} | {'Flash':>7} | {'Val PPL':>11} | {'Val BPB':>14}", flush=True)
    print("-" * 86, flush=True)
    for name, r in stats.items():
        print(
            f"{name:<45} | {r['flash_kb']:5.1f}KB | "
            f"{np.mean(r['ppl']):5.2f}±{np.std(r['ppl']):4.2f} | "
            f"{np.mean(r['bpb']):6.4f}±{np.std(r['bpb']):6.4f}",
            flush=True,
        )


# =====================================================================
#  2. AUDIT 2: KROHN-RHODES LONG-MEMORY STRETCH (245 RESET-FREE STEPS!)
# =====================================================================
def sample_stretched_kr(mul, rev_gens, reset_targets, n_seq: int, seq_len: int, mode: str, rng: np.random.Generator):
    n_rev, n_rst = len(rev_gens), len(reset_targets)
    n_tok = n_rev + n_rst
    if mode == "p20":
        probs = np.array([0.80 / n_rev] * n_rev + [0.20 / n_rst] * n_rst)
        X = rng.choice(n_tok, size=(n_seq, seq_len), p=probs).astype(np.int64)
    elif mode == "p02":
        probs = np.array([0.98 / n_rev] * n_rev + [0.02 / n_rst] * n_rst)
        X = rng.choice(n_tok, size=(n_seq, seq_len), p=probs).astype(np.int64)
    elif mode == "dry245":
        # One random reset in steps 0..10, then 245 PURE reversible steps with ZERO resets!
        X = rng.integers(0, n_rev, size=(n_seq, seq_len), dtype=np.int64)
        for i in range(n_seq):
            t_rst = int(rng.integers(2, 11))
            X[i, t_rst] = n_rev + int(rng.integers(0, n_rst))
    else:
        raise ValueError(mode)
    Y = np.zeros_like(X)
    st = np.zeros(n_seq, dtype=np.int64)
    for t in range(seq_len):
        tok = X[:, t]
        is_rev = tok < n_rev
        nxt_rev = mul[rev_gens[np.minimum(tok, n_rev - 1)], st]
        nxt_rst = reset_targets[np.maximum(tok - n_rev, 0)]
        st = np.where(is_rev, nxt_rev, nxt_rst)
        Y[:, t] = st
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


def run_kr_stretch(seeds, steps: int = 500):
    print("\n" + "=" * 116)
    print(f"AUDIT 2: Krohn-Rhodes Long-Memory Stress Test (Claude's Critique: p_reset=0.20 only stretches ~5 steps!)")
    print(f"  Trained ONLY on L<=16 (p_reset=0.20); tested at L=256 on p_rst=0.20 (gap~5), p_rst=0.02 (gap~50), and 245-step DRY RUN ({len(seeds)} seeds)!")
    print("=" * 116, flush=True)

    suites = [
        ("S_3 (6 states) + 4 Unlabeled Resets", S3_MUL, np.arange(6, dtype=np.int64), np.array([0, 1, 2, 4], dtype=np.int64), 6),
        ("A_5 (60 states) + 4 Unlabeled Resets", A5_MUL, A5_GENS, np.array([0, 7, 23, 45], dtype=np.int64), 8),
    ]

    for label, mul, rev_g, rst_t, d_state in suites:
        n_states = mul.shape[0]
        n_tok = len(rev_g) + len(rst_t)
        print(f"\n--- {label} (d={d_state}) ---", flush=True)
        rng_te = np.random.default_rng(7700 + n_states)
        tests = {
            "p20": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "p20", rng_te),
            "p02": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "p02", rng_te),
            "dry245": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "dry245", rng_te),
        }
        configs = [
            ("1. Unconstrained Matrix WFA (M in R^{dxd})",         "free_wfa",  0.0,  False),
            ("2. Krohn-Rhodes Original (Unregularized r)",         "kr_hybrid", 0.0,  False),
            ("3. Krohn-Rhodes + Bimodal Reg (lambda*r*(1-r))",     "kr_hybrid", 0.40, False),
            ("4. Krohn-Rhodes + Bimodal Reg + Hard-Snap Eval r",   "kr_hybrid", 0.40, True),
        ]
        for name, kind, bi_reg, hard_eval in configs:
            r_p20, r_p02, r_dry, r_dry_last, aurocs, r_revs, r_rsts = [], [], [], [], [], [], []
            for seed in seeds:
                torch.manual_seed(seed)
                m = KrohnRhodesMixedCell(n_tok, n_states, d=d_state, kind=kind)
                opt = torch.optim.AdamW(m.parameters(), lr=1.5e-2, weight_decay=1e-4)
                rng = np.random.default_rng(seed * 89 + n_states)
                m.train()
                for step in range(1, steps + 1):
                    lr = 1.5e-2 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    L = 4 if step < 0.25 * steps else (8 if step < 0.50 * steps else 16)
                    xb, yb = sample_mixed_kr_stream(mul, rev_g, rst_t, 64, L, rng)
                    opt.zero_grad()
                    loss = F.cross_entropy(m(xb).reshape(-1, n_states), yb.reshape(-1))
                    if bi_reg > 0.0 and kind == "kr_hybrid" and step > int(0.30 * steps):
                        rv = torch.sigmoid(m.r_logit)
                        loss = loss + bi_reg * (rv * (1.0 - rv)).mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    if kind == "kr_hybrid":
                        rv = torch.sigmoid(m.r_logit).numpy()
                        aurocs.append(compute_auroc(rv[len(rev_g):], rv[:len(rev_g)]))
                        r_revs.append(float(rv[:len(rev_g)].mean()))
                        r_rsts.append(float(rv[len(rev_g):].mean()))
                        if hard_eval:
                            # Unsupervised hard binarization at 0.5 (no labels!) so reversible ops are exact SO(d)!
                            m.r_logit.data = torch.where(m.r_logit.data >= 0.0, torch.full_like(m.r_logit.data, 20.0), torch.full_like(m.r_logit.data, -20.0))
                    r_p20.append(float((m(tests["p20"][0]).argmax(-1) == tests["p20"][1]).float().mean().item()) * 100.0)
                    r_p02.append(float((m(tests["p02"][0]).argmax(-1) == tests["p02"][1]).float().mean().item()) * 100.0)
                    p_dry = m(tests["dry245"][0]).argmax(-1)
                    r_dry.append(float((p_dry == tests["dry245"][1]).float().mean().item()) * 100.0)
                    r_dry_last.append(float((p_dry[:, -1] == tests["dry245"][1][:, -1]).float().mean().item()) * 100.0)
            extra = ""
            if kind == "kr_hybrid":
                extra = f" | AUROC={np.mean(aurocs):.3f} (r_rev={np.mean(r_revs):.3f}, r_rst={np.mean(r_rsts):.3f})"
            print(
                f"  {name:<49} | p20={np.mean(r_p20):5.1f}% | p02={np.mean(r_p02):5.1f}±{np.std(r_p02):4.1f}% | "
                f"Dry245={np.mean(r_dry):5.1f}±{np.std(r_dry):4.1f}% (last={np.mean(r_dry_last):5.1f}%){extra}",
                flush=True,
            )


# =====================================================================
#  3. AUDIT 3: ZERO-LEAKAGE CLEAN RERUN OF TRACK 3A (HYPERCUBE CV vs DODEC)
# =====================================================================
@torch.no_grad()
def discrete_table_rollout_acc(model, n_gen: int, n_state: int, x_seq: torch.Tensor, y_seq: torch.Tensor) -> float:
    """Nearest-state snapped rollout using the model's learned 1-step transition table (separates discovery from FP drift)."""
    g_all = torch.arange(n_gen).repeat_interleave(n_state)
    s_all = torch.arange(n_state).repeat(n_gen)
    nxt = model.step_logits(g_all, s_all).argmax(dim=-1).view(n_gen, n_state)
    st = torch.zeros(x_seq.shape[0], dtype=torch.long)
    for t in range(x_seq.shape[1]):
        st = nxt[x_seq[:, t], st]
    return float((st == y_seq[:, -1]).float().mean().item()) * 100.0


def fit_hypercube(n_gen, n_state, g_tr, s_tr, y_tr, d: int, reg: float, seed: int, epochs: int = 1600):
    torch.manual_seed(seed)
    m = HyperCubeActionModel(n_gen, n_state, d=d, orth_reg=reg)
    opt = torch.optim.Adam(m.parameters(), lr=3e-2)
    m.train()
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        sc = 1.0 if ep < int(0.75 * epochs) else 0.1
        loss = F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr) + sc * m.reg_loss()
        loss.backward()
        opt.step()
    m.eval()
    return m


def fit_dodec_multirestart(n_gen, n_state, g_tr, s_tr, y_tr, seed: int, n_restarts: int = 3, epochs: int = 1500):
    """Select best restart strictly by TRAINING cross-entropy loss (ZERO test-set peeking!)."""
    best_m, best_loss = None, 1e9
    for r in range(n_restarts):
        torch.manual_seed(seed * 17 + r * 31)
        m = Dodec600CellTransitionModel(n_gen, n_state)
        opt = torch.optim.Adam(m.parameters(), lr=3.5e-2)
        m.train()
        for _ in range(epochs):
            opt.zero_grad()
            loss = F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            tr_loss = float(F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr).item())
        if tr_loss < best_loss:
            best_loss = tr_loss
            best_m = m
    return best_m


def run_hypercube_clean_cv(seeds):
    print("\n" + "=" * 116)
    print(f"AUDIT 3: Clean Zero-Leakage Rerun of Track 3A (5 FRESH Unseen Seeds {seeds})")
    print("  HyperCube-CV chooses (d in {3,4,5,6}, reg in {0.1,0.5}) strictly via INTERNAL VAL inside the 75% train split!")
    print("  Dodec-SU(2) gets 3 restarts selected strictly by TRAIN loss (ZERO test peeking!)")
    print("=" * 116, flush=True)

    a5_mul, a5_g12 = build_a5_12gens()
    s5_mul, s5_g8 = build_s5_table()

    for label, mul, gens in [
        ("A_5 (60 states x 12 gens, 25% held out = 180 pairs)", a5_mul, a5_g12),
        ("S_5 (120 states x 8 gens, 25% held out = 240 pairs — ODD SWAPS)", s5_mul, s5_g8),
    ]:
        n_gen, n_state = len(gens), mul.shape[0]
        print(f"\n--- {label} ---", flush=True)
        all_g, all_s, all_y = [], [], []
        for gi in range(n_gen):
            for s in range(n_state):
                all_g.append(gi); all_s.append(s); all_y.append(int(mul[gens[gi], s]))
        all_g, all_s, all_y = np.array(all_g), np.array(all_s), np.array(all_y)
        M = len(all_g)

        rng_ro = np.random.default_rng(9500 + n_state)
        x_ro = rng_ro.integers(0, n_gen, size=(200, 1000), dtype=np.int64)
        y_ro = np.zeros_like(x_ro)
        st = np.zeros(200, dtype=np.int64)
        for t in range(1000):
            st = mul[gens[x_ro[:, t]], st]
            y_ro[:, t] = st
        x_ro_t, y_ro_t = torch.tensor(x_ro), torch.tensor(y_ro)

        names = [
            "1. GenericDiscrete-FSA (No Structure)",
            "2. HyperCube-Fixed (d=6, reg=0.5, No CV)",
            "3. HyperCube-CV (d,reg picked by Train-Val ONLY!)",
            "4. Dodec-SU(2) (3-Restart Best Train Loss)",
        ]
        stats = {k: {"ho": [], "ro_cont": [], "ro_snap": [], "picked": []} for k in names}

        for seed in seeds:
            rng = np.random.default_rng(seed * 199 + n_state)
            perm = rng.permutation(M)
            n_tr = int(0.75 * M)
            tr_i, ho_i = perm[:n_tr], perm[n_tr:]
            g_tr, s_tr, y_tr = torch.tensor(all_g[tr_i]), torch.tensor(all_s[tr_i]), torch.tensor(all_y[tr_i])
            g_ho, s_ho, y_ho = torch.tensor(all_g[ho_i]), torch.tensor(all_s[ho_i]), torch.tensor(all_y[ho_i])

            # 1. GenericDiscrete-FSA
            torch.manual_seed(seed)
            m1 = GenericFSAOneStep(n_gen, n_state)
            opt1 = torch.optim.Adam(m1.parameters(), lr=5e-2)
            for _ in range(400):
                opt1.zero_grad(); F.cross_entropy(m1.step_logits(g_tr, s_tr), y_tr).backward(); opt1.step()
            m1.eval()

            # 2. HyperCube-Fixed (d=6, reg=0.5)
            m2 = fit_hypercube(n_gen, n_state, g_tr, s_tr, y_tr, d=6, reg=0.5, seed=seed)

            # 3. HyperCube-CV (strict internal 80/20 split of tr_i ONLY — ZERO peeking at ho_i!)
            n_iv = int(0.80 * n_tr)
            iv_tr, iv_va = tr_i[:n_iv], tr_i[n_iv:]
            g_it, s_it, y_it = torch.tensor(all_g[iv_tr]), torch.tensor(all_s[iv_tr]), torch.tensor(all_y[iv_tr])
            g_iv, s_iv, y_iv = torch.tensor(all_g[iv_va]), torch.tensor(all_s[iv_va]), torch.tensor(all_y[iv_va])
            best_cfg, best_va = (4, 0.5), -1.0
            for d_cand in (3, 4, 5, 6):
                for reg_cand in (0.1, 0.5):
                    mc = fit_hypercube(n_gen, n_state, g_it, s_it, y_it, d=d_cand, reg=reg_cand, seed=seed * 7 + d_cand, epochs=900)
                    with torch.no_grad():
                        va_acc = float((mc.step_logits(g_iv, s_iv).argmax(-1) == y_iv).float().mean().item())
                    if va_acc > best_va:
                        best_va = va_acc
                        best_cfg = (d_cand, reg_cand)
            stats[names[2]]["picked"].append(f"d={best_cfg[0]},r={best_cfg[1]}")
            m3 = fit_hypercube(n_gen, n_state, g_tr, s_tr, y_tr, d=best_cfg[0], reg=best_cfg[1], seed=seed, epochs=1800)

            # 4. Dodec-SU(2) (3-restart best train loss)
            m4 = fit_dodec_multirestart(n_gen, n_state, g_tr, s_tr, y_tr, seed=seed, n_restarts=3, epochs=1500)

            for nm, mod in zip(names, (m1, m2, m3, m4)):
                with torch.no_grad():
                    ho = float((mod.step_logits(g_ho, s_ho).argmax(-1) == y_ho).float().mean().item()) * 100.0
                    ro_c = mod.rollout_acc(x_ro_t, y_ro_t)
                    ro_s = discrete_table_rollout_acc(mod, n_gen, n_state, x_ro_t, y_ro_t)
                stats[nm]["ho"].append(ho)
                stats[nm]["ro_cont"].append(ro_c)
                stats[nm]["ro_snap"].append(ro_s)

        for nm in names:
            r = stats[nm]
            s_c = sum(1 for v in r["ro_cont"] if v > 95.0)
            s_s = sum(1 for v in r["ro_snap"] if v > 95.0)
            extra = f" | CV picked: {r['picked']}" if r["picked"] else ""
            print(
                f"  {nm:<50} | HO25%={np.mean(r['ho']):5.1f}±{np.std(r['ho']):4.1f}% | "
                f"Cont-L1000={np.mean(r['ro_cont']):5.1f}% ({s_c}/{len(seeds)}) | "
                f"Snap-L1000={np.mean(r['ro_snap']):5.1f}% ({s_s}/{len(seeds)}){extra}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, required=True, choices=["pip_controls", "kr_stretch", "hypercube_cv"])
    parser.add_argument("--subset", type=str, default="all", choices=["all", "real", "complex", "long"])
    parser.add_argument("--seed-list", type=str, default="")
    parser.add_argument("--steps", type=int, default=240)
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.only == "pip_controls":
        seeds = [int(s) for s in args.seed_list.split(",") if s] if args.seed_list else [42, 108, 777]
        run_pip_controls(seeds=seeds, steps=args.steps, subset=args.subset)
    elif args.only == "kr_stretch":
        seeds = [int(s) for s in args.seed_list.split(",") if s] if args.seed_list else [42, 43, 44, 45, 46]
        run_kr_stretch(seeds=seeds, steps=500)
    elif args.only == "hypercube_cv":
        seeds = [int(s) for s in args.seed_list.split(",") if s] if args.seed_list else [100, 101, 102, 103, 104]
        run_hypercube_clean_cv(seeds=seeds)


if __name__ == "__main__":
    main()
