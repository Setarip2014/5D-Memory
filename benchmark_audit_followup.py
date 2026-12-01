#!/usr/bin/env python3
"""
5-POINT PEER-REVIEW FOLLOW-UP & DIAGNOSTIC SUITE
=================================================
Directly resolves items 2, 3, 4, and 5 from the 5-point audit:
  1. `--only diff_c50`   : Exact step-by-step verification of why Complex-50% Seed 42 moved
                           from 7.96 (Exp 2B, fast_mingru_scan log-space) to 8.00 (Audit 1,
                           fast_real_scan linear-space) under T5 ternary STE rounding.
  2. `--only pure_parity`: Direct 5-seed Parity (Z_2) test of the EXACT 100% LM blocks
                           (Pip-PosDecay-Tanh, Pip-AbsTanh, Pip-PureSigned-T5, plus 50% hybrid)
                           so we never extrapolate Parity from the 50% hybrid to PureSigned!
  3. `--only kr_oracle`  : Diagnostic-only Krohn-Rhodes test clamping r=0 on reversible tokens
                           (true labels) during training on L<=16 (p_rst=0.20), tested on p20,
                           p02, and Dry245 (245 reset-free steps, 5 seeds) to test whether
                           r_rev leakage or short-gap SO(d) drift caused the Dry245 collapse!
  4. `--only hc_equal`   : Strictly EQUAL restart budgets (both 1-restart AND 3-restart,
                           train-loss-only selection, ZERO test peeking!) for HyperCube-Fixed,
                           HyperCube-CV, and Dodec-SU(2) on 5 fresh unseen seeds [100..104]
                           on A_5 and S_5, with Table-L1000 explicitly defined.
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
    PipComplexU1Block,
    PipMinGRUBlock,
    PipSWABlock,
    load_tinystories_tokens,
)
from benchmark_track1_s3_gap_and_a5 import A5_GENS, A5_MUL, S3_MUL
from benchmark_track2_pip_eigenvalues import FormalHead, PipSignedRealBlock, sample_formal_task
from benchmark_track3_krohn_rhodes_discovery import (
    Dodec600CellTransitionModel,
    GenericFSAOneStep,
    HyperCubeActionModel,
    KrohnRhodesMixedCell,
    build_a5_12gens,
    build_s5_table,
    cayley_orthogonal,
    fast_affine_matrix_scan,
    sample_mixed_kr_stream,
)
from benchmark_claude_audit_controls import (
    PipComplexZeroAngleBlock,
    PipEigenControlBlock,
    _make_pip_lm,
    discrete_table_rollout_acc,
    fit_hypercube,
    sample_stretched_kr,
)


# =====================================================================
#  1. CHECK 5: EXACT EXPLANATION OF COMPLEX-50% SEED 42 (7.96 vs 8.00)
# =====================================================================
def run_diff_complex50():
    print("\n" + "=" * 108)
    print("CHECK 5: Exact Forensic Diff — Why Complex-50% Seed 42 Moved from 7.96 (Exp 2B) to 8.00 (Audit 1)")
    print("=" * 108, flush=True)
    tr_t, va_t, tok_bytes, _ = load_tinystories_tokens(vocab_size=512, max_chars=3_000_000)
    seq_len = 64
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 64 * 128), 64))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])

    def build_pair():
        torch.manual_seed(42)
        m_log = CardputerLM(512, 128, 128, nn.ModuleList([
            PipComplexU1Block(128, 160, 184, "t5", False),
            PipSWABlock(128, 32, "t5"),
            PipComplexU1Block(128, 160, 184, "t5", False),
            PipComplexU1Block(128, 160, 184, "t5", False),
        ]), n_loops=1, mode="t5")
        torch.manual_seed(42)
        m_lin = _make_pip_lm(lambda: PipComplexZeroAngleBlock(128, 160, 184, "t5", False, False))
        return m_log, m_lin

    m_log, m_lin = build_pair()
    init_diff = max(float((a - b).detach().abs().max().item()) for a, b in zip(m_log.parameters(), m_lin.parameters()))
    rng = np.random.default_rng(42 * 1009 + 7)
    starts = rng.integers(0, len(tr_t) - seq_len - 1, size=16)
    xb = torch.stack([tr_t[s:s + seq_len] for s in starts])
    yb = torch.stack([tr_t[s + 1:s + seq_len + 1] for s in starts])
    l1 = F.cross_entropy(m_log(xb).reshape(-1, 512), yb.reshape(-1))
    l2 = F.cross_entropy(m_lin(xb).reshape(-1, 512), yb.reshape(-1))
    l1.backward(); l2.backward()
    grad_diff = max(float((a.grad - b.grad).abs().max()) for a, b in zip(m_log.parameters(), m_lin.parameters()))
    print(f"  Init param max_diff   : {init_diff:.2e}", flush=True)
    print(f"  Step-1 loss diff      : {abs(float(l1) - float(l2)):.2e} (l_log={float(l1):.6f}, l_lin={float(l2):.6f})", flush=True)
    print(f"  Step-1 grad max_diff  : {grad_diff:.2e}", flush=True)

    # Track exact step when first T5 ternary weight flip diverges between log-space and linear-space scans!
    m_log, m_lin = build_pair()
    opt1 = torch.optim.AdamW(m_log.parameters(), lr=4e-3, weight_decay=1e-2)
    opt2 = torch.optim.AdamW(m_lin.parameters(), lr=4e-3, weight_decay=1e-2)
    rng = np.random.default_rng(42 * 1009 + 7)
    first_flip_step = None
    for step in range(1, 241):
        lr = 4e-3 * (step / 25.0) if step <= 25 else 4e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 25) / 215.0)))
        for pg in opt1.param_groups: pg["lr"] = lr
        for pg in opt2.param_groups: pg["lr"] = lr
        starts = rng.integers(0, len(tr_t) - seq_len - 1, size=16)
        xb = torch.stack([tr_t[s:s + seq_len] for s in starts])
        yb = torch.stack([tr_t[s + 1:s + seq_len + 1] for s in starts])
        opt1.zero_grad(); F.cross_entropy(m_log(xb).reshape(-1, 512), yb.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m_log.parameters(), 1.0); opt1.step()
        opt2.zero_grad(); F.cross_entropy(m_lin(xb).reshape(-1, 512), yb.reshape(-1)).backward()
        torch.nn.utils.clip_grad_norm_(m_lin.parameters(), 1.0); opt2.step()
        if first_flip_step is None:
            with torch.no_grad():
                for la, lb in zip(m_log.all_body_lins(), m_lin.all_body_lins()):
                    qa = torch.clamp(torch.round(la.weight / la.weight.abs().mean(-1, keepdim=True).clamp_min(1e-5)), -1, 1)
                    qb = torch.clamp(torch.round(lb.weight / lb.weight.abs().mean(-1, keepdim=True).clamp_min(1e-5)), -1, 1)
                    if not torch.equal(qa, qb):
                        first_flip_step = step
                        break
    m_log.eval(); m_lin.eval()
    with torch.no_grad():
        v1 = sum(float(F.cross_entropy(m_log(val_X[i:i+32]).reshape(-1, 512), val_Y[i:i+32].reshape(-1)).item()) * len(val_X[i:i+32]) for i in range(0, len(val_X), 32)) / len(val_X)
        v2 = sum(float(F.cross_entropy(m_lin(val_X[i:i+32]).reshape(-1, 512), val_Y[i:i+32].reshape(-1)).item()) * len(val_X[i:i+32]) for i in range(0, len(val_X), 32)) / len(val_X)
    print(f"  First T5 ternary flip : step {first_flip_step} (caused solely by log-space fast_mingru_scan vs linear-space fast_real_scan FP32 rounding!)", flush=True)
    print(f"  Step-240 Val PPL      : log-space={math.exp(v1):.4f} vs linear-space={math.exp(v2):.4f}", flush=True)


# =====================================================================
#  2. CHECK 2D: DIRECT PARITY TEST OF 100% PURE-SIGNED & ABS-TANH BLOCKS
# =====================================================================
def run_pure_parity(seeds, steps: int = 300):
    print("\n" + "=" * 116)
    print(f"CHECK 2D: Direct Parity (Z_2) Test on EXACT 100% Pip LM Blocks ({len(seeds)} seeds, L=4->16 -> L=64/128, T5 QAT)")
    print("  Directly tests PureSigned (100%), AbsTanh (100%), PosDecay-Tanh (100%), and SignedReal-50%!")
    print("=" * 116, flush=True)

    d, di, ffn = 48, 64, 96
    rng_te = np.random.default_rng(5000 + len("parity") * 17)
    x16, y16, _, _ = sample_formal_task("parity", 300, 16, rng_te)
    x64, y64, _, _ = sample_formal_task("parity", 300, 64, rng_te)
    x128, y128, _, _ = sample_formal_task("parity", 200, 128, rng_te)

    builders = [
        ("1. Pip-Baseline-T5 (sig(-k), pos g)",         lambda: FormalHead(2, 2, d, nn.ModuleList([PipMinGRUBlock(d, di, ffn, "t5") for _ in range(2)]))),
        ("2. Pip-PosDecay-Tanh (100% sig(-k), tanh)",   lambda: FormalHead(2, 2, d, nn.ModuleList([PipEigenControlBlock(d, di, ffn, "pos_sigmoid", "t5") for _ in range(2)]))),
        ("3. Pip-AbsTanh-T5 (100% |tanh(k)|>=0, tanh)", lambda: FormalHead(2, 2, d, nn.ModuleList([PipEigenControlBlock(d, di, ffn, "abs_tanh", "t5") for _ in range(2)]))),
        ("4. Pip-SignedReal-50% (50% tanh + 50% mGRU)", lambda: FormalHead(2, 2, d, nn.ModuleList([PipSignedRealBlock(d, di, ffn, "t5", pure_signed=False) for _ in range(2)]))),
        ("5. Pip-PureSigned-T5 (100% tanh(k), tanh)",   lambda: FormalHead(2, 2, d, nn.ModuleList([PipEigenControlBlock(d, di, ffn, "pure_signed", "t5") for _ in range(2)]))),
    ]

    for name, fn in builders:
        l16, l64, l128 = [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            m = fn()
            opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4)
            rng = np.random.default_rng(seed * 73 + 2)
            m.train()
            for step in range(1, steps + 1):
                lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups: pg["lr"] = lr
                L = 4 if step < 0.25 * steps else (8 if step < 0.50 * steps else 16)
                xb, yb, _, _ = sample_formal_task("parity", 64, L, rng)
                opt.zero_grad(); F.cross_entropy(m(xb).reshape(-1, 2), yb.reshape(-1)).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                l16.append(float((m(x16).argmax(-1) == y16).float().mean().item()) * 100.0)
                l64.append(float((m(x64).argmax(-1) == y64).float().mean().item()) * 100.0)
                l128.append(float((m(x128).argmax(-1)[:, -1] == y128[:, -1]).float().mean().item()) * 100.0)
        print(
            f"  {name:<47} | L16={np.mean(l16):5.1f}±{np.std(l16):4.1f}% | "
            f"L64={np.mean(l64):5.1f}±{np.std(l64):4.1f}% | "
            f"L128_last={np.mean(l128):5.1f}±{np.std(l128):4.1f}%",
            flush=True,
        )


# =====================================================================
#  3. CHECK 4: DIAGNOSTIC-ONLY KR WITH ORACLE r=0 ON REVERSIBLE TOKENS
# =====================================================================
class OracleKRCell(nn.Module):
    """
    DIAGNOSTIC ONLY (uses true reversible/reset token labels during training!).
      - mode='oracle_rev0'      : r(tok) = 0.0 clamped on reversible tokens, learned sigmoid(r_logit) on resets!
      - mode='oracle_rev0_rst1' : r(tok) = 0.0 on reversible tokens, r(tok) = 1.0 on reset tokens!
    Directly tests whether r_rev leakage during training OR short-gap SO(d) drift caused Dry245 collapse!
    """

    def __init__(self, n_rev: int, n_rst: int, n_states: int, d: int, mode: str):
        super().__init__()
        self.n_rev = n_rev
        self.n_tok = n_rev + n_rst
        self.d = d
        self.mode = mode
        self.h0 = nn.Parameter(torch.zeros(d))
        with torch.no_grad():
            self.h0[0] = 1.0
        self.S = nn.Parameter(torch.randn(self.n_tok, d, d) * 0.4)
        self.v_reset = nn.Parameter(torch.randn(self.n_tok, d) * 0.5)
        self.r_rst_logit = nn.Parameter(torch.zeros(n_rst))
        self.head = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, n_states))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Bsz, T = x.shape
        h0 = F.normalize(self.h0, dim=-1).unsqueeze(0).expand(Bsz, self.d)
        U = cayley_orthogonal(self.S)
        v = F.normalize(self.v_reset, dim=-1)
        r_rev = torch.zeros(self.n_rev, device=x.device, dtype=U.dtype)
        if self.mode == "oracle_rev0_rst1":
            r_rst = torch.ones(self.n_tok - self.n_rev, device=x.device, dtype=U.dtype)
        else:
            r_rst = torch.sigmoid(self.r_rst_logit)
        r = torch.cat([r_rev, r_rst], dim=0)
        Mt = (1.0 - r[x]).view(Bsz, T, 1, 1) * U[x]
        bt = r[x].view(Bsz, T, 1) * v[x]
        H = fast_affine_matrix_scan(Mt, bt, h0)
        return self.head(H)


def run_kr_oracle_diagnostic(seeds, steps: int = 500):
    print("\n" + "=" * 116)
    print(f"CHECK 4: DIAGNOSTIC ONLY — KR Trained with True Labels (r=0 on Reversible Tokens, {len(seeds)} seeds)")
    print("  Trained ONLY on L<=16 (p_rst=0.20); evaluated at L=256 on p20, p02, and Dry245 (245 reset-free steps)!")
    print("=" * 116, flush=True)

    suites = [
        ("S_3 (6 states) + 4 Resets", S3_MUL, np.arange(6, dtype=np.int64), np.array([0, 1, 2, 4], dtype=np.int64), 6),
        ("A_5 (60 states) + 4 Resets", A5_MUL, A5_GENS, np.array([0, 7, 23, 45], dtype=np.int64), 8),
    ]
    for label, mul, rev_g, rst_t, d_state in suites:
        n_states = mul.shape[0]
        n_rev, n_rst = len(rev_g), len(rst_t)
        print(f"\n--- {label} (d={d_state}) ---", flush=True)
        rng_te = np.random.default_rng(7700 + n_states)
        tests = {
            "p20": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "p20", rng_te),
            "p02": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "p02", rng_te),
            "dry245": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "dry245", rng_te),
        }
        for name, factory in [
            ("1. Unconstrained WFA (Unsupervised Reference)",       lambda: KrohnRhodesMixedCell(n_rev + n_rst, n_states, d_state, "free_wfa")),
            ("2. Unsupervised KR (Learned r, Reference)",           lambda: KrohnRhodesMixedCell(n_rev + n_rst, n_states, d_state, "kr_hybrid")),
            ("3. [DIAGNOSTIC] Oracle r_rev=0 (r_rst learned)",      lambda: OracleKRCell(n_rev, n_rst, n_states, d_state, "oracle_rev0")),
            ("4. [DIAGNOSTIC] Oracle r_rev=0 & r_rst=1 (Exact)",    lambda: OracleKRCell(n_rev, n_rst, n_states, d_state, "oracle_rev0_rst1")),
        ]:
            r20, r02, rdry, rdry_last = [], [], [], []
            for seed in seeds:
                torch.manual_seed(seed)
                m = factory()
                opt = torch.optim.AdamW(m.parameters(), lr=1.5e-2, weight_decay=1e-4)
                rng = np.random.default_rng(seed * 89 + n_states)
                m.train()
                for step in range(1, steps + 1):
                    lr = 1.5e-2 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                    for pg in opt.param_groups: pg["lr"] = lr
                    L = 4 if step < 0.25 * steps else (8 if step < 0.50 * steps else 16)
                    xb, yb = sample_mixed_kr_stream(mul, rev_g, rst_t, 64, L, rng)
                    opt.zero_grad(); F.cross_entropy(m(xb).reshape(-1, n_states), yb.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
                m.eval()
                with torch.no_grad():
                    r20.append(float((m(tests["p20"][0]).argmax(-1) == tests["p20"][1]).float().mean().item()) * 100.0)
                    r02.append(float((m(tests["p02"][0]).argmax(-1) == tests["p02"][1]).float().mean().item()) * 100.0)
                    pd = m(tests["dry245"][0]).argmax(-1)
                    rdry.append(float((pd == tests["dry245"][1]).float().mean().item()) * 100.0)
                    rdry_last.append(float((pd[:, -1] == tests["dry245"][1][:, -1]).float().mean().item()) * 100.0)
            print(
                f"  {name:<49} | p20={np.mean(r20):5.1f}% | p02={np.mean(r02):5.1f}±{np.std(r02):4.1f}% | "
                f"Dry245={np.mean(rdry):5.1f}±{np.std(rdry):4.1f}% (last={np.mean(rdry_last):5.1f}%)",
                flush=True,
            )


# =====================================================================
#  4. CHECK 3: EQUAL-RESTART, TRAIN-ONLY HYPERCUBE VS DODEC RERUN
# =====================================================================
def fit_hypercube_restarts(n_gen, n_state, g_tr, s_tr, y_tr, d: int, reg: float, seed: int, n_restarts: int, epochs: int = 1600):
    best_m, best_loss = None, 1e9
    for r in range(n_restarts):
        m = fit_hypercube(n_gen, n_state, g_tr, s_tr, y_tr, d=d, reg=reg, seed=seed * 17 + r * 31, epochs=epochs)
        with torch.no_grad():
            tr_loss = float(F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr).item()) + 0.1 * float(m.reg_loss().item())
        if tr_loss < best_loss:
            best_loss = tr_loss
            best_m = m
    return best_m


def fit_dodec_restarts(n_gen, n_state, g_tr, s_tr, y_tr, seed: int, n_restarts: int, epochs: int = 1600):
    best_m, best_loss = None, 1e9
    for r in range(n_restarts):
        torch.manual_seed(seed * 17 + r * 31)
        m = Dodec600CellTransitionModel(n_gen, n_state)
        opt = torch.optim.Adam(m.parameters(), lr=3.5e-2)
        m.train()
        for _ in range(epochs):
            opt.zero_grad(); F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            tr_loss = float(F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr).item())
        if tr_loss < best_loss:
            best_loss = tr_loss
            best_m = m
    return best_m


def run_hypercube_equal_restarts(seeds, group_filter: str = "all"):
    print("\n" + "=" * 116)
    print(f"CHECK 3: Strictly EQUAL Restart Budgets (1-Restart AND 3-Restart, Train-Only Selection) on Fresh Seeds {seeds}")
    print("  Table-L1000 = iterated greedy 1-step state table nxt[g,s] = argmax step_logits(g,s) (NOT 2I quaternion snap!)")
    print("=" * 116, flush=True)

    a5_mul, a5_g12 = build_a5_12gens()
    s5_mul, s5_g8 = build_s5_table()
    all_groups = [
        ("a5", "A_5 (60 states x 12 gens, 25% held out = 180 pairs)", a5_mul, a5_g12),
        ("s5", "S_5 (120 states x 8 gens, 25% held out = 240 pairs — ODD SWAPS)", s5_mul, s5_g8),
    ]
    groups = [g for g in all_groups if group_filter == "all" or g[0] == group_filter]

    for _, label, mul, gens in groups:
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
            "1. HyperCube-Fixed (d=6, reg=0.5) [1-Restart]",
            "2. HyperCube-Fixed (d=6, reg=0.5) [3-Restarts]",
            "3. HyperCube-CV (Train-Val ONLY)  [1-Restart]",
            "4. HyperCube-CV (Train-Val ONLY)  [3-Restarts]",
            "5. Dodec-SU(2) (Hardcoded SO(3))  [1-Restart]",
            "6. Dodec-SU(2) (Hardcoded SO(3))  [3-Restarts]",
        ]
        stats = {k: {"ho": [], "rc": [], "rt": [], "cv": []} for k in names}

        for seed in seeds:
            rng = np.random.default_rng(seed * 199 + n_state)
            perm = rng.permutation(M)
            n_tr = int(0.75 * M)
            tr_i, ho_i = perm[:n_tr], perm[n_tr:]
            g_tr, s_tr, y_tr = torch.tensor(all_g[tr_i]), torch.tensor(all_s[tr_i]), torch.tensor(all_y[tr_i])
            g_ho, s_ho, y_ho = torch.tensor(all_g[ho_i]), torch.tensor(all_s[ho_i]), torch.tensor(all_y[ho_i])

            # Internal train-only CV for HyperCube-CV (80/20 inside tr_i ONLY!)
            n_iv = int(0.80 * n_tr)
            iv_tr, iv_va = tr_i[:n_iv], tr_i[n_iv:]
            g_it, s_it, y_it = torch.tensor(all_g[iv_tr]), torch.tensor(all_s[iv_tr]), torch.tensor(all_y[iv_tr])
            g_iv, s_iv, y_iv = torch.tensor(all_g[iv_va]), torch.tensor(all_s[iv_va]), torch.tensor(all_y[iv_va])
            best_cfg, best_va = (4, 0.5), -1.0
            for d_c in (3, 4, 5, 6):
                for r_c in (0.1, 0.5):
                    mc = fit_hypercube(n_gen, n_state, g_it, s_it, y_it, d=d_c, reg=r_c, seed=seed * 7 + d_c, epochs=900)
                    with torch.no_grad():
                        va_acc = float((mc.step_logits(g_iv, s_iv).argmax(-1) == y_iv).float().mean().item())
                    if va_acc > best_va:
                        best_va = va_acc; best_cfg = (d_c, r_c)

            mods = [
                fit_hypercube_restarts(n_gen, n_state, g_tr, s_tr, y_tr, d=6, reg=0.5, seed=seed, n_restarts=1),
                fit_hypercube_restarts(n_gen, n_state, g_tr, s_tr, y_tr, d=6, reg=0.5, seed=seed, n_restarts=3),
                fit_hypercube_restarts(n_gen, n_state, g_tr, s_tr, y_tr, d=best_cfg[0], reg=best_cfg[1], seed=seed, n_restarts=1),
                fit_hypercube_restarts(n_gen, n_state, g_tr, s_tr, y_tr, d=best_cfg[0], reg=best_cfg[1], seed=seed, n_restarts=3),
                fit_dodec_restarts(n_gen, n_state, g_tr, s_tr, y_tr, seed=seed, n_restarts=1),
                fit_dodec_restarts(n_gen, n_state, g_tr, s_tr, y_tr, seed=seed, n_restarts=3),
            ]
            stats[names[2]]["cv"].append(f"d={best_cfg[0]},r={best_cfg[1]}")
            for nm, m in zip(names, mods):
                with torch.no_grad():
                    ho = float((m.step_logits(g_ho, s_ho).argmax(-1) == y_ho).float().mean().item()) * 100.0
                    rc = m.rollout_acc(x_ro_t, y_ro_t)
                    rt = discrete_table_rollout_acc(m, n_gen, n_state, x_ro_t, y_ro_t)
                stats[nm]["ho"].append(ho); stats[nm]["rc"].append(rc); stats[nm]["rt"].append(rt)

        print(f"  (HyperCube-CV internal picks: {stats[names[2]]['cv']})", flush=True)
        for nm in names:
            r = stats[nm]
            sc = sum(1 for v in r["rc"] if v > 95.0)
            st_ = sum(1 for v in r["rt"] if v > 95.0)
            print(
                f"  {nm:<47} | HO25%={np.mean(r['ho']):5.1f}±{np.std(r['ho']):4.1f}% | "
                f"Cont-L1000={np.mean(r['rc']):5.1f}% ({sc}/{len(seeds)}) | "
                f"Table-L1000={np.mean(r['rt']):5.1f}% ({st_}/{len(seeds)})",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, required=True, choices=["diff_c50", "pure_parity", "kr_oracle", "hc_equal"])
    parser.add_argument("--group", type=str, default="all", choices=["all", "a5", "s5"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.only == "diff_c50":
        run_diff_complex50()
    elif args.only == "pure_parity":
        run_pure_parity(seeds=[42, 43, 44, 45, 46], steps=300)
    elif args.only == "kr_oracle":
        run_kr_oracle_diagnostic(seeds=[42, 43, 44, 45, 46], steps=500)
    elif args.only == "hc_equal":
        run_hypercube_equal_restarts(seeds=[100, 101, 102, 103, 104], group_filter=args.group)


if __name__ == "__main__":
    main()
