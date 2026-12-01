#!/usr/bin/env python3
"""
TRACK 2: PIP-CARDPUTER EIGENVALUE SPECTRUM DIAGNOSTICS (arXiv:2411.12537)
==========================================================================
Tests Grazzi et al. (ICLR 2025, arXiv:2411.12537) directly on the real Pip-Cardputer
T5 (1.60 b/w ternary) architecture to diagnose WHY Pip-ComplexU1-T5 (-0.25 PPL) and
Pip-QuatSU2-T5 (-0.13 PPL) beat Pip-Baseline-T5 on TinyStories:

  Four-Way Eigenvalue Spectrum Comparison (ALL in Pip T5 1.60 b/w Ternary QAT):
    1. Pip-Baseline-T5   : Positive-real diagonal minGRU (a_t in (0, 1))
                           -> Theory: solves Flip-Flop, CANNOT solve arbitrary-length Parity or Mod-3!
    2. Pip-SignedReal-T5 : Signed-real diagonal minGRU (a_t in (-1, 1), Grazzi et al. control!)
                           -> Theory: solves Flip-Flop & Parity (Z_2), CANNOT solve Mod-3 (Z_3)!
                           -> Zero cos/sin, zero extra state RAM, 1.0x ESP32-S3 speed!
    3. Pip-ComplexU1-T5  : 2D Complex U(1) + minGRU hybrid (complex eigenvalues in unit disk)
                           -> Theory: solves Flip-Flop, Parity (Z_2), AND Mod-3 (Z_3)!
    4. Pip-QuatSU2-T5    : 4D Non-Abelian SU(2) + minGRU hybrid

  Experiments:
    Exp 2A : Formal State-Tracking Diagnostics (5 seeds, train L<=16, test L=16 & L=64 & L=128):
             - Flip-Flop (Set0 / Set1 / Keep — aperiodic reset)
             - Parity (Z_2 — requires negative eigenvalues)
             - Count-by-3 (Z_3 — requires complex eigenvalues)
             Tested BOTH with exact Pip LM blocks AND decoupled h0=1 blocks (to separate
             eigenvalue expressivity from minGRU coupled-gate decay!).
    Exp 2B : Real English TinyStories LM Showdown (~114 KB strictly equal packed Flash,
             3 seeds x 240 steps, exact same split as Cardputer 1M Synthesis!):
             Does Pip-SignedReal-T5 (a_t in (-1, 1), zero complex ops) capture the -0.25 PPL win,
             or do complex U(1) rotations genuinely add extra LM value beyond negative real eigenvalues?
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
    PipQuantLinear,
    PipQuatSU2Block,
    PipSWABlock,
    load_tinystories_tokens,
    rms_norm,
)


# =====================================================================
#  1. SIGNED-REAL [-1, 1] PARALLEL SCAN & PIP BLOCK (GRAZZI ET AL. CONTROL)
# =====================================================================
def fast_real_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor = None) -> torch.Tensor:
    """Exact O(log T) Blelloch parallel scan for real h_t = a_t * h_{t-1} + b_t with a_t in (-1, 1)."""
    T = a.shape[1]
    a_cur = a
    b_cur = b.clone()
    if h0 is not None:
        b_cur[:, 0:1] = b_cur[:, 0:1] + a_cur[:, 0:1] * h0
    step = 1
    while step < T:
        a_l, a_r = a_cur[:, :-step], a_cur[:, step:]
        b_l, b_r = b_cur[:, :-step], b_cur[:, step:]
        a_cur = torch.cat([a_cur[:, :step], a_r * a_l], dim=1)
        b_cur = torch.cat([b_cur[:, :step], a_r * b_l + b_r], dim=1)
        step *= 2
    return b_cur


class PipSignedRealBlock(nn.Module):
    """
    Exact Grazzi et al. (arXiv:2411.12537) control for Pip-Cardputer:
    Identical to PipMinGRUBlock (3*di projections, ZERO extra params/Flash/RAM, ZERO cos/sin!),
    except the transition eigenvalue a_t spans (-1, 1) via a_t = tanh(k) instead of (0, 1).
    Also supports `pos_decay_only=True` (a_t = sigmoid(-k) in (0, 1) with signed v_t = tanh(hp))
    to strictly separate negative eigenvalues from signed tanh inputs!
    """

    def __init__(self, d: int, di: int, ffn: int, mode: str = "t5", pure_signed: bool = False, pos_decay_only: bool = False):
        super().__init__()
        self.d = d
        self.di = di
        self.di_s = di if (pure_signed or pos_decay_only) else (di // 2)
        self.di_m = di - self.di_s
        self.pos_decay_only = pos_decay_only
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

        parts = []
        if self.di_s > 0:
            ks, hps, os_ = k[..., :self.di_s], hp[..., :self.di_s], o[..., :self.di_s]
            if self.pos_decay_only:
                # Positive-only eigenvalue a_t in (0, 1), but signed bounded input tanh(hp) in (-1, 1)!
                a_s = torch.sigmoid(-ks)
                b_s = (1.0 - a_s) * torch.tanh(hps)
            else:
                # Signed eigenvalue a_t in (-1, 1); input gate (1 - |a_t|) keeps state bounded!
                a_s = torch.tanh(ks)
                b_s = (1.0 - a_s.abs()) * torch.tanh(hps)
            hs = fast_real_scan(a_s, b_s)
            parts.append(hs * F.silu(os_))
        if self.di_m > 0:
            km, hpm, om = k[..., self.di_s:], hp[..., self.di_s:], o[..., self.di_s:]
            a_m = torch.sigmoid(-km)
            z_m = torch.sigmoid(km)
            g_m = torch.where(hpm >= 0, torch.relu(hpm) + 0.5, torch.sigmoid(hpm))
            hm = fast_real_scan(a_m, z_m * g_m)
            parts.append(hm * F.silu(om))

        x = x + self.out(torch.cat(parts, dim=-1))
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)

    def lins(self):
        return [self.inp, self.out, self.up, self.down]


class DecoupledEigenBlock(nn.Module):
    """
    Decoupled h_0=1 diagnostic block isolating eigenvalue spectrum ONLY (no minGRU coupled-gate decay):
      - kind='pos_real'  : a_t in (0, 1)         [can do Flip-Flop; CANNOT do Parity or Mod-3]
      - kind='signed'    : a_t in (-1, 1)        [can do Flip-Flop & Parity; CANNOT do Mod-3]
      - kind='complex'   : a_t = rho*e^{i*theta} [can do Flip-Flop, Parity, AND Mod-3]
    """

    def __init__(self, d: int, di: int, ffn: int, kind: str, mode: str = "t5"):
        super().__init__()
        self.kind = kind
        self.di = di
        self.n_c = di // 2
        self.n1 = nn.Parameter(torch.ones(d))
        if kind in ("pos_real", "signed"):
            self.inp = PipQuantLinear(d, 4 * di, mode)  # a_raw, b_gate, v, o
        else:
            self.inp = PipQuantLinear(d, 7 * self.n_c, mode)  # rho, theta, v(2), bg, o(2)
        self.out = PipQuantLinear(di, d, mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.up = PipQuantLinear(d, 2 * ffn, mode)
        self.down = PipQuantLinear(ffn, d, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.n1)
        proj = self.inp(h)
        if self.kind in ("pos_real", "signed"):
            a_raw, bg_raw, v_raw, o = proj.chunk(4, dim=-1)
            a = torch.sigmoid(a_raw + 1.5) if self.kind == "pos_real" else torch.tanh(a_raw)
            bg = torch.sigmoid(bg_raw - 1.5)
            h0 = torch.ones(B, 1, self.di, device=x.device, dtype=x.dtype)
            hs = fast_real_scan(a, bg * torch.tanh(v_raw), h0=h0)
            y = hs * F.silu(o)
        else:
            from benchmark_track1_s3_gap_and_a5 import fast_complex_scan
            n = self.n_c
            rho = torch.sigmoid(proj[..., :n] + 2.0).unsqueeze(-1)
            th = math.pi * proj[..., n:2 * n]
            r = torch.stack([torch.cos(th), torch.sin(th)], dim=-1)
            v = proj[..., 2 * n:4 * n].view(B, T, n, 2)
            bg = torch.sigmoid(proj[..., 4 * n:5 * n] - 2.0).unsqueeze(-1)
            o = proj[..., 5 * n:7 * n]
            h0 = torch.zeros(B, 1, n, 2, device=x.device, dtype=x.dtype)
            h0[..., 0] = 1.0
            hc = fast_complex_scan(rho * r, bg * torch.tanh(v), h0=h0).reshape(B, T, self.di)
            y = hc * F.silu(o)
        x = x + self.out(y)
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)


# =====================================================================
#  2. FORMAL AUTOMATA GENERATORS (FLIP-FLOP, PARITY Z_2, COUNT-BY-3 Z_3)
# =====================================================================
def sample_formal_task(task: str, n_seq: int, seq_len: int, rng: np.random.Generator):
    if task == "flipflop":
        # Tokens: 0=keep, 1=set_0, 2=set_1; state in {0, 1}
        X = rng.integers(0, 3, size=(n_seq, seq_len), dtype=np.int64)
        # Ensure sparse resets (~25% set, 75% keep) so long-range memory matters!
        p = rng.random((n_seq, seq_len))
        X = np.where(p < 0.72, 0, np.where(p < 0.86, 1, 2)).astype(np.int64)
        Y = np.zeros_like(X)
        st = np.zeros(n_seq, dtype=np.int64)
        for t in range(seq_len):
            st = np.where(X[:, t] == 1, 0, np.where(X[:, t] == 2, 1, st))
            Y[:, t] = st
        return torch.tensor(X), torch.tensor(Y), 3, 2
    elif task == "parity":
        # Tokens in {0, 1}, state = cumulative sum mod 2
        X = rng.integers(0, 2, size=(n_seq, seq_len), dtype=np.int64)
        Y = np.cumsum(X, axis=1) % 2
        return torch.tensor(X), torch.tensor(Y), 2, 2
    elif task == "mod3":
        # Tokens in {0, 1, 2}, state = cumulative sum mod 3
        X = rng.integers(0, 3, size=(n_seq, seq_len), dtype=np.int64)
        Y = np.cumsum(X, axis=1) % 3
        return torch.tensor(X), torch.tensor(Y), 3, 3
    else:
        raise ValueError(task)


class FormalHead(nn.Module):
    def __init__(self, n_tok: int, n_cls: int, d: int, blocks: nn.ModuleList):
        super().__init__()
        self.emb = nn.Embedding(n_tok, d)
        self.blocks = blocks
        self.nf = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, n_cls)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for b in self.blocks:
            h = b(h)
        return self.head(rms_norm(h, self.nf))


# =====================================================================
#  3. EXP 2A: FLIP-FLOP, PARITY (Z_2), AND COUNT-BY-3 (Z_3) DIAGNOSTICS
# =====================================================================
def run_exp2a_formal_diagnostics(seeds, steps: int = 300, task_filter: str = "all"):
    print("\n" + "=" * 116)
    print(f"EXP 2A: Grazzi et al. (arXiv:2411.12537) Diagnostics in Pip T5 Ternary QAT ({len(seeds)} seeds, L=4->16 -> L=64/128)")
    print("  Tests BOTH actual Pip LM blocks (coupled gate, h0=0) AND decoupled h0=1 eigenvalue blocks!")
    print("=" * 116, flush=True)

    all_tasks = [("flipflop", 3, 2), ("parity", 2, 2), ("mod3", 3, 3)]
    tasks = all_tasks if task_filter == "all" else [t for t in all_tasks if t[0] == task_filter]
    d, di, ffn = 48, 64, 96
    builders = [
        ("1. Pip-Baseline-T5 (LM Block, a in (0,1))",      lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([PipMinGRUBlock(d, di, ffn, "t5") for _ in range(2)]))),
        ("2. Pip-SignedReal-T5 (LM Block, a in (-1,1))",   lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([PipSignedRealBlock(d, di, ffn, "t5", pure_signed=False) for _ in range(2)]))),
        ("3. Pip-ComplexU1-T5 (LM Block, 50% U(1))",       lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([PipComplexU1Block(d, di, ffn, "t5", pure_complex=False) for _ in range(2)]))),
        ("4. Pip-QuatSU2-T5 (LM Block, 50% SU(2))",        lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([PipQuatSU2Block(d, di, ffn, "t5", pure_quat=False) for _ in range(2)]))),
        ("5. Decoupled PosReal-T5 (h0=1, a in (0,1))",     lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([DecoupledEigenBlock(d, di, ffn, "pos_real", "t5") for _ in range(2)]))),
        ("6. Decoupled SignedReal-T5 (h0=1, a in (-1,1))", lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([DecoupledEigenBlock(d, di, ffn, "signed",   "t5") for _ in range(2)]))),
        ("7. Decoupled ComplexU1-T5 (h0=1, U(1) disk)",    lambda nt, nc: FormalHead(nt, nc, d, nn.ModuleList([DecoupledEigenBlock(d, di, ffn, "complex",  "t5") for _ in range(2)]))),
    ]

    results = {name: {t: {"l16": [], "l64": [], "l128": []} for t, _, _ in tasks} for name, _ in builders}

    for task, n_tok, n_cls in tasks:
        rng_te = np.random.default_rng(5000 + len(task) * 17)
        x16, y16, _, _ = sample_formal_task(task, 300, 16, rng_te)
        x64, y64, _, _ = sample_formal_task(task, 300, 64, rng_te)
        x128, y128, _, _ = sample_formal_task(task, 200, 128, rng_te)
        print(f"\n--- Task: {task.upper()} (chance = {100.0/n_cls:.1f}%) ---", flush=True)
        for name, fn in builders:
            t0 = time.perf_counter()
            for seed in seeds:
                torch.manual_seed(seed)
                m = fn(n_tok, n_cls)
                opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4)
                rng = np.random.default_rng(seed * 73 + n_tok)
                m.train()
                for step in range(1, steps + 1):
                    lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    frac = step / steps
                    L = 4 if frac < 0.25 else (8 if frac < 0.50 else 16)
                    xb, yb, _, _ = sample_formal_task(task, 64, L, rng)
                    opt.zero_grad()
                    loss = F.cross_entropy(m(xb).reshape(-1, n_cls), yb.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    results[name][task]["l16"].append(float((m(x16).argmax(-1) == y16).float().mean().item()) * 100.0)
                    results[name][task]["l64"].append(float((m(x64).argmax(-1) == y64).float().mean().item()) * 100.0)
                    results[name][task]["l128"].append(float((m(x128).argmax(-1)[:, -1] == y128[:, -1]).float().mean().item()) * 100.0)
            r = results[name][task]
            print(
                f"  {name:<47} | L16={np.mean(r['l16']):5.1f}±{np.std(r['l16']):4.1f}% | "
                f"L64={np.mean(r['l64']):5.1f}±{np.std(r['l64']):4.1f}% | "
                f"L128_last={np.mean(r['l128']):5.1f}±{np.std(r['l128']):4.1f}% [{time.perf_counter()-t0:.1f}s]",
                flush=True,
            )


# =====================================================================
#  4. EXP 2B: TINYSTORIES LM — DOES SIGNED-REAL MATCH COMPLEX-U(1)?
# =====================================================================
def run_exp2b_tinystories_eigen(seeds, steps: int = 240):
    print("\n" + "=" * 116)
    print(f"EXP 2B: Real English TinyStories LM ({len(seeds)} seeds x {steps} steps, STRICTLY EQUAL ~114 KB Flash, 1.0x Speed)")
    print("  Does Signed-Real [-1,1] (0 complex ops!) match Complex-U(1) (-0.25 PPL), or do complex rotations add more?")
    print("=" * 116, flush=True)

    tr_t, va_t, tok_bytes, vocab_len = load_tinystories_tokens(vocab_size=512, max_chars=3_000_000)
    seq_len = 64
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 64 * 128), 64))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])
    bpt = float(tok_bytes[val_Y].mean().item())

    def build_lm_suite(seed: int):
        builders = {
            "1. Pip-Baseline-T5 (PosReal (0,1), pos g)": lambda: CardputerLM(
                512, 128, 128, nn.ModuleList([
                    PipMinGRUBlock(128, 160, 192, "t5"),
                    PipSWABlock(128, 32, "t5"),
                    PipMinGRUBlock(128, 160, 192, "t5"),
                    PipMinGRUBlock(128, 160, 192, "t5"),
                ]), n_loops=1, mode="t5",
            ),
            "2. Pip-PosDecay-Tanh-T5 (PosReal (0,1), tanh v)": lambda: CardputerLM(
                512, 128, 128, nn.ModuleList([
                    PipSignedRealBlock(128, 160, 192, "t5", pos_decay_only=True),
                    PipSWABlock(128, 32, "t5"),
                    PipSignedRealBlock(128, 160, 192, "t5", pos_decay_only=True),
                    PipSignedRealBlock(128, 160, 192, "t5", pos_decay_only=True),
                ]), n_loops=1, mode="t5",
            ),
            "3. Pip-SignedReal-T5 (50% (-1,1) + 50% minGRU)": lambda: CardputerLM(
                512, 128, 128, nn.ModuleList([
                    PipSignedRealBlock(128, 160, 192, "t5", pure_signed=False),
                    PipSWABlock(128, 32, "t5"),
                    PipSignedRealBlock(128, 160, 192, "t5", pure_signed=False),
                    PipSignedRealBlock(128, 160, 192, "t5", pure_signed=False),
                ]), n_loops=1, mode="t5",
            ),
            "4. Pip-PureSigned-T5 (100% (-1,1), tanh v)": lambda: CardputerLM(
                512, 128, 128, nn.ModuleList([
                    PipSignedRealBlock(128, 160, 192, "t5", pure_signed=True),
                    PipSWABlock(128, 32, "t5"),
                    PipSignedRealBlock(128, 160, 192, "t5", pure_signed=True),
                    PipSignedRealBlock(128, 160, 192, "t5", pure_signed=True),
                ]), n_loops=1, mode="t5",
            ),
            "5. Pip-ComplexU1-T5 (50% U(1) + 50% minGRU)": lambda: CardputerLM(
                512, 128, 128, nn.ModuleList([
                    PipComplexU1Block(128, 160, 184, "t5", pure_complex=False),
                    PipSWABlock(128, 32, "t5"),
                    PipComplexU1Block(128, 160, 184, "t5", pure_complex=False),
                    PipComplexU1Block(128, 160, 184, "t5", pure_complex=False),
                ]), n_loops=1, mode="t5",
            ),
            "6. Pip-QuatSU2-T5 (50% SU(2) + 50% minGRU)": lambda: CardputerLM(
                512, 128, 128, nn.ModuleList([
                    PipQuatSU2Block(128, 160, 176, "t5", pure_quat=False),
                    PipSWABlock(128, 32, "t5"),
                    PipQuatSU2Block(128, 160, 176, "t5", pure_quat=False),
                    PipQuatSU2Block(128, 160, 176, "t5", pure_quat=False),
                ]), n_loops=1, mode="t5",
            ),
        }
        out = {}
        for k, fn in builders.items():
            torch.manual_seed(seed)
            out[k] = fn()
        return out

    sample = build_lm_suite(42)
    stats = {k: {"flash_kb": m.body_flash_bytes() / 1024.0, "ppl": [], "bpb": []} for k, m in sample.items()}

    for seed in seeds:
        suite = build_lm_suite(seed)
        for name, model in suite.items():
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
            print(f"  [Seed {seed}] {name:<46} | Flash={stats[name]['flash_kb']:5.1f}KB | PPL={math.exp(vl):5.2f} | BPB={vl/(math.log(2)*bpt):.4f}", flush=True)

    print(f"\n{'Model (Equal ~114 KB Flash, 1.0x Speed)':<48} | {'Flash':>7} | {'Val PPL':>11} | {'Val BPB':>14} | {'vs Base'}", flush=True)
    print("-" * 104, flush=True)
    base_bpb = stats["1. Pip-Baseline-T5 (PosReal (0,1), pos g)"]["bpb"]
    for name, r in stats.items():
        wins = sum(1 for a, b in zip(r["bpb"], base_bpb) if a < b)
        print(
            f"{name:<48} | {r['flash_kb']:5.1f}KB | "
            f"{np.mean(r['ppl']):5.2f}±{np.std(r['ppl']):4.2f} | "
            f"{np.mean(r['bpb']):6.4f}±{np.std(r['bpb']):6.4f} | {wins}/{len(seeds)}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--lm-seeds", type=int, default=3)
    parser.add_argument("--seed-list", type=str, default="")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lm-steps", type=int, default=240)
    parser.add_argument("--task", type=str, default="all", choices=["all", "flipflop", "parity", "mod3"])
    parser.add_argument("--only", type=str, default="all", choices=["all", "formal", "lm"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    if args.only in ("all", "formal"):
        f_seeds = [int(s) for s in args.seed_list.split(",") if s] if args.seed_list else [42 + i for i in range(args.seeds)]
        run_exp2a_formal_diagnostics(seeds=f_seeds, steps=args.steps, task_filter=args.task)
    if args.only in ("all", "lm"):
        l_seeds = [int(s) for s in args.seed_list.split(",") if s] if args.seed_list else [42, 108, 777][:args.lm_seeds]
        run_exp2b_tinystories_eigen(seeds=l_seeds, steps=args.lm_steps)


if __name__ == "__main__":
    main()
