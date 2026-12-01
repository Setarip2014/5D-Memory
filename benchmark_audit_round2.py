#!/usr/bin/env python3
"""
ROUND-2 PEER-REVIEW FOLLOW-UP SUITE
===================================
Directly executes all 4 requested follow-up checks:

  1. `--only kr_cayley_exp`:
     - Inspects every S_3 flip token (transpositions (0 1), (1 2), (0 2)) on visited states h:
       reports cos(U^2 h, h), ||U^2 h - h||/||h||, ||U^2 h + h||/||h||, min |eig(U) + 1|,
       and classifies whether U^2 h is near +h, near -h, or neither.
     - Compares Cayley ((I-A)(I+A)^{-1}) vs matrix_exp(A) with the true-label gate
       (r_rev=0 with r_rst learned, AND exact r_rev=0 & r_rst=1) on S_3 + 4 Resets (d=6)
       and A_5 + 4 Resets (d=8) across 5 seeds.

  2. `--only pip_perturb`:
     - Repeats one Pip config (Pip-PureSigned-T5, Seed 42, 240 steps, identical data order)
       10 times (1 unperturbed + 9 tiny Gaussian initial-weight perturbations sigma=1e-6).
     - Reports per-run init perturbation norm, first T5 ternary flip step, Val PPL, Val BPB,
       and total spread (min, max, range, mean, std, IQR).

  3. `--only hc_manyfits --group a5|s5|all`:
     - Runs many independent single fits across 10 fresh data splits [100..109]
       (A_5: 10 splits x 5 fits = 50 fits/model; S_5: 10 splits x 3 fits = 30 fits/model)
       for HyperCube-Fixed (d=6, reg=0.5), HyperCube-CV (train-val only), and Dodec-SU(2).
     - Reports per-fit success rates (HO25% > 95%, HO25% == 100%, Cont-L1000 > 95%) with
       95% Wilson intervals, median/IQR, train-only best-of-K split summary, and checks
       how tightly Table-L1000 tracks HO25% == 100% (non-independent diagnostic).

  4. `--only parity_shares`:
     - Reruns Check 2D (exact 100% Pip LM blocks + 50% hybrid, 5 seeds) and prints
       ground-truth class-1 share, per-seed predicted class-0/class-1 shares, accuracy,
       and balanced accuracy at L=128 final step (both on the exact N=200 Check 2D test set
       and an N=1000 check set).
"""

import argparse
import json
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_cardputer_1m_synthesis import PipMinGRUBlock, load_tinystories_tokens
from benchmark_track1_s3_gap_and_a5 import A5_GENS, A5_MUL, S3_MUL
from benchmark_track2_pip_eigenvalues import FormalHead, PipSignedRealBlock, sample_formal_task
from benchmark_track3_krohn_rhodes_discovery import (
    Dodec600CellTransitionModel,
    HyperCubeActionModel,
    KrohnRhodesMixedCell,
    build_a5_12gens,
    build_s5_table,
    cayley_orthogonal,
    fast_affine_matrix_scan,
    sample_mixed_kr_stream,
)
from benchmark_claude_audit_controls import (
    PipEigenControlBlock,
    _make_pip_lm,
    discrete_table_rollout_acc,
    fit_hypercube,
    sample_stretched_kr,
)


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half) * 100.0, min(1.0, center + half) * 100.0)


# =====================================================================
#  1. REQUEST 1: S_3 FLIP U^2 h AUDIT + CAYLEY VS MATRIX_EXP DIAGNOSTIC
# =====================================================================
def matrix_exp_orthogonal(skew_params: torch.Tensor) -> torch.Tensor:
    """Exact differentiable exponential map: A = S - S^T -> U = exp(A) in SO(d) (surjective onto SO(d), includes -1 eigvals!)."""
    A = skew_params - skew_params.transpose(-1, -2)
    return torch.linalg.matrix_exp(A)


class ParametricOracleKRCell(nn.Module):
    """
    DIAGNOSTIC ONLY (uses true reversible/reset token labels during training).
      - param='cayley'     : U = (I - A)(I + A)^{-1}  (cannot reach eigenvalue -1 at finite A)
      - param='matrix_exp' : U = exp(A)               (surjective onto SO(d), reaches -1 pairs at ||A|| = pi)
      - gate_mode='oracle_rev0'      : r_rev = 0 clamped, r_rst learned
      - gate_mode='oracle_rev0_rst1' : r_rev = 0, r_rst = 1 clamped
    """

    def __init__(self, n_rev: int, n_rst: int, n_states: int, d: int, param: str, gate_mode: str):
        super().__init__()
        self.n_rev = n_rev
        self.n_tok = n_rev + n_rst
        self.d = d
        self.param = param
        self.gate_mode = gate_mode
        self.h0 = nn.Parameter(torch.zeros(d))
        with torch.no_grad():
            self.h0[0] = 1.0
        self.S = nn.Parameter(torch.randn(self.n_tok, d, d) * 0.4)
        self.v_reset = nn.Parameter(torch.randn(self.n_tok, d) * 0.5)
        self.r_rst_logit = nn.Parameter(torch.zeros(n_rst))
        self.head = nn.Sequential(nn.Linear(d, 32), nn.SiLU(), nn.Linear(32, n_states))

    def get_U(self) -> torch.Tensor:
        if self.param == "cayley":
            return cayley_orthogonal(self.S)
        if self.param == "matrix_exp":
            return matrix_exp_orthogonal(self.S)
        raise ValueError(self.param)

    def forward_states(self, x: torch.Tensor) -> torch.Tensor:
        Bsz, T = x.shape
        h0 = F.normalize(self.h0, dim=-1).unsqueeze(0).expand(Bsz, self.d)
        U = self.get_U()
        v = F.normalize(self.v_reset, dim=-1)
        r_rev = torch.zeros(self.n_rev, device=x.device, dtype=U.dtype)
        if self.gate_mode == "oracle_rev0_rst1":
            r_rst = torch.ones(self.n_tok - self.n_rev, device=x.device, dtype=U.dtype)
        else:
            r_rst = torch.sigmoid(self.r_rst_logit)
        r = torch.cat([r_rev, r_rst], dim=0)
        Mt = (1.0 - r[x]).view(Bsz, T, 1, 1) * U[x]
        bt = r[x].view(Bsz, T, 1) * v[x]
        return fast_affine_matrix_scan(Mt, bt, h0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_states(x))


@torch.no_grad()
def analyze_flip_tokens(model: ParametricOracleKRCell, x_eval: torch.Tensor, flip_tokens, token_labels):
    """
    For each order-2 flip token g, evaluates U_g^2 h on all visited states h from x_eval.
    Reports cos(U^2 h, h), ||U^2 h - h||/||h||, ||U^2 h + h||/||h||, min |eig(U)+1|, ||A||_F, and verdict.
    """
    H = model.forward_states(x_eval).reshape(-1, model.d)  # (N_vis, d)
    h_norm = H.norm(dim=-1).clamp_min(1e-8)
    U = model.get_U()
    A = model.S - model.S.transpose(-1, -2)
    out = {}
    for tok, lbl in zip(flip_tokens, token_labels):
        Ug = U[tok]
        U2 = Ug @ Ug
        H2 = H @ U2.T
        cos_v = ((H2 * H).sum(dim=-1) / (H2.norm(dim=-1).clamp_min(1e-8) * h_norm)).cpu().numpy()
        d_pos = ((H2 - H).norm(dim=-1) / h_norm).cpu().numpy()
        d_neg = ((H2 + H).norm(dim=-1) / h_norm).cpu().numpy()
        eigs = torch.linalg.eigvals(Ug).cpu().numpy()
        min_dist_neg1 = float(np.min(np.abs(eigs + 1.0)))
        a_norm = float(A[tok].norm().item())
        mc, dp, dn = float(np.mean(cos_v)), float(np.mean(d_pos)), float(np.mean(d_neg))
        if mc > 0.90 and dp < 0.45:
            verdict = "near +h"
        elif mc < -0.90 and dn < 0.45:
            verdict = "near -h"
        else:
            verdict = "neither"
        out[lbl] = {
            "cos": mc, "d_pos": dp, "d_neg": dn,
            "min_eig_neg1": min_dist_neg1, "a_norm": a_norm, "verdict": verdict,
        }
    return out


def run_kr_cayley_vs_exp(seeds, steps: int = 500):
    print("\n" + "=" * 120)
    print(f"REQUEST 1: S_3 Flip Token U^2 h Analysis + Cayley vs matrix_exp with True-Label Gate ({len(seeds)} seeds, {steps} steps)")
    print("  NOTE: Diagnostic only (uses true reversible/reset token labels for gate). S_3 flips = tok 1 (0 1), tok 2 (1 2), tok 3 (0 2).")
    print("=" * 120, flush=True)

    suites = [
        ("S_3 (6 states) + 4 Resets", S3_MUL, np.arange(6, dtype=np.int64), np.array([0, 1, 2, 4], dtype=np.int64), 6,
         [1, 2, 3], ["tok1=(0 1)", "tok2=(1 2)", "tok3=(0 2)"]),
        ("A_5 (60 states) + 4 Resets", A5_MUL, A5_GENS, np.array([0, 7, 23, 45], dtype=np.int64), 8,
         [5], ["tok5=(0 1)(2 3)"]),
    ]

    for label, mul, rev_g, rst_t, d_state, flip_toks, flip_lbls in suites:
        n_states = mul.shape[0]
        n_rev, n_rst = len(rev_g), len(rst_t)
        print(f"\n--- {label} (d={d_state}) ---", flush=True)
        rng_te = np.random.default_rng(7700 + n_states)
        tests = {
            "p20": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "p20", rng_te),
            "p02": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "p02", rng_te),
            "dry245": sample_stretched_kr(mul, rev_g, rst_t, 200, 256, "dry245", rng_te),
        }
        # In-distribution visited states (L=16, p_rst=0.20) + dry245 visited states
        x_vis_p20 = tests["p20"][0][:, :32]

        configs = [
            ("1. Unconstrained WFA (Unsupervised Ref)",             None,         None),
            ("2. [DIAG] Cayley     + Oracle r_rev=0 (r_rst learn)", "cayley",     "oracle_rev0"),
            ("3. [DIAG] matrix_exp + Oracle r_rev=0 (r_rst learn)", "matrix_exp", "oracle_rev0"),
            ("4. [DIAG] Cayley     + Oracle r_rev=0 & r_rst=1",     "cayley",     "oracle_rev0_rst1"),
            ("5. [DIAG] matrix_exp + Oracle r_rev=0 & r_rst=1",     "matrix_exp", "oracle_rev0_rst1"),
        ]

        flip_reports = {}
        for name, param, gmode in configs:
            r20, r02, rdry, rdry_last = [], [], [], []
            per_seed_flips = []
            for seed in seeds:
                torch.manual_seed(seed)
                if param is None:
                    m = KrohnRhodesMixedCell(n_rev + n_rst, n_states, d_state, "free_wfa")
                else:
                    m = ParametricOracleKRCell(n_rev, n_rst, n_states, d_state, param, gmode)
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
                    F.cross_entropy(m(xb).reshape(-1, n_states), yb.reshape(-1)).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                    opt.step()
                m.eval()
                with torch.no_grad():
                    r20.append(float((m(tests["p20"][0]).argmax(-1) == tests["p20"][1]).float().mean().item()) * 100.0)
                    r02.append(float((m(tests["p02"][0]).argmax(-1) == tests["p02"][1]).float().mean().item()) * 100.0)
                    pd = m(tests["dry245"][0]).argmax(-1)
                    rdry.append(float((pd == tests["dry245"][1]).float().mean().item()) * 100.0)
                    rdry_last.append(float((pd[:, -1] == tests["dry245"][1][:, -1]).float().mean().item()) * 100.0)
                if param is not None:
                    per_seed_flips.append((seed, analyze_flip_tokens(m, x_vis_p20, flip_toks, flip_lbls)))

            print(
                f"  {name:<53} | p20={np.mean(r20):5.1f}% | p02={np.mean(r02):5.1f}±{np.std(r02):4.1f}% | "
                f"Dry245={np.mean(rdry):5.1f}±{np.std(rdry):4.1f}% (last={np.mean(rdry_last):5.1f}%)",
                flush=True,
            )
            if param is not None:
                flip_reports[name] = per_seed_flips

        # Print detailed flip-token U^2 h audit across seeds!
        print(f"\n  [Order-2 Flip Token U^2 h Audit on Visited States — {label}]", flush=True)
        for name, per_seed in flip_reports.items():
            print(f"    {name}:", flush=True)
            for lbl in flip_lbls:
                cos_l = [d[lbl]["cos"] for _, d in per_seed]
                dp_l = [d[lbl]["d_pos"] for _, d in per_seed]
                dn_l = [d[lbl]["d_neg"] for _, d in per_seed]
                eg_l = [d[lbl]["min_eig_neg1"] for _, d in per_seed]
                an_l = [d[lbl]["a_norm"] for _, d in per_seed]
                v_l = [d[lbl]["verdict"] for _, d in per_seed]
                counts = {k: v_l.count(k) for k in ("near +h", "near -h", "neither")}
                per_s_str = ", ".join(f"s{s}:{d[lbl]['cos']:+.2f}({d[lbl]['verdict']})" for s, d in per_seed)
                print(
                    f"      {lbl:<16} | cos={np.mean(cos_l):+.3f}±{np.std(cos_l):.3f} | "
                    f"||U2h-h||={np.mean(dp_l):.3f} | ||U2h+h||={np.mean(dn_l):.3f} | "
                    f"min|eig+1|={np.mean(eg_l):.3f} | ||A||={np.mean(an_l):.2f} | "
                    f"counts={counts} | [{per_s_str}]",
                    flush=True,
                )


# =====================================================================
#  2. REQUEST 2: PIP TINY INITIAL-WEIGHT PERTURBATION SPREAD (10 REPEATS)
# =====================================================================
def run_pip_perturbation_spread(seed: int = 42, n_repeats: int = 10, sigma: float = 1e-6, steps: int = 240):
    print("\n" + "=" * 120)
    print(f"REQUEST 2: Pip-PureSigned-T5 Tiny Initial-Weight Perturbation Spread ({n_repeats} repeats, Seed {seed}, sigma={sigma:.1e}, {steps} steps)")
    print("  Repeat 0 = exact unperturbed Seed 42; Repeats 1..9 = identical Seed 42 + i.i.d. N(0, sigma^2) on all params; IDENTICAL data order!")
    print("=" * 120, flush=True)

    tr_t, va_t, tok_bytes, _ = load_tinystories_tokens(vocab_size=512, max_chars=3_000_000)
    seq_len = 64
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 64 * 128), 64))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])
    bpt = float(tok_bytes[val_Y].mean().item())

    # Pre-generate identical training batch start indices for all 10 repeats
    rng_data = np.random.default_rng(seed * 1009 + 7)
    batch_starts = [rng_data.integers(0, len(tr_t) - seq_len - 1, size=16) for _ in range(steps)]

    def make_base():
        torch.manual_seed(seed)
        return _make_pip_lm(lambda: PipEigenControlBlock(128, 160, 192, "pure_signed", "t5"))

    # Capture base ternary signs at step 0 for comparison
    base_ref = make_base()
    base_params = [p.detach().clone() for p in base_ref.parameters()]
    base_l2 = math.sqrt(sum(float(p.pow(2).sum().item()) for p in base_params))
    with torch.no_grad():
        base_q0 = [
            torch.clamp(torch.round(l.weight / l.weight.abs().mean(-1, keepdim=True).clamp_min(1e-5)), -1, 1).clone()
            for l in base_ref.all_body_lins()
        ]

    ppls, bpbs = [], []
    for rep in range(n_repeats):
        model = make_base()
        if rep > 0:
            gen = torch.Generator().manual_seed(9000 + rep)
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * sigma)
        with torch.no_grad():
            max_diff = max(float((p - bp).abs().max().item()) for p, bp in zip(model.parameters(), base_params))
            rel_l2 = math.sqrt(sum(float((p - bp).pow(2).sum().item()) for p, bp in zip(model.parameters(), base_params))) / base_l2
            q0_flips = sum(
                int((torch.clamp(torch.round(l.weight / l.weight.abs().mean(-1, keepdim=True).clamp_min(1e-5)), -1, 1) != bq).sum().item())
                for l, bq in zip(model.all_body_lins(), base_q0)
            )

        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
        model.train()
        for step in range(1, steps + 1):
            lr = 4e-3 * (step / 25.0) if step <= 25 else 4e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - 25) / (steps - 25))))
            for pg in opt.param_groups:
                pg["lr"] = lr
            starts = batch_starts[step - 1]
            xb = torch.stack([tr_t[s:s + seq_len] for s in starts])
            yb = torch.stack([tr_t[s + 1:s + seq_len + 1] for s in starts])
            opt.zero_grad()
            F.cross_entropy(model(xb).reshape(-1, 512), yb.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = sum(
                float(F.cross_entropy(model(val_X[i:i + 32]).reshape(-1, 512), val_Y[i:i + 32].reshape(-1)).item()) * len(val_X[i:i + 32])
                for i in range(0, len(val_X), 32)
            ) / len(val_X)
        ppl = math.exp(vl)
        bpb = vl / (math.log(2.0) * bpt)
        ppls.append(ppl)
        bpbs.append(bpb)
        tag = "BASE (sigma=0)" if rep == 0 else f"pert #{rep:d}       "
        print(
            f"  [{tag}] init_max={max_diff:.2e} | rel_L2={rel_l2:.2e} | step0_T5_flips={q0_flips:3d} | "
            f"Val PPL={ppl:.4f} | Val BPB={bpb:.4f}",
            flush=True,
        )

    arr_p = np.array(ppls)
    arr_b = np.array(bpbs)
    p_pert = arr_p[1:]
    print("\n  --- Spread Summary (All 10 runs: 1 base + 9 perturbed) ---", flush=True)
    print(
        f"  Val PPL : min={arr_p.min():.4f}, max={arr_p.max():.4f}, range={arr_p.max()-arr_p.min():.4f}, "
        f"mean={arr_p.mean():.4f} ± {arr_p.std(ddof=1):.4f} (sample SD), pop_SD={arr_p.std():.4f}, "
        f"median={np.median(arr_p):.4f}, IQR=[{np.percentile(arr_p,25):.4f}, {np.percentile(arr_p,75):.4f}]",
        flush=True,
    )
    print(
        f"  Val BPB : min={arr_b.min():.4f}, max={arr_b.max():.4f}, range={arr_b.max()-arr_b.min():.4f}, "
        f"mean={arr_b.mean():.4f} ± {arr_b.std(ddof=1):.4f} (sample SD)",
        flush=True,
    )
    print(
        f"  Perturbed-9 only PPL: min={p_pert.min():.4f}, max={p_pert.max():.4f}, "
        f"range={p_pert.max()-p_pert.min():.4f}, mean={p_pert.mean():.4f} ± {p_pert.std(ddof=1):.4f}",
        flush=True,
    )


# =====================================================================
#  3. REQUEST 3: MANY-FIT PER-FIT SUCCESS RATE (HYPERCUBE VS DODEC)
# =====================================================================
def summarize_hc_records(label: str, splits, fits_per_split: int, cv_picks, records, split_best):
    names = list(records.keys())
    n_total = len(records[names[0]])
    print(f"\n=== MERGED SUMMARY: {label} | {len(splits)} splits x {fits_per_split} fits/split = {n_total} independent fits/model ===", flush=True)
    print(f"  (HyperCube-CV internal picks across {len(splits)} splits: {cv_picks})", flush=True)
    print(f"  [PER-FIT SUMMARY across ALL {n_total} independent fits]", flush=True)
    for nm in names:
        recs = records[nm]
        ho_a = np.array([z["ho"] for z in recs])
        tr_a = np.array([z["tr_acc"] for z in recs])
        rc_a = np.array([z["rc"] for z in recs])
        rt_a = np.array([z["rt"] for z in recs])
        k_ho95 = int(np.sum(ho_a > 95.0))
        k_ho100 = int(np.sum(ho_a >= 99.99))
        k_rc95 = int(np.sum(rc_a > 95.0))
        k_rt95 = int(np.sum(rt_a > 95.0))
        ci_ho = wilson_ci(k_ho95, n_total)
        ci_rc = wilson_ci(k_rc95, n_total)
        k_both100 = int(np.sum((ho_a >= 99.99) & (tr_a >= 99.99)))
        agree = int(np.sum((rt_a > 95.0) == ((ho_a >= 99.99) & (tr_a >= 99.99))))
        print(
            f"  {nm:<36} | HO>95: {k_ho95:2d}/{n_total} ({100*k_ho95/n_total:5.1f}%, 95%CI [{ci_ho[0]:4.1f},{ci_ho[1]:4.1f}]) "
            f"| HO=100%: {k_ho100:2d}/{n_total} | Cont-L1000>95: {k_rc95:2d}/{n_total} ({100*k_rc95/n_total:5.1f}%, 95%CI [{ci_rc[0]:4.1f},{ci_rc[1]:4.1f}]) "
            f"| HO med={np.median(ho_a):5.1f}% [{np.percentile(ho_a,25):4.1f},{np.percentile(ho_a,75):4.1f}] mean={ho_a.mean():5.1f}% "
            f"| Table>95={k_rt95:2d}/{n_total} (exact-1step-table match: {agree}/{n_total}, full100={k_both100})",
            flush=True,
        )
    print(f"  [TRAIN-ONLY BEST-OF-{fits_per_split} PER SPLIT across {len(splits)} splits]", flush=True)
    for nm in names:
        sb = split_best[nm]
        ho_s = np.array([z["ho"] for z in sb])
        rc_s = np.array([z["rc"] for z in sb])
        print(
            f"  {nm:<36} | Split Best-{fits_per_split} HO={ho_s.mean():5.1f}±{ho_s.std():4.1f}% "
            f"(HO>95: {int(np.sum(ho_s>95))}/{len(splits)}) | "
            f"Cont-L1000={rc_s.mean():5.1f}% (Cont>95: {int(np.sum(rc_s>95))}/{len(splits)})",
            flush=True,
        )


def run_hc_manyfits(group_filter: str = "all", splits=None, save_json: str = ""):
    if splits is None:
        splits = list(range(100, 110))
    a5_mul, a5_g12 = build_a5_12gens()
    s5_mul, s5_g8 = build_s5_table()
    all_groups = [
        ("a5", "A_5 (60 states x 12 gens, 25% held out = 180 pairs)", a5_mul, a5_g12, 5),  # 10 x 5 = 50 fits/model!
        ("s5", "S_5 (120 states x 8 gens, 25% held out = 240 pairs — ODD SWAPS)", s5_mul, s5_g8, 3),  # 10 x 3 = 30 fits/model!
    ]
    groups = [g for g in all_groups if group_filter == "all" or g[0] == group_filter]

    print("\n" + "=" * 120)
    print(f"REQUEST 3: Per-Fit Success Over Many Independent Fits (splits={splits})")
    print("  All final fits use IDENTICAL 1,600 epochs. Table-L1000 is shown ONLY to verify non-independence from HO25%==100%.")
    print("=" * 120, flush=True)

    payload = {}
    for gkey, label, mul, gens, fits_per_split in groups:
        n_gen, n_state = len(gens), mul.shape[0]
        n_total = len(splits) * fits_per_split
        print(f"\n--- {label} | {len(splits)} splits x {fits_per_split} fits/split = {n_total} independent fits/model ---", flush=True)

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
            "1. HyperCube-Fixed (d=6, reg=0.5)",
            "2. HyperCube-CV (Train-Val ONLY)",
            "3. Dodec-SU(2) (Hardcoded SO(3))",
        ]
        records = {nm: [] for nm in names}
        split_best = {nm: [] for nm in names}
        cv_picks = []

        for sp_idx, split_seed in enumerate(splits):
            rng = np.random.default_rng(split_seed * 199 + n_state)
            perm = rng.permutation(M)
            n_tr = int(0.75 * M)
            tr_i, ho_i = perm[:n_tr], perm[n_tr:]
            g_tr, s_tr, y_tr = torch.tensor(all_g[tr_i]), torch.tensor(all_s[tr_i]), torch.tensor(all_y[tr_i])
            g_ho, s_ho, y_ho = torch.tensor(all_g[ho_i]), torch.tensor(all_s[ho_i]), torch.tensor(all_y[ho_i])

            n_iv = int(0.80 * n_tr)
            iv_tr, iv_va = tr_i[:n_iv], tr_i[n_iv:]
            g_it, s_it, y_it = torch.tensor(all_g[iv_tr]), torch.tensor(all_s[iv_tr]), torch.tensor(all_y[iv_tr])
            g_iv, s_iv, y_iv = torch.tensor(all_g[iv_va]), torch.tensor(all_s[iv_va]), torch.tensor(all_y[iv_va])
            best_cfg, best_va = (4, 0.5), -1.0
            for d_c in (3, 4, 5, 6):
                for r_c in (0.1, 0.5):
                    mc = fit_hypercube(n_gen, n_state, g_it, s_it, y_it, d=d_c, reg=r_c, seed=split_seed * 7 + d_c, epochs=900)
                    with torch.no_grad():
                        va_acc = float((mc.step_logits(g_iv, s_iv).argmax(-1) == y_iv).float().mean().item())
                    if va_acc > best_va:
                        best_va = va_acc; best_cfg = (d_c, r_c)
            cv_picks.append(f"d={best_cfg[0]},r={best_cfg[1]}")

            sp_runs = {nm: [] for nm in names}
            for r in range(fits_per_split):
                fit_seed = split_seed * 101 + r * 37
                m_fix = fit_hypercube(n_gen, n_state, g_tr, s_tr, y_tr, d=6, reg=0.5, seed=fit_seed, epochs=1600)
                m_cv = fit_hypercube(n_gen, n_state, g_tr, s_tr, y_tr, d=best_cfg[0], reg=best_cfg[1], seed=fit_seed, epochs=1600)
                torch.manual_seed(fit_seed)
                m_dod = Dodec600CellTransitionModel(n_gen, n_state)
                opt = torch.optim.Adam(m_dod.parameters(), lr=3.5e-2)
                m_dod.train()
                for _ in range(1600):
                    opt.zero_grad(); F.cross_entropy(m_dod.step_logits(g_tr, s_tr), y_tr).backward(); opt.step()
                m_dod.eval()

                for nm, m, is_hc in [(names[0], m_fix, True), (names[1], m_cv, True), (names[2], m_dod, False)]:
                    with torch.no_grad():
                        tr_ce = float(F.cross_entropy(m.step_logits(g_tr, s_tr), y_tr).item())
                        tr_obj = tr_ce + (0.1 * float(m.reg_loss().item()) if is_hc else 0.0)
                        tr_acc = float((m.step_logits(g_tr, s_tr).argmax(-1) == y_tr).float().mean().item()) * 100.0
                        ho_acc = float((m.step_logits(g_ho, s_ho).argmax(-1) == y_ho).float().mean().item()) * 100.0
                        rc = m.rollout_acc(x_ro_t, y_ro_t)
                        rt = discrete_table_rollout_acc(m, n_gen, n_state, x_ro_t, y_ro_t)
                    rec = {"split": split_seed, "fit": r, "tr_obj": tr_obj, "tr_acc": tr_acc, "ho": ho_acc, "rc": rc, "rt": rt}
                    records[nm].append(rec)
                    sp_runs[nm].append(rec)

            for nm in names:
                best_rec = min(sp_runs[nm], key=lambda z: z["tr_obj"])
                split_best[nm].append(best_rec)

            print(
                f"  [Split {split_seed} ({sp_idx+1}/{len(splits)}), CV={best_cfg}] "
                f"CV fits HO>95: {sum(1 for z in sp_runs[names[1]] if z['ho']>95)}/{fits_per_split} "
                f"(Cont>95: {sum(1 for z in sp_runs[names[1]] if z['rc']>95)}/{fits_per_split}) | "
                f"Dodec fits HO>95: {sum(1 for z in sp_runs[names[2]] if z['ho']>95)}/{fits_per_split} "
                f"(Cont>95: {sum(1 for z in sp_runs[names[2]] if z['rc']>95)}/{fits_per_split})",
                flush=True,
            )

        summarize_hc_records(label, splits, fits_per_split, cv_picks, records, split_best)
        payload[gkey] = {
            "label": label, "splits": splits, "fits_per_split": fits_per_split,
            "cv_picks": cv_picks, "records": records, "split_best": split_best,
        }

    if save_json:
        with open(save_json, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"  Saved shard JSON -> {save_json}", flush=True)


def merge_hc_jsons(paths):
    merged = {}
    for p in paths:
        with open(p) as f:
            d = json.load(f)
        for gkey, v in d.items():
            if gkey not in merged:
                merged[gkey] = {
                    "label": v["label"], "splits": list(v["splits"]),
                    "fits_per_split": v["fits_per_split"],
                    "cv_picks": list(v["cv_picks"]),
                    "records": {k: list(val) for k, val in v["records"].items()},
                    "split_best": {k: list(val) for k, val in v["split_best"].items()},
                }
            else:
                merged[gkey]["splits"].extend(v["splits"])
                merged[gkey]["cv_picks"].extend(v["cv_picks"])
                for k in merged[gkey]["records"]:
                    merged[gkey]["records"][k].extend(v["records"][k])
                    merged[gkey]["split_best"][k].extend(v["split_best"][k])
    for gkey, v in merged.items():
        summarize_hc_records(v["label"], v["splits"], v["fits_per_split"], v["cv_picks"], v["records"], v["split_best"])


# =====================================================================
#  4. REQUEST 4: FINAL-STEP PARITY PREDICTED-CLASS SHARES
# =====================================================================
def run_parity_shares(seeds, steps: int = 300):
    print("\n" + "=" * 120)
    print(f"REQUEST 4: Final-Step Parity (L=128) Predicted-Class Shares ({len(seeds)} seeds, exact Check 2D blocks)")
    print("=" * 120, flush=True)

    d, di, ffn = 48, 64, 96
    rng_te = np.random.default_rng(5000 + len("parity") * 17)
    x16, y16, _, _ = sample_formal_task("parity", 300, 16, rng_te)
    x64, y64, _, _ = sample_formal_task("parity", 300, 64, rng_te)
    x128, y128, _, _ = sample_formal_task("parity", 200, 128, rng_te)
    rng_te2 = np.random.default_rng(99991)
    x128_big, y128_big, _, _ = sample_formal_task("parity", 1000, 128, rng_te2)

    true1_200 = float((y128[:, -1] == 1).float().mean().item()) * 100.0
    true1_1000 = float((y128_big[:, -1] == 1).float().mean().item()) * 100.0
    print(f"  Ground-truth L=128 final-step Class-1 share: N=200 set = {true1_200:.1f}% (Class-0 = {100.0-true1_200:.1f}%) | N=1000 set = {true1_1000:.1f}%", flush=True)

    builders = [
        ("1. Pip-Baseline-T5 (sig(-k), pos g)",         lambda: FormalHead(2, 2, d, nn.ModuleList([PipMinGRUBlock(d, di, ffn, "t5") for _ in range(2)]))),
        ("2. Pip-PosDecay-Tanh (100% sig(-k), tanh)",   lambda: FormalHead(2, 2, d, nn.ModuleList([PipEigenControlBlock(d, di, ffn, "pos_sigmoid", "t5") for _ in range(2)]))),
        ("3. Pip-AbsTanh-T5 (100% |tanh(k)|>=0, tanh)", lambda: FormalHead(2, 2, d, nn.ModuleList([PipEigenControlBlock(d, di, ffn, "abs_tanh", "t5") for _ in range(2)]))),
        ("4. Pip-SignedReal-50% (50% tanh + 50% mGRU)", lambda: FormalHead(2, 2, d, nn.ModuleList([PipSignedRealBlock(d, di, ffn, "t5", pure_signed=False) for _ in range(2)]))),
        ("5. Pip-PureSigned-T5 (100% tanh(k), tanh)",   lambda: FormalHead(2, 2, d, nn.ModuleList([PipEigenControlBlock(d, di, ffn, "pure_signed", "t5") for _ in range(2)]))),
    ]

    for name, fn in builders:
        print(f"\n  {name}:", flush=True)
        accs, bals, p1s, p1s_big, accs_big = [], [], [], [], []
        for seed in seeds:
            torch.manual_seed(seed)
            m = fn()
            opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4)
            rng = np.random.default_rng(seed * 73 + 2)
            m.train()
            for step in range(1, steps + 1):
                lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                L = 4 if step < 0.25 * steps else (8 if step < 0.50 * steps else 16)
                xb, yb, _, _ = sample_formal_task("parity", 64, L, rng)
                opt.zero_grad(); F.cross_entropy(m(xb).reshape(-1, 2), yb.reshape(-1)).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                p_last = m(x128).argmax(-1)[:, -1]
                y_last = y128[:, -1]
                acc = float((p_last == y_last).float().mean().item()) * 100.0
                r0 = float((p_last[y_last == 0] == 0).float().mean().item()) * 100.0
                r1 = float((p_last[y_last == 1] == 1).float().mean().item()) * 100.0
                bal = 0.5 * (r0 + r1)
                p1 = float((p_last == 1).float().mean().item()) * 100.0
                p0 = 100.0 - p1

                pb = m(x128_big).argmax(-1)[:, -1]
                yb_ = y128_big[:, -1]
                acc_b = float((pb == yb_).float().mean().item()) * 100.0
                p1_b = float((pb == 1).float().mean().item()) * 100.0

            accs.append(acc); bals.append(bal); p1s.append(p1); p1s_big.append(p1_b); accs_big.append(acc_b)
            print(
                f"    Seed {seed} | N=200: Acc={acc:5.1f}% BalAcc={bal:5.1f}% Pred(c0={p0:5.1f}%, c1={p1:5.1f}%) "
                f"| N=1000: Acc={acc_b:5.1f}% Pred(c1={p1_b:5.1f}%)",
                flush=True,
            )
        const_n = sum(1 for v in p1s if v <= 1.0 or v >= 99.0)
        print(
            f"    ==> SUMMARY | N=200 Acc={np.mean(accs):5.1f}±{np.std(accs):4.1f}% | BalAcc={np.mean(bals):5.1f}±{np.std(bals):4.1f}% | "
            f"Pred-c1={np.mean(p1s):5.1f}±{np.std(p1s):4.1f}% (const-class seeds: {const_n}/{len(seeds)}) | "
            f"N=1000 Acc={np.mean(accs_big):5.1f}±{np.std(accs_big):4.1f}% Pred-c1={np.mean(p1s_big):5.1f}±{np.std(p1s_big):4.1f}%",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, required=True, choices=["kr_cayley_exp", "pip_perturb", "hc_manyfits", "hc_merge", "parity_shares"])
    parser.add_argument("--group", type=str, default="all", choices=["all", "a5", "s5"])
    parser.add_argument("--splits", type=str, default="", help="Comma-separated split seeds, e.g. 100,101,102,103,104")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--merge-jsons", type=str, default="", help="Comma-separated shard JSON files to merge")
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.only == "kr_cayley_exp":
        run_kr_cayley_vs_exp(seeds=[42, 43, 44, 45, 46], steps=500)
    elif args.only == "pip_perturb":
        run_pip_perturbation_spread(seed=42, n_repeats=10, sigma=1e-6, steps=240)
    elif args.only == "hc_manyfits":
        sp = [int(x) for x in args.splits.split(",") if x] if args.splits else list(range(100, 110))
        run_hc_manyfits(group_filter=args.group, splits=sp, save_json=args.save_json)
    elif args.only == "hc_merge":
        merge_hc_jsons([x for x in args.merge_jsons.split(",") if x])
    elif args.only == "parity_shares":
        run_parity_shares(seeds=[42, 43, 44, 45, 46], steps=300)


if __name__ == "__main__":
    main()
