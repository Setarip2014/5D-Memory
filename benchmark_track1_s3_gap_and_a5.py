#!/usr/bin/env python3
"""
TRACK 1: THE S_3 LEARNING GAP & A_5 DEPTH IMPOSSIBILITY (arXiv:2603.01959)
==========================================================================
Investigates the exact diagnostic puzzle raised from our Cardputer 1M synthesis
(where 2-layer Pip-Complex-U(1) topped out at ~51% on S_3) alongside the theory
of diagonal complex SSMs (arXiv:2603.01959):

  1. Exp 1A — Surgical 7-Step Ablation Ladder on S_3 (5 seeds, train L<=16, test L=16/64/256):
       A0: Exact repo PipComplexU1Block (T5 QAT, coupled (1-z)/z gate, h_0=0, +1 real bias, mu=0.5, L=16)
       A1: + FP32 (removes T5 ternary quantization noise)
       A2: + Decoupled (a_t, b_t) + h_0=1 unit init + mu=0 (fixes Lemma 1 zero-state obstruction)
       A3: + Direct angle parameterization e^{i*theta} (removes +1 bias & origin singularity)
       A4: + Length curriculum (L = 2 -> 4 -> 8 -> 16)
       A5: + Pure neutral unit-circle scan (|a_t|=1, b_t=0, h_0=1; fixes Lemma 2-3 drift)
       A6: Winning neutral scan BACK IN T5 1.58-bit ternary QAT!

  2. Exp 1B — Exact Depth Separation & Krohn-Rhodes Layer-1 Probe on S_3 (5 seeds):
       - Compare Depth=1 vs Depth=2 Diagonal Complex-U(1) (theory: S_3 = Z_3 ⋊ Z_2 has derived
         length 2, so Depth=1 caps at abelian quotient Z_2 <= 33.3% on 6 states, while Depth=2 -> 100%).
       - Compare Depth=1 Non-Abelian Quat-SU(2) (with SO(3) quadratic readout R(q) resolving +/-q cover;
         S_3 = D_3 embeds directly in SO(3) so Depth=1 suffices!).
       - Linear probe on Layer-1 hidden states of solved Depth=2 Complex-U(1) to verify whether
         gradient descent organically discovered Layer 1 = Z_2 parity -> Layer 2 = Z_3!

  3. Exp 1C — Non-Solvable A_5 (60 States) Impossibility Wall (5 seeds, train L<=16, test L=16/64/256):
       - Per arXiv:2603.01959, NO finite-depth diagonal complex SSM can track non-solvable A_5
         at finite precision & arbitrary length.
       - Test Diagonal Complex-U(1) at Depth=1, Depth=2, and Depth=4 (with the exact winning
         neutral-unit + curriculum recipe!) vs 1-Layer Continuous Non-Abelian Quat-SU(2) (SO(3) readout,
         ZERO hardcoded 600-cell lattice!) vs 1-Layer Snapped 2I (600-cell) Quat-SU(2).
"""

import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
#  1. EXACT PARALLEL SCANS (COMPLEX U(1) & QUATERNION SU(2)) + T5 STE
# =====================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


class QuantLinear(nn.Module):
    """Exact Pip T5 (1.58-bit ternary) or FP32 linear layer."""

    def __init__(self, in_f: int, out_f: int, mode: str = "fp32", bias: bool = False):
        super().__init__()
        self.mode = mode
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        self.gamma = nn.Parameter(torch.ones(out_f, 1)) if mode == "t5" else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "fp32":
            return F.linear(x, self.weight, self.bias)
        w = self.weight
        s = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
        w_q = torch.clamp(torch.round(w / s), -1.0, 1.0) * s * self.gamma
        return F.linear(x, w + (w_q - w).detach(), self.bias)


def cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ar, ai = a[..., 0], a[..., 1]
    br, bi = b[..., 0], b[..., 1]
    return torch.stack([ar * br - ai * bi, ar * bi + ai * br], dim=-1)


def fast_complex_scan(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor = None) -> torch.Tensor:
    """
    Exact O(log T) Blelloch parallel scan for h_t = a_t * h_{t-1} + b_t in C.
    If h0 is provided (shape (B, 1, C, 2) or broadcastable), injects a_0 * h0 into step 0!
    """
    B, T, C, _ = a.shape
    a_cur = a
    b_cur = b.clone()
    if h0 is not None:
        b_cur[:, 0:1] = b_cur[:, 0:1] + cmul(a_cur[:, 0:1], h0)
    step = 1
    while step < T:
        a_l, a_r = a_cur[:, :-step], a_cur[:, step:]
        b_l, b_r = b_cur[:, :-step], b_cur[:, step:]
        a_cur = torch.cat([a_cur[:, :step], cmul(a_r, a_l)], dim=1)
        b_cur = torch.cat([b_cur[:, :step], cmul(a_r, b_l) + b_r], dim=1)
        step *= 2
    return b_cur


def qmul(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    pw, px, py, pz = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    qw, qx, qy, qz = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack([
        pw * qw - px * qx - py * qy - pz * qz,
        pw * qx + px * qw + py * qz - pz * qy,
        pw * qy - px * qz + py * qw + pz * qx,
        pw * qz + px * qy - py * qx + pz * qw,
    ], dim=-1)


def fast_quat_mul_scan(q: torch.Tensor) -> torch.Tensor:
    """Exact O(log T) multiplicative parallel scan: H_t = q_t * H_{t-1} with H_0 = (1,0,0,0)."""
    T = q.shape[1]
    cur = q
    step = 1
    while step < T:
        cur = torch.cat([cur[:, :step], qmul(cur[:, step:], cur[:, :-step])], dim=1)
        step *= 2
    return cur


def quat_to_so3(q: torch.Tensor) -> torch.Tensor:
    """
    Exact quadratic SO(3) rotation matrix R(q) (9 floats) from unit quaternion q.
    Crucially R(-q) == R(q) identically, resolving the SU(2) -> SO(3) +/-q double-cover obstruction!
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack([
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y),
        2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
        2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y),
    ], dim=-1)


def build_2i_600cell_quats() -> torch.Tensor:
    """Exact 120 unit quaternions of the binary icosahedral group 2I (600-cell vertices)."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    inv_phi = 1.0 / phi
    pts = []
    # 8 axis permutations
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = s
            pts.append(v)
    # 16 half-integer signs
    for s0 in (-0.5, 0.5):
        for s1 in (-0.5, 0.5):
            for s2 in (-0.5, 0.5):
                for s3 in (-0.5, 0.5):
                    pts.append([s0, s1, s2, s3])
    # 96 even permutations of (0, +/-1/2, +/-phi/2, +/-1/(2*phi))
    even_perms = [
        (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2),
        (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
        (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1),
        (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0),
    ]
    for p in even_perms:
        for s1 in (-1.0, 1.0):
            for s2 in (-1.0, 1.0):
                for s3 in (-1.0, 1.0):
                    vals = [0.0, 0.5 * s1, 0.5 * phi * s2, 0.5 * inv_phi * s3]
                    v = [0.0, 0.0, 0.0, 0.0]
                    for k in range(4):
                        v[p[k]] = vals[k]
                    pts.append(v)
    Q = torch.tensor(pts, dtype=torch.float32)
    Q = F.normalize(Q, dim=-1)
    assert Q.shape == (120, 4)
    return Q


# =====================================================================
#  2. EXACT FINITE-GROUP BENCHMARK DATA (S_3 AND A_5)
# =====================================================================
def build_s3_table():
    perms = [
        (0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)
    ]
    # Parity (sign): 0 = even (A_3 = Z_3), 1 = odd (transpositions)
    parities = [0, 1, 1, 1, 0, 0]
    p2i = {p: i for i, p in enumerate(perms)}
    mul = np.zeros((6, 6), dtype=np.int64)
    for i, pi in enumerate(perms):
        for j, pj in enumerate(perms):
            mul[i, j] = p2i[tuple(pi[pj[k]] for k in range(3))]
    return mul, np.array(parities, dtype=np.int64)


def build_a5_table():
    """Exact 60-element alternating group A_5 (even permutations of 5 items)."""
    from itertools import permutations
    evens = []
    for p in permutations(range(5)):
        inv = sum(1 for i in range(5) for j in range(i + 1, 5) if p[i] > p[j])
        if inv % 2 == 0:
            evens.append(p)
    assert len(evens) == 60
    p2i = {p: i for i, p in enumerate(evens)}
    mul = np.zeros((60, 60), dtype=np.int64)
    for i, pi in enumerate(evens):
        for j, pj in enumerate(evens):
            mul[i, j] = p2i[tuple(pi[pj[k]] for k in range(5))]
    # Pick 6 canonical generators (identity, 2x 3-cycles, 2x 5-cycles, 1x double-transposition)
    # that generate the entire A_5 group!
    gens = [
        p2i[(0, 1, 2, 3, 4)],  # id
        p2i[(1, 2, 0, 3, 4)],  # (0 1 2)
        p2i[(0, 1, 3, 4, 2)],  # (2 3 4)
        p2i[(1, 2, 3, 4, 0)],  # (0 1 2 3 4)
        p2i[(4, 0, 1, 2, 3)],  # (0 4 3 2 1)
        p2i[(1, 0, 3, 2, 4)],  # (0 1)(2 3)
    ]
    # Verify generators generate all 60 elements
    seen = {0}
    frontier = [0]
    while frontier:
        cur = frontier.pop()
        for g in gens:
            nxt = int(mul[g, cur])
            if nxt not in seen:
                seen.add(nxt)
                frontier.append(nxt)
    assert len(seen) == 60
    return mul, np.array(gens, dtype=np.int64)


S3_MUL, S3_PARITY = build_s3_table()
A5_MUL, A5_GENS = build_a5_table()


def sample_group_batch(mul_table: np.ndarray, gen_ids: np.ndarray, n_seq: int, seq_len: int, rng: np.random.Generator):
    n_tok = len(gen_ids)
    X_tok = rng.integers(0, n_tok, size=(n_seq, seq_len), dtype=np.int64)
    X_g = gen_ids[X_tok]
    Y = np.zeros((n_seq, seq_len), dtype=np.int64)
    st = np.zeros(n_seq, dtype=np.int64)
    for t in range(seq_len):
        st = mul_table[X_g[:, t], st]
        Y[:, t] = st
    return torch.tensor(X_tok, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


# =====================================================================
#  3. ABLATION BLOCKS: COMPLEX U(1) VARIANTS & NON-ABELIAN QUAT-SU(2)
# =====================================================================
class ConfigurableComplexBlock(nn.Module):
    """
    Single unified block covering every step of the A0 -> A6 ablation ladder:
      - coupled_gate=True : h_t = (1-z) r h_{t-1} + z tanh(v), h_0 = 0  (exact repo PipComplexU1)
      - coupled_gate=False: h_t = rho * r * h_{t-1} + b_scale * tanh(v), h_0 = (1, 0)
      - pure_neutral=True : h_t = r * h_{t-1}, h_0 = (1, 0)  (|a_t|=1, b_t=0: exact neutral torus!)
      - angle_param=False : r = normalize(r_raw + [1, 0])  (+1 real-axis bias)
      - angle_param=True  : r = (cos(theta), sin(theta))   (unbiased angle parameterization)
    """

    def __init__(
        self,
        d: int = 64,
        n_c: int = 48,
        ffn: int = 128,
        mode: str = "fp32",
        coupled_gate: bool = True,
        use_mu: bool = True,
        angle_param: bool = False,
        pure_neutral: bool = False,
    ):
        super().__init__()
        self.d = d
        self.n_c = n_c
        self.di = 2 * n_c
        self.coupled_gate = coupled_gate
        self.use_mu = use_mu
        self.angle_param = angle_param
        self.pure_neutral = pure_neutral

        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5)) if use_mu else None

        if pure_neutral:
            # angle (n_c) + out_gate (2*n_c)
            in_dim = n_c + 2 * n_c
        elif angle_param:
            # decay (n_c) + angle (n_c) + v (2*n_c) + b_gate (n_c) + out_gate (2*n_c)
            in_dim = 7 * n_c
        else:
            # decay/z (n_c) + r_raw (2*n_c) + v (2*n_c) + out_gate (2*n_c) [+ b_gate if decoupled]
            in_dim = 7 * n_c if coupled_gate else 8 * n_c

        self.inp = QuantLinear(d, in_dim, mode=mode, bias=(not coupled_gate))
        self.out = QuantLinear(self.di, d, mode=mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.up = QuantLinear(d, 2 * ffn, mode=mode)
        self.down = QuantLinear(ffn, d, mode=mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.n1)
        if self.use_mu:
            prev = F.pad(h, (0, 0, 1, -1))
            hh = h + self.mu * (prev - h)
        else:
            hh = h
        proj = self.inp(hh)
        n = self.n_c

        if self.pure_neutral:
            theta = math.pi * proj[..., :n]
            o_c = proj[..., n:3 * n]
            r_unit = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
            h0 = torch.zeros(B, 1, n, 2, device=x.device, dtype=x.dtype)
            h0[..., 0] = 1.0
            hc = fast_complex_scan(r_unit, torch.zeros_like(r_unit), h0=h0).reshape(B, T, self.di)
        elif self.coupled_gate:
            z = torch.sigmoid(proj[..., :n]).unsqueeze(-1)
            r_raw = proj[..., n:3 * n].view(B, T, n, 2)
            v_raw = proj[..., 3 * n:5 * n].view(B, T, n, 2)
            o_c = proj[..., 5 * n:7 * n]
            r_bias = torch.cat([r_raw[..., 0:1] + 1.0, r_raw[..., 1:2]], dim=-1)
            r_unit = F.normalize(r_bias, dim=-1, eps=1e-6)
            hc = fast_complex_scan((1.0 - z) * r_unit, z * torch.tanh(v_raw), h0=None).reshape(B, T, self.di)
        else:
            rho = torch.sigmoid(proj[..., :n] + 2.0).unsqueeze(-1)  # starts near neutral |a| ~ 0.88 -> 1.0
            if self.angle_param:
                theta = math.pi * proj[..., n:2 * n]
                r_unit = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
                v_raw = proj[..., 2 * n:4 * n].view(B, T, n, 2)
                bg = torch.sigmoid(proj[..., 4 * n:5 * n] - 2.0).unsqueeze(-1)
                o_c = proj[..., 5 * n:7 * n]
            else:
                r_raw = proj[..., n:3 * n].view(B, T, n, 2)
                r_bias = torch.cat([r_raw[..., 0:1] + 1.0, r_raw[..., 1:2]], dim=-1)
                r_unit = F.normalize(r_bias, dim=-1, eps=1e-6)
                v_raw = proj[..., 3 * n:5 * n].view(B, T, n, 2)
                bg = torch.sigmoid(proj[..., 5 * n:6 * n] - 2.0).unsqueeze(-1)
                o_c = proj[..., 6 * n:8 * n]
            h0 = torch.zeros(B, 1, n, 2, device=x.device, dtype=x.dtype)
            h0[..., 0] = 1.0
            hc = fast_complex_scan(rho * r_unit, bg * torch.tanh(v_raw), h0=h0).reshape(B, T, self.di)

        x = x + self.out(hc * F.silu(o_c))
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)


class NonAbelianQuatSO3Block(nn.Module):
    """
    1-Layer Non-Abelian SU(2) Quaternion Multiplicative SSM with exact SO(3) quadratic readout R(q).
    - H_t = q_t * H_{t-1}, H_0 = (1, 0, 0, 0)  (exact O(log T) parallel scan!)
    - Maps unit quaternion H_t -> 3x3 SO(3) matrix R(H_t) (9 floats) so +/-H_t map identically!
    - Zero hardcoded 600-cell lattice unless snap_2i=True (inference/STE snap to 2I 120 vertices).
    """

    def __init__(self, d: int = 64, n_q: int = 12, ffn: int = 128, mode: str = "fp32", snap_2i: bool = False):
        super().__init__()
        self.d = d
        self.n_q = n_q
        self.snap_2i = snap_2i
        self.n1 = nn.Parameter(torch.ones(d))
        # Axis-angle parameterization: 3D rotation vector omega -> q = (cos(|w|), sin(|w|) w/|w|)
        self.inp = QuantLinear(d, 3 * n_q, mode=mode, bias=True)
        self.out = QuantLinear(9 * n_q, d, mode=mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.up = QuantLinear(d, 2 * ffn, mode=mode)
        self.down = QuantLinear(ffn, d, mode=mode)
        if snap_2i:
            self.register_buffer("grid_2i", build_2i_600cell_quats())

    def _exp_so3(self, omega: torch.Tensor) -> torch.Tensor:
        # omega: (B, T, n_q, 3) -> exact unit quaternion via exponential map (smooth, zero singularity!)
        ang = torch.linalg.norm(omega, dim=-1, keepdim=True)
        half = 0.5 * ang
        # sin(half) / ang safely using sinc: sin(x/2)/x = 0.5 * sinc(x / (2*pi))
        scale = 0.5 * torch.sinc(half / math.pi)
        return torch.cat([torch.cos(half), omega * scale], dim=-1)

    def _snap_to_2i_ste(self, q: torch.Tensor) -> torch.Tensor:
        # Nearest vertex in 2I (120 vertices on S^3) with straight-through estimator!
        dots = torch.matmul(q, self.grid_2i.t())  # (..., 120)
        idx = dots.argmax(dim=-1)
        q_snap = self.grid_2i[idx]
        return q + (q_snap - q).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.n1)
        omega = math.pi * self.inp(h).view(B, T, self.n_q, 3)
        q = self._exp_so3(omega)
        if self.snap_2i:
            q = self._snap_to_2i_ste(q)
        H = fast_quat_mul_scan(q)
        if self.snap_2i and not self.training:
            # Exact finite-precision projection onto 2I manifold (zero floating-point drift at L=1000!)
            dots = torch.matmul(H, self.grid_2i.t())
            H = self.grid_2i[dots.argmax(dim=-1)]
        R_feat = quat_to_so3(H).reshape(B, T, 9 * self.n_q)
        x = x + self.out(R_feat)
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)


class GroupTrackerNet(nn.Module):
    def __init__(self, n_tok: int, n_states: int, d: int, blocks: nn.ModuleList):
        super().__init__()
        self.emb = nn.Embedding(n_tok, d)
        self.blocks = blocks
        self.nf = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, n_states)

    def forward(self, x: torch.Tensor, return_layer1: bool = False):
        h = self.emb(x)
        h1 = None
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i == 0:
                h1 = h
        logits = self.head(rms_norm(h, self.nf))
        if return_layer1:
            return logits, h1
        return logits


def train_group_tracker(
    model: nn.Module,
    mul_table: np.ndarray,
    gen_ids: np.ndarray,
    seed: int,
    steps: int = 400,
    batch_size: int = 64,
    lr: float = 6e-3,
    curriculum: bool = False,
    fixed_len: int = 16,
):
    n_states = mul_table.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed * 97 + 13)
    model.train()
    for step in range(1, steps + 1):
        cur_lr = lr * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        if curriculum:
            frac = step / steps
            if frac < 0.20:
                seq_len = 2
            elif frac < 0.40:
                seq_len = 4
            elif frac < 0.65:
                seq_len = 8
            else:
                seq_len = 16
        else:
            seq_len = fixed_len
        xb, yb = sample_group_batch(mul_table, gen_ids, batch_size, seq_len, rng)
        opt.zero_grad()
        lg = model(xb)
        loss = F.cross_entropy(lg.reshape(-1, n_states), yb.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()


@torch.no_grad()
def eval_group_lengths(model: nn.Module, tests: dict) -> dict:
    model.eval()
    res = {}
    for L, (xt, yt) in tests.items():
        pred = model(xt).argmax(-1)
        res[L] = (
            float((pred == yt).float().mean().item()) * 100.0,
            float((pred[:, -1] == yt[:, -1]).float().mean().item()) * 100.0,
        )
    return res


def probe_layer1_krohn_rhodes(model: GroupTrackerNet, x_tr, y_tr, x_te, y_te):
    """
    Fit closed-form ridge linear probes on frozen Layer-1 hidden states h1 of Depth=2 S_3 model:
      - Probe 1: Z_2 parity (even vs odd permutation, 2 classes, chance 50%)
      - Probe 2: Full S_3 state (6 classes, chance 16.7%; max if Layer 1 tracks ONLY Z_2 is 33.3%)
    """
    model.eval()
    with torch.no_grad():
        _, h1_tr = model(x_tr, return_layer1=True)
        _, h1_te = model(x_te, return_layer1=True)
    H_tr = h1_tr.reshape(-1, h1_tr.shape[-1]).numpy()
    H_te = h1_te.reshape(-1, h1_te.shape[-1]).numpy()
    # Add bias
    H_tr = np.concatenate([H_tr, np.ones((len(H_tr), 1), dtype=np.float32)], axis=1)
    H_te = np.concatenate([H_te, np.ones((len(H_te), 1), dtype=np.float32)], axis=1)
    y_tr_np = y_tr.reshape(-1).numpy()
    y_te_np = y_te.reshape(-1).numpy()

    def ridge_acc(ytr, yte, K):
        Yoh = np.eye(K, dtype=np.float32)[ytr]
        W = np.linalg.solve(H_tr.T @ H_tr + 1e-2 * np.eye(H_tr.shape[1]), H_tr.T @ Yoh)
        pred = (H_te @ W).argmax(-1)
        return float((pred == yte).mean()) * 100.0

    par_acc = ridge_acc(S3_PARITY[y_tr_np], S3_PARITY[y_te_np], 2)
    full_acc = ridge_acc(y_tr_np, y_te_np, 6)
    return par_acc, full_acc


# =====================================================================
#  4. EXPERIMENTS 1A, 1B, 1C
# =====================================================================
def run_exp1a_and_1b_s3(seeds, steps: int = 400):
    print("\n" + "=" * 116)
    print(f"EXP 1A & 1B: S_3 Learning Gap Ablation Ladder + Depth & Krohn-Rhodes Probe ({len(seeds)} seeds, train L<=16)")
    print("  Tested ZERO-SHOT on L=16 (All), L=64 (All / Last), and L=256 (All / Last)!")
    print("=" * 116, flush=True)

    s3_gens = np.arange(6, dtype=np.int64)
    rng_te = np.random.default_rng(7001)
    tests = {
        16: sample_group_batch(S3_MUL, s3_gens, 400, 16, rng_te),
        64: sample_group_batch(S3_MUL, s3_gens, 400, 64, rng_te),
        256: sample_group_batch(S3_MUL, s3_gens, 200, 256, rng_te),
    }
    x_pr_tr, y_pr_tr = sample_group_batch(S3_MUL, s3_gens, 128, 32, np.random.default_rng(7002))
    x_pr_te, y_pr_te = sample_group_batch(S3_MUL, s3_gens, 128, 32, np.random.default_rng(7003))

    d, nc, ffn, nq = 48, 24, 96, 8
    configs = [
        ("A0. Repo PipComplexU1 (T5, coupled, h0=0, L=16)",   lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "t5",   True,  True,  False, False) for _ in range(2)])), False, 260),
        ("A1. + FP32 (no T5 QAT, still coupled & h0=0)",     lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", True,  True,  False, False) for _ in range(2)])), False, steps),
        ("A2. + Decoupled (a,b) + h0=1 + mu=0 (+1 bias)",    lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, False, False) for _ in range(2)])), False, steps),
        ("A3. + Angle e^{i*th} (no +1 bias, fixed L=16)",    lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  False) for _ in range(2)])), False, steps),
        ("A4. + Length Curriculum (L=2->4->8->16, FP32)",    lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  False) for _ in range(2)])), True,  steps),
        ("A5. + Pure Neutral |a|=1, b=0, h0=1 (L=2->16)",    lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  True)  for _ in range(2)])), True,  steps),
        ("A6. Neutral |a|=1, b=0 BACK IN T5 Ternary QAT!",   lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "t5",   False, False, True,  True)  for _ in range(2)])), True,  steps),
        ("B1. Depth=1 Complex-U(1) Neutral (Too Shallow!)",  lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  True)  for _ in range(1)])), True,  steps),
        ("B2. Depth=1 Non-Abelian Quat-SU(2) + SO(3) Read",  lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([NonAbelianQuatSO3Block(d, nq, ffn, "fp32", snap_2i=False) for _ in range(1)])), True,  steps),
    ]

    summary = {name: {16: [], 64: [], 256: [], "last256": [], "p1_par": [], "p1_full": []} for name, *_ in configs}

    for name, fn, use_curr, n_steps in configs:
        t0 = time.perf_counter()
        for seed in seeds:
            torch.manual_seed(seed)
            m = fn()
            train_group_tracker(m, S3_MUL, s3_gens, seed=seed, steps=n_steps, curriculum=use_curr)
            ev = eval_group_lengths(m, tests)
            summary[name][16].append(ev[16][0])
            summary[name][64].append(ev[64][0])
            summary[name][256].append(ev[256][0])
            summary[name]["last256"].append(ev[256][1])
            if name.startswith("A5."):
                p_par, p_full = probe_layer1_krohn_rhodes(m, x_pr_tr, y_pr_tr, x_pr_te, y_pr_te)
                summary[name]["p1_par"].append(p_par)
                summary[name]["p1_full"].append(p_full)
        dt = time.perf_counter() - t0
        r = summary[name]
        print(
            f"  {name:<49} | L16={np.mean(r[16]):5.1f}±{np.std(r[16]):4.1f}% | "
            f"L64={np.mean(r[64]):5.1f}±{np.std(r[64]):4.1f}% | "
            f"L256={np.mean(r[256]):5.1f}±{np.std(r[256]):4.1f}% (last={np.mean(r['last256']):5.1f}%) [{dt:.1f}s]",
            flush=True,
        )

    r_a5 = summary["A5. + Pure Neutral |a|=1, b=0, h0=1 (L=2->16)"]
    print(
        f"\n  [Krohn-Rhodes Layer-1 Linear Probe on A5 Depth=2 Complex-U(1), L=32]\n"
        f"    Layer-1 Z_2 Parity Accuracy : {np.mean(r_a5['p1_par']):5.1f} ± {np.std(r_a5['p1_par']):4.1f}%  (chance=50.0%, exact Z_2=100.0%)\n"
        f"    Layer-1 Full S_3 Accuracy   : {np.mean(r_a5['p1_full']):5.1f} ± {np.std(r_a5['p1_full']):4.1f}%  (max if Layer 1 tracks ONLY Z_2 = 33.3%!)",
        flush=True,
    )


def run_exp1c_a5_wall(seeds, steps: int = 550):
    print("\n" + "=" * 116)
    print(f"EXP 1C: Non-Solvable A_5 (60 States) Impossibility Wall (arXiv:2603.01959, {len(seeds)} seeds, train L<=16)")
    print("  Same winning Neutral-Unit + Curriculum recipe on Diagonal Complex-U(1) Depth 1/2/4 vs 1-Layer Quat-SU(2)!")
    print("=" * 116, flush=True)

    rng_te = np.random.default_rng(8001)
    tests = {
        16: sample_group_batch(A5_MUL, A5_GENS, 400, 16, rng_te),
        64: sample_group_batch(A5_MUL, A5_GENS, 400, 64, rng_te),
        256: sample_group_batch(A5_MUL, A5_GENS, 200, 256, rng_te),
    }

    d, nc, ffn, nq = 48, 24, 96, 8
    configs = [
        ("1. Complex-U(1) Neutral Depth=1 (Abelian)",         lambda: GroupTrackerNet(6, 60, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True, True) for _ in range(1)]))),
        ("2. Complex-U(1) Neutral Depth=2 (Solvable d=2)",  lambda: GroupTrackerNet(6, 60, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True, True) for _ in range(2)]))),
        ("3. Complex-U(1) Neutral Depth=4 (Solvable d=4)",  lambda: GroupTrackerNet(6, 60, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True, True) for _ in range(4)]))),
        ("4. Quat-SU(2) Continuous Depth=1 (NO 2I Lattice)", lambda: GroupTrackerNet(6, 60, d, nn.ModuleList([NonAbelianQuatSO3Block(d, nq, ffn, "fp32", snap_2i=False) for _ in range(1)]))),
        ("5. Quat-SU(2) Snapped-2I Depth=1 (600-Cell)",     lambda: GroupTrackerNet(6, 60, d, nn.ModuleList([NonAbelianQuatSO3Block(d, nq, ffn, "fp32", snap_2i=True) for _ in range(1)]))),
    ]

    for name, fn in configs:
        l16, l64, l256, last256 = [], [], [], []
        t0 = time.perf_counter()
        for seed in seeds:
            torch.manual_seed(seed)
            m = fn()
            train_group_tracker(m, A5_MUL, A5_GENS, seed=seed, steps=steps, curriculum=True, lr=7e-3)
            ev = eval_group_lengths(m, tests)
            l16.append(ev[16][0])
            l64.append(ev[64][0])
            l256.append(ev[256][0])
            last256.append(ev[256][1])
        dt = time.perf_counter() - t0
        solved = sum(1 for v in last256 if v > 95.0)
        print(
            f"  {name:<49} | L16={np.mean(l16):5.1f}±{np.std(l16):4.1f}% | "
            f"L64={np.mean(l64):5.1f}±{np.std(l64):4.1f}% | "
            f"L256={np.mean(l256):5.1f}±{np.std(l256):4.1f}% (last={np.mean(last256):5.1f}%, {solved}/{len(seeds)}>95%) [{dt:.1f}s]",
            flush=True,
        )


def run_exp1b_s3_depth_and_drift(seeds, steps: int = 400):
    print("\n" + "=" * 116)
    print(f"EXP 1B: S_3 Depth Separation, Phase-Drift Diagnosis & Krohn-Rhodes Layer-1 Probe ({len(seeds)} seeds)")
    print("=" * 116, flush=True)

    s3_gens = np.arange(6, dtype=np.int64)
    rng_te = np.random.default_rng(7001)
    tests = {
        16: sample_group_batch(S3_MUL, s3_gens, 400, 16, rng_te),
        64: sample_group_batch(S3_MUL, s3_gens, 400, 64, rng_te),
        256: sample_group_batch(S3_MUL, s3_gens, 200, 256, rng_te),
    }
    x_pr_tr, y_pr_tr = sample_group_batch(S3_MUL, s3_gens, 128, 32, np.random.default_rng(7002))
    x_pr_te, y_pr_te = sample_group_batch(S3_MUL, s3_gens, 128, 32, np.random.default_rng(7003))

    d, nc, ffn, nq = 48, 24, 96, 8
    configs = [
        ("B1. Depth=1 Complex-U(1) Neutral (Too Shallow!)",  lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  True)  for _ in range(1)])), False, steps),
        ("B2. Depth=1 Non-Abelian Quat-SU(2) + SO(3) Read",  lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([NonAbelianQuatSO3Block(d, nq, ffn, "fp32", snap_2i=False) for _ in range(1)])), False, steps),
        ("B3. Depth=2 Complex-U(1) Neutral (L=2->32, 800st)",lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  True)  for _ in range(2)])), True,  800),
        ("B4. Depth=2 Complex-U(1) Decoupled (L=2->32, 800)",lambda: GroupTrackerNet(6, 6, d, nn.ModuleList([ConfigurableComplexBlock(d, nc, ffn, "fp32", False, False, True,  False) for _ in range(2)])), True,  800),
    ]

    for name, fn, ext_curr, n_steps in configs:
        l16, l64, l256, last256, p1_par, p1_full, drifts = [], [], [], [], [], [], []
        t0 = time.perf_counter()
        for seed in seeds:
            torch.manual_seed(seed)
            m = fn()
            if not ext_curr:
                train_group_tracker(m, S3_MUL, s3_gens, seed=seed, steps=n_steps, curriculum=True)
            else:
                # Extended curriculum L = 2 -> 4 -> 8 -> 16 -> 32 to diagnose phase-drift vs optimization!
                opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4)
                rng = np.random.default_rng(seed * 97 + 13)
                m.train()
                for step in range(1, n_steps + 1):
                    cur_lr = 6e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * step / n_steps)))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    frac = step / n_steps
                    L = 2 if frac < 0.15 else (4 if frac < 0.30 else (8 if frac < 0.50 else (16 if frac < 0.75 else 32)))
                    xb, yb = sample_group_batch(S3_MUL, s3_gens, 64, L, rng)
                    opt.zero_grad()
                    loss = F.cross_entropy(m(xb).reshape(-1, 6), yb.reshape(-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
            ev = eval_group_lengths(m, tests)
            l16.append(ev[16][0])
            l64.append(ev[64][0])
            l256.append(ev[256][0])
            last256.append(ev[256][1])
            if name.startswith("B3.") or name.startswith("B4."):
                pp, pf = probe_layer1_krohn_rhodes(m, x_pr_tr, y_pr_tr, x_pr_te, y_pr_te)
                p1_par.append(pp)
                p1_full.append(pf)
                # Measure Layer-1 min angle error (deg) from exact Z_2 {0, 180} across all 6 tokens!
                with torch.no_grad():
                    tok_emb = m.emb(torch.arange(6).unsqueeze(0))
                    b0 = m.blocks[0]
                    h0 = rms_norm(tok_emb, b0.n1)
                    proj = b0.inp(h0)[0]  # (6, ...)
                    th_deg = (180.0 * (proj[:, :nc] if b0.pure_neutral else proj[:, nc:2 * nc])) % 360.0
                    # Distance of each channel's 6 token angles to nearest Z_2 lattice {0, 180}
                    d0 = torch.minimum(th_deg, 360.0 - th_deg)
                    d180 = (th_deg - 180.0).abs()
                    # Check channels that actually separate odd vs even tokens (diff > 90 deg)
                    even_m = th_deg[[0, 4, 5]]
                    odd_m = th_deg[[1, 2, 3]]
                    err_ch = torch.minimum(d0, d180).mean(dim=0)  # (nc,)
                    sep_ch = ((even_m.mean(0) - odd_m.mean(0)).abs() > 60.0)
                    if sep_ch.any():
                        drifts.append(float(err_ch[sep_ch].min().item()))
                    else:
                        drifts.append(float(err_ch.min().item()))
        dt = time.perf_counter() - t0
        solved = sum(1 for v in last256 if v > 95.0)
        print(
            f"  {name:<50} | L16={np.mean(l16):5.1f}±{np.std(l16):4.1f}% | "
            f"L64={np.mean(l64):5.1f}±{np.std(l64):4.1f}% | "
            f"L256={np.mean(l256):5.1f}±{np.std(l256):4.1f}% (last={np.mean(last256):5.1f}%, {solved}/{len(seeds)}>95%) [{dt:.1f}s]",
            flush=True,
        )
        if p1_par:
            print(
                f"      -> Layer-1 Probe (L=32): Z_2 Parity={np.mean(p1_par):5.1f}±{np.std(p1_par):4.1f}% | "
                f"Full S_3={np.mean(p1_full):5.1f}±{np.std(p1_full):4.1f}% (exact Z_2 ceiling=33.3%) | "
                f"Best L1 Z_2 angle drift={np.mean(drifts):.2f}°/step",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--s3-steps", type=int, default=400)
    parser.add_argument("--a5-steps", type=int, default=550)
    parser.add_argument("--only", type=str, default="all", choices=["all", "s3", "s3_b", "a5"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    seeds = [42 + i for i in range(args.seeds)]
    if args.only in ("all", "s3"):
        run_exp1a_and_1b_s3(seeds=seeds, steps=args.s3_steps)
    if args.only in ("all", "s3_b"):
        run_exp1b_s3_depth_and_drift(seeds=seeds, steps=args.s3_steps)
    if args.only in ("all", "a5"):
        run_exp1c_a5_wall(seeds=seeds, steps=args.a5_steps)


if __name__ == "__main__":
    main()
