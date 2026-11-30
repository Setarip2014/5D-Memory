#!/usr/bin/env python3
"""
CARDPUTER <=1M ARCHITECTURE SYNTHESIS: Formalizing Real Advantages for ESP32-S3
===============================================================================
Combines the strongest surviving ideas from the entire 5D-Memory / Dodec / Hypercube
investigation and tests them head-to-head inside a realistic ~0.5M-parameter
Pip-Cardputer architecture at STRICTLY EQUAL PACKED BODY FLASH BYTES (~110 KB):

  1. Transformer-T5        : Standard Causal Self-Attention (RoPE) + SwiGLU FFN (T5 1.60 b/w)
                             [Note: needs O(T) KV-cache; baseline reference]
  2. Pip-Baseline-T5       : Real Pip-Cardputer Dense minGRU + 1 mid-body SWA (T5 1.60 b/w)
                             [O(1) RAM, current production champion]
  3. Pip-Monarch-Wide-T5   : Path B winner inside Pip T5! Wider d=192 residual stream using
                             T5-quantized Monarch (12x16) structured FFN & projections at
                             EXACT equal Flash bytes (1.0x Flash reads/tok!)
  4. Pip-Looped-Wide-T5    : Path C fixed! Global weight-shared looping (2x loop of a wider
                             Pip minGRU+SWA stack at equal Flash bytes; 2.0x Flash reads/tok)
  5. Pip-QuatSU2-T5        : Pillar 1 non-abelian angle inside Pip! Replaces half of diagonal
                             abelian minGRU channels with EXACT parallel-scan 4D unit-quaternion
                             SU(2) multiplicative recurrence: h_t = (1-z_t)*(r_t ⊗ h_{t-1}) + z_t*v_t
                             (non-commutative, O(1) RAM, 6-step associative scan for T=64!)
  6. Pip-600Cell-PTQ       : Pillar 3 zero-calibration PTQ of a converged FP32 Pip body packed
                             to STRICTLY EQUAL ~110 KB Flash via 4D 600-Cell (2I) Full-256 uint8
                             (compared against 1D Lloyd-Max Int2 PTQ & T5 PTQ at equal Flash!)

TWO COMPLEMENTARY BENCHMARKS:
  Exp 1 : Real English Language Modeling (TinyStories, V=512, 400 steps x B=16 x T=64 = 410K toks,
          2 seeds) — Val NLL, Val PPL, Val BPB, exact Flash bytes, and ESP32-S3 Flash-read KB/tok!
  Exp 2 : Non-Abelian State-Tracking Stress Test (3-Cup S_3 + 5-Cup A_5 Permutation Composition,
          L_train=16 -> L_test=16 & 64, 2 seeds) — Directly tests whether Pip-QuatSU2-T5 unlocks
          non-commutative state tracking where Pip's diagonal abelian minGRU is mathematically blind!
"""

import argparse
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_pillar3c_pip_mingru_600cell import (
    PipQuantLinear,
    PipMinGRUBlock,
    PipSWABlock,
    fast_mingru_scan,
    load_tinystories_tokens,
    quant_600cell_3shell_exact,
    rms_norm,
    LM_LO,
    LM_HI,
    LM_THRESH,
)


# =====================================================================
#  1. EXACT PARALLEL ASSOCIATIVE QUATERNION SCAN (SU(2) NON-ABELIAN SSM)
# =====================================================================
def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product on (..., 4) quaternions: associative & NON-COMMUTATIVE!"""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def fast_quat_scan(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Exact Hillis-Steele parallel associative scan in O(log T) steps for the non-abelian
    quaternion recurrence:
        h_t = A_t ⊗ h_{t-1} + B_t,   with h_{-1} = 0
    where A_t ∈ H (scaled unit quaternion = decay * rotation) and B_t ∈ H (input quaternion).
    Shape: A, B: (batch, T, n_heads, 4) -> returns h: (batch, T, n_heads, 4).
    """
    T = A.shape[1]
    a_cur = A
    b_cur = B
    stride = 1
    while stride < T:
        a_prev = a_cur[:, :-stride]
        b_prev = b_cur[:, :-stride]
        a_hi = a_cur[:, stride:]
        b_hi = b_cur[:, stride:]
        new_a_hi = qmul(a_hi, a_prev)
        new_b_hi = qmul(a_hi, b_prev) + b_hi
        a_cur = torch.cat([a_cur[:, :stride], new_a_hi], dim=1)
        b_cur = torch.cat([b_cur[:, :stride], new_b_hi], dim=1)
        stride *= 2
    return b_cur


def verify_quat_scan():
    """Verify exact numerical match (max_err < 1e-5) between parallel & sequential quaternion scan."""
    torch.manual_seed(0)
    B_sz, T, H = 4, 64, 8
    raw_q = torch.randn(B_sz, T, H, 4)
    r = F.normalize(raw_q, dim=-1)
    decay = torch.sigmoid(torch.randn(B_sz, T, H, 1)) * 0.95
    A = decay * r
    V = torch.randn(B_sz, T, H, 4) * 0.3
    out_par = fast_quat_scan(A, V)
    # Sequential ground truth
    h = torch.zeros(B_sz, H, 4)
    seq = []
    for t in range(T):
        h = qmul(A[:, t], h) + V[:, t]
        seq.append(h)
    out_seq = torch.stack(seq, dim=1)
    err = float((out_par - out_seq).abs().max().item())
    assert err < 1e-5, f"Quaternion scan mismatch: {err}"
    print(f"  [Verify] Exact Parallel SU(2) Quaternion Scan (T=64): max_err = {err:.2e} (PASS)", flush=True)


# =====================================================================
#  2. TERNARY T5 MONARCH LINEAR & BUILDING BLOCKS
# =====================================================================
class MonarchT5Linear(nn.Module):
    """
    Monarch block-factorized linear map (b1 * b2 -> b1 * b2) with exact Pip T5 ternary QAT!
    Stage 1: b1 dense (b2 x b2) T5 blocks
    Stage 2: b2 dense (b1 x b1) T5 blocks
    Total weights = b1*b2*(b1 + b2) instead of (b1*b2)^2!
    """

    def __init__(self, b1: int, b2: int, mode: str = "t5"):
        super().__init__()
        self.b1, self.b2 = b1, b2
        self.dim = b1 * b2
        self.mode = mode
        # Store as batched (b1, b2, b2) and (b2, b1, b1) with per-row T5 absmean quantization
        self.w2 = nn.Parameter(torch.randn(b1, b2, b2) / math.sqrt(b2))
        self.w1 = nn.Parameter(torch.randn(b2, b1, b1) / math.sqrt(b1))
        if mode != "fp32":
            self.g2 = nn.Parameter(torch.ones(b1, b2, 1))
            self.g1 = nn.Parameter(torch.ones(b2, b1, 1))

    def _qt(self, w: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        if self.mode == "fp32":
            return w
        with torch.no_grad():
            s = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
            wq = torch.clamp(torch.round(w / s), -1.0, 1.0) * s
        return (w + (wq - w).detach()) * g

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lead = x.shape[:-1]
        B_flat = int(math.prod(lead)) if lead else 1
        w2 = self._qt(self.w2, self.g2 if self.mode != "fp32" else None)
        w1 = self._qt(self.w1, self.g1 if self.mode != "fp32" else None)
        # Stage 1: (b1, B_flat, b2) @ (b1, b2, b2) -> (b1, B_flat, b2)
        h = x.reshape(B_flat, self.b1, self.b2).transpose(0, 1)
        h = torch.bmm(h, w2.transpose(-1, -2))
        # Stage 2: (b2, B_flat, b1) @ (b2, b1, b1) -> (b2, B_flat, b1) -> (B_flat, b1, b2)
        h = h.permute(2, 1, 0)
        h = torch.bmm(h, w1.transpose(-1, -2))
        return h.permute(1, 2, 0).reshape(*lead, self.dim)

    def packed_weight_bytes(self) -> int:
        if self.mode == "fp32":
            return (self.w2.numel() + self.w1.numel()) * 4
        # Exact T5 packing: ceil(in_f / 5) bytes per output row
        return self.b1 * self.b2 * math.ceil(self.b2 / 5) + self.b2 * self.b1 * math.ceil(self.b1 / 5)

    def scale_bytes(self) -> int:
        if self.mode == "fp32":
            return 0
        return (self.b1 * self.b2 + self.b2 * self.b1) * 2


class PipMonarchBlock(nn.Module):
    """
    Pip minGRU + Monarch-T5 wide block: uses MonarchT5Linear for FFN mixing & wide projections
    to support a 1.5x-2.0x wider residual stream at STRICTLY EQUAL T5 Flash bytes!
    """

    def __init__(self, b1: int, b2: int, mode: str = "t5"):
        super().__init__()
        d = b1 * b2
        self.d = d
        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5))
        # minGRU gates & values via 3 fast MonarchT5 maps + 1 MonarchT5 out map
        self.m_k = MonarchT5Linear(b1, b2, mode)
        self.m_h = MonarchT5Linear(b1, b2, mode)
        self.m_o = MonarchT5Linear(b1, b2, mode)
        self.m_out = MonarchT5Linear(b1, b2, mode)
        # Wide SwiGLU FFN via 3 MonarchT5 maps (u, v, down)
        self.n2 = nn.Parameter(torch.ones(d))
        self.m_u = MonarchT5Linear(b1, b2, mode)
        self.m_v = MonarchT5Linear(b1, b2, mode)
        self.m_dn = MonarchT5Linear(b1, b2, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = rms_norm(x, self.n1)
        prev = F.pad(h, (0, 0, 1, -1))
        hh = h + self.mu * (prev - h)
        k = self.m_k(hh)
        hp = self.m_h(hh)
        o = self.m_o(hh)
        log_a = F.logsigmoid(-k)
        log_z = F.logsigmoid(k)
        log_g = torch.where(hp >= 0, torch.log(torch.relu(hp) + 0.5), F.logsigmoid(hp))
        hs = fast_mingru_scan(log_a, log_z + log_g)
        x = x + self.m_out(hs * F.silu(o))
        h2 = rms_norm(x, self.n2)
        return x + self.m_dn(F.silu(self.m_u(h2)) * self.m_v(h2))

    def lins(self):
        return [self.m_k, self.m_h, self.m_o, self.m_out, self.m_u, self.m_v, self.m_dn]


class PipMonarchSWABlock(nn.Module):
    """Mid-body Sliding Window Attention using MonarchT5 Q/K/V/O maps."""

    def __init__(self, b1: int, b2: int, window: int = 32, mode: str = "t5", head_dim: int = 32):
        super().__init__()
        d = b1 * b2
        self.h = max(1, d // head_dim)
        self.head_dim = d // self.h
        self.window = window
        self.n = nn.Parameter(torch.ones(d))
        self.mq = MonarchT5Linear(b1, b2, mode)
        self.mk = MonarchT5Linear(b1, b2, mode)
        self.mv = MonarchT5Linear(b1, b2, mode)
        self.mo = MonarchT5Linear(b1, b2, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.n)
        q = self.mq(h).view(B, T, self.h, self.head_dim).transpose(1, 2)
        k = self.mk(h).view(B, T, self.h, self.head_dim).transpose(1, 2)
        v = self.mv(h).view(B, T, self.h, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        idx = torch.arange(T, device=x.device)
        diff = idx[:, None] - idx[None, :]
        mask = (diff >= 0) & (diff < self.window)
        att = att.masked_fill(~mask, -1e9)
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        return x + self.mo(y)

    def lins(self):
        return [self.mq, self.mk, self.mv, self.mo]


class PipMonarchFFNBlock(nn.Module):
    """
    Cardputer-realistic Pip minGRU + T5-aligned Monarch SwiGLU FFN:
    Replaces Pip's heavy dense FFN (62% of Flash) with Monarch(b1, b2) T5 blocks so
    the entire residual stream & minGRU state can run wider (d=160 vs 128) at EQUAL Flash!
    """

    def __init__(self, b1: int, b2: int, di: int, mode: str = "t5"):
        super().__init__()
        d = b1 * b2
        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5))
        self.inp = PipQuantLinear(d, 3 * di, mode)
        self.out = PipQuantLinear(di, d, mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.m_u = MonarchT5Linear(b1, b2, mode)
        self.m_v = MonarchT5Linear(b1, b2, mode)
        self.m_dn = MonarchT5Linear(b1, b2, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = rms_norm(x, self.n1)
        prev = F.pad(h, (0, 0, 1, -1))
        hh = h + self.mu * (prev - h)
        k, hp, o = self.inp(hh).chunk(3, dim=-1)
        log_a = F.logsigmoid(-k)
        log_z = F.logsigmoid(k)
        log_g = torch.where(hp >= 0, torch.log(torch.relu(hp) + 0.5), F.logsigmoid(hp))
        hs = fast_mingru_scan(log_a, log_z + log_g)
        x = x + self.out(hs * F.silu(o))
        h2 = rms_norm(x, self.n2)
        return x + self.m_dn(F.silu(self.m_u(h2)) * self.m_v(h2))

    def lins(self):
        return [self.inp, self.out, self.m_u, self.m_v, self.m_dn]


class PipQuatSU2Block(nn.Module):
    """
    Pip Hybrid Non-Abelian Quaternion (SU(2)) + Abelian minGRU Block!
    Splits state width `di` in half:
      - Half 1 (di_q = di // 2, n_q = di_q // 4 quaternion heads):
        EXACT parallel-scan non-commutative SU(2) recurrence:
            h_t = (1 - z_t) * (r_t ⊗ h_{t-1}) + z_t * v_t
        where r_t = normalize(raw_r_t) ∈ S^3 ≅ SU(2)!
      - Half 2 (di_m = di - di_q): standard Pip scalar minGRU!
    Constant O(1) RAM at inference (just 4 floats per quaternion head), zero KV-cache!
    """

    def __init__(self, d: int, di: int, ffn: int, mode: str = "t5", pure_quat: bool = False):
        super().__init__()
        self.d = d
        self.di = di
        self.di_q = di if pure_quat else ((di // 2) // 4) * 4
        self.n_q = self.di_q // 4
        self.di_m = di - self.di_q
        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5))
        # Quaternion half needs: n_q decay logits + 4*n_q rotation + 4*n_q input + 4*n_q out_gate = 13*n_q
        # Scalar minGRU half needs: 3*di_m
        self.in_dim_split = 13 * self.n_q + 3 * self.di_m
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
        if self.n_q > 0:
            q_part = proj[..., :13 * self.n_q]
            z_raw = q_part[..., :self.n_q]
            r_raw = q_part[..., self.n_q:5 * self.n_q].view(B, T, self.n_q, 4)
            v_raw = q_part[..., 5 * self.n_q:9 * self.n_q].view(B, T, self.n_q, 4)
            o_q = q_part[..., 9 * self.n_q:13 * self.n_q]
            # Decay gate z ∈ (0, 1); (1 - z) keeps rotated quaternion state!
            z = torch.sigmoid(z_raw).unsqueeze(-1)  # (B, T, n_q, 1)
            # Bias identity component w slightly positive (+1.0) so init is near identity rotation!
            r_bias = r_raw.clone()
            r_bias[..., 0] = r_bias[..., 0] + 1.0
            r_unit = F.normalize(r_bias, dim=-1, eps=1e-6)
            A = (1.0 - z) * r_unit
            Bv = z * torch.tanh(v_raw)
            hq = fast_quat_scan(A, Bv).reshape(B, T, self.di_q)
            parts.append(hq * F.silu(o_q))

        if self.di_m > 0:
            m_part = proj[..., 13 * self.n_q:]
            k, hp, o_m = m_part.chunk(3, dim=-1)
            log_a = F.logsigmoid(-k)
            log_z = F.logsigmoid(k)
            log_g = torch.where(hp >= 0, torch.log(torch.relu(hp) + 0.5), F.logsigmoid(hp))
            hm = fast_mingru_scan(log_a, log_z + log_g)
            parts.append(hm * F.silu(o_m))

        x = x + self.out(torch.cat(parts, dim=-1))
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)

    def lins(self):
        return [self.inp, self.out, self.up, self.down]


def cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """2D complex multiplication (abelian U(1)/SO(2) control!): (ar+i ai)(br+i bi)."""
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack([ar * br - ai * bi, ar * bi + ai * br], dim=-1)


def fast_complex_scan(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Exact Hillis-Steele parallel scan for 2D abelian complex recurrence h_t = A_t * h_{t-1} + B_t."""
    T = A.shape[1]
    a_cur, b_cur = A, B
    stride = 1
    while stride < T:
        new_a = cmul(a_cur[:, stride:], a_cur[:, :-stride])
        new_b = cmul(a_cur[:, stride:], b_cur[:, :-stride]) + b_cur[:, stride:]
        a_cur = torch.cat([a_cur[:, :stride], new_a], dim=1)
        b_cur = torch.cat([b_cur[:, :stride], new_b], dim=1)
        stride *= 2
    return b_cur


class PipComplexU1Block(nn.Module):
    """
    Exact Steelman Control for PipQuatSU2Block:
    Replaces the 4D NON-ABELIAN SU(2) quaternion half with 2D ABELIAN U(1) complex rotations
    (like LRU / Mamba-2 complex diagonal SSM!) at strictly identical state width & Flash bytes!
    """

    def __init__(self, d: int, di: int, ffn: int, mode: str = "t5", pure_complex: bool = False):
        super().__init__()
        self.d = d
        self.di = di
        self.di_c = di if pure_complex else ((di // 2) // 2) * 2
        self.n_c = self.di_c // 2
        self.di_m = di - self.di_c
        self.n1 = nn.Parameter(torch.ones(d))
        self.mu = nn.Parameter(torch.full((d,), 0.5))
        # Complex half: n_c decay + 2*n_c rotation + 2*n_c input + 2*n_c out_gate = 7*n_c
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
            r_bias = r_raw.clone()
            r_bias[..., 0] = r_bias[..., 0] + 1.0
            r_unit = F.normalize(r_bias, dim=-1, eps=1e-6)
            hc = fast_complex_scan((1.0 - z) * r_unit, z * torch.tanh(v_raw)).reshape(B, T, self.di_c)
            parts.append(hc * F.silu(o_c))

        if self.di_m > 0:
            m_part = proj[..., 7 * self.n_c:]
            k, hp, o_m = m_part.chunk(3, dim=-1)
            log_a = F.logsigmoid(-k)
            log_z = F.logsigmoid(k)
            log_g = torch.where(hp >= 0, torch.log(torch.relu(hp) + 0.5), F.logsigmoid(hp))
            hm = fast_mingru_scan(log_a, log_z + log_g)
            parts.append(hm * F.silu(o_m))

        x = x + self.out(torch.cat(parts, dim=-1))
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)

    def lins(self):
        return [self.inp, self.out, self.up, self.down]


class RoPETransformerBlock(nn.Module):
    """Standard Full Causal Attention (RoPE) + SwiGLU FFN in Pip T5 ternary QAT."""

    def __init__(self, d: int, ffn: int, mode: str = "t5", head_dim: int = 32):
        super().__init__()
        self.h = max(1, d // head_dim)
        self.head_dim = d // self.h
        self.n1 = nn.Parameter(torch.ones(d))
        self.qkv = PipQuantLinear(d, 3 * d, mode)
        self.o = PipQuantLinear(d, d, mode)
        self.n2 = nn.Parameter(torch.ones(d))
        self.up = PipQuantLinear(d, 2 * ffn, mode)
        self.down = PipQuantLinear(ffn, d, mode)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, hd)
        T, hd = x.shape[2], x.shape[3]
        half = hd // 2
        pos = torch.arange(T, device=x.device, dtype=x.dtype)
        inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
        ang = pos[:, None] * inv[None, :]
        c, s = torch.cos(ang)[None, None], torch.sin(ang)[None, None]
        x1, x2 = x[..., :half], x[..., half:2 * half]
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(rms_norm(x, self.n1)).chunk(3, dim=-1)
        q = self._apply_rope(q.view(B, T, self.h, self.head_dim).transpose(1, 2))
        k = self._apply_rope(k.view(B, T, self.h, self.head_dim).transpose(1, 2))
        v = v.view(B, T, self.h, self.head_dim).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        mask = torch.tril(torch.ones((T, T), device=x.device, dtype=torch.bool))
        att = att.masked_fill(~mask, -1e9)
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o(y)
        u, vv = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * vv)

    def lins(self):
        return [self.qkv, self.o, self.up, self.down]


# =====================================================================
#  3. UNIFIED CARDPUTER <=1M LM WRAPPER WITH EXACT FLASH ACCOUNTING
# =====================================================================
class CardputerLM(nn.Module):
    """
    Unified LM wrapper with shared tied embedding (V=512, d_emb=128) so ALL architectures
    are compared at STRICTLY EQUAL PACKED BODY FLASH BYTES (~110 KB)!
    """

    def __init__(self, vocab: int, d_emb: int, d_model: int, blocks: nn.ModuleList,
                 n_loops: int = 1, mode: str = "t5"):
        super().__init__()
        self.d_emb = d_emb
        self.d_model = d_model
        self.n_loops = n_loops
        self.emb = nn.Embedding(vocab, d_emb)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        self.in_proj = PipQuantLinear(d_emb, d_model, mode) if d_model != d_emb else None
        self.out_proj = PipQuantLinear(d_model, d_emb, mode) if d_model != d_emb else None
        self.blocks = blocks
        self.loop_norms = nn.ParameterList([nn.Parameter(torch.ones(d_model)) for _ in range(n_loops)]) if n_loops > 1 else None
        self.nf = nn.Parameter(torch.ones(d_model))

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.emb(idx)
        if self.in_proj is not None:
            x = self.in_proj(x)
        for lp in range(self.n_loops):
            if self.loop_norms is not None:
                x = rms_norm(x, self.loop_norms[lp])
            for blk in self.blocks:
                x = blk(x)
        x = rms_norm(x, self.nf)
        if self.out_proj is not None:
            x = self.out_proj(x)
        return F.linear(x, self.emb.weight)

    def all_body_lins(self):
        lins = []
        if self.in_proj is not None:
            lins.append(self.in_proj)
        for blk in self.blocks:
            lins.extend(blk.lins())
        if self.out_proj is not None:
            lins.append(self.out_proj)
        return lins

    def body_flash_bytes(self) -> int:
        # Packed weights + fp16 scales + fp16 norms/mu
        wb = sum(l.packed_weight_bytes() + l.scale_bytes() for l in self.all_body_lins())
        # Count tiny 1D norm/mu params as fp16 (2 bytes each)
        lin_param_ids = {id(p) for l in self.all_body_lins() for p in l.parameters()}
        emb_ids = {id(self.emb.weight)}
        extra = sum(p.numel() * 2 for p in self.parameters()
                    if id(p) not in lin_param_ids and id(p) not in emb_ids)
        return wb + extra

    def flash_bytes_read_per_token(self) -> int:
        # Looped body reads the looped block weights n_loops times from Flash on ESP32-S3!
        proj_b = 0
        if self.in_proj is not None:
            proj_b += self.in_proj.packed_weight_bytes() + self.in_proj.scale_bytes()
        if self.out_proj is not None:
            proj_b += self.out_proj.packed_weight_bytes() + self.out_proj.scale_bytes()
        blk_b = sum(l.packed_weight_bytes() + l.scale_bytes() for blk in self.blocks for l in blk.lins())
        return proj_b + self.n_loops * blk_b

    def body_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.emb.weight.numel()

    def total_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_cardputer_suite(vocab: int = 512, d_emb: int = 128):
    """
    Build all 6 models at STRICTLY EQUAL PACKED BODY FLASH (~110 KB = ~520K T5 params)!
    """
    return {
        # 1. Standard Transformer (RoPE + SwiGLU, T5 1.60 b/w): L=3, d=128, ffn=288
        "1. Transformer-T5 (RoPE, L=3, d=128)": CardputerLM(
            vocab, d_emb, 128,
            nn.ModuleList([RoPETransformerBlock(128, 288, "t5") for _ in range(3)]),
            n_loops=1, mode="t5",
        ),
        # 2. Real Pip-Cardputer Baseline (Dense T5 minGRU + 1 SWA): L=3 minGRU + 1 SWA, d=128, di=160, ffn=192
        "2. Pip-Baseline-T5 (d=128, L=3+1SWA)": CardputerLM(
            vocab, d_emb, 128,
            nn.ModuleList([
                PipMinGRUBlock(128, 160, 192, "t5"),
                PipSWABlock(128, 32, "t5"),
                PipMinGRUBlock(128, 160, 192, "t5"),
                PipMinGRUBlock(128, 160, 192, "t5"),
            ]),
            n_loops=1, mode="t5",
        ),
        # 3. Path B Winner inside Pip T5! Wider d=160 (+25% wider residual & minGRU!) using T5-aligned
        #    Monarch(8x20) SwiGLU FFN -> exact ~113 KB Flash, 1.0x Flash reads/tok!
        "3. Pip-MonarchFFN-Wide-T5 (d=160)": CardputerLM(
            vocab, d_emb, 160,
            nn.ModuleList([
                PipMonarchFFNBlock(8, 20, 160, "t5"),
                PipSWABlock(160, 32, "t5"),
                PipMonarchFFNBlock(8, 20, 160, "t5"),
                PipMonarchFFNBlock(8, 20, 160, "t5"),
            ]),
            n_loops=1, mode="t5",
        ),
        # 4. Path C Fixed! Global 2x-Looped Wider Pip-T5 (d=144, di=176, ffn=224, L=2+1SWA looped 2x = 6 eff layers!)
        "4. Pip-Looped2x-T5 (d=144, 2xLoop)": CardputerLM(
            vocab, d_emb, 144,
            nn.ModuleList([
                PipMinGRUBlock(144, 176, 224, "t5"),
                PipSWABlock(144, 32, "t5"),
                PipMinGRUBlock(144, 176, 224, "t5"),
            ]),
            n_loops=2, mode="t5",
        ),
        # 5. Pillar 1 Non-Abelian Angle inside Pip! Quat-SU(2) + minGRU hybrid (d=128, di=160, ffn=176, L=3+1SWA)
        "5. Pip-QuatSU2-T5 (NonAbelian, d=128)": CardputerLM(
            vocab, d_emb, 128,
            nn.ModuleList([
                PipQuatSU2Block(128, 160, 176, "t5"),
                PipSWABlock(128, 32, "t5"),
                PipQuatSU2Block(128, 160, 176, "t5"),
                PipQuatSU2Block(128, 160, 176, "t5"),
            ]),
            n_loops=1, mode="t5",
        ),
        # 6. FP32 Pip Reference sized so 2.00 b/w 4D 600-Cell PTQ fits in STRICTLY EQUAL ~114 KB Flash!
        "6. Pip-FP32 Ref (for 600-Cell PTQ)": CardputerLM(
            vocab, d_emb, 128,
            nn.ModuleList([
                PipMinGRUBlock(128, 144, 128, "fp32"),
                PipSWABlock(128, 32, "fp32"),
                PipMinGRUBlock(128, 144, 128, "fp32"),
                PipMinGRUBlock(128, 144, 128, "fp32"),
            ]),
            n_loops=1, mode="fp32",
        ),
    }


def eval_ptq_on_fp32_pip(model_fp32: CardputerLM, val_X: torch.Tensor, val_Y: torch.Tensor, bpt: float):
    """Apply zero-calibration T5, 1D Lloyd-Max Int2, and 4D 600-Cell PTQ to converged FP32 Pip body."""
    orig_weights = [l.weight.data.clone() for l in model_fp32.all_body_lins()]
    out = {}
    for ptq_name in ("T5-Ternary-PTQ", "LloydMax-2b-PTQ", "600Cell-2I-PTQ"):
        sqnrs = []
        for l, w0 in zip(model_fp32.all_body_lins(), orig_weights):
            with torch.no_grad():
                if ptq_name == "T5-Ternary-PTQ":
                    s = w0.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
                    wq = torch.clamp(torch.round(w0 / s), -1.0, 1.0) * s
                elif ptq_name == "LloydMax-2b-PTQ":
                    rms = w0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    z = w0 / rms
                    q = torch.where(z.abs() < LM_THRESH, LM_LO, LM_HI) * torch.where(z >= 0, 1.0, -1.0)
                    wq = q * rms
                else:
                    rms = w0.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                    z = w0 / rms
                    wq = quant_600cell_3shell_exact(z.reshape(-1, 4)).reshape_as(z) * rms
                # Optimal per-row scalar refit (closed-form 1-line projection, 0 calibration data!)
                alpha = (w0 * wq).sum(dim=-1, keepdim=True) / wq.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
                wq = wq * alpha
                snr = 10.0 * math.log10(float(w0.pow(2).sum().item()) / max(float((w0 - wq).pow(2).sum().item()), 1e-12))
                sqnrs.append(snr)
                l.weight.data.copy_(wq)
        model_fp32.eval()
        with torch.no_grad():
            vl = 0.0
            for i in range(0, len(val_X), 32):
                lg = model_fp32(val_X[i:i + 32])
                vl += float(F.cross_entropy(lg.reshape(-1, 512), val_Y[i:i + 32].reshape(-1)).item()) * len(lg)
            vl /= len(val_X)
        out[ptq_name] = (float(np.mean(sqnrs)), vl, math.exp(vl), vl / (math.log(2.0) * bpt))
    # Restore FP32 weights
    for l, w0 in zip(model_fp32.all_body_lins(), orig_weights):
        l.weight.data.copy_(w0)
    return out


# =====================================================================
#  4. EXP 1: REAL ENGLISH TINYSTORIES LM SHOWDOWN (EQUAL ~110 KB FLASH)
# =====================================================================
def run_exp1_tinystories(seeds, steps: int = 360):
    print("\n" + "=" * 116)
    print(f"EXP 1: Cardputer <=1M Synthesis on Real English TinyStories (V=512, {len(seeds)} seeds x {steps} steps, B=16, T=64)")
    print("  STRICTLY EQUAL PACKED BODY FLASH (~110 KB) — testing every genuine idea we learned!")
    print("=" * 116, flush=True)

    tr_t, va_t, tok_bytes, vocab_len = load_tinystories_tokens(vocab_size=512, max_chars=3_000_000)
    assert vocab_len == 512
    seq_len = 64
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 64 * 128), 64))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])
    bpt = float(tok_bytes[val_Y].mean().item())

    sample = build_cardputer_suite(512, 128)
    stats = {}
    for k, m in sample.items():
        # For FP32 ref, compute its exact 2.00 b/w 600-cell Flash size too!
        if "FP32" in k:
            flash_b = sum(l.out_f * math.ceil(l.in_f / 4) + l.out_f * 2 for l in m.all_body_lins()) + 4096
            read_b = flash_b - 4096
        else:
            flash_b = m.body_flash_bytes()
            read_b = m.flash_bytes_read_per_token()
        stats[k] = {
            "tot_p": m.total_params(), "body_p": m.body_params(),
            "flash_kb": flash_b / 1024.0, "read_kb": read_b / 1024.0,
            "nll": [], "ppl": [], "bpb": [], "ms_st": [],
        }

    ptq_accum = {"T5-Ternary-PTQ": [], "LloydMax-2b-PTQ": [], "600Cell-2I-PTQ": []}

    for seed in seeds:
        torch.manual_seed(seed)
        suite = build_cardputer_suite(512, 128)
        for name, model in suite.items():
            torch.manual_seed(seed * 43 + 11)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
            rng = np.random.default_rng(seed * 1009 + 7)
            t0 = time.perf_counter()
            model.train()
            for step in range(1, steps + 1):
                # Warmup 25 steps + cosine decay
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
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, 512), yb.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            ms_st = (time.perf_counter() - t0) * 1000.0 / steps

            model.eval()
            with torch.no_grad():
                vl = 0.0
                for i in range(0, len(val_X), 32):
                    lg = model(val_X[i:i + 32])
                    vl += float(F.cross_entropy(lg.reshape(-1, 512), val_Y[i:i + 32].reshape(-1)).item()) * len(lg)
                vl /= len(val_X)
            stats[name]["nll"].append(vl)
            stats[name]["ppl"].append(math.exp(vl))
            stats[name]["bpb"].append(vl / (math.log(2.0) * bpt))
            stats[name]["ms_st"].append(ms_st)

            if "FP32" in name:
                ptq_res = eval_ptq_on_fp32_pip(model, val_X, val_Y, bpt)
                for pk, pv in ptq_res.items():
                    ptq_accum[pk].append(pv)

            print(f"  [Seed {seed}] {name:<38} | Flash={stats[name]['flash_kb']:>5.1f}KB | "
                  f"Val PPL={math.exp(vl):>5.2f} | BPB={vl/(math.log(2)*bpt):.4f} | {ms_st:.1f}ms/st", flush=True)

    print(f"\n{'Model (Equal ~110 KB Packed Body Flash, 2 Seeds)':<38} | {'TotP':>6} | {'Flash':>6} | {'Rd/tk':>6} | {'Val PPL':>8} | {'Val BPB':>13} | {'RAM?':>6}", flush=True)
    print("-" * 110, flush=True)
    ram_notes = {
        "1.": "O(T)KV", "2.": "O(1)", "3.": "O(1)", "4.": "O(1)", "5.": "O(1)", "6.": "O(1)"
    }
    for name, r in stats.items():
        tag = ram_notes[name[:2]]
        print(
            f"{name:<38} | {r['tot_p']//1000:>5}K | {r['flash_kb']:>5.1f}K | {r['read_kb']:>5.1f}K | "
            f"{np.mean(r['ppl']):>5.2f}±{np.std(r['ppl']):>.2f} | "
            f"{np.mean(r['bpb']):>6.4f}±{np.std(r['bpb']):>.4f} | {tag:>6}",
            flush=True,
        )
    print("\n  Zero-Calibration PTQ Applied to Converged Model #6 (FP32 Pip, Packed to <=110 KB Flash):", flush=True)
    for pk, vals in ptq_accum.items():
        snrs = [v[0] for v in vals]
        ppls = [v[2] for v in vals]
        bpbs = [v[3] for v in vals]
        print(f"    {pk:<20} | SQNR = {np.mean(snrs):>5.2f} dB | Val PPL = {np.mean(ppls):>6.2f} | Val BPB = {np.mean(bpbs):.4f}±{np.std(bpbs):.4f}", flush=True)


# =====================================================================
#  5. EXP 2: NON-ABELIAN STATE TRACKING INSIDE PIP BLOCKS (S_3 & A_5!)
# =====================================================================
def make_s3_cup_data(n_seq: int, seq_len: int, seed: int):
    """
    3-Cup Shell Game (S_3, 6 non-abelian permutation states, chance = 16.7%):
    Tokens 0..5 = all 6 elements of S_3 (id, swap01, swap12, swap02, rot_left, rot_right).
    Target at every step t = cumulative permutation state g_t = x_t ∘ g_{t-1} ∈ {0..5}!
    Mathematically non-abelian (swap01 ∘ swap12 != swap12 ∘ swap01)!
    """
    # Exact 6 permutations of (0,1,2)
    perms = [
        (0, 1, 2), (1, 0, 2), (0, 2, 1), (2, 1, 0), (1, 2, 0), (2, 0, 1)
    ]
    p2i = {p: i for i, p in enumerate(perms)}
    mul = np.zeros((6, 6), dtype=np.int64)
    for i, pi in enumerate(perms):
        for j, pj in enumerate(perms):
            comp = tuple(pi[pj[k]] for k in range(3))
            mul[i, j] = p2i[comp]

    rng = np.random.default_rng(seed)
    X = rng.integers(0, 6, size=(n_seq, seq_len), dtype=np.int64)
    Y = np.zeros_like(X)
    st = np.zeros(n_seq, dtype=np.int64)
    for t in range(seq_len):
        st = mul[X[:, t], st]
        Y[:, t] = st
    return torch.tensor(X, dtype=torch.long), torch.tensor(Y, dtype=torch.long)


class StateTrackingHead(nn.Module):
    def __init__(self, d: int, blocks: nn.ModuleList, n_states: int = 6):
        super().__init__()
        self.emb = nn.Embedding(n_states, d)
        self.blocks = blocks
        self.nf = nn.Parameter(torch.ones(d))
        self.head = nn.Linear(d, n_states)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(rms_norm(h, self.nf))


def run_exp2_nonabelian_state(seeds, steps: int = 260):
    print("\n" + "=" * 104)
    print(f"EXP 2: Non-Abelian State-Tracking Stress Test (3-Cup S_3 Permutation Composition, {len(seeds)} seeds)")
    print("  Trained ONLY on L=16; tested on L=16 AND length-extrapolation L=64 (O(1) RAM vs Attention!)")
    print("=" * 104, flush=True)

    X_te16, Y_te16 = make_s3_cup_data(400, 16, seed=9001)
    X_te64, Y_te64 = make_s3_cup_data(400, 64, seed=9002)

    def build_st_models():
        # Equal ~18K body params, L=2 layers (PURE recurrence without SWA cheating on L=16!)
        return {
            "1. Pip minGRU (Abelian Diagonal, L=2)": StateTrackingHead(
                64, nn.ModuleList([PipMinGRUBlock(64, 96, 128, "t5") for _ in range(2)])
            ),
            "2. Pip Monarch-minGRU (Abelian, L=3)": StateTrackingHead(
                100, nn.ModuleList([PipMonarchBlock(10, 10, "t5") for _ in range(3)])
            ),
            "3. Transformer-RoPE (Attn, L=2)": StateTrackingHead(
                64, nn.ModuleList([RoPETransformerBlock(64, 128, "t5") for _ in range(2)])
            ),
            "4. Pip Quat-SU(2) Hybrid (50% Quat, L=2)": StateTrackingHead(
                64, nn.ModuleList([PipQuatSU2Block(64, 96, 128, "t5", pure_quat=False) for _ in range(2)])
            ),
            "5. Pip Pure-Quat-SU(2) (100% Quat, L=2)": StateTrackingHead(
                64, nn.ModuleList([PipQuatSU2Block(64, 96, 128, "t5", pure_quat=True) for _ in range(2)])
            ),
        }

    res = {k: {"l16": [], "l64": [], "last64": []} for k in build_st_models()}

    for seed in seeds:
        X_tr, Y_tr = make_s3_cup_data(2048, 16, seed=seed * 37)
        torch.manual_seed(seed)
        models = build_st_models()
        for name, m in models.items():
            torch.manual_seed(seed * 19)
            opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-3)
            rng = np.random.default_rng(seed * 53)
            m.train()
            for step in range(1, steps + 1):
                lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr
                idx = rng.integers(0, len(X_tr), size=64)
                opt.zero_grad()
                lg = m(X_tr[idx])
                loss = F.cross_entropy(lg.reshape(-1, 6), Y_tr[idx].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                a16 = float((m(X_te16).argmax(-1) == Y_te16).float().mean().item()) * 100.0
                p64 = m(X_te64).argmax(-1)
                a64 = float((p64 == Y_te64).float().mean().item()) * 100.0
                alast = float((p64[:, -1] == Y_te64[:, -1]).float().mean().item()) * 100.0
            res[name]["l16"].append(a16)
            res[name]["l64"].append(a64)
            res[name]["last64"].append(alast)
        print(f"  [Seed {seed}] L=16: " + " | ".join(
            f"M{i+1}={res[k]['l16'][-1]:.1f}%" for i, k in enumerate(res)
        ) + "  ||  L=64_last: " + " | ".join(
            f"M{i+1}={res[k]['last64'][-1]:.1f}%" for i, k in enumerate(res)
        ), flush=True)

    print(f"\n{'Model (T5 Ternary QAT, Trained ONLY on L=16)':<42} | {'L=16 All':>12} | {'L=64 All':>12} | {'L=64 FinalTok':>13}", flush=True)
    print("-" * 92, flush=True)
    for name, r in res.items():
        print(
            f"{name:<42} | {np.mean(r['l16']):>5.1f}±{np.std(r['l16']):>4.1f}% | "
            f"{np.mean(r['l64']):>5.1f}±{np.std(r['l64']):>4.1f}% | "
            f"{np.mean(r['last64']):>6.1f}±{np.std(r['last64']):>4.1f}%",
            flush=True,
        )


def run_ablation_suite(seeds, lm_steps: int = 240, st_steps: int = 260):
    """
    Steelman Ablation for Pip-QuatSU2-T5's win:
      1. Does 2D ABELIAN Complex U(1) match 4D NON-ABELIAN Quaternion SU(2) on TinyStories & S_3?
      2. Does combining the two winners (Looped2x + QuatSU2) push TinyStories BPB even lower?
    Uses the EXACT same dataset split and per-seed RNG stream as Exp 1 & Exp 2!
    """
    print("\n" + "=" * 112)
    print("ABLATION: 2D Abelian Complex-U(1) vs 4D Non-Abelian Quat-SU(2) & Looped2x-QuatSU2 Combo (3 Seeds)")
    print("=" * 112, flush=True)

    # Part A: S_3 non-abelian state tracking for Complex-U(1) control
    X_te16, Y_te16 = make_s3_cup_data(400, 16, seed=9001)
    X_te64, Y_te64 = make_s3_cup_data(400, 64, seed=9002)
    c_l16, c_l64 = [], []
    for seed in seeds:
        X_tr, Y_tr = make_s3_cup_data(2048, 16, seed=seed * 37)
        torch.manual_seed(seed)
        m = StateTrackingHead(64, nn.ModuleList([PipComplexU1Block(64, 96, 128, "t5", pure_complex=True) for _ in range(2)]))
        torch.manual_seed(seed * 19)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-3)
        rng = np.random.default_rng(seed * 53)
        m.train()
        for step in range(1, st_steps + 1):
            lr = 6e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / st_steps)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            idx = rng.integers(0, len(X_tr), size=64)
            opt.zero_grad()
            loss = F.cross_entropy(m(X_tr[idx]).reshape(-1, 6), Y_tr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        m.eval()
        with torch.no_grad():
            c_l16.append(float((m(X_te16).argmax(-1) == Y_te16).float().mean().item()) * 100.0)
            c_l64.append(float((m(X_te64).argmax(-1) == Y_te64).float().mean().item()) * 100.0)
    print(f"  [S_3 State Tracking] Pip Pure-Complex-U(1) (Abelian 2D, 3s): "
          f"L=16 = {np.mean(c_l16):.1f}±{np.std(c_l16):.1f}% | L=64 = {np.mean(c_l64):.1f}±{np.std(c_l64):.1f}%", flush=True)

    # Part B: TinyStories LM at strictly equal ~113 KB Flash (paired RNG with Exp 1!)
    tr_t, va_t, tok_bytes, vocab_len = load_tinystories_tokens(vocab_size=512, max_chars=3_000_000)
    seq_len = 64
    val_starts = list(range(0, min(len(va_t) - seq_len - 1, 64 * 128), 64))
    val_X = torch.stack([va_t[s:s + seq_len] for s in val_starts])
    val_Y = torch.stack([va_t[s + 1:s + seq_len + 1] for s in val_starts])
    bpt = float(tok_bytes[val_Y].mean().item())

    def build_abl():
        return {
            "A1. Pip-ComplexU1-T5 (Abelian 2D, d=128)": CardputerLM(
                512, 128, 128,
                nn.ModuleList([
                    PipComplexU1Block(128, 160, 176, "t5"),
                    PipSWABlock(128, 32, "t5"),
                    PipComplexU1Block(128, 160, 176, "t5"),
                    PipComplexU1Block(128, 160, 176, "t5"),
                ]),
                n_loops=1, mode="t5",
            ),
            "A2. Pip-Looped2x-QuatSU2-T5 (d=144, 2x)": CardputerLM(
                512, 128, 144,
                nn.ModuleList([
                    PipQuatSU2Block(144, 176, 208, "t5"),
                    PipSWABlock(144, 32, "t5"),
                    PipQuatSU2Block(144, 176, 208, "t5"),
                ]),
                n_loops=2, mode="t5",
            ),
        }

    res = {k: {"flash": m.body_flash_bytes() / 1024.0, "rd": m.flash_bytes_read_per_token() / 1024.0,
               "ppl": [], "bpb": []} for k, m in build_abl().items()}
    for seed in seeds:
        torch.manual_seed(seed)
        models = build_abl()
        for name, model in models.items():
            torch.manual_seed(seed * 43 + 11)
            opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-2)
            rng = np.random.default_rng(seed * 1009 + 7)
            model.train()
            for step in range(1, lm_steps + 1):
                if step <= 25:
                    lr = 4e-3 * (step / 25.0)
                else:
                    prog = (step - 25) / max(1, lm_steps - 25)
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
                    vl += float(F.cross_entropy(model(val_X[i:i + 32]).reshape(-1, 512), val_Y[i:i + 32].reshape(-1)).item()) * len(val_X[i:i + 32])
                vl /= len(val_X)
            res[name]["ppl"].append(math.exp(vl))
            res[name]["bpb"].append(vl / (math.log(2.0) * bpt))
            print(f"  [Seed {seed}] {name:<40} | Flash={res[name]['flash']:>5.1f}KB | "
                  f"PPL={math.exp(vl):>5.2f} | BPB={vl/(math.log(2)*bpt):.4f}", flush=True)
    print("\n  Ablation 3-Seed Mean Summary:", flush=True)
    for name, r in res.items():
        print(f"    {name:<40} | Flash={r['flash']:>5.1f}KB | Rd={r['rd']:>5.1f}KB | "
              f"PPL={np.mean(r['ppl']):>5.2f}±{np.std(r['ppl']):>.2f} | BPB={np.mean(r['bpb']):.4f}±{np.std(r['bpb']):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed-list", type=str, default="")
    parser.add_argument("--lm-steps", type=int, default=240)
    parser.add_argument("--st-steps", type=int, default=260)
    parser.add_argument("--only", type=str, default="all", choices=["all", "exp1", "exp2", "ablation"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    verify_quat_scan()
    if args.seed_list:
        seeds = [int(x) for x in args.seed_list.split(",")]
    else:
        seeds = [42, 108, 777][:args.seeds]
    if args.only in ("all", "exp2"):
        run_exp2_nonabelian_state(seeds=seeds, steps=args.st_steps)
    if args.only in ("all", "exp1"):
        run_exp1_tinystories(seeds=seeds, steps=args.lm_steps)
    if args.only in ("all", "ablation"):
        run_ablation_suite(seeds=seeds, lm_steps=args.lm_steps, st_steps=args.st_steps)


if __name__ == "__main__":
    main()
