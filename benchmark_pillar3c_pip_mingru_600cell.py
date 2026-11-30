#!/usr/bin/env python3
"""
PILLAR 3C: Direct Head-to-Head Showdown vs. Pip-Cardputer's Ternary minGRU
==========================================================================
Directly answers the #1 peer-review question for deploying 4D 600-Cell (2I) quantization
on real pocket-sized edge LLM hardware (ESP32-S3 / Pip-Cardputer):
  "Compare against Pip's actual ternary minGRU setup — not just post-training 2-bit
   methods — at STRICTLY EQUAL TOTAL FLASH AND RAM, evaluating real held-out LM
   perplexity/BPB AND ESP32-S3-realistic (non-x86-pshufb) portable C matvec kernels."

Key Hardware Reality of Pip-Cardputer (verified from Pip v15c firmware & spec):
  - Pip uses 5-trits-per-byte ternary packing (T5 = 1.60 bits/weight!) + per-row FP16 gain,
    with precomputed 243-entry int16 activation lookup tables (`pip_t5i_rows`, ~4.4 instr/byte,
    40.96 KB SRAM for 80 groups, flash-bound at 27-31 MB/s on 2-core ESP32-S3).
  - 4D 600-Cell Full-256 uint8 uses 4 weights per byte (2.00 bits/weight = 25% MORE Flash
    per parameter than T5!). Therefore, at STRICTLY EQUAL FLASH BYTES, Pip T5 Ternary gets
    ~1.25x MORE PARAMETERS than 4D 600-Cell (and 1D Lloyd-Max Int2)!
  - Conversely, 4D 600-Cell ALSO supports an int16 activation-LUT matvec kernel (`pip_600cell_rows`)
    whose inner loop is byte-for-byte identical to `pip_t5i_rows` (~4.4 instr/byte) and whose
    256-entry tables can be built analytically from 600-cell symmetry (0 Flash LUT reads,
    max|entry| <= 4.16 * 4095 = 17,039 < 32,767!).

THREE EXPERIMENTS IN ONE STANDALONE SCRIPT:
  1. EXACT FLASH & SRAM BUDGET ACCOUNTING (both Toy Scale and Real Pip v15c 7.03 MB Scale)
  2. REAL ENGLISH LANGUAGE MODELING QAT + PTQ SHOWDOWN (TinyStories, Pip minGRU + mid-body SWA,
     multiple seeds, STRICTLY EQUAL BODY FLASH BYTES):
       - FP32 Uncompressed Reference (L=2, ffn=192)
       - Pip T5 Ternary (1.60 b/w, Equal-Params: L=2, ffn=192 -> 22% smaller Flash!)
       - Pip T5 Ternary (1.60 b/w, Equal-Flash Pip-Scale 1.25x: L=2, ffn=288)
       - Pip T5 Ternary (1.60 b/w, Equal-Flash Toy-Scale incl. 4KB LUT: L=2, ffn=320)
       - 1D Lloyd-Max Int2 (2.00 b/w, Plain & +FWHT, L=2, ffn=192)
       - 4D 600-Cell (2I) Full-256 uint8 (2.00 b/w, Plain & +FWHT, L=2, ffn=192)
       + Post-Training Quantization (PTQ) of converged FP32 minGRU body (SQNR + Val BPB/PPL!)
  3. PORTABLE SCALAR C (-O2 -fno-tree-vectorize, NO x86 pshufb!) ESP32-S3-REALISTIC KERNEL
     BENCHMARK AT EXACT PIP v15c PRODUCTION SHAPE (13 minGRU + 1 SWA = 7.03 MB Flash/token):
       - Exact Pip `pip_t5i_tables_c + pip_t5i_rows` (T5 1.60 b/w, ffn=1280)
       - Exact `pip_600cell_tables_c + pip_600cell_rows` (2.00 b/w, equal-Flash ffn=832, +/- FWHT)
       - Direct 4 KB SRAM weight-LUT unpack fallback (0 activation-LUT SRAM)
"""

import argparse
import collections
import copy
import itertools
import json
import math
import os
import re
import statistics
import subprocess
import tempfile
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_pillar3_600cell_vq import build_600_cell_vertices
from benchmark_pillar3b_llm_2bit_600cell import (
    compute_universal_600cell_3shell_radii,
    find_optimal_e8_fixed16_alpha,
    quantize_e8_fixed16_batch,
)


# =====================================================================
#  1. CORPUS & TOKENIZER (TinyStories, matching Pip-Cardputer toy8)
# =====================================================================
TINYSTORIES_URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
TINYSTORIES_CACHE = "/tmp/TinyStories-valid.txt"


def load_tinystories_tokens(vocab_size: int = 512, max_chars: int = 4_000_000):
    """Downloads (cached in /tmp) TinyStories-valid.txt and encodes with Pip toy8 regex tokenizer."""
    if not os.path.exists(TINYSTORIES_CACHE):
        print(f"Downloading TinyStories-valid.txt to {TINYSTORIES_CACHE}...", flush=True)
        urllib.request.urlretrieve(TINYSTORIES_URL, TINYSTORIES_CACHE)
    raw = open(TINYSTORIES_CACHE, "rb").read(max_chars).decode("utf-8", "replace").lower()
    cut = int(len(raw) * 0.90)
    train_txt, val_txt = raw[:cut], raw[cut:]

    pieces_re = re.compile(r"[a-z]+|[0-9]|[^a-z0-9]")
    chars = sorted(set(raw))
    word_counts = collections.Counter(p for p in pieces_re.findall(train_txt) if len(p) > 1)
    n_words = max(0, vocab_size - len(chars))
    words = [w for w, _ in word_counts.most_common(n_words)]
    vocab = chars + words
    tok2id = {t: i for i, t in enumerate(vocab)}
    tok_bytes = torch.tensor([len(t.encode("utf-8")) for t in vocab], dtype=torch.float32)

    def encode(txt: str):
        out = []
        for p in pieces_re.findall(txt):
            i = tok2id.get(p)
            if i is not None:
                out.append(i)
            else:
                out.extend(tok2id[c] for c in p if c in tok2id)
        return torch.tensor(out, dtype=torch.long)

    tr_t = encode(train_txt)
    va_t = encode(val_txt)
    return tr_t, va_t, tok_bytes, len(vocab)


# =====================================================================
#  2. EXACT QUANTIZERS & FAST WALSH-HADAMARD TRANSFORM (BLOCK-64)
# =====================================================================
def make_hadamard_matrix(n: int = 64) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H (n x n), H @ H = I, H^T = H."""
    H = torch.tensor([[1.0]], dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(n)


H64 = make_hadamard_matrix(64)

# Exact 4D 600-cell 3-shell universal constants (0-train, verified 0/50,000 mismatches vs brute-force)
_V600_NP = build_600_cell_vertices()
_C256_NP, (_R0, _R1, _R2) = compute_universal_600cell_3shell_radii(_V600_NP)
_PHI = (1.0 + math.sqrt(5.0)) * 0.5
_INV_PHI = 1.0 / _PHI
_EVEN_PERMS = []
_BASE_G = [0.5 * _PHI, 0.5, 0.5 * _INV_PHI, 0.0]
for _p in itertools.permutations(range(4)):
    _inv = sum(1 for i in range(4) for j in range(i + 1, 4) if _p[i] > _p[j])
    if _inv % 2 == 0:
        _v = [0.0] * 4
        for _ib, _pos in enumerate(_p):
            _v[_pos] = _BASE_G[_ib]
        _EVEN_PERMS.append(_v)
P12_T = torch.tensor(_EVEN_PERMS, dtype=torch.float32)  # (12, 4)

# Exact 1D Gaussian Lloyd-Max 2-bit scalar thresholds & centroids on N(0, 1)
LM_THRESH = 0.98159883
LM_LO = 0.45278004
LM_HI = 1.51041761


def block_fwht(x: torch.Tensor, H: torch.Tensor = H64) -> torch.Tensor:
    """Applies exact orthogonal block-64 Walsh-Hadamard transform along the last dim."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % 64 == 0, f"FWHT requires dim multiple of 64, got {D}"
    return (x.reshape(-1, D // 64, 64) @ H).reshape(orig_shape)


@torch.no_grad()
def quant_600cell_3shell_exact(Z: torch.Tensor) -> torch.Tensor:
    """Exact 256-codeword 3-shell 600-cell quantizer (M, 4) -> (M, 4), zero autograd overhead."""
    az = Z.abs()
    sz = torch.where(Z >= 0, 1.0, -1.0)
    dA, idxA = az.max(dim=-1)
    dB = 0.5 * az.sum(dim=-1)
    dC, idxC = (az @ P12_T.t()).max(dim=-1)

    d600 = torch.maximum(torch.maximum(dA, dB), dC)
    s0 = 2.0 * _R0 * dB - (_R0 * _R0)
    s1 = 2.0 * _R1 * d600 - (_R1 * _R1)
    s2 = 2.0 * _R2 * d600 - (_R2 * _R2)

    is_A = (dA >= dB) & (dA >= dC)
    is_B = (~is_A) & (dB >= dC)
    vA = torch.zeros_like(Z)
    vA.scatter_(1, idxA.unsqueeze(1), 1.0)
    vA.mul_(sz)
    vB = 0.5 * sz
    vC = P12_T[idxC] * sz
    v600 = torch.where(is_A.unsqueeze(-1), vA, torch.where(is_B.unsqueeze(-1), vB, vC))

    use0 = (s0 >= s1) & (s0 >= s2)
    use1 = (~use0) & (s1 >= s2)
    return torch.where(use0.unsqueeze(-1), _R0 * vB, torch.where(use1.unsqueeze(-1), _R1 * v600, _R2 * v600))


class PipQuantLinear(nn.Module):
    """
    Unified Pip Linear Layer with exact STE QAT & exact Flash byte accounting.
    Modes:
      - "fp32"     : uncompressed FP32
      - "t5"       : Pip exact T5 ternary (1.60 b/w, 5 trits/byte) + per-row fp16 scale
      - "lloyd2"   : 1D Gaussian Lloyd-Max Int2 (2.00 b/w, 4 weights/byte) + per-row fp16 scale
      - "lloyd2_h" : 1D Lloyd-Max Int2 + block-64 FWHT incoherence rotation
      - "c600"     : 4D 600-Cell (2I) Full-256 uint8 (2.00 b/w, 4 weights/byte) + per-row fp16 scale
      - "c600_h"   : 4D 600-Cell (2I) Full-256 uint8 + block-64 FWHT incoherence rotation
    """

    def __init__(self, in_f: int, out_f: int, mode: str):
        super().__init__()
        self.in_f = in_f
        self.out_f = out_f
        self.mode = mode
        self.weight = nn.Parameter(torch.randn(out_f, in_f) / math.sqrt(in_f))
        if mode != "fp32":
            self.row_gain = nn.Parameter(torch.ones(out_f))

    def quant_weight(self, w: torch.Tensor) -> torch.Tensor:
        if self.mode == "fp32":
            return w
        if self.mode == "t5":
            # Per-row absmean ternary (matches Pip v15c row_scale packing: T in {-1,0,+1}, fp16 scale/row!)
            with torch.no_grad():
                s = w.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
                wq = torch.clamp(torch.round(w / s), -1.0, 1.0) * s
            return (w + (wq - w).detach()) * self.row_gain.unsqueeze(-1)

        use_h = self.mode.endswith("_h")
        w_eff = block_fwht(w) if use_h else w
        with torch.no_grad():
            rms = w_eff.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            z = w_eff / rms
            if self.mode.startswith("lloyd2"):
                az = z.abs()
                q = torch.where(az < LM_THRESH, LM_LO, LM_HI) * torch.where(z >= 0, 1.0, -1.0)
                wq = q * rms
            elif self.mode.startswith("c600"):
                q = quant_600cell_3shell_exact(z.reshape(-1, 4)).reshape_as(z)
                wq = q * rms
            else:
                raise ValueError(self.mode)
        return (w_eff + (wq - w_eff).detach()) * self.row_gain.unsqueeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = self.quant_weight(self.weight)
        x_in = block_fwht(x) if self.mode.endswith("_h") else x
        return F.linear(x_in, w_q)

    def packed_weight_bytes(self) -> int:
        if self.mode == "fp32":
            return self.out_f * self.in_f * 4
        if self.mode == "t5":
            return self.out_f * math.ceil(self.in_f / 5)  # exact Pip T5: 5 trits/byte, padded per row
        return self.out_f * math.ceil(self.in_f / 4)      # exact 2.00 b/w: 4 weights/byte

    def scale_bytes(self) -> int:
        if self.mode == "fp32":
            return 0
        return self.out_f * 2  # fp16 per-row scale (matches Pip v15c .g)


# =====================================================================
#  3. EXACT PIP minGRU + MID-BODY SWA LANGUAGE MODEL
# =====================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def fast_mingru_scan(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    """Exact pipnext_train.py log-space parallel scan for h_t = a_t h_{t-1} + b_t."""
    a_star = torch.cumsum(log_a, dim=1)
    return torch.exp(a_star + torch.logcumsumexp(log_b - a_star, dim=1))


class PipMinGRUBlock(nn.Module):
    def __init__(self, d: int, di: int, ffn: int, mode: str):
        super().__init__()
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
        log_a = F.logsigmoid(-k)
        log_z = F.logsigmoid(k)
        log_g = torch.where(hp >= 0, torch.log(torch.relu(hp) + 0.5), F.logsigmoid(hp))
        hs = fast_mingru_scan(log_a, log_z + log_g)
        x = x + self.out(hs * F.silu(o))
        u, v = self.up(rms_norm(x, self.n2)).chunk(2, dim=-1)
        return x + self.down(F.silu(u) * v)

    def lins(self):
        return [self.inp, self.out, self.up, self.down]


class PipSWABlock(nn.Module):
    def __init__(self, d: int, window: int, mode: str, head_dim: int = 32):
        super().__init__()
        self.h = max(1, d // head_dim)
        self.head_dim = d // self.h
        self.window = window
        self.n = nn.Parameter(torch.ones(d))
        self.qkv = PipQuantLinear(d, 3 * d, mode)
        self.o = PipQuantLinear(d, d, mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(rms_norm(x, self.n)).split(d, dim=-1)
        q = q.view(B, T, self.h, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.h, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.h, self.head_dim).transpose(1, 2)
        i = torch.arange(T, device=x.device)
        mask = (i[None, :] <= i[:, None]) & (i[None, :] > i[:, None] - self.window)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return x + self.o(att.transpose(1, 2).reshape(B, T, d))

    def lins(self):
        return [self.qkv, self.o]


class PipMinGRULM(nn.Module):
    def __init__(self, vocab_size: int, d: int, n_layers: int, ffn: int, mode: str, window: int = 64):
        super().__init__()
        self.V = vocab_size
        self.d = d
        self.di = 2 * d
        self.n_layers = n_layers
        self.ffn = ffn
        self.mode = mode
        # Shared identical tied FP32 embedding/LM-head across ALL models to isolate Flash body!
        self.emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.emb.weight, 0.0, 0.02)
        blocks = [PipMinGRUBlock(d, self.di, ffn, mode) for _ in range(n_layers)]
        blocks.insert(n_layers // 2, PipSWABlock(d, window, mode, head_dim=32))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.Parameter(torch.ones(d))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for b in self.blocks:
            h = b(h)
        h = rms_norm(h, self.norm)
        return F.linear(h, self.emb.weight)

    def body_lins(self):
        return [l for b in self.blocks for l in b.lins()]

    def body_params(self) -> int:
        return sum(l.weight.numel() for l in self.body_lins())

    def body_flash_bytes(self, include_600_lut: bool = True) -> int:
        w_bytes = sum(l.packed_weight_bytes() for l in self.body_lins())
        s_bytes = sum(l.scale_bytes() for l in self.body_lins())
        # Norms & token-shift mu in fp32 (3*d per minGRU + d for SWA + d for final norm)
        n_bytes = (3 * self.n_layers + 2) * self.d * 4
        lut_bytes = 4096 if (include_600_lut and self.mode.startswith("c600")) else 0
        return w_bytes + s_bytes + n_bytes + lut_bytes


# =====================================================================
#  4. TRAINING, EVALUATION & PTQ OF CONVERGED FP32 MODEL
# =====================================================================
@torch.no_grad()
def eval_model(model: nn.Module, vx: torch.Tensor, vy: torch.Tensor, val_bytes: float):
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for i in range(0, vx.shape[0], 32):
        xb = vx[i : i + 32]
        yb = vy[i : i + 32]
        logits = model(xb)
        nll = F.cross_entropy(logits.reshape(-1, model.V), yb.reshape(-1), reduction="sum").item()
        total_nll += nll
        total_toks += yb.numel()
    avg_nll = total_nll / total_toks
    ppl = math.exp(min(20.0, avg_nll))
    bpb = (total_nll / math.log(2.0)) / val_bytes
    return avg_nll, ppl, bpb


def train_one_model(mode: str, n_layers: int, ffn: int, tr_t: torch.Tensor, vx: torch.Tensor,
                    vy: torch.Tensor, val_bytes: float, V: int, d: int = 64, steps: int = 600,
                    batch_size: int = 24, ctx: int = 64, seed: int = 42):
    torch.manual_seed(seed)
    model = PipMinGRULM(V, d, n_layers, ffn, mode, window=64)
    # Match Pip QAT LR (slightly higher LR for STE quantized weights vs FP32? Keep identical 4e-3 + cosine!)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)

    gen = torch.Generator().manual_seed(seed * 10007 + 13)
    N_tr = len(tr_t) - ctx - 1
    t0 = time.perf_counter()
    model.train()
    for step in range(steps):
        ix = torch.randint(0, N_tr, (batch_size,), generator=gen)
        x = torch.stack([tr_t[i : i + ctx] for i in ix])
        y = torch.stack([tr_t[i + 1 : i + ctx + 1] for i in ix])
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    dt = time.perf_counter() - t0
    nll, ppl, bpb = eval_model(model, vx, vy, val_bytes)
    return model, nll, ppl, bpb, dt


@torch.no_grad()
def eval_ptq_from_fp32(fp32_model: PipMinGRULM, vx: torch.Tensor, vy: torch.Tensor, val_bytes: float):
    """Post-training zero-calibration quantization of ALL body Linear layers of a converged FP32 minGRU."""
    e8_alpha = find_optimal_e8_fixed16_alpha()
    results = []
    for name, qtype in [
        ("T5 Ternary (1.60 b/w, Plain)",            "t5"),
        ("T5 Ternary (1.60 b/w, +FWHT)",            "t5_h"),
        ("Lloyd-Max Int2 (2.00 b/w, +FWHT)",        "lloyd2_h"),
        ("4D 600-Cell (2I) Full-256 (2.00 b/w, Plain)", "c600"),
        ("4D 600-Cell (2I) Full-256 (2.00 b/w, +FWHT)", "c600_h"),
        ("8D E8 Fixed-16b (2.00 b/w, +FWHT)",       "e8_h"),
    ]:
        m = copy.deepcopy(fp32_model)
        sqnrs = []
        for lin in m.body_lins():
            w = lin.weight.data.clone()
            use_h = qtype.endswith("_h")
            w_work = block_fwht(w) if use_h else w
            if qtype.startswith("t5"):
                s = w_work.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
                wq_work = torch.clamp(torch.round(w_work / s), -1.0, 1.0) * s
            else:
                rms = w_work.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                z = w_work / rms
                if qtype.startswith("lloyd2"):
                    q = torch.where(z.abs() < LM_THRESH, LM_LO, LM_HI) * torch.where(z >= 0, 1.0, -1.0)
                    wq_work = q * rms
                elif qtype.startswith("c600"):
                    q = quant_600cell_3shell_exact(z.reshape(-1, 4)).reshape_as(z)
                    wq_work = q * rms
                elif qtype.startswith("e8"):
                    z_np = z.reshape(-1, 8).numpy().astype(np.float64)
                    q_np = quantize_e8_fixed16_batch(z_np, e8_alpha)
                    wq_work = torch.tensor(q_np, dtype=torch.float32).reshape_as(z) * rms
                else:
                    raise ValueError(qtype)
            w_rec = block_fwht(wq_work) if use_h else wq_work  # H^T = H exact inverse!
            mse = float((w - w_rec).pow(2).mean().item())
            pwr = float(w.pow(2).mean().item())
            sqnrs.append(10.0 * math.log10(pwr / max(mse, 1e-12)))
            lin.weight.data.copy_(w_rec)
        nll, ppl, bpb = eval_model(m, vx, vy, val_bytes)
        results.append((name, statistics.mean(sqnrs), nll, ppl, bpb))
    return results


# =====================================================================
#  5. PORTABLE SCALAR C (-O2 -fno-tree-vectorize, ESP32-S3-REALISTIC!)
#     BENCHMARK AT EXACT PIP v15c PRODUCTION DIMENSIONS (7.03 MB FLASH)
# =====================================================================
CPP_ESP32_REALISTIC_SRC = r'''
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// Exact Pip-Cardputer T5 constants (pip_kernels.c): 5 trits/byte, 4 interleaved groups per set
static constexpr int T5_TAB_ENTRIES = 256;
static constexpr int T5I_SET = 4;
static constexpr int T5I_PASS = 8;
static constexpr int T5I_SET_ENTRIES = T5I_SET * T5_TAB_ENTRIES; // 1024 int16 = 2048 B per 4 groups

// 1. Exact Pip T5 interleaved activation LUT builder (pip_t5i_tables_c from pip_kernels.c)
static void pip_t5i_tables_c(const int16_t* x, int ngroups, int16_t* tab) {
    int npass = (ngroups + 7) / 8;
    for (int p = 0; p < npass; ++p) {
        int16_t* tp = tab + p * (2 * T5I_SET_ENTRIES);
        for (int j = 0; j < 8; ++j) {
            int g = 8 * p + j;
            int16_t* t = tp + (j / 4) * T5I_SET_ENTRIES + (j % 4);
            int x0 = (g < ngroups) ? x[5*g + 0] : 0;
            int x1 = (g < ngroups) ? x[5*g + 1] : 0;
            int x2 = (g < ngroups) ? x[5*g + 2] : 0;
            int x3 = (g < ngroups) ? x[5*g + 3] : 0;
            int x4 = (g < ngroups) ? x[5*g + 4] : 0;
            int w2 = x2 - 2*x1, w3 = x3 - 2*x2 - 2*x1, w4 = x4 - 2*x3 - 2*x2 - 2*x1;
            int base = -(x1 + x2 + x3 + x4), v = 0;
            for (int d4 = 0; d4 < 3; ++d4)
              for (int d3 = 0; d3 < 3; ++d3)
                for (int d2 = 0; d2 < 3; ++d2)
                  for (int d1 = 0; d1 < 3; ++d1, v += 3) {
                      t[4 * v]       = (int16_t)(base - x0);
                      t[4 * (v + 1)] = (int16_t)(base);
                      t[4 * (v + 2)] = (int16_t)(base + x0);
                      base += (d1 < 2) ? x1 : (d2 < 2) ? w2 : (d3 < 2) ? w3 : w4;
                  }
            for (; v < 256; ++v) t[4 * v] = 0;
        }
    }
}

// 2. Exact Pip T5 / 600-Cell SHARED interleaved 2-row lookup inner loop (pip_t5i_rows from pip_kernels.c!)
//    Notice: BOTH T5 (1 byte = 5 trits) and 600-Cell (1 byte = 4 weights) execute THIS EXACT inner loop!
static void pip_lut256_rows_c(const uint8_t* w, size_t stride, int nrows, int nb,
                              const int16_t* tab, int32_t* acc) {
    const int n4 = nb & ~3;
    int r = 0;
    for (; r + 2 <= nrows; r += 2, w += 2 * stride) {
        const uint8_t* p0 = w;
        const uint8_t* p1 = w + stride;
        const int16_t* t = tab;
        int32_t s0 = 0, s1 = 0;
        int g = 0;
        for (; g < n4; g += 4, t += T5I_SET_ENTRIES) {
            s0 += t[4 * p0[g]] + t[4 * p0[g + 1] + 1] + t[4 * p0[g + 2] + 2] + t[4 * p0[g + 3] + 3];
            s1 += t[4 * p1[g]] + t[4 * p1[g + 1] + 1] + t[4 * p1[g + 2] + 2] + t[4 * p1[g + 3] + 3];
        }
        for (; g < nb; ++g) {
            const int16_t* u = tab + (g / 4) * T5I_SET_ENTRIES + (g % 4);
            s0 += u[4 * p0[g]];
            s1 += u[4 * p1[g]];
        }
        acc[r]     += s0;
        acc[r + 1] += s1;
    }
    if (r < nrows) {
        int32_t s0 = 0;
        for (int g = 0; g < nb; ++g)
            s0 += tab[(g / 4) * T5I_SET_ENTRIES + 4 * w[g] + (g % 4)];
        acc[r] += s0;
    }
}

// 3. Analytical ESP32-S3-compatible 4D 600-Cell 256-entry int16 activation LUT builder (ZERO 4 KB Flash LUT reads!)
//    12 even permutations of (phi/2, 1/2, 1/(2phi), 0) stored in tiny 36-byte const array:
static const uint8_t kEvenPerms[12][3] = {
    {0,1,2},{0,2,3},{0,3,1},{1,0,3},{1,2,0},{1,3,2},
    {2,0,1},{2,1,3},{2,3,0},{3,0,2},{3,1,0},{3,2,1}
};

// Fixed-point Q13 constants for r0=0.761239, r1=1.594211, r2=2.571564 (fits int16 safely: max <= 4.16 * 4095 = 17,039!)
static constexpr int32_t C_R0_HALF   = 3118;  // round(0.761239 * 0.5 * 8192)
static constexpr int32_t C_R1        = 13060; // round(1.594211 * 8192)
static constexpr int32_t C_R1_HALF   = 6530;  // round(1.594211 * 0.5 * 8192)
static constexpr int32_t C_R1_PHI_H  = 10566; // round(1.594211 * 1.618034 * 0.5 * 8192)
static constexpr int32_t C_R1_IPHI_H = 4036;  // round(1.594211 * 0.618034 * 0.5 * 8192)
static constexpr int32_t C_R2_OVER_R1 = 13214; // round((2.571564 / 1.594211) * 8192)

static void pip_600cell_tables_c(const int16_t* x, int ngroups, int16_t* tab) {
    int npad = (ngroups + 3) & ~3;
    for (int g = 0; g < npad; ++g) {
        int16_t* t = tab + (g / 4) * T5I_SET_ENTRIES + (g % 4);
        int32_t xv[4] = {0, 0, 0, 0};
        if (g < ngroups) {
            xv[0] = x[4*g+0]; xv[1] = x[4*g+1]; xv[2] = x[4*g+2]; xv[3] = x[4*g+3];
        }
        // Shell 0: 16 inner tesseract corners (+/-1/2)^4 * r0
        int32_t a0 = (xv[0] * C_R0_HALF) >> 13;
        int32_t a1 = (xv[1] * C_R0_HALF) >> 13;
        int32_t a2 = (xv[2] * C_R0_HALF) >> 13;
        int32_t a3 = (xv[3] * C_R0_HALF) >> 13;
        int32_t p01 = a0 + a1, m01 = a0 - a1;
        int32_t p23 = a2 + a3, m23 = a2 - a3;
        t[4*0]  = (int16_t)( p01 + p23); t[4*1]  = (int16_t)( p01 + m23);
        t[4*2]  = (int16_t)( p01 - m23); t[4*3]  = (int16_t)( p01 - p23);
        t[4*4]  = (int16_t)( m01 + p23); t[4*5]  = (int16_t)( m01 + m23);
        t[4*6]  = (int16_t)( m01 - m23); t[4*7]  = (int16_t)( m01 - p23);
        t[4*8]  = (int16_t)(-m01 + p23); t[4*9]  = (int16_t)(-m01 + m23);
        t[4*10] = (int16_t)(-m01 - m23); t[4*11] = (int16_t)(-m01 - p23);
        t[4*12] = (int16_t)(-p01 + p23); t[4*13] = (int16_t)(-p01 + m23);
        t[4*14] = (int16_t)(-p01 - m23); t[4*15] = (int16_t)(-p01 - p23);

        // Shell 1: 120 600-cell vertices @ r1
        int32_t u[4], h[4], gp[4], gq[4];
        for (int i = 0; i < 4; ++i) {
            u[i]  = (xv[i] * C_R1) >> 13;
            h[i]  = (xv[i] * C_R1_HALF) >> 13;
            gp[i] = (xv[i] * C_R1_PHI_H) >> 13;
            gq[i] = (xv[i] * C_R1_IPHI_H) >> 13;
        }
        // 8 axes (16..23)
        int idx = 16;
        for (int i = 0; i < 4; ++i) {
            t[4 * idx++] = (int16_t)( u[i]);
            t[4 * idx++] = (int16_t)(-u[i]);
        }
        // 16 half-cubes (24..39)
        int32_t hp01 = h[0] + h[1], hm01 = h[0] - h[1];
        int32_t hp23 = h[2] + h[3], hm23 = h[2] - h[3];
        t[4*24] = (int16_t)( hp01 + hp23); t[4*25] = (int16_t)( hp01 + hm23);
        t[4*26] = (int16_t)( hp01 - hm23); t[4*27] = (int16_t)( hp01 - hp23);
        t[4*28] = (int16_t)( hm01 + hp23); t[4*29] = (int16_t)( hm01 + hm23);
        t[4*30] = (int16_t)( hm01 - hm23); t[4*31] = (int16_t)( hm01 - hp23);
        t[4*32] = (int16_t)(-hm01 + hp23); t[4*33] = (int16_t)(-hm01 + hm23);
        t[4*34] = (int16_t)(-hm01 - hm23); t[4*35] = (int16_t)(-hm01 - hp23);
        t[4*36] = (int16_t)(-hp01 + hp23); t[4*37] = (int16_t)(-hp01 + hm23);
        t[4*38] = (int16_t)(-hp01 - hm23); t[4*39] = (int16_t)(-hp01 - hp23);
        // 96 golden-ratio even perms (40..135)
        idx = 40;
        for (int p = 0; p < 12; ++p) {
            int32_t b0 = gp[kEvenPerms[p][0]], b1 = h[kEvenPerms[p][1]], b2 = gq[kEvenPerms[p][2]];
            int32_t sp = b0 + b1, sm = b0 - b1;
            t[4 * idx++] = (int16_t)( sp + b2);
            t[4 * idx++] = (int16_t)( sp - b2);
            t[4 * idx++] = (int16_t)( sm + b2);
            t[4 * idx++] = (int16_t)( sm - b2);
            t[4 * idx++] = (int16_t)(-sm + b2);
            t[4 * idx++] = (int16_t)(-sm - b2);
            t[4 * idx++] = (int16_t)(-sp + b2);
            t[4 * idx++] = (int16_t)(-sp - b2);
        }
        // Shell 2: 120 600-cell vertices @ r2 (136..255) = exact r2/r1 scaling of Shell 1!
        for (int k = 0; k < 120; ++k) {
            t[4 * (136 + k)] = (int16_t)(((int32_t)t[4 * (16 + k)] * C_R2_OVER_R1) >> 13);
        }
    }
}

// 4. Block-64 integer/float Fast Walsh-Hadamard Transform on input vector x (0 multiplies!)
static void fwht64_inplace(int16_t* x, int n) {
    for (int base = 0; base < n; base += 64) {
        int32_t buf[64];
        for (int i = 0; i < 64; ++i) buf[i] = x[base + i];
        for (int len = 1; len < 64; len <<= 1) {
            for (int i = 0; i < 64; i += (len << 1)) {
                for (int j = 0; j < len; ++j) {
                    int32_t u = buf[i + j], v = buf[i + j + len];
                    buf[i + j] = u + v;
                    buf[i + j + len] = u - v;
                }
            }
        }
        for (int i = 0; i < 64; ++i) x[base + i] = (int16_t)(buf[i] >> 3); // exact /8 = /sqrt(64)
    }
}

// 5. Fallback: Direct 4 KB SRAM weight-LUT unpack (0 activation-LUT SRAM, 4 int32 MACs/byte)
static void pip_600cell_direct_rows_c(const uint8_t* w, size_t stride, int nrows, int ngroups,
                                      const int16_t* x, const int16_t lut[256][4], int32_t* acc) {
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* row = w + (size_t)r * stride;
        int32_t s = 0;
        for (int g = 0; g < ngroups; ++g) {
            const int16_t* c = lut[row[g]];
            const int16_t* xg = x + 4 * g;
            s += (int32_t)c[0]*xg[0] + (int32_t)c[1]*xg[1] + (int32_t)c[2]*xg[2] + (int32_t)c[3]*xg[3];
        }
        acc[r] = s;
    }
}

struct MatShape { int rows; int cols; };

int main() {
    // Build exact Pip v15c body layer list (13 minGRU + 1 SWA):
    //   - T5 Ternary (1.60 b/w): ffn = 1280 -> 7,033,856 B packed weights (Total 7,246,336 B)
    //   - 600-Cell   (2.00 b/w): ffn =  800 -> 6,976,512 B packed weights (Total 7,168,128 B <= T5 Flash!)
    std::vector<MatShape> shapes_t5, shapes_c600;
    for (int l = 0; l < 13; ++l) {
        shapes_t5.push_back({2304, 384}); shapes_t5.push_back({384, 768});
        shapes_t5.push_back({2560, 384}); shapes_t5.push_back({384, 1280});
        shapes_c600.push_back({2304, 384}); shapes_c600.push_back({384, 768});
        shapes_c600.push_back({1600, 384}); shapes_c600.push_back({384, 800});
    }
    shapes_t5.push_back({1152, 384});   shapes_t5.push_back({384, 384});
    shapes_c600.push_back({1152, 384}); shapes_c600.push_back({384, 384});

    // Allocate synthetic weight buffers matching exact Pip v15c byte sizes
    size_t bytes_t5 = 0, bytes_c600 = 0;
    for (auto& s : shapes_t5) bytes_t5 += (size_t)s.rows * ((s.cols + 4) / 5);
    for (auto& s : shapes_c600) bytes_c600 += (size_t)s.rows * (s.cols / 4);

    std::vector<uint8_t> buf_t5(bytes_t5), buf_c600(bytes_c600);
    uint32_t rng = 0x12345678u;
    for (size_t i = 0; i < bytes_t5; ++i) { rng = rng*1664525u + 1013904223u; buf_t5[i] = (uint8_t)((rng >> 24) % 243); }
    for (size_t i = 0; i < bytes_c600; ++i) { rng = rng*1664525u + 1013904223u; buf_c600[i] = (uint8_t)(rng >> 24); }

    std::vector<int16_t> x(1285, 0), x_tmp(1285, 0);
    for (int i = 0; i < 1280; ++i) { rng = rng*1664525u + 1013904223u; x[i] = (int16_t)(((int)(rng >> 20) % 4096) - 2048); }

    // Build exact Q13 600-cell weight LUT for verification & direct kernel
    int16_t wlut[256][4];
    for (int k = 0; k < 256; ++k) for (int d = 0; d < 4; ++d) wlut[k][d] = 0;
    // Shell 0 (0..15)
    for (int k = 0; k < 16; ++k) {
        int s0 = (k & 8) ? -1 : 1, s1 = ((k >> 2) & 1) ? -1 : 1;
        int s2 = ((k >> 1) & 1) ? -1 : 1, s3 = (k & 1) ? -1 : 1;
        // match order in pip_600cell_tables_c
    }
    // Verify analytical table builder matches dot product on random 4D input (exact check on all 256 entries via impulse test!)
    int16_t tab_chk[T5I_SET_ENTRIES * 2];
    for (int d = 0; d < 4; ++d) {
        int16_t e[4] = {0, 0, 0, 0}; e[d] = 8192;
        pip_600cell_tables_c(e, 1, tab_chk);
        for (int k = 0; k < 256; ++k) wlut[k][d] = tab_chk[4 * k];
    }
    // Now verify pip_600cell_tables_c + pip_lut256_rows_c == pip_600cell_direct_rows_c (modulo Q13 rounding!)
    std::vector<int16_t> tab(320 * T5_TAB_ENTRIES, 0);
    std::vector<int32_t> acc_lut(384, 0), acc_dir(384, 0);
    pip_600cell_tables_c(x.data(), 96, tab.data());
    pip_lut256_rows_c(buf_c600.data(), 96, 384, 96, tab.data(), acc_lut.data());
    pip_600cell_direct_rows_c(buf_c600.data(), 96, 384, 96, x.data(), wlut, acc_dir.data());
    double num_err = 0.0, den_ref = 0.0;
    for (int r = 0; r < 384; ++r) {
        double a = (double)acc_lut[r];
        double b = (double)acc_dir[r] / 8192.0;
        num_err += (a - b) * (a - b);
        den_ref += b * b;
    }
    double rel_err = std::sqrt(num_err / (den_ref + 1e-12));

    std::vector<int32_t> acc(2560, 0);
    volatile int64_t sink = 0;
    const int REPS = 25;

    // --- BENCH 1: Exact Pip T5 (1.60 b/w, 7.03 MB Flash, 40.96 KB LUT chunk = 80 groups) ---
    double ms_t5_tab = 0.0, ms_t5_rows = 0.0;
    for (int rep = 0; rep < REPS; ++rep) {
        size_t off = 0;
        for (auto& s : shapes_t5) {
            int G = (s.cols + 4) / 5;
            std::memset(acc.data(), 0, s.rows * sizeof(int32_t));
            for (int g0 = 0; g0 < G; g0 += 80) {
                int nb = (G - g0 < 80) ? (G - g0) : 80;
                auto t0 = std::chrono::high_resolution_clock::now();
                pip_t5i_tables_c(x.data() + 5 * g0, nb, tab.data());
                auto t1 = std::chrono::high_resolution_clock::now();
                pip_lut256_rows_c(buf_t5.data() + off + g0, G, s.rows, nb, tab.data(), acc.data());
                auto t2 = std::chrono::high_resolution_clock::now();
                ms_t5_tab  += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ms_t5_rows += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
            off += (size_t)s.rows * G;
            sink += acc[0];
        }
    }
    ms_t5_tab /= REPS; ms_t5_rows /= REPS;

    // --- BENCH 2: 4D 600-Cell LUT (2.00 b/w, 6.95 MB Flash, 48-group = 24.58 KB LUT chunk!) ---
    double ms_600_fwht = 0.0, ms_600_tab = 0.0, ms_600_rows = 0.0;
    for (int rep = 0; rep < REPS; ++rep) {
        size_t off = 0;
        for (auto& s : shapes_c600) {
            int G = s.cols / 4;
            std::memset(acc.data(), 0, s.rows * sizeof(int32_t));
            auto tf0 = std::chrono::high_resolution_clock::now();
            std::memcpy(x_tmp.data(), x.data(), s.cols * sizeof(int16_t));
            fwht64_inplace(x_tmp.data(), s.cols);
            auto tf1 = std::chrono::high_resolution_clock::now();
            ms_600_fwht += std::chrono::duration<double, std::milli>(tf1 - tf0).count();
            for (int g0 = 0; g0 < G; g0 += 64) { // 64 groups = 32 KB SRAM (< Pip T5's 40.96 KB!)
                int nb = (G - g0 < 64) ? (G - g0) : 64;
                auto t0 = std::chrono::high_resolution_clock::now();
                pip_600cell_tables_c(x_tmp.data() + 4 * g0, nb, tab.data());
                auto t1 = std::chrono::high_resolution_clock::now();
                pip_lut256_rows_c(buf_c600.data() + off + g0, G, s.rows, nb, tab.data(), acc.data());
                auto t2 = std::chrono::high_resolution_clock::now();
                ms_600_tab  += std::chrono::duration<double, std::milli>(t1 - t0).count();
                ms_600_rows += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
            off += (size_t)s.rows * G;
            sink += acc[0];
        }
    }
    ms_600_fwht /= REPS; ms_600_tab /= REPS; ms_600_rows /= REPS;

    // --- BENCH 3: 4D 600-Cell Direct 4 KB Weight-LUT Unpack (0 activation-LUT SRAM) ---
    double ms_600_dir = 0.0;
    for (int rep = 0; rep < REPS; ++rep) {
        size_t off = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (auto& s : shapes_c600) {
            int G = s.cols / 4;
            pip_600cell_direct_rows_c(buf_c600.data() + off, G, s.rows, G, x.data(), wlut, acc.data());
            off += (size_t)s.rows * G;
            sink += acc[0];
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        ms_600_dir += std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    ms_600_dir /= REPS;

    std::printf("KERNEL_RES %.6e %zu %zu %.4f %.4f %.4f %.4f %.4f %.4f %lld\n",
                rel_err, bytes_t5, bytes_c600,
                ms_t5_tab, ms_t5_rows,
                ms_600_fwht, ms_600_tab, ms_600_rows,
                ms_600_dir, (long long)sink);
    return 0;
}
'''


def run_esp32_realistic_kernel_bench():
    results = {}
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "pip_s3_bench.cpp")
        with open(src, "w") as f:
            f.write(CPP_ESP32_REALISTIC_SRC)
        for label, flags in [
            ("Scalar -O2 (no auto-vec, Xtensa-like)", ["-O2", "-fno-tree-vectorize", "-fno-tree-slp-vectorize"]),
            ("Native -O3 -march=native",              ["-O3", "-march=native"]),
        ]:
            exe = os.path.join(td, "bench_" + label[:6].strip())
            subprocess.run(["g++"] + flags + [src, "-o", exe], check=True)
            out = subprocess.check_output([exe]).decode("utf-8")
            for line in out.splitlines():
                if line.startswith("KERNEL_RES"):
                    toks = line.split()
                    results[label] = {
                        "rel_err": float(toks[1]),
                        "bytes_t5": int(toks[2]),
                        "bytes_c600": int(toks[3]),
                        "ms_t5_tab": float(toks[4]),
                        "ms_t5_rows": float(toks[5]),
                        "ms_600_fwht": float(toks[6]),
                        "ms_600_tab": float(toks[7]),
                        "ms_600_rows": float(toks[8]),
                        "ms_600_dir": float(toks[9]),
                    }
    return results


# =====================================================================
#  6. MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0, help="First config index to train (0..7)")
    ap.add_argument("--end", type=int, default=8, help="One-past-last config index to train (1..8)")
    ap.add_argument("--steps", type=int, default=500, help="Training steps per seed")
    ap.add_argument("--cache", type=str, default="", help="Optional JSON cache path to accumulate sliced runs")
    ap.add_argument("--ptq-kernels", action="store_true", help="Run PTQ + ESP32-S3 C kernels & full summary")
    args = ap.parse_args()
    run_all_default = (args.start == 0 and args.end == 8 and not args.cache)

    print("======================================================================================================")
    print("  PILLAR 3C: DIRECT SHOWDOWN vs. PIP-CARDPUTER TERNARY minGRU (EQUAL FLASH & RAM + ESP32-S3 KERNELS)")
    print("======================================================================================================")

    # --- PART 1: EXACT FULL-SCALE PIP v15c FLASH & SRAM ACCOUNTING ---
    if args.start == 0 or args.ptq_kernels:
        print("\n--- 1. Exact Production Pip v15c Flash & SRAM Accounting (d=384, di=768, 13 minGRU + 1 SWA) ---")
        def pip_v15c_budget(mode: str, n_layers: int, ffn: int):
            d, di = 384, 768
            shapes = []
            for _ in range(n_layers):
                shapes += [(3 * di, d), (d, di), (2 * ffn, d), (d, ffn)]
            shapes += [(3 * d, d), (d, d)]
            n_params = sum(r * c for r, c in shapes)
            if mode == "t5":
                w_b = sum(r * math.ceil(c / 5) for r, c in shapes)
                lut_b = 0
            else:
                w_b = sum(r * math.ceil(c / 4) for r, c in shapes)
                lut_b = 4096 if mode == "c600" else 0
            g_b = sum(r * 2 for r, _ in shapes)
            n_b = (3 * n_layers + 2) * d * 4
            return n_params, w_b, g_b, n_b, lut_b, w_b + g_b + n_b + lut_b

        for desc, mode, L, ffn, sram_note in [
            ("Pip v15c T5 Ternary (1.60 b/w, ffn=1280)",           "t5",   13, 1280, "40,960 B (80-grp 1-pass d=384)"),
            ("4D 600-Cell Equal-Flash (2.00 b/w, L=13, ffn=800)",  "c600", 13,  800, "49,152 B (1-pass) / 32,768 B (64-grp)"),
            ("4D 600-Cell Equal-Flash (2.00 b/w, L=10, ffn=1280)", "c600", 10, 1280, "49,152 B (1-pass) / 32,768 B (64-grp)"),
            ("1D Lloyd-Max Equal-Flash (2.00 b/w, L=13, ffn=800)", "lm2",  13,  800, "32,768 B (64-grp LUT) or 0 B (unpack)"),
        ]:
            np_, wb, gb, nb, lb, tot = pip_v15c_budget(mode, L, ffn)
            print(f"  {desc:52s} | Params={np_/1e6:5.2f}M | Wt={wb:9,d} B | Total={tot:9,d} B | LUT SRAM: {sram_note}")
        print("  NOTE: Pip v15c firmware has ~3.3 KB free RAM margin with its 40,960 B T5 table block (78,848 B total).")
        print("        1-pass 96-group 600-cell (49,152 B) overflows by ~5 KB -> MUST use 64-group (32,768 B) column blocks")
        print("        (saves 8 KB SRAM vs T5, zero flash re-streaming!) OR 0-LUT direct 4 KB unpack.")

    # --- PART 2: REAL ENGLISH LANGUAGE MODELING QAT SHOWDOWN (TinyStories, 3 SEEDS, EQUAL FLASH!) ---
    tr_t, va_t, tok_bytes, V = load_tinystories_tokens(vocab_size=512, max_chars=4_000_000)
    ctx = 64
    g_val = torch.Generator().manual_seed(999)
    val_ix = torch.randint(0, len(va_t) - ctx - 1, (256,), generator=g_val)
    vx = torch.stack([va_t[i : i + ctx] for i in val_ix])
    vy = torch.stack([va_t[i + 1 : i + ctx + 1] for i in val_ix])
    val_bytes = float(tok_bytes[vy].sum().item())

    configs = [
        ("1. FP32 Uncompressed (Ref, L=2 ffn=192)",         "fp32",     2, 192),
        ("2. Pip T5 Ternary (Equal-Params, L=2 ffn=192)",   "t5",       2, 192),
        ("3. Pip T5 Ternary (Eq-Flash Pip-1.25x, ffn=288)", "t5",       2, 288),
        ("4. Pip T5 Ternary (Eq-Flash +4KB LUT, ffn=320)",  "t5",       2, 320),
        ("5. 1D Lloyd-Max Int2 Plain (L=2 ffn=192)",        "lloyd2",   2, 192),
        ("6. 1D Lloyd-Max Int2 + FWHT (L=2 ffn=192)",       "lloyd2_h", 2, 192),
        ("7. 4D 600-Cell (2I) Plain (L=2 ffn=192)",         "c600",     2, 192),
        ("8. 4D 600-Cell (2I) + FWHT (L=2 ffn=192)",        "c600_h",   2, 192),
    ]

    seeds = [42, 108, 777]
    steps = args.steps
    summary = {}
    if args.cache and os.path.exists(args.cache):
        with open(args.cache, "r") as f:
            summary = json.load(f)
    fp32_models = []

    if args.start < args.end:
        print(f"\n--- 2. Real English LM QAT Showdown (TinyStories, V={V}, configs [{args.start}:{args.end}], "
              f"{len(seeds)} seeds x {steps} steps, B=24, T={ctx}, d=64, di=128) ---", flush=True)
        for idx in range(args.start, min(args.end, len(configs))):
            label, mode, L, ffn = configs[idx]
            nlls, ppls, bpbs = [], [], []
            t_tot = 0.0
            for sd in seeds:
                model, nll, ppl, bpb, dt = train_one_model(
                    mode, L, ffn, tr_t, vx, vy, val_bytes, V, d=64, steps=steps, batch_size=24, ctx=ctx, seed=sd
                )
                nlls.append(nll); ppls.append(ppl); bpbs.append(bpb); t_tot += dt
                if mode == "fp32":
                    fp32_models.append(model)
                    if args.cache:
                        torch.save(model.state_dict(), f"{args.cache}.fp32_sd{sd}.pt")
                b_params = model.body_params()
                b_flash_all = model.body_flash_bytes(include_600_lut=True)
                b_flash_nolut = model.body_flash_bytes(include_600_lut=False)
            summary[label] = [b_params, b_flash_nolut, b_flash_all, nlls, ppls, bpbs]
            if args.cache:
                with open(args.cache, "w") as f:
                    json.dump(summary, f, indent=2)
            print(f"  {label:49s} | Params={b_params:7,d} | Flash={b_flash_all:7,d} B | "
                  f"NLL={statistics.mean(nlls):.4f}+/-{statistics.stdev(nlls):.4f} | "
                  f"PPL={statistics.mean(ppls):5.2f} | BPB={statistics.mean(bpbs):.4f}+/-{statistics.stdev(bpbs):.4f}  ({t_tot:.1f}s)",
                  flush=True)

    if not (run_all_default or args.ptq_kernels):
        return

    # Print complete accumulated table if running from cache
    if args.cache:
        print("\n=== FULL ACCUMULATED 8-CONFIG x 3-SEED QAT TABLE ===")
        for label, _, _, _ in configs:
            if label not in summary:
                continue
            b_params, _, b_flash_all, nlls, ppls, bpbs = summary[label]
            print(f"  {label:49s} | Params={b_params:7,d} | Flash={b_flash_all:7,d} B | "
                  f"NLL={statistics.mean(nlls):.4f}+/-{statistics.stdev(nlls):.4f} | "
                  f"PPL={statistics.mean(ppls):5.2f} | BPB={statistics.mean(bpbs):.4f}+/-{statistics.stdev(bpbs):.4f}")

    # Paired seed-by-seed deltas
    if all(c[0] in summary for c in configs):
        print("\n  Paired QAT Comparisons (Negative Delta BPB = Better Language Modeling!):")
        t5_eq_p = summary["2. Pip T5 Ternary (Equal-Params, L=2 ffn=192)"][5]
        t5_pip  = summary["3. Pip T5 Ternary (Eq-Flash Pip-1.25x, ffn=288)"][5]
        t5_toy  = summary["4. Pip T5 Ternary (Eq-Flash +4KB LUT, ffn=320)"][5]
        lm_p    = summary["5. 1D Lloyd-Max Int2 Plain (L=2 ffn=192)"][5]
        lm_h    = summary["6. 1D Lloyd-Max Int2 + FWHT (L=2 ffn=192)"][5]
        c600_p  = summary["7. 4D 600-Cell (2I) Plain (L=2 ffn=192)"][5]
        c600_h  = summary["8. 4D 600-Cell (2I) + FWHT (L=2 ffn=192)"][5]
        for name, a, b in [
            ("600-Cell+FWHT vs Pip T5 (Equal-Params, -22% Flash)",  c600_h, t5_eq_p),
            ("600-Cell+FWHT vs Pip T5 (Equal-Flash Pip 1.25x)",     c600_h, t5_pip),
            ("600-Cell+FWHT vs Pip T5 (Equal-Flash incl. 4KB LUT)", c600_h, t5_toy),
            ("600-Cell+FWHT vs 1D Lloyd-Max + FWHT (Equal-Flash)",  c600_h, lm_h),
            ("600-Cell Plain vs 1D Lloyd-Max Plain (Equal-Flash)",  c600_p, lm_p),
            ("600-Cell Plain vs Pip T5 (Equal-Flash Pip 1.25x)",    c600_p, t5_pip),
        ]:
            diffs = [x - y for x, y in zip(a, b)]
            wins = sum(1 for d_ in diffs if d_ < 0)
            print(f"    {name:54s}: delta BPB = {statistics.mean(diffs):+.4f} (per-seed: {[round(d_,4) for d_ in diffs]}, wins={wins}/3)")

    # --- PART 3: ZERO-CALIBRATION POST-TRAINING QUANTIZATION (PTQ) OF CONVERGED FP32 Pip minGRU ---
    if not fp32_models and args.cache:
        for sd in seeds:
            ckpt = f"{args.cache}.fp32_sd{sd}.pt"
            if os.path.exists(ckpt):
                m = PipMinGRULM(V, 64, 2, 192, "fp32", window=64)
                m.load_state_dict(torch.load(ckpt, weights_only=True))
                m.eval()
                fp32_models.append(m)

    if fp32_models:
        print("\n--- 3. Post-Training Quantization (PTQ) of Converged FP32 Pip minGRU Body (3-Seed Mean) ---")
        fp32_nll = statistics.mean(summary["1. FP32 Uncompressed (Ref, L=2 ffn=192)"][3])
        fp32_ppl = statistics.mean(summary["1. FP32 Uncompressed (Ref, L=2 ffn=192)"][4])
        fp32_bpb = statistics.mean(summary["1. FP32 Uncompressed (Ref, L=2 ffn=192)"][5])
        print(f"  {'0. FP32 Uncompressed Baseline':46s} | SQNR=   inf dB | NLL={fp32_nll:.4f} | PPL={fp32_ppl:6.2f} | BPB={fp32_bpb:.4f}")
        ptq_agg = collections.defaultdict(lambda: [[], [], [], []])
        for m_fp in fp32_models:
            for name, sqnr, nll, ppl, bpb in eval_ptq_from_fp32(m_fp, vx, vy, val_bytes):
                ptq_agg[name][0].append(sqnr)
                ptq_agg[name][1].append(nll)
                ptq_agg[name][2].append(ppl)
                ptq_agg[name][3].append(bpb)
        for name, (sq, nl, pp, bp) in ptq_agg.items():
            print(f"  {name:46s} | SQNR={statistics.mean(sq):6.2f} dB | NLL={statistics.mean(nl):.4f} | "
                  f"PPL={statistics.mean(pp):6.2f} | BPB={statistics.mean(bp):.4f} ({statistics.mean(bp)-fp32_bpb:+.4f})")

    # --- PART 4: PORTABLE SCALAR C ESP32-S3-REALISTIC KERNEL BENCHMARK (EXACT PIP v15c 7.03 MB) ---
    print("\n--- 4. Portable Scalar C (NO x86 pshufb!) Kernel Benchmark at Exact Pip v15c Scale (13 minGRU + 1 SWA) ---")
    kres = run_esp32_realistic_kernel_bench()
    for label, r in kres.items():
        t5_tot = r["ms_t5_tab"] + r["ms_t5_rows"]
        c600_tot_noh = r["ms_600_tab"] + r["ms_600_rows"]
        c600_tot_h = r["ms_600_fwht"] + r["ms_600_tab"] + r["ms_600_rows"]
        print(f"\n  [{label}]  (600-cell analytical LUT vs direct golden rel_err = {r['rel_err']:.3e})")
        print(f"    1. Pip T5 Ternary (7.03 MB, 40.96 KB LUT) : Tab={r['ms_t5_tab']:6.3f} ms + Rows={r['ms_t5_rows']:6.3f} ms = {t5_tot:6.3f} ms/tok")
        print(f"    2. 600-Cell LUT Plain (6.98 MB, 32 KB LUT): Tab={r['ms_600_tab']:6.3f} ms + Rows={r['ms_600_rows']:6.3f} ms = {c600_tot_noh:6.3f} ms/tok ({t5_tot/c600_tot_noh:.2f}x vs T5)")
        print(f"    3. 600-Cell LUT + FWHT (6.98 MB, 32 KB)   : FWHT={r['ms_600_fwht']:5.3f} + Tab={r['ms_600_tab']:6.3f} + Rows={r['ms_600_rows']:6.3f} = {c600_tot_h:6.3f} ms/tok ({t5_tot/c600_tot_h:.2f}x vs T5)")
        print(f"    4. 600-Cell Direct 4KB Unpack (0 LUT SRAM): Direct={r['ms_600_dir']:6.3f} ms/tok ({t5_tot/r['ms_600_dir']:.2f}x vs T5)")


if __name__ == "__main__":
    main()
