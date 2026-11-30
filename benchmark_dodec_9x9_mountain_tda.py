#!/usr/bin/env python3
"""
9x9 DODECAHEDRON-NODE GRID -> RESTING PHASE -> MOUNTAIN-RANGE TOPOLOGY (TDA)
=============================================================================
Tests the user's vision hypothesis:
  "Imagine a 9x9 flat grid of dodecahedron nodes. An input switches the nodes,
   the grid relaxes into a resting phase, and instead of reading raw vertices/edges,
   we read the overall topology of the entire resting grid like a mountain range."

Mathematical Formalization:
  1. Resting-Phase 9x9 Sheet:
     - Each of the 81 cells holds `n_heads` 3D dodecahedron orientations q[r, c] ∈ S^3 ≅ SU(2).
     - Input drives local switching rotations via strictly D_4-equivariant IsotropicConv2d;
       the sheet relaxes for T=6 ticks via isotropic 4-neighbor projective SU(2) alignment
       + learned non-abelian self-twist into a resting configuration q*.
     - We read 3 strictly D_4-equivariant geometric "mountain ranges" per head from q*:
         (a) Domain-wall frustration energy (mean neighbor mismatch 1 - |<q, q_nbr>|)
         (b) Exact D_4-symmetric 2x2 non-abelian Wilson-loop / plaquette curvature
             0.5 * ((1 - |W_A.w|) + (1 - |W_B.w|))
         (c) Resting identity-alignment potential |<q*, q_id>|
  2. Exact Differentiable Mountain-Range Topology (Cubical Persistent Homology):
     - Exact H_0 (0D valleys/peaks via 4-connected Union-Find Elder Rule)
     - Exact H_1 (1D rings/loops/craters via exact 2D Alexander Duality: 8-connected
       superlevel Union-Find with padded sentinel boundary!)
     - Backpropagates EXACT gradients through persistence birth/death grid coordinates
       (Gabrielsson et al., AISTATS 2020)!

Day-1 Honesty Controls (STRICTLY EQUAL PARAMETER BUDGET ~13.6K-14.8K PARAMS):
  1. Standard 2D CNN               : Classic ConvNet (no TDA, no settling sheet)
  2. Raw-Pixel Mountain-Range TDA  : Exact H_0 + H_1 TDA straight on raw pixels (no 9x9 sheet!)
  3. Scalar 9x9 Sheet + TDA        : EXACT same D_4-equivariant 9x9 grid, 4 floats/cell/head,
                                     T=6 settling, and exact same H_0+H_1 TDA readout — ZERO dodecahedron!
  4. Dodec 9x9 Sheet (SU2) + TDA   : 81 quaternion dodecahedra + Wilson-loop curvature TDA!
  5. Hybrid CNN + Dodec-9x9-TDA    : Tests if adding mountain-range topology helps a CNN at equal ~14K params!

Benchmarks:
  Exp 0 : Exact Mathematical Verification of H_0 & H_1 Cubical Persistence on 5 known shapes
  Exp 1 : Topological Shape Vision (9x9, 5 Classes: Blob, 1-Ring, Figure-8, Twin-Islands, Open C-Arc)
          Trained ONLY on clean upright shapes; tested zero-shot on Clean, Unseen Shifts+Rotations,
          Unseen Broken-Gap+Rotations, and Heavy Noise (sigma=0.35)! (5 seeds)
  Exp 2 : Real 8x8 Handwritten Digits (padded to 9x9, 5 seeds): Clean, Unseen Shifts,
          Unseen Heavy Noise (sigma=0.45), and Unseen 90/180/270 Rotations!
  Exp 3 : Compiled C++ (-O3 -march=native) Scaling Audit from 9x9 up to 1024x1024 (and 8192x8192 projection)
          measuring non-uniform field 1-tick, symmetric plaquette, H_0-TDA, and RAM.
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


# =====================================================================
#  1. EXACT DIFFERENTIABLE 2D CUBICAL PERSISTENT HOMOLOGY (C++ -O3 + AUTOGRAD)
# =====================================================================
_TDA_CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

extern "C" void batch_cubical_persistence_2d(
    const float* imgs, int B, int H, int W, int conn8, int pad_low, int top_k,
    int64_t* out_b, int64_t* out_d, float* out_m
) {
    const int N = H * W;
    std::vector<int> order(N);
    std::vector<int> parent(N + 1);
    std::vector<int> bnode(N + 1);
    std::vector<unsigned char> active(N + 1);
    struct Bar { float p; int b; int d; };
    std::vector<Bar> bars;
    bars.reserve(N);

    const int dr8[8] = {-1, 1, 0, 0, -1, -1, 1, 1};
    const int dc8[8] = {0, 0, -1, 1, -1, 1, -1, 1};
    const int n_nb = conn8 ? 8 : 4;

    for (int bi = 0; bi < B; ++bi) {
        const float* f = imgs + bi * N;
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return f[a] < f[b]; });
        std::iota(parent.begin(), parent.end(), 0);
        std::iota(bnode.begin(), bnode.end(), 0);
        std::fill(active.begin(), active.end(), 0);
        if (pad_low) { active[N] = 1; bnode[N] = N; }
        bars.clear();

        auto find_root = [&](int x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };

        int roots[10];
        for (int oi = 0; oi < N; ++oi) {
            int idx = order[oi];
            active[idx] = 1;
            int r = idx / W, c = idx % W;
            int nr = 0;
            if (pad_low && (r == 0 || r == H - 1 || c == 0 || c == W - 1)) {
                roots[nr++] = find_root(N);
            }
            for (int k = 0; k < n_nb; ++k) {
                int rr = r + dr8[k], cc = c + dc8[k];
                if (rr >= 0 && rr < H && cc >= 0 && cc < W) {
                    int ni = rr * W + cc;
                    if (active[ni]) {
                        int rt = find_root(ni);
                        bool dup = false;
                        for (int j = 0; j < nr; ++j) if (roots[j] == rt) { dup = true; break; }
                        if (!dup) roots[nr++] = rt;
                    }
                }
            }
            if (nr == 0) continue;
            // Elder Rule: smallest birth value survives (virtual outer node N = -inf!)
            int oldest = roots[0];
            float best_b = (bnode[oldest] == N) ? -1e30f : f[bnode[oldest]];
            for (int j = 1; j < nr; ++j) {
                int rt = roots[j];
                float bv = (bnode[rt] == N) ? -1e30f : f[bnode[rt]];
                if (bv < best_b) { best_b = bv; oldest = rt; }
            }
            parent[idx] = oldest;
            for (int j = 0; j < nr; ++j) {
                int rt = roots[j];
                if (rt != oldest) {
                    int bn = bnode[rt];
                    if (bn != N) {
                        float pers = f[idx] - f[bn];
                        if (pers > 1e-7f) bars.push_back({pers, bn, idx});
                    }
                    parent[rt] = oldest;
                }
            }
        }
        std::sort(bars.begin(), bars.end(), [](const Bar& a, const Bar& b) { return a.p > b.p; });
        int64_t* ob = out_b + bi * top_k;
        int64_t* od = out_d + bi * top_k;
        float* om = out_m + bi * top_k;
        int keep = std::min((int)bars.size(), top_k);
        for (int k = 0; k < keep; ++k) { ob[k] = bars[k].b; od[k] = bars[k].d; om[k] = 1.0f; }
        for (int k = keep; k < top_k; ++k) { ob[k] = 0; od[k] = 0; om[k] = 0.0f; }
    }
}
"""

import ctypes

_TDA_LIB = None


def _get_tda_lib():
    global _TDA_LIB
    if _TDA_LIB is not None:
        return _TDA_LIB
    so_path = os.path.join(tempfile.gettempdir(), "dodec_cubical_tda_v1.so")
    src_path = os.path.join(tempfile.gettempdir(), "dodec_cubical_tda_v1.cpp")
    if not os.path.exists(so_path):
        with open(src_path, "w") as f:
            f.write(_TDA_CPP_SRC)
        subprocess.check_call(["g++", "-O3", "-march=native", "-shared", "-fPIC", src_path, "-o", so_path])
    lib = ctypes.CDLL(so_path)
    lib.batch_cubical_persistence_2d.argtypes = [
        ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float),
    ]
    _TDA_LIB = lib
    return lib


def _batch_uf_persistence_cpp(arr_bhw: np.ndarray, conn8: bool, pad_low: bool, top_k: int):
    arr = np.ascontiguousarray(arr_bhw, dtype=np.float32)
    BC, H, W = arr.shape
    ob = np.zeros((BC, top_k), dtype=np.int64)
    od = np.zeros((BC, top_k), dtype=np.int64)
    om = np.zeros((BC, top_k), dtype=np.float32)
    lib = _get_tda_lib()
    lib.batch_cubical_persistence_2d(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), BC, H, W,
        1 if conn8 else 0, 1 if pad_low else 0, top_k,
        ob.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        od.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        om.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return ob, od, om


def differentiable_mountain_tda(heightmaps: torch.Tensor, top_k: int = 5) -> torch.Tensor:
    """
    Exact differentiable mountain-range topological descriptor for (B, C, H, W) heightmaps!
    Computes H_0 (valleys), H_0_sup (peaks), H_1 (dark loops/moats via Alexander duality),
    and H_1_sup (bright rings/enclosures via Alexander duality), backpropagating exact
    gradients through birth/death grid coordinates (Gabrielsson et al., AISTATS 2020)!
    """
    B, C, H, W = heightmaps.shape
    BC = B * C
    flat = heightmaps.reshape(BC, H * W)
    arr = flat.detach().cpu().numpy().reshape(BC, H, W)
    neg_arr = -arr

    feats = []
    for src_np, sign_flip, conn8, pad_low in [
        (arr,     False, False, False),  # H_0 sublevel (valleys/basins)
        (neg_arr, True,  False, False),  # H_0 superlevel (peaks/summits)
        (neg_arr, True,  True,  True),   # H_1 sublevel (moats/dark loops)
        (arr,     False, True,  True),   # H_1 superlevel (bright rings/enclosures)
    ]:
        ob, od, om = _batch_uf_persistence_cpp(src_np, conn8=conn8, pad_low=pad_low, top_k=top_k)
        bi = torch.from_numpy(ob).to(heightmaps.device)
        di = torch.from_numpy(od).to(heightmaps.device)
        mk = torch.from_numpy(om).to(heightmaps.device)
        src_t = -flat if sign_flip else flat
        b_val = torch.gather(src_t, 1, bi) * mk
        d_val = torch.gather(src_t, 1, di) * mk
        pers = (d_val - b_val) * mk
        feats.append(torch.cat([b_val, d_val, pers], dim=-1))

    g_min = flat.min(dim=1, keepdim=True).values
    g_max = flat.max(dim=1, keepdim=True).values
    g_mean = flat.mean(dim=1, keepdim=True)
    g_std = flat.std(dim=1, keepdim=True)
    g_l2 = flat.pow(2).mean(dim=1, keepdim=True).sqrt()
    feats.append(torch.cat([g_min, g_max, g_mean, g_std, g_l2], dim=-1))
    return torch.cat(feats, dim=-1).reshape(B, C * (12 * top_k + 5))


def verify_cubical_tda():
    """Verify exact Betti numbers H_0 & H_1 + exact 90-deg rotation invariance on 5 canonical 9x9 shapes!"""
    print("\n" + "=" * 92)
    print("EXP 0: Exact Mathematical Verification of 2D Cubical Persistent Homology (C++ -O3 + Autograd)")
    print("=" * 92, flush=True)

    def make_test_grid(kind):
        g = np.zeros((9, 9), dtype=np.float32)
        if kind == "1_peak":
            g[3:6, 3:6] = 1.0
        elif kind == "2_peaks":
            g[1:3, 1:3] = 1.0
            g[6:8, 6:8] = 1.0
        elif kind == "1_ring":
            g[1:8, 1:8] = 1.0
            g[3:6, 3:6] = 0.0
        elif kind == "figure_8":
            g[1:8, 1:8] = 1.0
            g[2:4, 2:4] = 0.0
            g[5:7, 5:7] = 0.0
        elif kind == "broken_C":
            g[1:8, 1:8] = 1.0
            g[3:6, 3:6] = 0.0
            g[4, 6:8] = 0.0
        return g

    expected_h1_bright = {"1_peak": 0, "2_peaks": 0, "1_ring": 1, "figure_8": 2, "broken_C": 0}
    for kind, exp_loops in expected_h1_bright.items():
        g = make_test_grid(kind)
        _, _, om = _batch_uf_persistence_cpp(g[None], conn8=True, pad_low=True, top_k=6)
        n_loops = int(om.sum())
        t = torch.tensor(g[None, None], requires_grad=True)
        t_rot = torch.rot90(t, k=1, dims=(-2, -1))
        f1 = differentiable_mountain_tda(t, top_k=4)
        f2 = differentiable_mountain_tda(t_rot, top_k=4)
        rot_err = float((f1 - f2).abs().max().item())
        f1.sum().backward()
        grad_ok = float(t.grad.abs().sum().item()) > 0
        print(f"  Shape={kind:<10} | Bright Loops (H_1): got {n_loops} (expected {exp_loops}) | "
              f"Rot90 err={rot_err:.2e} | Autograd={'OK' if grad_ok else 'FAIL'}", flush=True)
        assert n_loops == exp_loops, f"Expected {exp_loops} loops on {kind}, got {n_loops}"
        assert rot_err < 1e-6 and grad_ok


# =====================================================================
#  2. STRICTLY ISOTROPIC (D_4 EQUIVARIANT) 9x9 SHEETS + CONTROLS
# =====================================================================
class IsotropicConv2d(nn.Module):
    """
    Strictly D_4-equivariant (90-deg rotation & flip invariant!) 3x3 convolution:
    Shares weights across the 4 orthogonal neighbors and across the 4 diagonal neighbors!
    """

    def __init__(self, in_c: int, out_c: int, groups: int = 1):
        super().__init__()
        self.groups = groups
        s = 1.0 / math.sqrt(3.0 * (in_c // groups))
        self.w_c = nn.Parameter(torch.randn(out_c, in_c // groups, 1, 1) * s)
        self.w_o = nn.Parameter(torch.randn(out_c, in_c // groups, 1, 1) * (s * 0.5))
        self.w_d = nn.Parameter(torch.randn(out_c, in_c // groups, 1, 1) * (s * 0.35))
        self.bias = nn.Parameter(torch.zeros(out_c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        top = torch.cat([self.w_d, self.w_o, self.w_d], dim=-1)
        mid = torch.cat([self.w_o, self.w_c, self.w_o], dim=-1)
        ker = torch.cat([top, mid, top], dim=-2)  # (out_c, in_c/g, 3, 3) strictly D_4 symmetric!
        return F.conv2d(x, ker, self.bias, padding=1, groups=self.groups)


def qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def qconj(a: torch.Tensor) -> torch.Tensor:
    return a * torch.tensor([1.0, -1.0, -1.0, -1.0], device=a.device, dtype=a.dtype)


class Dodec9x9MountainNet(nn.Module):
    """
    The user's exact 9x9 Dodecahedron-Node Grid -> Resting Phase -> Mountain-Range TDA!
    Strictly D_4 rotation & reflection invariant end-to-end!
    - 81 cells on a 9x9 flat grid, each holding `n_heads` 3D dodecahedron orientations q ∈ S^3 ≅ SU(2).
    - Input switches each cell's driving quaternion via strictly isotropic radial filters.
    - Relaxes for T=6 ticks via symmetric 4-neighbor SO(3)/SU(2) projective alignment into resting q*.
    - Extracts 3 exact geometric mountain ranges per head:
        1. Domain-wall frustration energy: mean neighbor mismatch 1 - |<q(r,c), q(nbr)>|
        2. Exact 2x2 Non-Abelian Wilson-Loop / Plaquette Curvature: 1 - |W.w|
        3. Reference alignment height: |<q*, q_id>|
    - Feeds those mountain ranges into exact differentiable H_0 + H_1 Persistent Homology!
    """

    def __init__(self, n_classes: int, n_heads: int = 2, T_settle: int = 6, top_k: int = 5):
        super().__init__()
        self.H_q = n_heads
        self.T = T_settle
        self.top_k = top_k
        self.in_conv = nn.Sequential(
            IsotropicConv2d(1, 12),
            nn.SiLU(),
            nn.Conv2d(12, 4 * n_heads, kernel_size=1),
        )
        # Isotropic neighbor coupling + switching strength + damping (strictly D_4 equivariant!)
        self.j_coup = nn.Parameter(torch.full((n_heads,), 0.65))
        self.j_drive = nn.Parameter(torch.full((n_heads,), 0.55))
        self.damp = nn.Parameter(torch.full((n_heads,), 0.55))
        # Learned non-abelian self-twist quaternion applied per tick (non-commutative interaction!)
        self.twist_axis = nn.Parameter(torch.randn(n_heads, 4) * 0.15)

        tda_dim = (3 * n_heads) * (12 * top_k + 5)
        self.head = nn.Sequential(
            nn.LayerNorm(tda_dim),
            nn.Linear(tda_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_classes),
        )

    @staticmethod
    def _qmul_ch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        aw, ax, ay, az = a.unbind(dim=1)
        bw, bx, by, bz = b.unbind(dim=1)
        return torch.stack([
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ], dim=1)

    @staticmethod
    def _qconj_ch(a: torch.Tensor) -> torch.Tensor:
        aw, ax, ay, az = a.unbind(dim=1)
        return torch.stack([aw, -ax, -ay, -az], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        BH = B * self.H_q
        drive_raw = self.in_conv(x).reshape(BH, 4, 9, 9)
        w0 = drive_raw[:, 0:1] + 1.0
        q_drive = F.normalize(torch.cat([w0, drive_raw[:, 1:]], dim=1), dim=1, eps=1e-6)

        q = q_drive
        tw = torch.cat([self.twist_axis[:, 0:1] + 1.0, self.twist_axis[:, 1:]], dim=1)
        q_tw = F.normalize(tw, dim=-1, eps=1e-6).repeat(B, 1).view(BH, 4, 1, 1)
        jc = torch.sigmoid(self.j_coup).repeat(B).view(BH, 1, 1, 1)
        jd = torch.sigmoid(self.j_drive).repeat(B).view(BH, 1, 1, 1)
        al = torch.sigmoid(self.damp).repeat(B).view(BH, 1, 1, 1)

        # Relax the 9x9 grid of dodecahedra into resting equilibrium (vectorized channels-first!)
        for _ in range(self.T):
            q_pad = F.pad(q, (1, 1, 1, 1), mode="replicate")
            qn = torch.stack([
                q_pad[:, :, :-2, 1:-1],
                q_pad[:, :, 2:, 1:-1],
                q_pad[:, :, 1:-1, :-2],
                q_pad[:, :, 1:-1, 2:],
            ], dim=0)  # (4, BH, 4, 9, 9)
            with torch.no_grad():
                dots = (q.unsqueeze(0) * qn).sum(dim=2, keepdim=True)
                sgn = torch.where(dots >= 0.0, 1.0, -1.0)
            nbr_sum = (sgn * qn).sum(dim=0)
            q_nbr = self._qmul_ch(q_tw, F.normalize(nbr_sum + 1e-6 * q, dim=1, eps=1e-6))
            target = jd * q_drive + jc * q_nbr
            q = F.normalize((1.0 - al) * q + al * target, dim=1, eps=1e-6)

        # 1. Domain-wall frustration heightmap (B, H_q, 9, 9)
        q_pad = F.pad(q, (1, 1, 1, 1), mode="replicate")
        qn = torch.stack([
            q_pad[:, :, :-2, 1:-1],
            q_pad[:, :, 2:, 1:-1],
            q_pad[:, :, 1:-1, :-2],
            q_pad[:, :, 1:-1, 2:],
        ], dim=0)
        wall_map = (1.0 - (q.unsqueeze(0) * qn).sum(dim=2).abs()).mean(dim=0).view(B, self.H_q, 9, 9)

        # 2. Exact D_4-Symmetric 2x2 Non-Abelian Wilson-Loop / Plaquette Curvature Mountain Range!
        q00 = q[:, :, :-1, :-1]
        q01 = q[:, :, :-1, 1:]
        q11 = q[:, :, 1:, 1:]
        q10 = q[:, :, 1:, :-1]
        # Horizontal-shear loop W_A = (q00 q01^-1)(q11 q10^-1) and vertical-shear loop W_B = (q01 q11^-1)(q10 q00^-1)
        # swap under 90-deg rotation; their average is strictly D_4-equivariant!
        W_A = self._qmul_ch(self._qmul_ch(q00, self._qconj_ch(q01)), self._qmul_ch(q11, self._qconj_ch(q10)))
        W_B = self._qmul_ch(self._qmul_ch(q01, self._qconj_ch(q11)), self._qmul_ch(q10, self._qconj_ch(q00)))
        curv_8 = (0.5 * ((1.0 - W_A[:, 0].abs()) + (1.0 - W_B[:, 0].abs()))).view(B, self.H_q, 8, 8)
        # Symmetrically average 2x2 plaquettes back onto all 9x9 vertices (strictly D_4 equivariant!)
        curv_map = F.avg_pool2d(F.pad(curv_8, (1, 1, 1, 1), mode="replicate"), kernel_size=2, stride=1)

        # 3. Resting alignment potential heightmap (B, H_q, 9, 9)
        align_map = q[:, 0].abs().view(B, self.H_q, 9, 9)

        mountains = torch.cat([wall_map, curv_map, align_map], dim=1)
        tda_feat = differentiable_mountain_tda(mountains, top_k=self.top_k)
        return self.head(tda_feat)


class Scalar9x9MountainNet(nn.Module):
    """
    EXACT Steelman Control for Dodec9x9MountainNet:
    Identical strictly D_4-equivariant 9x9 grid, identical 4 floats/cell per head, identical
    T=6 relaxation ticks, and IDENTICAL H_0 + H_1 Mountain-Range TDA — ZERO dodecahedron!
    """

    def __init__(self, n_classes: int, n_heads: int = 2, T_settle: int = 6, top_k: int = 5):
        super().__init__()
        self.C = 4 * n_heads
        self.H_q = n_heads
        self.T = T_settle
        self.top_k = top_k
        self.in_conv = nn.Sequential(
            IsotropicConv2d(1, 12),
            nn.SiLU(),
            nn.Conv2d(12, self.C, kernel_size=1),
        )
        self.diff_conv = IsotropicConv2d(self.C, self.C, groups=n_heads)
        self.damp = nn.Parameter(torch.full((1, self.C, 1, 1), 0.5))
        self.to_mtn = nn.Conv2d(self.C, 3 * n_heads, kernel_size=1)
        tda_dim = (3 * n_heads) * (12 * top_k + 5)
        self.head = nn.Sequential(
            nn.LayerNorm(tda_dim),
            nn.Linear(tda_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        drive = torch.tanh(self.in_conv(x))
        s = drive
        al = torch.sigmoid(self.damp)
        for _ in range(self.T):
            s = (1.0 - al) * s + al * torch.tanh(self.diff_conv(s) + 0.5 * drive)
        mountains = self.to_mtn(s)
        tda_feat = differentiable_mountain_tda(mountains, top_k=self.top_k)
        return self.head(tda_feat)


class RawPixelTDANet(nn.Module):
    """Control 2: Exact H_0 + H_1 Mountain-Range TDA directly on raw input pixels (NO 9x9 settling sheet!)."""

    def __init__(self, n_classes: int, top_k: int = 5):
        super().__init__()
        self.top_k = top_k
        k = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=torch.float32) / 16.0
        self.register_buffer("blur_k", k.view(1, 1, 3, 3))
        tda_dim = 2 * (12 * top_k + 5)
        self.head = nn.Sequential(
            nn.LayerNorm(tda_dim),
            nn.Linear(tda_dim, 80),
            nn.SiLU(),
            nn.Linear(80, 44),
            nn.SiLU(),
            nn.Linear(44, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_blur = F.conv2d(x, self.blur_k, padding=1)
        mtn = torch.cat([x, x_blur], dim=1)
        return self.head(differentiable_mountain_tda(mtn, top_k=self.top_k))


class StandardCNN9x9(nn.Module):
    """Control 1: Standard 2D ConvNet with equal ~14K parameter budget (NO TDA!)."""

    def __init__(self, n_classes: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 18, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(18, 28, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(28, 28, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(56, 32),
            nn.SiLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x)
        feat = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=-1)
        return self.head(feat)


class HybridCNNDodecTDA(nn.Module):
    """Tests whether combining CNN spatial features + Dodec-9x9 Mountain-Range TDA beats both at equal ~14K params!"""

    def __init__(self, n_classes: int, top_k: int = 5):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 14, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(14, 24, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.dodec = Dodec9x9MountainNet(n_classes=24, n_heads=1, T_settle=6, top_k=top_k)
        self.out = nn.Sequential(
            nn.Linear(48 + 24, 40),
            nn.SiLU(),
            nn.Linear(40, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.cnn(x)
        f_cnn = torch.cat([h.mean(dim=(-2, -1)), h.amax(dim=(-2, -1))], dim=-1)
        f_tda = F.silu(self.dodec(x))
        return self.out(torch.cat([f_cnn, f_tda], dim=-1))


# =====================================================================
#  3. EXP 1: TOPOLOGICAL SHAPE VISION (CLEAN vs OOD ROT/SHIFT/GAP/NOISE)
# =====================================================================
def generate_topo_shapes(n_samples: int, seed: int, regime: str):
    """
    5 Canonical 9x9 Topological Shape Classes (chance = 20.0%):
      0: Solid Blob (1 component, 0 loops)
      1: Single Closed Ring / 'O' (1 component, 1 loop)
      2: Figure-8 / Double Ring (1 component, 2 loops)
      3: Twin Disconnected Islands (2 components, 0 loops)
      4: Open C-Arc / Horseshoe (1 component, 0 loops — looks locally like a ring!)
    Regimes:
      - 'clean'      : Centered, upright, slight intensity variation + tiny noise (0.06)
      - 'rot_shift'  : UNSEEN random 90/180/270 rotations + ±1 pixel shifts + transpose!
      - 'gap_warp'   : UNSEEN 1-pixel random stroke breaks (breaks raw-pixel H_1!) + elastic wobble!
      - 'heavy_noise': UNSEEN heavy Gaussian noise (sigma = 0.35)!
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 1, 9, 9), dtype=np.float32)
    Y = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        cls = i % 5
        Y[i] = cls
        g = np.zeros((9, 9), dtype=np.float32)
        amp = float(rng.uniform(0.85, 1.15))

        if cls == 0:  # Solid blob (3x3 or 4x4)
            sz = int(rng.choice([3, 4]))
            r0 = 2 if sz == 4 else 3
            g[r0:r0 + sz, r0:r0 + sz] = amp
        elif cls == 1:  # Single closed ring (5x5 or 6x6 hollow)
            g[1:7, 1:7] = amp
            g[2:6, 2:6] = 0.0
        elif cls == 2:  # Figure-8 (two enclosed holes in 7x7!)
            g[1:8, 1:8] = amp
            g[2:4, 2:4] = 0.0
            g[5:7, 5:7] = 0.0
        elif cls == 3:  # Twin disconnected islands (2 separate blobs)
            g[1:3, 1:3] = amp
            g[6:8, 6:8] = amp
        else:  # Open C-Arc (same outer size as ring, but open mouth on right -> 0 loops!)
            g[1:7, 1:7] = amp
            g[2:6, 2:6] = 0.0
            g[3:5, 6] = 0.0

        if regime == "clean":
            g = g + rng.normal(0.0, 0.06, size=(9, 9)).astype(np.float32)
        elif regime == "rot_shift":
            k_rot = int(rng.integers(0, 4))
            g = np.rot90(g, k=k_rot)
            if rng.random() < 0.5:
                g = g.T
            dr = int(rng.integers(-1, 2))
            dc = int(rng.integers(-1, 2))
            g = np.roll(np.roll(g, dr, axis=0), dc, axis=1)
            g = g + rng.normal(0.0, 0.08, size=(9, 9)).astype(np.float32)
        elif regime == "gap_warp":
            # Random 90-deg rotation + attenuate 1 random bright pixel (partial gap) + noise!
            g = np.rot90(g, k=int(rng.integers(0, 4)))
            bright = np.argwhere(g > 0.5)
            if len(bright) > 0:
                pr, pc = bright[int(rng.integers(0, len(bright)))]
                g[pr, pc] *= 0.20  # 80% stroke dropout gap!
            g = g + rng.normal(0.0, 0.14, size=(9, 9)).astype(np.float32)
        elif regime == "heavy_noise":
            g = g + rng.normal(0.0, 0.35, size=(9, 9)).astype(np.float32)

        X[i, 0] = g
    return torch.tensor(X), torch.tensor(Y)


def build_9x9_suite(n_classes: int):
    return {
        "1. Standard 2D CNN (No TDA)": StandardCNN9x9(n_classes),
        "2. Raw-Pixel TDA (No 9x9 Sheet)": RawPixelTDANet(n_classes, top_k=5),
        "3. Scalar 9x9 Sheet + TDA (0 Dodec)": Scalar9x9MountainNet(n_classes, n_heads=2, T_settle=6, top_k=5),
        "4. Dodec 9x9 Sheet (SU2) + TDA": Dodec9x9MountainNet(n_classes, n_heads=2, T_settle=6, top_k=5),
        "5. Hybrid CNN + Dodec-9x9 TDA": HybridCNNDodecTDA(n_classes, top_k=5),
    }


def _run_exp1_one_seed(args_tuple):
    seed, epochs, batch_size = args_tuple
    torch.set_num_threads(1)
    regimes = ("clean", "rot_shift", "gap_warp", "heavy_noise")
    X_tr, Y_tr = generate_topo_shapes(750, seed=seed * 17, regime="clean")
    tests = {rg: generate_topo_shapes(300, seed=seed * 17 + 100 + idx, regime=rg)
             for idx, rg in enumerate(regimes)}
    torch.manual_seed(seed)
    models = build_9x9_suite(5)
    out = {}
    for name, m in models.items():
        torch.manual_seed(seed * 31 + 3)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        g_p = torch.Generator().manual_seed(seed * 7)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(Y_tr), generator=g_p)
            for i in range(0, len(Y_tr), batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad()
                F.cross_entropy(m(X_tr[idx]), Y_tr[idx]).backward()
                opt.step()
            sched.step()
        m.eval()
        out[name] = {}
        with torch.no_grad():
            for rg in regimes:
                Xt, Yt = tests[rg]
                out[name][rg] = float((m(Xt).argmax(-1) == Yt).float().mean().item()) * 100.0
    return seed, out


def run_exp1_topo_shapes(seeds, epochs: int = 30, batch_size: int = 128, workers: int = 2):
    print("\n" + "=" * 108)
    print(f"EXP 1: 9x9 Topological Shape Vision — Trained ONLY on Clean Upright Shapes ({len(seeds)} seeds)")
    print("  Tested ZERO-SHOT on: Clean | Unseen Rot+Shift | Unseen Gap-Break+Rot | Heavy Noise (sigma=0.35)!")
    print("=" * 108, flush=True)

    _get_tda_lib()  # pre-compile C++ TDA shared library before forking workers
    sample = build_9x9_suite(5)
    regimes = ("clean", "rot_shift", "gap_warp", "heavy_noise")
    stats = {k: {"params": sum(p.numel() for p in m.parameters()), **{rg: [] for rg in regimes}}
             for k, m in sample.items()}

    tasks = [(s, epochs, batch_size) for s in seeds]
    if workers > 1 and len(seeds) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as ex:
            results = list(ex.map(_run_exp1_one_seed, tasks))
    else:
        results = [_run_exp1_one_seed(t) for t in tasks]

    for seed, out in results:
        for name in stats:
            for rg in regimes:
                stats[name][rg].append(out[name][rg])
        print(f"  [Seed {seed}] Rot+Shift: " + " | ".join(
            f"M{i+1}={out[k]['rot_shift']:.1f}%" for i, k in enumerate(stats)
        ) + "  ||  Gap+Rot: " + " | ".join(
            f"M{i+1}={out[k]['gap_warp']:.1f}%" for i, k in enumerate(stats)
        ), flush=True)

    print(f"\n{'Model (Equal ~14K Params, Trained Clean ONLY)':<36} | {'Params':>6} | {'Clean':>10} | {'Rot+Shift':>12} | {'Gap+Rot':>12} | {'Noise0.35':>12}", flush=True)
    print("-" * 108, flush=True)
    for name, r in stats.items():
        print(
            f"{name:<36} | {r['params']:>6} | "
            f"{np.mean(r['clean']):>5.1f}±{np.std(r['clean']):>3.1f}% | "
            f"{np.mean(r['rot_shift']):>5.1f}±{np.std(r['rot_shift']):>4.1f}% | "
            f"{np.mean(r['gap_warp']):>5.1f}±{np.std(r['gap_warp']):>4.1f}% | "
            f"{np.mean(r['heavy_noise']):>5.1f}±{np.std(r['heavy_noise']):>4.1f}%",
            flush=True,
        )


# =====================================================================
#  4. EXP 2: REAL 8x8 HANDWRITTEN DIGITS (CLEAN vs OOD SHIFT/NOISE/ROT)
# =====================================================================
def _run_exp2_one_seed(args_tuple):
    seed, epochs, batch_size, X_all, y_all = args_tuple
    torch.set_num_threads(1)
    regimes = ("clean", "shift1", "noise045", "rot90")
    X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.20, random_state=seed, stratify=y_all)
    rng = np.random.default_rng(seed + 444)
    # Build OOD test sets (model NEVER saw shifts, noise, or rotations during training!)
    X_shift = np.stack([np.roll(np.roll(im, int(rng.choice([-1, 1])), axis=1), int(rng.choice([-1, 1])), axis=2) for im in X_te])
    X_noise = X_te + rng.normal(0.0, 0.45, size=X_te.shape).astype(np.float32)
    X_rot = np.stack([np.rot90(im, k=int(rng.integers(1, 4)), axes=(1, 2)).copy() for im in X_te])
    tests = {
        "clean": torch.tensor(X_te),
        "shift1": torch.tensor(X_shift),
        "noise045": torch.tensor(X_noise),
        "rot90": torch.tensor(X_rot),
    }
    X_tr_t, y_tr_t, y_te_t = torch.tensor(X_tr), torch.tensor(y_tr), torch.tensor(y_te)

    torch.manual_seed(seed)
    models = build_9x9_suite(10)
    out = {}
    for name, m in models.items():
        torch.manual_seed(seed * 29 + 5)
        opt = torch.optim.AdamW(m.parameters(), lr=6e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        g_p = torch.Generator().manual_seed(seed * 11)
        m.train()
        for ep in range(epochs):
            perm = torch.randperm(len(y_tr_t), generator=g_p)
            for i in range(0, len(y_tr_t), batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad()
                F.cross_entropy(m(X_tr_t[idx]), y_tr_t[idx]).backward()
                opt.step()
            sched.step()
        m.eval()
        out[name] = {}
        with torch.no_grad():
            for rg in regimes:
                out[name][rg] = float((m(tests[rg]).argmax(-1) == y_te_t).float().mean().item()) * 100.0
    return seed, out


def run_exp2_digits_ood(seeds, epochs: int = 30, batch_size: int = 128, workers: int = 2):
    print("\n" + "=" * 108)
    print(f"EXP 2: Real 8x8 Handwritten Digits (Padded to 9x9, {len(seeds)} seeds) — Clean vs Unseen OOD Distortions!")
    print("=" * 108, flush=True)

    _get_tda_lib()  # pre-compile C++ TDA shared library before forking workers
    digits = load_digits()
    X_raw = digits.data.astype(np.float32).reshape(-1, 1, 8, 8) / 16.0
    # Center-pad 8x8 -> 9x9
    X_all = np.pad(X_raw, ((0, 0), (0, 0), (0, 1), (0, 1)), mode="constant")
    y_all = digits.target.astype(np.int64)

    sample = build_9x9_suite(10)
    regimes = ("clean", "shift1", "noise045", "rot90")
    stats = {k: {"params": sum(p.numel() for p in m.parameters()), **{rg: [] for rg in regimes}}
             for k, m in sample.items()}

    tasks = [(s, epochs, batch_size, X_all, y_all) for s in seeds]
    if workers > 1 and len(seeds) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(workers, len(seeds))) as ex:
            results = list(ex.map(_run_exp2_one_seed, tasks))
    else:
        results = [_run_exp2_one_seed(t) for t in tasks]

    for seed, out in results:
        for name in stats:
            for rg in regimes:
                stats[name][rg].append(out[name][rg])
        print(f"  [Seed {seed}] Clean: " + " | ".join(
            f"M{i+1}={out[k]['clean']:.1f}%" for i, k in enumerate(stats)
        ) + "  ||  Rot90: " + " | ".join(
            f"M{i+1}={out[k]['rot90']:.1f}%" for i, k in enumerate(stats)
        ), flush=True)

    print(f"\n{'Model (Equal ~14K Params, Real Digits)':<36} | {'Params':>6} | {'Clean':>11} | {'Shift±1':>11} | {'Noise0.45':>11} | {'UnseenRot':>11}", flush=True)
    print("-" * 108, flush=True)
    for name, r in stats.items():
        print(
            f"{name:<36} | {r['params']:>6} | "
            f"{np.mean(r['clean']):>5.1f}±{np.std(r['clean']):>4.1f}% | "
            f"{np.mean(r['shift1']):>5.1f}±{np.std(r['shift1']):>4.1f}% | "
            f"{np.mean(r['noise045']):>5.1f}±{np.std(r['noise045']):>4.1f}% | "
            f"{np.mean(r['rot90']):>5.1f}±{np.std(r['rot90']):>4.1f}%",
            flush=True,
        )


# =====================================================================
#  5. EXP 3: COMPILED C++ (-O3) SCALING AUDIT (9x9 -> 1024x1024 -> 8K!)
# =====================================================================
CPP_SCALE_SRC = r"""
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <vector>

struct Quat { float w, x, y, z; };

static inline Quat qmul(const Quat& a, const Quat& b) {
    return {
        a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
        a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
        a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
        a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w
    };
}
static inline Quat qconj(const Quat& a) { return {a.w, -a.x, -a.y, -a.z}; }

int main() {
    int sizes[] = {9, 64, 256, 1024};
    printf("%-10s | %-10s | %-12s | %-12s | %-12s | %-10s\n",
           "Grid", "Nodes", "1-Tick(ms)", "Plaquette(ms)", "H0-TDA(ms)", "RAM(MB)");
    printf("-------------------------------------------------------------------------------\n");
    for (int S : sizes) {
        int N = S * S;
        std::vector<Quat> q(N), qn(N);
        for (int i = 0; i < N; ++i) {
            float a = 0.37f * std::sin(float(i) * 1.13f);
            float b = 0.29f * std::cos(float(i) * 0.71f);
            float c = 0.21f * std::sin(float(i) * 2.31f + 0.5f);
            float inv = 1.0f / std::sqrt(1.0f + a*a + b*b + c*c);
            q[i] = {inv, a*inv, b*inv, c*inv};
        }
        std::vector<float> curv(N, 0.0f);
        int iters = (S <= 64) ? 500 : (S <= 256 ? 40 : 4);
        volatile float sink = 0.0f;

        auto t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int r = 0; r < S; ++r) {
                int ru = (r > 0) ? r - 1 : 0;
                int rd = (r + 1 < S) ? r + 1 : S - 1;
                for (int c = 0; c < S; ++c) {
                    int cl = (c > 0) ? c - 1 : 0;
                    int cr = (c + 1 < S) ? c + 1 : S - 1;
                    Quat cur = q[r*S + c];
                    Quat acc = {0.5f * cur.w, 0.5f * cur.x, 0.5f * cur.y, 0.5f * cur.z};
                    Quat nbs[4] = {q[ru*S+c], q[rd*S+c], q[r*S+cl], q[r*S+cr]};
                    for (int k = 0; k < 4; ++k) {
                        float d = cur.w*nbs[k].w + cur.x*nbs[k].x + cur.y*nbs[k].y + cur.z*nbs[k].z;
                        float s = (d >= 0.0f) ? 0.125f : -0.125f;
                        acc.w += s * nbs[k].w; acc.x += s * nbs[k].x;
                        acc.y += s * nbs[k].y; acc.z += s * nbs[k].z;
                    }
                    float inv = 1.0f / std::sqrt(acc.w*acc.w + acc.x*acc.x + acc.y*acc.y + acc.z*acc.z + 1e-12f);
                    qn[r*S + c] = {acc.w*inv, acc.x*inv, acc.y*inv, acc.z*inv};
                }
            }
            std::swap(q, qn);
            sink += q[0].w;
        }
        double ms_tick = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / iters;

        t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            for (int r = 0; r < S - 1; ++r) {
                for (int c = 0; c < S - 1; ++c) {
                    Quat q00 = q[r*S+c], q01 = q[r*S+c+1], q11 = q[(r+1)*S+c+1], q10 = q[(r+1)*S+c];
                    Quat WA = qmul(qmul(q00, qconj(q01)), qmul(q11, qconj(q10)));
                    Quat WB = qmul(qmul(q01, qconj(q11)), qmul(q10, qconj(q00)));
                    curv[r*S + c] = 0.5f * ((1.0f - std::fabs(WA.w)) + (1.0f - std::fabs(WB.w)));
                }
            }
            sink += curv[0];
        }
        double ms_plaq = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / iters;

        // Union-Find H_0 persistence timing (1 sort + linear DSU)
        std::vector<int> ord(N), par(N);
        std::vector<unsigned char> act(N);
        int tda_it = (S <= 64) ? 200 : (S <= 256 ? 10 : 2);
        t0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < tda_it; ++it) {
            std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) { return curv[a] < curv[b]; });
            std::iota(par.begin(), par.end(), 0);
            std::fill(act.begin(), act.end(), 0);
            int merges = 0;
            for (int idx : ord) {
                act[idx] = 1;
                int r = idx / S, c = idx % S;
                int nbs[4] = {(r>0)?idx-S:-1, (r+1<S)?idx+S:-1, (c>0)?idx-1:-1, (c+1<S)?idx+1:-1};
                int best = idx;
                for (int ni : nbs) {
                    if (ni >= 0 && act[ni]) {
                        int x = ni;
                        while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
                        if (x != best) { par[x] = best; ++merges; }
                    }
                }
            }
            sink += (float)merges;
        }
        double ms_tda = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count() / tda_it;
        double ram_mb = (double(N) * (2 * sizeof(Quat) + sizeof(float))) / (1024.0 * 1024.0);
        printf("%dx%-6d | %-10d | %12.4f | %13.4f | %10.4f | %10.2f\n",
               S, S, N, ms_tick, ms_plaq, ms_tda, ram_mb);
    }
    return 0;
}
"""


def run_exp3_cpp_scaling():
    print("\n" + "=" * 92)
    print("EXP 3: Compiled C++ (-O3 -march=native) Grid Scaling Audit (9x9 -> 1024x1024, 1 Thread)")
    print("=" * 92, flush=True)
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "scale_dodec.cpp")
        exe = os.path.join(td, "scale_dodec")
        with open(src, "w") as f:
            f.write(CPP_SCALE_SRC)
        subprocess.check_call(["g++", "-O3", "-march=native", src, "-o", exe])
        out = subprocess.check_output([exe], text=True)
        print(out.strip(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--only", type=str, default="all", choices=["all", "exp0", "exp1", "exp2", "exp3"])
    args = parser.parse_args()

    torch.set_num_threads(1)
    seeds = [42 + i for i in range(args.seeds)]
    if args.only in ("all", "exp0"):
        verify_cubical_tda()
    if args.only in ("all", "exp3"):
        run_exp3_cpp_scaling()
    if args.only in ("all", "exp1"):
        run_exp1_topo_shapes(seeds=seeds, epochs=args.epochs, batch_size=args.batch_size, workers=args.workers)
    if args.only in ("all", "exp2"):
        run_exp2_digits_ood(seeds=seeds, epochs=args.epochs, batch_size=args.batch_size, workers=args.workers)


if __name__ == "__main__":
    main()
