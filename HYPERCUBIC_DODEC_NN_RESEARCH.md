# Hypercubic Dodec Neural Networks: Testing All 3 Paths Against Strict Equal-Parameter Controls

**Project:** `5D-Memory` — Architectural Exploration of Hypercubic-Dodecahedral Neural Networks (`Q_k □ D_20`)  
**Date:** November 30, 2026  
**Premise:** Dense `N × N` 2D weight matrices cost `O(N²)` parameters and compute, whereas biological brains rely on sparse small-world 3D graphs, multi-step settling, and local learning. We designed and tested **three distinct Hypercubic-Dodec NN architectures & non-standard training paradigms** (`Q_k □ D_20`, width `N = 2^k × 20`, degree `k + 3`, diameter `k + 5`) under a strict **Day-1 Honesty Rule**: every experiment compares `Hypercube × Dodec-20` at **strictly equal total parameter count** against:
1. **`Dense-2D`** (standard 2D matrix NN, scaled to equal params),
2. **`2D-Grid`** (classic slow-settling 2D torus lattice),
3. **`Pure-Hypercube` (`Q_m` Butterfly)** (zero dodecahedron!),
4. **`Monarch` Block-Factorized** (Tri Dao et al., 2022 — modern structured-matrix baseline, Path B), and
5. **`Hypercube × Random-3-Regular-20` (`Q_k □ R_20`)** (**100% identical** width, degree, parameter count, and FLOPs — swapping *only* the dodecahedron for a random connected 3-regular graph!).

---

## Executive Summary & Final Honest Verdict

> [!IMPORTANT]
> **Our experiments cleanly split "Hypercubic Dodec NN" into two opposite verdicts:**
> 1. **What GENUINELY WORKED (Wide `O(N log N)` / Structured Mixing vs. Narrow `N × N` Dense Matrices):**
>    - In **Path A (100% Local Non-Backprop Equilibrium Propagation, Full-Port, 5 seeds)**, spending parameters on a wider sparse neuron mesh (`N=160`) instead of an all-to-all `N²` matrix (`N=101`) beat `Dense-2D` on **`5/5` seeds (`+1.28%` damped, `+1.89%` undamped)**, reaching `98.5%` on 8×8 Digits (within `0.3%` of Backprop `98.8%` with **zero backprop**!).
>    - In **Path B (Real English `TinyStories` Causal LM, 3 seeds, strictly equal `~68.7K` total params)**, ultra-wide structured mixers — **`Monarch (8×20, d=160)` (`2.2934 BPB`)** and **`Pure-Hypercube Q_7 (d=128)` (`2.2969 BPB`)** — **beat narrow full-rank `Dense-2D (d=62)` (`2.3158 BPB`) on `3/3` seeds** with **`3×` fewer mixer MACs**.
>    - In **Path B `Exp B3` (Compiled C++ `-O3` CPU)**, tensor-structured `O(N log N)` Hypercube × Graph mixing achieved real **`15.2×` (`N=320`) to `125.6×` (`N=2560`) CPU speedups** over dense `N × N` matrices (and `5.8×` faster than `Monarch` at `N=2560`), matching its parameter compression ratio `1:1`.
> 2. **What FAILED (The Dodecahedron Factor `Dodec-20` & Weight-Shared Fixed-Point Thinking Meshes):**
>    - **Zero unique dodecahedron advantage across all 3 paths:** `Hypercube × Dodec-20` **lost `0/3` seeds** to `Monarch`, `Pure-Hypercube`, AND `Hypercube × Rand3Reg-20` on `TinyStories` LM (`2.3145` vs `2.2934 / 2.2969 / 2.3051 BPB`), **finished last (`0/4`)** under non-backprop local layer-wise training (`96.75%` vs `Monarch 97.85%`), **statistically tied** `Hypercube × Rand3Reg-20` across every Equilibrium Propagation benchmark (`+0.06%` full-port, `+0.86%` 3-hop), and **rang MORE (`0.147` vs `0.085`)** than bipartite `Pure-Hypercube` under undamped inhibitory dynamics (falsifying the girth-5 ringing hypothesis).
>    - **Path C (Tiny ~3.0K-Param Weight-Shared Phantom DEQ Thinking Mesh) decisively failed:** `Dense-2D MLP` (`97.69%` Digits, `79.95%` Distant 4-Pair XOR) and `Dense-2D DEQ` (`96.57%` Digits) crushed every weight-shared mesh (`60.2%–70.7%` Digits, `6.3%–12.6%` XOR), with `Hypercube × Dodec-20` (`60.19%`) and its exact `A₅` chiral cyclic variant (`59.54%`) trailing `2D-Grid`, `Pure-Hypercube`, and `Rand3Reg`.

```mermaid
flowchart TD
    Root["Hypercubic Dodec NN (Q_k □ D_20)<br/>3 Paths · Equal-Param Steelman Controls"]
    Root --> PA["Path A: Local Non-Backprop<br/>Centered Equilibrium Propagation"]
    Root --> PB["Path B: Ultra-Wide O(N log N)<br/>Structured Mixing Layers"]
    Root --> PC["Path C: ~3.0K-Param Weight-Shared<br/>Phantom DEQ Thinking Mesh"]

    PA --> PA1["WIDE SPARSE WINS Full-Port EP:<br/>98.5% vs Dense-2D 97.2% (5/5, 0 backprop)"]
    PA --> PA2["DODEC FAILS TO SEPARATE:<br/>Ties Rand3Reg (98.4%), rings MORE (0.147 vs 0.085),<br/>loses to 1-hop Dense on 3-hop & XOR"]

    PB --> PB1["WIDE STRUCTURED WINS LM & C++:<br/>Monarch (2.293) & Pure-Hypercube (2.297)<br/>beat narrow Dense (2.316) · 15x-126x C++ speedup"]
    PB --> PB2["DODEC HURTS vs CONTROLS:<br/>Diameter-5 bottleneck loses 0/3 to Monarch,<br/>Pure-Hypercube, and Rand3Reg (2.305)"]

    PC --> PC1["FALSIFIED ACROSS ALL MESHES:<br/>Dense-2D MLP (97.7% / 80.0% XOR) crushes<br/>all weight-shared DEQ meshes (60-71% / 6-13%)"]
```

---

## 1. Path A: Brain-Like Non-Backprop Centered Equilibrium Propagation

**Script:** [`benchmark_hyperdodec_pathA_eqprop.py`](./benchmark_hyperdodec_pathA_eqprop.py)

We implemented exact **Centered (Symmetric) Equilibrium Propagation** (Laborieux et al., ICLR 2021): free relaxation (`β = 0`), positive nudge (`+β`), negative nudge (`-β`), and **100% local contrastive Hebbian edge updates** (`ΔW_ij ∝ (s_i⁺ s_j⁺ - s_i⁻ s_j⁻) / (2β)` — **zero backprop / zero autograd**).

### 1.1 Exp A0: Mathematical Verification (Local EP vs. Exact Autograd BPTT)
Verified on an 80-node (`Q_2 □ D_20`) minicolumn mesh (`T_free = 120`, `T_nudge = 100`, `β = 0.01`, free residual `||dh|| = 2.60e-7`):
- `W_hh (mesh)`: `cos(EP, BPTT) = 0.999996`, `norm_ratio = 0.9989`
- `W_in (port)`: `cos(EP, BPTT) = 1.000000`, `norm_ratio = 0.9984`
- `W_hy (out)`:  `cos(EP, BPTT) = 0.999948`, `norm_ratio = 0.9963`
- `b_h / b_y`:   `cos(EP, BPTT) = 0.999999 / 1.000000`, `norm_ratio = 0.9996 / 0.9999`

### 1.2 Exp A1: Pure Scalar Synchronous Settling & Bipartite Ringing Test (`c = 1`, 20 random draws)
Testing whether `Dodec-20`'s girth-5 odd pentagons damp synchronous (`α = 1.0`) inhibitory ringing vs. bipartite `Pure-Hypercube`:

| Topology (`c = 1`, zero self-loops) | `N` | Deg | Diam | Bipartite? | SpecGap | Sync Osc (Inh, `α=1.0`) | Sync Osc (Mix, `α=1.0`) | Damped (Inh, `α=0.5`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `Pure-Hypercube (Q_7)` | 128 | 7 | 7 | YES | 2.000 | `0.08474` | `0.05395` | `0.00574` |
| `2D-Torus Grid (16×10)` | 160 | 4 | 13 | YES | 0.152 | `0.06417` | `0.04946` | `0.00277` |
| `Hypercube × Rand3Reg-20` | 160 | 6 | 8 | no | 0.520 | `0.08651` | **`0.04517`** | `0.00341` |
| `Hypercube × Dodec-20` | 160 | 6 | 8 | no | 0.764 | **`0.14714`** *(worse!)* | `0.05284` | **`0.00232`** |
| `Dense-2D Complete` | 40 | 39 | 1 | no | 40.000 | `1.36815` | `0.16380` | `0.00000` |

**Result:** **Bipartite ringing hypothesis FALSIFIED.** Because `Q_3 □ D_20` retains `Q_3`'s `-3` eigenvalue alongside `D_20`'s `-√5` (`λ_min = -5.236` vs `λ_max = +6.0`) with a sharper spectral gap (`0.764` vs `0.520`), undamped inhibitory dynamics concentrate energy into that alternating mode (`0.147` vs `0.085` on `Q_7`). Under `α = 0.5` damping, all sparse graphs settle tightly (`0.0023–0.0057`).

### 1.3 Exp A2 & A3: Real 8×8 Handwritten Digits (`5 Seeds`) & Multi-Hop Conjunctive XOR (`3 Seeds`), 100% Local EP

| Model (100% Local Centered EP, Zero Backprop) | Full-Port `α=0.5` (5s, `~12.5K`p) | Full-Port `α=1.0` (5s, `~12.5K`p) | 3-Hop Cortical Digits (5s, `~7.5K`p) | 3-Hop 3-Bit XOR (3s, chance `12.5%`) |
|---|---:|---:|---:|---:|
| `Dense-2D` *(1-hop, `N=101 / 99`)* | `97.22 ± 0.39%` | `96.67 ± 0.53%` | **`95.54 ± 1.24%`** | **`91.77 ± 5.41%`** |
| `2D-Grid` *(`N=160 / 630`, 3-hop)* | `98.28 ± 0.41%` | `98.33 ± 0.30%` | `81.40 ± 7.73%` | `16.40 ± 2.05%` |
| `Pure-Hypercube (Q_7)` *(`N=128 / 384`, 3-hop)* | `98.00 ± 0.48%` | `98.17 ± 0.84%` | `90.36 ± 2.17%` | `31.33 ± 7.44%` |
| `Hypercube × Rand3Reg-20` *(`N=160 / 480`, 3-hop)* | `98.44 ± 0.42%` | `98.33 ± 0.39%` | `91.92 ± 1.62%` | `33.77 ± 7.78%` |
| **`Hypercube × Dodec-20`** *(`N=160 / 480`, 3-hop)* | **`98.50 ± 0.42%`** | **`98.56 ± 0.48%`** | `92.78 ± 1.60%` | `41.10 ± 8.68%` |
| `[Ref] Backprop Dense MLP` *(equal params)* | `98.83 ± 0.32%` | `98.83 ± 0.32%` | `98.56 ± 0.37%` | `100.00 ± 0.00%` |

- **Paired Deltas (`Hypercube × Dodec` minus Control):**
  - Full-Port `α=0.5`: vs `Dense-2D` **`+1.28 ± 0.72%` (`5/5` wins!)**, vs `Rand3Reg` **`+0.06 ± 0.75%` (tie!)**, vs `2D-Grid` `+0.22 ± 0.75%` (tie).
  - Full-Port `α=1.0`: vs `Dense-2D` **`+1.89 ± 0.92%` (`5/5` wins!)**, vs `Rand3Reg` **`+0.22 ± 0.73%` (tie!)**.
  - 3-Hop Cortical Digits *(exact matched 3-hop sensory→motor separation across all sparse topologies — catching and eliminating a 7-hop vs 3-hop confound where `2D-Grid` had collapsed to `10.0%`)*: Hypercube topologies beat `2D-Grid` by `+9% to +11.4%`, `Dodec` vs `Rand3Reg` is a noise tie (`+0.86 ± 1.66%`, `2/5` wins, `2/5` ties, `1/5` loss), and 1-hop `Dense-2D` beats all 3-hop sparse EP meshes (`95.5%` vs `92.8%`) and crushes them on 3-bit XOR (`91.8%` vs `31–41%`) due to multi-hop EP nudge attenuation.

---

## 2. Path B: Ultra-Wide `O(N log N)` Structured Mixing Layers

**Script:** [`benchmark_hyperdodec_pathB_wide_mixer.py`](./benchmark_hyperdodec_pathB_wide_mixer.py)

We reshaped activations of width `N = 2^k × 20` into `(..., 2^k, 20)` and stacked local 3-regular 20-node graph hops (`4N` MACs) with exact `k`-axis `2 × 2` hypercube butterflies (`2kN` MACs) and `SiLU` nonlinearities between hops — comparing at **strictly equal total parameters** against narrow `Dense-2D`, wide bottleneck `Dense-2D`, `Pure-Hypercube` butterflies, `Monarch` block-factorized matrices, and `Hypercube × Rand3Reg-20`.

### 2.1 Exp B3: Real Compiled C++ (`-O3 -march=native`) Single-Thread CPU Scaling
| Width `N` | `Dense N×N` (µs) | `Monarch (C×20)` (µs) | **`Hypercube × Dodec` (µs)** | Speedup vs Dense | Param Ratio vs Dense |
|---:|---:|---:|---:|---:|---:|
| `320` | `144.71 µs` | `11.36 µs` | **`9.49 µs`** | **`15.2×`** | `20.0×` |
| `640` | `619.49 µs` | `34.66 µs` | **`19.28 µs`** | **`32.1×`** | `35.6×` |
| `1280` | `2,494.24 µs` | `114.56 µs` | **`38.67 µs`** | **`64.5×`** | `64.0×` |
| `2560` | `9,995.31 µs` | `461.64 µs` | **`79.57 µs`** | **`125.6×`** *(`5.8×` vs Monarch)* | `116.4×` |

*(Note: `Hypercube × Rand3Reg-20` executes the exact same memory access pattern and latency as `Hypercube × Dodec-20`; `Pure-Hypercube` butterflies scale with the same `O(N log N)` slope without the 20-node graph hops.)*

### 2.2 Exp B1: Real English Causal Language Modeling (`TinyStories`, `V=512`, 2-Layer `minGRU + Mixer`, 3 Seeds × 200 Steps, Strictly Equal `~68.7K` Total Params)
| Model (`d_emb = 48` shared, strictly equal total params) | Total Params | Mixer Params | Mixer MACs | Val NLL | **Val BPB (Lower = Better)** |
|---|---:|---:|---:|---:|---:|
| **4. `Monarch (8×20, d=160)`** *(Tri Dao et al. 2022)* | 67,456 | 10,560 | 8,960 | **`2.6045 ± 0.007`** | **`2.2934 ± 0.0060` (#1!)** |
| 2. `Dense-2D (Wide d=160, Bottleneck r=18)` | 69,732 | 12,836 | 11,520 | `2.6077 ± 0.023` | `2.2962 ± 0.0206` (#2) |
| **3. `Pure-Hypercube (Q_7 d=128, 3p)`** *(ZERO dodec!)* | 67,328 | 12,288 | 10,752 | `2.6084 ± 0.005` | **`2.2969 ± 0.0046` (#3)** |
| 5. `Hypercube × Rand3Reg-20 (d=160, 2p)` | 68,736 | 11,840 | 8,960 | `2.6177 ± 0.005` | `2.3051 ± 0.0041` (#4) |
| **6. `Hypercube × Dodec-20 (d=160, 2p)`** | **68,736** | **11,840** | **8,960** | `2.6284 ± 0.010` | **`2.3145 ± 0.0089` (#5 — `0/3` vs #1–#4!)** |
| 1. `Dense-2D (Narrow d=62, FFN=124)` | 69,340 | 31,496 | 30,752 | `2.6298 ± 0.008` | `2.3158 ± 0.0068` (#6) |

### 2.3 Exp B2: Non-Backprop Local Layer-Wise Training vs. End-to-End Backprop (8×8 Digits, `~63K` Equal Params, 4 Seeds `42..45`)
Each block optimizes only a frozen random readout probe (`stop-gradient` between layers — zero end-to-end backprop!):

| Model (3-Block Stack, Equal Total Params) | Total Params | **LOCAL (0 End-to-End BP) Acc** | End-to-End BP Acc |
|---|---:|---:|---:|
| **4. `Monarch (16×20, d=320)`** | 63,370 | **`97.85 ± 0.64%` (#1!)** | `98.15 ± 0.09%` |
| 1. `Dense-2D (Narrow d=128, h=66)` | 62,032 | `97.65 ± 0.34%` (#2) | `97.93 ± 0.65%` |
| 3. `Pure-Hypercube (Q_8 d=256, 3p)` | 60,682 | `97.28 ± 0.91%` (#3) | `97.95 ± 0.61%` |
| 5. `Hypercube × Rand3Reg-20 (d=320, 2p)` | 63,370 | `97.10 ± 0.97%` (#4) | `97.98 ± 0.46%` |
| 2. `Dense-2D (Wide d=320, r=19)` | 64,387 | `96.75 ± 1.18%` (#5) | `98.05 ± 0.77%` |
| **6. `Hypercube × Dodec-20 (d=320, 2p)`** | **63,370** | **`96.75 ± 0.29%` (Last — `0/4` vs Monarch!)** | `98.25 ± 0.50%` *(tie)* |

**Why `Dodec-20` Lost Path B:** On 20 nodes, a dodecahedron has **diameter 5**, so 2 degree-3 hops leave half the 20-vertex cluster unmixed; a random 3-regular expander (`Rand3Reg-20`, diameter 4) mixes faster and beats `Dodec-20` `3/3` on `TinyStories`, `Pure-Hypercube` has no local sparse bottleneck, and `Monarch (8×20)` performs an exact all-to-all `20×20` block mix for the **exact same `8,960` MACs** and wins `#1` on BOTH `TinyStories` LM and local layer-wise training!

---

## 3. Path C: Tiny-Param (~3.0K) Weight-Shared Fixed-Point "Thinking Mesh" (Phantom DEQ)

**Script:** [`benchmark_hyperdodec_pathC_thinking_mesh.py`](./benchmark_hyperdodec_pathC_thinking_mesh.py)

All 80 mesh nodes (`Q_2 □ D_20`, `c = 10` channels = `800` active activations) share a single tiny gated local cell (`~3,060` total parameters), run `T_free = 8` ticks under `torch.no_grad()` (`O(1)` memory) + `K_phantom = 2` implicit Phantom-DEQ gradient steps (Geng et al., NeurIPS 2021), and are tested across `T = 4, 10, 20, 40` thinking ticks. We also tested **`Hypercube × Dodec-Chiral`**, adding an exact `A₅`-rotation-invariant counter-clockwise cyclic bilinear product around each vertex's outward normal (impossible on unoriented random 3-regular graphs).

### 3.1 Exp C1 (Real 8×8 Digits, `~3.06K` Params, 3 Seeds) & Exp C2 (Distant 4-Pair XOR, 16 Classes, Chance `6.25%`, `~3.21K` Params, 3 Seeds)

| Model (`~3.0K–3.2K` Total Params, Phantom DEQ) | Params (C1) | **C1 Digits `T=10`** | C1 `T=40` (`\|\|ds\|\|40`) | **C2 Distant XOR `T=10`** | C2 `T=40` (`\|\|ds\|\|40`) |
|---|---:|---:|---:|---:|---:|
| **1. `Dense-2D MLP` *(1-step, H=29)*** | 3,055 | **`97.69 ± 0.26%`** | `97.69%` *(0.000)* | **`79.95 ± 4.34%`** | **`79.95%`** *(0.000)* |
| **2. `Dense-2D DEQ` *(dim=24)*** | 3,058 | **`96.57 ± 0.80%`** | **`95.65%`** *(0.0057)* | `19.53 ± 6.11%` | `18.10%` *(0.0109)* |
| 3. `2D-Grid DEQ` *(10×8, 800 act)* | 3,060 | `70.65 ± 8.34%` | `41.48%` *(0.0012)* | `6.25 ± 0.57%` | `6.32%` *(0.0007)* |
| 4. `Pure-Hypercube DEQ` *(Q_6, 640 act)* | 3,091 | `66.94 ± 8.62%` | `61.02%` *(0.0007)* | `12.63 ± 1.43%` | `11.52%` *(0.0036)* |
| 5. `Hypercube × Rand3Reg DEQ` *(800 act)* | 3,060 | `67.96 ± 2.27%` | `48.61%` *(0.0010)* | `6.84 ± 0.55%` | `7.68%` *(0.0009)* |
| **6. `Hypercube × Dodec-20 DEQ` *(800 act)*** | 3,060 | **`60.19 ± 10.00%`** | `53.61%` *(0.0009)* | **`7.03 ± 0.97%`** | `6.71%` *(0.0009)* |
| 7. `Hypercube × Dodec-Chiral` *(A₅ cyclic)* | 3,028 | `59.54 ± 6.45%` | `49.26%` *(0.0014)* | `7.88 ± 2.06%` | `7.75%` *(0.0012)* |

**Result:** **Path C decisively falsified.** At `~3K` parameters, `Dense-2D MLP` (`97.7%` Digits / `80.0%` XOR) and `Dense-2D DEQ` (`96.6%` Digits) crush every weight-shared mesh by 26–73 percentage points (`0/3` wins for `Hypercube × Dodec-20` vs `Dense-2D MLP`, `Dense-2D DEQ`, `2D-Grid`, and `Pure-Hypercube`). Weight-sharing across space starves feature specialization relative to 1-step dense templates, Phantom-DEQ gradients struggle to assign credit across multi-hop XOR, and extra test-time ticks (`T=10 → 40`) degrade rather than improve mesh accuracy.

---

## 4. Cardputer `≤ 1M` Synthesis: Formalizing Real Advantages for `Pip-Cardputer` (ESP32-S3)

**Script:** [`benchmark_cardputer_1m_synthesis.py`](./benchmark_cardputer_1m_synthesis.py)

Bringing together every lesson across all studies — **real `Pip` `T5` (`1.60 b/w`) `minGRU + mid-body SWA`**, **Path B `Monarch-T5`**, **Path C fixed global `2×` looping**, **Pillar 1 non-abelian `SU(2)` quaternion parallel-scan recurrence (`max_err = 2.38e-7` vs sequential)**, **Pillar 3 `4D 600-Cell` zero-calibration PTQ**, plus a **2D abelian `Complex-U(1)` steelman control** — we ran a head-to-head `~0.5–0.6M`-parameter showdown at **strictly equal packed body Flash (`~114 KB`)** on real English `TinyStories` (`V=512`, `3` seeds `42, 108, 777` × `240` steps × `B=16 × T=64`) and non-abelian `S₃` 3-cup state tracking (`3` seeds).

### 4.1 Real English `TinyStories` LM Showdown (`~0.6M` Params, Strictly Equal `~114 KB` Packed Flash, 3 Seeds)
| Model (`d_emb = 128` shared tied head, 3 Seeds `42, 108, 777`) | Tot Params | Body Flash | Flash Rd/tok | RAM | **Val PPL** | **Val BPB (Lower = Better)** | vs `Pip-Base` |
|---|---:|---:|---:|---|---:|---:|---:|
| **`A1. Pip-ComplexU1-T5` *(2D Abelian `U(1)` + `minGRU`, `1×` speed!)*** | 601K | **115.3 KB** | **112.5 KB** *(`1.0×`)* | **`O(1)`** | **`7.90 ± 0.07`** | **`1.6698 ± 0.0073` (#1 @ 1×!)** | **`3/3` (`-0.25 PPL`!)** |
| **`4. Pip-Looped2x-T5` *(Global 2× Loop, `d=144`, `2×` Flash reads)*** | 586K | **111.1 KB** | `208.7 KB` *(`2.0×`)* | **`O(1)`** | **`7.93 ± 0.16`** | **`1.6719 ± 0.0162`** | `2/3` (`-0.22 PPL`) |
| `A2. Pip-Looped2x-QuatSU2-T5` *(Seeds `42, 108`)* | 577K | **109.6 KB** | `205.7 KB` *(`2.0×`)* | `O(1)` | `7.77 ± 0.18` *(2s)* | `1.6559 ± 0.0184` *(2s)* | `2/2` (`-0.43 PPL`) |
| **`5. Pip-QuatSU2-T5` *(4D Non-Abelian `SU(2)` + `minGRU`, `1×` speed!)*** | 592K | **113.6 KB** | **110.9 KB** *(`1.0×`)* | **`O(1)`** | **`8.02 ± 0.12`** | **`1.6816 ± 0.0124` (#2 @ 1×!)** | **`3/3` (`-0.13 PPL`!)** |
| `6. Pip-FP32 Uncompressed Ref` *(smaller 501K body)* | 501K | *(1,748 KB)* | — | `O(1)` | `8.00 ± 0.13` | `1.6801 ± 0.0134` | — |
| **`2. Pip-Baseline-T5` *(Real `Pip-Cardputer` Production Arch)*** | 603K | 115.8 KB | 113.0 KB *(`1.0×`)* | `O(1)` | **`8.15 ± 0.11`** | **`1.6942 ± 0.0110`** | *(baseline)* |
| `6c. 600Cell-2I-PTQ` *(Zero-Train PTQ of #6, `10.14 dB`)* | 501K | 116.5 KB | 112.5 KB *(`1.0×`)* | `O(1)` | `8.37 ± 0.17` | `1.7162 ± 0.0163` | `1/3` *(beats Lloyd `3/3`)* |
| `6b. LloydMax-2b-PTQ` *(Zero-Train PTQ of #6, `9.37 dB`)* | 501K | 112.5 KB | 112.5 KB *(`1.0×`)* | `O(1)` | `8.45 ± 0.15` | `1.7240 ± 0.0145` | `0/3` |
| `3. Pip-MonarchFFN-Wide-T5` *(`d=160`, `8×20` Monarch FFN)* | 563K | 111.1 KB | 107.7 KB *(`1.0×`)* | `O(1)` | `8.64 ± 0.13` | `1.7415 ± 0.0120` | `0/3` *(fails in T5!)* |
| `6a. T5-Ternary-PTQ` *(Zero-Train PTQ of #6, `6.77 dB`)* | 501K | 91.0 KB | 91.0 KB | `O(1)` | `9.12 ± 0.14` | `1.7858 ± 0.0125` | `0/3` |
| `1. Transformer-T5` *(RoPE Full Causal Attn, `L=3, d=128`)* | 598K | 113.5 KB | 111.8 KB | `O(T) KV` | **`10.99 ± 0.15`** | **`1.9368 ± 0.0105`** | `0/3` (`+2.84 PPL`!) |

### 4.2 Non-Abelian `S₃` 3-Cup State-Tracking Stress Test (`T5` Ternary QAT, Trained ONLY on `L=16`, 3 Seeds)
| Model (`L=2` Pure Recurrence / Attention, No SWA) | `L = 16` All | `L = 64` All |
|---|---:|---:|
| `1. Pip minGRU` *(Positive-Real Abelian Diagonal)* | `35.4 ± 0.5%` | `21.4 ± 0.3%` |
| `2. Pip Monarch-minGRU` *(Positive-Real Abelian)* | `31.9 ± 0.9%` | `20.3 ± 0.1%` |
| `3. Transformer-RoPE` *(Causal Self-Attention)* | `30.9 ± 0.2%` | `20.2 ± 0.1%` |
| `4. Pip Quat-SU(2) Hybrid` *(50% 4D Quaternion)* | **`50.5 ± 0.5%`** | `25.9 ± 2.4%` |
| **`5. Pip Pure-Quat-SU(2)`** *(100% 4D Quaternion)* | **`53.2 ± 1.9%`** | `29.0 ± 4.5%` |
| **`A1. Pip Pure-Complex-U(1)`** *(100% 2D Complex Phase)* | **`51.0 ± 1.6%`** | **`33.0 ± 5.5%`** |

### 4.3 Key Architectural Findings for `Pip-Cardputer`
1. **Free-Lunch Upgrade Discovered (`Pip-ComplexU1-T5` & `Pip-QuatSU2-T5`):** `Pip`'s positive-real `minGRU` (`a_t ∈ (0,1), g_t > 0`) cannot perform signed or rotational state transitions. Replacing half of `minGRU` channels with **4D `SU(2)` quaternions** beat `Pip-Baseline-T5` `3/3` seeds (`8.02` vs `8.15 PPL`, smaller Flash, `1.0×` speed) — and our steelman **`2D Complex-U(1)`** control proved even stronger AND simpler (**`7.90 PPL`, `-0.25 PPL` on `3/3` seeds, `1.0×` Flash reads, `0` extra state RAM, `< 0.1 ms/tok` extra ESP32-S3 compute**)!
2. **`Monarch-FFN` Fails Inside `T5` Ternary QAT:** Unlike FP32 Path B, splitting FFN matrices into small `8×8` and `20×20` ternary blocks suffers severe per-row quantization noise (`8.64` vs `8.15 PPL`, `0/3`). Keep dense FFN rows for `T5`!
3. **Global `2×` Looping Trades Speed for Quality:** `Pip-Looped2x-T5` (`7.93 PPL`) and `Pip-Looped2x-QuatSU2-T5` (`7.77 PPL`, `7.59` on Seed 42) deliver the lowest perplexity per Flash byte, at `2×` Flash reads/token (`0.5×` tok/s).
4. **Honest Verdict on Dodec:** The 20-vertex dodecahedron graph offers no advantage in general NNs, **but** investigating its 4D quaternion double cover (`SU(2) / 2I`) led directly to two practical deliverables: **(a)** rotational `U(1)` / `SU(2)` channels for `Pip minGRU` (`-0.25 PPL` free lunch at `1.0×` speed), and **(b)** `4D 600-Cell` zero-calibration `2.00 b/w` PTQ (`10.14 dB`, beats `Lloyd-Max` `3/3` seeds).

---

## 5. Full Dodecahedron CW 2-Complex: Coupling Vertices (`20`) + Edges (`30`) + Faces (`12`) = `62` Cells

**Script:** [`benchmark_dodec_hodge_vef.py`](./benchmark_dodec_hodge_vef.py)

Unlike Paths A–C (which used only the 20 vertices as an undirected 1D graph), we built an exact **Discrete Exterior Calculus / Cellular Hodge Neural Network** carrying coupled states on all three topological dimensions simultaneously — **20 vertices (`0-cochains`)**, **30 oriented edges (`1-cochains`)**, and **12 oriented pentagonal faces (`2-cochains`)** — linked by exact boundary/coboundary operators verified at startup (`V - E + F = 2`, exact `B₁ @ B₂ == 0`, Hodge ranks `19 / 19+11=30 / 11`, and effective vertex-to-vertex diameter shrinking **`5 → 3`** via the 12 pentagonal faces).

Controls at strictly equal parameters included **`Dense-2D`**, **`Monarch`**, **`Vertex-Only Dodec (20V)`**, and a matched **`Random 2-Complex (20V + 30E + 12F)`** also satisfying exact `B₁ @ B₂ == 0` with zero dodecahedral geometry.

### 5.1 Spherical Vector Fields & Chiral Vortices on `S²` (`Exp 1`, 6 Classes, 5 Seeds, `~15.5K` Params) vs. General Tasks (`Exp 2` Digits & `Exp 3` `TinyStories` LM)

| Model (Strictly Equal Params per Benchmark) | **Exp 1A: `S²` Flows + Unseen 3D `SO(3)` Rots** (`~15.5K`, 5s) | Exp 1B: `S²` Flows Fixed Orient (`~15.5K`, 5s) | Exp 2: 8×8 Digits (`~33K`, 5s) | **Exp 3: `TinyStories` LM BPB** (`~69K`, 3s, lower=better) |
|---|---:|---:|---:|---:|
| `1. Dense-2D` *(MLP / Narrow FFN)* | `77.83 ± 1.86%` | **`97.33 ± 1.20%`** | `98.11 ± 0.37%` | `2.3158 ± 0.0068` (#5) |
| `2. Monarch` *(Structured Block)* | — | — | `98.28 ± 0.62%` | `2.2955 ± 0.0248` (#2) |
| `3. Vertex-Only Dodec (20V)` | `49.83 ± 0.36%` *(curl-blind!)* | `49.67 ± 1.11%` | `98.17 ± 0.74%` | `2.2983 ± 0.0074` (#3) |
| `4. Random 2-Complex Hodge (20V+30E+12F)` | `65.29 ± 0.90%` | `91.63 ± 2.04%` | `98.33 ± 0.30%` | **`2.2941 ± 0.0027` (#1!)** |
| **`5. Dodec Hodge-VEF (20V+30E+12F)`** | **`91.83 ± 1.17%` (#1!)** | `94.17 ± 0.83%` | `98.44 ± 0.45%` *(tie)* | `2.3048 ± 0.0060` (#4, `0/3` vs Rand) |

**Honest Verdict on `20V + 30E + 12F` Hodge-VEF:**
- **Massive genuine win on `S²` vector fields & chiral vortices (`Exp 1A`):** Coupling all three dimensions (`V + E + F`) produces a **`+42.0%` leap** over vertex-only Dodec (`91.83%` vs `49.83%`), **`+26.5%`** over the exact-`B₁B₂=0` `Random 2-Complex` (`65.29%`), and **`+14.0%`** over `Dense-2D MLP` (`77.83%`) under unseen 3D `SO(3)` rotations — because oriented pentagonal curls (`B₂ᵀ x₁`) natively distinguish CW vs. CCW vortices and preserve icosahedral rotational equivariance.
- **No advantage on general non-spherical data (`Exp 2` & `Exp 3`):** On 8×8 Digits all 5 models tie within `0.33%`, and on real English `TinyStories` LM **`Random 2-Complex Hodge` (`2.2941 BPB`) beats `Dodec Hodge-VEF` (`2.3048 BPB`) on `3/3` seeds** at 100% identical parameter count (`69,960`) because non-local random cycle faces mix more globally than local 5-edge pentagons.

---

## 6. `9 × 9` Dodecahedron-Node Grid → Resting Phase → Mountain-Range Topology (`H₀ + H₁` TDA)

**Script:** [`benchmark_dodec_9x9_mountain_tda.py`](./benchmark_dodec_9x9_mountain_tda.py)

We tested a completely different readout paradigm: arrange `81` dodecahedron nodes on a flat `9 × 9` grid, let the input switch each node's `SU(2)` orientation, relax the sheet for `T = 6` isotropic 4-neighbor ticks into a resting phase `q*`, extract three strictly `D₄`-equivariant geometric heightmaps (**domain-wall frustration**, **symmetrized `2×2` non-abelian Wilson-loop plaquette curvature `0.5((1-|W_A.w|) + (1-|W_B.w|))`**, and **alignment potential**), and read the **entire resting grid like a mountain range** via exact differentiable **2D Cubical Persistent Homology (`H₀` peaks/valleys + `H₁` rings/loops via Alexander duality)** compiled in C++ (`-O3 -march=native`) with exact autograd through birth/death coordinates.

### Verification (`Exp 0`) & Strict Parameter/Symmetry Parity
- **Exact `H₀ + H₁` Betti verification** on 5 canonical `9×9` test shapes (`1_peak: 0`, `2_peaks: 0`, `1_ring: 1`, `figure_8: 2`, `broken_C: 0`), `Rot90 err = 0.00e+00`, `Autograd = OK`.
- **Exact `D₄` symmetry** (all 8 square rotations & flips) verified on untrained weights: `Raw-Pixel TDA` (`Rot90 = 2.98e-8`), `Scalar 9x9 Sheet + TDA` (`1.27e-7`), and `Dodec 9x9 Sheet (SU2) + TDA` (`1.19e-7`).
- All 5 models sit at strictly equal `~13.6K–14.8K` parameter budgets (`Dodec 9x9` has the fewest params in both vision tasks).

### `Exp 1` (`9 × 9` Topological Shapes, 5 Classes, Clean-Only Training, 5 Seeds) & `Exp 2` (Real `8×8 → 9×9` Digits, 5 Seeds)

| Model (`~14K` Equal Params, Trained Clean ONLY) | **Exp 1 Clean** | **Exp 1 `Rot+Shift`** | **Exp 1 `Gap+Rot`** | **Exp 1 `Noise0.35`** | **Exp 2 Clean** | **Exp 2 `Shift±1`** | **Exp 2 `Noise0.45`** | **Exp 2 `UnseenRot`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1. Standard 2D CNN (No TDA)` (`13.8K / 14.0K`) | `100.0 ± 0.0%` | `84.1 ± 1.4%` | `86.1 ± 0.9%` | **`91.5 ± 3.5%`** | **`97.9 ± 0.5%`** | **`77.6 ± 4.7%`** | **`50.7 ± 3.2%`** | `18.0 ± 4.3%` |
| `2. Raw-Pixel TDA (No 9x9 Sheet)` (`14.5K / 14.8K`) | `100.0 ± 0.0%` | **`97.3 ± 2.2%`** | `80.1 ± 3.8%` | `48.6 ± 8.4%` | `78.2 ± 2.7%` | `45.1 ± 1.7%` | `15.1 ± 2.4%` | `78.2 ± 2.7%` |
| **`3. Scalar 9x9 Sheet + TDA (0 Dodec)`** (`13.8K / 13.9K`) | `100.0 ± 0.0%` | `92.3 ± 4.7%` | **`91.1 ± 4.0%`** | `78.1 ± 9.3%` | `83.6 ± 4.9%` | `30.9 ± 8.0%` | `21.7 ± 5.2%` | **`83.6 ± 4.9%`** |
| `4. Dodec 9x9 Sheet (SU2) + TDA` (`13.6K / 13.8K`) | `100.0 ± 0.0%` | `90.5 ± 7.6%` | `89.0 ± 4.2%` | `67.1 ± 14.9%` | `80.6 ± 3.6%` | `37.3 ± 2.6%` | `13.2 ± 0.5%` | `80.6 ± 3.6%` |
| `5. Hybrid CNN + Dodec-9x9 TDA` (`13.9K / 14.1K`) | `100.0 ± 0.0%` | `90.9 ± 5.9%` | `90.0 ± 6.4%` | `86.9 ± 6.0%` | `97.5 ± 0.6%` | `67.9 ± 8.4%` | `34.2 ± 3.6%` | `21.5 ± 1.7%` |

### `Exp 3`: Honest Compiled C++ (`-O3 -march=native`) Scaling Audit (`9×9 → 1024×1024`, Non-Uniform Field, 1 Thread)

| Grid | Nodes ($N$) | 1-Tick (ms) | Sym. Plaquette (ms) | Non-Uniform `H₀`-TDA (ms) | RAM (MB) |
|---|---:|---:|---:|---:|---:|
| `9 × 9` | `81` | `0.0017` | `0.0005` | `0.0021` | `0.00` |
| `64 × 64` | `4,096` | `0.0868` | `0.0307` | `0.3143` | `0.14` |
| `256 × 256` | `65,536` | `1.3046` | `0.4488` | `8.6047` | `2.25` |
| `1024 × 1024` | `1,048,576` | `21.1503` | `7.1991` | `281.4818` | `36.00` |
| `8192 × 8192` *(projected)* | `67,108,864` | `~1,354` *(linear $O(N)$)* | `~461` *(linear $O(N)$)* | `~23,400` *($O(N \log N)$ bottleneck!)* | `2,304` (`2.25 GiB`) |

**Honest Verdict on `9 × 9` Resting-Phase Mountain-Range TDA:**
- **The "Settling 2D Sheet → Mountain-Range Topology" concept genuinely works:** Compared to `Raw-Pixel TDA` (which breaks on stroke gaps `80.1%` and collapses under noise `48.6%`), adding a learned `T = 6` settling `9×9` sheet before `H₀ + H₁` persistence heals broken gaps (**`91.1%` Scalar / `89.0%` Dodec**, `+11.0% / +8.9%` over Raw TDA, beating CNN `86.1%`), denoises `Exp 1` (`+29.5% / +18.5%` over Raw TDA), and retains **`83.6%` / `80.6%` zero-shot on unseen 90°/180°/270° rotated real digits** where a standard 2D CNN collapses (`97.9% → 18.0%`). On `Exp 1`, `Hybrid CNN + Dodec-9x9 TDA` also beats equal-param `Standard CNN` on `5/5` seeds on `Rot+Shift` (`90.9%` vs `84.1%`, `+6.8%`) and `Gap+Rot` (`90.0%` vs `86.1%`, `+3.9%`).
- **No unique `SU(2)` dodecahedron advantage over a matched `Scalar 9×9 Sheet` on 2D grayscale vision:** At strictly equal `~14K` params, `Scalar 9x9 Sheet + TDA (0 Dodec)` beats `Dodec 9x9 Sheet (SU2) + TDA` on `7/8` OOD/clean metrics (`Exp 1` `92.3/91.1/78.1%` vs `90.5/89.0/67.1%`; `Exp 2` Clean/UnseenRot `83.6%` vs `80.6%`, Noise `21.7%` vs `13.2%`), with `Dodec` ahead only on `Exp 2 Shift±1` (`37.3%` vs `30.9%`). Pure `D₄`-invariant TDA also trails a CNN on unrotated real digits (`83.6%` vs `97.9%` Clean, `21.7%` vs `50.7%` heavy `σ=0.45` noise) due to `6`/`9` orientation invariance, boundary wrap sensitivity, and noise-bar flooding; on `Exp 2`, `Hybrid CNN + Dodec` suffers clean-training shortcut dominance (`21.5%` on `UnseenRot`).
- **Scaling to `8k × 8k` (`67.1M` nodes):** Relaxation (`O(N)`) and symmetric plaquette curvature (`O(N)`) scale cleanly (`2.25 GiB` RAM, easy multi-core/GPU parallelization), whereas exact full-resolution `H₀ + H₁` TDA (`O(N log N)` sort + random-access DSU) becomes the bottleneck (`~23 s` single-threaded per filtration). At `8k × 8k`, the practical architecture is full-resolution relaxation/plaquette followed by pooling the resting mountain range to a `64×64`–`256×256` coarse topology pyramid (`0.31–8.6 ms`) before exact TDA.

---

## 7. Reproduce Every Experiment

```bash
# Path A: Local Non-Backprop Centered Equilibrium Propagation (Exp A0-A3)
python3 benchmark_hyperdodec_pathA_eqprop.py --only all --seeds 5 --epochs 25

# Path B: Ultra-Wide O(N log N) Structured Mixing (C++ B3, Local vs E2E B2, TinyStories LM B1)
python3 benchmark_hyperdodec_pathB_wide_mixer.py --only b3
python3 benchmark_hyperdodec_pathB_wide_mixer.py --only b2 --b2-seeds 4
python3 benchmark_hyperdodec_pathB_wide_mixer.py --only b1 --lm-seeds 3 --lm-steps 200

# Path C: Tiny-Param (~3.0K) Weight-Shared Phantom DEQ Thinking Mesh (Exp C1 Digits, Exp C2 XOR)
python3 benchmark_hyperdodec_pathC_thinking_mesh.py --only c1 --seeds 3 --epochs 30
python3 benchmark_hyperdodec_pathC_thinking_mesh.py --only c2 --seeds 3 --epochs 28

# Cardputer <=1M Synthesis: Pip-Baseline vs Transformer vs Monarch-T5 vs Looped2x vs Quat-SU(2) vs Complex-U(1) vs 600-Cell PTQ
python3 benchmark_cardputer_1m_synthesis.py --only all --seeds 3 --lm-steps 240 --st-steps 260

# Full 20V + 30E + 12F (62-Cell) Hodge-VEF Dodecahedron CW 2-Complex Benchmark
python3 benchmark_dodec_hodge_vef.py --only all --seeds 5 --lm-seeds 3

# 9x9 Dodecahedron-Node Grid -> Resting Phase -> Mountain-Range Topology (H_0 + H_1 TDA) & C++ Scaling
python3 benchmark_dodec_9x9_mountain_tda.py --only all --seeds 5 --epochs 30 --batch-size 128
```
