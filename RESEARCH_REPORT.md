# 5D Geometric-Oscillator Associative Memory: Forensic Audit, Rebuild, Deep Ablations & Streaming Plasticity Research

**Project:** HyperCortex / 5D Geometric Dodecahedron Memory Engine  
**Date:** November 29, 2026  
**Status:** Complete through `v3.2`, `BasinFormer-1M` (§4.10), **Independent Peer-Review Steelman Controls (§4.11)**, and **Preregistered 20-Set 3D Layout Settlement (§4.12)** — including full negative results and falsifications.

---

## 1. Executive Summary

This report documents the complete empirical investigation, architectural rebuild, and rigorous ML ablation study of [`Dodec_5d_geometric_server.cpp`](./Dodec_5d_geometric_server.cpp) — an experimental C++ 5D coupled-oscillator memory server originally designed for context-associated memory on top of local LLMs (e.g., Dolphin Mistral).

### Headline Findings
1. **Forensic Audit of v1 (Why it partially worked, and why it hit a ceiling):**  
   Original v1 ran at ~2.5 ms/turn, persisted binary state, and had `0.9999` output cosine consistency on repeated cues (encoding `sum(field[0..11])` at $R^2 = 0.54$). However, 8 concrete bugs collapsed its 25D output into a **3D subspace** (effective rank **2.48 / 25**), dropped input dims `12..24`, made `basin_fp` pure random bit noise (**31/64** Hamming on `1e-5` perturbations), and caused runaway negative saturation over long sessions.
2. **Multi-Timescale Rebuild (`v2`) & Honest Linear Ablation:**  
   Organizing the `4×4×4×4×4 = 1,024`-node 5D lattice into **4 coupled timescale sheets** jumped ambiguous contextual disambiguation from **0.0% (v1)** and **20.0% (Stateless Cosine RAG)** to **100.0% Recall@1**, and order-sensitive trajectory discrimination (`A→B` vs `B→A`) from **50.0% (Stateless RAG)** to **98.3%**. An honest **Linear Multi-Timescale EMA ablation** matched `v2` on linear contextual tasks — showing that fixed-weight nonlinear dynamics alone were not earning their extra compute.
3. **Bilinear Binding + Dual Zero-Backprop Plasticity (`v3.1 → v3.2`) — Outperforming Linear Baselines, Then Stress-Tested Against Steelman Controls:**  
   Adding **spatial + temporal bilinear edge binding** and **dual 100% local sparse plasticity** (`131,072` small-world synapses, ~512 KiB/channel) plus **SIMD Padé rational `tanh` (`-O3 -march=native -ffast-math`)** achieved `0.87–1.07 ms/turn` CPU throughput and strong empirical gains over *linear* baselines (`100%` Temporal XOR vs. `44.7%`, `0.9196` super-dimensional novelty AUROC at $P=40 > D=25$, `85–96.7%` discrete attractor 0-bit snap at $P \le 40$).
4. **Independent Peer-Review Steelman Controls (§4.10–§4.12 — Complete Falsification Record):**  
   When stress-tested against stronger equal-RAM / equal-byte / nonlinear / spherical controls suggested by an independent blind peer review:
   - **Unstructured text / associative memory engine (`Controls 1–5`, `§4.10`):**
     - **5D lattice vs. NO lattice (10 seeds):** No detectable benefit (`Novelty +0.0003 ± 0.0080`; XOR differences within noise).
     - **Streaming replay past eviction (`P=100, 200` vs. 64-slot buffer):** `hippo_replay` fails badly (`2.0%` / `0.0%`), whereas a trivial **8 KB FIFO bitset 1-NN** baseline gets `100% / 64% / 31.5%`.
     - **Equal-RAM (512 KiB) novelty at $D=384$:** A raw 512 KiB vector ring buffer + cosine 1-NN beats `W_pc` in both AUROC (`1.000 / 1.000 / 0.796` vs. `1.000 / 0.913 / 0.674` at $P=40/200/600$) and query speed (**400–770× faster**).
     - **Nonlinear XOR:** A **10-line random bilinear sketch** hits `100.0 ± 0.0%` at `0.110 ms/step` (**9.4× faster** than `v3.2`'s `86–92%` at `1.036 ms`).
     - **Real-English 500T at equal bytes & `BasinFormer-1M` (`§4.10`):** Compressed **512 B Linear Multi-EMA** gets `100.0%` vs. `v3.2`'s `93.3%`, and `MiniLM-LinearEMA-1M` beats `BasinFormer-1M` on plain text QA (`100%` vs. `86.7%` unseen paraphrases). At **8 bytes (64-bit)**, `v3.2` still led `70.0%` vs. `55.6%` on 15 queries (too small a sample to establish a win, though not falsified).
   - **Preregistered 20-Set 3D Spherical `$SO(3)$` Layout Settlement (`§4.12`, 150,000 unseen probes):** Under identical pure angle-binned and properly determined Spherical Harmonics ($L=0..2$ and $L=0..3$) pipelines across 20 independent object sets and realistic physical array errors (`2°` placement error, `±10%` gain mismatch, `0.08` readout noise), **`Dodec-20` won 0 / 12 preregistered cells** (3 ties on pure angle-bins, **9 decisive losses to Coulomb-optimal `Thomson-20`** — including `76.7%` vs `93.9%` on Ideal `SH L=0..2` and `60.8%` vs `70.2%` on Physical `SH L=0..2`, winning `0 / 20` object sets). `Dodec-20`'s `41.81°` minimum angle and 12 large pentagonal gaps cause stronger localized-lobe aliasing than `Thomson-20`'s uniform `46.09°` packing.

---

## 2. Forensic Audit of Original v1 (`Dodec_5d_geometric_server.cpp`)

| # | Location | Bug / Mathematical Defect | Measured Impact |
|---|---|---|---|
| 1 | `update()` L134–136 | Loop `v < 12` silently drops dimensions `12..24` of the 25-float input. | Linear readout $R^2 = -0.10$ on dims `12..24`. |
| 2 | `update()` L134–180 | All 1,024 nodes receive identical `field[0..11]`, `edges`, and `face_flux`. Only initial `phase` differs, confining `output[i] = 0.5*(1+sin(φ_0_i + Δ))*x` to a 3D subspace `[1, cos(φ_0), sin(φ_0)]`. | **99.99%** of variance in 3 PCs; effective rank **2.48 / 25**; individual dim $R^2 = -0.03$. |
| 3 | `process()` L274–289 | `basin_fp` XORs raw IEEE-754 bits (`*reinterpret_cast<uint64_t*>`, strict-aliasing UB) of continuously drifting `phase`, `x`, and `edges[0].weight`, then left-shifts by `i*4` (keeping mantissa rounding noise). | Same input 10× gives 10/10 unique hashes (mean Hamming **34.2/64**); `v` vs `v+1e-5` gives **31/64** (random = 32/64). |
| 4 | `update()` L167, L172 | Asymmetric inhibition: `y += 0.01*(abs(x) - 0.5)` subtracted via `-0.1*y`. When `x < 0`, `abs(x) > 0.5` increases `y`, driving `h` *more negative* (runaway `-1` saturation). | Under zero-mean `N(0, 0.2)` over 500 turns, **86.0%** of outputs lock negative; at `steps=10`, `sum` $R^2$ collapses from `0.54` to `-0.60`. |
| 5 | `generate_dodec_*` L39–91 | 8 cube + 4 golden-ratio vertices = 12 vertices (missing 8 golden vertices of a 20-vertex dodecahedron). `EDGE_THRESHOLD = 1.2` gives 30 edges of uniform degree 5 (a distorted icosahedron, two edge lengths: `0.7136`, `1.1547`). `vertex_coords` unused after init. | Topology does not match regular dodecahedron; coordinates unused. |
| 6 | `update()` L145–165 | `face_flux[f]` averages 5-vertex sliding windows `(f+v) % 12`. Every vertex appears in exactly 5 windows, so algebraically $\sum_f \text{face\_flux}[f] \equiv \sum_v V_v$. | `|face_sum - vertex_sum| = 2.22e-16`. |
| 7 | `process()` L292–295 | Only reads `nodes[0..24]` (corner slice). At default `steps=2`, Gauss-Seidel light cone covers only **214 / 1024 (20.9%)** of the 5D lattice. | 79.1% of lattice cannot influence output at `steps=2`. |
| 8 | Misc (L17, L198, L309) | Fallback `M_PI` typo (`3.1159...`); `get_neighbors()` performs ~4,096 heap allocations/query; `save_state()` omits `node.output`. | Unnecessary latency + non-exact state reload. |

---

## 3. Final Architecture (`v3.2`: [`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp))

```mermaid
flowchart TD
    IN["Input Vector x_in (D dims: 25, 384, 768...)"] --> PROJ["Per-Node Heterogeneous W_in + Local Vertex Pairs"]
    PROJ --> POLY["3-Regular 20-Vertex Polyhedron (Dodecahedron or rand3reg): 20v, 30e, 12 Faces"]
    POLY --> BIND["Precomputed Padé fast_tanh + Spatial/Temporal Bilinear Edge Binding"]
    BIND --> SHEETS["5D Lattice: 4 Coupled 4D Timescale Sheets (Fast -> Short -> Medium -> Slow)"]
    SHEETS --> PHASE["Symmetric Homeostasis (y) + Golden-Ratio Phase Gate"]
    PHASE --> OUT["Context Vector (128D) + 64-bit Multi-Band LSH basin_fp (8 Bytes)"]

    SHEETS --> NORM["Zero-Mean Unit-RMS Normalization z"]
    NORM --> PC["Channel A: 131K Sparse Predictive-Coding Synapses (W_pc)"]
    PC --> SURP["Zero-Storage Novelty Score: ||z - W_pc z||^2"]

    NORM --> KWTA["Per-Sheet k-WTA Inhibition (Top 32/256 = 12.5% Sparse)"]
    KWTA --> ATTR["Channel B: 131K Sparse Gardner-Margin Attractors (W_attr) + 8KB Bitset Hippo-Replay"]
    ATTR --> SNAP["Autonomous Discrete Basin Snap (8 k-WTA Steps) -> 64-bit basin_fp"]
    SNAP --> DEC["Local Online Delta Decoder D_rec -> Reconstructed Input x_hat"]
```

### Core Equations
- **Bilinear Polyhedral Edge Binding:** Each vertex tracks fast ($v_{\text{fast}}$) and delayed ($v_{\text{slow}}$) traces; precomputing $\tilde{v}_f = \text{fast\_tanh}(v_{\text{fast}})$ and $\tilde{v}_s = \text{fast\_tanh}(v_{\text{slow}})$ once per vertex (40 calls vs. 90 in `v3.1`), each of the 30 edges $(u, w)$ computes:
  $$b_e = \frac{1}{2} \tilde{v}_{f, u} \left(\tilde{v}_{f, w} + \tilde{v}_{s, w}\right)$$
- **Channel A — Local Predictive-Coding Novelty ($W_{\text{pc}}$, $K = 128$ sparse presynaptic neighbors, no self-loops):**
  $$h_i = \sum_{j \in \mathcal{N}(i)} W_{\text{pc}, ij} z_j, \qquad \Delta W_{\text{pc}, ij} = \frac{\eta}{K}(z_i - h_i) z_j, \qquad \mathcal{S}(z) = \frac{1}{N}\sum_{i=1}^{N}(z_i - h_i)^2$$
- **Channel B — Sparse k-WTA ($a = 0.125$) Discrete Point Attractors ($W_{\text{attr}}$) & Local Decoder ($D_{\text{rec}}$):**
  - Offline / Hippo-Replay Gardner Margin ($\kappa = 1.0$, $t_i = 2s_i - 1 \in \{-1, +1\}$): whenever $t_i h_{\text{attr}, i} < 1.0$,
    $$\Delta W_{\text{attr}, ij} = \frac{\eta}{K a(1 - a)} (t_i - h_{\text{attr}, i})(s_j - a)$$
  - Zero-buffer 1-Pass Local Storkey (`--stream-rule storkey1`):
    $$\Delta W_{\text{attr}, ij} = \frac{1}{K a(1 - a)}\left((s_i - a)(s_j - a) - (s_i - a) h_j - h_i (s_j - a)\right)$$
  - Complementary Learning Systems 8 KB Hippocampal Replay (`--stream-rule hippo_replay`, default): stores up to 64 bit-packed sparse winner indices (`16 × uint64_t = 128 bytes/memory`, 8 KB total, zero raw embeddings) and interleaves 6 sampled sparse bitsets with each arriving memory.

---

## 4. Complete Experimental Results & Ablation Tables

### 4.1 SIMD Speedup & High-Dimensional Scaling (`Exp 1`, Single 2.3 GHz Xeon Core)

| Engine / Input Dim | `PROCESS` (ms/turn) | Throughput | `CONSOLIDATE` (ms) | `RECALL_ATTRACTOR` (ms) | `SURPRISE` (ms) |
|---|---:|---:|---:|---:|---:|
| `v3.1` scalar `std::tanh` ($D=25$) | `8.57 ms` | 117 turns/s | `13.94 ms` | `9.04 ms` | — |
| **`v3.2` SIMD Padé (`D = 25`)** | **`0.92 ms`** (**9.3× faster**) | **1,087 turns/s** | **`8.77 ms`** | **`3.01 ms`** | **`1.34 ms`** |
| **`v3.2` SIMD Padé (`D = 384`)** | **`1.07 ms`** | **936 turns/s** | **`9.97 ms`** | **`3.25 ms`** | **`1.27 ms`** |

---

### 4.2 500-Turn Synthetic Context Memory Benchmark (`benchmark_context_memory.py` & `benchmark_v3_research.py`)

| System | Task A: 115–475 Turn Needle (`R@1` / `R@5` / `MRR`) | Task B: Ambiguous Context (`R@1` / `R@5` / `MRR`) | Task C: Order `A→B` vs `B→A` |
|---|---:|---:|---:|
| **v1 Original** (25D output) | 0.0% / 0.0% / 0.006 | 0.0% / 0.0% / 0.016 | — |
| **v1 Original** (`basin_fp` 64b) | 0.0% / 0.0% / 0.011 | 0.0% / 2.2% / 0.018 | — |
| **Stateless Cosine RAG** (25D) | **98.0%** / 100% / 0.990 | 20.0% / 100% / 0.446 | 50.0% |
| **Linear Multi-EMA** (100D ablation) | **98.0%** / 100% / 0.987 | **100.0%** / 100% / 1.000 | 96.7% |
| **v2 Rebuilt** (25D drop-in) | 32.0% / 58.0% / 0.453 | 95.6% / 100% / 0.978 | 85.0% |
| **v2 Rebuilt** (128D readout) | 88.0% / 98.0% / 0.922 | **100.0%** / 100% / 1.000 | **98.3%** |
| **v3.1 Plastic Bilinear** (128D readout) | 96.0% / **100%** / 0.973 | **100.0%** / 100% / 1.000 | 96.7% |
| **v3.1 Plastic Bilinear** (`basin_fp` 64b ONLY — **8 B!**) | — | **100.0%** / **100%** / **1.000** | — |

---

### 4.3 Nonlinear Context Binding (`Tests 1 & 2`, Linear Ridge Readout, Chance = 50.0%)

| Model | Test 1: Temporal XOR *(Agreement vs. Flip)* | Test 2: Conjunctive Binding *(`F1 × F2` XOR)* |
|---|---:|---:|
| **Stateless Embedding** (25D) | 43.3% | 50.7% |
| **Linear Multi-EMA** (100D) | 44.7% | 50.7% |
| **v2 Fixed Dodec** (128D, no bilinear binding) | 46.7% | 52.0% |
| **v3.1 Bilinear Dodec** (128D) | **100.0%** | **93.3%** |

---

### 4.4 Honest Multi-Seed Topology Ablation (`Exp 2`, 3 Seeds: `42, 108, 777`, Mean ± Std)

| Topology Configuration | Temporal XOR | Conjunctive XOR | 65%-Masked 0-bit Snap | Missing 16/25 Recon Cos | Novelty AUROC ($P=40$) | 500T Ambiguous 64b `basin_fp` |
|---|---:|---:|---:|---:|---:|---:|
| **`dodec + 5D hypercube`** | 91.7 ± 4.2% | 98.0 ± 2.2% | 81.7 ± 8.5% | `0.829 ± 0.070` | `0.913 ± 0.039` | **97.8 ± 3.1%** |
| **`rand3reg + 5D hypercube`** | **94.3 ± 0.9%** | **99.0 ± 1.4%** | 85.0 ± 8.2% | **`0.871 ± 0.071`** | `0.915 ± 0.043` | **97.8 ± 3.1%** |
| **`dodec + 2D grid (32×32)`** | 83.3 ± 7.6% | 96.0 ± 2.2% | **88.3 ± 4.7%** | `0.869 ± 0.051` | `0.913 ± 0.033` | 95.6 ± 3.1% |
| **`dodec + NO lattice`** | 89.7 ± 1.2% | 95.0 ± 5.1% | 86.7 ± 2.4% | `0.867 ± 0.011` | **`0.920 ± 0.033`** | **97.8 ± 3.1%** |

**Takeaway:**
- **Platonic-solid symmetry (`dodec`) vs. random 3-regular graph (`rand3reg`)**: Statistically indistinguishable across every task (`rand3reg` is slightly higher in mean). The real algorithmic mechanism is **3-regular local bilinear edge binding + sparse k-WTA Gardner attractors + predictive coding**, not specifically pentagonal faces.
- **5D hypercube vs. 2D grid**: The 5D hypercube outperforms the 2D 32×32 grid on Temporal XOR (`91.7–94.3%` vs. `83.3%`) and 64-bit contextual disambiguation (`97.8%` vs. `95.6%`) due to faster cross-sheet mixing (diameter 15 vs. 62).

---

### 4.5 Discrete Point-Attractor Completion & Missing-Dim Reconstruction (`Test 3`, 4-Pass Consolidated, ZERO External Table)

| Capacity ($P$) | Corruption Mode | Sparse Cosine (pre → post) | 64-bit Hamming (pre → post) | **Exact 0-Bit Snap** (pre → post) | 64-bit Top-1 (pre → post) | Full Input Recon (raw → v3) | **Missing 16/25 Dims Cos** (raw/EMA → v3) |
|---|---|---:|---:|---:|---:|---:|---:|
| **$P = 20$** | 65% Masked (16/25 zeroed) | `0.407 → 0.899` | `9.50 → 2.10` | `0.0% →` **85.0%** | `70.0% →` **85.0%** | `0.623 →` **0.907** | `0.000 →` **0.873** |
| **$P = 20$** | Heavy Noise (0 dB, $\sigma=0.90$) | `0.485 → 0.973` | `9.15 → 0.35` | `1.7% →` **96.7%** | `78.3% →` **96.7%** | `0.698 →` **0.973** | — |
| **$P = 20$** | Extreme Noise ($\sigma=1.20$) | `0.368 → 0.834` | `14.43 → 2.58` | `0.0% →` **78.3%** | `50.0% →` **80.0%** | `0.524 →` **0.826** | — |
| **$P = 40$** *(> $D$!)* | 65% Masked (16/25 zeroed) | `0.438 → 0.807` | `13.30 → 2.75` | `0.0% →` **70.0%** | `40.0% →` **80.0%** | `0.621 →` **0.873** | `0.000 →` **0.842** |
| **$P = 40$** *(> $D$!)* | Heavy Noise (0 dB, $\sigma=0.90$) | `0.479 → 0.957` | `10.82 → 0.65` | `0.0% →` **91.2%** | `66.2% →` **96.2%** | `0.703 →` **0.979** | — |
| **$P = 40$** *(> $D$!)* | Extreme Noise ($\sigma=1.20$) | `0.383 → 0.660` | `16.46 → 4.65` | `0.0% →` **52.5%** | `32.5% →` **60.0%** | `0.516 →` **0.718** | — |

*(Note: Documented failure in `v3.0` showed linear predictive-coding synapses $W_{\text{pc}}$ act as a continuous subspace projector—great for novelty and `+0.077` denoising—but cannot break mixtures into discrete point attractors without k-WTA lateral inhibition.)*

---

### 4.6 True 1-Pass Streaming Continual Learning Showdown (`Exp 3`, Zero Raw Embeddings Stored)

Each pattern arrives **strictly once, sequentially** (evaluated on 65%-masked + 0 dB noisy probes):

#### Stream Length $P = 20$
| Streaming Rule | All 0-bit Snap | **Oldest 25% 0-bit** | Newest 25% 0-bit | All Top-1 | Missing 16/25 Cos | Novelty AUROC | ms/pat |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-Pass Gardner (naive) | 62.5% | 10.0% | 100.0% | 67.5% | `0.587` | `0.982` | `6.9` |
| 1-Pass + Dream-Replay (`R=4`) | 42.5% | 10.0% *(mode collapse)* | 100.0% | 60.0% | `0.561` | `0.967` | `20.3` |
| 1-Pass Tsodyks-Feigel'man Hebb (0-buf) | 27.5% | 10.0% | 30.0% | **90.0%** | `0.779` | `0.981` | **`4.4`** |
| **1-Pass Local Storkey (0-buf)** | 60.0% | 20.0% | 100.0% | 87.5% | `0.756` | **`0.994`** | **`4.9`** |
| **1-Pass Hippo-Replay (8 KB bitset)** | **90.0%** | **100.0%** | **90.0%** | **90.0%** | **`0.795`** | `0.972` | `10.0` |
| *4-Pass Interleaved (Full Oracle)* | *95.0%* | *90.0%* | *100.0%* | *95.0%* | *`0.896`* | *`1.000`* | *`32.8`* |

#### Stream Length $P = 40$ ($1.6\times$ Input Dim $D = 25$)
| Streaming Rule | All 0-bit Snap | **Oldest 25% 0-bit** | Newest 25% 0-bit | All Top-1 | Missing 16/25 Cos | Novelty AUROC | ms/pat |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-Pass Gardner (naive) | 28.8% | **0.0%** | 80.0% | 33.8% | `0.467` | `0.870` | `7.1` |
| 1-Pass + Dream-Replay (`R=4`) | 17.5% | **0.0%** | 65.0% | 25.0% | `0.384` | `0.830` | `19.6` |
| 1-Pass Tsodyks-Feigel'man Hebb (0-buf) | 0.0% | 0.0% | 0.0% | 50.0% | `0.560` | `0.823` | **`4.5`** |
| **1-Pass Local Storkey (0-buf)** | 30.0% | 0.0% | 90.0% | **68.8%** | `0.582` | **`0.868`** | **`4.9`** |
| **1-Pass Hippo-Replay (8 KB bitset)** | **68.8%** | **85.0%** | 60.0% | **73.8%** | **`0.735`** | `0.794` | `10.6` |
| *4-Pass Interleaved (Full Oracle)* | *75.0%* | *80.0%* | *75.0%* | *86.2%* | *`0.831`* | *`0.898`* | *`32.0`* |

**Continual-Learning Finding:** Random-noise generative dream-replay amplified the dominant/newest attractors (classic generative mode collapse), making forgetting worse. By contrast, **1-Pass Local Storkey** doubled zero-buffer Top-1 accuracy at $P=40$ (`33.8% → 68.8%`), and a **Complementary Learning Systems 8 KB bitset ring buffer (`hippo_replay`, 128 bytes/memory, zero raw embeddings)** nearly matched the 4-pass oracle in a single pass—raising Oldest-25% 0-bit retention from **`0.0% → 85.0%`** ($P=40$) and **`10.0% → 100.0%`** ($P=20$) at 3× higher throughput (`10.6 ms` vs. `32.0 ms`).

---

### 4.7 Super-Dimensional Zero-Storage Novelty Detection (`Test 4`, $D = 25$)

| Consolidated Patterns ($P$) | Ratio $P / D$ | Familiar Surprise | Novel Surprise | Separation | **v3 AUROC** | Linear Subspace in $\mathbb{R}^{25}$ |
|---:|---:|---:|---:|---:|---:|---:|
| $P = 20$ | `0.80×` | `0.1079` | `0.4417` | **4.10×** | **0.9983** | Works ($P < D$) |
| $P = 40$ | **`1.60×`** | `0.0734` | `0.1680` | **2.29×** | **0.9196** | **0.5000 (blind)** |
| $P = 60$ | **`2.40×`** | `0.0450` | `0.0799` | **1.78×** | **0.8522** | **0.5000 (blind)** |

---

### 4.8 Real-English 500-Turn Conversation Benchmark at $D = 384$ (`Exp 4`, Exact Tie-Breaking)

25 real technical & everyday topics (Rust async, ESP32 Cardputer, Postgres, Docker, sourdough, guitar amps, CUDA, astronomy, etc.), 10 concrete buried needle facts (turns 25–385), and 15 verbatim ambiguous follow-ups across episodes, embedded with zero-dependency 384D lexical/subword projections (`same-episode cos = 0.141`, `diff-episode cos = 0.048`; `v3.2` latency = **`1.12 ms/turn`**):

| System | Storage / Memory | Real-English Task A: 10 Needle Questions (`R@1` / `R@5` / `MRR`) | Real-English Task B: 15 Verbatim Ambiguous Follow-Ups (`R@1` / `R@5` / `MRR`) |
|---|---:|---:|---:|
| **Stateless Cosine RAG (384D)** | 1,536 B | **100.0%** / 100% / 1.000 | 20.0% / 100% / 0.457 *(1-in-5 chance)* |
| **Linear Multi-EMA (1536D)** | 6,144 B | **100.0%** / 100% / 1.000 | **100.0%** / 100% / 1.000 |
| **v3.2 Fast Band ONLY (32D)** | 128 B | 70.0% / 70.0% / 0.717 | — |
| **v3.2 Dual-Path / Context Vec (128D)** | **512 B** *(12× smaller)* | **100.0%** / **100%** / **1.000** | **93.3%** / **100%** / **0.967** |
| **v3.2 `basin_fp` ONLY (64-bit)** | **8 B** *(768× smaller!)* | — | **70.0%** / **100%** / **0.807** |

*(Real-text held-out topic novelty with lexical-only hashing achieved `0.6467` AUROC because distinct sentences within a topic share only `0.141` lexical cosine; plugging in a dense neural embedder like Ollama's `nomic-embed-text` where same-topic cosine is `0.55–0.75` via [`OllamaEmbedder`](./hypercortex_memory.py#L90-L108) is expected to lift real-text novelty AUROC dramatically.)*

---

### 4.9 3D Spherical $SO(3)$ Simulation: Regular Dodecahedron vs. `rand3reg` (`benchmark_3d_spherical_dodec.py`)

While unstructured text embeddings ($\mathbb{R}^{384}$) carry no 3D rotational symmetry (so `dodec` and `rand3reg` tie in §4.4), **3D spherical data on $S^2$** (3D molecular shells, 360° LiDAR/robotics perception, spherical weather fields, directional radar/attitude streams) *does* live under the 3D rotation group $SO(3)$.

Because the regular dodecahedron is a **distance-regular spherical design** with the 60-element icosahedral rotation group $I \subset SO(3)$, every graph hop shell corresponds to an **exact constant geodesic angle ($\pm 0.00^\circ$) on $S^2$**, whereas `rand3reg` smears every hop across $41.8^\circ$–$180^\circ$:

| Graph Hop Shell | True Regular Dodecahedron (`dodec`) | Random 3-Regular Control (`rand3reg`, same 20 $S^2$ vertices) |
|---|---|---|
| **Hop 1 (30 edges)** | **`41.81 ± 0.00°`** | `89.04 ± 31.00°` (`41.8°–138.2°`) |
| **Hop 2 (60 pairs)** | **`70.53 ± 0.00°`** | `89.25 ± 35.78°` (`41.8°–180.0°`) |
| **Hop 3 (60 pairs)** | **`109.47 ± 0.00°`** | `97.79 ± 41.88°` (`41.8°–180.0°`) |
| **Hop 4 (30 pairs)** | **`138.19 ± 0.00°`** | `100.00 ± 34.61°` (`41.8°–180.0°`) |
| **Hop 5 (10 antipodes)** | **`180.00 ± 0.00°`** | `89.51 ± 29.84°` (`41.8°–138.2°`) |

Using the **exact same 20 $S^2$ sample points** and the **exact same 25D graph-invariant feature formula** across three tasks evaluated under **completely unseen continuous 3D rotations $R \in SO(3)$**:

| 3D Spherical $SO(3)$ Task | Raw Flat 20D | 0-Hop Vertices Only | Random 3-Regular (`rand3reg`) | **TRUE Regular Dodecahedron (`dodec`)** | **Dodec Gain vs. `rand3reg`** |
|---|---:|---:|---:|---:|---:|
| **Task 1: 6-Class 3D Motif Classification** *(unseen $SO(3)$ rotations)* | 47.1% | 74.6% | 78.3% | **93.8%** | **+15.5 pts** |
| **Task 1b: Twin-Peak Isomers (`42° / 90° / 180°`)** *(identical 1-pt stats)* | 25.0% | 52.5% | 60.0% | **94.2%** | **+34.2 pts** |
| **Task 2: 3D Constellation Recall** *(25 objects, 100 unseen rotations)* | 13.0% | — | 41.0% *(raw)* / 43.0% *(+5D-Mem)* | **65.0%** *(raw)* / **69.0%** *(+5D-Mem)* | **+26.0 pts** |
| **Task 2b: 8-Byte `basin_fp` 3D Recall** *(Top-1 / R@5)* | — | — | 41.0% | **56.0% / 93.0%** | **+15.0 pts** |
| **Task 2c: Zero-Storage 3D Rotated Novelty AUROC** | — | — | `0.5326` *(blind)* | **`0.6763`** | **+0.144 AUROC** |
| **Task 3: 3D Angular Transport Detection** *(`42° / 71° / 110° / 180°` random axes)* | 38.8% | 46.2% | 48.8% | **90.0%** | **+41.2 pts** |

**Key Geometric Discovery:** Not only does the true regular dodecahedron outperform `rand3reg` by **+26 to +41 percentage points** on $SO(3)$-invariant 3D structure and motion tasks, feeding its 25D spherical invariants into **5D-Memory `v3.2`** further boosted 3D rotated constellation recall from `65.0% → 69.0%` Top-1 (`93.0%` Recall@5 with an 8-byte 64-bit `basin_fp`).

#### Native C++ `--mode spherical3d` End-to-End Benchmark (Task 4 — Raw 20-Float Scans In, Zero Python Feature Extraction)
Implementing the $SO(3)$-invariant dodecahedral front-end (25 spatial invariants including 3-point pentagonal bispectrum + 11 spatiotemporal geodesic transport channels + online Welford self-calibration) directly inside C++ ([`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp)) lets clients stream raw 20-float $S^2$ sensor scans directly into the engine:

| Native C++ `--mode spherical3d` | Latency / Throughput | Unseen-Rotation 3D Recall (128D) | 8-Byte 64b `basin_fp` Recall | Streaming 3D Angular Transport (`42/71/110/180°`) | Zero-Storage 3D Rotated Novelty AUROC |
|---|---:|---:|---:|---:|---:|
| `--poly rand3reg` *(Control)* | `0.88 ms/scan` (`1,139/s`) | 32.0% | 33.0% *(R@5: 82%)* | 34.2% | `0.6059` |
| **`--poly dodec` *(TRUE Dodecahedron)*** | **`0.87 ms/scan` (`1,156/s`)** | **64.0% (+32 pts)** | **56.0% (+23 pts)** | **89.2% (+55 pts!)** | **`0.7126` (+0.107)** |

---

### 4.10 BasinFormer-1M Prototype & Direct Comparison vs. Standard Transformer-1M (`basin_former_1m.py`, `benchmark_basin_vs_transformer_1m.py`)

To evaluate whether a **Basin-conditioned Language Model** (inspired by the author's companion `Basin_lm_250m.py` prototype) is viable, we first audited `Basin_lm_250m.py` (identifying 6 concrete defects: mismatched untrained `to_field` projections across train/eval, destructive `basin_fp % 100000` modulo hashing, duplicated 60-pair corpus, non-autoregressive flat `Linear(1024, 50*V)` decoder without `<PAD>` masking, and unused `SentenceTransformer` inside `forward()`), and rebuilt a clean **~1.0M-parameter Pre-LN Causal Transformer (`BasinFormer-1M`)** conditioned on 4 soft prefix tokens (`d_model=128, n_heads=4, n_layers=4, d_ff=512`, weight-tied LM head).

#### A. Lexical-Embedder Proof-of-Concept (`basin_former_1m.py`, `HashSubwordEmbedder` 384D)
Testing strictly held-out **UNSEEN paraphrases** (60 prompts across 30 concepts) and **UNSEEN multi-turn ambiguous contexts** (12 conversations ending with the identical prompt `"what should i try next"`):

| ~1M Model (`HashSubwordEmbedder` 384D) | Params | Train F1 | UNSEEN Para F1 (Acc) | UNSEEN Ctx F1 (Acc) |
|---|---:|---:|---:|---:|
| Model A: Modulo Hash (`fp % 4096`, old `Basin_lm` style) | 2.94M | 96.9% | 12.3% (8.3%) | 32.3% (16.7%) |
| Model B: `BasinFormer-1M` (8-Byte `64b basin_fp` ONLY) | 0.99M | **100.0%** | **24.6%** (20.0%) | 52.2% (41.7%) |
| Model C: `BasinFormer-1M` MLP (`128D ctx + 64b fp`) | 1.03M | **100.0%** | 24.1% (20.0%) | **58.3% (50.0%)** |
| Model D: `Hopfield-BasinFormer-1M` (64 learned keys) | **0.89M** | **100.0%** | 23.9% (20.0%) | 52.9% (41.7%) |
| *1-NN Cosine Ceiling (lexical embedder upper bound)* | — | — | *— (31.7%)* | *— (58.3%)* |

Replacing `fp % N` with soft prefix conditioning tripled unseen multi-turn accuracy (`16.7% → 50.0%`, reaching 86% of the lexical embedder ceiling) at 2.85× fewer parameters, proving the bottleneck was the lexical embedder rather than the 1M decoder.

#### B. Apples-to-Apples Head-to-Head with Real 384D `all-MiniLM-L6-v2` vs. Standard Transformer-1M (`benchmark_basin_vs_transformer_1m.py`)
Swapping in real 384D `all-MiniLM-L6-v2` embeddings and testing **5 matched ~1M-trainable-parameter models** across unseen semantic paraphrases, unseen short multi-turn contexts, unseen `+4 / +12 / +25` off-topic distractor turns, latency, and zero-storage episodic familiarity:

| Model (~1M Trainable Params) | Params | State Size | Gen ms | Train F1 | UNSEEN Para (F1 / Acc) | UNSEEN Ctx 0-Fill (F1 / Acc) | +4 Fill Acc | +12 Fill Acc | +25 Fill Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. `Standard-Transformer-1M`** *(Pure Raw Text, 128-tok cap)* | 0.95M | KV (128t) | 41.9 *(72.6 long)* | 100.0% | 29.9% / 26.7% | 84.4% / 75.0% | 16.7% | 0.0% | 0.0% |
| **2. `MiniLM-Stateless-1M`** *(384D prompt only)* | 1.11M | 1,536 B | 48.6 | 100.0% | 98.5% / 98.3% | 33.3% / 16.7% | 16.7% | 16.7% | 16.7% |
| **3. `MiniLM-LinearEMA-1M`** *(768D 4-scale linear EMA)* | 1.14M | 3,072 B | 42.6 | 100.0% | **100.0% / 100.0%** | **100.0% / 100.0%** | **91.7%** | **58.3%** | **33.3%** |
| **4. `BasinFormer-1M Full`** *(`128D ctx + 64b fp`)* | 1.09M | 520 B | 43.5 | 100.0% | 87.9% / 86.7% | **100.0% / 100.0%** | 33.3% | 0.0% | 8.3% |
| **5. `BasinFormer-1M 8-Byte`** *(ONLY `64b basin_fp`!)* | 1.07M | **8 B** | 42.8 | 100.0% | 76.3% / 75.0% | 86.2% / 83.3% | 41.7% | 0.0% | 25.0% |

*Transparency note:* Models 2–5 share a frozen 22.7M `all-MiniLM-L6-v2` semantic front-end; Model 1 is pure end-to-end 1M raw text.

#### C. Zero-Storage Episodic Familiarity / Novelty (18 Streamed Real English Facts vs. 12 Novel Facts — ZERO DB, ZERO KV-Cache)
Probing with **unseen paraphrases** of 18 previously streamed facts vs. 12 novel concepts:
- **`MiniLM-LinearEMA` Centroid AUROC:** **`0.7407`** *(linear averaging smears >5 distinct facts)*
- **`5D-Memory v3.2` (`W_pc SURPRISE`) AUROC:** **`0.9861`** *(zero-storage local predictive coding!)*

#### D. Honest Engineering Verdict on BasinFormer / Basin-LM
1. **Dead end:** Bottlenecking a pristine 384D `all-MiniLM-L6-v2` vector through a random-projection `5D-Memory` reservoir loses ~13% paraphrase accuracy (`100.0% → 86.7%`) compared to a simple 4-scale Linear EMA (`MiniLM-LinearEMA-1M`). Furthermore, `dodec_5d_server_v3`'s default slow sheet (`band_leak[3]=0.08` over 2 ODE steps/turn = 4.2-turn half-life) decayed 6.5× faster than Linear EMA's 27.4-turn half-life on `+12/+25` distractors.
2. **Real value:**
   - Prefix-conditioned 1M decoders crush pure 1M raw-text Transformers across unseen paraphrases (`75–100%` vs `26.7%`), short context (`83–100%` vs `75.0%`), and distractor robustness while staying strictly **$O(1)$ latency (`~43 ms`)**.
   - **8-Byte Ultra-Compact State:** Conditioning a 1M decoder on **literally 8 bytes** (`64b basin_fp`) beat `Standard-Transformer-1M` on both unseen paraphrases (`75.0%` vs `26.7%`) and unseen multi-turn context (`83.3%` vs `75.0%`) at **384× smaller state** than Linear EMA (`8 B` vs `3,072 B`).
   - **Recommended Hybrid Architecture:** Instead of replacing clean MiniLM embeddings with a lossy random projection, combine `[MiniLM_384D + slow_EMA]` with a **5D-Memory sidecar** (`W_pc` zero-storage episodic novelty at **`0.9861` AUROC** + sparse k-WTA attractors + nonlinear temporal binding).

---

### 4.11 Independent Peer-Review Steelman Controls (`benchmark_claude_steelman_controls.py`)

Following a blind peer review of §4.1–§4.9, we implemented and ran **all 6 requested steelman controls** directly against `v3.2` — comparing at equal RAM, equal byte budgets, stronger nonlinear baselines, past-eviction stream lengths, and stronger $SO(3)$ spherical controls.

#### Control 1 — 5D Lattice vs. NO Lattice (10 Independent Seeds: `42..51`)
| Metric (10 seeds) | 5D Lattice | NO Lattice | Diff (`5D - None`) | 5D Wins |
|---|---:|---:|---:|---:|
| Temporal XOR (%) | `89.70 ± 7.38` | `88.30 ± 6.85` | `+1.40 ± 13.43` | 6/10 |
| Conjunctive XOR (%) | `94.80 ± 6.01` | **`95.10 ± 6.52`** | `-0.30 ± 9.86` | 3/10 |
| 65%-Masked 0-bit Snap (%) | `89.00 ± 5.16` | `88.50 ± 8.51` | `+0.50 ± 6.43` | 3/10 (4t) |
| Novelty AUROC ($P=40$) | `0.9065 ± 0.0249` | `0.9062 ± 0.0290` | `+0.0003 ± 0.0080` | 5/10 |

*Takeaway:* No detectable benefit from the 5D hypercube lattice. Novelty is a tight tie (`+0.0003 ± 0.0080`); XOR spreads are too wide to rule out a tiny effect, but the 5D grid is not carrying the mechanism.

#### Control 2 — Streaming Replay Past Eviction ($P = 40, 100, 200$) vs. Trivial 8 KB Bitset 1-NN
Tested with strictly 1-pass streaming and 0 dB noisy probes (`1.0*p + 0.90*unit_noise`, $D=25$). Earlier §4.6 tests ($P=20, 40$) never exceeded `HIPPO_MAX_SLOTS = 64`:

| $P$ | Rule / Baseline | All 0-bit | Old25% 0-bit | New25% 0-bit | All Top-1 | Old25% Top-1 |
|---:|---|---:|---:|---:|---:|---:|
| 40 | `v3.2 hippo_replay` (64-slot 8 KB) | 75.0% | 90.0% | 80.0% | 87.5% | 100.0% |
| 40 | `v3.2 storkey1` (0-buffer) | 32.5% | 0.0% | 100.0% | 80.0% | 40.0% |
| 40 | **Trivial 8 KB Bitset 1-NN (FIFO)** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** |
| 100 | `v3.2 hippo_replay` *(past eviction)* | **2.0%** | 0.0% | **0.0%** | 6.0% | 4.0% |
| 100 | `v3.2 storkey1` (0-buffer) | 7.0% | 0.0% | 28.0% | 15.0% | 0.0% |
| 100 | **Trivial 8 KB Bitset 1-NN (FIFO)** | **64.0%** | 0.0% | **100.0%** | **64.0%** | 0.0% |
| 200 | `v3.2 hippo_replay` *(past eviction)* | **0.0%** | 0.0% | **0.0%** | 0.5% | 2.0% |
| 200 | `v3.2 storkey1` (0-buffer) | 0.5% | 0.0% | 2.0% | 3.0% | 2.0% |
| 200 | **Trivial 8 KB Bitset 1-NN (FIFO)** | **31.5%** | 0.0% | **98.0%** | **31.5%** | 0.0% |

*Takeaway:* `hippo_replay` fails badly once the stream exceeds its 64-slot buffer (collapsing to `2.0%` at $P=100$ and `0.0%` at $P=200$, even on the newest 25% of items), while a trivial 8 KB FIFO bitset 1-NN outperforms it at every $P$.

#### Control 3 — Equal-RAM (512 KiB) Novelty at $D = 384$: Raw 1-NN Ring Buffer vs. `W_pc`
`W_pc` occupies `1024 × 128 × 4 B = 512 KiB` of fixed parametric RAM (not "zero storage"). An equal-RAM 512 KiB float32 ring buffer holds `341` raw 384D vectors:

| $P$ | Method (512 KiB RAM Budget) | All AUROC | Oldest-25% AUROC | Query ms |
|---:|---|---:|---:|---:|
| 40 | **Raw 512 KiB Ring Buffer (1-NN)** | **1.0000** | **1.0000** | **0.0018** |
| 40 | `5D-Memory v3.2 W_pc` (512 KiB) | 1.0000 | 1.0000 | 1.3844 |
| 200 | **Raw 512 KiB Ring Buffer (1-NN)** | **1.0000** | **1.0000** | **0.0026** |
| 200 | `5D-Memory v3.2 W_pc` (512 KiB) | 0.9131 | 0.7558 | 1.3972 |
| 600 | **Raw 512 KiB Ring Buffer (1-NN)** | **0.7958** | **0.5295** | **0.0034** |
| 600 | `5D-Memory v3.2 W_pc` (512 KiB) | 0.6740 | 0.5025 | 1.4140 |

*Takeaway:* At equal 512 KiB RAM, a raw vector ring buffer + cosine 1-NN matches or beats `W_pc` in AUROC at every $P$ (including past 341-vector eviction at $P=600$) while running **400–770× faster**.

#### Control 4 — Nonlinear XOR vs. 10-Line Random Bilinear Sketch (Matched 128D, 5 Seeds)
| Model (128D Readout, 5 seeds) | Temporal XOR | Conjunctive XOR | ms/step |
|---|---:|---:|---:|
| `5D-Memory v3.2` (C++ 1,024-node) | `86.40 ± 8.93%` | `92.20 ± 7.82%` | `1.036` |
| **10-Line Random Bilinear Sketch** (`tanh(Ax) * tanh(Bx')`) | **`100.00 ± 0.00%`** | **`100.00 ± 0.00%`** | **`0.110`** |

*Takeaway:* A 10-line NumPy random bilinear sketch outperforms the 1,024-node C++ reservoir in both accuracy (`100%` vs `86–92%`) and speed (**9.4× faster**).

#### Control 5 — Real-English 500-Turn Exp 4 with Equal-Byte Compressed Linear Multi-EMA
| Method (15 Verbatim Ambiguous Follow-Ups in 500T) | Bytes | R@1 | R@5 | MRR |
|---|---:|---:|---:|---:|
| Linear Multi-EMA Full (1536D) | 6,144 B | 100.0% | 100.0% | 1.000 |
| **Linear Multi-EMA Projected (128D)** | **512 B** | **100.0%** | **100.0%** | **1.000** |
| `5D-Memory v3.2` Context Vec (128D) | 512 B | 93.3% | 100.0% | 0.967 |
| Linear Multi-EMA LSH (64-bit) | 8 B | 55.6% | 100.0% | 0.735 |
| `5D-Memory v3.2 basin_fp` (64-bit) | 8 B | 70.0% | 100.0% | 0.807 |

*Takeaway:* At equal 512 B, compressed Linear Multi-EMA beats `v3.2` (`100.0%` vs `93.3%`). At 8 bytes, `v3.2` still led `70.0%` vs `55.6%`, though 15 queries is too small a sample to establish a statistically reliable win (or falsify one) without larger test sets and stronger binary compressors.

#### Control 6 — 3D Spherical $SO(3)$ Showdown: `Dodec-20` vs. `Fibonacci-20`, `Thomson-20`, and Spherical Harmonics ($L=0..4$)
To replace the lopsided `rand3reg` control in §4.9, we tested all 20-point spherical layouts using the **same angle-binned 5-shell + 12-cluster feature function** (`extract_angle_shell_features`) alongside **classical real Spherical Harmonics ($L=0..4$, power spectrum + band-filtered $S^2$ bispectrum)**:

| 3D $SO(3)$ Method (All 25D Spatial) | 6-Motif | Twin-Iso | 25-Obj Rotated R@1 | Spin-4Cls | $SO(3)$ Jitter *(lower=better)* | µs/scan *(Py)* |
|---|---:|---:|---:|---:|---:|---:|
| **`Dodec-20`** *(Angle Shells + 12 Pentagons)* | 96.7% | 95.0% | **74.7%** | 60.0% | `0.2874` | 730 |
| `Fibonacci-20` *(Angle-Binned + 12 5-NN Clusters)* | 97.1% | **100.0%** | 52.7% | 58.3% | `0.4134` | 691 |
| `Thomson-20` *(Coulomb-Optimal, Angle-Binned)* | **97.5%** | 98.3% | 72.7% | 64.2% | **`0.2865`** | 693 |
| `Spherical Harmonics L=4` *(on `Dodec-20`)* | 94.2% | 97.5% | 68.7% | 63.3% | `0.3895` | **195** |
| `Spherical Harmonics L=4` *(on `Fibonacci-20`)* | 95.8% | 99.2% | 56.0% | **66.7%** | `0.5751` | **195** |

*Careful Geometric & Methodological Notes (from peer review):*
1. **`Thomson-20` is effectively level with `Dodec-20`:** On this single 25-object set (no error bars), `Dodec-20` edged `Thomson-20` on constellation recall (`74.7%` vs `72.7%`) with virtually identical rotational jitter (`0.2874` vs `0.2865`), while `Thomson-20` scored higher on the other three tasks (`97.5%`, `98.3%`, `64.2%`).
2. **Spherical 5-design mathematics:** While the 20-vertex dodecahedron is a spherical 5-design (as is the 12-vertex icosahedron), exact quadrature of products $Y_\ell^m Y_{\ell'}^{m'}$ up to degree $L$ requires design strength $2L$ — so strength 5 only guarantees exactness through **$L=2$**, not $L=4$ (which has 25 coefficients and is underdetermined on 20 samples). Exact equal angles inside each hop shell (`0.0°` variance vs. `2.6°–10.6°`) is a distinct property from being a 5-design, and this single-run table does not yet isolate which property drove the `68.7%` vs `56.0%` Spherical Harmonics gap over Fibonacci-20 (nor was Spherical Harmonics run on `Thomson-20`).
3. **What would settle the 3D sensing layout question:** Running identical angle-binned and Spherical Harmonics ($L \le 2$ and $L=4$) pipelines across **$\ge 10$ independent object sets** with paired differences comparing `Dodec-20`, `Thomson-20`, and the **12-vertex icosahedron**, under realistic physical sensor noise, gain mismatch, and vertex placement error.

---

### 4.12 Preregistered 20-Set 3D Spherical Layout Settlement: `Dodec-20` vs. `Thomson-20` vs. `Icosa-12` vs. `Fib-20` (`benchmark_3d_dodec_vs_thomson.py`)

To settle Control 6 decisively, we preregistered a 20-set paired benchmark (**20 independent 25-object sets × 100 unseen `$SO(3)$` rotations = 50,000 probes/cell**, **150,000 probes total across 3 regimes**) using strictly **identical feature code** across all layouts:
- **`AngleBins-Pure` (25D):** All $\binom{N}{2}$ pairs binned strictly by true geodesic angle into 5 fixed bands (`[0–55, 55–90, 90–125, 125–160, 160–180]°`) + 0-hop moments (zero layout-specific faces or clusters).
- **`SH L=0..2 Quad / Pinv` (12D):** Properly determined real Spherical Harmonics $L=0..2$ (9 coefficients; $2L=4 \le 5$, exact quadrature on 5-designs).
- **`SH L=0..3 Pinv` (17D):** Overdetermined Spherical Harmonics $L=0..3$ (16 coefficients, evaluated on $N=20$ layouts).

**Preregistered Win Criterion (set before running):** Mean paired gain $\ge +2.0$ pts, paired $|t| \ge 2.86$ ($p < 0.01$, $\text{df}=19$), AND $\ge 15/20$ object-set wins.

#### Geometric Verification
| Layout | $N$ | Min Pair Angle | Exact 5-Design Quadrature Error ($\ell=1..5$) |
|---|---:|---:|---:|
| **`Dodec-20`** | 20 | `41.81°` | `1.50e-16` *(exact 5-design)* |
| **`Thomson-20`** | 20 | **`46.09°`** | `7.34e-03` |
| **`Icosa-12`** | 12 | `63.43°` | `1.02e-16` *(exact 5-design)* |
| **`Fib-20`** | 20 | `40.37°` | `4.66e-02` |

#### Regime 1: Ideal Sensors ($\kappa \in [4.5, 8.5]$, Zero Hardware Error)
| Identical Pipeline | `Dodec-20` | **`Thomson-20`** | `Icosa-12` | `Fib-20` | Paired `Dodec − Thom` ($t$, wins) | Verdict |
|---|---:|---:|---:|---:|---:|---:|
| `AngleBins-Pure` (25D) | `74.9 ± 5.2%` | **`77.3 ± 5.4%`** | `56.2 ± 5.0%` | `59.6 ± 4.4%` | `-2.37 ± 4.36` (`t=-2.42`, 4/20) | TIE/LEVEL |
| `SH L=0..2 Quad` (12D) | `76.7 ± 4.8%` | **`93.5 ± 2.4%`** | `54.8 ± 3.8%` | `85.2 ± 4.2%` | `-16.81 ± 4.27` (`t=-17.60`, 0/20) | **THOM WIN** |
| `SH L=0..2 Pinv` (12D) | `76.7 ± 4.8%` | **`93.9 ± 2.2%`** | `54.8 ± 3.8%` | `86.5 ± 3.6%` | `-17.21 ± 4.19` (`t=-18.36`, 0/20) | **THOM WIN** |
| `SH L=0..3 Pinv` (17D) | `69.0 ± 3.9%` | **`82.7 ± 3.8%`** | N/A | `78.2 ± 4.0%` | `-13.76 ± 5.35` (`t=-11.50`, 0/20) | **THOM WIN** |

#### Regime 2: Physical Array (`2.0°` Placement Error, `±10%` Gain Mismatch, `0.08` Readout Noise)
| Identical Pipeline | `Dodec-20` | **`Thomson-20`** | `Icosa-12` | `Fib-20` | Paired `Dodec − Thom` ($t$, wins) | Verdict |
|---|---:|---:|---:|---:|---:|---:|
| `AngleBins-Pure` (25D) | `60.8 ± 4.9%` | `60.1 ± 5.4%` | `42.4 ± 4.6%` | `47.2 ± 2.7%` | `+0.71 ± 5.54` (`t=+0.57`, 12/20) | TIE/LEVEL |
| `SH L=0..2 Quad` (12D) | `60.8 ± 4.9%` | **`70.2 ± 4.7%`** | `41.3 ± 4.1%` | `65.7 ± 4.3%` | `-9.35 ± 6.10` (`t=-6.85`, 0/20) | **THOM WIN** |
| `SH L=0..2 Pinv` (12D) | `60.8 ± 4.9%` | **`70.2 ± 4.4%`** | `41.3 ± 4.1%` | `66.5 ± 4.4%` | `-9.37 ± 5.95` (`t=-7.04`, 0/20) | **THOM WIN** |
| `SH L=0..3 Pinv` (17D) | `54.1 ± 5.0%` | **`64.6 ± 4.8%`** | N/A | `61.7 ± 3.6%` | `-10.45 ± 5.99` (`t=-7.80`, 2/20) | **THOM WIN** |

#### Regime 3: Sharp Lobes ($\kappa \in [10, 16]$) + Same Physical Array Imperfections
| Identical Pipeline | `Dodec-20` | **`Thomson-20`** | `Icosa-12` | `Fib-20` | Paired `Dodec − Thom` ($t$, wins) | Verdict |
|---|---:|---:|---:|---:|---:|---:|
| `AngleBins-Pure` (25D) | `29.1 ± 3.3%` | `28.9 ± 3.7%` | `17.0 ± 2.4%` | `23.6 ± 2.0%` | `+0.23 ± 4.19` (`t=+0.24`, 11/20) | TIE/LEVEL |
| `SH L=0..2 Quad` (12D) | `28.3 ± 3.2%` | **`33.4 ± 4.3%`** | `15.2 ± 2.2%` | `30.5 ± 4.0%` | `-5.09 ± 3.94` (`t=-5.78`, 2/20) | **THOM WIN** |
| `SH L=0..2 Pinv` (12D) | `28.3 ± 3.2%` | **`33.3 ± 4.3%`** | `15.2 ± 2.2%` | `30.6 ± 3.9%` | `-4.99 ± 3.90` (`t=-5.73`, 2/20) | **THOM WIN** |
| `SH L=0..3 Pinv` (17D) | `27.6 ± 2.6%` | **`32.8 ± 4.3%`** | N/A | `29.1 ± 3.3%` | `-5.20 ± 3.97` (`t=-5.86`, 1/20) | **THOM WIN** |

*Mean Ideal `SH L=0..2` rotational jitter:* **`Thomson-20 = 0.1258`** vs. `Fib-20 = 0.1777` vs. `Dodec-20 = 0.2247` vs. `Icosa-12 = 0.3749`.

**Physical Explanation:** Even though `Dodec-20` is an exact spherical 5-design (`1.50e-16`), its vertices cluster at `41.81°` edge distance while leaving **12 large pentagonal gaps** (`37.4°` covering radius at each face center). For localized 3D lobes ($\kappa \ge 4.5$), energy rotating across an empty pentagon vs. a vertex aliases into $L \le 2$ far more severely than on **`Thomson-20`**, whose `46.09°` minimum separation cuts rotational jitter nearly in half (`0.126` vs `0.225`) and wins **9 / 12 preregistered cells** (`0 / 20` sets for `Dodec-20` on `SH L=0..2`). Going from `Icosa-12` to 20 sensors buys **+19 to +39 pts**, confirming that 20 sensors are worth having — at **Thomson-20** coordinates rather than dodecahedron vertices.

---

## 5. Summary of Scientific Positioning (Final Post-Falsification Record)

1. **Unstructured Text Memory & `BasinFormer-1M` (`§4.1–§4.8, §4.10–§4.11`): Not Recommended to Pursue.**
   - Against equal-RAM, equal-byte, and nonlinear baselines, the 5D dodecahedral text-memory engine did not earn its complexity: the 5D lattice showed no detectable gain over uncoupled nodes (10 seeds), `hippo_replay` failed badly past its 64-slot buffer compared to trivial 8 KB bitset 1-NN, `W_pc` lost to an equal-RAM 512 KiB raw vector 1-NN ring buffer in both AUROC and 400–770× query speed, a 10-line random bilinear sketch beat it on XOR (`100%` vs `86–92%`, 9.4× faster), and compressed 512 B Linear Multi-EMA beat it on 500-turn real text (`100%` vs `93.3%`) as well as on `BasinFormer-1M` (`100%` vs `86.7%` unseen paraphrases).
   - The only untested loose end on text is the **8-byte (64-bit) compressed state** row (`70.0%` vs `55.6%` on 15 queries), which would need a much larger query set and stronger binary compressors before drawing any conclusion.
2. **20-Vertex Regular Dodecahedron for 3D Spherical $SO(3)$ Sensing (`§4.9, §4.11–§4.12`): Falsified Against `Thomson-20` + `SH L=0..2`.**
   - Across 150,000 unseen `$SO(3)$` probes (20 object sets × 3 physical regimes), `Dodec-20` scored **0 / 12 preregistered wins** against Coulomb-optimal `Thomson-20` (3 ties on pure angle-bins, **9 decisive losses** on properly determined Spherical Harmonics $L=0..2$ and $L=0..3$, including `76.7%` vs `93.9%` Ideal and `60.8%` vs `70.2%` Physical). For 20-point localized spherical sensing, **`Thomson-20` + `SH L=0..2`** is strictly better unless symmetric platonic mechanical fabrication is the overriding constraint.

See [`DODEC_GROUP_RESEARCH.md`](./DODEC_GROUP_RESEARCH.md) for the subsequent 3-pillar investigation that actually exploits the dodecahedron's exact rotation group ($I \cong A_5$), its 5 inscribed cubes, the `IcosaDodec-32` Sobolev 9-design, and its 4D quaternion double cover (the 600-cell, $2I$).  
See [`ARCHITECTURE_AND_USAGE.md`](./ARCHITECTURE_AND_USAGE.md) for the developer guide, wire protocol spec, and Ollama setup.
