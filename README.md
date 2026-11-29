# 5D-Memory (HyperCortex)

**Sub-millisecond, zero-backprop, CPU-only 5D geometric-oscillator associative memory engine** with spatial/temporal bilinear binding, sparse k-WTA Gardner-Margin point attractors, super-dimensional zero-storage predictive novelty detection, and 8 KB sparse-bitset hippocampal streaming replay.

Designed as both an **open ML research benchmark** (with transparent ablations against Stateless RAG, Linear Multi-Timescale EMA, random 3-regular graphs, and 2D grids) and a **drop-in context-associated memory coprocessor** for local LLMs (e.g., Dolphin Mistral via Ollama).

---

## Headline Results (`v3.2`, Single 2.3 GHz CPU Core, Zero External Python Dependencies)

| Capability | Stateless Cosine RAG | Linear Multi-Timescale EMA | **5D-Memory `v3.2`** |
|---|---:|---:|---:|
| **CPU Inference Latency** ($D = 25$ / $D = 384$) | — | ~0.002 ms | **`0.92 ms`** / **`1.07 ms`** (~1,000 turns/s) |
| **Temporal XOR** *(agreement vs. contradiction across turns)* | 43.3% | 44.7% | **100.0%** *(91.7 ± 4.2% across 3 seeds)* |
| **Conjunctive Context Binding** *(`Factor1 × Factor2` XOR)* | 50.7% | 50.7% | **98.0 ± 2.2%** |
| **500-Turn Ambiguous Context Disambiguation** (500 turns, 25 episodes) | 20.0% R@1 | 100.0% R@1 *(6 KB/mem at 384D)* | **100.0% R@1** *(8-byte 64-bit `basin_fp` at 25D; 93.3% R@1 at 384D real English w/ 512 B)* |
| **65% Masked Cue Attractor Completion** *(16/25 dims zeroed, ZERO memory table)* | 0.000 missing recon | 0.000 missing recon | **85.0% exact 0-bit snap**, **`0.873` cosine** on 16 missing dims ($P=20$); **70.0% / `0.842`** ($P=40$) |
| **0 dB Heavy-Noise Attractor Denoising** ($\sigma = 0.90$, ZERO memory table) | 0.698 raw cos | 0.698 raw cos | **96.7% exact 0-bit snap**, **`0.973` recon cos** ($P=20$); **91.2% / `0.979`** ($P=40$) |
| **Super-Dimensional Zero-Storage Novelty** ($P = 40 > D = 25$, ZERO stored vectors) | N/A | N/A *(linear $\mathbb{R}^{25}$ subspace = 0.500 blind)* | **`0.9196` AUROC** (`0.9983` at $P=20$; `0.8522` at $P=60 = 2.4\times D$) |
| **1-Pass Streaming Continual Learning** (Oldest-25% exact 0-bit snap, zero raw vectors) | — | — | **100.0%** ($P=20$) / **85.0%** ($P=40$) via **8 KB** sparse-bitset hippocampal ring |

### Honest Ablations & Independent Peer-Review Steelman Controls (`§4.10–§4.11`)
We explicitly report what *failed* stronger equal-RAM / equal-byte / nonlinear controls as well as what remained open (see [`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md) §4.10–§4.11):
- **5D Lattice vs. NO Lattice (10 seeds):** No detectable benefit (`Novelty +0.0003 ± 0.0080`; Temporal/Conjunctive XOR differences within noise).
- **Replay Past Eviction (`P=100, 200`):** `hippo_replay` (64-slot buffer) collapses to `2.0% / 0.0%` exact snap past eviction, whereas a trivial **8 KB FIFO bitset 1-NN** gets `100% / 64% / 31.5%`.
- **Equal-RAM (512 KiB) Novelty at $D=384$:** A raw 512 KiB vector ring buffer + cosine 1-NN matches or beats `W_pc` at $P=40, 200, 600$ (`1.000 / 1.000 / 0.796` vs. `1.000 / 0.913 / 0.674`) while running **400–770× faster**.
- **Nonlinear XOR:** A **10-line random bilinear sketch** hits **`100.0 ± 0.0%`** at `0.110 ms/step` (**9.4× faster** than `v3.2`'s `86–92%` at `1.036 ms`).
- **Real-English 500T & `BasinFormer-1M`:** Compressed **512 B Linear Multi-EMA** gets **`100.0%`** vs. `v3.2`'s `93.3%`, and `MiniLM-LinearEMA-1M` beats `BasinFormer-1M` on plain text QA (`100%` vs. `86.7%` unseen paraphrases). At **8 bytes (64-bit)**, `v3.2` led `70.0%` vs. `55.6%` on 15 queries (too small a sample to establish a win).
- **3D Spherical $SO(3)$ Preregistered 20-Set Settlement (`§4.12`, 150,000 unseen probes):** Under identical pure angle-binned and properly determined Spherical Harmonics ($L=0..2$ and $L=0..3$) pipelines across 20 object sets and physical array errors (`2°` placement, `±10%` gain, `0.08` noise), **`Dodec-20` won 0 / 12 preregistered cells** against Coulomb-optimal **`Thomson-20`** (3 ties on pure angle-bins, **9 decisive losses** on `SH L=0..2` / `L=0..3`: `76.7%` vs `93.9%` Ideal, `60.8%` vs `70.2%` Physical, `0/20` sets on `SH L=0..2`). `Dodec-20`'s `41.81°` min angle and 12 pentagonal gaps cause stronger localized-lobe aliasing than `Thomson-20`'s `46.09°` uniform packing.

---

## Where Dodecahedron Math *Actually* Wins: Exploiting $I \cong A_5$ & the 4D 600-Cell ($2I$)

See **[`DODEC_GROUP_RESEARCH.md`](./DODEC_GROUP_RESEARCH.md)** for the complete 3-pillar follow-up investigation once we stopped using the dodecahedron as a random reservoir / static point cloud and actually exploited its exact 60-element rotation group $I \cong A_5$, its 5 inscribed cubes, its dual compound (`IcosaDodec-32`), and its 120-vertex 4D quaternion double cover (the **600-cell**, $2I \subset S^3$):

1. **Pillar 1 — Non-Abelian Dodecahedral State-Space Layers (`Dodec-600Cell-SSM` & `Dodec-5Cube-SSM`):**
   - Trained strictly on short sequences ($L \le 16$) with opaque random tokens:
     - **Canonical 60-State $A_5$ Word Problem (3 seeds):** `12.7K` `Dodec-600Cell-SSM` hits **`100.0%` at $L=10,000$ & $L=50,000$** (`3,125×` OOD) and **`100.0%` under `+0.5% / +2.0%` weight quantization noise** (`600Err=1.13°`), vs. `RoPE-Transformer` (`1.5%`), Mamba-style `Diag-SSM` (`1.8%`), `GRU` (`1.9%`), `Cayley-SO(5)` (`2.0%`), and continuous `Quat-SU(2)` (`67.6%` clean / **`3.2%`** under `0.5%` noise).
     - **5-Cup Swap-and-Cycle + 50% Opaque Distractors (3 seeds):** **`405`-param** `Dodec-5Cube-SSM` (**155× smaller than `GRU`**) hits **`100.0%` at $L=10,000$** (`100.0%` under `+0.5% / +2.0%` noise, `frobErr=0.011`), vs. continuous `Exp-SO(5)` (`18.5%`).
     - **Self-Diagnosing Boundaries:** On non-$A_5$ tasks ($Z_7$, $7 \nmid 60$), snap residuals jump `70×–120×` (`600Err=19.5°`, `frobErr=0.74–1.32`), automatically flagging incompatibility.
2. **Pillar 2 — `IcosaDodec-32` Sobolev 9-Design & `1.08 µs` Zero-Trig 3D Pose/Chirality Alignment:**
   - Plugging `Dodec-20`'s 12 pentagonal holes with the 12 dual icosahedron vertices yields **`IcosaDodec-32`**, which equals **Coulomb-optimal `Thomson-32` to `9.44e-16`**, forms an **exact Spherical 9-Design** (`8.88e-16` $L=0..4$ orthonormality with Sobolev weights `27/840` & `25/840`), and retains **60 exact integer permutations** (`1.08 µs`, `1.9 KB` LUT — **`7.9×` faster & `129×` smaller RAM** than dense interpolation), driving 2-stage Gauss-Newton to **`94.2%` 3D chirality discrimination** (vs `49.95%` blind for `SH`/AngleBins) and **`5.41°` median 3D pose error** under hardware noise.
3. **Pillar 3 — 4D 600-Cell (`2I`) Full-256 `uint8_t` Fixed-Rate `2.00 b/w` Polytope Quantizer:**
   - Packing `16` inner tesseract + `120` mid 600-cell + `120` outer 600-cell = **exact `256` codewords (`1 uint8 / 4 weights`, `4 KB` universal L1 LUT, ZERO training/calibration)** achieves **`10.08 dB`** on isotropic 384D vectors (within `0.08 dB` of trained k-Means PQ-4D `10.16 dB`) and **#1 raw Weight SQNR (`10.08 dB`) across all 36 Linear layers (`10.62M` weights) of real `all-MiniLM-L6-v2`**, beating optimal 1D Lloyd-Max (`9.32 dB`, `+0.76 dB`) and edging fixed-rate 16-bit 8D `E8` (`10.03 dB`) with a **450× smaller codebook** (while 8D `E8` slightly leads downstream embedding cosine `0.605–0.613` vs `0.598`).

---

## Quick Start

```bash
# 1. Build v1 (original), v2 (fixed multi-timescale), and v3.2 (SIMD plastic engine)
make

# 2. Run the end-to-end Python SDK self-test (zero external Python dependencies)
make test

# 3. Run the 3D spherical SO(3) dodecahedron simulation
make bench-3d

# 4. Reproduce all benchmarks & ablations
make bench

# 5. Run the 6 independent peer-review steelman controls + 20-set 3D layout settlement (requires numpy)
python3 benchmark_claude_steelman_controls.py
python3 benchmark_3d_dodec_vs_thomson.py

# 6. Reproduce the 3-Pillar Dodecahedral Group (I = A5) & 4D 600-Cell (2I) research (requires torch/numpy/sentence-transformers)
python3 benchmark_pillar1_quat_600cell_ssm.py
python3 benchmark_pillar1_5cube_ssm.py
python3 benchmark_pillar2_i60_matching.py
python3 benchmark_pillar2b_9design_and_pose.py
python3 benchmark_pillar3_600cell_vq.py
python3 benchmark_pillar3b_llm_2bit_600cell.py
```

### Run with Dolphin Mistral (Ollama)
```bash
ollama pull dolphin-mistral
ollama pull nomic-embed-text

python3 hypercortex_memory.py \
    --chat \
    --model dolphin-mistral \
    --embed-model nomic-embed-text \
    --store ./my_session
```
*(Omit `--embed-model` to run completely offline with the built-in zero-dependency 384D lexical/subword embedder.)*

---

## Documentation & Files

- **[`DODEC_GROUP_RESEARCH.md`](./DODEC_GROUP_RESEARCH.md)** — **3-Pillar follow-up report** exploiting $I \cong A_5$, the 5 inscribed cubes, `IcosaDodec-32` Sobolev 9-Design, and the 4D 600-cell ($2I$) across non-abelian SSMs (`L=50,000`), `1.08 µs` 3D chirality/pose alignment, and real `2.00 b/w` Transformer quantization.
- **[`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md)** — Full forensic audit of v1, mathematical formulation, Mermaid architecture diagram, `v3.0 → v3.1 → v3.2` failure analyses, `BasinFormer-1M` (§4.10), all 6 peer-review steelman controls (§4.11), and the preregistered 20-set 3D layout settlement (§4.12).
- **[`ARCHITECTURE_AND_USAGE.md`](./ARCHITECTURE_AND_USAGE.md)** — Developer manual, CLI flags, Python SDK API, Ollama/Dolphin Mistral setup, and binary stdin/stdout wire protocol specification.
- **[`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp)** — Final `v3.2` C++17 SIMD engine (including native `--mode spherical3d`).
- **[`Dodec_5d_geometric_server_v2.cpp`](./Dodec_5d_geometric_server_v2.cpp)** — Clean fixed v1-wire-compatible multi-timescale baseline.
- **[`Dodec_5d_geometric_server.cpp`](./Dodec_5d_geometric_server.cpp)** — Original v1 server preserved for reproducible v1-vs-v2-vs-v3.2 benchmarking.
- **[`hypercortex_memory.py`](./hypercortex_memory.py)** — Zero-dependency Python SDK & Ollama chat bridge.
- **[`benchmark_pillar1_a5_ssm.py`](./benchmark_pillar1_a5_ssm.py)**, **[`benchmark_pillar1_quat_600cell_ssm.py`](./benchmark_pillar1_quat_600cell_ssm.py)**, **[`benchmark_pillar1_5cube_ssm.py`](./benchmark_pillar1_5cube_ssm.py)** — Pillar 1 non-abelian $A_5$ / 600-cell / 5-inscribed-cube SSM benchmarks (`L <= 16 → L = 10,000`).
- **[`benchmark_pillar2_i60_matching.py`](./benchmark_pillar2_i60_matching.py)** & **[`benchmark_pillar2b_9design_and_pose.py`](./benchmark_pillar2b_9design_and_pose.py)** — Pillar 2 zero-trig `I-60` alignment, `IcosaDodec-32` Sobolev 9-design, 3D chirality, and C++ microsecond benchmarks.
- **[`benchmark_pillar3_600cell_vq.py`](./benchmark_pillar3_600cell_vq.py)** & **[`benchmark_pillar3b_llm_2bit_600cell.py`](./benchmark_pillar3b_llm_2bit_600cell.py)** — Pillar 3 4D 600-cell (`2I`) fixed-rate `2.00 b/w` polytope vector quantizer and real `all-MiniLM-L6-v2` 36-layer weight quantization benchmarks.
- **[`benchmark_claude_steelman_controls.py`](./benchmark_claude_steelman_controls.py)** & **[`benchmark_3d_dodec_vs_thomson.py`](./benchmark_3d_dodec_vs_thomson.py)** — All 6 independent peer-review steelman controls and the preregistered 20-set (`150,000` probe) 3D layout settlement.
- **[`basin_former_1m.py`](./basin_former_1m.py)** & **[`benchmark_basin_vs_transformer_1m.py`](./benchmark_basin_vs_transformer_1m.py)** — ~1M-parameter Basin-conditioned Causal Transformer prototype and 5-way `all-MiniLM-L6-v2` comparison against `Standard-Transformer-1M` and `MiniLM-LinearEMA-1M`.
- **[`benchmark_3d_spherical_dodec.py`](./benchmark_3d_spherical_dodec.py)**, **[`benchmark_context_memory.py`](./benchmark_context_memory.py)**, **[`benchmark_v3_research.py`](./benchmark_v3_research.py)**, **[`benchmark_ablations_and_scaling.py`](./benchmark_ablations_and_scaling.py)** — Reproducible zero-dependency benchmark suites.
