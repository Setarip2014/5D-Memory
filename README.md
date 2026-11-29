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

- **[`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md)** — Full forensic audit of v1, mathematical formulation, Mermaid architecture diagram, `v3.0 → v3.1 → v3.2` failure analyses, `BasinFormer-1M` (§4.10), all 6 peer-review steelman controls (§4.11), and the preregistered 20-set 3D layout settlement (§4.12).
- **[`ARCHITECTURE_AND_USAGE.md`](./ARCHITECTURE_AND_USAGE.md)** — Developer manual, CLI flags, Python SDK API, Ollama/Dolphin Mistral setup, and binary stdin/stdout wire protocol specification.
- **[`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp)** — Final `v3.2` C++17 SIMD engine (including native `--mode spherical3d`).
- **[`Dodec_5d_geometric_server_v2.cpp`](./Dodec_5d_geometric_server_v2.cpp)** — Clean fixed v1-wire-compatible multi-timescale baseline.
- **[`Dodec_5d_geometric_server.cpp`](./Dodec_5d_geometric_server.cpp)** — Original v1 server preserved for reproducible v1-vs-v2-vs-v3.2 benchmarking.
- **[`hypercortex_memory.py`](./hypercortex_memory.py)** — Zero-dependency Python SDK & Ollama chat bridge.
- **[`benchmark_claude_steelman_controls.py`](./benchmark_claude_steelman_controls.py)** — All 6 independent peer-review steelman controls (10-seed no-lattice, `P=200` replay past eviction + 8 KB bitset 1-NN, equal-RAM 512 KiB novelty, 10-line random bilinear XOR, compressed equal-byte Linear EMA, and `Dodec-20` vs `Fibonacci-20` / `Thomson-20` / Spherical Harmonics $L=4$).
- **[`benchmark_3d_dodec_vs_thomson.py`](./benchmark_3d_dodec_vs_thomson.py)** — Preregistered 20-set (`150,000` unseen `$SO(3)$` probes) paired showdown comparing `Dodec-20`, `Thomson-20`, `Icosa-12`, and `Fib-20` under identical pure angle-binned & Spherical Harmonics ($L=0..2$, $L=0..3$) pipelines with physical sensor imperfections.
- **[`basin_former_1m.py`](./basin_former_1m.py)** & **[`benchmark_basin_vs_transformer_1m.py`](./benchmark_basin_vs_transformer_1m.py)** — ~1M-parameter Basin-conditioned Causal Transformer prototype and 5-way `all-MiniLM-L6-v2` comparison against `Standard-Transformer-1M` and `MiniLM-LinearEMA-1M` *(requires `torch`, `numpy`, `sentence-transformers`)*.
- **[`benchmark_3d_spherical_dodec.py`](./benchmark_3d_spherical_dodec.py)**, **[`benchmark_context_memory.py`](./benchmark_context_memory.py)**, **[`benchmark_v3_research.py`](./benchmark_v3_research.py)**, **[`benchmark_ablations_and_scaling.py`](./benchmark_ablations_and_scaling.py)** — Reproducible zero-dependency benchmark suites.
