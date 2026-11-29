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

### Honest Ablations Included
We explicitly report what *didn't* beat simpler baselines as well as what did (see [`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md)):
- On purely linear contextual tasks, a 4-band **Linear Multi-Timescale EMA** matches fixed-weight `v2` at lower compute (which motivated `v3`'s nonlinear bilinear binding and dual local plasticity).
- **When does the regular dodecahedron *itself* beat a random 3-regular graph?**
  - On **unstructured text embeddings** ($\mathbb{R}^{384}$, no 3D rotational symmetry), `--poly rand3reg` ties `--poly dodec` across all 6 metrics—proving the gain there comes from 3-regular bilinear edge binding + sparse k-WTA plasticity, not Platonic symmetry.
  - On **3D spherical $SO(3)$ data ($S^2$)** (3D molecular shells, 360° LiDAR, spherical weather/attitude), the **true regular dodecahedron crushes `rand3reg`** because every hop shell is an exact constant geodesic angle ($\pm 0.00^\circ$: `41.81°`, `70.53°`, `109.47°`, `138.19°`, `180.00°`): **94.2% vs. 60.0%** on 3D twin-peak isomers (+34.2 pts), **69.0% vs. 43.0%** on unseen-rotation 3D memory recall (+26.0 pts; 93.0% R@5 via 8-byte `basin_fp`), and **90.0% vs. 48.8%** on 3D angular velocity / geodesic transport (+41.2 pts)!
- **BasinFormer-1M vs. Standard Transformer-1M & Linear EMA (`§4.10`):** With real 384D `all-MiniLM-L6-v2` embeddings, a simple 4-scale Linear EMA (`MiniLM-LinearEMA-1M`, `3,072 B`) hits `100%` on unseen paraphrases and short context, beating a lossy random-projection `5D-Memory` bottleneck (`86.7%` Full / `75.0%` 8-Byte) on plain text QA—while **`BasinFormer-1M 8-Byte` still beats a pure 1M raw-text Transformer** (`75.0%` vs `26.7%` unseen paraphrases; `83.3%` vs `75.0%` multi-turn context from **8 bytes**), and **`5D-Memory W_pc` crushes Linear EMA on zero-storage 18-fact episodic familiarity (`0.9861` vs `0.7407` AUROC)**.
- Random-noise generative dream-replay suffered mode collapse during 1-pass streaming, whereas **1-Pass Local Storkey** (zero buffer) and **8 KB Sparse-Bitset Hippocampal Replay (`hippo_replay`)** solved catastrophic forgetting.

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

- **[`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md)** — Full forensic audit of v1, mathematical formulation, Mermaid architecture diagram, `v3.0 → v3.1 → v3.2` failure analyses, and all 10 empirical benchmark tables (including §4.9 3D $SO(3)$ spherical simulation and §4.10 `BasinFormer-1M` vs. `Standard-Transformer-1M`).
- **[`ARCHITECTURE_AND_USAGE.md`](./ARCHITECTURE_AND_USAGE.md)** — Developer manual, CLI flags, Python SDK API, Ollama/Dolphin Mistral setup, and binary stdin/stdout wire protocol specification.
- **[`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp)** — Final `v3.2` C++17 SIMD engine (including native `--mode spherical3d`).
- **[`Dodec_5d_geometric_server_v2.cpp`](./Dodec_5d_geometric_server_v2.cpp)** — Clean fixed v1-wire-compatible multi-timescale baseline.
- **[`Dodec_5d_geometric_server.cpp`](./Dodec_5d_geometric_server.cpp)** — Original v1 server preserved for reproducible v1-vs-v2-vs-v3.2 benchmarking.
- **[`hypercortex_memory.py`](./hypercortex_memory.py)** — Zero-dependency Python SDK & Ollama chat bridge.
- **[`basin_former_1m.py`](./basin_former_1m.py)** & **[`benchmark_basin_vs_transformer_1m.py`](./benchmark_basin_vs_transformer_1m.py)** — ~1M-parameter Basin-conditioned Causal Transformer prototype and 5-way `all-MiniLM-L6-v2` comparison against `Standard-Transformer-1M` and `MiniLM-LinearEMA-1M` *(requires `torch`, `numpy`, `sentence-transformers`)*.
- **[`benchmark_3d_spherical_dodec.py`](./benchmark_3d_spherical_dodec.py)**, **[`benchmark_context_memory.py`](./benchmark_context_memory.py)**, **[`benchmark_v3_research.py`](./benchmark_v3_research.py)**, **[`benchmark_ablations_and_scaling.py`](./benchmark_ablations_and_scaling.py)** — Reproducible zero-dependency benchmark suites.
