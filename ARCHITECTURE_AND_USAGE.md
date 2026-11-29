# HyperCortex 5D Geometric-Oscillator Memory — Developer & Integration Guide

This guide covers building, running, testing, and integrating [`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp) (`v3.2`) and [`hypercortex_memory.py`](./hypercortex_memory.py) with local LLMs such as **Dolphin Mistral** via Ollama.

---

## 1. Repository / Workspace Files

| File | Role |
|---|---|
| [`Dodec_5d_geometric_server.cpp`](./Dodec_5d_geometric_server.cpp) | Original v1 server (untouched reference) |
| [`Dodec_5d_geometric_server_v2.cpp`](./Dodec_5d_geometric_server_v2.cpp) | Rebuilt fixed multi-timescale v2 server (wire-compatible with v1) |
| [`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp) | **Final `v3.2` SIMD engine**: bilinear binding + dual local plasticity + 8 KB bitset hippocampal replay |
| [`hypercortex_memory.py`](./hypercortex_memory.py) | Zero-dependency Python SDK, calibrated dual-path memory store & Ollama / Dolphin Mistral chat bridge |
| [`benchmark_context_memory.py`](./benchmark_context_memory.py) | 500-turn contextual memory benchmark (v1 vs. Stateless RAG vs. Linear Multi-EMA vs. v2) |
| [`benchmark_v3_research.py`](./benchmark_v3_research.py) | 5-part research benchmark (Temporal XOR, Conjunctive XOR, k-WTA Attractors, Super-Dim Novelty, 500-turn check) |
| [`benchmark_ablations_and_scaling.py`](./benchmark_ablations_and_scaling.py) | Deep ablation suite (SIMD speed, 3-seed topology ablation, 6-way 1-pass streaming showdown, 384D Real-English 500-turn benchmark) |
| [`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md) | Complete scientific report with equations, failure analysis, and all raw benchmark tables |

---

## 2. Quick Start: Build & Verify

### Compile `v3.2` (Recommended — AVX2/FMA Optimized)
```bash
g++ -O3 -march=native -ffast-math -std=c++17 -Wall -Wextra \
    ./Dodec_5d_geometric_server_v3.cpp \
    -o ./dodec_5d_server_v3
```
*(Expected latency on x86-64 CPU: ~0.92 ms/turn at 25D, ~1.07 ms/turn at 384D.)*

### Run the End-to-End Python SDK Self-Test
```bash
python3 ./hypercortex_memory.py --self-test
```
Verifies: 384D ingestion, disk save/reload persistence, sudden needle recall, verbatim ambiguous-context disambiguation, calibrated `LOW`/`NONE` confidence on unrelated queries, and zero-storage predictive surprise.

### Re-Run All Benchmarks
```bash
python3 -u ./benchmark_context_memory.py
python3 -u ./benchmark_v3_research.py
python3 -u ./benchmark_ablations_and_scaling.py
```

---

## 3. Running with Dolphin Mistral (Ollama)

No Python packages are required — [`hypercortex_memory.py`](./hypercortex_memory.py) uses only the Python standard library.

### Mode A: Offline Built-in 384D Embedder + Dolphin Mistral
```bash
ollama pull dolphin-mistral
python3 ./hypercortex_memory.py \
    --chat \
    --model dolphin-mistral \
    --store ./my_hypercortex_session
```

### Mode B: Neural Dense Embeddings (`nomic-embed-text`) + Dolphin Mistral *(Best Semantic Quality)*
```bash
ollama pull dolphin-mistral
ollama pull nomic-embed-text
python3 ./hypercortex_memory.py \
    --chat \
    --model dolphin-mistral \
    --embed-model nomic-embed-text \
    --store ./my_hypercortex_session
```
This automatically detects `nomic-embed-text`'s embedding dimensionality (768D) and launches `dodec_5d_server_v3 --input-dim 768 --output-dim 128 --stream-rule hippo_replay`.

### Programmatic Python API
```python
from hypercortex_memory import HyperCortexMemory, OllamaEmbedder

mem = HyperCortexMemory(
    storage_prefix="./session_mem",
    binary="./dodec_5d_server_v3",
    embedder=OllamaEmbedder("nomic-embed-text"),  # or omit for zero-dep 384D embedder
    output_dim=128,
)

# Ingest turns (auto-consolidates novel turns into 131K plastic synapses via 8KB hippo_replay)
mem.add_turn("My emergency cabin router password is CopperFalcon88.", role="user")
mem.add_turn("We are tuning the ESP32-S3 ST7789 SPI clock to 40MHz.", role="user")

# Non-mutating dual-path retrieval (handles BOTH sudden needle jumps & ambiguous follow-ups)
hits = mem.retrieve("What was the cabin router password?", top_k=3, mode="auto")
for h in hits:
    print(h.confidence, round(h.score, 3), f"ham={h.hamming_dist}/64", h.record.text)

# Zero-storage novelty check (scalar local predictive surprise ||z - W_pc z||^2)
surprise = mem.check_novelty("Completely unseen topic about medieval shipbuilding.")

# Save both the binary 5D universe (.universe.bin) and memory ledger (.ledger.json)
mem.close()
```

---

## 4. `dodec_5d_server_v3` CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--steps <int>` | `2` | Dynamical steps per `PROCESS`/`PROBE` call |
| `--input-dim <int>` | `25` | Input float vector dimensionality (e.g., `25`, `384`, `768`) |
| `--output-dim <int>` | `128` | Output context vector dimensionality (balanced evenly across 4 timescale bands) |
| `--seed <uint32>` | `42` | Deterministic RNG seed for fixed projections & sparse connectivity |
| `--lr <float>` | `0.85` | Local predictive-coding plasticity learning rate (`W_pc`) |
| `--stream-rule <mode>` | `hippo_replay` | 1-pass streaming rule for `CONSOLIDATE_STREAM`: `hippo_replay` (8 KB sparse bitset replay, best retention), `storkey1` (zero-buffer local Storkey), `hebb_tf` (zero-buffer commutative Tsodyks-Feigel'man), or `gardner` |
| `--dream-replay <int>` | `0` | Generative random-noise dream-replay count (only used when `--stream-rule gardner`; see `RESEARCH_REPORT.md` §4.6 on mode collapse) |
| `--poly <mode>` | `dodec` | Internal 20-vertex graph: `dodec` (regular dodecahedron) or `rand3reg` (random 3-regular ablation) |
| `--lattice <mode>` | `5d` | Inter-node lattice: `5d` (`4^5` hypercube), `2d` (`32×32` grid), or `none` (isolated nodes) |
| `--mode <mode>` | `vector` | Input front-end: `vector` (arbitrary `input_dim` embeddings) or `spherical3d` (native 20-float $S^2$ sensor scans with $SO(3)$-invariant dodecahedral hop-shell + pentagonal bispectrum + online Welford self-calibration at ~0.87 ms/scan) |
| `--state <path>` | `dodec_universe_5d_plastic_v3.bin` | Binary persistence file (stores node state, `W_pc`, `W_attr`, `D_rec`, 8 KB `hippo_ring`, and spherical Welford stats) |
| `--quiet` | off | Suppress startup diagnostics on `stderr` |

### Native 3D Spherical Mode (`--mode spherical3d`)
```python
from hypercortex_memory import Dodec5DClient

with Dodec5DClient(mode="spherical3d", poly="dodec", output_dim=128) as eng:
    # Exact 20 equidistant (x, y, z) unit-sphere sampling points of the regular dodecahedron
    verts = eng.get_vertices()

    # Stream raw 20-float sensor scans (e.g. 360-deg LiDAR, molecular shell, spherical field)
    fp, ctx128 = eng.process(raw_20_float_scan)          # ~0.87 ms/scan (1,150+ scans/sec)
    surprise   = eng.surprise(rotated_20_float_scan)     # SO(3)-invariant zero-storage novelty
```

---

## 5. Binary Stdin/Stdout Wire Protocol (`v3.2`)

On startup, the server writes `DODEC_5D_PLASTIC_V3_READY\n` to `stdout`. All integers and IEEE-754 floats are native little-endian binary. In `--mode spherical3d`, `wire_in = 20` floats.

| Command (`\n`-terminated) | Input Payload (`stdin`) | Output Payload (`stdout`) | Description |
|---|---|---|---|
| `PROCESS` | `float[wire_in]` | `uint64 fp`, `uint32 sz`, `float[sz]` | Mutates live 5D universe; returns 64-bit multi-band LSH `basin_fp` + `output`. |
| `PROBE` | `float[wire_in]` | `uint64 fp`, `uint32 sz`, `float[sz]` | Non-mutating contextual probe from current live state. |
| `PROBE_CUE` | `float[wire_in]` | `uint64 fp`, `uint32 sz`, `float[sz]` | Non-mutating stateless cue probe from neutral state. |
| `CONSOLIDATE` | `float[wire_in]` | `float surp`, `uint64 fp`, `uint32 sz`, `float[sz]` | Multi-epoch Gardner + predictive-coding consolidation (for offline/interleaved consolidation). |
| `CONSOLIDATE_STREAM` | `float[wire_in]` | `float surp`, `uint64 fp`, `uint32 sz`, `float[sz]` | Single-pass streaming consolidation using `--stream-rule` (default `hippo_replay`). |
| `PROBE_SPARSE` | `float[wire_in]` | `uint64 fp`, `uint32 sz`, `float[sz]`, `uint32 rsz`, `float[rsz]` | Pre-relaxation sparse k-WTA hash, code slice, and decoded input. |
| `RECALL_ATTRACTOR` | `float[wire_in]` | `float energy`, `uint64 fp`, `uint32 sz`, `float[sz]`, `uint32 rsz`, `float[rsz]` | 8-step discrete sparse k-WTA attractor snap + reconstructed input `recon`. |
| `SURPRISE` | `float[wire_in]` | `float surprise` | Non-mutating zero-storage predictive surprise MSE $\|z - W_{\text{pc}} z\|^2$. |
| `GET_VERTICES` | *(none)* | `uint32 20`, `float[60]` | Returns the 20 equidistant `(x, y, z)` unit-sphere dodecahedron sampling coordinates. |
| `RESET` | *(none)* | `uint8 ok` | Resets dynamic state (`x, y, phase, vertices, edges, prev_sphere`) while keeping plastic weights intact. |
| `RESET_ALL` | *(none)* | `uint8 ok` | Resets dynamic state, plastic synapses (`W_pc`, `W_attr`, `D_rec`, `hippo_ring`), and Welford stats. |
| `SAVE_STATE` | *(none)* | `uint8 ok` | Writes complete state + plastic synapses + 8 KB hippocampal ring + Welford stats to `--state`. |
| `SHUTDOWN` | *(none)* | *(exits)* | Saves state and exits cleanly. |
