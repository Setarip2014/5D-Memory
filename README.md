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

## Dodecahedron Group ($I \cong A_5$) & 4D 600-Cell ($2I$) Follow-Up + Round-2 Peer-Review Verification

See **[`DODEC_GROUP_RESEARCH.md`](./DODEC_GROUP_RESEARCH.md)** for both Round-1 exploration and **Round-2 adversarial peer-review verification** across all three pillars — documenting exact retractions, narrowings, and the narrow regimes where dodecahedral group math genuinely holds up:

1. **Pillar 1 — Non-Abelian Dodecahedral SSMs (`10 Seeds`, Strict Zero-Leakage Freeze):**
   - **Narrowed vs. Generic Discrete Learners:** Under full-coverage data (`N_train = 25,000`, 10 seeds), a steelman **`GenericDiscrete-60 FSA`** (`43.3K`, **zero group prior**) ties `Dodec-600Cell-SSM` (`12.7K`) at **`100.0% (10/10)` at $L=10,000$** and `+2.0%` noise (both beating a genuinely converged **`LSTM-224H`** `100.0% → 19.0%` and continuous `Quat-SU(2)` `74.9% / 10.3%` noisy). On 5-cup tasks (`K=5`), `GenericDiscrete-5` (`405` params) matches `Dodec-5Cube` (`10/10`) on $A_5$ and **crushes it `10/10` vs `0/10`** on single-swap $S_5$ (`20.0%` chance, flagged via `frobErr: 0.094 → 0.413`).
   - **What Genuinely Survives:** **Compositional unseen-transition generalization** — when 25% (`180/720`) of `(token, state)` transitions are strictly held out from training, BOTH `EmpiricalFSA-60` and `GenericFSA-60` collapse to **`1.7%` (`0/10`)** at $L=10,000$, while `Dodec-600Cell-SSM` (`48` transition params/head) extrapolates zero-shot to **`100.0%` on `8/10` seeds** (`80.3%`) with **`10/10` pre-test self-diagnosis** (`3.1°–7.7°` solved vs `18.2°–19.6°` unconverged).
2. **Pillar 2 — `IcosaDodec-32` (`== Thomson-32`) Sobolev 9-Design & Chirality Retraction:**
   - **Chirality Claim Retracted:** Spherical harmonic bispectra are **NOT** blind to chirality in general — odd-parity Wigner-3j invariants on the same 9-design starting at `Im B(2,3,4)` (`82.9%` ideal / `67.2%` phys in `1.06 µs`) and the full $L \le 4$ odd bank (`B(2,3,4)` + 41 odd trispectra) achieve **`99.87%` ideal / `95.71%` physical in `4.11 µs`**, **beating** `2-Stage I-60 LUT + Top-2 GN` (`95.92%` / `93.24%`, `19/20` phys sets, `t=+5.65`, **`265.8×` faster**!).
   - **Full End-to-End C++ Timing:** Stage-2 Gauss-Newton (`272.0 µs`) dominates `99.2%–99.6%` of total runtime (`274 µs` 1v1 / `1,092 µs` pair), cutting total speedup over `Dense-60 + GN` to `1.13× / 1.07×` (leaving only a `1.9 KB` vs `246 KB` MCU memory niche when explicit 3D pose recovery `5.47°` is needed).
3. **Pillar 3 — 4D 600-Cell (`2I`) `2.00 b/w` Quantizer vs. `Pip-Cardputer` Real Ternary `minGRU`:**
   - **Falsified for QAT From Scratch (`Pip-Cardputer`):** At strictly equal Flash bytes on `TinyStories` (`Pip minGRU + SWA`, 3 seeds), **`Pip T5` ternary (`1.60 b/w`, `+25%` params: `1.6079–1.6139 BPB`) and `1D Lloyd-Max Int2` (`1.6115–1.6117 BPB`) BEAT `4D 600-Cell (2I)` (`1.6165–1.6237 BPB`, `0/3` wins)**; `Pip T5` QAT (`PPL 6.90–6.95`) also beats all 2-bit PTQ methods (`PPL 7.70–7.96`).
   - **What Genuinely Survives (Zero-Calibration PTQ Niche):** On converged FP32 `Pip minGRU` weights (and 36-layer `all-MiniLM-L6-v2` weights), `4D 600-Cell Full-256` (`2.00 b/w`, 0-train) hits **`10.12 dB` (`PPL 7.73`)**, beating `Lloyd-Max` (`9.37 dB`, `PPL 7.96`) and `T5` (`5.84 dB`, `PPL 11.87`), matching `1.8 MB` fixed-16b `E8` (`PPL 7.70`) with **zero runtime codebook reads** and **`1.04×` portable scalar C (`-O2`, NO `pshufb`) throughput parity with `Pip T5`** (`5.01` vs `5.23 ms/tok`, saving `8 KB` SRAM at full `Pip v15c` `7.0 MB` scale).

---

## Hypercubic Dodec Neural Networks (`Q_k □ D_20`) — 3-Path Investigation

See **[`HYPERCUBIC_DODEC_NN_RESEARCH.md`](./HYPERCUBIC_DODEC_NN_RESEARCH.md)** for our direct head-to-head test of replacing `O(N²)` 2D matrices with Hypercubic-Dodec NNs across three distinct paradigms (strictly equal total parameters vs. `Dense-2D`, `2D-Grid`, `Pure-Hypercube`, `Monarch`, and `Hypercube × Random-3-Regular-20`):

- **What Worked (Wide `O(N log N)` / Structured Mixing vs. Narrow `N × N` Dense):**
  - **Path A (100% Local Non-Backprop Centered EP, 5 seeds):** Wider sparse meshes (`N=160`) beat narrow `Dense-2D` (`N=101`) `5/5` seeds (`98.5%` vs `97.2%` damped, `98.6%` vs `96.7%` undamped — within `0.3%` of Backprop `98.8%` with zero backprop!).
  - **Path B (`TinyStories` Causal LM & Compiled C++ `-O3`):** **`Monarch (8×20, d=160)` (`2.2934 BPB`)** and **`Pure-Hypercube Q_7 (d=128)` (`2.2969 BPB`)** beat narrow `Dense-2D (d=62)` (`2.3158 BPB`) on `3/3` seeds at equal `~68.7K` params (`3×` fewer mixer MACs), and compiled C++ `O(N log N)` mixing achieves real **`15.2×` (`N=320`) to `125.6×` (`N=2560`) CPU speedups**.
- **What Failed (The `Dodec-20` Factor & Weight-Shared Fixed-Point Meshes):**
  - **Zero unique dodecahedron advantage:** `Hypercube × Dodec-20` lost `0/3` seeds to `Monarch`, `Pure-Hypercube`, and `Hypercube × Rand3Reg-20` (`2.3051 BPB`) on `TinyStories` LM (`2.3145 BPB`), finished last (`0/4`) under non-backprop local layer-wise training (`96.75%` vs `Monarch 97.85%`), tied `Rand3Reg-20` in Equilibrium Propagation (`+0.06%`), and rang MORE (`0.147` vs `0.085`) than bipartite `Pure-Hypercube` under undamped inhibitory dynamics.
  - **Path C (`~3.0K`-param Weight-Shared Phantom DEQ Thinking Mesh):** `Dense-2D MLP` (`97.7%` Digits / `80.0%` Distant XOR) crushed all weight-shared DEQ meshes (`60.2%–70.7%` Digits / `6.3%–12.6%` XOR), including the `A₅` chiral cyclic variant (`59.5%` / `7.9%`).

- **Cardputer `≤ 1M` Synthesis (`~0.6M` Params, Equal `~114 KB` Flash, 3 Seeds — Real Win Found!):** Replacing half of `Pip`'s positive-real `minGRU` channels with rotational recurrence beat `Pip-Baseline-T5` (`8.15 PPL`) `3/3` seeds at `1.0×` Flash speed and `O(1)` RAM — **`Pip-QuatSU2-T5` (`8.02 PPL`, `-0.13`)** and the even simpler **`Pip-ComplexU1-T5` (`7.90 PPL`, `-0.25 PPL`, `0` extra RAM, `< 0.1 ms/tok` ESP32-S3 overhead!)**, while `Transformer-T5` trailed at `10.99 PPL` and `Monarch-FFN` degraded inside `T5` ternary QAT (`8.64 PPL`).
- **Full `20V + 30E + 12F` (`62`-Cell) Hodge-VEF CW 2-Complex (`B₁ @ B₂ == 0`, Diam `5 → 3`):** Coupling vertices, oriented edges, and oriented pentagonal faces delivers a **massive genuine win on spherical vector-field & CW/CCW chiral vortex flows under unseen 3D `SO(3)` rotations** (**`91.83%`** vs `77.83%` `Dense-2D`, `65.29%` `Random 2-Complex`, and `49.83%` `Vertex-Only Dodec`, 5 seeds), **but** on non-spherical `TinyStories` LM it still loses `0/3` seeds to the matched `Random 2-Complex` (`2.3048` vs `2.2941 BPB`).
- **`9 × 9` Resting-Phase Grid → Mountain-Range Topology (`H₀ + H₁` TDA, 5 Seeds, `~14K` Equal Params):** Letting a learned `9×9` sheet settle before reading exact C++ differentiable `H₀ + H₁` persistent homology genuinely heals stroke-break gaps (**`91.1%` Scalar / `89.0%` Dodec** vs `80.1%` Raw-Pixel TDA & `86.1%` CNN), denoises Raw TDA (`+29.5% / +18.5%`), and retains **`83.6%` / `80.6%` zero-shot on unseen 90°/180°/270° rotated real digits** where a CNN collapses (`18.0%`). **Honest control:** `Scalar 9×9 Sheet + TDA (0 Dodec)` beats `Dodec 9×9 Sheet (SU2) + TDA` on `7/8` vision metrics, while compiled C++ `-O3` scaling (`9×9 → 1024×1024`, `8192×8192` projected) shows `O(N)` relaxation/plaquette (`2.25 GiB`) vs `O(N log N)` full-res TDA (`~23 s` single-threaded), motivating coarse-pyramid TDA pooling (`64×64–256×256`, `0.31–8.6 ms`) at `8k × 8k`.

---

## State-Tracking Limits, `Pip-Cardputer` Eigenvalues & Unsupervised Krohn-Rhodes Discovery

See **[`KROHN_RHODES_AND_STATE_TRACKING.md`](./KROHN_RHODES_AND_STATE_TRACKING.md)** for a three-track deep dive directly testing `arXiv:2603.01959`, `arXiv:2411.12537` (Grazzi et al.), `arXiv:2402.17002` (HyperCube), and `arXiv:2602.07599` (Rational Transductors):

1. **Track 1 — `S₃` Learning Gap & `A₅` Finite-Depth Wall (`arXiv:2603.01959`, 5 Seeds):** Decoupling `(a, b)` + `h₀=1` + unbiased angle `e^{iθ}` lifts 2-layer Complex-`U(1)` on `S₃` from `45.1% → 99.9%` at `L=16`, and linear probing verifies gradient descent discovers the exact Krohn-Rhodes split (**`Layer-1 Z₂ Parity = 100.0 ± 0.0%`**); `L=256` still collapses (`18.1%`) due to **`1.75°/step` residual Layer-1 phase drift**. On non-solvable `A₅`, Complex-`U(1)` fails at **Depth 1, 2, AND 4 (`1.6–2.0%` at `L=256`, `0/15` seeds)**, while **`1-Layer Continuous Quat-SU(2)` (ZERO hardcoded `2I` lattice!) hits `100.0 ± 0.0%` through `L=256` (`5/5` seeds)**.
2. **Track 2 — `Pip-Cardputer` Eigenvalue Staircase & Confounder Audit (`arXiv:2411.12537`):** In `Pip T5` ternary weights, `PosReal (0,1)` (`Baseline`, `100% PosDecay-Tanh`, `100% AbsTanh`) solves Flip-Flop (`100%`) only and collapses to constant-class chance on Parity `L=128` (`12/15` seeds constant-class, `50.0%–50.5%` BalAcc); **`100% Pip-PureSigned-T5`** directly unlocks Parity (**`99.7 ± 0.4%` `L64`, `83.8 ± 15.5%` BalAcc `L128_last`, `0/5` constant**); `Complex-U(1)` & `Quat-SU(2)` unlock Mod-3 (`86.9% / 87.4%` `L64`). **Confounder audit (3 seeds, `~115 KB` Flash, `240` & longer-horizon `500` steps still far from convergence):** For both complex `U(1)` rotation and negative real decay, **no clear LM effect is established at 3 seeds**; a 10-repeat `σ = 1e-6` perturbation test on Seed `42` `Pip-PureSigned-T5` spans **`7.6641–7.8146` (range `0.1505 PPL`, sample SD `0.0480`)**, placing all `0.01–0.08 PPL` gaps among `tanh(hp)` variants inside single-seed `T5` STE sensitivity. Signed `tanh(hp)` alone gives **`-0.20 PPL` (`3/3` seeds)** at both `240` (`8.11 → 7.91`, `62.5%` of `PureSigned` / `71.4%` of `AbsTanh`) and `500` steps (`6.55 → 6.35`, `74.1%` / `83.3%`).
3. **Track 3 — Unsupervised Group Discovery, Krohn-Rhodes Stretch & Pre-Registered Alarm:**
   - **Many-fit per-fit `HyperCube` vs. `Dodec-SU(2)` (`10` fresh splits `[100..109]`):** Across **`50` independent `A₅` fits/model**, structure-agnostic `HyperCube-CV` (zero group prior; picks `d=3` on `9/10` splits) **ties `Dodec-SU(2)` `25/50` (`50.0%`) on per-fit `HO > 95%`** with higher mean/median HO (`88.5% / 95.0%` vs. `64.2% / 75.0%`), while per-fit `Cont-L1000 > 95%` is `15/50` (`30.0%`, CI `[19.1, 43.8]`) vs. `25/50` (`50.0%`, CI `[36.6, 63.4]`); `HyperCube-Fixed (d=6)` is `0/50`. On `S₅` (`30` fits/model), all models are `0/30` on `HO > 95%` / `Cont-L1000` (`HyperCube` mean HO `58.7%–62.3%` vs. `Dodec` `30.7%`). (`Table-L1000 > 95%` matched exact 1-step recovery `240/240` times and is not independent evidence.)
   - **Krohn-Rhodes `245`-step stretch + `Cayley` vs. `matrix_exp` diagnostic (`Dry245` cause remains open):** Unsupervised token separation holds (`1.000 AUROC`, `10/10`), **but** unsupervised Cayley KR collapses on `Dry245` (`16.2%` `S₃` / `2.0%` `A₅`) vs. `WFA` (`75.4%` / `59.6%`). Under a diagnostic **true-label gate**, every `S₃` flip (`30/30`) & `A₅` involution (`10/10`) fails under `Cayley` (`U² h` = `neither`, `min |eig+1| ≈ 0.31`, unable to hit `-1`), whereas **`matrix_exp`** hits `-1` (`min |eig+1| ≤ 0.013`), puts `U² h` near `+h`, and lifts `Dry245` to **`86–88%` (`S₃`) / `78–87%` (`A₅`)**; residual short-gap drift and unsupervised `matrix_exp` remain open.
   - **Pre-registered mismatch cutoff falsified:** Sequence-closure discrete-`2I` snapping raises ranking to `AUROC = 0.900` (from `0.750` 1-step), **but** single-run optimization traps on valid subgroups (`Calib Z_5 = 58.5%`) force the frozen cutoff (`61.5%`) above `4/5` true mismatches (`TPR = 20%`).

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

# 6. Reproduce the 3-Pillar Dodecahedral Group (I = A5) & 4D 600-Cell (2I) research + Round-2 verifications
python3 benchmark_pillar1_quat_600cell_ssm.py
python3 benchmark_pillar1_5cube_ssm.py
python3 benchmark_pillar1d_decisive_10seed.py --exp all
python3 benchmark_pillar2_i60_matching.py
python3 benchmark_pillar2b_9design_and_pose.py
python3 benchmark_pillar2c_chiral_wigner3j.py
python3 benchmark_pillar3_600cell_vq.py
python3 benchmark_pillar3b_llm_2bit_600cell.py
python3 benchmark_pillar3c_pip_mingru_600cell.py

# 7. Reproduce the Hypercubic Dodec NN 3-Path Investigation, Cardputer <=1M Synthesis, 62-Cell Hodge-VEF & 9x9 Mountain-Range TDA
python3 benchmark_hyperdodec_pathA_eqprop.py --only all --seeds 5 --epochs 25
python3 benchmark_hyperdodec_pathB_wide_mixer.py --only all --lm-seeds 3 --lm-steps 200 --b2-seeds 4
python3 benchmark_hyperdodec_pathC_thinking_mesh.py --only all --seeds 3 --epochs 30
python3 benchmark_cardputer_1m_synthesis.py --only all --seeds 3 --lm-steps 240 --st-steps 260
python3 benchmark_dodec_hodge_vef.py --only all --seeds 5 --lm-seeds 3
python3 benchmark_dodec_9x9_mountain_tda.py --only all --seeds 5 --epochs 30 --batch-size 128

# 8. Reproduce State-Tracking Limits, Pip-Cardputer Eigenvalues, Krohn-Rhodes Discovery, Confounder Audit & 5-Point Follow-Up
python3 benchmark_track1_s3_gap_and_a5.py --only all --seeds 5
python3 benchmark_track2_pip_eigenvalues.py --only formal --seeds 5 --steps 300
python3 benchmark_track2_pip_eigenvalues.py --only lm --seed-list 42,108,777 --lm-steps 240
python3 benchmark_track3_krohn_rhodes_discovery.py --only all --seeds 5
python3 benchmark_track3_krohn_rhodes_discovery.py --only 3c_seq --seeds 5
python3 benchmark_claude_audit_controls.py --only pip_controls --subset all --seed-list 42,108,777 --steps 240
python3 benchmark_claude_audit_controls.py --only pip_controls --subset long --seed-list 42,108,777 --steps 500
python3 benchmark_claude_audit_controls.py --only kr_stretch
python3 benchmark_claude_audit_controls.py --only hypercube_cv
python3 benchmark_audit_followup.py --only diff_c50
python3 benchmark_audit_followup.py --only pure_parity
python3 benchmark_audit_followup.py --only kr_oracle
python3 benchmark_audit_followup.py --only hc_equal --group all
python3 benchmark_audit_round2.py --only kr_cayley_exp
python3 benchmark_audit_round2.py --only pip_perturb
python3 benchmark_audit_round2.py --only parity_shares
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

- **[`KROHN_RHODES_AND_STATE_TRACKING.md`](./KROHN_RHODES_AND_STATE_TRACKING.md)** — **State-Tracking Limits, `Pip-Cardputer` Eigenvalues, Krohn-Rhodes Discovery & Confounder Audits** covering the `S₃` learning gap ladder + Layer-1 phase-drift audit, `A₅` finite-depth wall vs. 1-layer continuous `SU(2)`, `Pip T5` Flip-Flop/Parity/Mod-3 + final-step predicted-class shares, `TinyStories` per-seed `240`- & longer-horizon `500`-step controls, `10`-repeat `σ=1e-6` perturbation spread, `Complex-50%` Seed `42` scan diff, `50`-fit `A₅` / `30`-fit `S₅` `HyperCube` vs. `Dodec-SU(2)` per-fit rates, `245`-step KR stretch + `S₃`/`A₅` involution `U² h` & `Cayley` vs. `matrix_exp` diagnostic, and pre-registered mismatch alarm evaluation.
- **[`HYPERCUBIC_DODEC_NN_RESEARCH.md`](./HYPERCUBIC_DODEC_NN_RESEARCH.md)** — **Hypercubic Dodec NN (`Q_k □ D_20`) 3-path investigation + Cardputer `≤ 1M` synthesis + `20V+30E+12F` Hodge-VEF CW 2-Complex + `9×9` Resting-Phase Mountain-Range TDA** testing Equilibrium Propagation (Path A), ultra-wide `O(N log N)` structured mixers (Path B), Phantom DEQ thinking meshes (Path C), `~0.6M` equal-Flash `Pip-Cardputer` `T5` upgrades (`Pip-ComplexU1-T5`, `Pip-QuatSU2-T5`), full `62`-cell spherical Hodge-VEF flows vs. general LM, and `9×9` resting-phase persistent homology (`H₀ + H₁`) + `8k×8k` C++ scaling.
- **[`DODEC_GROUP_RESEARCH.md`](./DODEC_GROUP_RESEARCH.md)** — **3-Pillar follow-up & Round-2 adversarial verification report** covering 10-seed `Dodec-600Cell-SSM` vs `GenericDiscreteFSA` / converged `LSTM` / `S_5`, odd-parity Wigner-3j `B(2,3,4)` chirality correction + full end-to-end C++ timing, and direct `Pip-Cardputer` ternary `minGRU` QAT vs PTQ + portable scalar C kernel benchmarks.
- **[`RESEARCH_REPORT.md`](./RESEARCH_REPORT.md)** — Full forensic audit of v1, mathematical formulation, Mermaid architecture diagram, `v3.0 → v3.1 → v3.2` failure analyses, `BasinFormer-1M` (§4.10), all 6 peer-review steelman controls (§4.11), and the preregistered 20-set 3D layout settlement (§4.12).
- **[`ARCHITECTURE_AND_USAGE.md`](./ARCHITECTURE_AND_USAGE.md)** — Developer manual, CLI flags, Python SDK API, Ollama/Dolphin Mistral setup, and binary stdin/stdout wire protocol specification.
- **[`Dodec_5d_geometric_server_v3.cpp`](./Dodec_5d_geometric_server_v3.cpp)** — Final `v3.2` C++17 SIMD engine (including native `--mode spherical3d`).
- **[`Dodec_5d_geometric_server_v2.cpp`](./Dodec_5d_geometric_server_v2.cpp)** — Clean fixed v1-wire-compatible multi-timescale baseline.
- **[`Dodec_5d_geometric_server.cpp`](./Dodec_5d_geometric_server.cpp)** — Original v1 server preserved for reproducible v1-vs-v2-vs-v3.2 benchmarking.
- **[`hypercortex_memory.py`](./hypercortex_memory.py)** — Zero-dependency Python SDK & Ollama chat bridge.
- **[`benchmark_audit_round2.py`](./benchmark_audit_round2.py)** — Round-2 peer-review follow-up suite (`S₃`/`A₅` flip `U² h` audit + `Cayley` vs. `matrix_exp` true-label diagnostic, `10`-repeat `σ=1e-6` `Pip` initial-weight perturbation spread, `50`-fit `A₅` / `30`-fit `S₅` per-fit `HyperCube` vs. `Dodec-SU(2)`, and final-step parity predicted-class shares).
- **[`benchmark_audit_followup.py`](./benchmark_audit_followup.py)** — Round-1 peer-review follow-up suite (`Complex-50%` Seed `42` scan diff, direct `100%` `Pip-PureSigned-T5` Parity, diagnostic-only oracle `r_rev = 0` KR test, and equal `1`- vs. `3`-restart train-only `HyperCube` vs. `Dodec-SU(2)`).
- **[`benchmark_claude_audit_controls.py`](./benchmark_claude_audit_controls.py)** — Peer-review confounder audit suite (Zero-Angle `50%/100%`, `AbsTanh`, `SteepSig-4×`, longer-horizon `500`-step check, `245`-step Krohn-Rhodes reset-free stress test, and zero-leakage `HyperCube-CV` rerun on fresh seeds `[100..104]`).
- **[`benchmark_track1_s3_gap_and_a5.py`](./benchmark_track1_s3_gap_and_a5.py)**, **[`benchmark_track2_pip_eigenvalues.py`](./benchmark_track2_pip_eigenvalues.py)**, **[`benchmark_track3_krohn_rhodes_discovery.py`](./benchmark_track3_krohn_rhodes_discovery.py)** — Tracks 1–3 benchmark suites (`S₃` ablation ladder & `A₅` wall, `Pip` eigenvalue staircase & `TinyStories` causal decomposition, `HyperCube` discovery, unlabeled Krohn-Rhodes routing & pre-registered mismatch alarm).
- **[`benchmark_dodec_9x9_mountain_tda.py`](./benchmark_dodec_9x9_mountain_tda.py)** — `9×9` Dodecahedron-Node Grid → Resting Phase → Exact Differentiable `H₀ + H₁` Mountain-Range TDA (`C++ -O3` cubical persistence + autograd) benchmark vs `Standard 2D CNN`, `Raw-Pixel TDA`, `Scalar 9×9 Sheet + TDA`, and `Hybrid CNN + Dodec-TDA`, plus `9×9 → 1024×1024` C++ scaling audit.
- **[`benchmark_dodec_hodge_vef.py`](./benchmark_dodec_hodge_vef.py)** — Full `20V + 30E + 12F` (`62`-cell, exact `B₁ @ B₂ == 0`) Cellular/Hodge Dodecahedron NN benchmark on spherical vector-field vortices, 8×8 Digits, and `TinyStories` LM.
- **[`benchmark_cardputer_1m_synthesis.py`](./benchmark_cardputer_1m_synthesis.py)** — Cardputer `≤ 1M` (`~114 KB` Flash) synthesis benchmark comparing `Pip-Baseline-T5`, `Transformer-T5`, `Pip-MonarchFFN-Wide-T5`, `Pip-Looped2x-T5`, `Pip-QuatSU2-T5`, `Pip-ComplexU1-T5`, and `4D 600-Cell` PTQ.
- **[`benchmark_hyperdodec_pathA_eqprop.py`](./benchmark_hyperdodec_pathA_eqprop.py)**, **[`benchmark_hyperdodec_pathB_wide_mixer.py`](./benchmark_hyperdodec_pathB_wide_mixer.py)**, **[`benchmark_hyperdodec_pathC_thinking_mesh.py`](./benchmark_hyperdodec_pathC_thinking_mesh.py)** — Hypercubic Dodec NN 3-path benchmark suites (Paths A, B, and C).
- **[`benchmark_pillar1_a5_ssm.py`](./benchmark_pillar1_a5_ssm.py)**, **[`benchmark_pillar1_quat_600cell_ssm.py`](./benchmark_pillar1_quat_600cell_ssm.py)**, **[`benchmark_pillar1_5cube_ssm.py`](./benchmark_pillar1_5cube_ssm.py)**, **[`benchmark_pillar1d_decisive_10seed.py`](./benchmark_pillar1d_decisive_10seed.py)** — Pillar 1 non-abelian $A_5$ / 600-cell / 5-cube SSM benchmarks & 10-seed `GenericFSA` / converged `LSTM` / compositional holdout / $S_5$ verification.
- **[`benchmark_pillar2_i60_matching.py`](./benchmark_pillar2_i60_matching.py)**, **[`benchmark_pillar2b_9design_and_pose.py`](./benchmark_pillar2b_9design_and_pose.py)**, **[`benchmark_pillar2c_chiral_wigner3j.py`](./benchmark_pillar2c_chiral_wigner3j.py)** — Pillar 2 `IcosaDodec-32` (`== Thomson-32`) Sobolev 9-design, exact odd-parity Wigner-3j `(2,3,4)` chiral bank, and full end-to-end C++ timing benchmarks.
- **[`benchmark_pillar3_600cell_vq.py`](./benchmark_pillar3_600cell_vq.py)**, **[`benchmark_pillar3b_llm_2bit_600cell.py`](./benchmark_pillar3b_llm_2bit_600cell.py)**, **[`benchmark_pillar3c_pip_mingru_600cell.py`](./benchmark_pillar3c_pip_mingru_600cell.py)** — Pillar 3 4D 600-cell (`2I`) fixed-rate `2.00 b/w` quantizer, real `all-MiniLM-L6-v2` PTQ, and direct `Pip-Cardputer` ternary `minGRU` QAT vs PTQ + ESP32-S3-realistic portable scalar C benchmarks.
- **[`benchmark_claude_steelman_controls.py`](./benchmark_claude_steelman_controls.py)** & **[`benchmark_3d_dodec_vs_thomson.py`](./benchmark_3d_dodec_vs_thomson.py)** — All 6 independent peer-review steelman controls and the preregistered 20-set (`150,000` probe) 3D layout settlement.
- **[`basin_former_1m.py`](./basin_former_1m.py)** & **[`benchmark_basin_vs_transformer_1m.py`](./benchmark_basin_vs_transformer_1m.py)** — ~1M-parameter Basin-conditioned Causal Transformer prototype and 5-way `all-MiniLM-L6-v2` comparison against `Standard-Transformer-1M` and `MiniLM-LinearEMA-1M`.
- **[`benchmark_3d_spherical_dodec.py`](./benchmark_3d_spherical_dodec.py)**, **[`benchmark_context_memory.py`](./benchmark_context_memory.py)**, **[`benchmark_v3_research.py`](./benchmark_v3_research.py)**, **[`benchmark_ablations_and_scaling.py`](./benchmark_ablations_and_scaling.py)** — Reproducible zero-dependency benchmark suites.
