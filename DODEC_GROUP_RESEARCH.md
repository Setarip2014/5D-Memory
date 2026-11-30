# Beyond Reservoirs: Exploiting the Exact Dodecahedral Symmetry Group ($I \cong A_5$) & 4D 600-Cell ($2I$)

**Project:** `5D-Memory` — Follow-Up Investigation & Round-2 Adversarial Peer-Review Verification (§4.11–§4.12 → Pillars 1–3)  
**Date:** November 29–30, 2026  
**Premise:** Following the falsification of the fixed-weight / random-projection 5D dodecahedral text-memory reservoir (§4.11) and 20-vertex dodecahedral static point sampling (§4.12), we tested whether exploiting the dodecahedron's *exact algebraic invariants* — its 60-element rotation group $I \cong A_5$, its 5 inscribed cubes, its dual compound (`IcosaDodec-32 == Thomson-32`), and its 120-vertex 4D quaternion double cover (the **600-cell**, $2I \subset S^3$) — produces genuine wins against steelman baselines.

After Round 1, an independent adversarial peer review flagged specific missing controls, mathematical overclaims, and hardware gaps across all three pillars. We then built and ran **Round-2 decisive verification benchmarks** (`benchmark_pillar1d_decisive_10seed.py`, `benchmark_pillar2c_chiral_wigner3j.py`, and `benchmark_pillar3c_pip_mingru_600cell.py`) to stress-test every single claim to destruction.

---

## Executive Summary & Final Honest Verdict (Post Round-2 Peer Review)

> [!IMPORTANT]
> **Key Retractions & Narrowings After Round-2 Verification:**
> 1. **Pillar 2 Chirality Claim RETRACTED:** Our Round-1 claim that *"spherical harmonic bispectra are blind to chirality"* was **false in general** (only pointwise real triple integrals with even $\ell_1+\ell_2+\ell_3$ are blind). Exact **odd-parity Wigner-3j $SO(3)$ invariants** starting at `Im B(2, 3, 4)` (`82.9%` ideal / `67.2%` phys in `1.06 µs`) and the full $L \le 4$ odd bank (`B(2,3,4)` + 41 odd trispectra) achieve **`99.87%` ideal / `95.71%` physical** chiral discrimination in **`4.11 µs`**, decisively **beating** our `2-Stage I-60 LUT + Gauss-Newton` pipeline (`95.92%` ideal / `93.24%` physical, `1,092 µs` full end-to-end — **`265.8×` slower**, with Stage-2 GN consuming `99.6%` of runtime!).
> 2. **Pillar 1 Narrowed Against Generic Discrete Learners:** In abundant full-coverage data (`N_train = 25,000`, 10 seeds), a steelman **`GenericDiscrete-60 FSA`** (`43.3K` params, **zero group prior**) ALSO achieves **`100.0% (10/10)` at `L=10,000`** and **`100.0%` under `+2.0%` weight noise**; and on 5-cup tasks (`K=5`), **`GenericDiscrete-5`** (`405` params) matches `Dodec-5Cube` (`405` params) `10/10` on $A_5$ and crushes it `10/10` vs `0/10` on single-swap $S_5$. What **genuinely survives** for `Dodec-600Cell-SSM` is **compositional zero-shot generalization across unseen transitions** (25% = `180/720` transitions strictly held out from training: **`8/10` seeds hit `100.0%` at `L=10,000`** with `10/10` pre-test self-diagnosis vs **`0/10` (`1.7%`)** for both Bayes-optimal `EmpiricalFSA-60` and `GenericFSA-60`!).
> 3. **Pillar 3 QAT vs. PTQ Split (`Pip-Cardputer` `minGRU` Showdown):** In **Quantization-Aware Training (QAT)** from scratch at strictly equal Flash bytes on real `TinyStories` (`Pip minGRU + SWA`, 3 seeds), **`Pip T5` ternary (`1.60 b/w`, `+25%` params: `1.6079–1.6139 BPB`) and `1D Lloyd-Max Int2` (`1.6115–1.6117 BPB`) BEAT `4D 600-Cell (2I)` (`1.6165–1.6237 BPB`, `0/3` wins)**! Do **NOT** replace Pip's `T5` ternary QAT with 4D 600-cell QAT. What **genuinely survives** for 4D 600-cell is **zero-calibration Post-Training Quantization (PTQ)** of pre-trained FP32 models (`10.12 dB`, `PPL 7.73` vs `7.96` Lloyd-Max and `11.87` T5 — matching `1.8 MB` fixed-16b `E8`'s `PPL 7.70` with **zero runtime codebook reads** and `1.04×` scalar C throughput parity with `T5`).

```mermaid
flowchart TD
    D["Regular Dodecahedron<br/>I ≅ A₅ (60 rots) · 2I (120-vertex 4D 600-Cell)"]
    D --> P1["Pillar 1: Dodec-600Cell-SSM (10 Seeds)"]
    D --> P2["Pillar 2: IcosaDodec-32 (= Thomson-32) & I-60 LUT"]
    D --> P3["Pillar 3: 4D 600-Cell Full-256 uint8 (2.00 b/w)"]

    P1 --> P1W["SURVIVES (Narrow): Compositional Unseen-Transition Extrapolation<br/>8/10 hit 100% at L=10k w/ 25% held-out pairs vs 0/10 GenericFSA"]
    P1 --> P1L["FALSIFIED / NARROWED: GenericFSA ties 10/10 w/ full coverage<br/>& crushes Dodec-5Cube on 5-cup S₅ single swaps (10/10 vs 0/10)"]

    P2 --> P2L["RETRACTED: Odd Wigner-3j B(2,3,4)+Trispec hits 95.7% phys in 4.1 us<br/>beating I-60+GN (93.2% in 1,092 us = 266x slower!)"]
    P2 --> P2W["SURVIVES (Tiny Niche): 1.9 KB vs 246 KB MCU coarse 60-pose init<br/>when explicit 3D rotation matrix R (5.47 deg) is required"]

    P3 --> P3L["FALSIFIED FOR PIP QAT: Pip T5 (1.60 b/w) & Lloyd-Max Int2<br/>BEAT 4D 600-Cell in equal-Flash minGRU QAT (1.608 vs 1.617 BPB)"]
    P3 --> P3W["SURVIVES (PTQ Niche): Zero-calibration 2.00 b/w PTQ<br/>10.12 dB / PPL 7.73 (ties 1.8 MB E8 w/ 0-read analytical LUT @ 1.04x T5)"]
```

| Pillar | What Genuinely Survives (Verified in Round 2) | What Failed / Was Narrowed or Retracted |
|---|---|---|
| **1. Non-Abelian Dodecahedral SSM** (`Dodec-600Cell-SSM`, 10 seeds, strict freeze) | • **Compositional unseen-transition generalization (Exp 2B, 25% = 180/720 `(tok, state)` pairs strictly held out):** `Dodec-600Cell-SSM` (`12.7K`, 48 transition params/head) hits **`100.0%` at $L=10,000$ on `8/10` seeds** (`80.3 ± 41.5%`) with **`10/10` pre-test self-diagnosis** (`3.1°–7.7°` solved vs `18.2°–19.6°` unconverged), while BOTH Bayes-optimal `EmpiricalFSA-60` and gradient-trained `GenericFSA-60` collapse to **`1.7%` (`0/10`)**.<br>• Beats truly converged **`LSTM-224H`** (`274K`, `100.0%` at $L=16$ → **`19.0%` (`0/10`)** at $L=10,000$) and continuous `Quat-SU(2)` (`74.9%` clean / `10.3%` at `0.5%` noise). | • **Abundant full-coverage data (`N_train=25,000`):** Steelman `GenericDiscrete-60 FSA` (`43.3K`, ZERO group prior) **ties `100.0%` (`10/10`)** at $L=10,000$ and `+2.0%` noise — infinite length & noise repair come from discrete snapping, not uniquely from $A_5$.<br>• **Small state space (`K=5`, `5-Cup A_5` & `S_5`):** `GenericDiscrete-5` (`405` params) ties `Dodec-5Cube` (`10/10`) on $A_5$ and **crushes it `10/10` vs `0/10`** on single-swap $S_5$ (`20.0%` chance, flagged by `frobErr: 0.094 → 0.413`). |
| **2. 3D Sensing, Chirality & `IcosaDodec-32`** (`benchmark_pillar2c`) | • **`IcosaDodec-32 == Thomson-32` (`9.44e-16`)** is a known exact Coulomb minimum and exact **Sobolev 9-design** (`8.88e-16` $L=0..4$ orthonormality with weights `27/840` & `25/840`).<br>• When **explicit 3D rotation-matrix pose recovery** (`5.47°` med err) is required on tiny RAM-starved MCUs, Stage-1 `I-60` LUT takes `1.9 KB` vs `246 KB` dense (`2.06 µs` vs `38.37 µs`). | • **Chirality claim RETRACTED:** Odd-parity Wigner-3j invariants on the same 9-design (`B(2,3,4)` + 41 odd trispectra) hit **`99.87%` ideal / `95.71%` physical in `4.11 µs`**, **beating** `2-Stage I-60 + Top-2 GN` (`95.92%` / `93.24%`, `19/20` phys sets, `t=+5.65`, **`265.8×` faster**!).<br>• **Full end-to-end timing:** Stage-2 4-step GN (`272.0 µs`) is **`99.2%–99.6%`** of total runtime (`274 µs` 1v1 / `1,092 µs` pair), cutting total speedup over Dense-60+GN to just **`1.13× / 1.07×`**. |
| **3. 4D 600-Cell (`2I`) `2.00 b/w` Quantizer vs. `Pip-Cardputer`** (`benchmark_pillar3c`) | • **Zero-calibration `2.00 b/w` PTQ of pre-trained FP32 models:** On converged FP32 `Pip minGRU` (3 seeds), 4D 600-Cell Plain hits **`10.12 dB` (`PPL 7.73`, `+0.138 BPB`)**, beating `Lloyd-Max Int2` (`9.37 dB`, `PPL 7.96`) and `T5 Ternary` (`5.84 dB`, `PPL 11.87`), matching `1.8 MB` fixed-16b `E8` (`10.13 dB`, `PPL 7.70`) with **zero runtime codebook reads**.<br>• **ESP32-S3-realistic portable scalar C (`-O2`, NO `pshufb`)** at full `Pip v15c` `7.0 MB` scale: analytical 600-cell `int16` activation-LUT kernel matches `Pip T5` throughput (`5.01` vs `5.23 ms/tok`, **`1.04×`**) while **saving `8 KB` SRAM** (`32 KB` vs `40.96 KB`). | • **FALSIFIED FOR PIP QAT (Training From Scratch):** At strictly equal Flash bytes (`Pip minGRU + SWA`, 3 seeds), **`Pip T5` ternary (`1.60 b/w`, `+25%` params: `1.6079–1.6139 BPB`) and `1D Lloyd-Max Int2` (`1.6115–1.6117 BPB`) BEAT `4D 600-Cell` (`1.6165–1.6237 BPB`, `0/3` wins)** due to coupled 4D Voronoi STE noise + fewer parameters per byte.<br>• `Pip T5` QAT (`PPL 6.90–6.95`) also beats ALL 2-bit PTQ methods (`PPL 7.70–7.96`) by `~0.8 PPL`.<br>• On `all-MiniLM-L6-v2` PTQ, `0.598` output cosine is large distortion and 8D `E8` edges 600-cell (`0.605–0.613`). |

---

## 1. Pillar 1: Non-Abelian Dodecahedral State-Space Layers (`Dodec-600Cell-SSM` & `Dodec-5Cube-SSM`)

**Scripts:** [`benchmark_pillar1_a5_ssm.py`](./benchmark_pillar1_a5_ssm.py), [`benchmark_pillar1_quat_600cell_ssm.py`](./benchmark_pillar1_quat_600cell_ssm.py), [`benchmark_pillar1_5cube_ssm.py`](./benchmark_pillar1_5cube_ssm.py), **[`benchmark_pillar1d_decisive_10seed.py`](./benchmark_pillar1d_decisive_10seed.py)**

### 1.1 Background & Two Engineering Obstacles Solved in Round 1
By Merrill, Petty & Sabharwal (ICML 2024), tracking word products in **$A_5$** (the 60-element rotation group of the regular dodecahedron) is $NC^1$-complete and breaks Linear EMA, Mamba/S4D diagonal SSMs, and fixed-depth Transformers. Round 1 surfaced two clean mathematical obstacles:
1. **Schur's Lemma Initialization Collapse:** Uniform softmax mixtures over $A_5$ average every nontrivial irrep to $\mathbf{0}$, killing gradients (`1.2%`).
2. **Cayley $180^\circ$ Singularity:** $Q = (I+K)^{-1}(I-K)$ diverges on the 15 order-2 ($180^\circ$) elements of $A_5$ (`0.8%`).

Replacing them with singularity-free **unit quaternions $S^3 \cong SU(2)$** + sign-invariant $SO(3)$ readout (`Dodec-600Cell-SSM`, snapping onto the 120-vertex 4D 600-cell $2I$) or **`torch.matrix_exp(K)` in $SO(5)$** (`Dodec-5Cube-SSM`, snapping onto the 60 $5 \times 5$ permutations of the 5 inscribed cubes) enabled exact zero-drift Cayley execution. *(Note: as peer review rightly pointed out, a faithful 3D rotation representation of $A_5$ must be icosahedral/600-cell up to conjugation — landing near $2I$ verifies that gradient descent recovered a faithful representation, not an unexpected coincidence.)*

### 1.2 Round-1 Baseline Comparison (Short Training $L \le 16$, Opaque Tokens)
For historical reference, Round 1 established that standard sequence baselines fail length extrapolation on Task 1A (60-state $A_5$, chance `1.67%`): `RoPE-Transformer (87.7K)` `3.1% → 1.5%`, Mamba-style `Diag-Complex-SSM (41.9K)` `3.1% → 1.8%`, `Cayley-SO(5) (15.8K)` `100.0% → 2.0%`, and an under-converged `GRU-120H` (`85.2%` at $L=16 \to 1.9\%$). On Task 1C (resettable 5-state + 1-scalar gate), `Dodec-5Cube+Gate (349 params)` tied `GRU` and `Exp-SO(5)+Gate` at `100.0%`; on Task 1D ($Z_7$, $7 \nmid 60$), `Dodec` failed hard snapping (`13.7%`) while flagging incompatibility (`600Err = 19.5°`, `frobErr = 0.74–1.32`).

### 1.3 Round-2 Decisive 10-Seed Verification (`benchmark_pillar1d_decisive_10seed.py`)
Round 2 directly addressed every peer-review critique:
- **Strict Zero-Leakage Freeze Boundary:** Every model trained on the **exact same pre-generated short-sequence tensor `(X_tr, Y_tr)` ($L \le 16$)** per seed (with a fresh random opaque token permutation per seed!). Before any test sequence ($L = 16..10,000$) was generated, `.freeze_for_inference()` / `.fit_frames()` froze all weights and snapped discrete tables using **only trained weights**.
- **Truly Converged RNN Baseline:** `LSTM-224H` (`274K` params) trained on `N_train = 25,000` until it genuinely reached **`100.0 ± 0.1%` at $L=16$** (`9/10` exact).
- **Steelman Generic Discrete Learners (ZERO Group Prior!):**
  - `GenericDiscreteFSA(V, K)`: sharp random-permutation init (avoiding uniform-mixing collapse!) + direct state probability propagation $p_t = p_{t-1} T[x_t]$ + temperature annealing, snapped to hard `argmax` strictly before long tests.
  - `EmpiricalFSA(V, K)`: Bayes-optimal non-parametric transition counter over all observed `(prev_state, token) -> next_state` pairs in `(X_tr, Y_tr)`.

#### Exp 1: Abundant Full-Coverage 60-State $A_5$ (`N_train = 25,000`, 10 Seeds `42..51`, Chance = `1.7%`)
| Model (Trained STRICTLY on $L \le 16$, Frozen Before Test) | Params | $L = 16$ (`exact/10`) | $L = 64$ | $L = 1,000$ | **$L = 10,000$** | `+0.5%` Noise (`10k`) | `+2.0%` Noise (`10k`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. `Converged LSTM (224H)` | 274,108 | **100.0 ± 0.1%** *(9/10)* | 97.8 ± 2.3% *(2/10)* | 65.5 ± 25.1% *(1/10)* | 19.0 ± 21.3% *(0/10)* | — | — |
| 2. `EmpiricalFSA-60` *(Counter, 0 group prior)* | 43,200 | **100.0 ± 0.0%** *(10/10)* | — | — | **100.0 ± 0.0%** *(10/10)* | — | — |
| **3. `GenericDiscrete-60 FSA` *(0 group prior)*** | 43,260 | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0%** | **100.0%** |
| 4. `Quat-SU(2)` Cont *(No Snap)* | 12,684 | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | — | 74.9 ± 34.4% *(5/10)* | 10.3% | — |
| **5. `Dodec-600Cell-SSM` (`2I` Snap)** | **12,684** | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0%** | **100.0%** *(err `4.80°`)* |

**Takeaway from Exp 1:** Even a genuinely converged `LSTM-224H` (`100.0%` at $L=16$) drifts to `19.0%` (`0/10`) by $L=10,000$. **Crucially, however, `GenericDiscrete-60 FSA` (with zero group prior!) ties `Dodec-600Cell-SSM` `10/10` at `L=10,000` AND under `+2.0%` weight noise.** Infinite-horizon extrapolation and noise repair are properties of *discrete state snapping*, not unique to the dodecahedron!

#### Exp 2B: Where the Algebraic 600-Cell Prior *Actually* Wins — Compositional Unseen-Transition Holdout (10 Seeds `42..51`)
We generated `N_train = 2,500` short sequences ($L = 16$) while **strictly excluding 25% (`180 / 720`) of `(prev_state, token)` transitions** from ever appearing in training (verified `0` holdout leaks; all 12 tokens and all 60 states still appeared frequently), then tested on unconstrained $L=16$ and $L=10,000$ sequences:

| Model (25% = 180/720 Transitions STRICTLY UNSEEN) | Params | Trans Params | $L = 16$ (`exact/10`) | **$L = 10,000$ (`exact/10`)** | Pre-Test `600Err` Separation |
|---|---:|---:|---:|---:|---|
| 1. `EmpiricalFSA-60` *(Bayes-Optimal Counter)* | 43,200 | 43,200 | 3.4 ± 1.6% *(0/10)* | **1.7 ± 0.1%** *(0/10)* | N/A |
| 2. `GenericDiscrete-60 FSA` *(Gradient-Trained)* | 43,260 | 43,200 | 3.0 ± 1.0% *(0/10)* | **1.7 ± 0.1%** *(0/10)* | N/A |
| **3. `Dodec-600Cell-SSM` (`2I` Snap)** | **12,684** | **192** *(48/hd)* | **80.5 ± 41.1%** *(8/10)* | **80.3 ± 41.5%** *(**8/10 exact 100.0%!**)* | **10/10 perfect:** `3.13°–7.72°` (8 solved) vs `18.22°–19.59°` (2 failed) |

*(Honest sample-complexity note from Exp 2A under uniform random sampling: `Dodec-600Cell`'s 12.5K MLP readout still needs `N_train ≈ 300` sequences to learn the 60-way output map — hitting `100.0%` at `N=300` where `EmpiricalFSA` gets `37.2%` at `L=10k` — whereas at `N <= 200` both fail at `L=10k`, and by `N = 400–600` all 720 transitions are seen and generic FSAs also hit `100.0%`.)*

#### Exp 3A & 3B: Small State Space (`K=5`) & Partly Compatible Task — `5-Cup A_5` vs. `5-Cup S_5` Single Swaps (10 Seeds `42..51`)
Directly testing Claude's *"single swap of two cups needs $S_5$, not $A_5$"* critique (Task 1E: 75% of tokens = 12/16 lie in $A_5$, 25% = 4/16 are odd single 2-cup swaps with $\det = -1$ generating $S_5$):

| Task (`N_train = 2,500`, 10 Seeds) | Model | Params | $L = 16$ (`exact/10`) | **$L = 10,000$ (`exact/10`)** | `+2.0%` Noise (`10k`) | Mean `frobErr` |
|---|---|---:|---:|---:|---:|---:|
| **Exp 3A: `5-Cup A_5`** *(Even swaps + 50% distractors)* | `GRU (120H)` | 68,589 | 100.0 ± 0.0% *(10/10)* | 70.5 ± 20.1% *(1/10)* | — | — |
| | **`GenericDiscrete-5 FSA`** *(0 group prior)* | **405** | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0%** | — |
| | `Dodec-5Cube (SO(5)->A_5)` | 405 | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0%** | `0.0939` |
| **Exp 3B: `5-Cup S_5`** *(Partly compatible: 25% odd 2-cup swaps!)* | `GRU (120H)` | 68,589 | 99.9 ± 0.2% *(9/10)* | 20.2 ± 5.3% *(0/10)* | — | — |
| | **`GenericDiscrete-5 FSA`** *(0 group prior)* | **405** | **100.0 ± 0.0%** *(10/10)* | **100.0 ± 0.0%** *(10/10)* | **100.0%** | — |
| | `Dodec-5Cube (SO(5)->A_5)` | 405 | 38.2 ± 8.2% *(0/10)* | **20.0 ± 0.4%** *(0/10, chance!)* | 19.8% | **`0.4125`** *(4.4× jump!)* |
| | `O(5)-Perm120 (Two-Branch O(5)->S_5)` | 757 | 77.2 ± 24.0% *(1/10)* | 56.3 ± 38.7% *(1/10)* | 56.5% | `0.2741` |

**Honest Verdict on Pillar 1:** For small state spaces ($K=5$) or fully observed transition tables, **`GenericDiscreteFSA` strictly dominates** (identical `405` params on 5-cup, handles both $A_5$ and $S_5$ at `10/10`, needs no `matrix_exp` or frame alignment). The dodecahedral 600-cell SSM genuinely earns its keep **only** in the large-state compositional regime ($K = 60$ with unseen `(token, state)` transitions, where it beats generic FSAs `8/10` vs `0/10` with `900×` fewer transition parameters per head and `10/10` pre-test self-diagnosis).

---

## 2. Pillar 2: `IcosaDodec-32` (= `Thomson-32`) Sobolev 9-Design, Chirality Correction & End-to-End C++ Timing

**Scripts:** [`benchmark_pillar2_i60_matching.py`](./benchmark_pillar2_i60_matching.py), [`benchmark_pillar2b_9design_and_pose.py`](./benchmark_pillar2b_9design_and_pose.py), **[`benchmark_pillar2c_chiral_wigner3j.py`](./benchmark_pillar2c_chiral_wigner3j.py)**

### 2.1 Clarifying the Unified 32-Sensor Layout (`IcosaDodec-32 == Thomson-32`)
In §4.12, `Dodec-20` lost to `Thomson-20` on `SH L=0..2` (`76.7%` vs `93.9%`) due to its 12 pentagonal gaps. Adding the 12 dual icosahedron vertices creates the 32-vertex compound **`IcosaDodec-32`**, which we numerically verified is **identical to the known $N=32$ Thomson global minimum up to rotation** (Coulomb energy `412.26127465`, diff `5.68e-14`; max pairwise dot diff `9.44e-16`). They are **one single known point set**, not two competing layouts. With McLaren/Sobolev weights ($w_{20} = 27/840$, $w_{12} = 25/840$), it forms an exact **Spherical 9-Design** (`8.88e-16` complex & real $L=0..4$ Gram orthonormality).

### 2.2 Round-2 Mathematical Retraction & Chiral Enantiomer Re-Test (`benchmark_pillar2c_chiral_wigner3j.py`)
In Round 1, we tested only *pointwise real triple integrals* ($\ell_1 + \ell_2 + \ell_3$ even) and erroneously claimed spherical harmonic bispectra are blind to chirality. Peer review caught the error: the general Wigner-3j $SO(3)$ bispectrum
$$B(\ell_1, \ell_2, \ell_3) = \sum_{m_1, m_2, m_3} \begin{pmatrix} \ell_1 & \ell_2 & \ell_3 \\ m_1 & m_2 & m_3 \end{pmatrix} a_{\ell_1 m_1} a_{\ell_2 m_2} a_{\ell_3 m_3}$$
with three distinct degrees and **odd sum** — starting at **`(2, 3, 4)`** ($2+3+4 = 9$) — is **pure imaginary**, strictly $SO(3)$-invariant, and **flips sign under spatial inversion** $f(\mathbf{r}) \mapsto f(-\mathbf{r})$! Furthermore, coupling odd-parity pairs $(\ell_1, \ell_2) \to L$ ($\ell_1 + \ell_2 + L$ odd) with even-parity pairs $(\ell_3, \ell_4) \to L$ produces **41 exact odd-parity $L \le 4$ Wigner-3j trispectra**.

**Machine-precision verification on a bandlimited $L \le 4$ field on `IcosaDodec-32` (Sobolev 9-design):**
- `SO(3)` rotation error: `|B(2,3,4)(Rf) - B(2,3,4)(f)| = 2.14e-15`; max odd trispectrum error `4.44e-14`.
- Inversion parity check: `|B(2,3,4)(-f) + B(2,3,4)(f)| = 1.94e-16` (`-1` chiral parity!); max odd trispectrum error `2.31e-14`.

#### 20-Set Chiral Enantiomer Showdown (`20 sets × 25 pairs × 10 unseen SO(3) rots × 2 hands = 10,000 probes/method`)
| Method (Unified `IcosaDodec-32 == Thomson-32` 9-Design) | Ideal Sensors | **Physical Array (`2° / ±10% / 0.08`)** | Full End-to-End C++ (`-O3`) | Explicit 3D Pose $R$? |
|---|---:|---:|---:|---|
| 1. `SH L=0..4` Even Bispectrum Only *(Round-1 test)* | 49.46 ± 2.20% | 49.74 ± 1.64% | — | No *(chiral-blind)* |
| 2. `SH L=0..4` + **Wigner-3j `Im B(2, 3, 4)` ONLY** *(1 scalar)* | **82.93 ± 5.56%** | **67.22 ± 5.08%** | **`1.06 µs`** | No *(0 search)* |
| **3. `SH L=0..4` + Full Odd Wigner-3j Bank (`B(2,3,4)` + 41 odd trispec)** | **99.87 ± 0.37%** | **95.71 ± 1.78%** | **`4.11 µs`** | No *(0 search)* |
| 4. 1-Stage `I-60` Perm LUT Only *(1.9 KB LUT)* | 60.52 ± 3.16% | 58.72 ± 2.89% | `2.06 µs` *(1v1)* | Coarse (`~28°`) |
| 5. 2-Stage `I-60` LUT + Top-1 4-Step Gauss-Newton | 87.51 ± 2.04% | 84.90 ± 2.22% | `274.06 µs` *(1v1)* | Yes |
| 6. 2-Stage `I-60` LUT + Top-2 4-Step Gauss-Newton | 95.92 ± 1.30% | 93.24 ± 1.77% | **`1,092.13 µs`** *(pair = 4×GN)* | **Yes (`5.47°` med err)** |

- **Paired Physical Comparison (`Full Odd Wigner-3j Bank` minus `2-Stage I-60 + Top-2 GN`):** **`+2.47 ± 1.95%`**, winning **`19 / 20` sets** (`t = +5.65`, Cohen's `d = +1.26`), while running **`265.8×` faster** (`4.11 µs` vs `1,092.13 µs`)!
- **Full End-to-End C++ Timing Breakdown (`-O3 -march=native`):**
  - Stage-1 `I-60` LUT (`2.06 µs`, `1.9 KB`) vs `Dense-60` RBF (`38.37 µs`, `246 KB`) is `18.6×` faster in isolation.
  - **HOWEVER, Stage-2 4-step Gauss-Newton takes `272.00 µs` per start (`99.2%` of 1v1 runtime, `99.6%` of pair runtime)**, collapsing full end-to-end speedup over `Dense-60 + GN` to just **`1.13×`** (`274.1` vs `310.4 µs` 1v1) and **`1.07×`** (`1,092.1` vs `1,164.8 µs` pair)!

**Honest Verdict on Pillar 2:** For chiral recognition or rotation-invariant object matching, **use the odd-parity Wigner-3j bank on the 9-design** (`95.71%` phys / `99.87%` ideal in `4.11 µs`), NOT `I-60 + GN`. The only narrow niche where `I-60` LUT adds practical value is tiny-RAM (`1.9 KB` vs `246 KB`) coarse pose initialization when explicit continuous 3D pose recovery (`5.47°`) is required.

---

## 3. Pillar 3: 4D 600-Cell (`2I`) Fixed-Rate `2.00 b/w` Polytope Quantizer vs. `Pip-Cardputer` Ternary `minGRU`

**Scripts:** [`benchmark_pillar3_600cell_vq.py`](./benchmark_pillar3_600cell_vq.py), [`benchmark_pillar3b_llm_2bit_600cell.py`](./benchmark_pillar3b_llm_2bit_600cell.py), **[`benchmark_pillar3c_pip_mingru_600cell.py`](./benchmark_pillar3c_pip_mingru_600cell.py)**

### 3.1 Full-256 `uint8_t` 3-Shell 600-Cell Construction & Round-1 Baselines
Packing **16 inner tesseract corners** ($r_0 = 0.7612$) + **120 mid 600-cell vertices** ($r_1 = 1.5942$) + **120 outer 600-cell vertices** ($r_2 = 2.5716$) fills all **256 byte values** (`1 uint8 / 4 weights = exact 2.00 b/w`, zero training, zero calibration, universal `4 KB` LUT — or `0 B` Flash LUT via analytical table generation!).

- **Isotropic 384D sphere (`2.00 b/d`, Round 1):** `4D 600-Cell Full-256` achieves **`10.08 dB` (`Cos 0.9498`)**, beating Uniform Int2 (`9.28 dB`), optimal 1D Lloyd-Max (`9.33 dB`, `+0.75 dB`), 8D `E8` 2-Stage (`9.69 dB`), and fixed-rate 16-bit `E8` (`9.98 dB`), within `0.08 dB` of data-trained k-Means PQ-4D (`10.16 dB`).
- **Real `all-MiniLM-L6-v2` Zero-Calibration PTQ (36 Linear layers, `10.62M` weights):** `4D 600-Cell` achieved #1 raw weight SQNR (`10.08 dB` vs `10.03 dB` `E8` fixed-16b and `9.32 dB` Lloyd-Max), **but** as peer review rightly noted, `0.598` output cosine to FP32 is heavy distortion, 60 paraphrase queries is too small/easy (`96.7%` vs `98.3%`), and 8D `E8` slightly edged 600-cell on downstream output cosine (`0.605–0.613`) and similarity Pearson $r$ (`0.798–0.810` vs `0.768`).
- **Control 5 8-Byte Loose End Closed:** On 500-turn real English at 8 bytes, `Linear EMA + E8` (`75.7%`) and `Lloyd-Max Int2` (`75.2%`) beat both `600-Cell` (`71.2%`) and `5D-Memory basin_fp` (`70.0%`).

### 3.2 Round-2 Direct Showdown Against `Pip-Cardputer`'s Real Ternary `minGRU` (`benchmark_pillar3c_pip_mingru_600cell.py`)
Peer review specifically recommended testing against **Pip's actual ternary `minGRU` setup at strictly equal total Flash and RAM**, plus **ESP32-S3-realistic (non-x86 `pshufb`) C kernels**.

#### A. Exact Production `Pip v15c` Flash & SRAM Budget Reality (`d=384, di=768, 13 minGRU + 1 SWA`)
Pip packs **5 trits per byte (`T5 = 1.60 bits/weight`)** + per-row `fp16` gains and executes via interleaved `int16` activation lookup tables (`pip_t5i_rows`, `40,960 B` SRAM for 80 groups, leaving only `~3.3 KB` free RAM margin inside its `78,848 B` LUT block; flash-bandwidth-bound at `27–31 MB/s` on 2-core ESP32-S3):

| Production `Pip v15c` Body Configuration | Body Params | Packed Weights | Total Body Flash | Activation-LUT SRAM |
|---|---:|---:|---:|---|
| **`Pip v15c T5` Ternary (`1.60 b/w`, `L=13, ffn=1280`)** | **35.09M** | 7,033,856 B | **7,246,336 B** | `40,960 B` *(80-grp 1-pass `d=384`)* |
| `4D 600-Cell` Equal-Flash (`2.00 b/w`, `L=13, ffn=800`) | 27.91M *(`0.80×`)* | 6,976,512 B | 7,168,128 B *(incl. 4 KB)* | `49,152 B` *(overflows!)* / **`32,768 B`** *(64-grp col blocks)* |
| `4D 600-Cell` Equal-Flash (`2.00 b/w`, `L=10, ffn=1280`) | 27.13M *(`0.77×`)* | 6,782,976 B | 6,951,936 B *(incl. 4 KB)* | `32,768 B` *(64-grp col blocks)* |
| `1D Lloyd-Max` Equal-Flash (`2.00 b/w`, `L=13, ffn=800`) | 27.91M *(`0.80×`)* | 6,976,512 B | 7,164,032 B | `32,768 B` *(LUT)* or `0 B` *(unpack)* |

*Key insight:* Because `T5` packs **5 weights/byte** (`1.60 b/w`) vs `600-Cell`'s **4 weights/byte** (`2.00 b/w`), **`Pip T5` gets `~1.25×` MORE parameters at strictly equal Flash bytes!**

#### B. Controlled Language Modeling QAT Showdown (`TinyStories`, Exact `Pip minGRU + SWA`, 3 Seeds × 500 Steps, `V=512`, `d=64`, `di=128`, `L=2 + 1 SWA`, Tied FP32 Head)
| Model (STE QAT From Scratch, 3 Seeds `42, 108, 777`) | Body Params | Body Flash | Val NLL | Val PPL | **Val Bits/Byte (BPB)** |
|---|---:|---:|---:|---:|---:|
| 1. `FP32 Uncompressed` *(Reference, `ffn=192`)* | 155,648 | 624,640 B | `1.8804 ± 0.0060` | `6.56` | `1.5650 ± 0.0050` |
| **4. `Pip T5` Ternary *(Eq-Flash incl. 4KB LUT, `ffn=320`)*** | **204,800** | **48,640 B** | **`1.9320 ± 0.0020`** | **`6.90`** | **`1.6079 ± 0.0017` (#1!)** |
| 6. `1D Lloyd-Max Int2 + FWHT` *(`ffn=192`)* | 155,648 | 45,056 B | `1.9363 ± 0.0022` | `6.93` | `1.6115 ± 0.0018` |
| 5. `1D Lloyd-Max Int2 Plain` *(`ffn=192`)* | 155,648 | 45,056 B | `1.9365 ± 0.0014` | `6.93` | `1.6117 ± 0.0011` |
| **3. `Pip T5` Ternary *(Eq-Flash Pip-1.25×, `ffn=288`)*** | **192,512** | **45,952 B** | `1.9392 ± 0.0039` | `6.95` | `1.6139 ± 0.0033` |
| 7. `4D 600-Cell (2I) Plain` *(`ffn=192`, incl. 4KB)* | 155,648 | 49,152 B | `1.9423 ± 0.0042` | `6.97` | `1.6165 ± 0.0035` |
| 8. `4D 600-Cell (2I) + FWHT` *(`ffn=192`, incl. 4KB)* | 155,648 | 49,152 B | `1.9509 ± 0.0019` | `7.04` | `1.6237 ± 0.0016` |
| 2. `Pip T5` Ternary *(Equal-Params, `-22%` Flash, `ffn=192`)* | 155,648 | 37,760 B | `1.9514 ± 0.0031` | `7.04` | `1.6241 ± 0.0026` |

- **Paired QAT Deltas (Negative = Better):**
  - `600-Cell + FWHT` vs `Pip T5 (Eq-Flash Pip 1.25×)`: **`+0.0098 BPB` (`0/3` wins)**; vs `Pip T5 (+4KB)`: **`+0.0158 BPB` (`0/3` wins)**!
  - `600-Cell + FWHT` vs `1D Lloyd-Max + FWHT`: **`+0.0121 BPB` (`0/3` wins)**; `600-Cell Plain` vs `Lloyd-Max Plain`: **`+0.0048 BPB` (`0/3` wins)**!
  - **Why:** Under STE QAT, separable 1D quantizers let every weight adapt independently without coupled 4D Voronoi jump noise, AND `T5` gets `+25%` more parameters per Flash byte!

#### C. Contrast: Zero-Calibration Post-Training Quantization (PTQ) of the Converged FP32 `Pip minGRU` Body (3-Seed Mean)
| Zero-Calibration PTQ Method (Applied to Converged FP32 Body) | Mean Wt SQNR | Val NLL | Val PPL | Val BPB ($\Delta$ vs FP32) |
|---|---:|---:|---:|---:|
| 0. `FP32 Uncompressed Baseline` | `∞` | `1.8804` | `6.56` | `1.5650` |
| 1. `T5 Ternary (1.60 b/w, Plain)` | `5.84 dB` | `2.4742` | `11.87` | `2.0592` (`+0.4942`) |
| 2. `T5 Ternary (1.60 b/w, +FWHT)` | `5.84 dB` | `2.4607` | `11.73` | `2.0479` (`+0.4830`) |
| 3. `1D Lloyd-Max Int2 (2.00 b/w, +FWHT)` | `9.37 dB` | `2.0744` | `7.96` | `1.7264` (`+0.1614`) |
| **4. `4D 600-Cell (2I) Full-256 (2.00 b/w, Plain)`** | **`10.12 dB`** | **`2.0457`** | **`7.73`** | **`1.7026` (`+0.1376`)** |
| 5. `4D 600-Cell (2I) Full-256 (2.00 b/w, +FWHT)` | `10.13 dB` | `2.0561` | `7.82` | `1.7112` (`+0.1462`) |
| 6. `8D E8 Fixed-16b (2.00 b/w, +FWHT, 1.8 MB CB)` | `10.13 dB` | `2.0408` | `7.70` | `1.6985` (`+0.1335`) |

#### D. Portable Scalar C (`-O2 -fno-tree-vectorize -fno-tree-slp-vectorize`, Xtensa-Like, NO x86 `pshufb`) at Full `Pip v15c` Scale (`7.0 MB` Body)
By building the 256-entry `int16` activation LUTs analytically from 600-cell symmetry (max `|entry| <= 4.16 × 4095 = 17,039 < 32,767`, verified `rel_err = 1.10e-3` vs direct reference, **0 Flash codebook reads**), `600-Cell` executes the **exact same `pip_t5i_rows` 2-row inner loop** as `Pip T5`:

| Kernel at Exact `Pip v15c` Scale (`13 minGRU + 1 SWA`, `7.0 MB/tok`) | Scalar `-O2` (No Vec) | Native `-O3` | LUT SRAM |
|---|---:|---:|---|
| 1. `Pip T5` Ternary (`7.03 MB`, `ffn=1280`) | `1.652 + 3.575 = 5.227 ms/tok` | `4.629 ms/tok` | `40.96 KB` |
| **2. `600-Cell` Analytical LUT Plain (`6.98 MB`, `ffn=800`)** | **`1.669 + 3.341 = 5.010 ms/tok` (`1.04×`)** | `4.742 ms/tok` (`0.98×`) | **`32.00 KB`** *(`-8 KB` vs T5!)* |
| 3. `600-Cell` Analytical LUT + FWHT (`6.98 MB`, `ffn=800`) | `0.164 + 1.669 + 3.341 = 5.173 ms/tok` (`1.01×`) | `4.837 ms/tok` (`0.96×`) | `32.00 KB` |
| 4. `600-Cell` Direct `4 KB` Unpack *(0 activation LUT)* | `15.286 ms/tok` (`0.34×` — 3× slower) | `23.832 ms/tok` (`0.19×`) | `4.00 KB` |

**Honest Actionable Verdict for `Pip-Cardputer`:** Keep **`Pip T5` (`1.60 b/w` ternary QAT)** for Pip — it wins QAT perplexity at equal Flash (`1.6079–1.6139` vs `1.6165–1.6237 BPB`), already has custom ESP32-S3 PIE assembly tables, and beats all 2-bit PTQ methods by `~0.8 PPL`. Use **4D 600-Cell Full-256** *only* when compressing a **pre-trained FP32/BF16 model post-training (`PTQ`)** to strict fixed-rate `2.00 b/w` without retraining or calibration data — where it beats 1D `Lloyd-Max` (`-0.23 PPL`, `+0.75 dB`) and matches `1.8 MB`-codebook `E8` with zero runtime codebook reads and `1.04×` scalar throughput parity with `T5`.

---

## 4. Reproduce Every Experiment

```bash
# Pillar 1: Round 1 + Round 2 Decisive 10-Seed Verification (GenericFSA, Converged LSTM, Compositional Holdout, S5)
python3 benchmark_pillar1_quat_600cell_ssm.py
python3 benchmark_pillar1_5cube_ssm.py
python3 benchmark_pillar1d_decisive_10seed.py --exp all

# Pillar 2: Round 1 + Round 2 Odd-Parity Wigner-3j (2,3,4) Chiral Bank & Full End-to-End C++ Timing
python3 benchmark_pillar2_i60_matching.py
python3 benchmark_pillar2b_9design_and_pose.py
python3 benchmark_pillar2c_chiral_wigner3j.py

# Pillar 3: Round 1 + Round 2 Direct Pip-Cardputer Ternary minGRU Showdown (QAT + PTQ + Portable Scalar C Kernels)
python3 benchmark_pillar3_600cell_vq.py
python3 benchmark_pillar3b_llm_2bit_600cell.py
python3 benchmark_pillar3c_pip_mingru_600cell.py
```
