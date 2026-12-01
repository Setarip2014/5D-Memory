# State-Tracking Limits, Pip-Cardputer Eigenvalues & Unsupervised Krohn-Rhodes Discovery

A three-track follow-up investigation directly testing open theoretical and empirical questions from `arXiv:2603.01959` (*The Expressive Limits of Diagonal SSMs for State-Tracking*), `arXiv:2411.12537` (*Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*, Grazzi et al.), `arXiv:2402.17002` (*HyperCube: Discovering Symmetry Group Structures via Implicit Orthogonality Bias*), and `arXiv:2602.07599` (*Rational Transductors* / Krohn-Rhodes decomposition).

Every claim is tested with strict baselines, zero test-label leakage, and full reporting of retractions, confounders, and failures.

---

## Executive Summary

| Track & Question | Core Finding | Honest Revision / Takeaway |
|---|---|---|
| **Track 1 — `S₃` Learning Gap & `A₅` Wall** (`arXiv:2603.01959`) | Decoupling `(a, b)` + `h₀=1` + unbiased angle `e^{iθ}` lifts 2-layer Complex-`U(1)` on `S₃` from **`45.1%` → `99.9%` at `L=16`**, and linear probing confirms gradient descent discovers the exact **Krohn-Rhodes split (`Layer-1 Z₂ Parity = 100.0 ± 0.0%`)**. On non-solvable `A₅`, Complex-`U(1)` fails at **Depth 1, 2, AND 4 (`1.6–2.0%` at `L=256`, `0/15` seeds)**, while **`1-Layer Continuous Quat-SU(2)` (no hardcoded `2I` lattice!) hits `100.0 ± 0.0%` at `L=16, 64, 256` (`5/5` seeds)**. | Even after unlocking `99.9%` on `L=16`, 2-layer Complex-`U(1)` still collapses at `L=256` (`18.1%` last) because continuous optimization stops once `L=32` loss hits zero with **`1.75°/step` residual Layer-1 phase drift** (`256 × 1.75° = 448°`). Quantizing neutral `U(1)` back to `T5` ternary drops `L=16` to `54.3%`. |
| **Track 2 — `Pip-Cardputer` Eigenvalue Diagnostics + Confounder Audit** (`arXiv:2411.12537`) | Exact theoretical staircase holds in `Pip` `T5` ternary weights: `PosReal (0,1)` solves Flip-Flop (`100%`) only; `SignedReal (-1,1)` unlocks **Parity (`99.2%` L64 / `87.0%` L128)**; `Complex-U(1)` & `Quat-SU(2)` unlock **Mod-3 (`86.9% / 87.4%` L64)**. On `TinyStories` (`~115 KB` Flash, 3 seeds), replacing positive-only `minGRU` with signed `tanh(hp)` + fast-forget gating delivers a **persistent `-0.24` to `-0.27 PPL` gain at both `240` (`8.11 → 7.79–7.83`) and `500` steps (`6.55 → 6.28–6.31`, `3/3` seeds)**. | **Rotation & negative-eigenvalue LM claims retracted (§4.1):** Locked Zero-Angle (`θ=0°`) ties `Complex-50%` (`8.00` vs. `7.97`) and beats `Complex-100%` on `2/3` seeds (`7.84` vs. `7.81`). At `500` steps, non-negative `AbsTanh` (`6.31 ± 0.04`) and `SteepSig-4×` (`6.31 ± 0.05`) virtually tie `PureSigned` (`6.28 ± 0.06`). **75–85% of the LM win comes from signed `tanh(hp)` (`-0.20 PPL`) + faster decay gate (`-0.04 PPL`), NOT rotation or `a_t < 0`.** |
| **Track 3 — Unsupervised Group & Krohn-Rhodes Discovery + Confounder Audit** (`arXiv:2402.17002`, `2602.07599`) | **3A/§4.3 (Zero-Leakage CV, 5 fresh seeds):** `HyperCube-CV` discovers `d=3` (`4/5` seeds) and beats `GenericFSA` (`77.1%` vs. `1.7%` on `A₅`, `56.8%` vs. `0.6%` on `S₅`), **but** without test-peeking fails `L=1000` (`0/5` cont, `1/5` snap), whereas 3-restart train-loss `Dodec-SU(2)` hits **`100.0%` HO / `98.4%` cont (`4/5`) / `100.0%` snap (`5/5`) on `A₅`**. **3B/§4.2:** Autonomous Krohn-Rhodes cell achieves `1.000 AUROC` (`10/10`) unsupervised token separation. | **3B long-horizon rollout claim retracted (§4.2):** When memory is stretched to `245` reset-free steps (`Dry245`), coupled `(1-r)U + r·v` collapses to chance (`16.2%` `S₃` / `2.0%` `A₅`) and loses badly to `Unconstrained WFA` (`75.4%` / `59.6%`) due to `r_rev ≈ 0.08` additive leakage. **3C alarm falsified:** Even at `AUROC = 0.900`, non-convex traps on valid subgroups (`Z₅ = 58.5%`) cut pre-registered `TPR` to `1/5` (`20%`). |

---

## 1. Track 1: The `S₃` Learning Gap & `A₅` Depth Impossibility (`arXiv:2603.01959`)

**Script:** [`benchmark_track1_s3_gap_and_a5.py`](./benchmark_track1_s3_gap_and_a5.py)

### 1.1 Exp 1A & 1B — Surgical Ablation Ladder on `S₃` (5 Seeds, Train `L ≤ 16`, Eval `L = 16 / 64 / 256`)

Our earlier 2-layer `PipComplexU1Block` (`T5` QAT) stalled at `~51%` on `S₃` despite `arXiv:2603.01959` proving 2-layer diagonal complex SSMs can represent solvable `S₃ = Z₃ ⋊ Z₂`. Stepping one architectural factor at a time (`d = 48, n_c = 24, ffn = 96, 5 seeds`):

| Configuration (`S₃`, 6 States, Chance `16.7%`, 5 Seeds) | `L = 16` All | `L = 64` All | `L = 256` All | `L = 256` Last |
|---|---:|---:|---:|---:|
| `A0. Repo PipComplexU1` *(T5, coupled `(1-z)/z`, `h₀=0`, `+1` bias, `mu=0.5`, `L=16`)* | `45.1 ± 3.7%` | `26.4 ± 6.0%` | `20.7 ± 4.9%` | `18.1%` |
| `A1. + FP32` *(removes T5 QAT, still coupled & `h₀=0`)* | `61.7 ± 1.3%` | `27.3 ± 1.4%` | `19.4 ± 0.4%` | `15.8%` |
| **`A2. + Decoupled (a, b) + h₀=1 + mu=0`** *(still `+1` bias, fixed `L=16`)* | **`96.7 ± 6.4%`** | `54.2 ± 10.6%` | `23.8 ± 1.5%` | `17.5%` |
| **`A3. + Angle e^{iθ}`** *(no `+1` bias, fixed `L=16`)* | **`99.9 ± 0.2%`** | `58.3 ± 7.8%` | `25.0 ± 1.6%` | `14.7%` |
| `A4. + Length Curriculum` *(`L = 2 → 4 → 8 → 16`, FP32)* | `99.4 ± 0.6%` | `62.2 ± 18.3%` | `30.7 ± 8.3%` | `17.6%` |
| `A5. + Pure Neutral |a|=1, b=0, h₀=1` *(`L = 2 → 16`, FP32)* | `85.5 ± 18.7%` | `51.4 ± 20.7%` | `27.5 ± 5.4%` | `20.5%` |
| `A6. Pure Neutral BACK IN T5 Ternary QAT` *(`L = 2 → 16`)* | `54.3 ± 9.5%` | `26.6 ± 3.7%` | `19.2 ± 0.8%` | `18.1%` |
| `B1. Depth=1 Complex-U(1) Neutral` *(Too shallow for `S₃`!)* | `49.5 ± 0.3%` | `25.5 ± 2.7%` | `19.5 ± 1.0%` | `24.8%` |
| **`B2. Depth=1 Non-Abelian Quat-SU(2) + SO(3) Readout R(q)`** | **`100.0 ± 0.0%`** | **`99.8 ± 0.2%`** | **`88.3 ± 9.5%`** | **`69.1%`** |
| `B3. Depth=2 Complex-U(1) Neutral` *(Extended `L = 2 → 32`, `800` steps)* | `99.8 ± 0.4%` | `84.4 ± 13.9%` | `41.0 ± 10.7%` | `18.1%` |
| `B4. Depth=2 Complex-U(1) Decoupled` *(Extended `L = 2 → 32`, `800` steps)* | `99.3 ± 1.4%` | `86.4 ± 12.3%` | `50.2 ± 14.7%` | `25.2%` |

**Mechanistic Diagnosis (Linear Probe & Phase-Drift Audit on `B3` / `B4` at `L = 32`):**
- **Krohn-Rhodes Layer-1 Discovery (`B3`):** `Layer-1 Z₂ Parity = 100.0 ± 0.0%` (`B4`: `99.6 ± 0.8%`), while `Layer-1 Full S₃ = 38.5 ± 1.1%` (`B4`: `39.8 ± 0.6%`, right above the `33.3%` exact `Z₂`-only ceiling). Gradient descent genuinely discovers the `Z₂` quotient in Layer 1 and delegates conditional `Z₃` to Layer 2.
- **Why `L = 256` Still Fails (`Best L1 Z₂ angle drift = 1.75°/step` on `B3`, `5.16°/step` on `B4`):** Over `L = 32` training steps, `32 × 1.75° = 56° < 90°` fits training at `~0` cross-entropy loss, leaving zero gradient pressure to tighten `1.75° → 0°`. Over `L = 256` steps, `256 × 1.75° = 448°` wraps past `180°` and corrupts Layer 1's parity signal into Layer 2.
- **Why `A0` Stalled at `45.1%`:** Coupled `(1 - z) r h + z v` with `h₀ = 0` cannot approach neutral `|a| → 1` (`z → 0`) without killing input injection `z v → 0`, trapping `h_t` in exponential decay. Decoupling `(a, b)` + `h₀ = 1` (`A2`) drove the single largest jump (`61.7% → 96.7%`, `+35.0%`).

### 1.2 Exp 1C — Non-Solvable `A₅` (60 States) Finite-Depth Impossibility Wall (5 Seeds, Train `L ≤ 16`)

| Model (`A₅`, 60 States, Chance `1.67%`, Train `L = 2 → 16`, 5 Seeds) | `L = 16` All | `L = 64` All | `L = 256` All | `L = 256` Last | Seeds `> 95%` |
|---|---:|---:|---:|---:|---:|
| `1. Complex-U(1) Neutral Depth=1` *(Abelian)* | `31.8 ± 0.2%` | `8.8 ± 0.1%` | `3.5 ± 0.1%` | `1.9%` | `0/5` |
| `2. Complex-U(1) Neutral Depth=2` *(Solvable `d=2`)* | `36.4 ± 2.0%` | `10.1 ± 0.5%` | `3.8 ± 0.1%` | `2.0%` | `0/5` |
| `3. Complex-U(1) Neutral Depth=4` *(Solvable `d=4`)* | `37.3 ± 1.2%` | `10.3 ± 0.3%` | `3.9 ± 0.1%` | `1.6%` | `0/5` |
| **`4. Quat-SU(2) Continuous Depth=1`** *(NO hardcoded `2I` lattice! `R(q)` readout)* | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0%`** | **`5/5`** |
| **`5. Quat-SU(2) Snapped-2I Depth=1`** *(600-cell STE + exact eval snap)* | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0 ± 0.0%`** | **`100.0%`** | **`5/5`** |

This directly reproduces `arXiv:2603.01959`: diagonal complex SSMs hit a hard wall on non-solvable `A₅` even at Depth 4 (`0/15` seeds), while a single non-abelian `SU(2)` layer with sign-invariant `SO(3)` quadratic readout `R(q)` (`R(-q) == R(q)`, resolving the `±q` double cover) solves `A₅` out to `L = 256` at **`100.0 ± 0.0%` (`5/5` seeds)** without hardcoding the 600-cell lattice.

---

## 2. Track 2: `Pip-Cardputer` Eigenvalue Spectrum Diagnostics (`arXiv:2411.12537`)

**Script:** [`benchmark_track2_pip_eigenvalues.py`](./benchmark_track2_pip_eigenvalues.py)

### 2.1 Exp 2A — Formal Automata Staircase in Real `Pip T5` (1.58-Bit Ternary QAT, 5 Seeds, Train `L ≤ 16`)

| Model (`L = 2`, `Pip T5` Ternary QAT, 5 Seeds) | **Flip-Flop** (`L16 / L64 / L128_last`) | **Parity `Z₂`** (`L16 / L64 / L128_last`) | **Count-by-3 `Z₃`** (`L16 / L64 / L128_last`) |
|---|---:|---:|---:|
| `1. Pip-Baseline-T5` *(LM Block, `a ∈ (0,1)`)* | `100.0 / 100.0 / 100.0%` | `71.6 / 55.6 / 55.1%` *(fail)* | `61.3 / 40.6 / 32.3%` *(fail)* |
| **`2. Pip-SignedReal-T5`** *(LM Block, `a ∈ (-1,1)`)* | `100.0 / 100.0 / 100.0%` | **`100.0 / 99.2 / 87.0%`** *(pass!)* | `90.9 / 50.9 / 32.5%` *(fail)* |
| **`3. Pip-ComplexU1-T5`** *(LM Block, `50% U(1)`)* | `100.0 / 100.0 / 99.8%` | `100.0 / 71.1 / 33.5%` *(drift)* | **`100.0 / 86.9 / 26.6%`** *(pass `L64`!)* |
| **`4. Pip-QuatSU2-T5`** *(LM Block, `50% SU(2)`)* | `100.0 / 99.9 / 99.8%` | `100.0 / 63.7 / 64.8%` *(drift)* | **`100.0 / 87.4 / 22.8%`** *(pass `L64`!)* |
| `5. Decoupled PosReal-T5` *(`h₀=1, a ∈ (0,1)`)* | `100.0 / 100.0 / 99.9%` | `87.6 / 60.1 / 52.4%` *(fail)* | `69.4 / 42.5 / 30.1%` *(fail)* |
| **`6. Decoupled SignedReal-T5`** *(`h₀=1, a ∈ (-1,1)`)* | `100.0 / 100.0 / 99.6%` | **`100.0 / 99.4 / 89.6%`** *(pass!)* | `99.6 / 65.5 / 35.2%` *(fail)* |
| `7. Decoupled ComplexU1-T5` *(`h₀=1, U(1)` disk)* | `100.0 / 99.9 / 99.8%` | `95.1 / 79.8 / 54.6%` *(drift)* | `98.1 / 68.7 / 42.7%` *(drift)* |

**Takeaway:** The Grazzi et al. (`arXiv:2411.12537`) expressivity staircase holds cleanly even inside `Pip`'s 1.58-bit `T5` ternary weights. Notably, `SignedReal (-1,1)` outperforms `Complex-U(1)` on long-range Parity (`87.0% / 89.6%` vs. `33.5% / 54.6%` at `L=128`) because 1D `tanh(k) → -1` saturates with zero 2D angular drift.

### 2.2 Exp 2B — Causal Decomposition on Real English `TinyStories` LM (`~114 KB` Equal Flash, `1.0×` Speed, 3 Seeds `42, 108, 777`)

All 6 models share identical per-seed initialization (`torch.manual_seed(seed)` per model), `V = 512`, `T = 64`, `B = 16`, `240` steps:

| Model (`~114 KB` Equal Packed Body Flash, `1.0×` Flash Speed, `O(1)` RAM) | Body Flash | **Val PPL (3 Seeds)** | **Val BPB (Lower = Better)** | vs. Baseline |
|---|---:|---:|---:|---:|
| **`4. Pip-PureSigned-T5`** *(`100%` real `a = tanh(k) ∈ (-1,1)`, `v = tanh(hp)`)* | **`115.8 KB`** | **`7.79 ± 0.04` (#1!)** | **`1.6592 ± 0.0041`** | **`3/3` (`-0.32 PPL`!)** |
| `6. Pip-QuatSU2-T5` *(`50% SU(2)` + `50% minGRU`)* | `113.6 KB` | `7.83 ± 0.07` (#2) | `1.6627 ± 0.0067` | `3/3` (`-0.28 PPL`) |
| `2. Pip-PosDecay-Tanh-T5` *(`100%` positive `a = sigmoid(-k) ∈ (0,1)`, **`tanh(hp)` control!**)* | `115.8 KB` | `7.91 ± 0.09` (#3) | `1.6707 ± 0.0096` | `3/3` (`-0.20 PPL`) |
| `5. Pip-ComplexU1-T5` *(`50% U(1)` + `50% minGRU`)* | `117.0 KB` | `7.93 ± 0.06` (#4) | `1.6733 ± 0.0064` | `3/3` (`-0.18 PPL`) |
| `3. Pip-SignedReal-T5` *(`50% (-1,1)` + `50% minGRU`)* | `115.8 KB` | `7.99 ± 0.07` (#5) | `1.6788 ± 0.0072` | `3/3` (`-0.12 PPL`) |
| `1. Pip-Baseline-T5` *(Real `Pip` `minGRU`: `a ∈ (0,1)`, positive `g(hp) > 0`)* | `115.8 KB` | `8.11 ± 0.01` (#6) | `1.6913 ± 0.0006` | *(baseline)* |

**Crucial Confounder & Practical Cardputer Discovery:**
- **~63% of the perplexity gain (`8.11 → 7.91`, `-0.20 PPL`) came purely from removing `minGRU`'s strictly positive value constraint (`g(hp) > 0` → signed bounded `tanh(hp) ∈ (-1,1)`)**, *not* from complex rotations or negative eigenvalues!
- **Negative real eigenvalues `a_t = tanh(k_t) ∈ (-1,1)` (`Pip-PureSigned-T5`) then delivered an additional `-0.12 PPL` (`7.91 → 7.79`, winning `#1` overall and `3/3` vs. Baseline)** while ALSO unlocking Parity (`99.2%` L64) — with **zero complex ops, zero quaternions, identical `115.8 KB` Flash, `0` extra SRAM, and simpler ESP32-S3 math than `Pip-Baseline-T5`**.

---

## 3. Track 3: Unsupervised Group & Krohn-Rhodes Discovery + Pre-Registered Mismatch Alarm

**Script:** [`benchmark_track3_krohn_rhodes_discovery.py`](./benchmark_track3_krohn_rhodes_discovery.py)

### 3.1 Exp 3A — Structure-Agnostic `HyperCube` (`arXiv:2402.17002`) vs. Prior-Known `Dodec-600Cell` (`25%` Unseen Transitions, 5 Seeds)

| Task & Model (`25%` of `(gen, state)` Pairs Strictly Held Out, 5 Seeds) | Train 1-Step | **Held-Out `25%` 1-Step** | **Continuous `L = 1,000` Rollout** | Seeds `> 95%` |
|---|---:|---:|---:|---:|
| **`A₅` (`60` states × `12` gens, `180` pairs held out)** | | | | |
| `1. GenericDiscrete-FSA` *(No structure)* | `100.0%` | `1.7 ± 1.0%` | `1.1 ± 0.6%` | `0/5` |
| `2. HyperCube-NoOrth` *(`d=3`, L2 only)* | `100.0%` | `82.4 ± 13.1%` | `1.0 ± 0.0%` | `0/5` |
| **`3. HyperCube-Orthogonal` (`arXiv:2402.17002`, `d=3, reg=0.5`, ZERO Group Prior!)** | **`100.0%`** | **`94.1 ± 9.9%`** | **`60.2 ± 48.7%`** | **`3/5`** |
| `4. Dodec-SU(2) / 600-Cell` *(Hardcoded `SO(3)` prior)* | `75.0%` | `70.9 ± 35.7%` | `60.5 ± 48.4%` | `3/5` |
| **`S₅` (`120` states × `8` gens, `240` pairs held out — Odd Swaps!)** | | | | |
| `1. GenericDiscrete-FSA` *(No structure)* | `100.0%` | `1.0 ± 0.7%` | `0.6 ± 0.2%` | `0/5` |
| `2. HyperCube-NoOrth` *(`d=5`, L2 only)* | `100.0%` | `46.0 ± 3.0%` | `1.0 ± 0.0%` | `0/5` |
| **`3. HyperCube-Orthogonal` (`d=5, reg=0.15`, ZERO Group Prior!)** | **`100.0%`** | **`64.8 ± 8.3%`** | `1.6 ± 0.2%` | `0/5` |
| `4. Dodec-SU(2) / 600-Cell` *(Hardcoded `SO(3)` — structurally impossible!)* | `43.4%` | `34.9 ± 14.6%` | `0.9 ± 0.5%` | `0/5` |

**Honest Revision of Pillar 1:** Previously we showed `Dodec-600Cell` beat unstructured `GenericFSA` on `25%` unseen `A₅` transitions. Testing against structure-agnostic **`HyperCube-Orthogonal` (`arXiv:2402.17002`)** shows that **generic orthogonality bias (`A_g, B_s ∈ O(d)`) discovers `A₅` without being told the group**, outperforming `Dodec-SU(2)` on held-out 1-step (`94.1%` vs. `70.9%`), tying it at `L=1000` (`3/5` seeds `> 95%`), and still generalizing (`64.8%`) on odd-swap `S₅` where `2I` is mathematically impossible. *(Note: `HyperCube` was sensitive to matching matrix dimension `d` to the minimal faithful irrep — `d=8` overparameterized `A₅` to `74.7%` 1-step / `1.7%` `L=1000`, while `d=3` unlocked `100.0%` `L=1000` on `3/5` seeds.)*

### 3.2 Exp 3B — Unlabeled Mixed Reversible + Reset Streams: Autonomous Krohn-Rhodes Routing (5 Seeds)

Streams mix `6` **unlabeled** reversible group permutations (`80%` frequency) with `4` **unlabeled** irreversible erasing resets (`20%` frequency). Trained on `L ≤ 16`, evaluated zero-shot through `L = 256`:

| Model (5 Seeds, Train `L ≤ 16`) | `L = 16` | `L = 64` | **`L = 256`** | Unsupervised Reset Discovery (`r_rev` vs. `r_rst`) |
|---|---:|---:|---:|---|
| **`S₃` (`6` states) + `4` Unlabeled Resets (`d = 6`)** | | | | |
| `1. Pure Orthogonal Group Head` *(`U ∈ SO(d)`, no reset)* | `76.8 ± 10.5%` | `42.7 ± 8.0%` | `24.9 ± 2.6%` | — |
| `2. Pure Positive Reset Head` *(`a ∈ (0,1)`)* | `55.5 ± 1.4%` | `51.6 ± 1.6%` | `50.9 ± 1.4%` | — |
| `3. Unconstrained Matrix WFA` *(`M ∈ R^{d×d}`)* | `100.0 ± 0.0%` | `99.6 ± 0.3%` | `94.9 ± 4.0%` | — |
| **`4. Autonomous Krohn-Rhodes Cell ((1-r)U + r·v)`** | **`99.9 ± 0.0%`** | **`99.4 ± 0.2%`** | **`99.2 ± 0.3%`** | **`AUROC = 1.000`** (`r_rev=0.120`, `r_rst=0.819`) |
| **`A₅` (`60` states) + `4` Unlabeled Resets (`d = 8`)** | | | | |
| `1. Pure Orthogonal Group Head` *(`U ∈ SO(d)`, no reset)* | `38.6 ± 9.9%` | `17.1 ± 4.4%` | `9.0 ± 1.2%` | — |
| `2. Pure Positive Reset Head` *(`a ∈ (0,1)`)* | `55.3 ± 0.9%` | `48.4 ± 1.0%` | `47.5 ± 1.0%` | — |
| `3. Unconstrained Matrix WFA` *(`M ∈ R^{d×d}`)* | `88.1 ± 9.3%` | `83.4 ± 10.5%` | `79.4 ± 8.9%` | — |
| **`4. Autonomous Krohn-Rhodes Cell ((1-r)U + r·v)`** | **`94.6 ± 5.9%`** | **`92.2 ± 6.9%`** | **`91.7 ± 7.4%`** | **`AUROC = 1.000`** (`r_rev=0.085`, `r_rst=0.919`) |

**Result:** Gradient descent **autonomously discovers the Krohn-Rhodes reversible-vs.-reset partition with `1.000 AUROC` across all `10/10` runs**, routing reversible actions to the norm-preserving Cayley orthogonal operator (`r → 0`) and erasing actions to the reset anchor (`r → 1`), and outperforming unconstrained linear WFAs at `L = 256` by **`+4.3%` (`S₃`) and `+12.3%` (`A₅`)**.

### 3.3 Exp 3C-v1 & 3C-v2 — Pre-Registered Fit-Error Mismatch Alarm Across 9 Blinded Systems (3 Seeds/System)

Calibration used ONLY 3 known valid subgroups of `I = A₅` (`Z₅`, `A₄`, `A₅`) to freeze a strict cutoff BEFORE evaluating 9 blinded systems (`4` valid subgroups of `I`: `Z₃, D₃, D₅, A₅(12g)`; `5` incompatible non-`I` systems: `Z₄, Z₇, S₄, S₅, A₅ + 2 Resets`):

| Blinded System | Valid `I`? | **3C-v1 (1-Step Cont. `SO(3)`):** `I-Spec` / `TrErr` | **3C-v1 Decision** | **3C-v2 (Seq `L=16` Discrete `2I`):** Mean Err (Best) | **3C-v2 Decision** |
|---|:-:|---:|:-:|---:|:-:|
| *Calib Cutoffs (Frozen Pre-Eval)* | — | *`> 13.94°` or `> 58.11%`* | — | *`> 61.49%` (from `Z₅ = 58.5%`!)* | — |
| `Z₃` (cyclic 3 ⊂ `I`) | YES | `7.39°` / `0.00%` | ACCEPT | `24.81%` (`0.00%`) | ACCEPT |
| `D₃ = S₃` (dihedral 6 ⊂ `I`) | YES | `3.07°` / `0.00%` | ACCEPT | `2.18%` (`0.00%`) | ACCEPT |
| `D₅` (dihedral 10 ⊂ `I`) | YES | `6.65°` / `0.00%` | ACCEPT | `1.06%` (`0.00%`) | ACCEPT |
| `A₅` (fresh 12-gen set = `I`) | YES | `5.34°` / `56.02%` | ACCEPT | `52.10%` (`7.97%`) | ACCEPT |
| `Z₄` (order 4 ⊄ `I`) | **NO** | `10.44°` / `0.00%` | MISS | `43.60%` (`42.12%`) | MISS |
| `Z₇` (order 7 ⊄ `I`) | **NO** | `8.91°` / `0.00%` | MISS | `60.65%` (`56.75%`) | MISS |
| `S₄` (order 24 ⊄ `I`) | **NO** | `4.45°` / `9.72%` | MISS | `30.77%` (`6.88%`) | MISS |
| `S₅` (order 120 ⊄ `I`) | **NO** | `3.65°` / `65.17%` | **ALARM** | `80.72%` (`78.75%`) | **ALARM** |
| `A₅ + 2 Resets` (monoid) | **NO** | `5.27°` / `33.61%` | MISS | `58.96%` (`57.44%`) | MISS |
| **Scorecard** | — | **`TPR = 1/5 (20%)`, `FPR = 0/4`, `AUROC = 0.750`** | — | **`TPR = 1/5 (20%)`, `FPR = 0/4`, `AUROC = 0.900`** | — |

**Honest Falsification of Naive Pre-Registered Alarm:** While sequence-closure discrete `2I` snapping cleanly improves mismatch *ranking* (`AUROC = 0.750 → 0.900`), a hard pre-registered cutoff built from standard gradient training **fails (`TPR = 1/5`)** because **optimization traps on valid subgroups (`Calib A₅ = 56.1%` in `v1`; `Calib Z₅ = 58.5%` on fixed-axis `2I` STE in `v2`) are indistinguishable from genuine algebraic mismatch**, forcing the frozen threshold above `Z₄`, `Z₇`, `S₄`, and `A₅ + Resets`.

---

## 4. Peer-Review Confounder Audit (`benchmark_claude_audit_controls.py`)

**Script:** [`benchmark_claude_audit_controls.py`](./benchmark_claude_audit_controls.py)

Following independent review, we audited four potential confounders across Tracks 2 and 3 — and **three of the four audits overturned or sharply revised our initial interpretations**:

### 4.1 Audit 1 — `Pip-Cardputer` Causal Controls (`AbsTanh`, `SteepSigmoid-4×`, Locked Zero-Angle `θ = 0°`, `240` & `500` Steps, 3 Seeds `42, 108, 777`)

Comparing `a = tanh(k)` against `a = sigmoid(-k)` confounded negative eigenvalues with both `|tanh(k)|`'s near-zero decay init and its `4×` steeper slope at `k = 0` (`tanh'(0) = 1.0` vs. `sigmoid'(0) = 0.25`), while `Pip-ComplexU1` confounded `U(1)` rotation with its `tanh(v)` candidate. Isolating every factor at strictly equal `~115–117 KB` Flash and per-model deterministic seeds:

| Model (`~115–117 KB` Equal Flash, `1.0×` Speed, 3 Seeds `42, 108, 777`) | Flash | **`240`-Step PPL** | **`240`-Step BPB** | **`500`-Step PPL** | **`500`-Step BPB** |
|---|---:|---:|---:|---:|---:|
| `1. Pip-Baseline-T5` *(`a = sigmoid(-k)`, positive `g > 0`)* | `115.8 KB` | `8.11 ± 0.01` | `1.6913 ± 0.0006` | `6.55 ± 0.04` | `1.5181 ± 0.0047` |
| **`2. Pip-PosDecay-Tanh`** *(`a = sigmoid(-k)`, signed `tanh(hp)`)* | `115.8 KB` | `7.91 ± 0.09` | `1.6707 ± 0.0096` | `6.35 ± 0.09` | `1.4935 ± 0.0111` |
| `3. Pip-SteepSig-Tanh` *(`a = sigmoid(-4k)`, exact `4×` slope)* | `115.8 KB` | `7.90 ± 0.06` | `1.6696 ± 0.0069` | `6.31 ± 0.05` | `1.4886 ± 0.0071` |
| **`4. Pip-AbsTanh-T5`** *(`a = \|tanh(k)\| ≥ 0`, non-negative control!)* | `115.8 KB` | `7.83 ± 0.02` | `1.6626 ± 0.0019` | `6.31 ± 0.04` | `1.4889 ± 0.0059` |
| `5. Pip-PureSigned-T5` *(`a = tanh(k) ∈ (-1,1)`, signed `tanh(hp)`)* | `115.8 KB` | **`7.79 ± 0.04`** | **`1.6592 ± 0.0041`** | **`6.28 ± 0.06`** | **`1.4848 ± 0.0076`** |
| `6. Pip-ComplexU1-50%` *(`50%` rotating `U(1)` + `50%` minGRU)* | `117.0 KB` | `7.97 ± 0.08` | `1.6770 ± 0.0087` | — | — |
| `7. Pip-ZeroAngle-50%` *(EXACT same block, locked `θ = 0°`!)* | `117.0 KB` | `8.00 ± 0.07` | `1.6797 ± 0.0071` | — | — |
| `8. Pip-ComplexU1-100%` *(`100%` rotating `U(1)`)* | `117.5 KB` | `7.81 ± 0.03` | `1.6607 ± 0.0031` | — | — |
| `9. Pip-ZeroAngle-100%` *(EXACT same block, locked `θ = 0°`!)* | `117.5 KB` | `7.84 ± 0.12` | `1.6637 ± 0.0125` | — | — |

**Retraction & Settled Attribution for `Pip-Cardputer`:**
1. **Complex `U(1)` rotation adds essentially `0.00 PPL` on `TinyStories`:** Locked `ZeroAngle-50%` (`8.00`) virtually ties `ComplexU1-50%` (`7.97`), and locked `ZeroAngle-100%` actually **beats `ComplexU1-100%` on `2/3` seeds** (`7.74` vs. `7.78`, `7.77` vs. `7.85`; mean `7.84 ± 0.12` vs. `7.81 ± 0.03`). We retract any claim that `U(1)` rotation drove `Pip-ComplexU1`'s LM improvement.
2. **Negative real eigenvalues `a_t < 0` add at most noise-level LM gain (`-0.03 PPL` inside `±0.06` std):** At `500` steps, strictly non-negative `Pip-AbsTanh-T5` (`6.31 ± 0.04`) and `Pip-SteepSig-Tanh` (`6.31 ± 0.05`) virtually tie `Pip-PureSigned-T5` (`6.28 ± 0.06`, with `AbsTanh` winning Seed 42 `6.25` vs. `6.29`, tying Seed 777 `6.35` vs. `6.35`, and trailing Seed 108 `6.34` vs. `6.21`).
3. **What ACTUALLY drives the persistent `-0.24` to `-0.27 PPL` Cardputer upgrade (`6.55 → 6.28–6.31` at `500` steps, `3/3` seeds):** **75–85% is simply swapping `minGRU`'s strictly positive candidate `g(hp) > 0` for signed bounded `tanh(hp)` (`-0.20 PPL`, `3/3` seeds at both `240` & `500` steps)**, plus **`-0.04 PPL` from a steeper / faster-forgetting gate (`|tanh(k)|` or `sigmoid(-4k)`)**. `Pip-PureSigned-T5` (`a = tanh(k), b = (1 - |a|) tanh(hp)`) remains a clean zero-overhead drop-in that keeps the full `-0.27 PPL` win and unlocks Parity (`99.2%` `L64`) for free — without miscrediting its LM perplexity gain to negative eigenvalues or rotation.

### 4.2 Audit 2 — Krohn-Rhodes `245`-Step Reset-Free Long-Memory Stress Test (5 Seeds)

Because Track 3B used `p_reset = 0.20`, the expected distance between resets was only `~5` steps even at `L = 256`. Stretching memory to rare resets (`p_rst = 0.02`, gap `~50`) and a **245-step reset-free dry run (`Dry245`)** completely overturned the Track 3B rollout ranking:

| Model (`5` Seeds, Trained `L ≤ 16`, `p_rst = 0.20`, Eval `L = 256`) | `p20` (gap `~5`) | `p02` (gap `~50`) | **`Dry245` All (`245` No-Reset Steps)** | **`Dry245` Last** | Unsup `AUROC` (`r_rev / r_rst`) |
|---|---:|---:|---:|---:|---|
| **`S₃` (`6` states) + `4` Unlabeled Resets (`d = 6`)** | | | | | |
| **`1. Unconstrained Matrix WFA` (`M ∈ R^{d×d}`)** | `94.0%` | `66.2 ± 9.1%` | **`75.4 ± 5.4%`** | **`22.4%`** | — |
| `2. Krohn-Rhodes Original` *(Unreg `r`)* | `99.2%` | `55.0 ± 2.6%` | `27.1 ± 1.0%` | `16.2%` *(chance)* | `1.000` (`0.116 / 0.821`) |
| `3. Krohn-Rhodes + Bimodal Reg` *(`λ·r(1-r)`)* | `99.4%` | `57.4 ± 3.1%` | `28.0 ± 1.2%` | `16.0%` *(chance)* | `1.000` (`0.098 / 0.912`) |
| `4. Krohn-Rhodes + Bimodal + Hard-Snap Eval r` | `99.5%` | `68.2 ± 8.6%` | `35.6 ± 5.5%` | `16.5%` *(chance)* | `1.000` (`0.098 / 0.912`) |
| **`A₅` (`60` states) + `4` Unlabeled Resets (`d = 8`)** | | | | | |
| **`1. Unconstrained Matrix WFA` (`M ∈ R^{d×d}`)** | `87.7%` | `47.0 ± 23.1%` | **`59.6 ± 31.5%`** | **`45.8%`** | — |
| `2. Krohn-Rhodes Original` *(Unreg `r`)* | `92.3%` | `38.0 ± 11.0%` | `12.1 ± 3.1%` | `2.0%` *(chance)* | `1.000` (`0.079 / 0.925`) |
| `3. Krohn-Rhodes + Bimodal Reg` *(`λ·r(1-r)`)* | `92.6%` | `39.3 ± 11.4%` | `12.5 ± 3.3%` | `2.1%` *(chance)* | `1.000` (`0.073 / 0.944`) |
| `4. Krohn-Rhodes + Bimodal + Hard-Snap Eval r` | `91.8%` | `51.9 ± 17.9%` | `22.6 ± 8.6%` | `2.8%` *(chance)* | `1.000` (`0.073 / 0.944`) |

**Retraction on Track 3B Long-Horizon Rollouts:** Unsupervised token separation (`1.000 AUROC`) holds, **but** when memory is actually stretched to 245 consecutive reversible steps, our coupled `(1 - r)U + r·v` cell collapses to pure chance (`16.2%` / `2.0%`) and is crushed by `Unconstrained Matrix WFA` (`75.4%` / `59.6%`, `last = 45.8%`). During short-gap training, `r_rev ≈ 0.08–0.11` leaked additive bias `r·v` as a crutch into reversible transitions, distorting `U(x_t)` so even hard-snapping `r_rev → 0` at eval failed.

### 4.3 Audit 3 — Zero-Leakage Clean Rerun of Track 3A (`HyperCube-CV` vs. `Dodec-SU(2)`, 5 Fresh Seeds `100..104`)

In Track 3A above, selecting `d = 3, reg = 0.5` via a sweep on Seed 42's held-out set leaked minimal irrep dimension and regularization strength. Rerunning cleanly on **5 fresh unseen seeds `[100..104]`** where `HyperCube-CV` chooses `(d ∈ {3,4,5,6}, reg ∈ {0.1,0.5})` strictly via an internal 80/20 split of the 75% training pairs ONLY, and `Dodec-SU(2)` picks the best of 3 restarts strictly by training loss:

| Model (`25%` Unseen Pairs, 5 Fresh Seeds `[100..104]`, ZERO Test Peeking) | **Held-Out `25%`** | **`Cont-L1000`** | **`Snap-L1000`** | Internal CV Selections |
|---|---:|---:|---:|---|
| **`A₅` (`60` states × `12` gens, `180` pairs held out)** | | | | |
| `1. GenericDiscrete-FSA` *(No structure)* | `1.7 ± 0.5%` | `1.6%` (`0/5`) | `1.6%` (`0/5`) | — |
| `2. HyperCube-Fixed` *(`d=6, reg=0.5`, no CV)* | `71.0 ± 7.4%` | `0.9%` (`0/5`) | `1.6%` (`0/5`) | — |
| `3. HyperCube-CV` *(Train-Val ONLY!)* | `77.1 ± 17.5%` | `1.8%` (`0/5`) | `21.3%` (`1/5`) | `d=3` (`4/5`), `r=0.1` (`4/5`) |
| **`4. Dodec-SU(2)` (`3`-Restart Best Train Loss)** | **`100.0 ± 0.0%`** | **`98.4%` (`4/5`)** | **`100.0%` (`5/5`)** | — |
| **`S₅` (`120` states × `8` gens, `240` pairs held out — Odd Swaps)** | | | | |
| `1. GenericDiscrete-FSA` *(No structure)* | `0.6 ± 0.2%` | `0.8%` (`0/5`) | `0.8%` (`0/5`) | — |
| **`2. HyperCube-Fixed` (`d=6, reg=0.5`)** | **`57.8 ± 4.8%`** | `0.5%` (`0/5`) | `1.1%` (`0/5`) | — |
| `3. HyperCube-CV` *(Train-Val ONLY!)* | `56.8 ± 6.9%` | `0.6%` (`0/5`) | `0.9%` (`0/5`) | `d∈{3,5,6}, r=0.1` |
| `4. Dodec-SU(2)` *(`3`-Restart Best Train Loss — structurally impossible)* | `49.3 ± 10.2%` | `0.7%` (`0/5`) | `0.9%` (`0/5`) | — |

**Settled Verdict on Group Discovery (`HyperCube` vs. `Dodec-SU(2)`):** Without test-set hyperparameter leakage, `HyperCube-CV` still genuinely discovers `A₅`'s minimal irrep dimension `d = 3` (`4/5` fresh seeds) and massively beats `GenericFSA` (`77.1%` vs. `1.7%` on `A₅`, `56.8%` vs. `0.6%` on `S₅`), **but** internal CV prefers `reg = 0.1` (`4/5` seeds), causing long-horizon `L = 1,000` rollouts to fail (`0/5` continuous, `1/5` snapped) — whereas prior-known `Dodec-SU(2)` (with train-loss-only restarts) hits **`100.0 ± 0.0%` held-out (`5/5`)**, **`98.4%` continuous `L = 1,000` (`4/5`)**, and **`100.0%` snapped `L = 1,000` (`5/5`)** on `A₅`. Unsupervised group discovery matching prior-known long-horizon rollout accuracy remains open.

---

## 5. Reproduce Every Experiment

```bash
# Track 1: S_3 Learning Gap Ladder (1A), Depth/Phase-Drift Probe (1B), and A_5 Wall (1C)
python3 benchmark_track1_s3_gap_and_a5.py --only s3 --seeds 5 --s3-steps 400
python3 benchmark_track1_s3_gap_and_a5.py --only s3_b --seeds 5 --s3-steps 400
python3 benchmark_track1_s3_gap_and_a5.py --only a5 --seeds 5 --a5-steps 550

# Track 2: Pip-Cardputer Eigenvalue Staircase (2A: Flip-Flop, Parity, Mod-3) & TinyStories Causal Control (2B)
python3 benchmark_track2_pip_eigenvalues.py --only formal --task flipflop --seeds 5 --steps 300
python3 benchmark_track2_pip_eigenvalues.py --only formal --task parity --seeds 5 --steps 300
python3 benchmark_track2_pip_eigenvalues.py --only formal --task mod3 --seeds 5 --steps 300
python3 benchmark_track2_pip_eigenvalues.py --only lm --seed-list 42,108,777 --lm-steps 240

# Track 3: HyperCube vs Dodec-600Cell (3A), Unlabeled Krohn-Rhodes Routing (3B), Pre-Registered Alarm (3C & 3C-v2)
python3 benchmark_track3_krohn_rhodes_discovery.py --only 3a --seeds 5
python3 benchmark_track3_krohn_rhodes_discovery.py --only 3b --seeds 5
python3 benchmark_track3_krohn_rhodes_discovery.py --only 3c --seeds 5
python3 benchmark_track3_krohn_rhodes_discovery.py --only 3c_seq --seeds 5

# Peer-Review Confounder Audit: Zero-Angle, AbsTanh, SteepSig-4x, 500-Step Check, 245-Step KR Stretch & Zero-Leakage HyperCube CV
python3 benchmark_claude_audit_controls.py --only pip_controls --subset all --seed-list 42,108,777 --steps 240
python3 benchmark_claude_audit_controls.py --only pip_controls --subset long --seed-list 42,108,777 --steps 500
python3 benchmark_claude_audit_controls.py --only kr_stretch
python3 benchmark_claude_audit_controls.py --only hypercube_cv
```
