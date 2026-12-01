# State-Tracking Limits, Pip-Cardputer Eigenvalues & Unsupervised Krohn-Rhodes Discovery

A three-track follow-up investigation directly testing open theoretical and empirical questions from `arXiv:2603.01959` (*The Expressive Limits of Diagonal SSMs for State-Tracking*), `arXiv:2411.12537` (*Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*, Grazzi et al.), `arXiv:2402.17002` (*HyperCube: Discovering Symmetry Group Structures via Implicit Orthogonality Bias*), and `arXiv:2602.07599` (*Rational Transductors* / Krohn-Rhodes decomposition).

Every claim is tested with strict baselines, zero test-label leakage, and full reporting of retractions, confounders, and failures.

---

## Executive Summary

| Track & Question | Core Finding | Honest Revision / Takeaway |
|---|---|---|
| **Track 1 — `S₃` Learning Gap & `A₅` Wall** (`arXiv:2603.01959`) | Decoupling `(a, b)` + `h₀=1` + unbiased angle `e^{iθ}` lifts 2-layer Complex-`U(1)` on `S₃` from **`45.1%` → `99.9%` at `L=16`**, and linear probing confirms gradient descent discovers the exact **Krohn-Rhodes split (`Layer-1 Z₂ Parity = 100.0 ± 0.0%`)**. On non-solvable `A₅`, Complex-`U(1)` fails at **Depth 1, 2, AND 4 (`1.6–2.0%` at `L=256`, `0/15` seeds)**, while **`1-Layer Continuous Quat-SU(2)` (no hardcoded `2I` lattice!) hits `100.0 ± 0.0%` at `L=16, 64, 256` (`5/5` seeds)**. | Even after unlocking `99.9%` on `L=16`, 2-layer Complex-`U(1)` still collapses at `L=256` (`18.1%` last) because continuous optimization stops once `L=32` loss hits zero with **`1.75°/step` residual Layer-1 phase drift** (`256 × 1.75° = 448°`). Quantizing neutral `U(1)` back to `T5` ternary drops `L=16` to `54.3%`. |
| **Track 2 — `Pip-Cardputer` Eigenvalue Diagnostics + Confounder Audit** (`arXiv:2411.12537`) | Exact theoretical staircase holds in `Pip` `T5` ternary weights: `PosReal (0,1)` (`Pip-Baseline`, `100% PosDecay-Tanh`, `100% AbsTanh`) solves Flip-Flop (`100%`) only and fails Parity (`55.6%–57.8%` `L64`); **`100% Pip-PureSigned-T5`** directly unlocks **Parity (`100.0%` `L16`, `99.7 ± 0.4%` `L64`, `83.9 ± 15.8%` `L128_last`)**; `Complex-U(1)` & `Quat-SU(2)` unlock **Mod-3 (`86.9% / 87.4%` `L64`)**. On `TinyStories` (`~115 KB` Flash, 3 seeds), replacing positive `minGRU` `g(hp) > 0` with signed `tanh(hp)` alone yields **`-0.20 PPL` (`3/3` seeds)** at both `240` (`8.11 → 7.91`) and `500` steps (`6.55 → 6.35`, longer-horizon check still far from convergence). | **No clear LM effect established at 3 seeds for rotation or negative decay (§4.1):** Full per-seed tables (`42, 108, 777`) show `ZeroAngle` vs. `ComplexU1` (`8.00` vs. `7.97` at `50%`; `7.84` vs. `7.81` at `100%`, `ZeroAngle` wins `2/3`) and `AbsTanh` vs. `PureSigned` (`7.83` vs. `7.79` at `240` steps; `6.31` vs. `6.28` at `500` steps, `1W/1L/1T`) have small differences within between-seed spread. Signed `tanh(hp)` accounts for **`62.5%`** (`PureSigned`) / **`71.4%`** (`AbsTanh`) of the `240`-step gain and **`74.1%`** / **`83.3%`** at `500` steps; no "faster-forgetting" claim is made since learned `\|a_t\|` was not logged. |
| **Track 3 — Unsupervised Group & Krohn-Rhodes Discovery + Confounder Audit** (`arXiv:2402.17002`, `2602.07599`) | **3A/§4.3 (Equal Restarts, Train-Only Selection, 5 fresh seeds `[100..104]`):** At equal **`1-Restart`**, `HyperCube-CV` beats `Dodec-SU(2)` on `A₅` `HO25%` (`82.0%` vs. `57.6%`), while `Dodec-SU(2)` leads `Table-L1000` (`2/5` vs. `1/5`). At equal **`3-Restarts`**, `HyperCube-CV` jumps to **`94.8%` HO / `47.2%` cont (`2/5`) / `60.4%` table (`3/5`)** with zero group prior, while `Dodec-SU(2)` still leads on `A₅` (**`100.0%` HO / `98.5%` cont (`4/5`) / `100.0%` table (`5/5`)**); on odd-swap `S₅`, `HyperCube-CV` wins `HO25%` (`68.1%` vs. `49.3%`, both `0/5` `L1000`). **3B/§4.2:** Autonomous KR cell gets `1.000 AUROC` (`10/10`) unsupervised token separation. | **3B long-horizon rollout & `r_rev`-only explanation both retracted (§4.2):** On `245` reset-free steps (`Dry245`), coupled `(1-r)U + r·v` collapses (`16.2%` `S₃` / `2.0%` `A₅`) vs. `Unconstrained WFA` (`75.4%` / `59.6%`). Diagnostic oracle `r_rev = 0` (`Check 4`) boosts `p02` (`A₅: 38% → 68%`) **yet still collapses on `Dry245` (`16.9%` `S₃` / `3.7%` `A₅`)**, pointing to Cayley `SO(d)` short-gap drift rather than `r_rev` leakage alone. **3C alarm falsified:** Even at `AUROC = 0.900`, traps on valid subgroups (`Z₅ = 58.5%`) cut pre-registered `TPR` to `1/5` (`20%`). |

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

**Initial Observation (Revised in `§4.1` Confounder Audit):**
- **~62.5% of the `240`-step `PureSigned` gain (`8.11 → 7.91`, `-0.20 / -0.32 PPL`) came purely from removing `minGRU`'s strictly positive value constraint (`g(hp) > 0` → signed bounded `tanh(hp) ∈ (-1,1)`)**, *not* from complex rotations or negative eigenvalues.
- While `Pip-PureSigned-T5` achieved an additional `-0.12 PPL` over `Pip-PosDecay-Tanh` (`7.91 → 7.79`) here, the **`§4.1` confounder audit** (`AbsTanh`, `SteepSig-4×`, `ZeroAngle`, `240` & `500` steps) shows that **no clear LM effect is established at 3 seeds** for either negative decay `a_t < 0` or complex `U(1)` rotation. Direct 5-seed Parity testing on the exact `100%` LM blocks (`§4.1`, `Check 2D`) confirms that `Pip-PureSigned-T5` **does** directly unlock Parity (**`99.7 ± 0.4%` `L64`**, **`83.9 ± 15.8%` `L128_last`**) where `100% PosDecay-Tanh` (`57.6%`) and `100% AbsTanh` (`57.8%`) fail — with zero complex ops, identical `115.8 KB` Flash, and zero extra SRAM.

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

## 4. Peer-Review Confounder Audit & Follow-Up Verification (`benchmark_claude_audit_controls.py`, `benchmark_audit_followup.py`)

**Scripts:** [`benchmark_claude_audit_controls.py`](./benchmark_claude_audit_controls.py) & [`benchmark_audit_followup.py`](./benchmark_audit_followup.py)

Following independent review, we audited confounders across Tracks 2 and 3 — and followed up with exact per-seed reporting, direct `100%` block Parity testing, a diagnostic-only oracle `r_rev = 0` test, equal-restart `HyperCube` vs. `Dodec-SU(2)` comparisons, and a step-by-step numerical diff of `Complex-50%` Seed 42:

### 4.1 Audit 1 — `Pip-Cardputer` Causal Controls, Per-Seed Tables, Direct `100%` Parity & `Complex-50%` Diff

Comparing `a = tanh(k)` against `a = sigmoid(-k)` confounded negative decay with gate shape/slope (`tanh'(0) = 1.0` vs. `sigmoid'(0) = 0.25` and `|tanh(0)| = 0` vs. `sigmoid(0) = 0.5`), while `Pip-ComplexU1` confounded `U(1)` rotation with its `tanh(v)` candidate. Isolating each factor at strictly equal `~115–117 KB` Flash and per-model deterministic seeds (`42, 108, 777`):

#### Per-Seed `240`-Step Table (`TinyStories`, `V = 512`, `T = 64`, `B = 16`, `~115–117 KB` Flash, `1.0×` Speed)

| Model (`~115–117 KB` Equal Flash) | Flash | Seed `42` PPL (BPB) | Seed `108` PPL (BPB) | Seed `777` PPL (BPB) | **Mean ± Std PPL (BPB)** |
|---|---:|---:|---:|---:|---:|
| `1. Pip-Baseline-T5` *(`a = sigmoid(-k)`, positive `g > 0`)* | `115.8 KB` | `8.12 (1.6917)` | `8.10 (1.6904)` | `8.12 (1.6917)` | `8.11 ± 0.01 (1.6913 ± 0.0006)` |
| `2. Pip-PosDecay-Tanh` *(`a = sigmoid(-k)`, signed `tanh(hp)`)* | `115.8 KB` | `7.85 (1.6649)` | `7.83 (1.6630)` | `8.04 (1.6843)` | `7.91 ± 0.09 (1.6707 ± 0.0096)` |
| `3. Pip-SteepSig-Tanh` *(`a = sigmoid(-4k)`, `4×` slope)* | `115.8 KB` | `7.93 (1.6730)` | `7.81 (1.6600)` | `7.96 (1.6758)` | `7.90 ± 0.06 (1.6696 ± 0.0069)` |
| `4. Pip-AbsTanh-T5` *(`a = \|tanh(k)\| ≥ 0`, non-negative)* | `115.8 KB` | `7.85 (1.6647)` | `7.81 (1.6601)` | `7.83 (1.6631)` | `7.83 ± 0.02 (1.6626 ± 0.0019)` |
| `5. Pip-PureSigned-T5` *(`a = tanh(k) ∈ (-1,1)`, `tanh(hp)`)* | `115.8 KB` | `7.81 (1.6610)` | `7.83 (1.6631)` | `7.74 (1.6536)` | `7.79 ± 0.04 (1.6592 ± 0.0041)` |
| `6. Pip-ComplexU1-50%` *(`50%` rotating `U(1)` + `50%` minGRU)* | `117.0 KB` | `8.00 (1.6796)` | `8.06 (1.6862)` | `7.86 (1.6653)` | `7.97 ± 0.08 (1.6770 ± 0.0087)` |
| `7. Pip-ZeroAngle-50%` *(EXACT same block, locked `θ = 0°`)* | `117.0 KB` | `8.02 (1.6824)` | `8.07 (1.6867)` | `7.90 (1.6700)` | `8.00 ± 0.07 (1.6797 ± 0.0071)` |
| `8. Pip-ComplexU1-100%` *(`100%` rotating `U(1)`)* | `117.5 KB` | `7.78 (1.6577)` | `7.80 (1.6594)` | `7.85 (1.6650)` | `7.81 ± 0.03 (1.6607 ± 0.0031)` |
| `9. Pip-ZeroAngle-100%` *(EXACT same block, locked `θ = 0°`)* | `117.5 KB` | `7.74 (1.6536)` | `8.01 (1.6813)` | `7.77 (1.6563)` | `7.84 ± 0.12 (1.6637 ± 0.0125)` |

#### Per-Seed Longer-Horizon `500`-Step Check *(Still Far from Convergence; Val PPL Still Falling Steeply `~8.0 → ~6.3`)*

| Model (`115.8 KB` Equal Flash, `500` Steps) | Flash | Seed `42` PPL (BPB) | Seed `108` PPL (BPB) | Seed `777` PPL (BPB) | **Mean ± Std PPL (BPB)** |
|---|---:|---:|---:|---:|---:|
| `1. Pip-Baseline-T5` *(`a = sigmoid(-k)`, positive `g > 0`)* | `115.8 KB` | `6.52 (1.5143)` | `6.52 (1.5152)` | `6.60 (1.5247)` | `6.55 ± 0.04 (1.5181 ± 0.0047)` |
| `2. Pip-PosDecay-Tanh` *(`a = sigmoid(-k)`, signed `tanh(hp)`)* | `115.8 KB` | `6.31 (1.4886)` | `6.27 (1.4830)` | `6.47 (1.5089)` | `6.35 ± 0.09 (1.4935 ± 0.0111)` |
| `3. Pip-SteepSig-Tanh` *(`a = sigmoid(-4k)`, `4×` slope)* | `115.8 KB` | `6.31 (1.4883)` | `6.25 (1.4801)` | `6.38 (1.4975)` | `6.31 ± 0.05 (1.4886 ± 0.0071)` |
| `4. Pip-AbsTanh-T5` *(`a = \|tanh(k)\| ≥ 0`, non-negative)* | `115.8 KB` | `6.25 (1.4806)` | `6.34 (1.4924)` | `6.35 (1.4937)` | `6.31 ± 0.04 (1.4889 ± 0.0059)` |
| `5. Pip-PureSigned-T5` *(`a = tanh(k) ∈ (-1,1)`, `tanh(hp)`)* | `115.8 KB` | `6.29 (1.4862)` | `6.21 (1.4748)` | `6.35 (1.4933)` | `6.28 ± 0.06 (1.4848 ± 0.0076)` |

#### Check 2D — Direct Parity (`Z₂`) Test on the EXACT `100%` Pip LM Blocks (`5` Seeds, `L = 4 → 16 → 64 / 128`, `T5` QAT)

Because Track 2A originally measured `99.2%` `L64` Parity only on the `50%` hybrid (`Pip-SignedReal-50%`), we directly tested all exact `100%` LM blocks from Audit 1 on Parity (`Z₂`) (`benchmark_audit_followup.py --only pure_parity`):

| Exact `Pip T5` Block (`L = 2`, 5 Seeds `42..46`, Train `L ≤ 16`) | **`L = 16` All** | **`L = 64` All** | **`L = 128` Last** |
|---|---:|---:|---:|
| `1. Pip-Baseline-T5` *(`sigmoid(-k)`, positive `g`)* | `71.6 ± 3.7%` | `55.6 ± 1.0%` | `55.1 ± 6.8%` |
| `2. Pip-PosDecay-Tanh` *(`100%` `sigmoid(-k)`, `tanh(hp)`)* | `80.3 ± 2.8%` | `57.6 ± 0.9%` | `41.5 ± 0.0%` |
| `3. Pip-AbsTanh-T5` *(`100%` `\|tanh(k)\| ≥ 0`, `tanh(hp)`)* | `80.3 ± 0.9%` | `57.8 ± 0.1%` | `46.6 ± 6.4%` |
| `4. Pip-SignedReal-50%` *(`50%` `tanh(k)` + `50%` `minGRU`)* | `100.0 ± 0.0%` | `99.2 ± 1.5%` | `87.0 ± 14.2%` |
| **`5. Pip-PureSigned-T5`** *(`100%` `tanh(k) ∈ (-1,1)`, `tanh(hp)`)* | **`100.0 ± 0.0%`** | **`99.7 ± 0.4%`** | **`83.9 ± 15.8%`** |

#### Check 5 — Exact Forensic Diff: Why `Complex-50%` Seed `42` Moved from `7.96` (`Exp 2B`) to `8.00` (`Audit 1`)

Running `benchmark_audit_followup.py --only diff_c50` side-by-side on Seed `42` reproduces both numbers to 4 decimal places (`7.9644` vs. `7.9964`) and pinpoints the exact cause:
- **Init param `max_diff`:** `0.00e+00` (byte-for-byte identical initial weights).
- **Step-1 loss diff:** `0.00e+00` (`6.282641` vs. `6.282641`).
- **Step-1 gradient `max_diff`:** `1.37e-06`.
- **Root cause:** `Exp 2B` (`PipComplexU1Block`, `benchmark_cardputer_1m_synthesis.py#L423-L430`) ran the `50%` `minGRU` channels (`di_m = 80`) through **log-space `fast_mingru_scan`** (`cumsum` + `logcumsumexp` + `exp`), whereas `Audit 1` (`PipComplexZeroAngleBlock`, `benchmark_claude_audit_controls.py#L174-L181`) ran those exact same channels through **linear-space `fast_real_scan`** (Blelloch parallel prefix scan). Those mathematically equivalent scans differ by `1.37e-06` in FP32 backward gradients, which flipped the first discontinuous `T5` ternary STE boundary (`torch.round(w/s)`) at **step `11`**, branching the two training trajectories to **`7.9644`** vs. **`7.9964`** at step `240`. Inside `Audit 1`, both `ComplexU1-50%` and `ZeroAngle-50%` used the exact same `fast_real_scan` block.

**Strict Attribution Summary for `Pip-Cardputer`:**
1. **Complex `U(1)` rotation on `TinyStories` LM — no clear effect established at 3 seeds:** On `50%` channels, `ComplexU1-50%` was slightly lower than `ZeroAngle-50%` on `3/3` seeds (`-0.02`, `-0.01`, `-0.04 PPL`; mean `7.97 ± 0.08` vs. `8.00 ± 0.07`). On `100%` channels, `ZeroAngle-100%` beat `ComplexU1-100%` on `2/3` seeds (`7.74` vs. `7.78`, `7.77` vs. `7.85`), while Seed `108` went the opposite way (`8.01` vs. `7.80`; mean `7.84 ± 0.12` vs. `7.81 ± 0.03`). With `n = 3` seeds and between-seed spread larger than the `0.03 PPL` mean gap, no clear effect is established.
2. **Negative real decay (`a_t < 0`) on `TinyStories` LM — no clear effect established at 3 seeds:** Comparing `Pip-PureSigned-T5` (`tanh(k)`) against non-negative `Pip-AbsTanh-T5` (`|tanh(k)| ≥ 0`), `PureSigned` won `2/3` seeds at `240` steps (`7.79 ± 0.04` vs. `7.83 ± 0.02`; paired diffs `-0.04`, `+0.02`, `-0.09 PPL`) and split `1` win / `1` loss / `1` tie at `500` steps (`6.28 ± 0.06` vs. `6.31 ± 0.04`; paired diffs `+0.04`, `-0.13`, `0.00 PPL`). On **formal Parity (`Z₂`)**, however, direct `100%`-block testing (`Check 2D`) establishes a decisive separation: `100% PureSigned-T5` hits **`99.7 ± 0.4%` (`L64`) / `83.9 ± 15.8%` (`L128_last`)**, whereas `100% AbsTanh-T5` (`57.8%`) and `100% PosDecay-Tanh` (`57.6%`) fail near chance.
3. **What the 3-seed LM data actually establishes:** Swapping `minGRU`'s strictly positive candidate `g(hp) > 0` for signed `tanh(hp)` yields **`-0.20 PPL`** (`3/3` seeds) at both `240` steps (`8.11 → 7.91`, which is **`62.5%`** of `PureSigned`'s `-0.32 PPL` gain and **`71.4%`** of `AbsTanh`'s `-0.28 PPL` gain) and `500` steps (`6.55 → 6.35`, which is **`74.1%`** of `PureSigned`'s `-0.27 PPL` gain and **`83.3%`** of `AbsTanh`'s `-0.24 PPL` gain, in a longer-horizon check still far from convergence). Swapping `sigmoid(-k)` for `sigmoid(-4k)` or `|tanh(k)|` shifts the 3-seed mean by `-0.01` to `-0.08 PPL` at `240` steps and `-0.04 PPL` at `500` steps (`6.35 → 6.31`); because we did not log learned decay magnitudes `|a_t|` (and `sigmoid(-4k)` remains centered at `0.5` at `k = 0`), we do **not** claim a "faster-forgetting" mechanism.

### 4.2 Audit 2 & Check 4 — Krohn-Rhodes `245`-Step Reset-Free Stress Test + Diagnostic Oracle `r_rev = 0` (5 Seeds)

Because Track 3B used `p_reset = 0.20`, the expected distance between resets was only `~5` steps even at `L = 256`. Stretching memory to rare resets (`p_rst = 0.02`, gap `~50`) and a **245-step reset-free dry run (`Dry245`)** overturned the Track 3B rollout ranking:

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

#### Check 4 — DIAGNOSTIC ONLY: Training KR with True Labels Clamped (`r = 0` on Reversible Tokens, 5 Seeds)

To test our initial hypothesis that `r_rev ≈ 0.08–0.11` additive leakage during training caused the `Dry245` collapse, we trained the same Cayley `SO(d)` cell with **true reversible/reset token labels clamped during training** (`benchmark_audit_followup.py --only kr_oracle`, diagnostic only — NOT an unsupervised method):

| Model (`5` Seeds, Trained `L ≤ 16`, `p_rst = 0.20`, Eval `L = 256`) | `p20` (gap `~5`) | `p02` (gap `~50`) | **`Dry245` All** | **`Dry245` Last** |
|---|---:|---:|---:|---:|
| **`S₃` (`6` states) + `4` Resets (`d = 6`)** | | | | |
| `1. Unconstrained Matrix WFA` *(Unsupervised Ref)* | `94.0%` | `66.2 ± 9.1%` | **`75.4 ± 5.4%`** | **`22.4%`** |
| `2. Unsupervised KR` *(Learned `r`, Ref)* | `99.2%` | `55.0 ± 2.6%` | `27.1 ± 1.0%` | `16.2%` |
| `3. [DIAGNOSTIC] Oracle r_rev=0` *(`r_rst` learned)* | `99.4%` | **`71.3 ± 3.2%`** | `37.3 ± 2.1%` | `15.4%` *(chance)* |
| `4. [DIAGNOSTIC] Oracle r_rev=0 & r_rst=1` *(Exact)* | `99.3%` | `69.6 ± 2.9%` | `36.7 ± 2.7%` | `16.9%` *(chance)* |
| **`A₅` (`60` states) + `4` Resets (`d = 8`)** | | | | |
| `1. Unconstrained Matrix WFA` *(Unsupervised Ref)* | `87.7%` | `47.0 ± 23.1%` | **`59.6 ± 31.5%`** | **`45.8%`** |
| `2. Unsupervised KR` *(Learned `r`, Ref)* | `92.3%` | `38.0 ± 11.0%` | `12.1 ± 3.1%` | `2.0%` |
| `3. [DIAGNOSTIC] Oracle r_rev=0` *(`r_rst` learned)* | `95.2%` | `59.4 ± 18.0%` | `24.7 ± 8.7%` | `2.7%` *(chance)* |
| `4. [DIAGNOSTIC] Oracle r_rev=0 & r_rst=1` *(Exact)* | `98.8%` | **`68.0 ± 6.6%`** | `29.3 ± 4.0%` | `3.7%` *(chance)* |

**Retraction of Both Track 3B Long-Horizon Rollout AND Our Premature `r_rev`-Leakage-Only Explanation:** Unsupervised token separation (`1.000 AUROC`) holds, **but** when memory is stretched to `245` reset-free steps, coupled `(1 - r)U + r·v` collapses to chance (`16.2%` `S₃` / `2.0%` `A₅`). Crucially, **Check 4 falsifies blaming `r_rev` leakage alone**: clamping `r_rev = 0` (and even exact `r_rev = 0, r_rst = 1`) during training substantially improves medium-range `p02` (`S₃: 55.0% → 71.3%`; `A₅: 38.0% → 68.0%`, beating WFA's `47.0%`), **yet `Dry245` STILL collapses to near-chance on the final step (`16.9%` `S₃` / `3.7%` `A₅`), far behind unsupervised `Unconstrained WFA` (`75.4%` / `59.6%`, `last = 45.8%`)**. Thus the Cayley `SO(d)` parameterization itself (residual continuous rotation drift under short-gap `L ≤ 16` training, plus its `det = +1` / unit-sphere restriction) is a deeper bottleneck on `Dry245` than `r_rev` leakage alone.

### 4.3 Audit 3 & Check 3 — Equal Restart Budgets & Train-Only Selection (`HyperCube` vs. `Dodec-SU(2)`, 5 Fresh Seeds `[100..104]`)

In Track 3A above, selecting `d = 3, reg = 0.5` via a sweep on Seed 42's held-out set leaked minimal irrep dimension and regularization strength. Our first clean rerun (`benchmark_claude_audit_controls.py --only hypercube_cv`) fixed test-set leakage, **but** still gave `Dodec-SU(2)` `3` train-only restarts while giving `HyperCube-Fixed` and `HyperCube-CV` only `1` restart — and used the ambiguous label `Snap-L1000`.

In **`benchmark_audit_followup.py --only hc_equal`**, we evaluate **strictly equal final-fit restart budgets (`1-Restart` AND `3-Restarts`, train-only loss selection, ZERO test peeking)** for ALL three models (`HyperCube-Fixed`, `HyperCube-CV`, and `Dodec-SU(2)`) on the exact same 5 fresh unseen seeds `[100..104]`:
- **Train-only selection:** For `HyperCube-CV`, `(d ∈ {3,4,5,6}, reg ∈ {0.1,0.5})` is selected strictly on an internal 80/20 split inside the 75% training pairs *(note: this internal 8-config search uses extra tuning compute on top of the final `1`- or `3`-restart fits, while `HyperCube-Fixed` and `Dodec-SU(2)` run only the `1` or `3` final fits)*. Across restarts, `HyperCube` selects the lowest training objective `CE(g_tr, s_tr) + 0.1 * reg_loss()`, and `Dodec-SU(2)` selects the lowest training `CE(g_tr, s_tr)`.
- **Explicit definition of `Table-L1000` (formerly labeled `Snap-L1000`):** Computed by [`discrete_table_rollout_acc`](./benchmark_claude_audit_controls.py#L394-L402). It evaluates each model's full `n_gen × n_state` greedy 1-step state lookup table `nxt[g, s] = argmax(model.step_logits(g, s))` across all `(g, s)` pairs (both observed training and held-out pairs), then iterates `st = nxt[x_t, st]` for `1,000` steps — snapping to the single argmax discrete state ID at every step. It does **NOT** snap `Dodec-SU(2)` quaternions onto the `2I` 600-cell lattice (and does **NOT** project `HyperCube` matrices onto `O(d)`).

| Model (`25%` Unseen Pairs, 5 Fresh Seeds `[100..104]`, Train-Only Selection) | **Held-Out `25%`** | **`Cont-L1000`** | **`Table-L1000`** |
|---|---:|---:|---:|
| **`A₅` (`60` states × `12` gens, `180` pairs held out)** | | | |
| *(Internal `HyperCube-CV` picks: `d=3,r=0.1` (`3/5`), `d=4,r=0.1` (`1/5`), `d=3,r=0.5` (`1/5`))* | | | |
| `0. GenericDiscrete-FSA` *(No structure, ref)* | `1.7 ± 0.5%` | `1.6%` (`0/5`) | `1.6%` (`0/5`) |
| `1. HyperCube-Fixed (d=6, reg=0.5)` **`[1-Restart]`** | `72.0 ± 11.8%` | `1.7%` (`0/5`) | `1.6%` (`0/5`) |
| `2. HyperCube-Fixed (d=6, reg=0.5)` **`[3-Restarts]`** | `73.2 ± 7.8%` | `2.0%` (`0/5`) | `0.9%` (`0/5`) |
| `3. HyperCube-CV (Train-Val ONLY)` **`[1-Restart]`** | **`82.0 ± 12.7%`** | `21.3%` (`1/5`) | `20.7%` (`1/5`) |
| `4. HyperCube-CV (Train-Val ONLY)` **`[3-Restarts]`** | **`94.8 ± 8.6%`** | **`47.2%` (`2/5`)** | **`60.4%` (`3/5`)** |
| `5. Dodec-SU(2) (Hardcoded SO(3))` **`[1-Restart]`** | `57.6 ± 34.7%` | `40.8%` (`2/5`) | `41.0%` (`2/5`) |
| **`6. Dodec-SU(2) (Hardcoded SO(3))` `[3-Restarts]`** | **`100.0 ± 0.0%`** | **`98.5%` (`4/5`)** | **`100.0%` (`5/5`)** |
| **`S₅` (`120` states × `8` gens, `240` pairs held out — Odd Swaps)** | | | |
| *(Internal `HyperCube-CV` picks: `d=5,r=0.1` (`2/5`), `d=3,r=0.1` (`2/5`), `d=6,r=0.1` (`1/5`))* | | | |
| `0. GenericDiscrete-FSA` *(No structure, ref)* | `0.6 ± 0.2%` | `0.8%` (`0/5`) | `0.8%` (`0/5`) |
| `1. HyperCube-Fixed (d=6, reg=0.5)` **`[1-Restart]`** | `63.5 ± 4.4%` | `0.8%` (`0/5`) | `1.3%` (`0/5`) |
| `2. HyperCube-Fixed (d=6, reg=0.5)` **`[3-Restarts]`** | `63.8 ± 3.6%` | `0.4%` (`0/5`) | `0.9%` (`0/5`) |
| `3. HyperCube-CV (Train-Val ONLY)` **`[1-Restart]`** | `65.9 ± 7.5%` | `0.7%` (`0/5`) | `0.6%` (`0/5`) |
| **`4. HyperCube-CV (Train-Val ONLY)` `[3-Restarts]`** | **`68.1 ± 9.0%`** | `0.6%` (`0/5`) | `0.7%` (`0/5`) |
| `5. Dodec-SU(2) (Hardcoded SO(3))` **`[1-Restart]`** | `31.2 ± 14.1%` | `1.0%` (`0/5`) | `1.1%` (`0/5`) |
| `6. Dodec-SU(2) (Hardcoded SO(3))` **`[3-Restarts]`** | `49.3 ± 10.2%` | `0.7%` (`0/5`) | `0.6%` (`0/5`) |

**Revised Verdict on Group Discovery (`HyperCube` vs. `Dodec-SU(2)`):** Giving `HyperCube-CV` the same `3`-restart train-only budget as `Dodec-SU(2)` substantially changes our earlier `Audit 3` conclusion:
- **At equal `1-Restart` on `A₅`:** `HyperCube-CV` beats `Dodec-SU(2)` on Held-Out `25%` (`82.0%` vs. `57.6%`), while `Dodec-SU(2)` leads on `L=1000` (`2/5` vs. `1/5`).
- **At equal `3-Restarts` on `A₅`:** `HyperCube-CV` jumps from `82.0%` (`1/5`) to **`94.8 ± 8.6%` Held-Out, `47.2%` (`2/5`) `Cont-L1000`, and `60.4%` (`3/5`) `Table-L1000`** with ZERO group prior and ZERO test-set peeking — proving structure-agnostic `HyperCube-CV` *can* solve `L=1,000` on `A₅` without test leakage when given equal restarts. Prior-known `Dodec-SU(2)` still retains a clear reliability margin on `A₅` (`100.0%` HO, `98.5%` (`4/5`) `Cont-L1000`, `100.0%` (`5/5`) `Table-L1000`).
- **On odd-swap `S₅`:** `HyperCube-CV` outperforms `Dodec-SU(2)` by **`+34.7%`** at `1-Restart` (`65.9%` vs. `31.2%`) and **`+18.8%`** at `3-Restarts` (`68.1%` vs. `49.3%`), while neither model solves `S₅` `L=1,000` (`0/5`).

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

# Peer-Review Confounder Audit: Zero-Angle, AbsTanh, SteepSig-4x, Longer-Horizon 500-Step Check, 245-Step KR Stretch & Zero-Leakage HyperCube CV
python3 benchmark_claude_audit_controls.py --only pip_controls --subset all --seed-list 42,108,777 --steps 240
python3 benchmark_claude_audit_controls.py --only pip_controls --subset long --seed-list 42,108,777 --steps 500
python3 benchmark_claude_audit_controls.py --only kr_stretch
python3 benchmark_claude_audit_controls.py --only hypercube_cv

# 5-Point Peer-Review Follow-Up: Complex-50% Scan Diff, Direct 100% PureSigned Parity, Diagnostic Oracle r_rev=0 KR & Equal-Restart HyperCube vs Dodec
python3 benchmark_audit_followup.py --only diff_c50
python3 benchmark_audit_followup.py --only pure_parity
python3 benchmark_audit_followup.py --only kr_oracle
python3 benchmark_audit_followup.py --only hc_equal --group all
```
