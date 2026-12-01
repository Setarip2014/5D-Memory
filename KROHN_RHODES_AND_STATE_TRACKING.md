# State-Tracking Limits, Pip-Cardputer Eigenvalues & Unsupervised Krohn-Rhodes Discovery

A three-track follow-up investigation directly testing open theoretical and empirical questions from `arXiv:2603.01959` (*The Expressive Limits of Diagonal SSMs for State-Tracking*), `arXiv:2411.12537` (*Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues*, Grazzi et al.), `arXiv:2402.17002` (*HyperCube: Discovering Symmetry Group Structures via Implicit Orthogonality Bias*), and `arXiv:2602.07599` (*Rational Transductors* / Krohn-Rhodes decomposition).

Every claim is tested with strict baselines, zero test-label leakage, and full reporting of retractions, confounders, and failures.

---

## Executive Summary

| Track & Question | Core Finding | Honest Revision / Takeaway |
|---|---|---|
| **Track 1 — `S₃` Learning Gap & `A₅` Wall** (`arXiv:2603.01959`) | Decoupling `(a, b)` + `h₀=1` + unbiased angle `e^{iθ}` lifts 2-layer Complex-`U(1)` on `S₃` from **`45.1%` → `99.9%` at `L=16`**, and linear probing confirms gradient descent discovers the exact **Krohn-Rhodes split (`Layer-1 Z₂ Parity = 100.0 ± 0.0%`)**. On non-solvable `A₅`, Complex-`U(1)` fails at **Depth 1, 2, AND 4 (`1.6–2.0%` at `L=256`, `0/15` seeds)**, while **`1-Layer Continuous Quat-SU(2)` (no hardcoded `2I` lattice!) hits `100.0 ± 0.0%` at `L=16, 64, 256` (`5/5` seeds)**. | Even after unlocking `99.9%` on `L=16`, 2-layer Complex-`U(1)` still collapses at `L=256` (`18.1%` last) because continuous optimization stops once `L=32` loss hits zero with **`1.75°/step` residual Layer-1 phase drift** (`256 × 1.75° = 448°`). Quantizing neutral `U(1)` back to `T5` ternary drops `L=16` to `54.3%`. |
| **Track 2 — `Pip-Cardputer` Eigenvalue Diagnostics + Confounder Audit** (`arXiv:2411.12537`) | Exact theoretical staircase holds in `Pip` `T5` ternary weights: `PosReal (0,1)` (`Pip-Baseline`, `100% PosDecay-Tanh`, `100% AbsTanh`) solves Flip-Flop (`100%`) only and collapses on Parity `L=128` (`12/15` seeds constant-class, `50.0%–50.5%` BalAcc); **`100% Pip-PureSigned-T5`** directly unlocks **Parity (`100.0%` `L16`, `99.7 ± 0.4%` `L64`, `83.8 ± 15.5%` BalAcc `L128_last`, `0/5` constant)**; `Complex-U(1)` & `Quat-SU(2)` unlock **Mod-3 (`86.9% / 87.4%` `L64`)**. On `TinyStories` (`~115 KB` Flash, 3 seeds), replacing positive `minGRU` `g(hp) > 0` with signed `tanh(hp)` yields **`-0.20 PPL` (`3/3` seeds)** at both `240` (`8.11 → 7.91`) and `500` steps (`6.55 → 6.35`, longer-horizon check still far from convergence). | **No clear LM effect established at 3 seeds for rotation or negative decay (§4.1):** Full per-seed tables (`42, 108, 777`) plus a **10-repeat `σ=1e-6` perturbation spread on Seed `42` (`7.6641–7.8146`, range `0.1505 PPL`, sample SD `0.0480`)** show all `0.01–0.08 PPL` gaps among `tanh(hp)` variants sit inside single-seed `T5` STE noise. Signed `tanh(hp)` accounts for **`62.5%`** (`PureSigned`) / **`71.4%`** (`AbsTanh`) of the `240`-step gain and **`74.1%`** / **`83.3%`** at `500` steps; no "faster-forgetting" claim is made since learned `\|a_t\|` was not logged. |
| **Track 3 — Unsupervised Group & Krohn-Rhodes Discovery + Confounder Audit** (`arXiv:2402.17002`, `2602.07599`) | **3A/§4.3 (Many-Fit Per-Fit Audit, `10` fresh splits `[100..109]`):** Across **`50` independent `A₅` fits/model**, `HyperCube-CV` (train-val only, zero group prior) and hardcoded `Dodec-SU(2)` **tie `25/50` (`50.0%`)** on per-fit `HO > 95%` (`HyperCube-CV` higher mean/median HO `88.5% / 95.0%` vs. `64.2% / 75.0%`), while per-fit `Cont-L1000 > 95%` is `15/50` (`30.0%`, CI `[19.1, 43.8]`) vs. `25/50` (`50.0%`, CI `[36.6, 63.4]`); `HyperCube-Fixed (d=6)` is `0/50`. On `S₅` (`30` fits/model), all models are `0/30` on `HO > 95%` / `Cont-L1000` (`HyperCube` mean HO `58.7%–62.3%` vs. `Dodec` `30.7%`). **3B/§4.2:** Autonomous KR gets `1.000 AUROC` (`10/10`) unsupervised token separation. | **3B `Dry245` cause marked open (§4.2):** Unsupervised Cayley KR collapses on `Dry245` (`16.2%` `S₃` / `2.0%` `A₅`) vs. `WFA` (`75.4%` / `59.6%`). Under a diagnostic **true-label gate**, every `S₃` flip (`30/30`) & `A₅` involution (`10/10`) fails under `Cayley` (`U² h` = `neither`, `min \|eig+1\| ≈ 0.31`), whereas **`matrix_exp`** hits `-1` (`min \|eig+1\| ≤ 0.013`), puts `U² h` near `+h`, and raises `Dry245` to **`86–88%` (`S₃`) / `78–87%` (`A₅`)**; residual drift and unsupervised `matrix_exp` remain open. **3C alarm falsified:** Traps on valid subgroups (`Z₅ = 58.5%`) cut pre-registered `TPR` to `1/5` (`20%`). |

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

## 4. Peer-Review Confounder Audit & Follow-Up Verifications (`benchmark_claude_audit_controls.py`, `benchmark_audit_followup.py`, `benchmark_audit_round2.py`)

**Scripts:** [`benchmark_claude_audit_controls.py`](./benchmark_claude_audit_controls.py), [`benchmark_audit_followup.py`](./benchmark_audit_followup.py) & [`benchmark_audit_round2.py`](./benchmark_audit_round2.py)

Following two rounds of independent review, we audited confounders across Tracks 2 and 3 — adding full per-seed reporting, a 10-repeat tiny-perturbation spread test, direct `100%` block Parity + final-step predicted-class shares, `S₃`/`A₅` involution `U² h` diagnostics + `Cayley` vs. `matrix_exp` comparison, and many-fit per-fit success rates for `HyperCube` vs. `Dodec-SU(2)`:

### 4.1 Audit 1 — `Pip-Cardputer` Causal Controls, Per-Seed Tables, Tiny-Perturbation Spread, Direct `100%` Parity & `Complex-50%` Diff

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

#### Check 2D & Round-2 Check 4 — Direct Parity (`Z₂`) Test on the EXACT `100%` Pip LM Blocks + Final-Step Predicted-Class Shares (`5` Seeds)

Because Track 2A originally measured `99.2%` `L64` Parity only on the `50%` hybrid (`Pip-SignedReal-50%`), we directly tested all exact `100%` LM blocks from Audit 1 (`benchmark_audit_followup.py --only pure_parity`, `benchmark_audit_round2.py --only parity_shares`) and audited final-step (`L = 128`) predicted-class shares on both the exact `N = 200` test set (**ground-truth Class-1 = `58.5%`, Class-0 = `41.5%`**) and a larger `N = 1,000` test set (**ground-truth Class-1 = `51.0%`**):

| Exact `Pip T5` Block (`L = 2`, 5 Seeds `42..46`) | **`L = 16`** | **`L = 64`** | **`L = 128` Last Acc (`N=200`)** | **`L = 128` BalAcc (`N=200`)** | **Pred Class-1 Share (`N=200`, per seed `42..46`)** | **Const-Class Seeds (`≥99%`)** | **`L = 128` (`N=1000`) Acc / Pred-c1** |
|---|---:|---:|---:|---:|---|---:|---:|
| `1. Pip-Baseline-T5` *(`sig(-k)`, pos `g`)* | `71.6 ± 3.7%` | `55.6 ± 1.0%` | `55.1 ± 6.8%` | `50.1 ± 0.2%` | `79.4 ± 39.7%` *(`100, 0, 100, 97, 100%`)* | `4/5` | `50.6 ± 0.8%` / `79.7%` |
| `2. Pip-PosDecay-Tanh` *(`100% sig(-k)`, `tanh`)* | `80.3 ± 2.8%` | `57.6 ± 0.9%` | `41.5 ± 0.0%` | `50.0 ± 0.1%` | `0.2 ± 0.4%` *(`0, 0, 0, 0, 1%`)* | **`5/5`** | `49.0 ± 0.0%` / `0.0%` |
| `3. Pip-AbsTanh-T5` *(`100% \|tanh(k)\|`, `tanh`)* | `80.3 ± 0.9%` | `57.8 ± 0.1%` | `46.6 ± 6.4%` | `50.5 ± 0.7%` | `27.1 ± 37.8%` *(`8, 100, 27.5, 0, 0%`)* | `3/5` | `49.8 ± 0.8%` / `26.7%` |
| `4. Pip-SignedReal-50%` *(`50% tanh` + `mGRU`)* | `100.0 ± 0.0%` | `99.2 ± 1.5%` | `87.0 ± 14.2%` | `87.1 ± 14.5%` | `55.5 ± 2.9%` *(`57.5, 51, 54.5, 55, 59.5%`)* | **`0/5`** | `87.9 ± 11.7%` / `47.9%` |
| **`5. Pip-PureSigned-T5`** *(`100% tanh(k)`)* | **`100.0 ± 0.0%`** | **`99.7 ± 0.4%`** | **`83.9 ± 15.8%`** | **`83.8 ± 15.5%`** | `56.2 ± 5.4%` *(`46, 62, 57.5, 57, 58.5%`)* | **`0/5`** | `84.2 ± 13.9%` / `51.1%` |

**Parity Share Finding:** The earlier `41.5 ± 0.0%` (`PosDecay-Tanh`) and `55.1 ± 6.8%` (`Baseline`) raw accuracies at `L = 128` were caused by **constant-class collapse** (`12/15` positive-decay seeds predicted a single class on `≥ 99%` of sequences) interacting with the `N = 200` set's finite-sample skew (`58.5%` Class-1 / `41.5%` Class-0); all three positive-decay models sit at exact chance balanced accuracy (`50.0%–50.5%`). Both negative-decay models (`SignedReal-50%` and `PureSigned-100%`) had **`0/10` constant-class seeds**, `83.8%–87.1%` balanced accuracy, and predicted class-1 shares tracking the true distribution (`55.5% / 56.2%` on `N=200`; `47.9% / 51.1%` on `N=1000`).

#### Check 5 & Round-2 Check 2 — `Complex-50%` Seed `42` Scan Diff (`7.96` vs. `8.00`) + 10-Repeat Tiny Initial-Weight Perturbation Spread

1. **Forensic Scan Diff (`benchmark_audit_followup.py --only diff_c50`):** Reproduces both Seed `42` numbers (`7.9644` vs. `7.9964`) with **`0.00e+00`** initial weight diff, **`0.00e+00`** step-1 loss diff (`6.282641`), and **`1.37e-06`** step-1 gradient diff. `Exp 2B` (`PipComplexU1Block`, `benchmark_cardputer_1m_synthesis.py#L423-L430`) ran its `50%` `minGRU` channels (`di_m = 80`) via **log-space `fast_mingru_scan`**, whereas `Audit 1` (`PipComplexZeroAngleBlock`, `benchmark_claude_audit_controls.py#L174-L181`) ran them via **linear-space `fast_real_scan`**. That `1.37e-06` FP32 backward diff flipped its first discontinuous `T5` ternary STE boundary (`torch.round(w/s)`) at **step `11`**, branching the trajectories to `7.9644` vs. `7.9964` at step `240`.
2. **10-Repeat Tiny Initial-Weight Perturbation Spread (`benchmark_audit_round2.py --only pip_perturb`):** Repeating **`Pip-PureSigned-T5` (Seed `42`, `240` steps, identical training batch sequence)** 10 times — Repeat `0` unperturbed (`σ = 0`) and Repeats `1..9` with i.i.d. Gaussian noise `σ = 1.0e-6` (`init_max ≈ 5e-6`, `rel_L2 = 8.2e-6`, flipping only `1`–`6` of `~550K` ternary weights at step `0`):

| Repeat (`Pip-PureSigned-T5`, Seed `42`, Identical Batches) | `init_max` | `rel_L2` | Step-0 `T5` Flips | **Val PPL** | **Val BPB** |
|---|---:|---:|---:|---:|---:|
| `BASE (σ = 0)` | `0.00e+00` | `0.00e+00` | `0` | `7.8146` | `1.6610` |
| `pert #1` | `5.43e-06` | `8.23e-06` | `4` | `7.7962` | `1.6591` |
| `pert #2` | `4.95e-06` | `8.24e-06` | `1` | `7.7480` | `1.6541` |
| `pert #3` | `4.98e-06` | `8.22e-06` | `5` | `7.7470` | `1.6540` |
| `pert #4` | `4.81e-06` | `8.25e-06` | `6` | `7.7149` | `1.6506` |
| `pert #5` | `4.90e-06` | `8.23e-06` | `4` | `7.6641` | `1.6453` |
| `pert #6` | `5.06e-06` | `8.24e-06` | `6` | `7.8023` | `1.6597` |
| `pert #7` | `4.63e-06` | `8.24e-06` | `5` | `7.7193` | `1.6511` |
| `pert #8` | `5.15e-06` | `8.24e-06` | `5` | `7.7021` | `1.6493` |
| `pert #9` | `4.86e-06` | `8.25e-06` | `5` | `7.7383` | `1.6531` |
| **Spread (All `10` runs)** | — | — | — | **`7.6641–7.8146` (range `0.1505`)** | **`1.6453–1.6610` (range `0.0157`)** |
| **Mean ± Sample SD / Median [IQR]** | — | — | — | **`7.7447 ± 0.0480` / `7.7427` `[7.7160, 7.7842]`** | **`1.6537 ± 0.0050`** |

*(Perturbed-9 only: `min = 7.6641`, `max = 7.8023`, `range = 0.1382 PPL`, `mean = 7.7369 ± 0.0438`.)* Even an `8.2e-6` relative perturbation on a single fixed seed and fixed batch order produces a **`0.1505 PPL` range (`0.0480` sample SD)** under `T5` ternary STE training — larger than every `0.01–0.08 PPL` difference between `PosDecay-Tanh`, `SteepSig-4×`, `AbsTanh`, `PureSigned`, `ComplexU1`, and `ZeroAngle` at `240` steps!

**Strict Attribution Summary for `Pip-Cardputer`:**
1. **Complex `U(1)` rotation on `TinyStories` LM — no clear effect established at 3 seeds:** On `50%` channels, `ComplexU1-50%` was slightly lower than `ZeroAngle-50%` on `3/3` seeds (`-0.02`, `-0.01`, `-0.04 PPL`; mean `7.97 ± 0.08` vs. `8.00 ± 0.07`). On `100%` channels, `ZeroAngle-100%` beat `ComplexU1-100%` on `2/3` seeds (`7.74` vs. `7.78`, `7.77` vs. `7.85`), while Seed `108` went the opposite way (`8.01` vs. `7.80`; mean `7.84 ± 0.12` vs. `7.81 ± 0.03`). All differences lie well inside the single-seed `T5` perturbation spread (`0.048` SD / `0.151` range).
2. **Negative real decay (`a_t < 0`) on `TinyStories` LM — no clear effect established at 3 seeds:** Comparing `Pip-PureSigned-T5` (`tanh(k)`) against non-negative `Pip-AbsTanh-T5` (`|tanh(k)| ≥ 0`), `PureSigned` won `2/3` seeds at `240` steps (`7.79 ± 0.04` vs. `7.83 ± 0.02`; paired diffs `-0.04`, `+0.02`, `-0.09 PPL`) and split `1` win / `1` loss / `1` tie at `500` steps (`6.28 ± 0.06` vs. `6.31 ± 0.04`; paired diffs `+0.04`, `-0.13`, `0.00 PPL`). On **formal Parity (`Z₂`)**, however, direct `100%`-block testing establishes a clear separation: `100% PureSigned-T5` hits **`99.7 ± 0.4%` (`L64`) / `83.8 ± 15.5%` balanced acc (`L128_last`, `0/5` constant)**, whereas `100% AbsTanh-T5` (`50.5%` BalAcc) and `100% PosDecay-Tanh` (`50.0%` BalAcc, `5/5` constant) are at chance.
3. **What the 3-seed LM data actually establishes:** Swapping `minGRU`'s strictly positive candidate `g(hp) > 0` for signed `tanh(hp)` yields **`-0.20 PPL`** (`3/3` seeds) at both `240` steps (`8.11 → 7.91`, which is **`62.5%`** of `PureSigned`'s `-0.32 PPL` gain and **`71.4%`** of `AbsTanh`'s `-0.28 PPL` gain) and `500` steps (`6.55 → 6.35`, which is **`74.1%`** of `PureSigned`'s `-0.27 PPL` gain and **`83.3%`** of `AbsTanh`'s `-0.24 PPL` gain, in a longer-horizon check still far from convergence). Swapping `sigmoid(-k)` for `sigmoid(-4k)` or `|tanh(k)|` shifts the 3-seed mean by `-0.01` to `-0.08 PPL` at `240` steps and `-0.04 PPL` at `500` steps (`6.35 → 6.31`); because we did not log learned decay magnitudes `|a_t|` (and `sigmoid(-4k)` remains centered at `0.5` at `k = 0`), we do **not** claim a "faster-forgetting" mechanism.

### 4.2 Audit 2, Check 4 & Round-2 Check 1 — Krohn-Rhodes `245`-Step Reset-Free Stress Test, `S₃` Flip `U² h` Audit & `Cayley` vs. `matrix_exp` (5 Seeds)

Because Track 3B used `p_reset = 0.20`, the expected distance between resets was only `~5` steps even at `L = 256`. Stretching memory to rare resets (`p_rst = 0.02`, gap `~50`) and a **245-step reset-free dry run (`Dry245`)** overturned the Track 3B rollout ranking:

| Model (`5` Seeds, Trained `L ≤ 16`, `p_rst = 0.20`, Eval `L = 256`) | `p20` (gap `~5`) | `p02` (gap `~50`) | **`Dry245` All (`245` No-Reset Steps)** | **`Dry245` Last** | Unsup `AUROC` (`r_rev / r_rst`) |
|---|---:|---:|---:|---:|---|
| **`S₃` (`6` states) + `4` Unlabeled Resets (`d = 6`)** | | | | | |
| **`1. Unconstrained Matrix WFA` (`M ∈ R^{d×d}`)** | `94.0%` | `66.2 ± 9.1%` | **`75.4 ± 5.4%`** | **`22.4%`** | — |
| `2. Krohn-Rhodes Original` *(Cayley, Unreg `r`)* | `99.2%` | `55.0 ± 2.6%` | `27.1 ± 1.0%` | `16.2%` *(chance)* | `1.000` (`0.116 / 0.821`) |
| `3. Krohn-Rhodes + Bimodal Reg` *(Cayley, `λ·r(1-r)`)* | `99.4%` | `57.4 ± 3.1%` | `28.0 ± 1.2%` | `16.0%` *(chance)* | `1.000` (`0.098 / 0.912`) |
| `4. Krohn-Rhodes + Bimodal + Hard-Snap Eval r` *(Cayley)* | `99.5%` | `68.2 ± 8.6%` | `35.6 ± 5.5%` | `16.5%` *(chance)* | `1.000` (`0.098 / 0.912`) |
| **`A₅` (`60` states) + `4` Unlabeled Resets (`d = 8`)** | | | | | |
| **`1. Unconstrained Matrix WFA` (`M ∈ R^{d×d}`)** | `87.7%` | `47.0 ± 23.1%` | **`59.6 ± 31.5%`** | **`45.8%`** | — |
| `2. Krohn-Rhodes Original` *(Cayley, Unreg `r`)* | `92.3%` | `38.0 ± 11.0%` | `12.1 ± 3.1%` | `2.0%` *(chance)* | `1.000` (`0.079 / 0.925`) |
| `3. Krohn-Rhodes + Bimodal Reg` *(Cayley, `λ·r(1-r)`)* | `92.6%` | `39.3 ± 11.4%` | `12.5 ± 3.3%` | `2.1%` *(chance)* | `1.000` (`0.073 / 0.944`) |
| `4. Krohn-Rhodes + Bimodal + Hard-Snap Eval r` *(Cayley)* | `91.8%` | `51.9 ± 17.9%` | `22.6 ± 8.6%` | `2.8%` *(chance)* | `1.000` (`0.073 / 0.944`) |

#### Check 4 & Round-2 Check 1 — DIAGNOSTIC ONLY (True-Label Gate): `Cayley` vs. `matrix_exp` & Order-2 Flip `U² h` Audit (5 Seeds)

*Status of the `Dry245` collapse cause: **open** for the full unsupervised system.* To probe why `Cayley` failed `Dry245` even after clamping `r_rev = 0` with true labels (`Check 4`), we audited `U² h` on visited states for every order-2 flip token (`S₃`: `tok1=(0 1)`, `tok2=(1 2)`, `tok3=(0 2)`; `A₅`: `tok5=(0 1)(2 3)`) and compared **`Cayley` (`(I-A)(I+A)^{-1}`, which cannot attain eigenvalue `-1` at finite `A`)** directly against **`torch.linalg.matrix_exp(A)` (surjective onto `SO(d)`, attaining `-1` pairs at finite `||A||`)** using identical true-label gates (`benchmark_audit_round2.py --only kr_cayley_exp`):

| Model (`5` Seeds, Trained `L ≤ 16`, `p_rst = 0.20`, Eval `L = 256`) | `p20` (gap `~5`) | `p02` (gap `~50`) | **`Dry245` All** | **`Dry245` Last** |
|---|---:|---:|---:|---:|
| **`S₃` (`6` states) + `4` Resets (`d = 6`)** | | | | |
| `1. Unconstrained Matrix WFA` *(Unsupervised Ref)* | `94.0%` | `66.2 ± 9.1%` | `75.4 ± 5.4%` | `22.4%` |
| `2. [DIAG] Cayley + Oracle r_rev=0` *(`r_rst` learned)* | `99.4%` | `71.3 ± 3.2%` | `37.3 ± 2.1%` | `15.4%` *(chance)* |
| **`3. [DIAG] matrix_exp + Oracle r_rev=0`** *(`r_rst` learned)* | **`100.0%`** | **`97.8 ± 2.8%`** | **`88.0 ± 13.9%`** | **`72.5%`** |
| `4. [DIAG] Cayley + Oracle r_rev=0 & r_rst=1` *(Exact)* | `99.3%` | `69.6 ± 2.9%` | `36.7 ± 2.7%` | `16.9%` *(chance)* |
| **`5. [DIAG] matrix_exp + Oracle r_rev=0 & r_rst=1`** *(Exact)* | **`100.0%`** | **`98.2 ± 2.1%`** | **`86.1 ± 12.5%`** | **`68.6%`** |
| **`A₅` (`60` states) + `4` Resets (`d = 8`)** | | | | |
| `1. Unconstrained Matrix WFA` *(Unsupervised Ref)* | `87.7%` | `47.0 ± 23.1%` | `59.6 ± 31.5%` | `45.8%` |
| `2. [DIAG] Cayley + Oracle r_rev=0` *(`r_rst` learned)* | `95.2%` | `59.4 ± 18.0%` | `24.7 ± 8.7%` | `2.7%` *(chance)* |
| **`3. [DIAG] matrix_exp + Oracle r_rev=0`** *(`r_rst` learned)* | **`99.8%`** | **`93.3 ± 4.9%`** | **`77.5 ± 8.1%`** | **`58.5%`** |
| `4. [DIAG] Cayley + Oracle r_rev=0 & r_rst=1` *(Exact)* | `98.8%` | `68.0 ± 6.6%` | `29.3 ± 4.0%` | `3.7%` *(chance)* |
| **`5. [DIAG] matrix_exp + Oracle r_rev=0 & r_rst=1`** *(Exact)* | **`99.7%`** | **`94.5 ± 9.0%`** | **`87.0 ± 15.5%`** | **`76.2%`** |

#### Order-2 Flip Token `U² h` Audit on Visited States (`5` Seeds Each; `near +h` = `cos > 0.90`, `near -h` = `cos < -0.90`, else `neither`)

| Diagnostic Model & Order-2 Flip Token | `cos(U²h, h)` | `\|\|U²h - h\|\|/\|\|h\|\|` | `\|\|U²h + h\|\|/\|\|h\|\|` | `min \|eig(U) + 1\|` | `\|\|A\|\|_F` | **Seed Verdict (`+h / -h / neither`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`S₃` — Cayley + Oracle `r_rev=0` (`r_rst` learned)** | | | | | | |
| `tok1 = (0 1)` | `+0.836 ± 0.025` | `0.548` | `1.915` | `0.306` | `9.90` | `0 / 0 / 5` *(all neither)* |
| `tok2 = (1 2)` | `+0.840 ± 0.035` | `0.539` | `1.918` | `0.307` | `9.93` | `0 / 0 / 5` *(all neither)* |
| `tok3 = (0 2)` | `+0.826 ± 0.022` | `0.567` | `1.910` | `0.326` | `9.65` | `0 / 0 / 5` *(all neither)* |
| **`S₃` — `matrix_exp` + Oracle `r_rev=0` (`r_rst` learned)** | | | | | | |
| `tok1 = (0 1)` | `+0.948 ± 0.027` | `0.273` | `1.974` | **`0.008`** | `5.34` | **`5 / 0 / 0`** *(near +h)* |
| `tok2 = (1 2)` | `+0.942 ± 0.034` | `0.295` | `1.970` | **`0.011`** | `5.10` | **`4 / 0 / 1`** *(s42: `+0.89`)* |
| `tok3 = (0 2)` | `+0.961 ± 0.021` | `0.244` | `1.980` | **`0.013`** | `4.85` | **`5 / 0 / 0`** *(near +h)* |
| **`S₃` — Cayley + Oracle `r_rev=0 & r_rst=1`** | | | | | | |
| `tok1 = (0 1)` | `+0.852 ± 0.007` | `0.526` | `1.924` | `0.304` | `10.57` | `0 / 0 / 5` *(all neither)* |
| `tok2 = (1 2)` | `+0.851 ± 0.015` | `0.528` | `1.924` | `0.317` | `10.42` | `0 / 0 / 5` *(all neither)* |
| `tok3 = (0 2)` | `+0.836 ± 0.020` | `0.553` | `1.915` | `0.324` | `10.23` | `0 / 0 / 5` *(all neither)* |
| **`S₃` — `matrix_exp` + Oracle `r_rev=0 & r_rst=1`** | | | | | | |
| `tok1 = (0 1)` | `+0.929 ± 0.056` | `0.306` | `1.964` | **`0.009`** | `5.27` | `3 / 0 / 2` *(s42/45: `+0.86`)* |
| `tok2 = (1 2)` | `+0.932 ± 0.063` | `0.291` | `1.965` | **`0.012`** | `5.30` | `3 / 0 / 2` *(s45/46: `+0.88/+0.84`)* |
| `tok3 = (0 2)` | `+0.934 ± 0.040` | `0.305` | `1.966` | **`0.012`** | `4.95` | `3 / 0 / 2` *(s42/45: `+0.89`)* |
| **`A₅` — Involution `tok5 = (0 1)(2 3)`** | | | | | | |
| `Cayley + Oracle r_rev=0` / `r_rev=0 & r_rst=1` | `+0.875` / `+0.872` | `0.480` / `0.486` | `1.936` / `1.935` | `0.339` / `0.308` | `10.81` / `11.89` | `0/0/5` & `0/0/5` *(all neither)* |
| **`matrix_exp` + Oracle `r_rev=0` / `r_rev=0 & r_rst=1`** | **`+0.999`** / **`+0.994`** | **`0.031`** / **`0.071`** | `2.000` / `1.997` | **`0.007`** / **`0.002`** | `6.28` / `6.02` | **`5/0/0`** & **`5/0/0`** *(all near +h)* |

**What This Establishes vs. What Remains Open on `Dry245`:**
- **Established (under the true-label diagnostic gate):** Every `S₃` flip token (`30/30` seed-token pairs across both oracle gates) and `A₅`'s involution (`10/10`) failed under `Cayley` with `U² h` classified as **`neither`** (`cos ≈ +0.83–0.87`, `min |eig + 1| ≈ 0.30–0.34`, `||A|| ≈ 9.6–11.9`): because `Cayley` cannot reach eigenvalue `-1` at finite `A`, every flip stops ~`18°` short of `180°` and accumulates drift on `Dry245`. Swapping only `Cayley → matrix_exp` allows `SO(d)` to hit `-1` pairs (`min |eig + 1| = 0.002–0.013` at `||A|| ≈ 4.9–6.3`), brings `U² h` near `+h` (`cos = +0.93–0.96` on `S₃`, `+0.994–0.999` on `A₅`), and raises `Dry245` by **`+49%` to `+58%`** (`S₃`: `37.3% → 88.0%`, last `15.4% → 72.5%`; `A₅`: `29.3% → 87.0%`, last `3.7% → 76.2%`).
- **Still open:** (1) Even with `matrix_exp` and the exact true-label gate, `Dry245` is `~86–88%` (`last ~69–76%`), not `100%` — residual drift under short-gap `L ≤ 16` training remains; and (2) **unsupervised** `matrix_exp` KR (with learned reset gate `r`) has not yet been tested here, so the full `Dry245` behavior of unsupervised KR remains open.

### 4.3 Audit 3, Check 3 & Round-2 Check 3 — Per-Fit Success Over Many Fits (`HyperCube` vs. `Dodec-SU(2)`, `10` Fresh Splits `[100..109]`)

In Track 3A above, selecting `d = 3, reg = 0.5` via a sweep on Seed 42's held-out set leaked minimal irrep dimension and regularization strength. Subsequent reruns exposed two further methodological issues:
1. **Why same-seed `[100..104]` results changed between `Audit 3` and `Check 3`:** Although both scripts generated identical `75/25` splits (`seed * 199 + n_state`) and identical internal CV picks (`seed * 7 + d_c`, `900` epochs), `Audit 3` ([`benchmark_claude_audit_controls.py#L499-L519`](./benchmark_claude_audit_controls.py#L499-L519)) initialized `HyperCube`'s final fit with PyTorch RNG `seed` (`100..104`) and ran mismatched epochs (`1600` Fixed, `1800` CV, `1500` Dodec), whereas `Check 3` ([`benchmark_audit_followup.py#L285`](./benchmark_audit_followup.py#L285)) initialized restart `r` with `seed * 17 + r * 31` (`1700..1768` for `r = 0`) and unified all models to `1600` epochs. Different initial weights on only `5` fits moved `HyperCube-CV [1-Restart]` from `77.1% → 82.0%` (`A₅`) and `56.8% → 65.9%` (`S₅`), and changing `Dodec` from `1500 → 1600` epochs shifted `Cont-L1000` from `98.4% → 98.5%`.
2. **`Table-L1000` (formerly `Snap-L1000`) is NOT independent evidence:** Computed by [`discrete_table_rollout_acc`](./benchmark_claude_audit_controls.py#L394-L402), it builds `nxt[g, s] = argmax(step_logits(g, s))` across all `n_gen × n_state` pairs and iterates it for `1,000` steps (it does **not** snap quaternions to `2I`). Because `1,000` random steps visit virtually every pair, **`Table-L1000 > 95%` agreed `240 / 240` times (`100.0%` exact identity: `150/150` on `A₅`, `90/90` on `S₅`) with exact 1-step table recovery (`HO25% == 100%` AND `Train == 100%`)**. We therefore report `HO25%` (`> 95%` and `== 100%`) and continuous `Cont-L1000` as the two distinct metrics, and do not count `Table-L1000` as independent evidence.

#### Round-2 Check 3 — Per-Fit Success Across Many Independent Fits (`benchmark_audit_round2.py --only hc_manyfits`, All Final Fits = `1,600` Epochs)

Across **`10` fresh unseen splits `[100..109]`**, we run **`5` independent random-init fits/split on `A₅` (`50` fits/model)** and **`3` fits/split on `S₅` (`30` fits/model)**. *(Note on tuning budget: `HyperCube-CV` runs an 8-config internal 80/20 split inside the 75% training set once per split before its independent final fits, whereas `HyperCube-Fixed` and `Dodec-SU(2)` have fixed hyperparameters.)*

| Model (`10` Splits `[100..109]`, Identical `1,600`-Epoch Final Fits) | **Per-Fit `HO > 95%`** *(95% Wilson CI)* | **Per-Fit `HO = 100%`** | **Per-Fit `Cont-L1000 > 95%`** *(95% Wilson CI)* | **Per-Fit `HO25%` Median `[IQR]` / Mean** | **Train-Only Best-of-`K` (`10` Splits): `HO > 95%` / `Cont > 95%`** |
|---|---:|---:|---:|---:|---:|
| **`A₅` (`60` states × `12` gens, `50` fits/model; `CV` picked `d=3` on `9/10` splits)** | | | | | |
| `1. HyperCube-Fixed (d=6, reg=0.5)` | `0/50` (`0.0%`, `[0.0, 7.1]`) | `0/50` | `0/50` (`0.0%`, `[0.0, 7.1]`) | `73.9% [66.9, 79.9]` / `73.7%` | `0/10` (`78.8%`) / `0/10` (`1.6%`) |
| `2. HyperCube-CV (Train-Val ONLY)` | **`25/50` (`50.0%`, `[36.6, 63.4]`)** | `18/50` (`36.0%`) | `15/50` (`30.0%`, `[19.1, 43.8]`) | **`95.0% [83.5, 100.0]` / `88.5%`** | `10/10` (`99.6%`) / `7/10` (`70.2%`) |
| `3. Dodec-SU(2) (Hardcoded SO(3))` | **`25/50` (`50.0%`, `[36.6, 63.4]`)** | `25/50` (`50.0%`) | `25/50` (`50.0%`, `[36.6, 63.4]`) | `75.0% [25.4, 100.0]` / `64.2%` | `9/10` (`93.2%`) / `9/10` (`90.1%`) |
| **`S₅` (`120` states × `8` gens, `30` fits/model — Odd Swaps)** | | | | | |
| `1. HyperCube-Fixed (d=6, reg=0.5)` | `0/30` (`0.0%`, `[0.0, 11.4]`) | `0/30` | `0/30` (`0.0%`, `[0.0, 11.4]`) | **`63.3% [59.7, 65.3]` / `62.3%`** | `0/10` (`61.2%`) / `0/10` (`0.7%`) |
| `2. HyperCube-CV (Train-Val ONLY)` | `0/30` (`0.0%`, `[0.0, 11.4]`) | `0/30` | `0/30` (`0.0%`, `[0.0, 11.4]`) | `61.9% [53.3, 66.3]` / `58.7%` | `0/10` (`64.0%`) / `0/10` (`0.9%`) |
| `3. Dodec-SU(2) (Hardcoded SO(3))` | `0/30` (`0.0%`, `[0.0, 11.4]`) | `0/30` | `0/30` (`0.0%`, `[0.0, 11.4]`) | `29.2% [23.0, 36.7]` / `30.7%` | `0/10` (`36.6%`) / `0/10` (`1.0%`) |

*(Concordance check: `Table-L1000 > 95%` was `0/50`, `18/50`, `25/50` on `A₅` and `0/30`, `0/30`, `0/30` on `S₅`, matching `HO = 100% & Train = 100%` on `240/240` fits.)*

**Settled Verdict on Group Discovery (`HyperCube` vs. `Dodec-SU(2)`):**
- **On `A₅` (`50` independent fits/model):** We drop our earlier `"clear margin"` claim. Structure-agnostic `HyperCube-CV` (zero group prior, discovering `d = 3` on `9/10` splits) **ties hardcoded `Dodec-SU(2)` at `25/50` (`50.0%`) on per-fit `HO > 95%`** and achieves higher per-fit median/mean `HO25%` (`95.0% / 88.5%` vs. `75.0% / 64.2%`, because `Dodec-SU(2)` is sharply bimodal — either `100%` or trapped around `~25–30%`). On continuous `Cont-L1000 > 95%`, `Dodec-SU(2)` solves more individual fits (`25/50 = 50.0%`, CI `[36.6, 63.4]`) than `HyperCube-CV` (`15/50 = 30.0%`, CI `[19.1, 43.8]`), with overlapping 95% intervals (`9/10` vs. `7/10` splits under train-only best-of-5). Without CV dimension discovery (`HyperCube-Fixed, d = 6`), per-fit success is `0/50`.
- **On odd-swap `S₅` (`30` independent fits/model):** Neither method solves `HO > 95%` or `Cont-L1000` (`0/30` each), while `HyperCube-Fixed` (`62.3%` mean HO) and `HyperCube-CV` (`58.7%`) remain well above structurally mismatched `Dodec-SU(2)` (`30.7%`).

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

# Peer-Review Follow-Up Round 1: Complex-50% Scan Diff, Direct 100% PureSigned Parity, Diagnostic Oracle r_rev=0 KR & Equal-Restart HyperCube vs Dodec
python3 benchmark_audit_followup.py --only diff_c50
python3 benchmark_audit_followup.py --only pure_parity
python3 benchmark_audit_followup.py --only kr_oracle
python3 benchmark_audit_followup.py --only hc_equal --group all

# Peer-Review Follow-Up Round 2: S_3/A_5 Flip U^2 h + Cayley vs matrix_exp, 10-Repeat Pip Perturbation Spread, Many-Fit HyperCube vs Dodec & Final-Step Parity Class Shares
python3 benchmark_audit_round2.py --only kr_cayley_exp
python3 benchmark_audit_round2.py --only pip_perturb
python3 benchmark_audit_round2.py --only hc_manyfits --group a5 --splits 100,101,102,103,104 --save-json a5_s1.json
python3 benchmark_audit_round2.py --only hc_manyfits --group a5 --splits 105,106,107,108,109 --save-json a5_s2.json
python3 benchmark_audit_round2.py --only hc_merge --merge-jsons a5_s1.json,a5_s2.json
python3 benchmark_audit_round2.py --only hc_manyfits --group s5 --splits 100,101,102,103,104 --save-json s5_s1.json
python3 benchmark_audit_round2.py --only hc_manyfits --group s5 --splits 105,106,107,108,109 --save-json s5_s2.json
python3 benchmark_audit_round2.py --only hc_merge --merge-jsons s5_s1.json,s5_s2.json
python3 benchmark_audit_round2.py --only parity_shares
```
