# `tsetlin_dodec_lab`

Portable, zero-dependency, pure-C99 (`-O3 -std=c99 -Wall -Wextra -Werror`) experiments exploring where **Dodec** geometry and **Tsetlin** bitwise machinery actually help—and where simpler integer baselines beat them.

Kept inside `5D-Memory` so `Tsetlin-LM` (and its active `v34 __dp4a` CUDA gate) and `Pip-Cardputer` stay untouched.

## Quick Run (macOS Apple Silicon / Intel & Linux)

```bash
git pull
cd tsetlin_dodec_lab
make run
```

No `-march=native`, no AVX2, no Linux-only headers. Both files compile cleanly with `gcc 13.3.0` and `clang -O3 -std=c99 -Wall -Wextra -Werror`. Use `make clean` to remove the binaries.

---

## Bench 1: `bench1_kv_sidecar.c` — Overlapping `/teach` KV Sidecar Kill-Test

Tests the pasted "Tsetlin-Dodec associative lattice" pitch (`uint64_t` XNOR binding + 12 pentagonal face signatures + `POPCNT` surprise gate + majority-vote readout) against real 0-FP baselines on `P` overlapping `"what is my <owner> <slot>?"` facts with `10%` overwrites and zero stopword lists.

Query regimes (3-seed mean):
- **Exact:** verbatim stored question
- **Typo:** apostrophes dropped + 1-char typo in the attribute
- **Rephr:** prefix swapped/dropped (`"what is my"` -> `"tell me my"` / `"whats my"` / `"my"`)
- **OW-New:** accuracy on overwritten facts returning the new value
- **OW-Keep:** accuracy on untouched `90%` facts retaining the original value

Reference run (`gcc 13.3.0`, Ubuntu 24.04 x86_64):

### `P = 20`

| Model | KB | Exact | Typo | Rephr | OW-New | OW-Keep | us/wr | us/qry |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1a. Shared-Linear (CP-2 suffix)` | 11.1K | 5.0% | 5.0% | 5.0% | 50.0% | 0.0% | 1.96 | 0.38 |
| `1b. Shared-Linear (full-Q bow)` | 11.1K | 5.0% | 5.0% | 10.0% | 50.0% | 0.0% | 2.75 | 0.47 |
| **`2. Char3-SimHash 256b 1-NN CAM`** | **1.2K** | **100.0%** | **98.3%** | **100.0%** | **100.0%** | **100.0%** | 45.37 | 43.40 |
| `3. Bipolar XOR + Delta (v30, 64KB)` | 64.0K | 100.0% | 66.7% | 81.7% | 100.0% | 100.0% | 137.04 | 87.63 |
| `4a. Flat Tsetlin-KV (L<=2, 256b)` | 13.0K | 6.7% | 5.0% | 5.0% | 50.0% | 0.0% | 409.64 | 215.19 |
| `4b. Flat Tsetlin-KV (L<=5, 256b)` | 16.0K | 76.7% | 31.7% | 41.7% | 100.0% | 63.0% | 266.07 | 161.00 |
| `5a. Tsetlin-Dodec 64b (as pitched)` | 34.0K | 61.7% | 15.0% | 28.3% | 100.0% | 64.8% | 7.02 | 4.78 |
| `5b. Flat Kanerva SDM 256b (top-k)` | 40.0K | 95.0% | 31.7% | 31.7% | 100.0% | 94.4% | 52.79 | 49.10 |

### `P = 50`

| Model | KB | Exact | Typo | Rephr | OW-New | OW-Keep | us/wr | us/qry |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1a. Shared-Linear (CP-2 suffix)` | 27.7K | 2.0% | 2.0% | 2.0% | 20.0% | 0.0% | 2.93 | 0.51 |
| `1b. Shared-Linear (full-Q bow)` | 27.7K | 2.0% | 2.0% | 8.0% | 40.0% | 0.0% | 3.10 | 0.76 |
| **`2. Char3-SimHash 256b 1-NN CAM`** | **3.1K** | **100.0%** | **98.0%** | **100.0%** | **100.0%** | **100.0%** | 46.32 | 41.88 |
| `3. Bipolar XOR + Delta (v30, 64KB)` | 64.0K | 98.0% | 51.3% | 76.0% | 100.0% | 94.8% | 130.94 | 86.73 |
| `4a. Flat Tsetlin-KV (L<=2, 256b)` | 29.5K | 2.0% | 2.0% | 2.0% | 20.0% | 0.0% | 440.27 | 278.69 |
| `4b. Flat Tsetlin-KV (L<=5, 256b)` | 32.5K | 46.7% | 10.7% | 24.0% | 86.7% | 18.5% | 325.98 | 212.24 |
| `5a. Tsetlin-Dodec 64b (as pitched)` | 34.0K | 58.0% | 3.3% | 16.7% | 100.0% | 59.3% | 7.19 | 4.57 |
| `5b. Flat Kanerva SDM 256b (top-k)` | 40.0K | 91.3% | 17.3% | 26.0% | 100.0% | 88.9% | 50.00 | 46.85 |

### `P = 100`

| Model | KB | Exact | Typo | Rephr | OW-New | OW-Keep | us/wr | us/qry |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1a. Shared-Linear (CP-2 suffix)` | 55.4K | 1.0% | 1.0% | 1.0% | 10.0% | 0.0% | 4.25 | 0.80 |
| `1b. Shared-Linear (full-Q bow)` | 55.4K | 1.0% | 1.0% | 5.0% | 20.0% | 0.0% | 5.25 | 1.23 |
| **`2. Char3-SimHash 256b 1-NN CAM`** | **6.2K** | **100.0%** | **95.3%** | **99.7%** | **100.0%** | **100.0%** | 38.49 | 37.57 |
| `3. Bipolar XOR + Delta (v30, 64KB)` | 64.0K | 84.0% | 18.7% | 43.7% | 100.0% | 74.4% | 129.22 | 84.30 |
| `4a. Flat Tsetlin-KV (L<=2, 256b)` | 57.0K | 1.0% | 1.0% | 1.0% | 10.0% | 0.0% | 523.56 | 306.98 |
| `4b. Flat Tsetlin-KV (L<=5, 256b)` | 60.0K | 1.7% | 1.0% | 1.3% | 13.3% | 0.4% | 436.52 | 263.92 |
| `5a. Tsetlin-Dodec 64b (as pitched)` | 34.0K | 55.3% | 1.7% | 11.0% | 96.7% | 51.9% | 7.47 | 4.85 |
| `5b. Flat Kanerva SDM 256b (top-k)` | 40.0K | 82.7% | 7.3% | 17.7% | 100.0% | 76.7% | 48.22 | 43.75 |

### `P = 200`

| Model | KB | Exact | Typo | Rephr | OW-New | OW-Keep | us/wr | us/qry |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1a. Shared-Linear (CP-2 suffix)` | 110.9K | 1.0% | 0.5% | 1.0% | 10.0% | 0.0% | 6.86 | 3.06 |
| `1b. Shared-Linear (full-Q bow)` | 110.9K | 0.5% | 0.5% | 2.5% | 10.0% | 0.0% | 9.45 | 2.01 |
| **`2. Char3-SimHash 256b 1-NN CAM`** | **12.5K** | **100.0%** | **91.5%** | **99.8%** | **100.0%** | **100.0%** | 37.40 | 37.39 |
| `3. Bipolar XOR + Delta (v30, 64KB)` | 64.0K | 45.7% | 10.7% | 21.0% | 100.0% | 36.7% | 133.81 | 88.61 |
| `4a. Flat Tsetlin-KV (L<=2, 256b)` | 112.0K | 0.5% | 0.5% | 0.5% | 5.0% | 0.0% | 660.38 | 359.93 |
| `4b. Flat Tsetlin-KV (L<=5, 256b)` | 115.0K | 0.5% | 0.5% | 0.5% | 5.0% | 0.0% | 587.44 | 349.06 |
| `5a. Tsetlin-Dodec 64b (as pitched)` | 34.0K | 34.2% | 0.2% | 7.2% | 81.7% | 30.0% | 7.22 | 5.34 |
| `5b. Flat Kanerva SDM 256b (top-k)` | 40.0K | 61.5% | 4.3% | 7.2% | 100.0% | 57.6% | 44.67 | 41.44 |

**Takeaway & caveats:**
- For exact + typo-tolerant `/teach` fact storage, a plain `Char3-SimHash 256b 1-NN CAM` wins decisively (`100.0% / 95.3% / 99.7%` at `P=100` in `6.2 KB`, zero overwrite drift).
- Token-level XNOR binding (`5a`) breaks under 1-char typos and rephrases (`1.7%` / `11.0%` at `P=100`), because flipping 1 bit of a token flips ~50% of the bound product and routes to disjoint anchors.
- `5b` drops dodecahedron geometry entirely and uses flat `256`-bit char3-SimHash Kanerva SDM top-`k` (`k=8/256`) routing; it still trails `1-NN CAM` (`82.7%` vs `100.0%` exact, `7.3%` vs `95.3%` typo at `P=100`) because top-`k` neighborhood overlap drops on typos and rephrases and superposed nodes interfere.
- `1a/1b/4a/4b` collapse mainly because each fact is written online in a single sequential pass without replay.
- `5a/5b` store `int16_t` accumulators clamped to `[-127, 127]` (`32 KB` billed); packing them as `int8_t` would halve that to `16 KB`, still larger than `6.2 KB` CAM at `P=100`.
- Most of `CAM`'s `~37 us` query time is spent in the simple scalar bit-loop of `encode_char3_simhash256`, not the `POPCNT` scan over `P` 256-bit keys.

---

## Bench 2: `bench2_hodge_tsetlin_so3.c` — `A_5`-Invariant Hodge-VEF Tsetlin Machine on `SO(3)`

Tests a genuine geometric intersection: 6-class 3D spherical vector-field & chiral-vortex classification (CW monopole, CCW monopole, pure gradient, CCW/CW dipole, CW/CW double, spiral-source) on an exact regular dodecahedron (`20V, 30E, 12F`, verified `B_1 @ B_2 == 0` and closed-sphere `sum(B_2) == 0`).

Floating point is used **only** to build the mesh coordinates and synthesize the rotated test dataset. All feature extraction (`B_1` divergence, `B_2^T` curl, thermometer booleanization), training, and inference are 100% pure integer (0 FP).

Eval columns (5-seed mean, `N_tr=600`, `N_te=1200`, chance `= 16.7%`):
- **Aligned:** canonical north-pole axis (`~5 deg` jitter), noise `sigma = 0.12`
- **SO(3):** unseen Haar-uniform 3D axis on `S^2`, noise `sigma = 0.12`
- **SO(3)+N30:** Haar-uniform axis, heavy noise `sigma = 0.30`
- **SO(3)+Stk:** Haar-uniform axis, noise `sigma = 0.12`, plus `3` random sensors stuck at `+/-2500`

### Canonical `R ~ I` Train (zero `SO(3)` augmentation)

| Model (0-FP Engine) | KB | Aligned | SO(3) | SO(3)+N30 | SO(3)+Stk | us/frm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. Flat-20V Tsetlin (no Hodge/A5)` | 2.52K | 33.3% | 20.2% | 19.9% | 19.8% | 1.64 |
| `2. Flat-62V Tsetlin (no A5 share)` | 2.52K | 96.2% | 29.6% | 25.1% | 26.8% | 3.43 |
| `3. Rand2Complex-TM (L<=5, shared)` | 4.34K | 75.6% | 31.6% | 26.2% | 26.1% | 5.87 |
| `4a. I-Linear Moments (raw)` | 0.35K | 95.6% | 95.7% | 57.7% | 33.2% | 0.33 |
| `4b. I-Linear Moments (clamped)` | 0.35K | 93.2% | 93.1% | 56.2% | 56.6% | 0.34 |
| `5. I-Hodge-TM (L<=2, A5 shared)` | 3.77K | 92.2% | 90.5% | 48.8% | 45.0% | 5.34 |
| `6. I-Hodge-TM (L<=5, A5 shared)` | 4.34K | 94.6% | 93.9% | 51.1% | 50.2% | 5.70 |

### Full `SO(3)` Rot-Aug Train

| Model (0-FP Engine) | KB | Aligned | SO(3) | SO(3)+N30 | SO(3)+Stk | us/frm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. Flat-20V Tsetlin (no Hodge/A5)` | 2.52K | 32.9% | 33.9% | 24.9% | 31.7% | 1.58 |
| `2. Flat-62V Tsetlin (no A5 share)` | 2.52K | 60.9% | 62.1% | 33.5% | 49.8% | 3.47 |
| `3. Rand2Complex-TM (L<=5, shared)` | 4.34K | 42.5% | 43.0% | 26.4% | 23.9% | 5.81 |
| `4a. I-Linear Moments (raw)` | 0.35K | 94.5% | 96.0% | 59.4% | 32.8% | 0.31 |
| `4b. I-Linear Moments (clamped)` | 0.35K | 92.2% | 93.3% | 54.0% | 54.4% | 0.55 |
| `5. I-Hodge-TM (L<=2, A5 shared)` | 3.77K | 91.2% | 92.1% | 47.6% | 44.1% | 5.34 |
| `6. I-Hodge-TM (L<=5, A5 shared)` | 4.34K | 93.8% | 94.8% | 52.0% | 51.4% | 5.59 |

**Takeaway & caveats:**
- **The dodecahedron Hodge-VEF + `A_5` face-pooling representation is doing the heavy lifting.** With zero rotation augmentation, `Flat-20V` (`20.2%`), `Flat-62V` (`29.6%`, down from `96.2%` aligned), and `Rand2Complex-TM (L<=5)` (`31.6%`, scrambled faces/edges with the exact same shared SWAR clause engine) all fail on unseen `SO(3)` rotations, while `I-Hodge-TM (L<=5)` holds `93.9%` (`-0.7` pt gap from aligned) and `94.8%` with rotation augmentation.
- **Against raw `I-Linear Moments (4a)`**, `I-Hodge-TM (L<=5)` resists `3` stuck-high (`+/-2500`) sensor faults much better (`50.2%` vs `33.2%` canonical; `51.4%` vs `32.8%` rot-aug) because bounded thermometer bits saturate naturally instead of squaring inside `L2`/product terms.
- **Against clamped `I-Linear Moments (4b)`**, simply clamping raw sensors to `[-1200, 1200]` and dropping `L2` squaring lifts `I-Linear` to `56.6%` (`SO(3)+Stk`) and `56.2%` (`SO(3)+N30`) under canonical training—beating `I-Hodge-TM (L<=5)` (`50.2%` / `51.1%`) at roughly `12x` smaller footprint (`0.35 KB` vs `4.34 KB` packed literal IDs; `<= 1.5 KB` extra SRAM if unpacking 40-bit `pm/nm` masks at load time) and `~10–17x` faster inference (`0.34–0.55 us` vs `5.59–5.70 us`). `I-Hodge-TM (L<=5)` slightly edges `4b` on clean `SO(3)` (`93.9%` vs `93.1%` canonical; `94.8%` vs `93.3%` rot-aug) without hand-crafted `copp_prod`, `cd_prod`, or `c_2nd_min/max` moment engineering.
- Note on training rule: `HodgeTM` here uses SWAR `uint64_t` conjunctive clauses (`cnt >= 1, 2, 4` pooling) with dead-clause re-seeding (only recycling clauses that stayed dead/trivial over `>= 128` frames) plus `int8` margin-perceptron weights—not full online Type Ia/II Tsetlin automaton literal updates.

---

## Bench 3: `bench3_so3_nonlinear_ta.c` — Nonlinear `SO(3)` + Real Type Ia/Ib/II TA

Probes where an `A_5`-invariant Hodge-VEF Tsetlin Machine with real online CoTM-style Type Ia/Ib/II Tsetlin Automaton literal selection (using top-`l_max` selection over `96` literals so higher-index features aren't starved) can beat `I-Linear Moments (clamped)`, alongside a richer `20`-feature clamped linear steelman and a pure-integer 2-layer MLP (`20 -> 32 -> 6`, `ReLU`, `Q8`/`Q12` integer SGD, `1.77 KB`).

6 edge-only spherical classes (`chance = 16.7%`, 5 seeds, `N_tr=600`, `N_te=1200`):
- `0–3`: CW+CW Adjacent, CW+CW Antipodal, CW+CCW Adjacent, CW+CCW Antipodal (adjacent separation = exact dodecahedron dihedral `acos(1/sqrt(5)) ~= 63.4 deg`)
- `4`: True Single CW Monopole
- `5`: Single Stuck-Edge Fault (noise + 1 random edge rail — fake adjacent dipole; tested under both `[1.5, 2.8]` and shifted OOD `[0.9, 5.0]` rails in `SO(3)+Shift`)

Reference run (MacBook Pro, Apple `clang -O3 -std=c99`):

### Canonical `R ~ I` Train (zero `SO(3)` augmentation)

| Model (0-FP Engine) | KB | Aligned | SO(3) | SO(3)+N25 | SO(3)+Shift | us/frm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. Flat-62V Tsetlin (no A5 share)` | 2.52K | 96.9% | 27.9% | 23.2% | 27.9% | 1.60 |
| `2a. I-Linear Moments (14f clamped)` | 0.35K | 92.5% | 78.0% | 51.0% | 77.0% | 0.14 |
| `2b. I-Linear Moments (20f rich)` | 0.49K | 96.6% | 83.2% | 58.7% | 82.9% | 0.16 |
| **`3. I-MLP (20f->32->6, 0-FP int16)`** | **1.77K** | **97.6%** | **83.9%** | **62.7%** | **84.2%** | **0.24** |
| `4. Rand2Complex-TM (L<=5, TA)` | 4.34K | 42.1% | 33.5% | 30.8% | 34.0% | 1.64 |
| `5a. I-Hodge-TM (L<=5, re-seed)` | 4.34K | 95.7% | 79.3% | 44.8% | 78.8% | 3.49 |
| `5b. I-Hodge-TM (L<=5, Type Ia/II)` | 4.34K | 62.2% | 49.3% | 36.6% | 48.0% | 1.65 |
| `5c. I-Hodge-TM (L<=8, Type Ia/II)` | 4.90K | 84.9% | 70.0% | 51.5% | 69.9% | 2.02 |

### Full `SO(3)` Rot-Aug Train

| Model (0-FP Engine) | KB | Aligned | SO(3) | SO(3)+N25 | SO(3)+Shift | us/frm |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. Flat-62V Tsetlin (no A5 share)` | 2.52K | 56.2% | 52.3% | 35.7% | 50.8% | 1.60 |
| `2a. I-Linear Moments (14f clamped)` | 0.35K | 83.9% | 85.5% | 55.0% | 85.4% | 0.14 |
| `2b. I-Linear Moments (20f rich)` | 0.49K | 86.8% | 87.8% | 61.0% | 88.3% | 0.16 |
| **`3. I-MLP (20f->32->6, 0-FP int16)`** | **1.77K** | **91.8%** | **93.5%** | **67.6%** | **94.2%** | **0.24** |
| `4. Rand2Complex-TM (L<=5, TA)` | 4.34K | 30.8% | 33.0% | 29.2% | 32.0% | 1.64 |
| `5a. I-Hodge-TM (L<=5, re-seed)` | 4.34K | 90.1% | 90.7% | 52.9% | 90.1% | 3.55 |
| `5b. I-Hodge-TM (L<=5, Type Ia/II)` | 4.34K | 45.3% | 44.9% | 30.7% | 43.7% | 1.62 |
| `5c. I-Hodge-TM (L<=8, Type Ia/II)` | 4.90K | 67.1% | 67.8% | 46.6% | 66.3% | 1.68 |

**Takeaway:** `I-MLP (20f->32->6, 0-FP int16)` (`1.77 KB`, `0.24 us/frm`) sweeps every metric across both regimes (`+5.7` to `+6.6` pts over `I-Linear 20f rich` under rot-aug, `~15x` faster than `I-Hodge-TM re-seed`). `I-Hodge-TM (L<=5, re-seed)` does beat `I-Linear 20f rich` on clean/shifted `SO(3)` under rot-aug (`90.7%` vs `87.8%`), while `Type Ia/II TA` (`5b/5c`) trails `re-seed` (likely over-specified/starved clauses because Type II ran at `1/2` rate vs `1/4` Type Ia/Ib, though `5c L<=8` beat `5a` on canonical `N25`, `51.5%` vs `44.8%`).

---

## Bench 4: `bench4_600cell_quant.c` — 4D `600-Cell` (`2I`) Lattice Quantizer (`~2.00 b/w`)

Benchmarks the `120` unit-norm vertices of the 4D regular 600-cell (binary icosahedral group `2I ⊂ SU(2) ≅ S^3`, verified at startup for exact 14,400-pair Hamilton closure and 12 nearest neighbors at `dot = phi/2`) as a `~2.00 b/w` vector quantizer (calibrated `chi_4` Lloyd-Max shells: `2-shell = (1.415, 2.514)`, `2-shell+0 = (1.485, 2.549)`).

Reference run (MacBook Pro, Apple `clang -O3 -std=c99`, `1024 x 1024`, `int8` activations, `fp16` per-group scales):

| Regime (`eff b/w`) | Ternary | Int2-Sym | Int2-Lloyd | Int4-Sym | Rand S^3 240 | D_4-169 | 2I-120* | 2I-240 | **2I-241 (+0)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `G=32` Gaussian (`2.500b`) | 7.49/7.65 | 9.67/9.79 | 9.74/9.83 | 20.26/20.21 | 9.08/8.97 | 9.35/9.26 | 7.86/8.01 | 10.11/10.26 | **10.22/10.36** |
| `G=32` Student-`t3` (`2.500b`) | 5.94/6.22 | 5.39/5.20 | 5.67/5.52 | 16.97/17.13 | 5.98/5.54 | 8.03/8.33 | 4.34/3.90 | 6.54/6.03 | **9.13/9.17** |
| `G=32` Sparse-Lap (`2.500b`) | 6.63/6.57 | 4.66/4.88 | 5.03/5.23 | 19.84/19.68 | 5.90/5.92 | 8.25/8.40 | 4.08/3.92 | 6.59/6.45 | **9.27/9.16** |
| `G=128` Gaussian (`2.125b`) | 7.27/7.48 | 9.36/9.22 | 9.41/9.23 | 18.60/18.93 | 8.85/8.78 | 9.11/9.19 | 7.59/7.73 | 9.81/**9.94** | **9.92**/9.87 |
| `G=128` Student-`t3` (`2.125b`) | 4.61/4.86 | 4.73/4.63 | 4.89/4.85 | 13.08/13.29 | 5.23/4.85 | 6.32/6.52 | 3.96/3.68 | 5.62/5.20 | **7.28/7.24** |
| `G=128` Sparse-Lap (`2.125b`) | 5.91/5.72 | 4.31/4.43 | 4.63/4.77 | 17.00/16.95 | 5.39/5.43 | 7.26/7.45 | 3.70/3.57 | 5.96/5.87 | **8.24/8.23** |

*(Cells are `W SQNR / Y SQNR` in dB. `*2I-120` is `2.250 b/w` at `G=32` and `1.875 b/w` at `G=128` when 7-bit packed; `Int4-Sym` is `4.500 / 4.125 b/w`.)*

GEMV speed (`1024 x 1024`, `G = 128`, 300 iters, 1 core, MacBook Pro):
- `FP32 scalar ref (32 b/w)`: `656.88 us` (`1.60 GMAC/s`)
- `Int4 unpacked int8 dot (8.125 b/w in RAM)`: `19.56 us` (`53.61 GMAC/s`)
- `Int2-Lloyd 0-mul T256 LUT (2.125 b/w)`: `86.76 us` (`12.09 GMAC/s`)
- `D_4-169 0-mul T169 LUT (2.125 b/w)`: `81.89 us` (`12.80 GMAC/s`)
- `2I-120 0-mul T120 LUT (1B/4w)`: `75.40 us` (`13.91 GMAC/s`)
- `2I-240 0-mul T240 LUT (2.125 b/w)`: `77.94 us` (`13.45 GMAC/s`)
- `2I-240 int8 gather-dot (2.125 b/w)`: `116.92 us` (`8.97 GMAC/s`)

**Known `bench4` confounders (audited in `bench5`):**
1. `D_4-169` left `87/256` byte slots unused (`~0.77 dB` capacity handicap vs. `241` codes).
2. Adding the single `(0,0,0,0)` code drove `2I-240 -> 2I-241` up `+2.59 dB` on `t3` and `+2.68 dB` on Sparse-Laplace; `Random S^3` and `Int2-Lloyd` did not get a zero-block control.
3. `Int4` was stored unpacked as `int8_t` (`8 b/w` in RAM, auto-vectorized to `SDOT`) and `1024 x 1024` fits in L2 cache.

---

## Bench 5: `bench5_2i_quant_audit.c` — 3-Confounder Audit of `600-Cell (2I)`

Reference run (MacBook Pro, Apple `clang -O3 -std=c99`, `1024 x 1024`, uniform `int8_t[256][4]` LUTs calibrated on Gaussian `N(0, I_4)` only; `2I-249` uses `r_2 = 1.65 * r_1 = 4.206` in 8 spare byte slots `241..248`):

### SQNR Audit (`W SQNR / Y SQNR` in dB)

| Regime (`eff b/w`) | Int2-L-255+0 | Rand S^3 241 | D_4-255 | KM-256 | KM-255+0 | 2I-241 | **2I-249 (+8ax)** | Int4-packed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `G=32` Gaussian (`2.500b`) | 9.75/9.86 | 9.16/8.96 | 10.13/10.33 | **10.47/10.57** | 10.45/10.35 | 10.22/10.35 | 10.23/10.31 | 20.26/20.21 |
| `G=32` Student-`t3` (`2.500b`) | 7.01/7.50 | 7.88/7.89 | 9.10/9.36 | 8.97/9.42 | 9.23/9.62 | 9.13/9.13 | **10.10/10.08** | 16.97/17.13 |
| `G=32` Sparse-Lap (`2.500b`) | 6.01/6.18 | 7.93/8.14 | 9.80/9.88 | 9.17/9.21 | 9.27/9.09 | 9.27/9.15 | **10.04/9.90** | 19.84/19.68 |
| `G=128` Gaussian (`2.125b`) | 9.42/9.22 | 8.94/8.86 | 9.87/9.97 | **10.17/10.32** | 10.16/10.20 | 9.92/9.90 | 9.94/10.00 | 18.60/18.93 |
| `G=128` Student-`t3` (`2.125b`) | 5.71/6.23 | 6.54/6.75 | 7.44/7.69 | 7.17/8.04 | 7.67/7.74 | 7.29/7.26 | **8.78/8.67** | 13.08/13.29 |
| `G=128` Sparse-Lap (`2.125b`) | 5.44/5.47 | 7.18/7.26 | 8.69/8.66 | 8.28/8.18 | 8.40/8.21 | 8.24/8.21 | **9.26/9.41** | 17.00/16.95 |

*(Full 12-row output also includes `Ternary`: `7.49/5.94/6.63` at `G=32`, `7.27/4.61/5.91` at `G=128`; `Int2-Lloyd (256)`: `9.74/5.67/5.03`, `9.41/4.89/4.63`; `Rand S^3 240`: `9.08/5.98/5.91`, `8.85/5.23/5.40`; `D_4-169`: `9.35/8.03/8.25`, `9.11/6.32/7.26`.)*

### Cache-Busting GEMV Sweep (`G = 128`, single core, MacBook Pro)

| Kernel | `1024x1024` (`GMAC/s`) | `4096x4096` (`GMAC/s`) | `8192x8192` (`GMAC/s`) | `8K eff GB/s` |
| :--- | ---: | ---: | ---: | ---: |
| `FP32 scalar (32 b/w)` | 1.60 | 1.35 | 1.34 | 5.38 |
| `Int8 unpacked (8.125 b/w, SDOT)` | 48.74 | 48.03 | 50.34 | 51.12 |
| `Int4 PACKED nibble (4.125 b/w)` | 9.73 | 9.71 | 9.70 | 5.00 |
| `Int2-Lloyd T256 LUT (2.125 b/w)` | 8.67 | 9.37 | 9.07 | 2.41 |
| `D_4-255 T255 LUT (2.125 b/w)` | 9.16 | 9.50 | 9.04 | 2.40 |
| `KMeans-256 T256 LUT (2.125 b/w)` | 9.17 | 9.51 | 9.10 | 2.42 |
| `2I-241 T241 LUT (2.125 b/w)` | 9.21 | 9.48 | 9.10 | 2.42 |
| `2I-249 T249 LUT (2.125 b/w)` | 9.19 | 9.50 | 9.09 | 2.42 |

**Takeaway:** `2I-249` still edges full `D_4-255` on Gaussian (`+0.07–0.10 dB` `W SQNR`, `0.23–0.24 dB` below offline `K-Means-256`) and sweeps all non-Gaussian rows (`+0.87–1.11 dB` `W` on `t3`, `+0.24–0.57 dB` on Sparse-Laplace vs. best competitor). Portable scalar `T-LUT` ties portable scalar `Int4-packed` (`~9.1–9.5` vs `9.7 GMAC/s`) at half the RAM, but is scalar-gather-bound (`2.4 GB/s` vs `51 GB/s` single-core `Int8` `SDOT`). Remaining fairness check (`K-Means-255 (123p+0+8ax)`) is in `bench6`.

---

## Bench 6: `bench6_real_weights.py` (+ `libquant2i.c`) — Real-Weight PPL/BPB

Uses the compiled C99 `libquant2i` shared library (adding the exact `K-Means-255 (123p+0+8ax)` fairness control and optional `--rht` orthonormal block-FWHT) on real weights:
- **Pip v15c (offline):** compresses the real `16384 x 384` (`6.29M` params, `6.49 MB` `int8` at `G=64` -> `1.77 MB` at `2.25 b/w`) tied embedding / LM head in `Pip-Cardputer/models/v15_c/` and reports `W SQNR`, `MB`, `Head PPL/BPB`, `Tied (emb+head) PPL/BPB`, and `Top-1 / Top-5` agreement vs. the `int8` oracle.
- **Optional HuggingFace LLM (`--hf gpt2`):** requires `torch` + `transformers`; quantizes all eligible body 2D weight tensors (`G=64` or `128`).

```bash
make lib && python3 bench6_real_weights.py --pip-dir ~/Pip-Cardputer/models/v15_c
# Optional: add --rht for FWHT rotation, or --hf gpt2 (inside a venv with torch+transformers)
```

---

## Bench 7: `bench7_neon_2i_gemv.c` — ARM64 NEON `vqtbl4q` + `pthread` GEMV

Exploits `60 <= 64` using algebraic byte layout `code = (shell << 7) | (sign << 6) | dir`:
- **`2I-241`:** **1 × `vqtbl4q_s8`** per 16 bytes (`64` weights) using a single 64-byte table + sign flip + shell split into `int16x8` accumulators.
- **`2I-249`:** **2 × `vqtbl4q_s8`** (`T_lo` = `r0` + `0`, `T_hi` = `r1` + `8` axis spikes) — same 2-table cost as antipodal `K-Means-256`, half the 4-table cost of `Int2-Lloyd-256`.
- Compares against **NEON `SDOT` `Int8`** and **NEON `vld2 + SDOT` packed `Int4`** (plus scalar `2I-249`) across exact `Pip v15c` layer shapes (`2304x384`, `2560x384`, `384x1280`, `16384x384`, `G=64`) and `4096x4096` / `8192x8192` (`G=128`, `1/4/8` threads), and verifies per-group `int8` `T_q8` SQNR against exact `fp64`.

```bash
make run7
```
