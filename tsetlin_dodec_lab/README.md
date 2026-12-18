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
- `5`: Single Stuck-Edge Fault (noise + 1 random edge rail — fake adjacent dipole with the same `c_min`/`c_max`/`sum(curl)=0` range as a real dipole; tested under both in-range `[1.5, 2.8]` and shifted OOD `[0.9, 5.0]` rails in `SO(3)+Shift`)

Run only `bench3` and `bench4`:

```bash
make run34
```

*(Compiled and verified via `--verify` on Linux `gcc 13.3.0` + `clang`; full benchmark tables pending local MacBook run.)*

---

## Bench 4: `bench4_600cell_quant.c` — 4D `600-Cell` (`2I`) Lattice Quantizer (`~2.00 b/w`)

Benchmarks the `120` unit-norm vertices of the 4D regular 600-cell (binary icosahedral group `2I ⊂ SU(2) ≅ S^3`, verified at startup for exact 14,400-pair Hamilton group closure and 12 nearest neighbors at `dot = phi/2`) as a `~2.00 b/w` vector quantizer (1-shell `120`, 2-shell `240`, and 2-shell+zero `241` with calibrated `chi_4` Lloyd-Max radii, quantized to `int8` LUTs) against:
- `Scalar Ternary {-1, 0, +1}`, `Scalar Int2-Sym`, `Scalar Int2-Lloyd` (1D Gaussian Max-Lloyd), and `Scalar Int4-Sym` (4-bit ceiling)
- `Random S^3 240` (2-shell, 120 Haar-random directions — direct symmetry control)
- `D_4` lattice ball (`||x||^2 <= 8`, `169` exact integer points `1 + 24 + 24 + 96 + 24` — densest 4D sphere-packing steelman)

Reports `eff b/w` (including `fp16`-rounded per-group scales at `G ∈ {32, 128}`), `W SQNR`, `Y SQNR` (`1024 x 1024` GEMV with `int8` activations), across Gaussian `N(0, 1)`, Student-`t` (`df = 3`), and Sparse-Laplace (`50%` exact zero), plus single-core `1024 x 1024` GEMV timing giving all 2-bit quantizers the same pure-integer 0-mul precomputed `T`-LUT inner loop (alongside `FP32`, `Int4`, and `2I-240` gather-dot).

*(Compiled and verified via `--verify` on Linux `gcc 13.3.0` + `clang`; full benchmark tables pending local MacBook run.)*
