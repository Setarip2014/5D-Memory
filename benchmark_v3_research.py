#!/usr/bin/env python3
"""
Complete Research Benchmark Suite for Dodec_5d_geometric_server_v3 (v3.1):
  Test 1: Temporal XOR (Agreement vs Contradiction across turns)
  Test 2: Conjunctive Context Binding (Factor1 x Factor2 XOR)
  Test 3: True Discrete Point-Attractor Pattern Completion & Missing-Dimension Reconstruction
          (Sparse k-WTA Gardner-Margin Attractors, ZERO external memory table!)
  Test 4: Super-Dimensional Zero-Storage Novelty Detection (P = 20, 40, 60 in D = 25)
  Test 5: 500-Turn Context-Associated Memory Regression Check (Tasks A, B, C)
"""

import math
import os
import random
import struct
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V2_BIN = os.path.join(HERE, "dodec_5d_server_v2")
V3_BIN = os.path.join(HERE, "dodec_5d_server_v3")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(sum(x * x for x in a))


def normalize(a):
    n = norm(a)
    return [x / n for x in a] if n > 1e-12 else a[:]


def cos_sim(a, b):
    na, nb = norm(a), norm(b)
    return dot(a, b) / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0


def hamming64(a, b):
    return (a ^ b).bit_count()


def add_vec(a, b, wa=1.0, wb=1.0):
    return [wa * x + wb * y for x, y in zip(a, b)]


def rand_unit(rng, dim):
    return normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


def solve_linear(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            continue
        for j in range(col, n + 1):
            M[col][j] /= d
        for r in range(n):
            if r != col:
                f = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= f * M[col][j]
    return [M[i][n] for i in range(n)]


def ridge_classify_acc(X_tr, y_tr, X_te, y_te, alpha=1e-1):
    d = len(X_tr[0]) + 1
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for x, y in zip(X_tr, y_tr):
        f = x + [1.0]
        for i in range(d):
            b[i] += f[i] * y
            for j in range(d):
                A[i][j] += f[i] * f[j]
    for i in range(d - 1):
        A[i][i] += alpha
    w = solve_linear(A, b)
    correct = 0
    for x, y in zip(X_te, y_te):
        f = x + [1.0]
        pred = 1.0 if sum(w[i] * f[i] for i in range(d)) >= 0.0 else -1.0
        if pred == y:
            correct += 1
    return 100.0 * correct / len(y_te)


def compute_auroc(neg_scores, pos_scores):
    wins = 0.0
    total = len(neg_scores) * len(pos_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def eval_ranks(scores, target_idx):
    target_score = scores[target_idx]
    rank = 1 + sum(1 for i, s in enumerate(scores) if i != target_idx and s > target_score)
    return (1 if rank == 1 else 0), (1 if rank <= 5 else 0), 1.0 / rank


class MultiEMA:
    def __init__(self, dim=25, leaks=(0.88, 0.45, 0.20, 0.08)):
        self.dim = dim
        self.leaks = leaks
        self.reset()

    def reset(self):
        self.bands = [[0.0] * self.dim for _ in self.leaks]

    def process(self, vec):
        for b, a in enumerate(self.leaks):
            self.bands[b] = [(1.0 - a) * s + a * x for s, x in zip(self.bands[b], vec)]
        out = []
        for b in self.bands:
            out.extend(b)
        return out


class V2Client:
    def __init__(self, dim=25, out_dim=128):
        self.dim = dim
        self.proc = subprocess.Popen(
            [V2_BIN, "--steps", "2", "--input-dim", str(dim), "--output-dim", str(out_dim),
             "--seed", "42", "--state", "/tmp/no_v2_res.bin", "--quiet"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        assert self.proc.stdout.readline().decode().strip() == "DODEC_5D_GEOMETRIC_READY"

    def process(self, vec):
        self.proc.stdin.write(b"PROCESS\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        fp = struct.unpack("<Q", self.proc.stdout.read(8))[0]
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        out = list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))
        return fp, out

    def reset(self):
        self.proc.stdin.write(b"RESET\n"); self.proc.stdin.flush(); self.proc.stdout.read(1)

    def close(self):
        self.proc.kill()


class V3Client:
    def __init__(self, dim=25, out_dim=128, lr=0.85):
        self.dim = dim
        self.proc = subprocess.Popen(
            [V3_BIN, "--steps", "2", "--input-dim", str(dim), "--output-dim", str(out_dim),
             "--seed", "42", "--lr", str(lr), "--state", "/tmp/no_v3_res.bin", "--quiet"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        assert self.proc.stdout.readline().decode().strip() == "DODEC_5D_PLASTIC_V3_READY"

    def _read_vec(self):
        fp = struct.unpack("<Q", self.proc.stdout.read(8))[0]
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        out = list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))
        return fp, out

    def _read_plain_vec(self):
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        return list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))

    def process(self, vec):
        self.proc.stdin.write(b"PROCESS\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        return self._read_vec()

    def probe(self, vec):
        self.proc.stdin.write(b"PROBE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        return self._read_vec()

    def probe_cue(self, vec):
        self.proc.stdin.write(b"PROBE_CUE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        return self._read_vec()

    def consolidate(self, vec):
        self.proc.stdin.write(b"CONSOLIDATE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        surp = struct.unpack("<f", self.proc.stdout.read(4))[0]
        fp, out = self._read_vec()
        return surp, fp, out

    def probe_sparse(self, vec):
        self.proc.stdin.write(b"PROBE_SPARSE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        fp, out = self._read_vec()
        recon = self._read_plain_vec()
        return fp, out, recon

    def recall_attractor(self, vec):
        self.proc.stdin.write(b"RECALL_ATTRACTOR\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        energy = struct.unpack("<f", self.proc.stdout.read(4))[0]
        fp, out = self._read_vec()
        recon = self._read_plain_vec()
        return energy, fp, out, recon

    def surprise(self, vec):
        self.proc.stdin.write(b"SURPRISE\n" + struct.pack(f"<{self.dim}f", *vec))
        self.proc.stdin.flush()
        return struct.unpack("<f", self.proc.stdout.read(4))[0]

    def reset(self):
        self.proc.stdin.write(b"RESET\n"); self.proc.stdin.flush(); self.proc.stdout.read(1)

    def reset_all(self):
        self.proc.stdin.write(b"RESET_ALL\n"); self.proc.stdin.flush(); self.proc.stdout.read(1)

    def close(self):
        self.proc.kill()


def main():
    DIM = 25
    rng = random.Random(777)

    v2 = V2Client(dim=DIM, out_dim=128)
    v3 = V3Client(dim=DIM, out_dim=128, lr=0.85)
    ema = MultiEMA(dim=DIM)

    print("==========================================================================")
    print("  V3.1 COMPLETE RESEARCH BENCHMARK SUITE")
    print("==========================================================================")

    # ------------------------------------------------------------------
    # TEST 1: Temporal XOR
    # ------------------------------------------------------------------
    N_XOR = 400
    topic_bank = [rand_unit(rng, DIM) for _ in range(4)]
    X_raw, X_ema, X_v2, X_v3, Y_xor = [], [], [], [], []
    for i in range(N_XOR):
        u = topic_bank[i % len(topic_bank)]
        s = 1.0 if rng.random() < 0.5 else -1.0
        y = 1.0 if i % 2 == 0 else -1.0
        t1 = normalize(add_vec([s * x for x in u], rand_unit(rng, DIM), 0.92, 0.25))
        t2 = normalize(add_vec([(y * s) * x for x in u], rand_unit(rng, DIM), 0.92, 0.25))

        ema.reset(); v2.reset(); v3.reset()
        ema.process(t1); o_ema = ema.process(t2)
        v2.process(t1); _, o_v2 = v2.process(t2)
        v3.process(t1); _, o_v3 = v3.process(t2)

        X_raw.append(t2); X_ema.append(o_ema); X_v2.append(o_v2); X_v3.append(o_v3); Y_xor.append(y)

    tr = 250
    print("\n--------------------------------------------------------------------------")
    print("  TEST 1: Temporal XOR (Agreement vs Flip across turns, linear readout)")
    print("--------------------------------------------------------------------------")
    print(f"  Stateless Embedding (25D)      : {ridge_classify_acc(X_raw[:tr], Y_xor[:tr], X_raw[tr:], Y_xor[tr:]):5.1f}%")
    print(f"  Linear Multi-EMA (100D)        : {ridge_classify_acc(X_ema[:tr], Y_xor[:tr], X_ema[tr:], Y_xor[tr:]):5.1f}%")
    print(f"  v2 Fixed Dodec (128D, no bind) : {ridge_classify_acc(X_v2[:tr], Y_xor[:tr], X_v2[tr:], Y_xor[tr:]):5.1f}%")
    print(f"  v3.1 Bilinear Dodec (128D)     : {ridge_classify_acc(X_v3[:tr], Y_xor[:tr], X_v3[tr:], Y_xor[tr:]):5.1f}%")

    # ------------------------------------------------------------------
    # TEST 2: Conjunctive Context Binding (Factor1 x Factor2 XOR)
    # ------------------------------------------------------------------
    u1 = rand_unit(rng, DIM)
    u2_raw = rand_unit(rng, DIM)
    proj = dot(u2_raw, u1)
    u2 = normalize([u2_raw[k] - proj * u1[k] for k in range(DIM)])

    X2_raw, X2_ema, X2_v2, X2_v3, Y2 = [], [], [], [], []
    for i in range(N_XOR):
        s1 = 1.0 if rng.random() < 0.5 else -1.0
        s2 = 1.0 if rng.random() < 0.5 else -1.0
        y = s1 * s2
        vec = normalize(add_vec(
            add_vec([s1 * x for x in u1], [s2 * x for x in u2], 0.7, 0.7),
            rand_unit(rng, DIM), 1.0, 0.25
        ))
        ema.reset(); v2.reset(); v3.reset()
        X2_raw.append(vec); X2_ema.append(ema.process(vec))
        X2_v2.append(v2.process(vec)[1]); X2_v3.append(v3.process(vec)[1]); Y2.append(y)

    print("\n--------------------------------------------------------------------------")
    print("  TEST 2: Conjunctive Context Binding (Factor1 x Factor2 XOR)")
    print("--------------------------------------------------------------------------")
    print(f"  Stateless Embedding (25D)      : {ridge_classify_acc(X2_raw[:tr], Y2[:tr], X2_raw[tr:], Y2[tr:]):5.1f}%")
    print(f"  Linear Multi-EMA (100D)        : {ridge_classify_acc(X2_ema[:tr], Y2[:tr], X2_ema[tr:], Y2[tr:]):5.1f}%")
    print(f"  v2 Fixed Dodec (128D, no bind) : {ridge_classify_acc(X2_v2[:tr], Y2[:tr], X2_v2[tr:], Y2[tr:]):5.1f}%")
    print(f"  v3.1 Bilinear Dodec (128D)     : {ridge_classify_acc(X2_v3[:tr], Y2[:tr], X2_v3[tr:], Y2[tr:]):5.1f}%")

    # ------------------------------------------------------------------
    # TEST 3: True Discrete Point-Attractor Completion & Missing-Dim Reconstruction
    # ------------------------------------------------------------------
    for P in [20, 40]:
        v3.reset_all()
        patterns = [rand_unit(rng, DIM) for _ in range(P)]

        # Consolidate P patterns into v3.1 sparse k-WTA Gardner-margin synapses (4 interleaved passes)
        t0 = time.perf_counter()
        for _pass in range(4):
            order = list(range(P))
            rng.shuffle(order)
            for idx in order:
                v3.consolidate(patterns[idx])
        t_cons = (time.perf_counter() - t0) * 1000.0 / (4 * P)

        # Record clean sparse basins after consolidation
        clean_fp, clean_s = [], []
        for p in patterns:
            fp, s_out, _ = v3.probe_sparse(p)
            clean_fp.append(fp); clean_s.append(s_out)

        print("\n--------------------------------------------------------------------------")
        print(f"  TEST 3 (P={P} Basins): Discrete Sparse k-WTA Point-Attractor Completion")
        print(f"          ZERO external memory table! Consolidate: {t_cons:.2f} ms/op")
        print("--------------------------------------------------------------------------")

        modes = [
            ("65% Masked Cue (16/25 zeroed)", lambda p: [p[k] if k < 9 else 0.0 for k in range(DIM)], True),
            ("Heavy Noise (SNR ~0dB, s=0.90)", lambda p: normalize(add_vec(p, rand_unit(rng, DIM), 0.70, 0.70)), False),
            ("Extreme Noise (s=1.20)", lambda p: normalize(add_vec(p, rand_unit(rng, DIM), 0.55, 0.85)), False),
        ]
        for mode_name, corrupt_fn, is_masked in modes:
            cb, ca, hb, ha = [], [], [], []
            exact_snap_b, exact_snap_a = 0, 0
            fp_top1_b, fp_top1_a = 0, 0
            in_cos_raw, in_cos_rec = [], []
            miss_cos_rec = []
            trials = 0
            t_rec = 0.0

            for idx, p in enumerate(patterns):
                n_rep = 3 if P == 20 else 2
                for _ in range(n_rep):
                    trials += 1
                    noisy = corrupt_fn(p)
                    in_cos_raw.append(cos_sim(noisy, p))

                    # Pre-relaxation sparse cue
                    fp_b, s_b, _ = v3.probe_sparse(noisy)
                    cb.append(cos_sim(s_b, clean_s[idx]))
                    h_b = hamming64(fp_b, clean_fp[idx])
                    hb.append(h_b)
                    if h_b == 0:
                        exact_snap_b += 1
                    if min(range(P), key=lambda j: hamming64(fp_b, clean_fp[j])) == idx:
                        fp_top1_b += 1

                    # Post-relaxation autonomous k-WTA Gardner attractor snap + input reconstruction!
                    t1 = time.perf_counter()
                    _, fp_a, s_a, recon_a = v3.recall_attractor(noisy)
                    t_rec += (time.perf_counter() - t1) * 1000.0
                    ca.append(cos_sim(s_a, clean_s[idx]))
                    h_a = hamming64(fp_a, clean_fp[idx])
                    ha.append(h_a)
                    if h_a == 0:
                        exact_snap_a += 1
                    if min(range(P), key=lambda j: hamming64(fp_a, clean_fp[j])) == idx:
                        fp_top1_a += 1

                    in_cos_rec.append(cos_sim(recon_a, p))
                    if is_masked:
                        miss_cos_rec.append(cos_sim(recon_a[9:], p[9:]))

            print(f"\n  [{mode_name}] (recall: {t_rec/trials:.2f} ms)")
            print(f"    Sparse Basin Cosine       : {sum(cb)/trials:.4f} (pre)  -->  {sum(ca)/trials:.4f} (post)  [delta = {(sum(ca)-sum(cb))/trials:+.4f}]")
            print(f"    64-bit basin_fp Hamming   : {sum(hb)/trials:5.2f}  (pre)  -->  {sum(ha)/trials:5.2f}  (post)  [exact 0-bit snap: {100*exact_snap_b/trials:4.1f}% -> {100*exact_snap_a/trials:5.1f}%]")
            print(f"    64-bit basin_fp Top-1 Acc : {100*fp_top1_b/trials:5.1f}% (pre)  -->  {100*fp_top1_a/trials:5.1f}% (post)")
            print(f"    Input Recon Cosine (full) : {sum(in_cos_raw)/trials:.4f} (raw)  -->  {sum(in_cos_rec)/trials:.4f} (v3.1 in-weight recon)")
            if is_masked:
                print(f"    MISSING 16/25 Dims Cosine : 0.0000 (raw/EMA) -->  {sum(miss_cos_rec)/trials:.4f} (v3.1 hallucinated from weights!)")

    # ------------------------------------------------------------------
    # TEST 4: Super-Dimensional Zero-Storage Novelty Detection (P = 20, 40, 60 in D = 25)
    # ------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------")
    print("  TEST 4: Super-Dimensional Zero-Storage Novelty Detection (D = 25)")
    print("          (Linear subspace in R^25 is mathematically blind once P >= 25!)")
    print("--------------------------------------------------------------------------")
    for P in [20, 40, 60]:
        v3.reset_all()
        patterns = [rand_unit(rng, DIM) for _ in range(P)]
        for _ in range(3):
            order = list(range(P)); rng.shuffle(order)
            for idx in order:
                v3.consolidate(patterns[idx])
        fam = [v3.surprise(normalize(add_vec(p, rand_unit(rng, DIM), 0.90, 0.35))) for p in patterns]
        nov = [v3.surprise(rand_unit(rng, DIM)) for _ in range(60)]
        auroc = compute_auroc(fam, nov)
        print(f"  P={P:2d} (P/D={P/DIM:.2f}x) | fam={sum(fam)/len(fam):.4f}, nov={sum(nov)/len(nov):.4f}, ratio={(sum(nov)/len(nov))/(sum(fam)/len(fam)):.2f}x | AUROC = {auroc:.4f}")

    # ------------------------------------------------------------------
    # TEST 5: 500-Turn Context Memory Regression Check (Tasks A, B, C on v3.1)
    # ------------------------------------------------------------------
    print("\n--------------------------------------------------------------------------")
    print("  TEST 5: 500-Turn Context Memory Regression Check (v3.1, 128D readout)")
    print("--------------------------------------------------------------------------")
    v3.reset_all()
    rng2 = random.Random(2026)
    N_EP, TPE = 25, 20
    topics = [rand_unit(rng2, DIM) for _ in range(N_EP)]
    ambig_phrases = [rand_unit(rng2, DIM) for _ in range(5)]
    needle_turns = {25, 65, 105, 145, 185, 225, 265, 305, 345, 385}
    ambig_plan = {((p * 5 + k) * TPE + 12): (p * 5 + k, p) for p in range(3) for k in range(5)}

    stream, needles, ambigs = [], [], []
    for t in range(N_EP * TPE):
        ep = t // TPE
        if t in needle_turns:
            nv = rand_unit(rng2, DIM)
            vec = normalize(add_vec(nv, topics[ep], 0.85, 0.35))
            needles.append((t, nv))
        elif t in ambig_plan:
            ep_i, p_idx = ambig_plan[t]
            vec = normalize(add_vec(ambig_phrases[p_idx], rand_unit(rng2, DIM), 0.96, 0.12))
            ambigs.append((t, ep_i, p_idx, ambig_phrases[p_idx]))
        else:
            vec = normalize(add_vec(topics[ep], rand_unit(rng2, DIM), 0.72, 0.55))
        stream.append(vec)

    mem_fp, mem_out = [], []
    t0 = time.perf_counter()
    for v in stream:
        fp, o = v3.process(v)
        mem_fp.append(fp); mem_out.append(o)
    t_proc = (time.perf_counter() - t0) * 1000.0 / len(stream)

    # Task A: Needle recall
    res_A = []
    for t_idx, nv in needles:
        for _ in range(5):
            q = normalize(add_vec(nv, rand_unit(rng2, DIM), 0.85, 0.48))
            _, qo = v3.probe_cue(q)
            res_A.append(eval_ranks([cos_sim(qo[:32], m[:32]) for m in mem_out], t_idx))
    # Task B: Ambiguous context disambiguation (128D + 64b fp ONLY)
    res_B, res_B_fp = [], []
    for t_idx, ep_i, p_idx, p_vec in ambigs:
        for _ in range(3):
            v3.reset()
            for _s in range(5):
                v3.process(normalize(add_vec(topics[ep_i], rand_unit(rng2, DIM), 0.72, 0.55)))
            q = normalize(add_vec(p_vec, rand_unit(rng2, DIM), 0.96, 0.12))
            qfp, qo = v3.probe(q)
            res_B.append(eval_ranks([cos_sim(qo, m) for m in mem_out], t_idx))
            res_B_fp.append(eval_ranks([-hamming64(qfp, m) for m in mem_fp], t_idx))
    # Task C: Order sensitivity A->B vs B->A
    hits_C = []
    for _ in range(30):
        A, B, Q = rand_unit(rng2, DIM), rand_unit(rng2, DIM), rand_unit(rng2, DIM)
        def run_t(seq):
            v3.reset()
            for x in seq[:-1]: v3.process(x)
            return v3.probe(seq[-1])[1]
        o1, o2 = run_t([A, A, B, Q]), run_t([B, B, A, Q])
        for target, base in [(0, [A, A, B, Q]), (1, [B, B, A, Q])]:
            oq = run_t([normalize(add_vec(x, rand_unit(rng2, DIM), 0.9, 0.35)) for x in base])
            hits_C.append(1 if (cos_sim(oq, o1) > cos_sim(oq, o2)) == (target == 0) else 0)

    print(f"  Latency (PROCESS, steps=2)       : {t_proc:.2f} ms/turn")
    print(f"  Task A (115-475 Turn Needle)     : R@1={100*sum(x[0] for x in res_A)/len(res_A):5.1f}%  R@5={100*sum(x[1] for x in res_A)/len(res_A):5.1f}%  MRR={sum(x[2] for x in res_A)/len(res_A):.4f}")
    print(f"  Task B (Ambiguous Context, 128D) : R@1={100*sum(x[0] for x in res_B)/len(res_B):5.1f}%  R@5={100*sum(x[1] for x in res_B)/len(res_B):5.1f}%  MRR={sum(x[2] for x in res_B)/len(res_B):.4f}")
    print(f"  Task B (Ambiguous, 64b fp ONLY)  : R@1={100*sum(x[0] for x in res_B_fp)/len(res_B_fp):5.1f}%  R@5={100*sum(x[1] for x in res_B_fp)/len(res_B_fp):5.1f}%  MRR={sum(x[2] for x in res_B_fp)/len(res_B_fp):.4f}")
    print(f"  Task C (Order A->B vs B->A)      : Acc={100*sum(hits_C)/len(hits_C):5.1f}%")

    v2.close(); v3.close()


if __name__ == "__main__":
    main()
