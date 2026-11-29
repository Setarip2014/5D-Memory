#!/usr/bin/env python3
"""
Steelman Controls Benchmark (Directly Testing Every Critique from Blind Peer Review)
====================================================================================
Tests all 6 steelman controls honestly, head-to-head, with zero cherry-picking:

  Control 1: 5D Lattice vs. NO Lattice across 10 independent seeds (42..51)
  Control 2: Streaming Replay PAST Eviction (P=40, 100, 200 vs 64-slot hippo_replay)
             + Trivial 8 KB Direct Bitset 1-NN Baseline + Zero-Buffer Storkey
  Control 3: Equal-RAM (512 KiB) Novelty Detection: Raw Vector 1-NN Buffer vs. W_pc
             at D=384 across P=40, 200, 600 (past 341-vector buffer capacity)
  Control 4: Nonlinear Temporal & Conjunctive XOR vs. 10-Line Random Bilinear Sketch
             (at matched 128D readout, reporting both accuracy and ms/step)
  Control 5: Real-English 500-Turn Exp 4 with COMPRESSED Linear Multi-EMA at
             strictly equal byte budgets: 128D (512 B) and 64-bit LSH (8 B)
  Control 6: 3D Spherical SO(3) Showdown:
             Regular Dodecahedron (20v) vs.
             Fibonacci-20 (True Angle-Binned Pairs + 5-NN) vs.
             Thomson-20 (Coulomb-Optimal 20 Points, Angle-Binned) vs.
             Spherical Harmonics L=0..4 (Power Spectrum + S^2 Bispectrum) on Dodec-20 vs.
             Spherical Harmonics L=0..4 (Power Spectrum + S^2 Bispectrum) on Fibonacci-20
"""

import math
import os
import random
import statistics
import time

import numpy as np

from benchmark_ablations_and_scaling import (
    V3Client,
    TextEmbedder384,
    build_real_english_500_turn_corpus,
    ridge_classify_acc,
    rand_unit,
    add_vec,
    normalize,
    dot,
    hamming64,
    compute_auroc,
    eval_ranks,
)
from benchmark_3d_spherical_dodec import (
    build_dodec_graph,
    rand_so3_matrix,
    axis_angle_matrix,
    mat3_mul_vec,
    v3_dot,
    v3_unit,
    sample_motif,
)

HERE = os.path.dirname(os.path.abspath(__file__))


def make_temporal_xor_data(client: V3Client, n: int, seed: int):
    rng = random.Random(seed)
    tbank = [rand_unit(rng, 25) for _ in range(4)]
    X, y = [], []
    for i in range(n):
        u = tbank[i % 4]
        pol = 1.0 if rng.random() < 0.5 else -1.0
        lbl = 1.0 if i % 2 == 0 else -1.0
        x1 = normalize(add_vec([pol * x for x in u], rand_unit(rng, 25), 0.92, 0.25))
        x2 = normalize(add_vec([(lbl * pol) * x for x in u], rand_unit(rng, 25), 0.92, 0.25))
        client.reset()
        client.process(x1)
        _, out = client.process(x2)
        X.append(out)
        y.append(lbl)
    return X, y


def make_conjunctive_xor_data(client: V3Client, n: int, seed: int):
    rng = random.Random(seed)
    u1 = rand_unit(rng, 25)
    u2r = rand_unit(rng, 25)
    pr = dot(u2r, u1)
    u2 = normalize([u2r[k] - pr * u1[k] for k in range(25)])
    X, y = [], []
    for _ in range(n):
        s1 = 1.0 if rng.random() < 0.5 else -1.0
        s2 = 1.0 if rng.random() < 0.5 else -1.0
        v = normalize(add_vec(add_vec([s1 * x for x in u1], [s2 * x for x in u2], 0.7, 0.7), rand_unit(rng, 25), 1.0, 0.25))
        client.reset()
        _, out = client.process(v)
        X.append(out)
        y.append(s1 * s2)
    return X, y


# =====================================================================
#  CONTROL 1: 10-SEED 5D LATTICE VS. NO LATTICE
# =====================================================================
def run_control_1_lattice_10seeds():
    print("\n========================================================================================")
    print("  CONTROL 1: 5D LATTICE vs. NO LATTICE (10 Independent Seeds: 42..51)")
    print("========================================================================================")
    seeds = list(range(42, 52))
    results = {"5d": [], "none": []}

    for lat in ("5d", "none"):
        for sd in seeds:
            c = V3Client(dim=25, out_dim=128, seed=sd, poly="dodec", lattice=lat)
            try:
                c.reset_all()
                tx, ty = make_temporal_xor_data(c, 300, seed=100 + sd)
                t_xor = ridge_classify_acc(tx[:200], ty[:200], tx[200:], ty[200:])

                c.reset_all()
                cx, cy = make_conjunctive_xor_data(c, 300, seed=300 + sd)
                c_xor = ridge_classify_acc(cx[:200], cy[:200], cx[200:], cy[200:])

                rng = random.Random(500 + sd)
                pats = [rand_unit(rng, 25) for _ in range(20)]
                c.reset_all()
                for _ in range(4):
                    order = list(range(20))
                    rng.shuffle(order)
                    for i in order:
                        c.consolidate(pats[i], streaming=False)
                clean_fps = [c.probe_sparse(p)[0] for p in pats]
                snaps = 0
                for i, p in enumerate(pats):
                    masked = [p[d] if d < 9 else 0.0 for d in range(25)]
                    _, fp_after, _, _ = c.recall_attractor(masked)
                    if hamming64(fp_after, clean_fps[i]) == 0:
                        snaps += 1
                snap_pct = 100.0 * snaps / 20.0

                c.reset_all()
                pats40 = [rand_unit(rng, 25) for _ in range(40)]
                for _ in range(3):
                    order = list(range(40))
                    rng.shuffle(order)
                    for i in order:
                        c.consolidate(pats40[i], streaming=False)
                fam_s = [c.surprise(normalize(add_vec(p, rand_unit(rng, 25), 0.90, 0.35))) for p in pats40]
                nov_s = [c.surprise(rand_unit(rng, 25)) for _ in range(50)]
                nov_auc = compute_auroc(fam_s, nov_s)

                results[lat].append((t_xor, c_xor, snap_pct, nov_auc))
            finally:
                c.close()

    names = ["Temporal XOR (%)", "Conjunctive XOR (%)", "65%-Masked 0-bit Snap (%)", "Novelty AUROC (P=40)"]
    print(f"  {'Metric (10 seeds)':28s} | {'5D Lattice':>16s} | {'NO Lattice':>16s} | {'Diff (5D-None)':>15s} | {'5D Wins':>9s}")
    print("  " + "-" * 96)
    for k, name in enumerate(names):
        a = [r[k] for r in results["5d"]]
        b = [r[k] for r in results["none"]]
        diffs = [x - y for x, y in zip(a, b)]
        wins = sum(1 for d in diffs if d > 1e-6)
        ties = sum(1 for d in diffs if abs(d) <= 1e-6)
        if k == 3:
            print(f"  {name:28s} | {statistics.mean(a):.4f} ± {statistics.stdev(a):.4f} | "
                  f"{statistics.mean(b):.4f} ± {statistics.stdev(b):.4f} | "
                  f"{statistics.mean(diffs):+.4f} ± {statistics.stdev(diffs):.4f} | {wins}/10 ({ties}t)")
        else:
            print(f"  {name:28s} | {statistics.mean(a):6.2f} ± {statistics.stdev(a):5.2f}  | "
                  f"{statistics.mean(b):6.2f} ± {statistics.stdev(b):5.2f}  | "
                  f"{statistics.mean(diffs):+6.2f} ± {statistics.stdev(diffs):5.2f}  | {wins}/10 ({ties}t)")


# =====================================================================
#  CONTROL 2: STREAMING REPLAY PAST EVICTION (P=40, 100, 200) + 8 KB 1-NN
# =====================================================================
def run_control_2_replay_eviction():
    print("\n========================================================================================")
    print("  CONTROL 2: REPLAY PAST EVICTION (P=40, 100, 200 vs 64-Slot hippo_replay & 8 KB 1-NN)")
    print("========================================================================================")
    print("  Each stream is strictly 1-pass; tested with 0 dB noisy probes (1.0*p + 0.90*unit_noise) on D=25.")
    print(f"  {'P':>4s} | {'Rule / Baseline':30s} | {'All 0-bit':>9s} | {'Old25% 0b':>9s} | {'New25% 0b':>9s} | {'All Top-1':>9s} | {'Old25% T1':>9s}")
    print("  " + "-" * 96)

    for P in (40, 100, 200):
        rng = random.Random(700 + P)
        pats = [rand_unit(rng, 25) for _ in range(P)]
        probes = [normalize(add_vec(p, rand_unit(rng, 25), 1.0, 0.90)) for p in pats]
        q25 = P // 4

        for rule, label in [
            ("hippo_replay", "v3.2 hippo_replay (64-slot 8KB)"),
            ("storkey1",     "v3.2 storkey1 (0-buffer)"),
        ]:
            c = V3Client(dim=25, out_dim=128, seed=42, stream_rule=rule)
            try:
                c.reset_all()
                for p in pats:
                    c.consolidate(p, streaming=True)
                clean_fps = [c.probe_sparse(p)[0] for p in pats]
                z_all = z_old = z_new = t_all = t_old = 0
                for i, pr in enumerate(probes):
                    _, fp_after, _, _ = c.recall_attractor(pr)
                    dists = [hamming64(fp_after, cf) for cf in clean_fps]
                    is_zero = (dists[i] == 0)
                    best_d = min(dists)
                    is_top1 = (dists[i] == best_d and dists.count(best_d) == 1)
                    if is_zero:
                        z_all += 1
                        if i < q25: z_old += 1
                        if i >= P - q25: z_new += 1
                    if is_top1:
                        t_all += 1
                        if i < q25: t_old += 1
                print(f"  {P:4d} | {label:30s} | {100*z_all/P:8.1f}% | {100*z_old/q25:8.1f}% | "
                      f"{100*z_new/q25:8.1f}% | {100*t_all/P:8.1f}% | {100*t_old/q25:8.1f}%")
            finally:
                c.close()

        # Trivial 8 KB Direct Bitset 1-NN Baseline (64-slot FIFO of 1024-bit = 128B codes!)
        np_rng = np.random.default_rng(42)
        R_proj = np_rng.standard_normal((25, 1024)).astype(np.float32)
        P_arr = np.array(pats, dtype=np.float32)
        Q_arr = np.array(probes, dtype=np.float32)
        codes_all = (P_arr @ R_proj) > 0
        q_codes = (Q_arr @ R_proj) > 0
        ring_start = max(0, P - 64)
        ring_codes = codes_all[ring_start:]
        ring_ids = list(range(ring_start, P))

        z_all = z_old = z_new = t_all = t_old = 0
        for i in range(P):
            hd = np.sum(ring_codes != q_codes[i], axis=1)
            pred_id = ring_ids[int(np.argmin(hd))]
            if pred_id == i:
                z_all += 1; t_all += 1
                if i < q25: z_old += 1; t_old += 1
                if i >= P - q25: z_new += 1
        print(f"  {P:4d} | {'Trivial 8KB Bitset 1-NN (FIFO)':30s} | {100*z_all/P:8.1f}% | {100*z_old/q25:8.1f}% | "
              f"{100*z_new/q25:8.1f}% | {100*t_all/P:8.1f}% | {100*t_old/q25:8.1f}%")
        print("  " + "-" * 96)


# =====================================================================
#  CONTROL 3: EQUAL-RAM (512 KiB) NOVELTY: RAW 1-NN BUFFER VS. W_pc (D=384)
# =====================================================================
def run_control_3_equal_ram_novelty():
    print("\n========================================================================================")
    print("  CONTROL 3: EQUAL-RAM (512 KiB) NOVELTY AT D=384: RAW 1-NN RING BUFFER vs. W_pc")
    print("  (W_pc = 1024*128*4 B = 512 KiB; 512 KiB raw float32 buffer holds 341 x 384D vectors)")
    print("========================================================================================")
    print(f"  {'P':>5s} | {'Method (512 KiB Budget)':32s} | {'All AUROC':>10s} | {'Oldest-25% AUROC':>16s} | {'Query ms':>9s}")
    print("  " + "-" * 84)

    for P in (40, 200, 600):
        np_rng = np.random.default_rng(900 + P)
        seen = np_rng.standard_normal((P, 384)).astype(np.float32)
        seen /= np.linalg.norm(seen, axis=1, keepdims=True)
        noise = np_rng.standard_normal((P, 384)).astype(np.float32)
        noise /= np.linalg.norm(noise, axis=1, keepdims=True)
        seen_q = 0.78 * seen + 0.625 * noise
        seen_q /= np.linalg.norm(seen_q, axis=1, keepdims=True)

        novel = np_rng.standard_normal((100, 384)).astype(np.float32)
        novel /= np.linalg.norm(novel, axis=1, keepdims=True)

        # 1) Equal-RAM 512 KiB Raw Vector Ring Buffer (max 341 vectors) + Exact Cosine 1-NN
        ring = seen[max(0, P - 341):]
        t0 = time.perf_counter()
        fam_scores_knn = (-np.max(seen_q @ ring.T, axis=1)).tolist()
        nov_scores_knn = (-np.max(novel @ ring.T, axis=1)).tolist()
        q_ms_knn = (time.perf_counter() - t0) * 1000.0 / (P + 100)
        auc_all_knn = compute_auroc(fam_scores_knn, nov_scores_knn)
        auc_old_knn = compute_auroc(fam_scores_knn[: P // 4], nov_scores_knn)
        print(f"  {P:5d} | {'Raw 512 KiB Ring Buffer (1-NN)':32s} | {auc_all_knn:10.4f} | {auc_old_knn:16.4f} | {q_ms_knn:8.4f}")

        # 2) 5D-Memory v3.2 W_pc (512 KiB fixed synaptic matrix, 1-pass streaming!)
        c = V3Client(dim=384, out_dim=128, seed=42, stream_rule="storkey1")
        try:
            c.reset_all()
            for i in range(P):
                c.consolidate(seen[i].tolist(), streaming=True)
            t0 = time.perf_counter()
            fam_scores_pc = [c.surprise(seen_q[i].tolist()) for i in range(P)]
            nov_scores_pc = [c.surprise(novel[i].tolist()) for i in range(100)]
            q_ms_pc = (time.perf_counter() - t0) * 1000.0 / (P + 100)
            auc_all_pc = compute_auroc(fam_scores_pc, nov_scores_pc)
            auc_old_pc = compute_auroc(fam_scores_pc[: P // 4], nov_scores_pc)
            print(f"  {P:5d} | {'5D-Memory v3.2 W_pc (512 KiB)':32s} | {auc_all_pc:10.4f} | {auc_old_pc:16.4f} | {q_ms_pc:8.4f}")
        finally:
            c.close()
        print("  " + "-" * 84)


# =====================================================================
#  CONTROL 4: NONLINEAR XOR vs. 10-LINE RANDOM BILINEAR SKETCH (128D)
# =====================================================================
def run_control_4_random_bilinear_xor():
    print("\n========================================================================================")
    print("  CONTROL 4: TEMPORAL & CONJUNCTIVE XOR: 5D-MEMORY v3.2 vs. 10-LINE RANDOM BILINEAR SKETCH")
    print("========================================================================================")
    seeds = [42, 43, 44, 45, 46]
    v3_tx, v3_cx, rb_tx, rb_cx = [], [], [], []
    v3_ms_list, rb_ms_list = [], []

    for sd in seeds:
        c = V3Client(dim=25, out_dim=128, seed=sd)
        try:
            t0 = time.perf_counter()
            c.reset_all()
            tx, ty = make_temporal_xor_data(c, 300, seed=100 + sd)
            v3_ms_list.append((time.perf_counter() - t0) * 1000.0 / (300 * 2))
            v3_tx.append(ridge_classify_acc(tx[:200], ty[:200], tx[200:], ty[200:]))

            c.reset_all()
            cx, cy = make_conjunctive_xor_data(c, 300, seed=300 + sd)
            v3_cx.append(ridge_classify_acc(cx[:200], cy[:200], cx[200:], cy[200:]))
        finally:
            c.close()

        np_rng = np.random.default_rng(sd)
        A = (np_rng.standard_normal((128, 25)) / math.sqrt(25)).astype(np.float32)
        B = (np_rng.standard_normal((128, 25)) / math.sqrt(25)).astype(np.float32)

        def make_rb_temporal(n, s):
            rng = random.Random(s)
            tbank = [rand_unit(rng, 25) for _ in range(4)]
            X, y = [], []
            for i in range(n):
                u = tbank[i % 4]
                pol = 1.0 if rng.random() < 0.5 else -1.0
                lbl = 1.0 if i % 2 == 0 else -1.0
                x1 = np.array(normalize(add_vec([pol * x for x in u], rand_unit(rng, 25), 0.92, 0.25)), dtype=np.float32)
                x2 = np.array(normalize(add_vec([(lbl * pol) * x for x in u], rand_unit(rng, 25), 0.92, 0.25)), dtype=np.float32)
                feat = np.tanh(A @ x2) * np.tanh(B @ x1)
                X.append(feat.tolist())
                y.append(lbl)
            return X, y

        def make_rb_conjunctive(n, s):
            rng = random.Random(s)
            u1 = rand_unit(rng, 25)
            u2r = rand_unit(rng, 25)
            pr = dot(u2r, u1)
            u2 = normalize([u2r[k] - pr * u1[k] for k in range(25)])
            X, y = [], []
            for _ in range(n):
                s1 = 1.0 if rng.random() < 0.5 else -1.0
                s2 = 1.0 if rng.random() < 0.5 else -1.0
                v = np.array(normalize(add_vec(add_vec([s1 * x for x in u1], [s2 * x for x in u2], 0.7, 0.7), rand_unit(rng, 25), 1.0, 0.25)), dtype=np.float32)
                feat = np.tanh(A @ v) * np.tanh(B @ v)
                X.append(feat.tolist())
                y.append(s1 * s2)
            return X, y

        t0 = time.perf_counter()
        rx, ry = make_rb_temporal(300, 100 + sd)
        rb_ms_list.append((time.perf_counter() - t0) * 1000.0 / 300)
        rb_tx.append(ridge_classify_acc(rx[:200], ry[:200], rx[200:], ry[200:]))

        rc, rcy = make_rb_conjunctive(300, 300 + sd)
        rb_cx.append(ridge_classify_acc(rc[:200], rcy[:200], rc[200:], rcy[200:]))

    print(f"  {'Model (128D Readout, 5 seeds)':34s} | {'Temporal XOR':>15s} | {'Conjunctive XOR':>15s} | {'ms/step':>9s}")
    print("  " + "-" * 82)
    print(f"  {'5D-Memory v3.2 (C++ 1024-node)':34s} | {statistics.mean(v3_tx):6.2f} ± {statistics.stdev(v3_tx):4.2f}% | "
          f"{statistics.mean(v3_cx):6.2f} ± {statistics.stdev(v3_cx):4.2f}% | {statistics.mean(v3_ms_list):8.3f}")
    print(f"  {'10-Line Random Bilinear Sketch':34s} | {statistics.mean(rb_tx):6.2f} ± {statistics.stdev(rb_tx):4.2f}% | "
          f"{statistics.mean(rb_cx):6.2f} ± {statistics.stdev(rb_cx):4.2f}% | {statistics.mean(rb_ms_list):8.3f}")


# =====================================================================
#  CONTROL 5: COMPRESSED LINEAR MULTI-EMA (512 B & 8 B) ON REAL-ENGLISH 500T
# =====================================================================
def run_control_5_compressed_ema():
    print("\n========================================================================================")
    print("  CONTROL 5: REAL-ENGLISH 500-TURN EXP 4 — COMPRESSED LINEAR EMA AT EQUAL BYTES!")
    print("========================================================================================")
    DIM = 384
    emb = TextEmbedder384(dim=DIM)
    turns, episodes, _, ambigs = build_real_english_500_turn_corpus()
    vecs = [np.array(emb.embed(t), dtype=np.float32) for t in turns]

    alphas = (0.88, 0.45, 0.20, 0.08)
    np_rng = np.random.default_rng(42)
    R128 = (np_rng.standard_normal((1536, 128)) / math.sqrt(1536)).astype(np.float32)
    R64 = np_rng.standard_normal((1536, 64)).astype(np.float32)

    def pack64(bits_bool):
        val = 0
        for b, flag in enumerate(bits_bool):
            if flag:
                val |= (1 << b)
        return val

    ema_bands = [np.zeros(DIM, dtype=np.float32) for _ in alphas]
    mem_ema_full, mem_ema_128, mem_ema_64b = [], [], []
    mem_v3_ctx, mem_v3_fp = [], []

    v3 = V3Client(dim=DIM, out_dim=128, seed=42)
    try:
        for v in vecs:
            for b, a in enumerate(alphas):
                ema_bands[b] = (1.0 - a) * ema_bands[b] + a * v
            cat = np.concatenate(ema_bands)
            mem_ema_full.append(cat.copy())
            mem_ema_128.append((cat @ R128).copy())
            mem_ema_64b.append(pack64((cat @ R64) > 0))
            fp, o = v3.process(v.tolist())
            mem_v3_ctx.append(np.array(o, dtype=np.float32))
            mem_v3_fp.append(fp)

        q_ema_full, q_ema_128, q_ema_64b, q_v3_ctx, q_v3_fp = [], [], [], [], []
        for t_idx, ep_i, p_idx, utt in ambigs:
            _, sents = episodes[ep_i]
            ema_b = [np.zeros(DIM, dtype=np.float32) for _ in alphas]
            v3.reset()
            for k in range(5):
                cv = np.array(emb.embed(sents[(k * 2 + 1) % len(sents)]), dtype=np.float32)
                for b, a in enumerate(alphas):
                    ema_b[b] = (1.0 - a) * ema_b[b] + a * cv
                v3.process(cv.tolist())
            qv = np.array(emb.embed(utt), dtype=np.float32)
            p_cat = np.concatenate([(1.0 - a) * ema_b[b] + a * qv for b, a in enumerate(alphas)])
            qfp, qo = v3.probe(qv.tolist())

            q_ema_full.append((p_cat, t_idx))
            q_ema_128.append((p_cat @ R128, t_idx))
            q_ema_64b.append((pack64((p_cat @ R64) > 0), t_idx))
            q_v3_ctx.append((np.array(qo, dtype=np.float32), t_idx))
            q_v3_fp.append((qfp, t_idx))
    finally:
        v3.close()

    def score_cos(mem_list, q_list):
        M = np.stack(mem_list)
        M = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-8)
        r1s, r5s, mrrs = [], [], []
        for qv, target_t in q_list:
            qn = qv / (np.linalg.norm(qv) + 1e-8)
            r1, r5, mrr = eval_ranks((M @ qn).tolist(), target_t)
            r1s.append(r1); r5s.append(r5); mrrs.append(mrr)
        return 100*sum(r1s)/len(r1s), 100*sum(r5s)/len(r5s), sum(mrrs)/len(mrrs)

    def score_ham(mem_fps, q_list):
        r1s, r5s, mrrs = [], [], []
        for qfp, target_t in q_list:
            r1, r5, mrr = eval_ranks([-hamming64(qfp, mfp) for mfp in mem_fps], target_t)
            r1s.append(r1); r5s.append(r5); mrrs.append(mrr)
        return 100*sum(r1s)/len(r1s), 100*sum(r5s)/len(r5s), sum(mrrs)/len(mrrs)

    rows = [
        ("Linear Multi-EMA Full (1536D)",     "6,144 B", score_cos(mem_ema_full, q_ema_full)),
        ("Linear Multi-EMA Proj (128D)",      "  512 B", score_cos(mem_ema_128,  q_ema_128)),
        ("5D-Memory v3.2 Context Vec (128D)", "  512 B", score_cos(mem_v3_ctx,   q_v3_ctx)),
        ("Linear Multi-EMA LSH (64-bit)",     "    8 B", score_ham(mem_ema_64b,  q_ema_64b)),
        ("5D-Memory v3.2 basin_fp (64-bit)",  "    8 B", score_ham(mem_v3_fp,    q_v3_fp)),
    ]
    print(f"  {'Method (15 Verbatim Ambiguous Follow-Ups in 500T)':50s} | {'Bytes':>8s} | {'R@1':>7s} | {'R@5':>7s} | {'MRR':>6s}")
    print("  " + "-" * 90)
    for label, bsz, (r1, r5, mrr) in rows:
        print(f"  {label:50s} | {bsz:>8s} | {r1:6.1f}% | {r5:6.1f}% | {mrr:6.3f}")


# =====================================================================
#  CONTROL 6: 3D SPHERICAL SO(3) SHOWDOWN
#  Dodec-20 vs Fibonacci-20 (Angle-Binned) vs Thomson-20 (Angle-Binned)
#  vs Spherical Harmonics L=0..4 (Power Spectrum + S^2 Bispectrum)
# =====================================================================
def build_fibonacci_sphere(n=20):
    pts = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1.0 - (2.0 * (i + 0.5) / n)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = ga * i
        pts.append(v3_unit((math.cos(theta) * r, y, math.sin(theta) * r)))
    return pts


def build_thomson_sphere(n=20, steps=400, seed=7):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((n, 3))
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    lr = 0.05
    for st in range(steps):
        diff = P[:, None, :] - P[None, :, :]
        dist2 = np.sum(diff * diff, axis=-1) + np.eye(n)
        inv_d3 = (1.0 / (dist2 * np.sqrt(dist2))) * (1.0 - np.eye(n))
        forces = np.sum(diff * inv_d3[:, :, None], axis=1)
        forces -= np.sum(forces * P, axis=1, keepdims=True) * P
        P = P + (lr * (1.0 - 0.7 * st / steps)) * forces
        P /= np.linalg.norm(P, axis=1, keepdims=True)
    return [tuple(float(x) for x in row) for row in P]


def build_angle_binned_shells(verts):
    bounds = [56.17, 90.0, 123.83, 159.10, 181.0]
    shells = [[] for _ in range(5)]
    n = len(verts)
    for i in range(n):
        for j in range(i + 1, n):
            ang = math.degrees(math.acos(max(-1.0, min(1.0, v3_dot(verts[i], verts[j])))))
            for b, hi in enumerate(bounds):
                if ang <= hi:
                    shells[b].append((i, j))
                    break
    dodec_verts, _, dodec_faces = build_dodec_graph()
    centers = []
    for f in dodec_faces:
        centers.append(v3_unit((
            sum(dodec_verts[v][0] for v in f),
            sum(dodec_verts[v][1] for v in f),
            sum(dodec_verts[v][2] for v in f),
        )))
    clusters = []
    for c in centers:
        scored = sorted([(v3_dot(verts[v], c), v) for v in range(n)], reverse=True)
        top5 = [v for _, v in scored[:5]]
        up = (0.0, 0.0, 1.0) if abs(c[2]) < 0.9 else (1.0, 0.0, 0.0)
        u1 = v3_unit((up[1]*c[2] - up[2]*c[1], up[2]*c[0] - up[0]*c[2], up[0]*c[1] - up[1]*c[0]))
        u2 = (c[1]*u1[2] - c[2]*u1[1], c[2]*u1[0] - c[0]*u1[2], c[0]*u1[1] - c[1]*u1[0])
        top5.sort(key=lambda v: math.atan2(v3_dot(verts[v], u2), v3_dot(verts[v], u1)))
        clusters.append(top5)
    return shells, clusters


def extract_angle_shell_features(vals, shells, clusters):
    x = np.asarray(vals, dtype=np.float64)
    mean = x.mean()
    sd = math.sqrt(np.mean((x - mean) ** 2) + 1e-6)
    rms = math.sqrt(np.mean(x * x) + 1e-6)
    u = x / rms
    tx = np.tanh(x)
    feats = [mean, sd, tx.mean(), float(np.mean(x * x)), float(np.mean(tx ** 3))]

    if shells[0]:
        ia = [p[0] for p in shells[0]]; ib = [p[1] for p in shells[0]]
        ep = x[ia] * x[ib]; etp = tx[ia] * tx[ib]; ed2 = (x[ia] - x[ib]) ** 2
        feats.extend([ep.mean(), ep.std(), etp.mean(), ed2.mean(), ep.max() - ep.min()])
    else:
        feats.extend([0.0] * 5)

    fmeans, fvars = [], []
    bispec = 0.0
    for cl in clusters:
        cvals = x[cl]
        fm = cvals.mean()
        fmeans.append(fm)
        fvars.append(np.mean((cvals - fm) ** 2))
        uc = u[cl]
        bispec += sum(uc[k] * uc[(k + 1) % 5] * uc[(k + 2) % 5] for k in range(5)) / 5.0
    fmeans = np.array(fmeans)
    feats.extend([
        float(np.mean(np.tanh(1.5 * fmeans))),
        float(math.sqrt(np.mean(fmeans ** 2) + 1e-6)),
        float(np.mean(fvars)),
        float(fmeans.max()),
        float(bispec / len(clusters)),
    ])

    for b in range(1, 5):
        if shells[b]:
            ia = [p[0] for p in shells[b]]; ib = [p[1] for p in shells[b]]
            feats.append(float(np.mean(x[ia] * x[ib])))
            feats.append(float(np.mean((x[ia] - x[ib]) ** 2)))
        else:
            feats.extend([0.0, 0.0])

    if shells[4]:
        ia = [p[0] for p in shells[4]]; ib = [p[1] for p in shells[4]]
        feats.append(float(np.mean(tx[ia] * tx[ib])))
    else:
        feats.append(0.0)
    feats.append(float(x.max() - x.min()))
    return np.array(feats, dtype=np.float64)


def build_real_sh_matrix(verts, l_max=4):
    n = len(verts)
    cols, slices = [], []
    cur = 0
    for l in range(l_max + 1):
        start = cur
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4.0 * math.pi) * math.factorial(l - am) / math.factorial(l + am))
            if m != 0:
                norm *= math.sqrt(2.0)
            col = np.zeros(n, dtype=np.float64)
            for i, (x, y, z) in enumerate(verts):
                phi = math.atan2(y, x)
                pmm = 1.0
                if am > 0:
                    somx2 = math.sqrt(max(0.0, (1.0 - z) * (1.0 + z)))
                    fact = 1.0
                    for _ in range(am):
                        pmm *= -fact * somx2
                        fact += 2.0
                if l == am:
                    plm = pmm
                else:
                    pmmp1 = z * (2 * am + 1) * pmm
                    if l == am + 1:
                        plm = pmmp1
                    else:
                        pll = 0.0
                        for ll in range(am + 2, l + 1):
                            pll = ((2 * ll - 1) * z * pmmp1 - (ll + am - 1) * pmm) / (ll - am)
                            pmm = pmmp1
                            pmmp1 = pll
                        plm = pll
                if m > 0:
                    col[i] = norm * plm * math.cos(am * phi)
                elif m < 0:
                    col[i] = norm * plm * math.sin(am * phi)
                else:
                    col[i] = norm * plm
            cols.append(col)
            cur += 1
        slices.append((l, start, cur))
    Y = np.stack(cols, axis=1)
    Y_pinv = np.linalg.pinv(Y)
    return Y, Y_pinv, slices


def extract_sh_features(vals, Y, Y_pinv, slices):
    x = np.asarray(vals, dtype=np.float64)
    c = Y_pinv @ x
    feats, band_fields = [], []
    for l, s, e in slices:
        cl = c[s:e]
        pl = float(np.dot(cl, cl))
        feats.append(pl)
        feats.append(math.sqrt(pl + 1e-12))
        band_fields.append(Y[:, s:e] @ cl)
    triples = [
        (0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 3), (0, 4, 4),
        (1, 1, 2), (1, 2, 3), (1, 3, 4),
        (2, 2, 2), (2, 2, 4), (2, 3, 3), (2, 4, 4),
        (3, 3, 4), (4, 4, 4),
    ]
    for a, b, d in triples:
        feats.append(float(np.mean(band_fields[a] * band_fields[b] * band_fields[d])))
    feats.append(float(np.std(x)))
    return np.array(feats, dtype=np.float64)


def extract_motion_features(v_prev, v_curr, shells):
    xp = np.asarray(v_prev, dtype=np.float64)
    xc = np.asarray(v_curr, dtype=np.float64)
    dp = xc - xp
    feats = [float(np.mean(xp * xc)), float(np.mean(dp * dp)), float(np.std(dp))]
    for b in range(5):
        if shells[b]:
            ia = [p[0] for p in shells[b]]; ib = [p[1] for p in shells[b]]
            feats.append(float(0.5 * (np.mean(xp[ia] * xc[ib]) + np.mean(xp[ib] * xc[ia]))))
        else:
            feats.append(0.0)
    for b in range(3):
        if shells[b]:
            ia = [p[0] for p in shells[b]]; ib = [p[1] for p in shells[b]]
            feats.append(float(0.5 * (np.mean((xp[ia] - xc[ib]) ** 2) + np.mean((xp[ib] - xc[ia]) ** 2))))
        else:
            feats.append(0.0)
    return np.array(feats, dtype=np.float64)


def extract_sh_motion_features(v_prev, v_curr, Y, Y_pinv, slices):
    xp = np.asarray(v_prev, dtype=np.float64)
    xc = np.asarray(v_curr, dtype=np.float64)
    cp = Y_pinv @ xp
    cc = Y_pinv @ xc
    dp = xc - xp
    feats = [float(np.mean(xp * xc)), float(np.mean(dp * dp)), float(np.std(dp))]
    for l, s, e in slices:
        a, b = cp[s:e], cc[s:e]
        cross = float(np.dot(a, b))
        na = math.sqrt(float(np.dot(a, a)) + 1e-8)
        nb = math.sqrt(float(np.dot(b, b)) + 1e-8)
        feats.append(cross)
        feats.append(cross / (na * nb))
    return np.array(feats, dtype=np.float64)


def run_control_6_spherical_showdown():
    print("\n========================================================================================")
    print("  CONTROL 6: 3D SPHERICAL SO(3) SHOWDOWN (CLAUDE'S EXACT THREE CONTROLS!)")
    print("  Dodec-20 vs Fibonacci-20 (Angle-Binned) vs Thomson-20 (Angle-Binned)")
    print("  vs Spherical Harmonics L=0..4 (Power + S^2 Bispectrum) on Dodec-20 & Fibonacci-20")
    print("========================================================================================")

    dodec_verts, _, _ = build_dodec_graph()
    fib_verts = build_fibonacci_sphere(20)
    thom_verts = build_thomson_sphere(20)

    dodec_shells, dodec_cl = build_angle_binned_shells(dodec_verts)
    fib_shells, fib_cl = build_angle_binned_shells(fib_verts)
    thom_shells, thom_cl = build_angle_binned_shells(thom_verts)

    Y_d, Yp_d, sl_d = build_real_sh_matrix(dodec_verts, l_max=4)
    Y_f, Yp_f, sl_f = build_real_sh_matrix(fib_verts, l_max=4)

    print("  --- Geodesic Angle Std Inside Each of the 5 Angle Bins ---")
    for name, verts, sh in [("Dodec-20", dodec_verts, dodec_shells),
                            ("Fibonacci-20", fib_verts, fib_shells),
                            ("Thomson-20", thom_verts, thom_shells)]:
        stds = []
        for b in range(5):
            angs = [math.degrees(math.acos(max(-1.0, min(1.0, v3_dot(verts[i], verts[j]))))) for i, j in sh[b]]
            stds.append(f"{statistics.stdev(angs):4.1f}°" if len(angs) > 1 else " 0.0°")
        print(f"    {name:14s}: bin angle stds = [{', '.join(stds)}]  (pair counts: {[len(s) for s in sh]})")

    methods = [
        ("Dodec-20 (Graph Shells + Bispec)",   dodec_verts, lambda v: extract_angle_shell_features(v, dodec_shells, dodec_cl),
         lambda vp, vc: extract_motion_features(vp, vc, dodec_shells)),
        ("Fibonacci-20 (Angle-Binned + 5NN)",  fib_verts,   lambda v: extract_angle_shell_features(v, fib_shells, fib_cl),
         lambda vp, vc: extract_motion_features(vp, vc, fib_shells)),
        ("Thomson-20 (Angle-Binned + 5NN)",    thom_verts,  lambda v: extract_angle_shell_features(v, thom_shells, thom_cl),
         lambda vp, vc: extract_motion_features(vp, vc, thom_shells)),
        ("Spherical Harmonics L=4 (Dodec-20)", dodec_verts, lambda v: extract_sh_features(v, Y_d, Yp_d, sl_d),
         lambda vp, vc: extract_sh_motion_features(vp, vc, Y_d, Yp_d, sl_d)),
        ("Spherical Harmonics L=4 (Fib-20)",   fib_verts,   lambda v: extract_sh_features(v, Y_f, Yp_f, sl_f),
         lambda vp, vc: extract_sh_motion_features(vp, vc, Y_f, Yp_f, sl_f)),
    ]

    rng_a = random.Random(101)
    tr_specs_a = [(cls, rand_so3_matrix(rng_a), rng_a.randrange(10**9)) for cls in range(6) for _ in range(40)]
    te_specs_a = [(cls, rand_so3_matrix(rng_a), rng_a.randrange(10**9)) for cls in range(6) for _ in range(40)]

    rng_c = random.Random(202)
    objects_c = []
    for _ in range(25):
        n_lobes = rng_c.choice([3, 4])
        lobes = [(v3_unit((rng_c.gauss(0, 1), rng_c.gauss(0, 1), rng_c.gauss(0, 1))),
                  rng_c.choice([1.2, -1.0, 0.9]), rng_c.uniform(4.5, 8.5)) for _ in range(n_lobes)]
        objects_c.append(lobes)
    obj_r0 = [rand_so3_matrix(rng_c) for _ in range(25)]
    test_c = [(rng_c.randrange(25), rand_so3_matrix(rng_c)) for _ in range(150)]

    def eval_constellation(verts, lobes, R):
        out = []
        for v in verts:
            rv = (R[0][0]*v[0] + R[1][0]*v[1] + R[2][0]*v[2],
                  R[0][1]*v[0] + R[1][1]*v[1] + R[2][1]*v[2],
                  R[0][2]*v[0] + R[1][2]*v[1] + R[2][2]*v[2])
            s = 0.0
            for center, amp, kappa in lobes:
                s += amp * math.exp(kappa * (v3_dot(rv, center) - 1.0))
            out.append(s)
        return out

    rng_d = random.Random(303)
    angles_d = [41.81, 70.53, 109.47, 180.0]
    tr_d = [(cls, v3_unit((rng_d.gauss(0,1), rng_d.gauss(0,1), rng_d.gauss(0,1))),
             v3_unit((rng_d.gauss(0,1), rng_d.gauss(0,1), rng_d.gauss(0,1)))) for cls in range(4) for _ in range(40)]
    te_d = [(cls, v3_unit((rng_d.gauss(0,1), rng_d.gauss(0,1), rng_d.gauss(0,1))),
             v3_unit((rng_d.gauss(0,1), rng_d.gauss(0,1), rng_d.gauss(0,1)))) for cls in range(4) for _ in range(30)]

    def eval_lobe(verts, center, kappa=7.0):
        return [math.exp(kappa * (v3_dot(v, center) - 1.0)) for v in verts]

    rng_e = random.Random(404)
    rots_e = [rand_so3_matrix(rng_e) for _ in range(100)]

    def multiclass_ridge(Xtr, ytr, Xte, yte, n_cls):
        Xtr = np.asarray(Xtr, dtype=np.float64)
        Xte = np.asarray(Xte, dtype=np.float64)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr = (Xtr - mu) / sd
        Xte = (Xte - mu) / sd
        Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
        Y = np.zeros((len(ytr), n_cls))
        for i, y in enumerate(ytr):
            Y[i, y] = 1.0
        D = Xtr.shape[1]
        W = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(D), Xtr.T @ Y)
        preds = np.argmax(Xte @ W, axis=1)
        return 100.0 * np.mean(preds == np.asarray(yte))

    print("\n  " + "-" * 116)
    print(f"  {'3D SO(3) Method (All 25D Spatial)':36s} | {'6-Motif':>8s} | {'Twin-Iso':>8s} | {'25-Obj R@1':>10s} | {'Spin-4Cls':>9s} | {'SO(3) Jitter':>12s} | {'us/scan':>8s}")
    print("  " + "-" * 116)

    for name, verts, feat_fn, mot_fn in methods:
        # Pre-sample raw scans so us/scan measures pure descriptor extraction speed
        tr_raw = [sample_motif(verts, cls, R, random.Random(ns)) for cls, R, ns in tr_specs_a]
        te_raw = [sample_motif(verts, cls, R, random.Random(ns)) for cls, R, ns in te_specs_a]

        t0 = time.perf_counter()
        Xtr_a = [feat_fn(v) for v in tr_raw]
        Xte_a = [feat_fn(v) for v in te_raw]
        us_scan = (time.perf_counter() - t0) * 1e6 / (len(tr_raw) + len(te_raw))
        ytr_a = [cls for cls, _, _ in tr_specs_a]
        yte_a = [cls for cls, _, _ in te_specs_a]
        acc_6 = multiclass_ridge(Xtr_a, ytr_a, Xte_a, yte_a, 6)

        tr_b = [(x, y - 1) for x, y in zip(Xtr_a, ytr_a) if y in (1, 2, 3)]
        te_b = [(x, y - 1) for x, y in zip(Xte_a, yte_a) if y in (1, 2, 3)]
        acc_iso = multiclass_ridge([p[0] for p in tr_b], [p[1] for p in tr_b],
                                   [p[0] for p in te_b], [p[1] for p in te_b], 3)

        db = np.stack([feat_fn(eval_constellation(verts, objects_c[i], obj_r0[i])) for i in range(25)])
        mu = db.mean(axis=0, keepdims=True)
        sd = db.std(axis=0, keepdims=True) + 1e-6
        db_n = (db - mu) / sd
        db_n /= (np.linalg.norm(db_n, axis=1, keepdims=True) + 1e-8)
        hits_c = 0
        for oi, R in test_c:
            q = (feat_fn(eval_constellation(verts, objects_c[oi], R)) - mu[0]) / sd[0]
            q /= (np.linalg.norm(q) + 1e-8)
            if int(np.argmax(db_n @ q)) == oi:
                hits_c += 1
        acc_c = 100.0 * hits_c / len(test_c)

        Xtr_d, ytr_d, Xte_d, yte_d = [], [], [], []
        for cls, p0, axis in tr_d:
            R = axis_angle_matrix(axis, math.radians(angles_d[cls]))
            p1 = mat3_mul_vec(R, p0)
            Xtr_d.append(mot_fn(eval_lobe(verts, p0), eval_lobe(verts, p1)))
            ytr_d.append(cls)
        for cls, p0, axis in te_d:
            R = axis_angle_matrix(axis, math.radians(angles_d[cls]))
            p1 = mat3_mul_vec(R, p0)
            Xte_d.append(mot_fn(eval_lobe(verts, p0), eval_lobe(verts, p1)))
            yte_d.append(cls)
        acc_d = multiclass_ridge(Xtr_d, ytr_d, Xte_d, yte_d, 4)

        jitters = []
        for oi in range(5):
            F = np.stack([feat_fn(eval_constellation(verts, objects_c[oi], R)) for R in rots_e])
            jitters.append(np.mean(F.std(axis=0) / (db.std(axis=0) + 1e-6)))
        jitter = float(np.mean(jitters))

        print(f"  {name:36s} | {acc_6:7.1f}% | {acc_iso:7.1f}% | {acc_c:9.1f}% | {acc_d:8.1f}% | {jitter:12.4f} | {us_scan:7.1f}")


def main():
    print("========================================================================================")
    print("  RUNNING ALL 6 STEELMAN CONTROLS FROM BLIND PEER REVIEW")
    print("========================================================================================")
    t0 = time.perf_counter()
    run_control_1_lattice_10seeds()
    run_control_2_replay_eviction()
    run_control_3_equal_ram_novelty()
    run_control_4_random_bilinear_xor()
    run_control_5_compressed_ema()
    run_control_6_spherical_showdown()
    print(f"\nAll 6 steelman controls completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
