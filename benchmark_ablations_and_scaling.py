#!/usr/bin/env python3
"""
Deep Research Ablation & Scaling Suite for Dodec_5d_geometric_server_v3 (v3.2):
  Exp 1: SIMD Speedup & High-Dimensional Scaling (D = 25 and D = 384)
  Exp 2: Multi-Seed Topology Ablation (dodec+5d vs rand3reg+5d vs dodec+2d vs dodec+none)
  Exp 3: True 1-Pass Streaming Consolidation vs Biological Generative Dream-Replay (Forgetting Curve)
  Exp 4: Real English 500-Turn Multi-Episode Conversation Benchmark at D = 384
         (Stateless RAG 384D vs Linear Multi-EMA 1536D vs v3.2 128D vs v3.2 64-bit basin_fp ONLY)
"""

import hashlib
import math
import os
import random
import re
import struct
import subprocess
import time

V3_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dodec_5d_server_v3")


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


def mean_std(xs):
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    return m, math.sqrt(v)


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
    ts = scores[target_idx]
    gt = sum(1 for i, s in enumerate(scores) if i != target_idx and s > ts + 1e-9)
    eq = sum(1 for i, s in enumerate(scores) if i != target_idx and abs(s - ts) <= 1e-9)
    # Expected R@1, R@5, and MRR under uniform random tie-breaking among (eq + 1) tied items
    if eq == 0:
        r1 = 1.0 if gt == 0 else 0.0
        r5 = 1.0 if gt < 5 else 0.0
        mrr = 1.0 / (gt + 1)
    else:
        n_tied = eq + 1
        r1 = (1.0 / n_tied) if gt == 0 else 0.0
        slots_in_top5 = max(0, min(5 - gt, n_tied))
        r5 = slots_in_top5 / n_tied
        mrr = sum(1.0 / (gt + 1 + k) for k in range(n_tied)) / n_tied
    return r1, r5, mrr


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
        if (1.0 if sum(w[i] * f[i] for i in range(d)) >= 0.0 else -1.0) == y:
            correct += 1
    return 100.0 * correct / len(y_te)


class V3Client:
    def __init__(self, dim=25, out_dim=128, seed=42, lr=0.85, dream_replay=0,
                 poly="dodec", lattice="5d", stream_rule="hippo_replay", steps=2):
        self.dim = dim
        cmd = [
            V3_BIN, "--steps", str(steps), "--input-dim", str(dim), "--output-dim", str(out_dim),
            "--seed", str(seed), "--lr", str(lr), "--dream-replay", str(dream_replay),
            "--poly", poly, "--lattice", lattice, "--stream-rule", stream_rule,
            "--state", "/tmp/no_v3_ablation.bin", "--quiet"
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        banner = self.proc.stdout.readline().decode().strip()
        assert banner == "DODEC_5D_PLASTIC_V3_READY", f"Bad banner: {banner}"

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

    def consolidate(self, vec, streaming=False):
        op = b"CONSOLIDATE_STREAM\n" if streaming else b"CONSOLIDATE\n"
        self.proc.stdin.write(op + struct.pack(f"<{self.dim}f", *vec))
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


# =====================================================================
# EXP 1: SIMD Speedup & High-Dim Latency (D = 25 vs D = 384)
# =====================================================================
def run_exp1_speed():
    print("==========================================================================")
    print("  EXP 1: SIMD v3.2 LATENCY & HIGH-DIMENSIONAL SCALING (D=25 vs D=384)")
    print("==========================================================================")
    rng = random.Random(101)
    for dim in [25, 384]:
        cli = V3Client(dim=dim, out_dim=128, seed=42)
        vecs = [rand_unit(rng, dim) for _ in range(300)]
        t0 = time.perf_counter()
        for v in vecs:
            cli.process(v)
        t_proc = (time.perf_counter() - t0) * 1000.0 / len(vecs)

        t0 = time.perf_counter()
        for v in vecs[:30]:
            cli.consolidate(v, streaming=False)
        t_cons = (time.perf_counter() - t0) * 1000.0 / 30

        t0 = time.perf_counter()
        for v in vecs[:30]:
            cli.recall_attractor(v)
        t_rec = (time.perf_counter() - t0) * 1000.0 / 30

        t0 = time.perf_counter()
        for v in vecs[:50]:
            cli.surprise(v)
        t_surp = (time.perf_counter() - t0) * 1000.0 / 50

        cli.close()
        print(f"  D={dim:3d} | PROCESS: {t_proc:5.2f} ms/turn ({1000/t_proc:5.0f}/s) | CONSOLIDATE: {t_cons:5.2f} ms | RECALL: {t_rec:5.2f} ms | SURPRISE: {t_surp:5.2f} ms")


# =====================================================================
# EXP 2: Honest Multi-Seed Topology Ablation
# =====================================================================
def run_exp2_topology_ablation():
    print("\n==========================================================================")
    print("  EXP 2: HONEST TOPOLOGY ABLATION (3 seeds, mean +/- std)")
    print("         dodec+5d vs rand3reg+5d vs dodec+2d vs dodec+none")
    print("==========================================================================")
    DIM = 25
    configs = [
        ("dodec + 5D hypercube", "dodec", "5d"),
        ("rand3reg + 5D hypercube", "rand3reg", "5d"),
        ("dodec + 2D grid (32x32)", "dodec", "2d"),
        ("dodec + NO lattice", "dodec", "none"),
    ]
    seeds = [42, 108, 777]

    print(f"{'Topology':24s} | {'Temp XOR':>12s} | {'Conj XOR':>12s} | {'Attr 0-bit':>12s} | {'Miss Recon':>12s} | {'Nov P=40':>12s} | {'500T Amb 64b':>12s}")
    print("-" * 110)

    for label, poly, lattice in configs:
        m_txor, m_cxor, m_snap, m_mrec, m_nov, m_amb = [], [], [], [], [], []
        for s in seeds:
            rng = random.Random(s * 13 + 7)
            cli = V3Client(dim=DIM, out_dim=128, seed=s, poly=poly, lattice=lattice)

            # 1. Temporal XOR (300 trials: 200 tr / 100 te)
            tbank = [rand_unit(rng, DIM) for _ in range(4)]
            X, Y = [], []
            for i in range(300):
                u = tbank[i % 4]
                pol = 1.0 if rng.random() < 0.5 else -1.0
                y = 1.0 if i % 2 == 0 else -1.0
                t1 = normalize(add_vec([pol * x for x in u], rand_unit(rng, DIM), 0.92, 0.25))
                t2 = normalize(add_vec([(y * pol) * x for x in u], rand_unit(rng, DIM), 0.92, 0.25))
                cli.reset(); cli.process(t1); _, o = cli.process(t2)
                X.append(o); Y.append(y)
            m_txor.append(ridge_classify_acc(X[:200], Y[:200], X[200:], Y[200:]))

            # 2. Conjunctive XOR
            u1 = rand_unit(rng, DIM)
            u2r = rand_unit(rng, DIM)
            pr = dot(u2r, u1)
            u2 = normalize([u2r[k] - pr * u1[k] for k in range(DIM)])
            X2, Y2 = [], []
            for i in range(300):
                s1 = 1.0 if rng.random() < 0.5 else -1.0
                s2 = 1.0 if rng.random() < 0.5 else -1.0
                v = normalize(add_vec(add_vec([s1 * x for x in u1], [s2 * x for x in u2], 0.7, 0.7), rand_unit(rng, DIM), 1.0, 0.25))
                cli.reset(); X2.append(cli.process(v)[1]); Y2.append(s1 * s2)
            m_cxor.append(ridge_classify_acc(X2[:200], Y2[:200], X2[200:], Y2[200:]))

            # 3. Attractor 65% masked completion (P=20)
            cli.reset_all()
            pats = [rand_unit(rng, DIM) for _ in range(20)]
            for _ in range(4):
                ord_p = list(range(20)); rng.shuffle(ord_p)
                for idx in ord_p: cli.consolidate(pats[idx])
            cfp = [cli.probe_sparse(p)[0] for p in pats]
            snaps, mcos = 0, []
            for idx, p in enumerate(pats):
                for _ in range(2):
                    masked = [p[k] if k < 9 else 0.0 for k in range(DIM)]
                    _, fpa, _, rec = cli.recall_attractor(masked)
                    if hamming64(fpa, cfp[idx]) == 0: snaps += 1
                    mcos.append(cos_sim(rec[9:], p[9:]))
            m_snap.append(100.0 * snaps / 40.0)
            m_mrec.append(sum(mcos) / len(mcos))

            # 4. Super-dim Novelty (P=40 in D=25)
            cli.reset_all()
            pats40 = [rand_unit(rng, DIM) for _ in range(40)]
            for _ in range(3):
                ord_p = list(range(40)); rng.shuffle(ord_p)
                for idx in ord_p: cli.consolidate(pats40[idx])
            fam = [cli.surprise(normalize(add_vec(p, rand_unit(rng, DIM), 0.90, 0.35))) for p in pats40]
            nov = [cli.surprise(rand_unit(rng, DIM)) for _ in range(50)]
            m_nov.append(compute_auroc(fam, nov))

            # 5. 500-Turn Ambiguous Disambiguation (64-bit basin_fp ONLY)
            cli.reset_all()
            topics = [rand_unit(rng, DIM) for _ in range(25)]
            phrases = [rand_unit(rng, DIM) for _ in range(3)]
            aplan = {((p * 5 + k) * 20 + 12): (p * 5 + k, p) for p in range(3) for k in range(5)}
            mem_fp, ambigs = [], []
            for t in range(500):
                ep = t // 20
                if t in aplan:
                    ep_i, pi = aplan[t]
                    v = normalize(add_vec(phrases[pi], rand_unit(rng, DIM), 0.96, 0.12))
                    ambigs.append((t, ep_i, pi))
                else:
                    v = normalize(add_vec(topics[ep], rand_unit(rng, DIM), 0.72, 0.55))
                mem_fp.append(cli.process(v)[0])
            hits = 0
            for t_idx, ep_i, pi in ambigs:
                cli.reset()
                for _ in range(5):
                    cli.process(normalize(add_vec(topics[ep_i], rand_unit(rng, DIM), 0.72, 0.55)))
                qfp, _ = cli.probe(normalize(add_vec(phrases[pi], rand_unit(rng, DIM), 0.96, 0.12)))
                if eval_ranks([-hamming64(qfp, m) for m in mem_fp], t_idx)[0] == 1:
                    hits += 1
            m_amb.append(100.0 * hits / len(ambigs))

            cli.close()

        def fmt(arr, pct=True):
            m, sd = mean_std(arr)
            return f"{m:5.1f}+/-{sd:3.1f}%" if pct else f"{m:.3f}+/-{sd:.3f}"

        print(f"{label:24s} | {fmt(m_txor):>12s} | {fmt(m_cxor):>12s} | {fmt(m_snap):>12s} | {fmt(m_mrec, False):>12s} | {fmt(m_nov, False):>12s} | {fmt(m_amb):>12s}")


# =====================================================================
# EXP 3: True 1-Pass Streaming Consolidation vs Generative Dream-Replay
# =====================================================================
def run_exp3_streaming_forgetting():
    print("\n==========================================================================")
    print("  EXP 3: TRUE 1-PASS ONLINE STREAMING vs GENERATIVE DREAM-REPLAY")
    print("         Zero raw vectors stored! Measuring Oldest-25% vs Newest-25% retention")
    print("==========================================================================")
    DIM = 25
    rng = random.Random(2027)

    for P in [20, 40]:
        pats = [rand_unit(rng, DIM) for _ in range(P)]
        print(f"\n--- Stream Length P = {P} sequential patterns (65% masked + 0dB noisy probes) ---")
        print(f"{'Mode':32s} | {'All 0-bit':>9s} | {'Old25% 0b':>9s} | {'New25% 0b':>9s} | {'All Top1':>8s} | {'MissCos':>7s} | {'NovAUROC':>8s} | {'ms/pat':>6s}")
        print("-" * 106)

        modes = [
            ("1-Pass Gardner (naive)", True, "gardner", 0, 1),
            ("1-Pass + Dream-Replay (R=4)", True, "gardner", 4, 1),
            ("1-Pass Tsodyks-Feigel'man Hebb", True, "hebb_tf", 0, 1),
            ("1-Pass Local Storkey (0-buf)", True, "storkey1", 0, 1),
            ("1-Pass Hippo-Replay (8KB bitset)", True, "hippo_replay", 0, 1),
            ("4-Pass Interleaved (Oracle)", False, "gardner", 0, 4),
        ]
        for name, streaming, srule, dr, passes in modes:
            cli = V3Client(dim=DIM, out_dim=128, seed=42, dream_replay=dr, stream_rule=srule)
            t0 = time.perf_counter()
            if passes == 1:
                for p in pats:
                    cli.consolidate(p, streaming=streaming)
            else:
                for _ in range(passes):
                    ord_p = list(range(P)); rng.shuffle(ord_p)
                    for idx in ord_p: cli.consolidate(pats[idx], streaming=False)
            t_pat = (time.perf_counter() - t0) * 1000.0 / P

            # Clean reference sparse hashes AFTER consolidation
            cfp = [cli.probe_sparse(p)[0] for p in pats]
            q_cnt = max(1, P // 4)

            all_snaps, old_snaps, new_snaps, top1s, mcos = [], [], [], [], []
            for idx, p in enumerate(pats):
                # Test 1 masked + 1 0dB noisy probe per pattern
                probes = [
                    ([p[k] if k < 9 else 0.0 for k in range(DIM)], True),
                    (normalize(add_vec(p, rand_unit(rng, DIM), 0.70, 0.70)), False),
                ]
                for cue, is_m in probes:
                    _, fpa, _, rec = cli.recall_attractor(cue)
                    snap = 1.0 if hamming64(fpa, cfp[idx]) == 0 else 0.0
                    t1 = 1.0 if min(range(P), key=lambda j: hamming64(fpa, cfp[j])) == idx else 0.0
                    all_snaps.append(snap); top1s.append(t1)
                    if idx < q_cnt: old_snaps.append(snap)
                    if idx >= P - q_cnt: new_snaps.append(snap)
                    if is_m: mcos.append(cos_sim(rec[9:], p[9:]))

            fam = [cli.surprise(normalize(add_vec(p, rand_unit(rng, DIM), 0.90, 0.35))) for p in pats]
            nov = [cli.surprise(rand_unit(rng, DIM)) for _ in range(50)]
            auroc = compute_auroc(fam, nov)
            cli.close()

            print(f"{name:32s} | {100*sum(all_snaps)/len(all_snaps):8.1f}% | {100*sum(old_snaps)/len(old_snaps):8.1f}% | "
                  f"{100*sum(new_snaps)/len(new_snaps):8.1f}% | {100*sum(top1s)/len(top1s):7.1f}% | "
                  f"{sum(mcos)/len(mcos):7.4f} | {auroc:8.4f} | {t_pat:6.1f}")


# =====================================================================
# EXP 4: Real English 500-Turn Conversation Benchmark at D = 384
# =====================================================================
class TextEmbedder384:
    """
    Deterministic, zero-dependency 384D lexical/subword semantic embedder:
    Hashes word unigrams, word bigrams, and character 4-grams with signed Johnson-Lindenstrauss
    projections + sublinear TF weighting (preserves genuine English lexical & semantic correlations).
    """
    def __init__(self, dim=384):
        self.dim = dim
        self._cache = {}

    def _hash_feat(self, feat):
        if feat not in self._cache:
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=16).digest()
            idx1, idx2, s1, s2 = struct.unpack("<HHBB", h[:6])
            self._cache[feat] = (
                idx1 % self.dim, 1.0 if (s1 & 1) else -1.0,
                idx2 % self.dim, 1.0 if (s2 & 1) else -1.0,
            )
        return self._cache[feat]

    def embed(self, text):
        toks = re.findall(r"[a-z0-9']+", text.lower())
        vec = [0.0] * self.dim
        # Word unigrams (strong semantic weight)
        for w in toks:
            if len(w) <= 2:
                continue
            i1, s1, i2, s2 = self._hash_feat("w:" + w)
            vec[i1] += 1.4 * s1; vec[i2] += 1.4 * s2
            # Char 4-grams capture morphology / partial overlap (e.g. shader/shaders, compile/compiler)
            if len(w) >= 4:
                for k in range(len(w) - 3):
                    c1, cs1, c2, cs2 = self._hash_feat("c:" + w[k:k+4])
                    vec[c1] += 0.35 * cs1; vec[c2] += 0.35 * cs2
        # Word bigrams
        for k in range(len(toks) - 1):
            b1, bs1, b2, bs2 = self._hash_feat("b:" + toks[k] + "_" + toks[k+1])
            vec[b1] += 0.9 * bs1; vec[b2] += 0.9 * bs2
        return normalize(vec)


def build_real_english_500_turn_corpus():
    """Builds 500 realistic English conversation turns across 25 distinct technical/life episodes."""
    episodes = [
        ("rust_async", [
            "I am debugging a tokio async deadlock in our Rust worker pool when channels fill up.",
            "The mpsc bounded channel blocks inside the mutex guard across an await point.",
            "Replacing std sync Mutex with tokio sync Mutex stopped the panic but latency spiked.",
            "Let us try cloning the Arc handle before awaiting the database future.",
            "Cargo clippy warned about holding a non-Send guard across async yield boundaries.",
            "The flamegraph shows tokio runtime threads parked on epoll wait.",
            "Switching to an unbounded channel fixed throughput on the Rust ingest service.",
        ]),
        ("esp32_cardputer", [
            "My M5Stack Cardputer ESP32-S3 display flickers when updating the ST7789 SPI framebuffer.",
            "We pushed the SPI clock frequency to 40MHz using DMA transfers in PlatformIO.",
            "The keyboard matrix scanner shares GPIO pins with the I2S audio speaker bus.",
            "Reducing sprite redraw regions on the 240x135 screen boosted frame rate to 60fps.",
            "The SD card mount fails unless we pull the chip select pin high before display init.",
            "Battery voltage readings on the Cardputer ADC drift when WiFi scanning runs.",
            "Flashing the firmware over USB-CDC works cleanly after holding the G0 boot button.",
        ]),
        ("postgres_perf", [
            "PostgreSQL autovacuum is falling behind on our telemetry events table.",
            "Table bloat grew to 40 gigabytes because long-running analytics queries block cleanup.",
            "Adding a BRIN index on the timestamp column shrank index memory usage dramatically.",
            "Explain analyze shows a sequential scan instead of the composite B-tree index.",
            "Lowering autovacuum_vacuum_scale_factor to 0.02 kept dead tuples under control.",
            "Partitioning the Postgres table by month made retention drops instantaneous.",
            "Connection pooling with PgBouncer in transaction mode cut backend RAM usage in half.",
        ]),
        ("docker_net", [
            "Docker Compose containers cannot resolve each other over the custom bridge subnet.",
            "The embedded DNS server at 127.0.0.11 timed out after ufw firewall rules reloaded.",
            "Exposing port 8080 bound to 0.0.0.0 bypassed our reverse proxy TLS termination.",
            "Inspecting iptables FORWARD chains showed Docker rules were flushed by nftables.",
            "Mounting the Unix socket into the Nginx container simplified upstream routing.",
            "Setting MTU to 1420 on the overlay network stopped large TLS handshakes from stalling.",
            "Multi-stage Dockerfile builds cut the final Alpine image down to 18 megabytes.",
        ]),
        ("sourdough_bake", [
            "My sourdough starter doubled in four hours at 76 degrees Fahrenheit after feeding rye.",
            "At 78 percent hydration the dough feels sticky during stretch and fold sets.",
            "Cold proofing in the fridge overnight developed much better blistered crust.",
            "Preheating the Dutch oven to 500 degrees gave huge oven spring on the boule.",
            "Scoring the ear at a shallow thirty degree angle with a razor lame opened cleanly.",
            "Using high-protein bread flour prevented the high-hydration crumb from collapsing.",
            "Letting the loaf cool two full hours kept the interior crumb from turning gummy.",
        ]),
        ("guitar_amp", [
            "The vintage Fender tube amp has a 60 cycle hum even with the volume knob at zero.",
            "Replacing the dried-out electrolytic filter capacitors quieted the power supply ripple.",
            "Biasing the pair of 6L6GC power tubes to 38 milliamps warmed up the clean headroom.",
            "A microphonic 12AX7 preamp tube in V1 rang loudly when I tapped the chassis.",
            "Cleaning the scratchy potentiometer wipers with DeoxIT cured the crackling tone stack.",
            "Checking plate voltage across the output transformer confirmed balanced push-pull current.",
            "Swapping to a Celestion Greenback speaker tamed the harsh upper midrange ice-pick.",
        ]),
        ("cuda_shaders", [
            "Our GLSL compute shader hits shared memory bank conflicts during the radix sort pass.",
            "Padding the 32-element shared array by one float eliminated the warp serialization.",
            "Coalescing global memory loads along threadIdx.x doubled memory bandwidth on the RTX GPU.",
            "Nsight Compute flagged register spilling into local memory inside the raymarch loop.",
            "Switching half-precision fp16 textures doubled occupancy on the streaming multiprocessors.",
            "Subgroup ballot intrinsics replaced the slow barrier reduction across warps.",
            "Unrolling the small matrix multiply loop cut ALU instruction stalls by thirty percent.",
        ]),
        ("telescope_astro", [
            "Collimating the 8-inch Newtonian reflector with a Cheshire eyepiece aligned the secondary mirror.",
            "Polar alignment drift caused elongated stars on five-minute deep-sky exposures of Orion.",
            "PHD2 autoguiding RMS error dropped below 0.6 arcseconds after balancing declination.",
            "Stacking sixty light frames with darks and flats removed amp glow from the CMOS sensor.",
            "A dual-band Ha OIII filter cut through city Bortle 7 light pollution remarkably well.",
            "Dew heaters wrapped around the corrector plate stopped frost from fogging the optics.",
            "Stretching the histogram in Siril revealed faint dust lanes around the Horsehead nebula.",
        ]),
        ("solar_offgrid", [
            "Our LiFePO4 48V solar battery bank reached 100 percent state of charge by noon.",
            "The MPPT charge controller throttled PV array current due to high ambient heat.",
            "Wiring the four 400-watt monocrystalline panels in 2S2P kept Voc safely under 120 volts.",
            "Active cell balancing brought the lagging cell #11 back within 8 millivolts.",
            "Adding a 200-amp Class-T fuse near the positive busbar protected the inverter cables.",
            "Inverter idle draw drops from 45 watts to 12 watts in power-saving search mode.",
            "Monitoring BMS telemetry over CAN bus logs daily kilowatt-hour harvest automatically.",
        ]),
        ("linux_kernel", [
            "Tracing disk latency spikes with bpftrace revealed ext4 journal commit stalls.",
            "Enabling io_uring submission queue polling reduced syscall overhead on NVMe drives.",
            "The OOM killer terminated our worker process because cgroup v2 memory.high was unset.",
            "Switching the block scheduler to none improved random 4K IOPS on the PCIe Gen4 SSD.",
            "Kernel ring buffer dmesg showed PCIe AER correctable errors on the network card.",
            "Pinning interrupt IRQ affinity to isolated CPU cores eliminated audio xruns.",
            "Compiling with LTO and CONFIG_PREEMPT_DYNAMIC tightened worst-case wakeup jitter.",
        ]),
        ("python_packaging", [
            "Poetry dependency resolution stalled trying to reconcile conflicting pydantic versions.",
            "Migrating the project to uv and pyproject.toml cut virtual environment setup to two seconds.",
            "Building Cython wheels with cibuildwheel produced manylinux binaries automatically.",
            "Pytest fixtures with session scope sped up the integration test suite fourfold.",
            "Mypy strict mode caught a subtle Optional None bug in our API response parser.",
            "Ruff lint and format replaced flake8, isort, and black in our GitHub Actions workflow.",
            "Pinning exact hashes in requirements.lock prevented unexpected transitive upgrades.",
        ]),
        ("coffee_espresso", [
            "Dialing in the washed Ethiopian beans at 18 grams in and 40 grams out in 29 seconds.",
            "Grinding two clicks finer on the flat-burr grinder eliminated sour channeling.",
            "WDT distribution needles broke up clumps in the bottomless portafilter basket.",
            "Pre-infusion at 2 bars for eight seconds produced thick tiger-striped crema.",
            "Dropping PID boiler temperature from 94 to 92 Celsius smoothed out dark-roast bitterness.",
            "Backflushing the E61 group head with Cafiza restored crisp solenoid valve snap.",
            "Steaming cold whole milk to 60 Celsius gave glossy microfoam for latte art.",
        ]),
        ("sdr_radio", [
            "Receiving NOAA weather satellite APT images on 137.1 MHz with a V-dipole antenna.",
            "RTL-SDR dongle noise floor dropped 10 dB after adding an FM broadcast bandstop filter.",
            "Decoding ADS-B aircraft transponders on 1090 MHz tracked planes 180 miles away.",
            "Adjusting LNA gain prevented strong local pager transmitters from overloading the ADC.",
            "GNU Radio waterfall plot clearly showed the LoRa chirp spread-spectrum packets.",
            "A low-noise amplifier mounted at the masthead compensated for coax cable attenuation.",
            "Calibrating the TCXO clock ppm offset locked onto narrowband APRS telemetry cleanly.",
        ]),
        ("gardening_hydro", [
            "Deep water culture hydroponic basil roots stayed bright white with continuous air stones.",
            "Nutrient solution pH drifted up to 6.8 so we buffered it back down to 5.9.",
            "Electrical conductivity at 1.4 mS/cm prevented tip burn on the butterhead lettuce.",
            "Full-spectrum LED grow lights at 16 hours daily produced dense compact foliage.",
            "Adding beneficial Bacillus bacteria kept root rot out of the 20-gallon reservoir.",
            "Topping the pepper seedlings encouraged bushier lateral branching and higher yields.",
            "Maintaining reservoir water temperature below 68 degrees maximized dissolved oxygen.",
        ]),
        ("chess_endgame", [
            "In king and pawn endgames gaining direct opposition decides whether the pawn promotes.",
            "The Lucena rook endgame bridge maneuver shields the king from vertical checks.",
            "Philidor's third-rank defense draws effortlessly against a passive defending rook.",
            "Trading into a same-colored bishop endgame lost because my pawns were fixed on light squares.",
            "Triangulation with the king forced Black into zugzwang on the queenside.",
            "Creating an outside passed pawn distracted the enemy king away from the center.",
            "Stockfish evaluation jumped to plus four after the knight fork on f7 won the exchange.",
        ]),
        ("3d_printing", [
            "PETG filament stringing stopped after drying the spool at 65 Celsius for six hours.",
            "Tuning Klipper pressure advance to 0.042 sharpened ninety-degree corners cleanly.",
            "Input shaper ADXL345 resonance testing eliminated ghosting ringing at 200mm/s.",
            "First layer adhesion on the textured PEI sheet improved once bed mesh probing ran hot.",
            "Switching to a 0.6mm hardened steel nozzle sped up functional ABS enclosures.",
            "Calibrating rotational distance fixed slight over-extrusion on top solid infill layers.",
            "Enclosure chamber heat at 50 Celsius prevented ASA brackets from warping off the plate.",
        ]),
        ("woodworking_shop", [
            "Resawing rough walnut boards on the bandsaw gave bookmatched drawer fronts.",
            "Dialing in the No. 4 smoothing plane blade took gossamer shavings with zero tearout.",
            "Cutting sliding dovetails on the router table kept the tabletop flat across seasons.",
            "Finishing cherry with Rubio Monocoat pure oil brought out rich chatoyance.",
            "Checking table saw blade parallelism to the miter slot cured burned maple edges.",
            "Glue-up with slow-set PVA gave enough open time to square the mortise-and-tenon frame.",
            "Adding a cyclone dust separator kept the HEPA shop vacuum filter from clogging.",
        ]),
        ("synth_dsp", [
            "Implementing a zero-delay feedback ladder filter in C++ gave smooth self-oscillation.",
            "PolyBLEP antialiasing removed harsh metallic aliasing from the high-pitched sawtooth oscillator.",
            "Modulating FM index with an exponential ADSR envelope created punchy metallic bass.",
            "Oversampling the waveshaper distortion 4x cleaned up intermodulation artifacts.",
            "A Schroeder reverb network with prime-length comb filters sounded surprisingly lush.",
            "Preventing denormal floats inside IIR feedback loops kept DSP CPU load flat.",
            "Adding subtle chorus LFO detuning widened the analog polyphonic pad across stereo.",
        ]),
        ("bike_wrench", [
            "Indexing the 12-speed Shimano rear derailleur cleared up hesitation on the 18-tooth cog.",
            "Bleeding hydraulic disc brakes with mineral oil restored crisp lever bite point.",
            "Truing the rear wheel spoke tension within five percent removed the lateral wobble.",
            "Hot-waxing the bicycle chain with paraffin kept the drivetrain spotless on gravel rides.",
            "Replacing the creaky press-fit bottom bracket with a thread-together unit silenced the cranks.",
            "Setting tubeless gravel tires to 34 psi balanced rolling speed and washboard comfort.",
            "Checking derailleur hanger alignment with the gauge fixed shifting across the whole cassette.",
        ]),
        ("home_nas", [
            "ZFS RAIDZ2 pool scrub completed across six 14TB drives with zero checksum errors.",
            "Adding an NVMe SLOG mirror accelerated synchronous NFS writes from Proxmox VMs.",
            "Automated zfs-autobackup snapshots replicate nightly over WireGuard to the offsite box.",
            "Enabling lz4 compression achieved a 1.6x ratio on our virtual machine disk images.",
            "SMART long self-tests flagged pending reallocated sectors on drive bay four early.",
            "Tuning ARC max memory to 32 gigabytes left plenty of RAM for Docker media services.",
            "Setting recordsize to 1M boosted sequential throughput on large video archive datasets.",
        ]),
        ("quantum_sim", [
            "Simulating a 16-qubit statevector circuit requires applying sparse 2x2 gate matrices.",
            "Grover's amplitude amplification boosts the marked item probability in sqrt N steps.",
            "Quantum Fourier Transform decomposes phase estimation into controlled rotation gates.",
            "Adding depolarizing channel noise models realistic two-qubit CNOT gate infidelity.",
            "Variational Quantum Eigensolver minimizes molecular Hamiltonian expectation values.",
            "Tensor network contraction speeds up shallow low-entanglement circuits dramatically.",
            "Bell state entanglement produces correlated measurement outcomes across both qubits.",
        ]),
        ("cooking_ramen", [
            "Simmering pork femur bones at a rolling boil for twelve hours emulsified creamy tonkotsu broth.",
            "Blanching and scrubbing the bones first kept the finished soup bright ivory white.",
            "Steeping kombu, dried shiitake, and niboshi built deep umami shoyu tare seasoning.",
            "Kneading kansui alkaline dough at 35 percent hydration made springy chewy ramen noodles.",
            "Marinating soft-boiled six-minute eggs in soy and mirin yielded jammy custard yolks.",
            "Charring black garlic oil mayu added smoky richness right before serving the bowl.",
            "Braising rolled pork belly chashu low and slow made melt-in-your-mouth slices.",
        ]),
        ("k8s_ops", [
            "Kubernetes pods entered CrashLoopBackOff because liveness probes fired before JVM warmup.",
            "Switching to a startupProbe gave the Spring Boot service ninety seconds to initialize.",
            "HorizontalPodAutoscaler scaled replicas smoothly using custom Prometheus queue metrics.",
            "NetworkPolicy egress rules blocked pods from reaching the external metadata endpoint.",
            "Cordoning and draining worker node three migrated stateful workloads cleanly.",
            "Helm chart dry-run diff caught a misconfigured ConfigMap volume mount before rollout.",
            "Setting PodDisruptionBudget minAvailable prevented downtime during cluster upgrades.",
        ]),
        ("film_photo", [
            "Developing Kodak Tri-X 400 pushed one stop in HC-110 dilution B gave punchy contrast.",
            "Maintaining developer bath temperature at 20 Celsius kept silver grain tight and crisp.",
            "Metering for the shadows on medium format Portra 400 preserved warm skin tones.",
            "Scanning 120 negatives with a macro lens on a light pad captured incredible sharpness.",
            "A yellow contrast filter darkened blue skies and separated puffy clouds dramatically.",
            "Checking rangefinder infinity focus alignment cured soft landscapes at f/2.",
            "Using Photo-Flo wetting agent during final rinse prevented drying water spots.",
        ]),
        ("ml_systems", [
            "Quantizing the 7B Mistral language model to Q4_K_M cut VRAM usage to 4.8 gigabytes.",
            "FlashAttention fused the softmax kernel to avoid materializing the quadratic attention matrix.",
            "Speculative decoding with a tiny 160M draft model doubled tokens per second on CPU.",
            "KV cache paging eliminated memory fragmentation across variable-length batch requests.",
            "LoRA rank-16 fine-tuning adapted domain terminology without catastrophic forgetting.",
            "Cosine learning rate warmup prevented early gradient spikes during bf16 training.",
            "Evaluating perplexity alongside needle-in-a-haystack retrieval exposed context rot.",
        ]),
    ]

    # 10 concrete real-world "needle" memories placed across turns 25..385 + realistic user recall questions!
    needle_specs = [
        (25,  "By the way, my emergency WiFi fallback password for the cabin router is CopperFalcon88.",
              "What was the cabin router emergency WiFi fallback password I told you earlier?"),
        (65,  "Quick personal note: my dog Milo is allergic to chicken meal and only eats salmon kibble.",
              "Hey do you remember what food my dog Milo is allergic to?"),
        (105, "Remember that our staging database replica listens on custom port 5439 instead of default.",
              "Which custom port did I say our staging database replica listens on?"),
        (145, "Important reminder: my sister Clara's wedding anniversary is October fourteenth in Asheville.",
              "When and where did I mention my sister Clara's wedding anniversary is?"),
        (185, "Note for later: the secret serial calibration code for the sensor rig is ZETA-904-DELTA.",
              "Can you recall the secret serial calibration code for the sensor rig?"),
        (225, "Just saving this: my favorite local jazz club in Chicago is the Green Mill on Broadway.",
              "What was the name of my favorite Chicago jazz club I mentioned way back?"),
        (265, "Heads up: the garage workbench circuit breaker is labeled breaker number fourteen in the subpanel.",
              "Which breaker number in the subpanel controls the garage workbench?"),
        (305, "Random fact to keep: I bought my vintage Leica M3 camera body in Kyoto back in 2019.",
              "Where and when did I say I bought my vintage Leica M3 camera body?"),
        (345, "Don't forget: the backup encryption recovery key is stored inside the blue fireproof safe.",
              "Where did I tell you the backup encryption recovery key is stored?"),
        (385, "Keep in mind: Dr. Patel's dental clinic moved to Maple Avenue suite three hundred twelve.",
              "What is the new address suite for Dr. Patel's dental clinic?"),
    ]

    # 3 completely realistic ambiguous follow-up utterances repeated verbatim across 5 different episodes each!
    ambig_utterances = [
        "Yeah let's try adjusting that parameter and see if the stability improves.",
        "Wait, can we double check the measurement we talked about a minute ago?",
        "Did that workaround actually fix the weird issue we were hitting earlier?",
    ]
    ambig_plan = {((p * 5 + k) * 20 + 12): (p * 5 + k, p) for p in range(3) for k in range(5)}
    needle_map = {t: (fact, query) for t, fact, query in needle_specs}

    rng = random.Random(999)
    turns = []
    needles = []
    ambigs = []

    for t in range(500):
        ep = t // 20
        _, sents = episodes[ep]
        if t in needle_map:
            fact, query = needle_map[t]
            turns.append(fact)
            needles.append((t, fact, query))
        elif t in ambig_plan:
            ep_i, p_idx = ambig_plan[t]
            turns.append(ambig_utterances[p_idx])
            ambigs.append((t, ep_i, p_idx, ambig_utterances[p_idx]))
        else:
            # Combine 1-2 topical sentences naturally to vary turn phrasing across the 20-turn episode
            base = sents[t % len(sents)]
            extra = sents[(t * 3 + 1) % len(sents)]
            text = base if (t % 2 == 0) else (base + " Also, " + extra[0].lower() + extra[1:])
            turns.append(text)

    return turns, episodes, needles, ambigs


def run_exp4_real_english_384d():
    print("\n==========================================================================")
    print("  EXP 4: REAL ENGLISH 500-TURN CONVERSATION BENCHMARK AT D = 384")
    print("         Correlated lexical/subword 384D embeddings (25 real topics)")
    print("==========================================================================")
    DIM = 384
    emb = TextEmbedder384(dim=DIM)
    turns, episodes, needles, ambigs = build_real_english_500_turn_corpus()

    vecs = [emb.embed(t) for t in turns]

    # Measure realistic pairwise correlation of real text embeddings
    rng = random.Random(55)
    same_ep_cos = [cos_sim(vecs[e * 20 + 2], vecs[e * 20 + 7]) for e in range(25)]
    diff_ep_cos = [cos_sim(vecs[e * 20 + 2], vecs[((e + 5) % 25) * 20 + 7]) for e in range(25)]
    print(f"  Real-text 384D embedding stats: same-episode cos={sum(same_ep_cos)/25:.3f}, diff-episode cos={sum(diff_ep_cos)/25:.3f}")

    # Linear Multi-EMA at 384D (4 x 384 = 1536D)
    class EMA384:
        def __init__(self):
            self.leaks = (0.88, 0.45, 0.20, 0.08)
            self.reset()
        def reset(self):
            self.bands = [[0.0] * DIM for _ in self.leaks]
        def process(self, v):
            for b, a in enumerate(self.leaks):
                self.bands[b] = [(1.0 - a) * s + a * x for s, x in zip(self.bands[b], v)]
            return [x for band in self.bands for x in band]
        def probe(self, v):
            return [(1.0 - a) * s + a * x for b, a in enumerate(self.leaks) for s, x in zip(self.bands[b], v)]

    ema = EMA384()
    v3 = V3Client(dim=DIM, out_dim=128, seed=42)

    mem_ema, mem_v3_out, mem_v3_fp = [], [], []
    t0 = time.perf_counter()
    for v in vecs:
        fp, o = v3.process(v)
        mem_v3_fp.append(fp); mem_v3_out.append(o)
    t_v3 = (time.perf_counter() - t0) * 1000.0 / len(vecs)
    for v in vecs:
        mem_ema.append(ema.process(v))

    print(f"  v3.2 384D -> 128D ingestion latency: {t_v3:.2f} ms/turn")

    # Task A: Real-English Long-Horizon Needle Recall (10 real questions, 115-475 turns back)
    res_rag_A, res_ema_A, res_v3_A, res_v3_dual_A = [], [], [], []
    for t_idx, fact, query in needles:
        qv = emb.embed(query)
        _, qo = v3.probe_cue(qv)
        res_rag_A.append(eval_ranks([cos_sim(qv, m) for m in vecs], t_idx))
        res_ema_A.append(eval_ranks([cos_sim(qv, m[:DIM]) for m in mem_ema], t_idx))
        res_v3_A.append(eval_ranks([cos_sim(qo[:32], m[:32]) for m in mem_v3_out], t_idx))
        # Dual-path: fuse raw cue + v3 fast band (what HyperCortex bridge actually does!)
        res_v3_dual_A.append(eval_ranks([0.65 * cos_sim(qv, vecs[i]) + 0.35 * cos_sim(qo[:32], mem_v3_out[i][:32]) for i in range(len(vecs))], t_idx))

    # Task B: Real-English Ambiguous Follow-Up Disambiguation (15 verbatim ambiguous turns)
    res_rag_B, res_ema_B, res_v3_B, res_v3_fp_B = [], [], [], []
    for t_idx, ep_i, p_idx, utt in ambigs:
        _, sents = episodes[ep_i]
        ema.reset(); v3.reset()
        # Replay 5 natural sentences from episode ep_i (different order than training)
        for k in range(5):
            ctx_v = emb.embed(sents[(k * 2 + 1) % len(sents)])
            ema.process(ctx_v); v3.process(ctx_v)
        qv = emb.embed(utt)
        q_ema = ema.probe(qv)
        qfp, qo = v3.probe(qv)

        res_rag_B.append(eval_ranks([cos_sim(qv, m) for m in vecs], t_idx))
        res_ema_B.append(eval_ranks([cos_sim(q_ema, m) for m in mem_ema], t_idx))
        res_v3_B.append(eval_ranks([cos_sim(qo, m) for m in mem_v3_out], t_idx))
        res_v3_fp_B.append(eval_ranks([-hamming64(qfp, m) for m in mem_v3_fp], t_idx))

    # Task C: Real-English Zero-Storage Topic Novelty Detection
    # Consolidate 15 episodes' topic centroids into v3.2 (384D!), test novelty against 10 UNSEEN episodes!
    v3.reset_all()
    ep_centroids = []
    for _, sents in episodes:
        c = [0.0] * DIM
        for s in sents[:4]:
            sv = emb.embed(s)
            c = [c[k] + sv[k] for k in range(DIM)]
        ep_centroids.append(normalize(c))

    for _ in range(3):
        ord_e = list(range(15)); rng.shuffle(ord_e)
        for idx in ord_e:
            v3.consolidate(ep_centroids[idx], streaming=False)

    # Test on HELD-OUT sentences (sents[4..6]) from the 15 familiar topics vs 10 unseen topics!
    fam_s = [v3.surprise(emb.embed(episodes[e][1][k])) for e in range(15) for k in [4, 5, 6]]
    nov_s = [v3.surprise(emb.embed(episodes[e][1][k])) for e in range(15, 25) for k in [4, 5, 6]]
    auroc_text = compute_auroc(fam_s, nov_s)

    v3.close()

    def fmt_r(res):
        r1 = 100.0 * sum(x[0] for x in res) / len(res)
        r5 = 100.0 * sum(x[1] for x in res) / len(res)
        mrr = sum(x[2] for x in res) / len(res)
        return f"R@1={r1:5.1f}%  R@5={r5:5.1f}%  MRR={mrr:.4f}"

    print("\n  [Real-English Task A: 10 Needle Questions, 115-475 Turns Back]")
    print(f"    Stateless Cosine RAG (384D)      : {fmt_r(res_rag_A)}")
    print(f"    Linear Multi-EMA (1536D)         : {fmt_r(res_ema_A)}")
    print(f"    v3.2 Fast Band ONLY (32D)        : {fmt_r(res_v3_A)}")
    print(f"    v3.2 Dual-Path (Raw + Fast)      : {fmt_r(res_v3_dual_A)}")

    print("\n  [Real-English Task B: 15 Verbatim Ambiguous Follow-Ups Across Episodes]")
    print(f"    Stateless Cosine RAG (384D)      : {fmt_r(res_rag_B)}")
    print(f"    Linear Multi-EMA (1536D = 6 KB!) : {fmt_r(res_ema_B)}")
    print(f"    v3.2 Context Vector (128D = 512B): {fmt_r(res_v3_B)}")
    print(f"    v3.2 basin_fp ONLY (64b = 8 B!)  : {fmt_r(res_v3_fp_B)}")

    print("\n  [Real-English Zero-Storage Topic Novelty (15 Familiar vs 10 Unseen Topics, Held-Out Sentences)]")
    print(f"    Familiar held-out surprise={sum(fam_s)/len(fam_s):.4f}, Unseen topic surprise={sum(nov_s)/len(nov_s):.4f}")
    print(f"    Zero-Storage Real-Text Topic Novelty AUROC: {auroc_text:.4f}")


if __name__ == "__main__":
    run_exp1_speed()
    run_exp2_topology_ablation()
    run_exp3_streaming_forgetting()
    run_exp4_real_english_384d()
