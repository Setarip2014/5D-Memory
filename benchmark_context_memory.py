#!/usr/bin/env python3
"""
Rigorous 500-Turn Context-Associated LLM Memory Benchmark
Compares:
  1. Original Dodec_5d_geometric_server (v1, 25D output + v1 basin_fp)
  2. Plain Stateless Cosine RAG (embedding-only baseline)
  3. Multi-Timescale Linear EMA (4-band linear ablation matching v2 decay rates)
  4. Rebuilt Dodec_5d_geometric_server_v2 (25D drop-in, 128D readout, and 64-bit basin_fp ONLY)
"""

import math
import os
import random
import struct
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
V1_BIN = os.path.join(HERE, "dodec_5d_server_v1")
V2_BIN = os.path.join(HERE, "dodec_5d_server_v2")


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(a):
    return math.sqrt(sum(x * x for x in a))


def normalize(a):
    n = norm(a)
    return [x / n for x in a] if n > 1e-12 else a[:]


def cos_sim(a, b):
    na, nb = norm(a), norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot(a, b) / (na * nb)


def hamming64(a, b):
    return (a ^ b).bit_count()


def hamming_mask(a, b, mask):
    return ((a ^ b) & mask).bit_count()


def add_vec(a, b, wa=1.0, wb=1.0):
    return [wa * x + wb * y for x, y in zip(a, b)]


def rand_unit(rng, dim):
    return normalize([rng.gauss(0.0, 1.0) for _ in range(dim)])


class DodecClient:
    def __init__(self, binary, input_dim=25, output_dim=25, steps=2, is_v2=True):
        cmd = [binary, "--steps", str(steps), "--state", "/tmp/bench_no_state_file.bin"]
        if is_v2:
            cmd += ["--input-dim", str(input_dim), "--output-dim", str(output_dim), "--seed", "42", "--quiet"]
        self.input_dim = input_dim
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        ready = self.proc.stdout.readline().decode().strip()
        assert ready == "DODEC_5D_GEOMETRIC_READY", f"Bad banner: {ready}"

    def _call(self, op, vec):
        self.proc.stdin.write(op.encode() + b"\n")
        self.proc.stdin.write(struct.pack(f"<{self.input_dim}f", *vec))
        self.proc.stdin.flush()
        fp = struct.unpack("<Q", self.proc.stdout.read(8))[0]
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        out = list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))
        return fp, out

    def process(self, vec):
        return self._call("PROCESS", vec)

    def probe(self, vec):
        return self._call("PROBE", vec)

    def probe_cue(self, vec):
        return self._call("PROBE_CUE", vec)

    def reset(self):
        self.proc.stdin.write(b"RESET\n")
        self.proc.stdin.flush()
        self.proc.stdout.read(1)

    def close(self):
        try:
            self.proc.stdin.write(b"SHUTDOWN\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


class MultiTimescaleEMA:
    """Honest linear ablation: 4 exponential moving averages matching v2's exact band leaks."""
    def __init__(self, dim=25, leaks=(0.88, 0.45, 0.20, 0.08)):
        self.dim = dim
        self.leaks = leaks
        self.reset()

    def reset(self):
        self.bands = [[0.0] * self.dim for _ in self.leaks]

    def process(self, vec):
        for b, a in enumerate(self.leaks):
            self.bands[b] = [(1.0 - a) * s + a * x for s, x in zip(self.bands[b], vec)]
        return self.get_state()

    def probe(self, vec):
        out = []
        for b, a in enumerate(self.leaks):
            out.extend([(1.0 - a) * s + a * x for s, x in zip(self.bands[b], vec)])
        return out

    def probe_cue(self, vec):
        # Stateless fast cue = just band 0 from zero
        a = self.leaks[0]
        return [a * x for x in vec]

    def get_state(self):
        out = []
        for b in self.bands:
            out.extend(b)
        return out


def eval_ranks(scores, target_idx):
    # Higher score is better
    target_score = scores[target_idx]
    rank = 1 + sum(1 for i, s in enumerate(scores) if i != target_idx and s > target_score)
    return (1 if rank == 1 else 0), (1 if rank <= 5 else 0), 1.0 / rank


def run_benchmark():
    DIM = 25
    rng = random.Random(2026)

    # Generate 25 distinct episode topic prototypes + 5 generic ambiguous utterance prototypes
    N_EPISODES = 25
    TURNS_PER_EP = 20
    TOTAL_TURNS = N_EPISODES * TURNS_PER_EP  # 500 turns
    topics = [rand_unit(rng, DIM) for _ in range(N_EPISODES)]
    ambig_phrases = [rand_unit(rng, DIM) for _ in range(5)]

    # Build the 500-turn stream:
    # - Turns are generated around their episode topic + per-turn content
    # - 10 distinct "needles" injected at early/mid turns (turns 25..385)
    # - 15 ambiguous follow-up turns placed in 15 different episodes (3 phrases x 5 episodes each),
    #   where the turn itself is almost purely the generic ambiguous phrase (0.90*phrase + 0.10*noise)
    #   preceded by episode topic context!
    stream = []
    needles = []  # (turn_idx, needle_vec)
    ambigs = []   # (turn_idx, ep_idx, phrase_idx, phrase_vec)

    needle_turns = {25, 65, 105, 145, 185, 225, 265, 305, 345, 385}
    # Put 5 copies of each of 3 ambiguous phrases across 15 episodes (at turn 12 of each episode)
    ambig_plan = {}
    for p_idx in range(3):
        for k in range(5):
            ep = p_idx * 5 + k
            turn_i = ep * TURNS_PER_EP + 12
            ambig_plan[turn_i] = (ep, p_idx)

    for t in range(TOTAL_TURNS):
        ep = t // TURNS_PER_EP
        if t in needle_turns:
            # Unique needle fact embedded inside the episode
            n_vec = rand_unit(rng, DIM)
            vec = normalize(add_vec(n_vec, topics[ep], 0.85, 0.35))
            needles.append((t, n_vec))
        elif t in ambig_plan:
            ep_i, p_idx = ambig_plan[t]
            # Almost identical generic phrase ("yeah let's try that") across 5 different episodes!
            vec = normalize(add_vec(ambig_phrases[p_idx], rand_unit(rng, DIM), 0.96, 0.12))
            ambigs.append((t, ep_i, p_idx, ambig_phrases[p_idx]))
        else:
            # Normal conversational turn in episode ep
            vec = normalize(add_vec(topics[ep], rand_unit(rng, DIM), 0.72, 0.55))
        stream.append(vec)

    # Initialize all engines
    v1 = DodecClient(V1_BIN, input_dim=DIM, output_dim=25, steps=2, is_v2=False)
    v2_25 = DodecClient(V2_BIN, input_dim=DIM, output_dim=25, steps=2, is_v2=True)
    v2_128 = DodecClient(V2_BIN, input_dim=DIM, output_dim=128, steps=2, is_v2=True)
    ema = MultiTimescaleEMA(dim=DIM)

    # Ingest all 500 turns and measure latency
    mem_raw = []
    mem_v1_out, mem_v1_fp = [], []
    mem_v2_25_out, mem_v2_25_fp = [], []
    mem_v2_128_out, mem_v2_128_fp = [], []
    mem_ema = []

    t0 = time.perf_counter()
    for v in stream:
        fp, o = v1.process(v)
        mem_v1_fp.append(fp); mem_v1_out.append(o)
    t_v1 = (time.perf_counter() - t0) * 1000.0 / TOTAL_TURNS

    t0 = time.perf_counter()
    for v in stream:
        fp, o = v2_25.process(v)
        mem_v2_25_fp.append(fp); mem_v2_25_out.append(o)
    t_v2_25 = (time.perf_counter() - t0) * 1000.0 / TOTAL_TURNS

    t0 = time.perf_counter()
    for v in stream:
        fp, o = v2_128.process(v)
        mem_v2_128_fp.append(fp); mem_v2_128_out.append(o)
    t_v2_128 = (time.perf_counter() - t0) * 1000.0 / TOTAL_TURNS

    for v in stream:
        mem_raw.append(v)
        mem_ema.append(ema.process(v))

    print("=========================================================================")
    print("  500-TURN CONTEXT-ASSOCIATED MEMORY BENCHMARK")
    print("=========================================================================")
    print(f"Ingestion Latency (500 turns, steps=2):")
    print(f"  v1 (original 25D) : {t_v1:.3f} ms/turn")
    print(f"  v2 (rebuilt  25D) : {t_v2_25:.3f} ms/turn  ({t_v1/t_v2_25:.2f}x speedup)")
    print(f"  v2 (rebuilt 128D) : {t_v2_128:.3f} ms/turn  ({t_v1/t_v2_128:.2f}x speedup)")

    # -----------------------------------------------------------------
    # TASK A: 300+ Turn Needle-in-a-Haystack Recall (from unrelated Ep 25)
    # -----------------------------------------------------------------
    # We test noisy cue queries (needle + noise sigma=0.45) at turn 500!
    systems_A = {
        "v1 Original (25D output)": [],
        "v1 Original (basin_fp 64b)": [],
        "Stateless Cosine RAG (25D)": [],
        "Linear Multi-EMA (100D)": [],
        "v2 Rebuilt (25D output, fast cue)": [],
        "v2 Rebuilt (128D output, fast cue)": [],
        "v2 Rebuilt (basin_fp 16b fast ONLY)": [],
    }
    # For v2 fast band: in 25D output, band 0 is indices 0..6 (7 dims); in 128D, band 0 is 0..31 (32 dims)
    for t_idx, n_vec in needles:
        # 5 noisy query trials per needle = 50 total needle recall queries
        for _ in range(5):
            q = normalize(add_vec(n_vec, rand_unit(rng, DIM), 0.85, 0.48))

            # v1 (only has PROCESS — note: mutates state)
            q_v1_fp, q_v1_out = v1.process(q)
            systems_A["v1 Original (25D output)"].append(
                eval_ranks([cos_sim(q_v1_out, m) for m in mem_v1_out], t_idx)
            )
            systems_A["v1 Original (basin_fp 64b)"].append(
                eval_ranks([-hamming64(q_v1_fp, m) for m in mem_v1_fp], t_idx)
            )

            # Stateless RAG
            systems_A["Stateless Cosine RAG (25D)"].append(
                eval_ranks([cos_sim(q, m) for m in mem_raw], t_idx)
            )

            # Linear Multi-EMA (fast cue band = first 25 dims)
            q_ema_cue = ema.probe_cue(q)
            systems_A["Linear Multi-EMA (100D)"].append(
                eval_ranks([cos_sim(q_ema_cue, m[:DIM]) for m in mem_ema], t_idx)
            )

            # v2 PROBE_CUE (non-mutating stateless cue resonance against fast band!)
            q_v2_25_fp, q_v2_25_out = v2_25.probe_cue(q)
            q_v2_128_fp, q_v2_128_out = v2_128.probe_cue(q)

            systems_A["v2 Rebuilt (25D output, fast cue)"].append(
                eval_ranks([cos_sim(q_v2_25_out[:7], m[:7]) for m in mem_v2_25_out], t_idx)
            )
            systems_A["v2 Rebuilt (128D output, fast cue)"].append(
                eval_ranks([cos_sim(q_v2_128_out[:32], m[:32]) for m in mem_v2_128_out], t_idx)
            )
            systems_A["v2 Rebuilt (basin_fp 16b fast ONLY)"].append(
                eval_ranks([-hamming_mask(q_v2_128_fp, m, 0xFFFF) for m in mem_v2_128_fp], t_idx)
            )

    print("\n-------------------------------------------------------------------------")
    print("  TASK A: Long-Horizon Needle Recall (50 queries, 115-475 turns back)")
    print("          Noisy cue queried from an unrelated active episode")
    print("-------------------------------------------------------------------------")
    print(f"{'System':38s} | {'R@1':>7s} | {'R@5':>7s} | {'MRR':>7s}")
    print("-" * 73)
    for name, res in systems_A.items():
        r1 = sum(x[0] for x in res) / len(res) * 100
        r5 = sum(x[1] for x in res) / len(res) * 100
        mrr = sum(x[2] for x in res) / len(res)
        print(f"{name:38s} | {r1:6.1f}% | {r5:6.1f}% | {mrr:7.4f}")

    # -----------------------------------------------------------------
    # TASK B: Ambiguous Context-Dependent Disambiguation
    # -----------------------------------------------------------------
    # Re-enter episode `ep_i` for 4 turns, then utter the SAME generic ambiguous phrase.
    # Must retrieve the EXACT turn `t_idx` from that episode (not the 4 other identical utterances
    # in other episodes, nor other turns in the same episode)!
    systems_B = {
        "v1 Original (25D output)": [],
        "v1 Original (basin_fp 64b)": [],
        "Stateless Cosine RAG (25D)": [],
        "Linear Multi-EMA (100D)": [],
        "v2 Rebuilt (25D output, PROBE)": [],
        "v2 Rebuilt (128D output, PROBE)": [],
        "v2 Rebuilt (basin_fp 64b ONLY)": [],
    }

    for t_idx, ep_i, p_idx, p_vec in ambigs:
        # 3 trials per ambiguous memory = 45 contextual disambiguation queries
        for _ in range(3):
            # Re-establish 5 turns of episode ep_i context cleanly
            v2_25.reset(); v2_128.reset(); ema.reset()
            # Also push v1 through the same 5 turns
            for _step in range(5):
                ctx_turn = normalize(add_vec(topics[ep_i], rand_unit(rng, DIM), 0.72, 0.55))
                v1.process(ctx_turn)
                v2_25.process(ctx_turn)
                v2_128.process(ctx_turn)
                ema.process(ctx_turn)

            # Now utter the ambiguous follow-up!
            q = normalize(add_vec(p_vec, rand_unit(rng, DIM), 0.96, 0.12))

            q_v1_fp, q_v1_out = v1.process(q)
            q_ema = ema.probe(q)
            q_v2_25_fp, q_v2_25_out = v2_25.probe(q)
            q_v2_128_fp, q_v2_128_out = v2_128.probe(q)

            systems_B["v1 Original (25D output)"].append(
                eval_ranks([cos_sim(q_v1_out, m) for m in mem_v1_out], t_idx)
            )
            systems_B["v1 Original (basin_fp 64b)"].append(
                eval_ranks([-hamming64(q_v1_fp, m) for m in mem_v1_fp], t_idx)
            )
            systems_B["Stateless Cosine RAG (25D)"].append(
                eval_ranks([cos_sim(q, m) for m in mem_raw], t_idx)
            )
            systems_B["Linear Multi-EMA (100D)"].append(
                eval_ranks([cos_sim(q_ema, m) for m in mem_ema], t_idx)
            )
            systems_B["v2 Rebuilt (25D output, PROBE)"].append(
                eval_ranks([cos_sim(q_v2_25_out, m) for m in mem_v2_25_out], t_idx)
            )
            systems_B["v2 Rebuilt (128D output, PROBE)"].append(
                eval_ranks([cos_sim(q_v2_128_out, m) for m in mem_v2_128_out], t_idx)
            )
            systems_B["v2 Rebuilt (basin_fp 64b ONLY)"].append(
                eval_ranks([-hamming64(q_v2_128_fp, m) for m in mem_v2_128_fp], t_idx)
            )

    print("\n-------------------------------------------------------------------------")
    print("  TASK B: Ambiguous Context-Dependent Disambiguation (45 queries)")
    print("          Identical phrasing in 5 different episodes; must match context")
    print("-------------------------------------------------------------------------")
    print(f"{'System':38s} | {'R@1':>7s} | {'R@5':>7s} | {'MRR':>7s}")
    print("-" * 73)
    for name, res in systems_B.items():
        r1 = sum(x[0] for x in res) / len(res) * 100
        r5 = sum(x[1] for x in res) / len(res) * 100
        mrr = sum(x[2] for x in res) / len(res)
        print(f"{name:38s} | {r1:6.1f}% | {r5:6.1f}% | {mrr:7.4f}")

    # -----------------------------------------------------------------
    # TASK C: Order-Sensitive Trajectory Disambiguation (A -> B vs B -> A)
    # -----------------------------------------------------------------
    # Two distinct 4-turn trajectories share the EXACT SAME unordered topics {A, B}
    # and end in the SAME query Q:
    #   Traj 1: A, A, B, Q
    #   Traj 2: B, B, A, Q
    # Plus 200 distractor turns. Can each system tell Traj 1's Q from Traj 2's Q?
    print("\n-------------------------------------------------------------------------")
    print("  TASK C: Order-Sensitive Trajectory Disambiguation (A->B vs B->A)")
    print("          30 pairs (60 queries) distinguishing reversed topic order")
    print("-------------------------------------------------------------------------")
    v2_128.reset(); ema.reset()
    c_scores = {
        "Stateless Cosine RAG (25D)": [],
        "Linear Multi-EMA (100D)": [],
        "v2 Rebuilt (25D output, PROBE)": [],
        "v2 Rebuilt (128D output, PROBE)": [],
        "v2 Rebuilt (basin_fp 64b ONLY)": [],
    }
    for trial in range(30):
        A = rand_unit(rng, DIM)
        B = rand_unit(rng, DIM)
        Q = rand_unit(rng, DIM)

        # Store Traj 1 (A, A, B, Q) and Traj 2 (B, B, A, Q)
        def run_traj(seq):
            v2_25.reset(); v2_128.reset(); ema.reset()
            for x in seq[:-1]:
                v2_25.process(x); v2_128.process(x); ema.process(x)
            fp25, o25 = v2_25.probe(seq[-1])
            fp128, o128 = v2_128.probe(seq[-1])
            eo = ema.probe(seq[-1])
            return seq[-1], eo, o25, o128, fp128

        r1_raw, r1_ema, r1_25, r1_128, r1_fp = run_traj([A, A, B, Q])
        r2_raw, r2_ema, r2_25, r2_128, r2_fp = run_traj([B, B, A, Q])

        # Query both noisy versions of Traj 1 and Traj 2
        for target_idx, base_seq in [(0, [A, A, B, Q]), (1, [B, B, A, Q])]:
            noisy_seq = [normalize(add_vec(x, rand_unit(rng, DIM), 0.9, 0.35)) for x in base_seq]
            q_raw, q_ema, q_25, q_128, q_fp = run_traj(noisy_seq)

            c_scores["Stateless Cosine RAG (25D)"].append(
                1 if (cos_sim(q_raw, r1_raw) > cos_sim(q_raw, r2_raw)) == (target_idx == 0) else 0
            )
            c_scores["Linear Multi-EMA (100D)"].append(
                1 if (cos_sim(q_ema, r1_ema) > cos_sim(q_ema, r2_ema)) == (target_idx == 0) else 0
            )
            c_scores["v2 Rebuilt (25D output, PROBE)"].append(
                1 if (cos_sim(q_25, r1_25) > cos_sim(q_25, r2_25)) == (target_idx == 0) else 0
            )
            c_scores["v2 Rebuilt (128D output, PROBE)"].append(
                1 if (cos_sim(q_128, r1_128) > cos_sim(q_128, r2_128)) == (target_idx == 0) else 0
            )
            c_scores["v2 Rebuilt (basin_fp 64b ONLY)"].append(
                1 if (hamming64(q_fp, r1_fp) < hamming64(q_fp, r2_fp)) == (target_idx == 0) else 0
            )

    for name, hits in c_scores.items():
        print(f"{name:38s} | Accuracy: {100.0 * sum(hits) / len(hits):5.1f}%  (chance = 50.0%)")

    # -----------------------------------------------------------------
    # TASK D: Long-Session Stability & State Save/Load Exactness
    # -----------------------------------------------------------------
    print("\n-------------------------------------------------------------------------")
    print("  TASK D: 1,000-Turn Stability & Exact Save/Load Verification (v2)")
    print("-------------------------------------------------------------------------")
    v2_128.reset()
    vals = []
    for _ in range(1000):
        _, o = v2_128.process([rng.gauss(0.0, 0.5) for _ in range(DIM)])
        vals.append(o)
    last100 = [x for row in vals[-100:] for x in row]
    frac_neg = 100.0 * sum(1 for x in last100 if x < 0) / len(last100)
    mean_v = sum(last100) / len(last100)
    std_v = math.sqrt(sum((x - mean_v) ** 2 for x in last100) / len(last100))
    print(f"After 1,000 turns N(0, 0.5): mean={mean_v:+.4f}, std={std_v:.4f}, neg={frac_neg:.1f}% (ideal ~50%)")

    # Save/Load bit-exactness check
    sf = "/tmp/dodec_v2_exact_test.bin"
    if os.path.exists(sf):
        os.remove(sf)
    cli_a = DodecClient(V2_BIN, input_dim=DIM, output_dim=128, steps=2, is_v2=True)
    cli_a.proc.kill()  # restart with actual state file
    p_a = subprocess.Popen(
        [V2_BIN, "--steps", "2", "--input-dim", "25", "--output-dim", "128", "--seed", "42", "--state", sf, "--quiet"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    assert p_a.stdout.readline().decode().strip() == "DODEC_5D_GEOMETRIC_READY"
    for _ in range(20):
        v = [rng.gauss(0, 1) for _ in range(25)]
        p_a.stdin.write(b"PROCESS\n" + struct.pack("<25f", *v)); p_a.stdin.flush()
        p_a.stdout.read(8 + 4 + 128 * 4)
    p_a.stdin.write(b"SAVE_STATE\n"); p_a.stdin.flush()
    saved_ok = struct.unpack("<B", p_a.stdout.read(1))[0]
    test_v = [rng.gauss(0, 1) for _ in range(25)]
    p_a.stdin.write(b"PROCESS\n" + struct.pack("<25f", *test_v)); p_a.stdin.flush()
    fp_a = struct.unpack("<Q", p_a.stdout.read(8))[0]
    sz_a = struct.unpack("<I", p_a.stdout.read(4))[0]
    out_a = struct.unpack(f"<{sz_a}f", p_a.stdout.read(4 * sz_a))
    p_a.kill()

    p_b = subprocess.Popen(
        [V2_BIN, "--steps", "2", "--input-dim", "25", "--output-dim", "128", "--seed", "42", "--state", sf, "--quiet"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    assert p_b.stdout.readline().decode().strip() == "DODEC_5D_GEOMETRIC_READY"
    p_b.stdin.write(b"PROCESS\n" + struct.pack("<25f", *test_v)); p_b.stdin.flush()
    fp_b = struct.unpack("<Q", p_b.stdout.read(8))[0]
    sz_b = struct.unpack("<I", p_b.stdout.read(4))[0]
    out_b = struct.unpack(f"<{sz_b}f", p_b.stdout.read(4 * sz_b))
    p_b.kill()
    max_diff = max(abs(x - y) for x, y in zip(out_a, out_b))
    print(f"State save/load bit-exactness: saved={bool(saved_ok)}, fp_match={fp_a == fp_b}, max_out_diff={max_diff:.2e}")

    v1.close(); v2_25.close(); v2_128.close()


if __name__ == "__main__":
    run_benchmark()
