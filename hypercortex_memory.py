#!/usr/bin/env python3
"""
hypercortex_memory.py - Production Python SDK & Local-LLM Memory Bridge
for Dodec_5d_geometric_server_v3 (v3.2).

Zero external Python dependencies (standard library only).
Supports:
  - Built-in 384D lexical/subword embedder OR Ollama /api/embeddings (e.g., nomic-embed-text)
  - Non-mutating dual-path retrieval (sudden long-horizon cue jumps + ambiguous context tracking)
  - 64-bit basin_fp Hamming pre-filtering (8 bytes/memory)
  - Calibrated match confidence (prevents hallucinated certainty on weak matches)
  - Zero-storage predictive surprise novelty detection + automatic streaming consolidation
  - Persistent disk save/load (binary 5D universe + JSON memory ledger)
  - Drop-in Ollama chat wrapper for Dolphin Mistral (or any local Ollama model)

Usage:
  python3 hypercortex_memory.py --self-test
  python3 hypercortex_memory.py --chat --model dolphin-mistral
"""

import argparse
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import time
import urllib.request
import urllib.error
from dataclasses import dataclass, asdict
from typing import Any, Callable, Dict, List, Optional, Tuple


# =====================================================================
#  MATH & EMBEDDERS (ZERO DEPENDENCIES)
# =====================================================================
def _norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _normalize(v: List[float]) -> List[float]:
    n = _norm(v)
    return [x / n for x in v] if n > 1e-12 else v[:]


def _cos(a: List[float], b: List[float]) -> float:
    na, nb = _norm(a), _norm(b)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class HashSubwordEmbedder:
    """Fast deterministic zero-dependency lexical + subword 384D embedder."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self._cache: Dict[str, Tuple[int, float, int, float]] = {}

    def _feat(self, key: str) -> Tuple[int, float, int, float]:
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        i1, i2, s1, s2 = struct.unpack("<HHBB", h[:6])
        res = (
            i1 % self.dim,
            1.0 if (s1 & 1) else -1.0,
            i2 % self.dim,
            1.0 if (s2 & 1) else -1.0,
        )
        self._cache[key] = res
        return res

    def embed(self, text: str) -> List[float]:
        toks = re.findall(r"[a-z0-9']+", text.lower())
        vec = [0.0] * self.dim
        for w in toks:
            if len(w) <= 2:
                continue
            i1, s1, i2, s2 = self._feat("w:" + w)
            vec[i1] += 1.4 * s1
            vec[i2] += 1.4 * s2
            if len(w) >= 4:
                for k in range(len(w) - 3):
                    c1, cs1, c2, cs2 = self._feat("c:" + w[k : k + 4])
                    vec[c1] += 0.35 * cs1
                    vec[c2] += 0.35 * cs2
        for k in range(len(toks) - 1):
            b1, bs1, b2, bs2 = self._feat("b:" + toks[k] + "_" + toks[k + 1])
            vec[b1] += 0.9 * bs1
            vec[b2] += 0.9 * bs2
        return _normalize(vec)


class OllamaEmbedder:
    """Uses a local Ollama server (/api/embeddings) for neural dense embeddings."""

    def __init__(self, model: str = "nomic-embed-text", host: str = "http://localhost:11434"):
        self.model = model
        self.host = host.rstrip("/")
        probe = self.embed("dimension probe")
        self.dim = len(probe)

    def embed(self, text: str) -> List[float]:
        payload = json.dumps({"model": self.model, "prompt": text}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return _normalize([float(x) for x in data["embedding"]])


# =====================================================================
#  LOW-LEVEL C++ SERVER CLIENT
# =====================================================================
class Dodec5DClient:
    """Binary stdio IPC client for dodec_5d_server_v3."""

    def __init__(
        self,
        binary: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dodec_5d_server_v3"),
        input_dim: int = 384,
        output_dim: int = 128,
        steps: int = 2,
        seed: int = 42,
        lr: float = 0.85,
        dream_replay: int = 0,
        poly: str = "dodec",
        lattice: str = "5d",
        stream_rule: str = "hippo_replay",
        mode: str = "vector",
        state_file: str = "hypercortex_universe.bin",
        quiet: bool = True,
    ):
        self.mode = mode
        self.input_dim = 20 if mode == "spherical3d" else input_dim
        self.output_dim = output_dim
        cmd = [
            binary,
            "--steps", str(steps),
            "--input-dim", str(input_dim),
            "--output-dim", str(output_dim),
            "--seed", str(seed),
            "--lr", str(lr),
            "--dream-replay", str(dream_replay),
            "--poly", poly,
            "--lattice", lattice,
            "--stream-rule", stream_rule,
            "--mode", mode,
            "--state", state_file,
        ]
        if quiet:
            cmd.append("--quiet")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if quiet else None,
        )
        banner = self.proc.stdout.readline().decode("utf-8").strip()
        if banner != "DODEC_5D_PLASTIC_V3_READY":
            raise RuntimeError(f"Unexpected v3 server banner: {banner!r}")

    def _send_vec(self, op: str, vec: List[float]) -> None:
        if len(vec) != self.input_dim:
            raise ValueError(f"Expected {self.input_dim}-dim vector, got {len(vec)}")
        self.proc.stdin.write(op.encode("ascii") + b"\n")
        self.proc.stdin.write(struct.pack(f"<{self.input_dim}f", *vec))
        self.proc.stdin.flush()

    def _read_fp_vec(self) -> Tuple[int, List[float]]:
        fp = struct.unpack("<Q", self.proc.stdout.read(8))[0]
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        out = list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))
        return fp, out

    def _read_vec(self) -> List[float]:
        sz = struct.unpack("<I", self.proc.stdout.read(4))[0]
        return list(struct.unpack(f"<{sz}f", self.proc.stdout.read(4 * sz)))

    def process(self, vec: List[float]) -> Tuple[int, List[float]]:
        self._send_vec("PROCESS", vec)
        return self._read_fp_vec()

    def probe(self, vec: List[float]) -> Tuple[int, List[float]]:
        self._send_vec("PROBE", vec)
        return self._read_fp_vec()

    def probe_cue(self, vec: List[float]) -> Tuple[int, List[float]]:
        self._send_vec("PROBE_CUE", vec)
        return self._read_fp_vec()

    def consolidate(self, vec: List[float], streaming: bool = True) -> Tuple[float, int, List[float]]:
        self._send_vec("CONSOLIDATE_STREAM" if streaming else "CONSOLIDATE", vec)
        surp = struct.unpack("<f", self.proc.stdout.read(4))[0]
        fp, out = self._read_fp_vec()
        return surp, fp, out

    def recall_attractor(self, vec: List[float]) -> Tuple[float, int, List[float], List[float]]:
        self._send_vec("RECALL_ATTRACTOR", vec)
        energy = struct.unpack("<f", self.proc.stdout.read(4))[0]
        fp, out = self._read_fp_vec()
        recon = self._read_vec()
        return energy, fp, out, recon

    def surprise(self, vec: List[float]) -> float:
        self._send_vec("SURPRISE", vec)
        return struct.unpack("<f", self.proc.stdout.read(4))[0]

    def get_vertices(self) -> List[Tuple[float, float, float]]:
        self.proc.stdin.write(b"GET_VERTICES\n")
        self.proc.stdin.flush()
        n = struct.unpack("<I", self.proc.stdout.read(4))[0]
        raw = struct.unpack(f"<{3 * n}f", self.proc.stdout.read(12 * n))
        return [(raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]) for i in range(n)]

    def reset(self) -> None:
        self.proc.stdin.write(b"RESET\n")
        self.proc.stdin.flush()
        self.proc.stdout.read(1)

    def reset_all(self) -> None:
        self.proc.stdin.write(b"RESET_ALL\n")
        self.proc.stdin.flush()
        self.proc.stdout.read(1)

    def save_state(self) -> bool:
        self.proc.stdin.write(b"SAVE_STATE\n")
        self.proc.stdin.flush()
        return bool(struct.unpack("<B", self.proc.stdout.read(1))[0])

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"SHUTDOWN\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()

    def __enter__(self) -> "Dodec5DClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# =====================================================================
#  HIGH-LEVEL CONTEXT-ASSOCIATED MEMORY ENGINE
# =====================================================================
@dataclass
class MemoryRecord:
    turn_id: int
    role: str
    text: str
    timestamp: float
    basin_fp: int
    surprise: float
    consolidated: bool
    context_vec: List[float]
    raw_vec: List[float]
    metadata: Dict[str, Any]


@dataclass
class RetrievalHit:
    record: MemoryRecord
    score: float
    cue_score: float
    context_score: float
    hamming_dist: int
    confidence: str  # "HIGH", "MEDIUM", "LOW", "NONE"


class HyperCortexMemory:
    """
    Trajectory-aware context-associated memory store backed by dodec_5d_server_v3.

    Combines:
      1. Dual-path scoring: sudden cue jumps (raw + fast band) AND contextual trajectories
         (128D multi-timescale vector + 64-bit basin_fp Hamming similarity)
      2. Zero-storage predictive surprise novelty trigger for automatic in-weight consolidation
      3. Calibrated confidence scoring (absolute resonance + top-1/top-2 margin gap)
    """

    def __init__(
        self,
        storage_prefix: str = "hypercortex_mem",
        binary: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dodec_5d_server_v3"),
        embedder: Optional[Any] = None,
        output_dim: int = 128,
        dream_replay: int = 4,
        novelty_threshold: float = 0.20,
    ):
        self.embedder = embedder if embedder is not None else HashSubwordEmbedder(dim=384)
        self.storage_prefix = storage_prefix
        self.bin_path = f"{storage_prefix}.universe.bin"
        self.ledger_path = f"{storage_prefix}.ledger.json"
        self.novelty_threshold = novelty_threshold
        self.output_dim = output_dim
        self.fast_slice = output_dim // 4

        self.engine = Dodec5DClient(
            binary=binary,
            input_dim=self.embedder.dim,
            output_dim=output_dim,
            dream_replay=dream_replay,
            state_file=self.bin_path,
        )
        self.records: List[MemoryRecord] = []
        self._load_ledger()

    def _load_ledger(self) -> None:
        if not os.path.exists(self.ledger_path):
            return
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            raw_list = json.load(f)
        self.records = [MemoryRecord(**item) for item in raw_list]

    def save(self) -> None:
        self.engine.save_state()
        with open(self.ledger_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in self.records], f)

    def add_turn(
        self,
        text: str,
        role: str = "user",
        metadata: Optional[Dict[str, Any]] = None,
        auto_consolidate: bool = True,
    ) -> MemoryRecord:
        vec = self.embedder.embed(text)
        surp = self.engine.surprise(vec)
        fp, ctx = self.engine.process(vec)
        consolidated = False
        if auto_consolidate and (len(self.records) < 5 or surp >= self.novelty_threshold):
            self.engine.consolidate(vec, streaming=True)
            consolidated = True

        rec = MemoryRecord(
            turn_id=len(self.records),
            role=role,
            text=text,
            timestamp=time.time(),
            basin_fp=fp,
            surprise=surp,
            consolidated=consolidated,
            context_vec=ctx,
            raw_vec=vec,
            metadata=metadata or {},
        )
        self.records.append(rec)
        return rec

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "auto",
        exclude_recent: int = 0,
        hamming_prefilter: int = 0,
    ) -> List[RetrievalHit]:
        """
        Non-mutating retrieval supporting:
          - mode="cue"     : prioritizes long-horizon sudden needle jumps
          - mode="context" : prioritizes trajectory-matched contextual disambiguation
          - mode="auto"    : evaluates BOTH paths and takes the stronger calibrated resonance
        """
        if not self.records:
            return []
        pool = self.records[: len(self.records) - exclude_recent] if exclude_recent > 0 else self.records
        if not pool:
            return []

        qv = self.embedder.embed(query)
        q_ctx_fp, q_ctx_vec = self.engine.probe(qv)
        _, q_cue_vec = self.engine.probe_cue(qv)
        q_fast = q_cue_vec[: self.fast_slice]

        # Optional 8-byte basin_fp Hamming prefilter for very large memory banks
        candidates = pool
        if hamming_prefilter > 0 and len(pool) > hamming_prefilter:
            candidates = sorted(pool, key=lambda r: _hamming64(q_ctx_fp, r.basin_fp))[:hamming_prefilter]

        scored = []
        for rec in candidates:
            raw_c = _cos(qv, rec.raw_vec)
            fast_c = _cos(q_fast, rec.context_vec[: self.fast_slice])
            cue_s = 0.65 * raw_c + 0.35 * fast_c

            ctx_c = _cos(q_ctx_vec, rec.context_vec)
            h_dist = _hamming64(q_ctx_fp, rec.basin_fp)
            ham_s = 1.0 - (h_dist / 64.0)
            ctx_s = 0.70 * ctx_c + 0.30 * ham_s

            if mode == "cue":
                final = cue_s
            elif mode == "context":
                final = ctx_s
            else:
                # Auto mode: blend cue & context, boosting strong explicit cue hits so sudden
                # 300-turn-old needle questions aren't drowned by current topic inertia
                final = max(0.50 * cue_s + 0.50 * ctx_s, 0.85 * cue_s + 0.15 * ctx_s)

            scored.append((final, cue_s, ctx_s, h_dist, rec))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:top_k]

        # Calibrated confidence from absolute resonance AND gap to #2 candidate
        hits: List[RetrievalHit] = []
        second_score = top[1][0] if len(top) > 1 else 0.0
        for rank, (sc, cue_s, ctx_s, h_dist, rec) in enumerate(top):
            gap = (sc - second_score) if rank == 0 else 0.0
            if sc >= 0.55 and (gap >= 0.08 or sc >= 0.75):
                conf = "HIGH"
            elif sc >= 0.38:
                conf = "MEDIUM"
            elif sc >= 0.25:
                conf = "LOW"
            else:
                conf = "NONE"
            hits.append(
                RetrievalHit(
                    record=rec,
                    score=sc,
                    cue_score=cue_s,
                    context_score=ctx_s,
                    hamming_dist=h_dist,
                    confidence=conf,
                )
            )
        return hits

    def check_novelty(self, text: str) -> float:
        return self.engine.surprise(self.embedder.embed(text))

    def close(self) -> None:
        self.save()
        self.engine.close()


# =====================================================================
#  OLLAMA / DOLPHIN MISTRAL CHAT BRIDGE
# =====================================================================
class OllamaHyperCortexChat:
    """Drop-in contextual memory wrapper for Dolphin Mistral (or any local Ollama model)."""

    def __init__(
        self,
        model: str = "dolphin-mistral",
        ollama_host: str = "http://localhost:11434",
        memory: Optional[HyperCortexMemory] = None,
    ):
        self.model = model
        self.host = ollama_host.rstrip("/")
        self.memory = memory if memory is not None else HyperCortexMemory()
        self.short_history: List[Dict[str, str]] = []

    def chat(self, user_text: str, top_k: int = 4) -> Tuple[str, List[RetrievalHit]]:
        hits = self.memory.retrieve(user_text, top_k=top_k, mode="auto")
        useful = [h for h in hits if h.confidence in ("HIGH", "MEDIUM")]

        mem_block = ""
        if useful:
            lines = [
                f"- [Turn {h.record.turn_id} | {h.confidence} confidence | score={h.score:.2f} | hamming={h.hamming_dist}/64]: {h.record.text}"
                for h in useful
            ]
            mem_block = (
                "Retrieved episodic memories from HyperCortex 5D memory (use only if directly relevant; "
                "respect the confidence tags and do not claim certainty on LOW/NONE matches):\n"
                + "\n".join(lines)
            )

        messages = []
        if mem_block:
            messages.append({"role": "system", "content": mem_block})
        messages.extend(self.short_history[-6:])
        messages.append({"role": "user", "content": user_text})

        payload = json.dumps({"model": self.model, "messages": messages, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        reply = data["message"]["content"]

        self.memory.add_turn(user_text, role="user")
        self.memory.add_turn(reply, role="assistant", auto_consolidate=False)
        self.short_history.append({"role": "user", "content": user_text})
        self.short_history.append({"role": "assistant", "content": reply})
        return reply, hits


# =====================================================================
#  SELF-TEST (VERIFIES END-TO-END MEMORY, PERSISTENCE & CALIBRATION)
# =====================================================================
def run_self_test() -> None:
    prefix = "/tmp/hypercortex_selftest"
    for ext in (".universe.bin", ".ledger.json"):
        p = prefix + ext
        if os.path.exists(p):
            os.remove(p)

    print("=== HyperCortexMemory v3.2 End-to-End Self-Test ===")
    mem = HyperCortexMemory(storage_prefix=prefix, output_dim=128, dream_replay=4)

    # Episode 1: ESP32 Cardputer + buried needle
    mem.add_turn("I am flashing my M5Stack Cardputer ESP32-S3 display firmware over USB-CDC.")
    mem.add_turn("The ST7789 SPI framebuffer flickers when the clock hits 40MHz.")
    mem.add_turn("By the way, my emergency cabin router WiFi password is CopperFalcon88.")
    mem.add_turn("Yeah let's try dropping that parameter and see if stability improves.")

    # Episode 2: 20 unrelated turns about sourdough & guitar amps
    filler = [
        "My sourdough starter doubled at 76 degrees Fahrenheit after feeding dark rye flour.",
        "Cold proofing the 78 percent hydration boule overnight gave crisp oven spring.",
        "The Fender tube amp 6L6GC power tubes are biased to 38 milliamps for clean headroom.",
        "Replacing the electrolytic filter caps cured the 60 cycle power supply hum.",
        "Yeah let's try dropping that parameter and see if stability improves.",  # Same ambiguous phrasing in Episode 2!
    ] * 4
    for line in filler:
        mem.add_turn(line)

    # Save and reload from disk to verify persistence!
    mem.close()
    mem2 = HyperCortexMemory(storage_prefix=prefix, output_dim=128, dream_replay=4)
    assert len(mem2.records) == 24, f"Expected 24 persisted records, got {len(mem2.records)}"

    # Test 1: Sudden needle recall from turn 2 while active state is in Episode 2
    hits_needle = mem2.retrieve("What was the cabin router emergency WiFi password?", top_k=3)
    print(f"\n[Needle Query] Top-1 (Turn {hits_needle[0].record.turn_id}, {hits_needle[0].confidence}, score={hits_needle[0].score:.3f}):")
    print(f"  -> {hits_needle[0].record.text}")
    assert "CopperFalcon88" in hits_needle[0].record.text, "Failed needle recall!"

    # Test 2: Re-enter Episode 1 context, then utter verbatim ambiguous phrase!
    mem2.engine.reset()
    mem2.engine.process(mem2.embedder.embed("My M5Stack Cardputer ESP32-S3 SPI framebuffer is still flickering."))
    mem2.engine.process(mem2.embedder.embed("The ST7789 display clock at 40MHz needs tuning."))
    hits_amb = mem2.retrieve(
        "Yeah let's try dropping that parameter and see if stability improves.",
        top_k=3,
        mode="context",
    )
    print(f"\n[Ambiguous Context Query in Cardputer Episode] Top-1 (Turn {hits_amb[0].record.turn_id}, {hits_amb[0].confidence}, hamming={hits_amb[0].hamming_dist}/64):")
    print(f"  -> {hits_amb[0].record.text}")
    assert hits_amb[0].record.turn_id == 3, f"Expected Turn 3 (Cardputer episode), got Turn {hits_amb[0].record.turn_id}"

    # Test 3: Unrelated query should return LOW/NONE confidence (no hallucinated certainty!)
    hits_miss = mem2.retrieve("What is the boiling point of liquid helium in Kelvin?", top_k=2)
    print(f"\n[Unrelated Query Calibration] Top-1 confidence={hits_miss[0].confidence}, score={hits_miss[0].score:.3f}")
    assert hits_miss[0].confidence in ("LOW", "NONE"), f"Expected LOW/NONE, got {hits_miss[0].confidence}"

    # Test 4: Zero-storage novelty check
    s_fam = mem2.check_novelty("My M5Stack Cardputer ST7789 SPI display flickers at 40MHz.")
    s_nov = mem2.check_novelty("Quantum chromodynamics lattice gauge simulation of quark confinement.")
    print(f"\n[Zero-Storage Novelty] familiar={s_fam:.4f}, novel={s_nov:.4f} (ratio={s_nov/(s_fam+1e-9):.2f}x)")
    assert s_nov > s_fam, "Novelty surprise failed to separate novel from familiar!"

    mem2.close()
    print("\nALL SELF-TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="HyperCortex 5D Memory SDK & Ollama Bridge")
    ap.add_argument("--self-test", action="store_true", help="Run end-to-end verification tests")
    ap.add_argument("--chat", action="store_true", help="Launch interactive Ollama chat with HyperCortex memory")
    ap.add_argument("--model", default="dolphin-mistral", help="Ollama model name (default: dolphin-mistral)")
    ap.add_argument("--embed-model", default="", help="Optional Ollama embedding model (e.g. nomic-embed-text)")
    ap.add_argument("--host", default="http://localhost:11434", help="Ollama server URL")
    ap.add_argument("--store", default="hypercortex_chat", help="Storage file prefix")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.chat:
        embedder = OllamaEmbedder(args.embed_model, args.host) if args.embed_model else HashSubwordEmbedder(384)
        mem = HyperCortexMemory(storage_prefix=args.store, embedder=embedder)
        bot = OllamaHyperCortexChat(model=args.model, ollama_host=args.host, memory=mem)
        print(f"HyperCortex + Ollama ({args.model}) ready. Type 'exit' to save & quit.\n")
        try:
            while True:
                user_msg = input("You> ").strip()
                if not user_msg or user_msg.lower() in ("exit", "quit"):
                    break
                reply, hits = bot.chat(user_msg)
                if hits and hits[0].confidence in ("HIGH", "MEDIUM"):
                    print(f"  [Memory: Turn {hits[0].record.turn_id}, {hits[0].confidence}, ham={hits[0].hamming_dist}/64]")
                print(f"{args.model}> {reply}\n")
        finally:
            mem.close()
            print("Saved HyperCortex 5D universe and memory ledger.")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
