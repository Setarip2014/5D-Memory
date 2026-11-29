#!/usr/bin/env python3
"""
BasinFormer-1M (v1) — ~1.0M-Parameter Basin-Conditioned Causal Transformer
==========================================================================
Fixes all 6 architectural bugs in the original Basin_lm_250m.py prototype:
  1. Consistent deterministic 5D-Memory v3.2 front-end shared across train & test
  2. Similarity-preserving basin conditioning (continuous 128D state + 64D bipolar bits {-1,+1}^64
     projected into 4 soft prefix tokens — NO destructive `basin_fp % N` modulo lookup!)
  3. True autoregressive Pre-LN Causal Transformer decoder (~1.0M params, weight-tied LM head,
     ignore_index=PAD) instead of a flat one-shot `Linear(1024, max_len * vocab_size)`
  4. Basin-neighborhood noise regularization during training (smooth generalization across paraphrases)
  5. Strict held-out evaluation on:
     (a) Completely UNSEEN question paraphrases (never seen during training)
     (b) Multi-turn AMBIGUOUS prompts ("what should i try next") where ONLY the stateful
         5D multi-timescale trajectory distinguishes which domain answer to generate!

Head-to-head comparison (identical ~1M decoder & training budget):
  - Model A: Modulo-Hash Baseline (`basin_fp % 4096` embedding — original Basin_lm_250m style)
  - Model B: BasinFormer-1M (8-Byte 64-bit Bipolar `basin_fp` ONLY -> 4 soft prefix tokens)
  - Model C: BasinFormer-1M Full (128D continuous basin + 64-bit bipolar `basin_fp` -> 4 prefix tokens)
"""

import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from hypercortex_memory import Dodec5DClient, HashSubwordEmbedder

HERE = os.path.dirname(os.path.abspath(__file__))
V3_BIN = os.path.join(HERE, "dodec_5d_server_v3")


# =====================================================================
#  1. REAL PARAPHRASE + MULTI-TURN CONTEXTUAL DATASET (STRICT SPLIT)
# =====================================================================
def build_dataset():
    """
    Returns:
      train_items: list of (context_turns: List[str], prompt: str, answer: str, concept_id: str)
      test_para:   list of (context_turns, UNSEEN paraphrase prompt, answer, concept_id)
      test_ctx:    list of (UNSEEN context_turns, verbatim ambiguous prompt, answer, concept_id)
    """
    # 30 diverse concepts x 8 natural phrasings (6 train, 2 strictly held-out unseen paraphrases)
    qa_concepts = [
        ("gravity", "gravity is caused by massive objects curving the fabric of spacetime around them", [
            "what causes gravity", "why does gravity pull objects together", "explain how gravity works",
            "where does gravitational force come from", "describe gravity in physics", "what makes gravity happen",
            "how do planets create gravitational pull", "why do massive bodies exert gravity",
        ]),
        ("photosynthesis", "plants convert sunlight water and carbon dioxide into glucose sugar and oxygen", [
            "how does photosynthesis work", "explain plant photosynthesis", "how do plants turn sunlight into food",
            "what happens during photosynthesis in leaves", "how do green plants produce oxygen", "describe photosynthesis",
            "how do plants use light and carbon dioxide", "what is the process plants use to make glucose",
        ]),
        ("dna", "dna is a double helix molecule that stores genetic instructions for all living cells", [
            "what is dna", "explain what dna does in cells", "how does dna store genetic information",
            "describe the structure and role of dna", "what is deoxyribonucleic acid", "why is dna important for life",
            "how are hereditary traits encoded in dna", "tell me about the dna molecule",
        ]),
        ("evolution", "evolution is the gradual change in heritable traits across generations via natural selection", [
            "explain evolution", "how does biological evolution work", "what is natural selection and evolution",
            "why do species evolve over generations", "describe darwinian evolution", "what drives evolution in populations",
            "how do heritable traits change over time", "tell me how species adapt and evolve",
        ]),
        ("atoms", "atoms have a dense nucleus of protons and neutrons surrounded by orbiting electrons", [
            "what are atoms made of", "describe the parts of an atom", "explain atomic structure",
            "what particles sit inside an atom", "how are protons neutrons and electrons arranged", "what is inside an atom",
            "tell me about the nucleus and electrons of atoms", "what subatomic particles compose matter",
        ]),
        ("vaccines", "vaccines train the immune system to recognize and neutralize specific pathogens safely", [
            "how do vaccines work", "explain how immunization protects people", "what does a vaccine do to the immune system",
            "why do vaccines prevent infectious disease", "describe vaccine immunity", "how do shots train antibodies",
            "how does vaccination help fight pathogens", "tell me how vaccines build immune protection",
        ]),
        ("quantum", "quantum mechanics describes how subatomic particles behave as quantized waves and probabilities", [
            "what is quantum mechanics", "explain quantum physics", "how does matter behave at atomic scales",
            "describe wave particle duality in quantum theory", "what does quantum mechanics study", "tell me about quantum theory",
            "how do particles act in quantum systems", "why is subatomic physics probabilistic",
        ]),
        ("climate", "climate change is long term global warming driven mainly by greenhouse gas emissions", [
            "explain climate change", "what causes global warming", "why is earth warming over recent decades",
            "how do greenhouse gases affect global climate", "describe human driven climate change", "what drives planetary warming",
            "why do carbon emissions warm the atmosphere", "tell me what causes long term climate change",
        ]),
        ("neurons", "the brain processes signals through vast interconnected networks of firing biological neurons", [
            "how does the brain work", "explain how brain neurons process information", "what do neurons do in the brain",
            "describe how neural circuits think", "how does the human brain compute", "tell me about biological neural networks",
            "how do interconnected brain cells transmit signals", "why can brains process complex thoughts",
        ]),
        ("ml", "machine learning algorithms improve predictions by finding statistical patterns in training data", [
            "how does machine learning work", "explain machine learning", "how do computers learn from data",
            "what is a machine learning algorithm", "describe statistical learning in ai", "how do ml models improve accuracy",
            "how does training data teach an algorithm", "tell me how machine learning finds patterns",
        ]),
        ("internet", "the internet connects global networks using standardized packet switching communication protocols", [
            "how does the internet work", "explain how internet packets travel", "what connects computers on the internet",
            "describe internet communication protocols", "how does global networking route data", "what is the internet built on",
            "how do networked devices exchange packets globally", "tell me how tcp ip links the web",
        ]),
        ("encryption", "encryption scrambles plaintext into ciphertext using cryptographic keys to block unauthorized access", [
            "what is encryption", "explain how cryptography protects data", "how does encryption keep messages private",
            "describe public key encryption", "why do we encrypt sensitive information", "how does ciphertext stop eavesdropping",
            "how do secret keys scramble readable data", "tell me how cryptographic encryption works",
        ]),
        ("gps", "gps computes precise earth coordinates by timing radio signals from orbiting satellites", [
            "how does gps work", "explain satellite navigation", "how does a phone know its gps location",
            "describe trilateration using gps satellites", "why does gps need atomic clocks in orbit", "how do satellites find location",
            "how do orbiting radio signals measure position", "tell me how gps determines coordinates",
        ]),
        ("sky_blue", "the sky looks blue because atmospheric molecules scatter shorter blue wavelengths more strongly", [
            "why is the sky blue", "explain rayleigh scattering in the sky", "why does sunlight make the sky appear blue",
            "what causes the blue color of daylight sky", "how does air scatter blue light", "why is daytime sky not red",
            "why do short wavelengths color the atmosphere blue", "tell me why our sky looks blue",
        ]),
        ("airplanes", "airplanes fly because curved wings deflect airflow downward to generate upward lift force", [
            "how do airplanes fly", "explain how aircraft wings create lift", "why can heavy jets stay in the air",
            "describe aerodynamic lift on airplane wings", "what keeps a plane aloft during flight", "how does airflow lift planes",
            "how do wings and forward thrust generate lift", "tell me how flight lift works on airplanes",
        ]),
        ("seasons", "seasons occur because earth's tilted rotational axis changes sunlight angles during orbit", [
            "what causes seasons", "why do we have winter and summer", "explain earth's axial tilt and seasons",
            "how does earth's orbit create seasonal weather", "why does sunlight change across the year", "describe why seasons happen",
            "how does planetary tilt drive summer and winter", "tell me what makes the seasons change",
        ]),
        ("sleep", "sleep lets the body repair tissues while the brain consolidates long term memories", [
            "why do we sleep", "explain why humans need sleep", "what happens in the brain during sleep",
            "how does sleep help memory consolidation", "describe the biological purpose of sleep", "why is rest essential for health",
            "how does sleeping restore the body and mind", "tell me why the brain requires nightly sleep",
        ]),
        ("rainbows", "rainbows appear when water droplets refract reflect and disperse sunlight into color bands", [
            "what causes rainbows", "explain how rainbows form after rain", "how do raindrops split sunlight into colors",
            "describe refraction inside a rainbow", "why do we see colored arcs in rain", "how does light create a rainbow",
            "how do water drops disperse white sunlight", "tell me why rainbows show spectrum bands",
        ]),
        ("calculus", "calculus studies continuous change using derivatives for rates and integrals for accumulation", [
            "what is calculus", "explain derivatives and integrals", "what does calculus measure in math",
            "describe differential and integral calculus", "why is calculus useful for physics", "how does calculus analyze change",
            "how do integrals and rates work in calculus", "tell me what calculus is about",
        ]),
        ("primes", "prime numbers are integers above one divisible cleanly only by one and themselves", [
            "explain prime numbers", "what is a prime number", "how do you define prime integers",
            "why are prime numbers special in math", "describe primes and divisibility", "what makes a number prime",
            "which integers have no divisors except one and themselves", "tell me about prime numbers",
        ]),
        ("probability", "probability quantifies how likely random events are on a scale from zero to one", [
            "what is probability", "explain probability theory", "how does math measure chance and likelihood",
            "describe random event probabilities", "what do probability values between zero and one mean", "why study probability",
            "how do we quantify uncertainty with probability", "tell me how likelihood is measured mathematically",
        ]),
        ("topology", "topology studies geometric properties of spaces preserved under smooth stretching without tearing", [
            "what is topology", "explain mathematical topology", "what properties remain invariant in topology",
            "describe continuous deformations in topology", "why is a coffee mug like a donut in topology", "what does topology study",
            "how does topology classify stretched shapes", "tell me about topological spaces",
        ]),
        ("gutenberg", "johannes gutenberg built the movable type printing press in europe around fourteen fifty", [
            "who invented the printing press", "explain gutenberg's printing press", "when was movable type invented in europe",
            "how did johannes gutenberg change publishing", "describe the invention of the printing press", "who made the first press",
            "what did gutenberg create around fourteen fifty", "tell me who pioneered movable type printing",
        ]),
        ("democracy", "democracy is a government system where citizens exercise power directly or through elected voting", [
            "what is democracy", "explain democratic government", "how do citizens hold power in a democracy",
            "describe representative democracy and voting", "what defines a democratic state", "why is voting central to democracy",
            "how do people govern themselves in democratic systems", "tell me what democracy means",
        ]),
        ("consciousness", "consciousness is the first person subjective experience of awareness thoughts and sensations", [
            "what is consciousness", "explain subjective conscious experience", "what does it mean to be conscious",
            "describe awareness in philosophy of mind", "why is consciousness a hard problem", "how do philosophers define awareness",
            "what is first person inner experience", "tell me what consciousness refers to",
        ]),
        ("ethics", "ethics examines moral principles of right and wrong to guide fair human conduct", [
            "explain ethics", "what is moral philosophy and ethics", "how does ethics guide right and wrong choices",
            "describe ethical reasoning", "why do societies study ethics", "what questions does ethics ask",
            "how do moral frameworks evaluate fair actions", "tell me what ethics studies",
        ]),
        ("blockchain", "blockchain is a distributed cryptographic ledger chaining verified blocks across decentralized peers", [
            "what is blockchain", "explain how a blockchain ledger works", "how do decentralized blocks prevent tampering",
            "describe distributed ledger technology", "what links blocks together in blockchain", "why is blockchain decentralized",
            "how do peer networks maintain a cryptographic ledger", "tell me how blockchain records transactions",
        ]),
        ("quantum_comp", "quantum computers exploit qubit superposition and entanglement to accelerate specific hard algorithms", [
            "what is quantum computing", "explain how qubits work in quantum computers", "why are quantum computers fast",
            "describe superposition and entanglement in computing", "how do quantum algorithms beat classical ones", "what are qubits",
            "how does a quantum computer use entangled states", "tell me about quantum computing",
        ]),
        ("fractals", "fractals are geometric patterns displaying recursive self similarity across infinitely fine scales", [
            "what are fractals", "explain self similar fractal geometry", "how do fractal patterns repeat at every scale",
            "describe mathematical fractals like mandelbrot", "why do fractals look detailed when zoomed in", "what is a fractal",
            "how do recursive equations create infinite self similarity", "tell me about fractal shapes",
        ]),
        ("digestion", "digestion uses enzymes and stomach acid to break food into absorbable cellular nutrients", [
            "how does digestion work", "explain how the digestive system breaks down food", "what do stomach enzymes do",
            "describe nutrient absorption during digestion", "how does the body extract energy from meals", "what happens when we digest food",
            "how do acids and enzymes process eaten food", "tell me how human digestion absorbs nutrients",
        ]),
    ]

    train_items = []
    test_para = []
    for cid, answer, prompts in qa_concepts:
        for p in prompts[:6]:
            train_items.append(([], p, answer, cid))
        for p in prompts[6:]:
            test_para.append(([], p, answer, cid))

    # 6 Multi-turn Contextual Disambiguation Scenarios:
    # The final user prompt is IDENTICAL ("what should i try next"), so ONLY the 5D stateful
    # trajectory from prior context turns tells the model which domain answer to generate!
    ambig_prompt = "what should i try next"
    ctx_scenarios = [
        ("ctx_rust",
         "replace the standard mutex with a tokio async mutex and clone the arc before awaiting",
         [
             ["i am debugging a rust tokio async deadlock in our worker pool", "the bounded mpsc channel blocks inside the mutex guard"],
             ["cargo clippy warned about holding a non send mutex guard across await", "our rust async service keeps deadlocking under load"],
             ["the tokio runtime threads are stuck waiting on a locked std mutex", "channels fill up in the rust worker pool"],
             ["we hit an async rust deadlock when awaiting a future while holding a lock", "tokio tasks stopped making progress"],
             ["our rust tokio worker pool freezes whenever the mpsc channel saturates", "a standard mutex guard crosses an await boundary"],
             # Held-out unseen context variations (test):
             ["tokio async tasks in our rust backend hang because a mutex lock is held across await", "channel backpressure triggers the freeze"],
             ["rust worker threads deadlock on a std sync mutex inside an async tokio handler", "the flamegraph shows parked epoll threads"],
         ]),
        ("ctx_cardputer",
         "reduce spi sprite redraw regions and pull the sd chip select pin high before display init",
         [
             ["my m5stack cardputer esp32 display flickers at 40mhz spi clock", "the st7789 framebuffer tears during updates"],
             ["cardputer esp32-s3 screen glitches when using dma transfers in platformio", "sd card mount also fails on boot"],
             ["the st7789 spi display on my cardputer flickers heavily", "the keyboard matrix and i2s bus are active"],
             ["m5stack cardputer framebuffer redraws drop frames on the 240x135 screen", "sd card spi conflicts with display init"],
             ["flashing my esp32-s3 cardputer works but the st7789 spi screen flickers", "dma spi clock is set to 40mhz"],
             # Held-out unseen context variations (test):
             ["on the m5stack cardputer esp32-s3 the st7789 spi display flickers and sd init fails", "dma framebuffer clock is 40mhz"],
             ["cardputer display framebuffer tearing happens right after platformio flash", "st7789 spi shares pins with sd card"],
         ]),
        ("ctx_sourdough",
         "use higher protein bread flour and cold proof the shaped dough overnight in the fridge",
         [
             ["my sourdough dough feels way too sticky at 78 percent hydration", "stretch and fold sets keep tearing"],
             ["the sourdough boule flattened out with weak oven spring", "fermentation ran at 76 degrees fahrenheit"],
             ["high hydration sourdough crumb came out gummy after baking in the dutch oven", "starter doubled in four hours"],
             ["sourdough starter is active on rye flour but the 78 percent dough will not hold shape", "scoring with a razor lame dragged"],
             ["my artisan sourdough loaf spreads flat before going into the 500 degree dutch oven", "hydration is almost 80 percent"],
             # Held-out unseen context variations (test):
             ["my high hydration sourdough boule collapses during proofing and feels very sticky", "dutch oven bake lacked oven spring"],
             ["sourdough bread dough at 78 percent hydration tears during folds and spreads flat", "starter fed rye doubled fine"],
         ]),
        ("ctx_amp",
         "replace the aged electrolytic filter capacitors and rebias the 6l6 power tubes to 38 milliamps",
         [
             ["my vintage fender tube amp has a loud 60 cycle hum at zero volume", "power supply ripple looks high"],
             ["the 6l6gc power tubes run cold and the guitar amp hums constantly", "a 12ax7 preamp tube was microphonic"],
             ["guitar tube amplifier hums loudly even with all knobs turned down", "the electrolytic filter caps are original"],
             ["fender tube amp chassis hums at 60hz and sounds harsh on clean headroom", "output transformer plate voltage is high"],
             ["cleaning the tone pots fixed crackling but the tube amp still has 60 cycle hum", "filter capacitors look swollen"],
             # Held-out unseen context variations (test):
             ["vintage fender guitar amp produces loud 60 cycle power supply hum with volume off", "6l6gc tubes and filter caps are old"],
             ["my tube amplifier has persistent 60hz ripple hum and stiff clean tone", "electrolytic capacitors have never been replaced"],
         ]),
        ("ctx_postgres",
         "lower autovacuum scale factor to two percent and add a brin index on the timestamp column",
         [
             ["postgresql autovacuum is falling behind on our huge telemetry table", "table bloat reached 40 gigabytes"],
             ["explain analyze in postgres shows a slow sequential scan on timestamps", "dead tuples keep growing every hour"],
             ["long running analytics queries block postgres vacuum cleanup", "index memory usage is exploding"],
             ["our postgresql events table bloated badly and timestamp queries scan sequentially", "pgbouncer is in transaction mode"],
             ["postgres dead tuples pile up faster than autovacuum can clean them", "the btree index on timestamps is huge"],
             # Held-out unseen context variations (test):
             ["postgresql telemetry table suffers severe dead tuple bloat and sequential timestamp scans", "autovacuum cannot keep up"],
             ["postgres explain analyze ignores our index and table bloat hit 40gb", "vacuum workers lag behind writes"],
         ]),
        ("ctx_docker",
         "check nftables forward chains and set the overlay network mtu to 1420 bytes",
         [
             ["docker compose containers cannot resolve dns at 127.0.0.11", "ufw firewall rules were reloaded earlier"],
             ["large tls handshakes stall across our docker overlay bridge subnet", "iptables forward rules look flushed"],
             ["containers on the custom docker bridge network time out talking to each other", "nftables overwrote docker chains"],
             ["docker networking broke after firewall reload and tls packets stall mid handshake", "bridge dns resolution fails"],
             ["embedded docker dns times out and overlay traffic hangs on large payloads", "iptables forward chain is empty"],
             # Held-out unseen context variations (test):
             ["docker containers fail dns lookup and tls handshakes hang over the custom bridge", "ufw and nftables modified firewall rules"],
             ["custom docker overlay network drops large tls frames after iptables reload", "containers cannot reach 127.0.0.11"],
         ]),
    ]

    test_ctx = []
    for cid, answer, ctx_list in ctx_scenarios:
        for ctx in ctx_list[:5]:
            train_items.append((ctx, ambig_prompt, answer, cid))
        for ctx in ctx_list[5:]:
            test_ctx.append((ctx, ambig_prompt, answer, cid))

    return train_items, test_para, test_ctx


# =====================================================================
#  2. VOCABULARY & TOKENIZATION
# =====================================================================
class WordVocab:
    PAD = 0
    BOS = 1
    EOS = 2
    UNK = 3

    def __init__(self, texts: List[str]):
        words = set()
        for t in texts:
            words.update(t.lower().split())
        self.id_to_word = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"] + sorted(words)
        self.word_to_id = {w: i for i, w in enumerate(self.id_to_word)}

    def __len__(self):
        return len(self.id_to_word)

    def encode(self, text: str, max_len: int = 24) -> List[int]:
        ids = [self.BOS] + [self.word_to_id.get(w, self.UNK) for w in text.lower().split()[: max_len - 2]] + [self.EOS]
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i == self.EOS:
                break
            if i not in (self.PAD, self.BOS):
                out.append(self.id_to_word[i] if 0 <= i < len(self.id_to_word) else "<UNK>")
        return " ".join(out)


# =====================================================================
#  3. BASINFORMER-1M: ~1.0M-PARAM CAUSAL TRANSFORMER DECODER
# =====================================================================
class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        x = x + self.ffn(self.ln2(x))
        return x


class BasinFormer1M(nn.Module):
    """
    ~1.0M-parameter Causal Autoregressive Transformer conditioned on soft basin prefix tokens.
    Supports 3 conditioning modes for apples-to-apples ablation:
      - "modulo":  Broken Basin_lm_250m style (`basin_fp % 4096` lookup table)
      - "fp64":    64-bit bipolar LSH `basin_fp` ONLY ({-1, +1}^64 -> 4 soft prefix tokens)
      - "full192": 128D continuous 5D-Memory state + 64-bit bipolar `basin_fp` -> 4 soft prefix tokens
    """

    def __init__(
        self,
        vocab_size: int,
        mode: str = "full192",
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 512,
        prefix_len: int = 4,
        max_text_len: int = 28,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.mode = mode
        self.d_model = d_model
        self.prefix_len = prefix_len
        self.max_text_len = max_text_len

        if mode == "modulo":
            self.mod_slots = 4096
            self.basin_table = nn.Embedding(self.mod_slots, prefix_len * d_model)
        elif mode == "hopfield":
            # Differentiable Modern Hopfield Attractor Layer:
            # Computes cosine similarity against M=64 learned attractor keys, sharpens with softmax(beta * sim),
            # and retrieves a smooth convex mixture of attractor values -> 4 soft prefix tokens!
            self.n_attractors = 64
            self.hopfield_keys = nn.Parameter(torch.randn(self.n_attractors, 192) * 0.1)
            self.hopfield_vals = nn.Parameter(torch.randn(self.n_attractors, prefix_len * d_model) * 0.05)
            self.hopfield_ln = nn.LayerNorm(prefix_len * d_model)
            self.hopfield_beta = nn.Parameter(torch.tensor(8.0))
        else:
            in_dim = 64 if mode == "fp64" else 192
            self.basin_proj = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(256, prefix_len * d_model),
                nn.LayerNorm(prefix_len * d_model),
            )

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=WordVocab.PAD)
        self.pos_emb = nn.Embedding(prefix_len + max_text_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Weight tying (standard GPT practice)
        self.lm_head.weight = self.tok_emb.weight

    def _build_prefix_causal_mask(self, total_len: int, device: torch.device) -> torch.Tensor:
        # Prefix tokens [0..P-1] attend bidirectionally to each other;
        # Text tokens [P..total_len-1] attend to all prefix tokens + causal previous text tokens.
        mask = torch.full((total_len, total_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        mask[: self.prefix_len, : self.prefix_len] = 0.0
        return mask

    def _encode_basin(self, basin_vec: torch.Tensor, fp_idx: torch.Tensor) -> torch.Tensor:
        B = basin_vec.size(0)
        if self.mode == "modulo":
            p = self.basin_table(fp_idx % self.mod_slots)
        elif self.mode == "hopfield":
            q = F.normalize(basin_vec, dim=-1)
            k = F.normalize(self.hopfield_keys, dim=-1)
            beta = torch.clamp(self.hopfield_beta, 1.0, 30.0)
            attn = F.softmax(beta * (q @ k.T), dim=-1)  # (B, M)
            p = self.hopfield_ln(attn @ self.hopfield_vals)
        else:
            p = self.basin_proj(basin_vec)
        return p.view(B, self.prefix_len, self.d_model)

    def forward(self, basin_vec: torch.Tensor, fp_idx: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        prefix = self._encode_basin(basin_vec, fp_idx)  # (B, P, D)
        toks = self.tok_emb(input_ids)                  # (B, T, D)
        x = torch.cat([prefix, toks], dim=1)            # (B, P+T, D)
        pos = torch.arange(self.prefix_len + T, device=input_ids.device)
        x = self.drop(x + self.pos_emb(pos).unsqueeze(0))
        mask = self._build_prefix_causal_mask(self.prefix_len + T, input_ids.device)
        for blk in self.blocks:
            x = blk(x, mask)
        x = self.ln_f(x)
        # Return logits aligned with text positions only: (B, T, V)
        return self.lm_head(x[:, self.prefix_len :, :])

    @torch.no_grad()
    def generate(self, basin_vec: torch.Tensor, fp_idx: torch.Tensor, max_new_tokens: int = 24) -> List[int]:
        self.eval()
        ids = torch.tensor([[WordVocab.BOS]], dtype=torch.long, device=basin_vec.device)
        for _ in range(max_new_tokens):
            logits = self.forward(basin_vec, fp_idx, ids)
            next_id = int(torch.argmax(logits[0, -1]).item())
            if next_id == WordVocab.EOS:
                break
            ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=basin_vec.device)], dim=1)
            if ids.size(1) >= self.max_text_len:
                break
        return ids[0].tolist()


# =====================================================================
#  4. BASIN ENCODING VIA C++ 5D-MEMORY v3.2
# =====================================================================
def fp_to_bipolar64(fp: int) -> List[float]:
    return [1.0 if ((fp >> b) & 1) else -1.0 for b in range(64)]


def encode_items_with_5d_memory(
    items: List[Tuple[List[str], str, str, str]],
    embedder: HashSubwordEmbedder,
    engine: Dodec5DClient,
):
    """Runs each (context_turns, prompt) cleanly through C++ dodec_5d_server_v3."""
    encoded = []
    for ctx_turns, prompt, answer, cid in items:
        engine.reset()
        for ct in ctx_turns:
            engine.process(embedder.embed(ct))
        if ctx_turns:
            fp, ctx128 = engine.probe(embedder.embed(prompt))
        else:
            fp, ctx128 = engine.probe_cue(embedder.embed(prompt))
        # L2-normalize ctx128 for clean neural conditioning
        n = math.sqrt(sum(x * x for x in ctx128) + 1e-8)
        ctx_norm = [x / n for x in ctx128]
        bits64 = fp_to_bipolar64(fp)
        encoded.append({
            "ctx_turns": ctx_turns,
            "prompt": prompt,
            "answer": answer,
            "cid": cid,
            "fp": fp,
            "fp64": bits64,
            "full192": ctx_norm + [x * 0.25 for x in bits64],
        })
    return encoded


def token_f1(pred_text: str, gold_text: str) -> float:
    pt = pred_text.lower().split()
    gt = gold_text.lower().split()
    if not pt or not gt:
        return 0.0
    p_set = {}
    for w in pt:
        p_set[w] = p_set.get(w, 0) + 1
    g_set = {}
    for w in gt:
        g_set[w] = g_set.get(w, 0) + 1
    overlap = sum(min(p_set[w], g_set.get(w, 0)) for w in p_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(pt)
    rec = overlap / len(gt)
    return 2.0 * prec * rec / (prec + rec)


# =====================================================================
#  5. TRAIN & EVALUATE ALL 3 MODELS HEAD-TO-HEAD
# =====================================================================
def train_and_eval(mode: str, train_enc, test_para_enc, test_ctx_enc, vocab: WordVocab, epochs: int = 90):
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cpu")

    model = BasinFormer1M(vocab_size=len(vocab), mode=mode, d_model=128, n_heads=4, n_layers=4, d_ff=512).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # Prepare padded tensors
    max_len = 24
    vec_key = "fp64" if mode == "fp64" else "full192"

    def make_tensors(enc_list):
        vecs = torch.tensor([e[vec_key] for e in enc_list], dtype=torch.float32, device=device)
        fps = torch.tensor([e["fp"] % 4096 for e in enc_list], dtype=torch.long, device=device)
        inp_ids, tgt_ids = [], []
        for e in enc_list:
            toks = vocab.encode(e["answer"], max_len=max_len)
            inp = toks[:-1]
            tgt = toks[1:]
            pad_n = (max_len - 1) - len(inp)
            inp += [WordVocab.PAD] * pad_n
            tgt += [WordVocab.PAD] * pad_n
            inp_ids.append(inp)
            tgt_ids.append(tgt)
        return vecs, fps, torch.tensor(inp_ids, dtype=torch.long, device=device), torch.tensor(tgt_ids, dtype=torch.long, device=device)

    tr_v, tr_fp, tr_in, tr_tg = make_tensors(train_enc)
    if mode == "hopfield":
        with torch.no_grad():
            init_idx = torch.randperm(len(train_enc))[: model.n_attractors]
            model.hopfield_keys.copy_(F.normalize(tr_v[init_idx], dim=-1))

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    batch_size = 32
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train_enc))
        for start in range(0, len(train_enc), batch_size):
            idx = perm[start : start + batch_size]
            bv = tr_v[idx]
            # Basin-neighborhood regularization: teaches smooth decoding across nearby basins!
            if mode in ("full192", "hopfield"):
                bv = bv + 0.05 * torch.randn_like(bv)
            elif mode == "fp64":
                # Randomly flip ~4% of bits (~2.5 bits out of 64) during training!
                flip = (torch.rand_like(bv) < 0.04).float()
                bv = bv * (1.0 - 2.0 * flip)
            logits = model(bv, tr_fp[idx], tr_in[idx])
            loss = F.cross_entropy(logits.reshape(-1, len(vocab)), tr_tg[idx].reshape(-1), ignore_index=WordVocab.PAD)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
    train_s = time.perf_counter() - t0

    # Evaluate on Train, Unseen Paraphrases, and Unseen Multi-Turn Contextual Disambiguation!
    def evaluate_split(enc_list):
        model.eval()
        f1s, exacts, losses = [], [], []
        samples = []
        v_t, fp_t, in_t, tg_t = make_tensors(enc_list)
        with torch.no_grad():
            logits = model(v_t, fp_t, in_t)
            ce = F.cross_entropy(logits.reshape(-1, len(vocab)), tg_t.reshape(-1), ignore_index=WordVocab.PAD).item()
        for i, e in enumerate(enc_list):
            gen_ids = model.generate(v_t[i : i + 1], fp_t[i : i + 1], max_new_tokens=22)
            pred = vocab.decode(gen_ids)
            f1 = token_f1(pred, e["answer"])
            f1s.append(f1)
            exacts.append(1.0 if f1 >= 0.80 else 0.0)
            samples.append((e["ctx_turns"], e["prompt"], e["answer"], pred, f1))
        return {
            "ppl": math.exp(min(20.0, ce)),
            "f1": 100.0 * sum(f1s) / len(f1s),
            "acc80": 100.0 * sum(exacts) / len(exacts),
            "samples": samples,
        }

    res_tr = evaluate_split(train_enc[:60])
    res_para = evaluate_split(test_para_enc)
    res_ctx = evaluate_split(test_ctx_enc)
    return {
        "mode": mode,
        "params": n_params,
        "train_s": train_s,
        "train": res_tr,
        "unseen_para": res_para,
        "unseen_ctx": res_ctx,
        "model": model,
    }


def main():
    print("==========================================================================")
    print("  BASINFORMER-1M: ~1M-PARAM BASIN-CONDITIONED CAUSAL TRANSFORMER")
    print("  Testing TRUE generalization on UNSEEN paraphrases & ambiguous context!")
    print("==========================================================================")
    train_items, test_para, test_ctx = build_dataset()
    vocab = WordVocab([x[2] for x in train_items + test_para + test_ctx])
    print(f"Dataset: {len(train_items)} train | {len(test_para)} UNSEEN paraphrases | {len(test_ctx)} UNSEEN multi-turn ambiguous")
    print(f"Vocab size: {len(vocab)} tokens\n")

    embedder = HashSubwordEmbedder(dim=384)
    with Dodec5DClient(binary=V3_BIN, input_dim=384, output_dim=128, seed=42, state_file="/tmp/no_bf_state.bin") as eng:
        t0 = time.perf_counter()
        tr_enc = encode_items_with_5d_memory(train_items, embedder, eng)
        tp_enc = encode_items_with_5d_memory(test_para, embedder, eng)
        tc_enc = encode_items_with_5d_memory(test_ctx, embedder, eng)
        print(f"Encoded {len(tr_enc)+len(tp_enc)+len(tc_enc)} items via C++ 5D-Memory v3.2 in {(time.perf_counter()-t0)*1000:.1f} ms\n")

    configs = [
        ("modulo",   "Model A: Modulo Hash (fp % 4096 — old Basin_lm style)"),
        ("fp64",     "Model B: BasinFormer-1M (8-Byte 64b basin_fp ONLY!)"),
        ("full192",  "Model C: BasinFormer-1M MLP (128D ctx + 64b fp)"),
        ("hopfield", "Model D: Hopfield-BasinFormer-1M (64 Attractor Keys)"),
    ]

    results = []
    for mode, label in configs:
        r = train_and_eval(mode, tr_enc, tp_enc, tc_enc, vocab, epochs=90)
        results.append((label, r))

    print("======================================================================================================")
    print(f"{'Model (~1M Causal Transformer)':54s} | {'Params':>7s} | {'Train F1':>8s} | {'UNSEEN Para F1 (Acc)':>20s} | {'UNSEEN Ctx F1 (Acc)':>19s}")
    print("-" * 116)
    for label, r in results:
        print(
            f"{label:54s} | {r['params']/1e6:6.2f}M | {r['train']['f1']:7.1f}% | "
            f"{r['unseen_para']['f1']:6.1f}% ({r['unseen_para']['acc80']:5.1f}%)    | "
            f"{r['unseen_ctx']['f1']:6.1f}% ({r['unseen_ctx']['acc80']:5.1f}%)"
        )

    # Print real generated responses from Model C (Full) and Model B (8-Byte ONLY) vs Model A (Modulo)!
    print("\n==========================================================================")
    print("  SAMPLE GENERATED OUTPUTS ON COMPLETELY UNSEEN PROMPTS")
    print("==========================================================================")
    rA, rB, rC, rD = results[0][1], results[1][1], results[2][1], results[3][1]

    print("\n--- Part 1: UNSEEN Paraphrase Questions (never seen during training!) ---")
    for idx in [0, 2, 18, 26, 30, 48]:
        _, prompt, gold, predA, _ = rA["unseen_para"]["samples"][idx]
        _, _, _, predB, f1B = rB["unseen_para"]["samples"][idx]
        _, _, _, predC, f1C = rC["unseen_para"]["samples"][idx]
        _, _, _, predD, f1D = rD["unseen_para"]["samples"][idx]
        print(f"\n  Q (UNSEEN): {prompt}")
        print(f"    Gold      : {gold}")
        print(f"    Modulo-A  : {predA}")
        print(f"    8-Byte-B  : {predB}  [F1={f1B:.2f}]")
        print(f"    MLP-C     : {predC}  [F1={f1C:.2f}]")
        print(f"    Hopfield-D: {predD}  [F1={f1D:.2f}]")

    print("\n--- Part 2: UNSEEN Multi-Turn Ambiguous Prompt ('what should i try next') ---")
    for idx in [0, 2, 4, 6, 8, 10]:
        ctx, prompt, gold, predA, _ = rA["unseen_ctx"]["samples"][idx]
        _, _, _, predB, f1B = rB["unseen_ctx"]["samples"][idx]
        _, _, _, predC, f1C = rC["unseen_ctx"]["samples"][idx]
        _, _, _, predD, f1D = rD["unseen_ctx"]["samples"][idx]
        print(f"\n  UNSEEN Context: {ctx[0]}")
        print(f"  Prompt        : '{prompt}'")
        print(f"    Gold        : {gold}")
        print(f"    Modulo-A    : {predA}")
        print(f"    8-Byte-B    : {predB}  [F1={f1B:.2f}]")
        print(f"    MLP-C       : {predC}  [F1={f1C:.2f}]")
        print(f"    Hopfield-D  : {predD}  [F1={f1D:.2f}]")


if __name__ == "__main__":
    main()
