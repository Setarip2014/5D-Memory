#!/usr/bin/env python3
"""
bench6_real_weights.py

Real-weight quantization benchmark using the compiled C99 libquant2i shared
library (same Gaussian-calibrated int8 LUTs as bench5, plus the exact
K-Means-255 (123p+0+8ax) fairness control and optional orthonormal block-FWHT).

Modes:
  1. Pip v15c (default, offline): loads Pip-Cardputer/models/v15_c/pipnext.bin +
     pipnext_sd.bin and measures end-to-end perplexity (PPL), bits/byte (BPB),
     top-1/top-5 agreement, W SQNR, and MB when compressing the real 16384x384
     (6.29M param, 6.49 MB) int8 tied embedding/LM head (G = 64).
     Tests BOTH head-only quantization and tied (embedding + head) quantization.
  2. HuggingFace LLM (--hf gpt2): quantizes every linear/Conv1D body layer of a
     real FP32/FP16 checkpoint (requires torch + transformers) and reports PPL,
     BPB, W SQNR, and MB on built-in prose (zero extra dataset download).
  3. --verify: fast sanity check on a 64x128 Gaussian matrix (< 0.1s).
"""
import argparse, ctypes, json, math, os, platform, struct, sys, time
import numpy as np

METHODS = [
    (0, "1.  Ternary (81)",               2.0),
    (1, "2a. Int2-Lloyd (256)",           2.0),
    (2, "2b. Int2-Lloyd-255+0 (256)",     2.0),
    (3, "3.  Random S^3 241 (+0)",        2.0),
    (4, "4.  D_4-255 (full int)",         2.0),
    (5, "5a. K-Means-255 (127p+0)",       2.0),
    (6, "5b. K-Means-255 (123p+0+8ax)",   2.0),
    (7, "6a. 600-cell 2I-241 (2-sh+0)",   2.0),
    (8, "6b. 600-cell 2I-249 (2-sh+0+8)", 2.0),
    (9, "7.  Int4-PACKED (ceiling)",      4.0),
]

EVAL_PROMPTS = [
    "The quick brown fox jumps over the lazy dog near the quiet river bank. "
    "Scientists measure temperature and pressure across the atmosphere using "
    "small weather balloons that drift hundreds of kilometers every morning.",
    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n"
    "<|im_start|>assistant\nThe capital of France is Paris.<|im_end|>\n"
    "<|im_start|>user\nWhy is the sky blue?<|im_end|>\n"
    "<|im_start|>assistant\nSunlight scatters off molecules in the air, and blue "
    "light scatters more strongly than red light.<|im_end|>",
    "<|im_start|>user\nExplain how a bicycle stays upright.<|im_end|>\n"
    "<|im_start|>assistant\nA moving bicycle stays balanced because the rider "
    "steers slightly into any lean, and the fork geometry helps turn the front "
    "wheel back under the center of mass.<|im_end|>",
    "In 1969, astronauts landed on the Moon and returned rock samples to Earth. "
    "Modern microcontrollers have more computing power than the entire guidance "
    "computer used on that mission, yet they draw only a fraction of a watt.",
    "Water freezes at zero degrees Celsius and boils at one hundred degrees "
    "Celsius at standard sea-level pressure. On a high mountain, lower air "
    "pressure causes water to boil at a lower temperature.",
]


def load_lib():
    here = os.path.dirname(os.path.abspath(__file__))
    ext = "dylib" if platform.system() == "Darwin" else "so"
    path = os.path.join(here, f"libquant2i.{ext}")
    if not os.path.exists(path):
        sys.exit(f"Missing {path} — run `make libquant2i.{ext}` first.")
    lib = ctypes.CDLL(path)
    lib.quant2i_init.restype = ctypes.c_int
    lib.quant_dequant_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.quant_dequant_f32.restype = ctypes.c_int
    rc = lib.quant2i_init()
    assert rc == 0, f"quant2i_init failed: {rc}"
    return lib


def qdq(lib, W_f32, G, method, rht=0):
    W = np.ascontiguousarray(W_f32, dtype=np.float32)
    out = np.empty_like(W)
    rc = lib.quant_dequant_f32(W.ctypes.data, out.ctypes.data, W.shape[0], W.shape[1], G, method, int(rht))
    assert rc == 0, f"quant_dequant_f32 failed: rc={rc} shape={W.shape} G={G} m={method}"
    return out


def sqnr_db(ref, est):
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    err = float(np.sum((ref.astype(np.float64) - est.astype(np.float64)) ** 2))
    return 99.9 if err < 1e-18 else 10.0 * math.log10(sig / err)


# ---- Minimal Pip v15c reader & forward pass (matches pipnext_ref.py) ----
POW3 = np.array([1, 3, 9, 27, 81], dtype=np.int32)
def unpack_tern(u, cols):
    v = (u[:, :, None].astype(np.int32) // POW3[None, None, :]) % 3
    return (v.reshape(u.shape[0], -1)[:, :cols] - 1).astype(np.float32)
def rms(x, w, eps=1e-6): return x / np.sqrt((x * x).mean() + eps) * w
def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
def silu(x): return x * sigmoid(x)


class PipBin:
    def __init__(self, path):
        with open(path, "rb") as f:
            assert f.read(4) in (b"PIPX", b"PIPS")
            hl = struct.unpack("<I", f.read(4))[0]
            self.h = json.loads(f.read(hl))
        self.start = (8 + hl + 15) // 16 * 16
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")
        self.cfg, self.S = self.h["config"], self.h["sections"]
    def raw(self, name):
        s = self.S[name]; o = self.start + s["offset"]
        return np.frombuffer(self.mm[o:o+s["size"]], dtype=np.dtype(s["dtype"])).reshape(s["shape"])
    def tern(self, name):
        s = self.S[name]; sc = np.float32(s["scale"])
        if name + ".g" in self.S:
            sc = (sc * self.raw(name + ".g").astype(np.float32)).astype(np.float32)
        return unpack_tern(self.raw(name), s["cols"]), sc


class PipModel:
    def __init__(self, pip_dir):
        B = PipBin(os.path.join(pip_dir, "pipnext.bin"))
        SD = PipBin(os.path.join(pip_dir, B.cfg["sd_file"]))
        c = B.cfg
        self.d, self.di, self.W, self.H, self.hd = c["d"], c["di"], c["window"], c["heads"], c["head_dim"]
        self.V = c["V"]
        self.eps = float(c.get("rms_eps", 1e-6))
        vo = SD.raw("vocab.offsets"); vb = SD.raw("vocab.bytes").tobytes()
        self.toks = [vb[vo[i]:vo[i+1]] for i in range(self.V)]
        self.tok2id = {t: i for i, t in enumerate(self.toks)}
        self.maxlen = max(len(t) for t in self.toks)
        self.blocks = []
        for name in c["block_order"]:
            if name == "swa":
                self.blocks.append(dict(kind="swa", n=B.raw("swa.n"), qkv=B.tern("swa.qkv"), o=B.tern("swa.o")))
            else:
                self.blocks.append(dict(
                    kind="gru", n1=B.raw(f"{name}.n1"), mu=B.raw(f"{name}.mu"), n2=B.raw(f"{name}.n2"),
                    inp=B.tern(f"{name}.inp"), out=B.tern(f"{name}.out"),
                    up=B.tern(f"{name}.up"), down=B.tern(f"{name}.down"),
                ))
        self.norm = B.raw("norm")
        hs = SD.S["head.rows"]
        assert hs.get("bits", 8) == 8, "Expected int8 head.rows in Pip v15c"
        raw = SD.raw("head.rows")
        w8 = raw[:, :hs["row_bytes"]].copy().view(np.int8).astype(np.float32)
        sc = raw[:, hs["row_bytes"]:].copy().view(np.float16).astype(np.float32)
        self.head_orig = (w8.reshape(self.V, hs["groups"], 64) * sc[:, :, None]).reshape(self.V, self.d)
        self.head_bytes_orig = int(raw.nbytes)
        self.bias = SD.raw("head.bias").astype(np.float32)

    def encode(self, text):
        b = text.encode("utf-8"); out, i = [], 0
        while i < len(b):
            for L in range(min(self.maxlen, len(b) - i), 0, -1):
                t = self.tok2id.get(b[i:i+L])
                if t is not None:
                    out.append(t); i += L; break
        return out

    def collect_hidden(self, seqs, emb_table):
        H_list, Y_list = [], []
        n_bytes = 0
        for ids in seqs:
            state = []
            for b in self.blocks:
                if b["kind"] == "gru":
                    state.append(dict(h=np.zeros(self.di, np.float32), prev=None))
                else:
                    state.append(dict(k=np.zeros((0, self.d), np.float32), v=np.zeros((0, self.d), np.float32)))
            for pos in range(len(ids) - 1):
                t, nxt = ids[pos], ids[pos + 1]
                x = emb_table[t]
                for b, st in zip(self.blocks, state):
                    if b["kind"] == "gru":
                        hh = rms(x, b["n1"], self.eps)
                        prev = st["prev"] if st["prev"] is not None else np.zeros_like(hh)
                        st["prev"] = hh.copy()
                        hh = hh + b["mu"] * (prev - hh)
                        w, s = b["inp"]; y = (w @ hh) * s
                        k, hp, o = y[:self.di], y[self.di:2*self.di], y[2*self.di:]
                        z = sigmoid(k); g = np.where(hp >= 0, hp + 0.5, sigmoid(hp))
                        st["h"] = (1.0 - z) * st["h"] + z * g
                        w, s = b["out"]; x = x + (w @ (st["h"] * silu(o))) * s
                        w, s = b["up"]; y = (w @ rms(x, b["n2"], self.eps)) * s
                        u, v = y[:len(y)//2], y[len(y)//2:]
                        w, s = b["down"]; x = x + (w @ (silu(u) * v)) * s
                    else:
                        w, s = b["qkv"]; y = (w @ rms(x, b["n"], self.eps)) * s
                        q, k, v = y[:self.d], y[self.d:2*self.d], y[2*self.d:]
                        K = np.concatenate([st["k"], k[None]], 0)
                        Vv = np.concatenate([st["v"], v[None]], 0)
                        st["k"], st["v"] = K[-(self.W - 1):], Vv[-(self.W - 1):]
                        out = np.empty(self.d, np.float32)
                        for hi in range(self.H):
                            sl = slice(hi * self.hd, (hi + 1) * self.hd)
                            sc = (K[:, sl] @ q[sl]) / math.sqrt(self.hd)
                            sc -= sc.max(); a = np.exp(sc); a /= a.sum()
                            out[sl] = a @ Vv[:, sl]
                        w, s = b["o"]; x = x + (w @ out) * s
                H_list.append(rms(x, self.norm, self.eps))
                Y_list.append(nxt)
                n_bytes += len(self.toks[nxt])
        return np.stack(H_list, 0), np.array(Y_list, dtype=np.int64), n_bytes


def eval_logits(H, Y, W_head, bias, n_bytes, ref_top1=None):
    logits = H @ W_head.T + bias[None, :]
    mx = logits.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(logits - mx).sum(axis=1))
    nll = lse - logits[np.arange(len(Y)), Y]
    ppl = float(math.exp(nll.mean()))
    bpb = float(nll.sum() / (n_bytes * math.log(2.0)))
    top1_idx = logits.argmax(axis=1)
    top5_idx = np.argpartition(logits, -5, axis=1)[:, -5:]
    t1 = 100.0 if ref_top1 is None else 100.0 * float((top1_idx == ref_top1).mean())
    t5 = 100.0 if ref_top1 is None else 100.0 * float(np.any(top5_idx == ref_top1[:, None], axis=1).mean())
    return ppl, bpb, t1, t5, top1_idx


def run_pip(lib, pip_dir, rht):
    print(f"\n=== BENCH 6A: Real Pip v15c Tied LM Head (16384 x 384 = 6.29M params, G=64, FWHT={rht}) ===")
    m = PipModel(pip_dir)
    seqs = [m.encode(t) for t in EVAL_PROMPTS]
    H_ref, Y, n_bytes = m.collect_hidden(seqs, m.head_orig)
    ppl0, bpb0, _, _, ref_top1 = eval_logits(H_ref, Y, m.head_orig, m.bias, n_bytes)
    print(f"  Loaded {pip_dir} | tokens={len(Y)} bytes={n_bytes} | orig int8 head={m.head_bytes_orig/1e6:.2f} MB")
    print(f"  Oracle (int8 G=64): PPL={ppl0:.2f}  BPB={bpb0:.4f}")
    hdr = f"{'Method (G=64, +0.25 b/w fp16)':<31} | {'MB':>5} | {'W SQNR':>7} | {'Head PPL':>8} | {'Head BPB':>8} | {'Tied PPL':>8} | {'Tied BPB':>8} | {'Top1':>5} | {'Top5':>5}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for mid, name, pbw in METHODS:
        t0 = time.time()
        Wq = qdq(lib, m.head_orig, 64, mid, rht=rht)
        ws = sqnr_db(m.head_orig, Wq)
        mb = m.V * m.d * (pbw + 0.25) / 8.0 / 1e6
        hp, hb, t1, t5, _ = eval_logits(H_ref, Y, Wq, m.bias, n_bytes, ref_top1)
        H_q, _, _ = m.collect_hidden(seqs, Wq)
        tp, tb, _, _, _ = eval_logits(H_q, Y, Wq, m.bias, n_bytes, ref_top1)
        print(f"{name:<31} | {mb:4.2f}M | {ws:5.2f}dB | {hp:8.2f} | {hb:8.4f} | {tp:8.2f} | {tb:8.4f} | {t1:4.1f}% | {t5:4.1f}%  ({time.time()-t0:.1f}s)")


def run_hf(lib, model_name, G, rht):
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        sys.exit("--hf requires `torch` and `transformers` in your Python environment.")
    print(f"\n=== BENCH 6B: Real HuggingFace Model `{model_name}` (G={G}, FWHT={rht}) ===")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    text = "\n\n".join(EVAL_PROMPTS)
    ids = tok(text, return_tensors="pt").input_ids
    n_bytes = len(text.encode("utf-8"))
    with torch.no_grad():
        loss0 = float(model(ids, labels=ids).loss.item())
    ppl0 = math.exp(loss0)
    bpb0 = loss0 * (ids.shape[1] - 1) / (n_bytes * math.log(2.0))
    # Snapshot eligible body 2D weight tensors (skip embeddings & lm_head)
    targets = []
    for n, p in model.named_parameters():
        if p.ndim != 2 or any(k in n.lower() for k in ("wte", "wpe", "embed", "lm_head")):
            continue
        if p.shape[1] % G == 0 or p.shape[0] % G == 0:
            targets.append((n, p, p.detach().cpu().numpy().copy()))
    total_w = sum(arr.size for _, _, arr in targets)
    print(f"  Quantizing {len(targets)} matrices ({total_w/1e6:.2f}M params) | tokens={ids.shape[1]} | FP32 PPL={ppl0:.2f} BPB={bpb0:.4f}")
    hdr = f"{'Method':<31} | {'eff b/w':>7} | {'MB':>6} | {'W SQNR':>7} | {'PPL':>8} | {'dPPL':>7} | {'BPB':>8}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for mid, name, pbw in METHODS:
        t0 = time.time()
        sig, err = 0.0, 0.0
        with torch.no_grad():
            for n, p, orig in targets:
                tr = (orig.shape[1] % G != 0)
                src = orig.T if tr else orig
                qh = qdq(lib, src, G, mid, rht=rht)
                if tr:
                    qh = qh.T
                sig += float(np.sum(orig.astype(np.float64) ** 2))
                err += float(np.sum((orig.astype(np.float64) - qh.astype(np.float64)) ** 2))
                p.copy_(torch.from_numpy(qh))
            loss = float(model(ids, labels=ids).loss.item())
        ppl = math.exp(loss)
        bpb = loss * (ids.shape[1] - 1) / (n_bytes * math.log(2.0))
        ebw = pbw + 16.0 / G
        mb = total_w * ebw / 8.0 / 1e6
        ws = 10.0 * math.log10(sig / max(err, 1e-18))
        print(f"{name:<31} | {ebw:6.3f}b | {mb:5.1f}M | {ws:5.2f}dB | {ppl:8.2f} | {ppl-ppl0:+7.2f} | {bpb:8.4f}  ({time.time()-t0:.1f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pip-dir", default="", help="Path to Pip-Cardputer/models/v15_c")
    ap.add_argument("--hf", default="", help="Optional HuggingFace causal LM (e.g. gpt2)")
    ap.add_argument("--g", type=int, default=64, choices=[32, 64, 128])
    ap.add_argument("--rht", action="store_true", help="Also run orthonormal block-FWHT pass")
    ap.add_argument("--verify", action="store_true", help="Fast sanity check only")
    args = ap.parse_args()

    lib = load_lib()
    if args.verify:
        rng = np.random.default_rng(0)
        W = rng.standard_normal((64, 128)).astype(np.float32)
        for mid, name, _ in METHODS:
            Wh = qdq(lib, W, 64, mid, rht=1 if mid == 8 else 0)
            assert np.all(np.isfinite(Wh)), f"Non-finite in {name}"
            if mid == 9:
                assert sqnr_db(W, Wh) > 16.0, "Int4 SQNR too low"
        print("  [OK] bench6_real_weights.py --verify passed (all 10 methods + FWHT + 2I/D4/KM255+8ax init)")
        return

    pip_dir = args.pip_dir
    if not pip_dir and not args.hf:
        for cand in [
            os.path.expanduser("~/Pip-Cardputer/models/v15_c"),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "Pip-Cardputer", "models", "v15_c")),
        ]:
            if os.path.exists(os.path.join(cand, "pipnext.bin")):
                pip_dir = cand; break

    if pip_dir:
        run_pip(lib, pip_dir, rht=0)
        if args.rht:
            run_pip(lib, pip_dir, rht=1)
    elif not args.hf:
        print("Could not auto-find Pip-Cardputer/models/v15_c.")
        print("Pass --pip-dir /path/to/Pip-Cardputer/models/v15_c or --hf gpt2")
        sys.exit(1)

    if args.hf:
        run_hf(lib, args.hf, args.g, rht=0)
        if args.rht:
            run_hf(lib, args.hf, args.g, rht=1)


if __name__ == "__main__":
    main()
