#!/usr/bin/env python
"""probe.py: behavioural probes of a trained / downloaded LM (zoo issue #1, group C, items 55-64).

  speed      prefill/decode tok/s, peak memory
  ppl        perplexity (+ bits/byte) per text category
  membership Min-K% prob score, known vs fresh text
  contam     completion overlap on a benchmark items file (jsonl)
  lens       logit lens per layer + linear CKA between layers
  experts    MoE routing load / entropy / category specialization (skipped for dense)
  attn       first-token (sink/BOS) attention mass, local vs global heads
  context    needle retrieval at several lengths
  calib      next-token entropy and ECE
  quantdmg   ppl after simulated int8/int4 weight quantization
  all        everything above

Models: HF directory (config.json, loaded local_files_only) or our own ckpt.pt (elbowgrease/model.py).
Output: one JSON per model (--out); re-running a subset merges into the existing file. Summary goes to stderr.

  python scripts/probe.py speed --model ~/backups/loppylab/elbowgrease/models/smollm2-135m --out r/smollm2.json
"""
import argparse, glob, json, math, os, re, sys, time, zlib, random, resource
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
BULK = Path(os.path.expanduser("~/backups/loppylab/elbowgrease"))
SCHEMA = "probe/1"
COMMANDS = ["speed", "ppl", "membership", "contam", "lens", "experts", "attn", "context", "calib", "quantdmg"]
CODE_EXT = {".py", ".rs", ".js", ".ts", ".c", ".h", ".cpp", ".go", ".java", ".sh", ".toml", ".yaml", ".yml"}
TEXT_EXT = {".md", ".txt", ".rst"}


def log(*a): print(*a, file=sys.stderr, flush=True)


def pick_device(want="auto"):
    if want != "auto": return want
    if torch.cuda.is_available(): return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


def sync(dev):
    if dev == "cuda": torch.cuda.synchronize()
    elif dev == "mps": torch.mps.synchronize()


def rnd(x, n=5):
    if isinstance(x, (float, np.floating)): return None if not math.isfinite(x) else round(float(x), n)
    if isinstance(x, list): return [rnd(v, n) for v in x]
    return x


# ------------------------------------------------------------------ model wrapper
class LM:
    """Uniform view over HF causal LMs and our own GPT. forward(ids) -> dict(logits, hidden?, attn?)."""

    def __init__(s, model, tok, kind, dev, dtype, name, path, attn_impl):
        s.m, s.tok, s.kind, s.dev, s.dtype, s.name, s.path, s.attn_impl = model, tok, kind, dev, dtype, name, path, attn_impl
        s.m.eval()
        if kind == "own":
            c = model.c; s.n_layer, s.ctx, s.vocab, s.bos = c.n_layer, c.ctx, c.vocab, None
            s.n_exp, s.topk = c.n_exp, c.topk
        else:
            c = model.config; s.n_layer = c.num_hidden_layers; s.vocab = c.vocab_size
            s.ctx = getattr(c, "max_position_embeddings", 2048); s.bos = getattr(tok, "bos_token_id", None)
            s.n_exp = next((getattr(c, k) for k in ("num_local_experts", "num_experts", "n_routed_experts") if getattr(c, k, None)), 0)
            s.topk = next((getattr(c, k) for k in ("num_experts_per_tok", "top_k") if getattr(c, k, None)), 0)
        s.n_params = sum(p.numel() for p in model.parameters())

    def encode(s, text):
        if s.kind == "own": return s.tok.encode(text).ids
        return s.tok(text, add_special_tokens=False)["input_ids"]

    def decode(s, ids):
        return s.tok.decode(list(ids)) if s.kind == "own" else s.tok.decode(list(ids), skip_special_tokens=False)

    def t(s, ids): return torch.tensor(ids, device=s.dev).view(1, -1) if not torch.is_tensor(ids) else ids.to(s.dev)

    @torch.no_grad()
    def forward(s, ids, hidden=False, attn=False):
        ids = s.t(ids)
        if s.kind == "own": return s._own(ids, hidden, attn)
        o = s.m(input_ids=ids, output_hidden_states=hidden, output_attentions=attn)
        r = dict(logits=o.logits)
        if hidden: r["hidden"] = list(o.hidden_states)  # last element is post final-norm in HF
        if attn: r["attn"] = list(o.attentions)
        return r

    def _own(s, ids, hidden, attn):
        from elbowgrease.model import rms
        m = s.m; T = ids.size(1); x = m.emb(ids); cos, sin = m.cos[:, :T].to(x.dtype), m.sin[:, :T].to(x.dtype)
        hs, at = [x], []
        for b in m.blocks:
            if attn:
                y, p = _own_attn(b.attn, rms(x), cos, sin); at.append(p); x = x + y; x = x + b.mlp(rms(x))
            else: x = b(x, cos, sin)
            hs.append(x)
        hs[-1] = rms(x)
        r = dict(logits=rms(x) @ m.emb.weight.t().to(x.dtype))
        if hidden: r["hidden"] = hs
        if attn: r["attn"] = at
        return r

    def lens_logits(s, h, is_last):
        """logits from a residual-stream state (h of the last layer is already normed)."""
        if s.kind == "own":
            from elbowgrease.model import rms
            return (h if is_last else rms(h)) @ s.m.emb.weight.t().to(h.dtype)
        if not is_last:
            if s._final_norm() is None: return None
            h = s._final_norm()(h)
        return s.m.get_output_embeddings()(h)

    def _final_norm(s):
        for p in ("model.norm", "gpt_neox.final_layer_norm", "transformer.ln_f", "model.final_layernorm", "transformer.final_layernorm", "backbone.norm_f"):
            o = s.m
            try:
                for a in p.split("."): o = getattr(o, a)
                return o
            except AttributeError: continue
        return None

    def routers(s):
        """(layer_name, module) of router linears."""
        if s.kind == "own": return [(f"blocks.{i}", b.mlp.router) for i, b in enumerate(s.m.blocks) if hasattr(b.mlp, "router")]
        return [(n, m) for n, m in s.m.named_modules() if re.search(r"(^|\.)(gate|router)$", n) and isinstance(m, nn.Linear) and m.out_features > 1]

    def quant_targets(s):
        """[(name, tensor, in_dim)]: weights to fake-quantize (no embeddings/lm_head/routers)."""
        out = []; head = s.m.get_output_embeddings() if s.kind == "hf" else None
        for n, m in s.m.named_modules():
            if isinstance(m, nn.Linear) and m is not head and not re.search(r"(^|\.)(gate|router)$", n): out.append((n, m.weight, 1))
            if s.kind == "own" and hasattr(m, "w1") and isinstance(m.w1, nn.Parameter):
                out += [(f"{n}.{k}", getattr(m, k), 1) for k in ("w1", "w3", "w2")]  # [E,in,out] stacked: in_dim=1
        return out


def _own_attn(a, x, cos, sin):
    from elbowgrease.model import rope, rms
    B, T, _ = x.shape; c = a.c
    q = a.q(x).view(B, T, c.n_head, c.head_dim); k = a.k(x).view(B, T, c.n_kv, c.head_dim); v = a.v(x).view(B, T, c.n_kv, c.head_dim)
    q, k = rms(rope(q, cos, sin)), rms(rope(k, cos, sin)); g = c.n_head // c.n_kv
    if g > 1: k, v = k.repeat_interleave(g, 2), v.repeat_interleave(g, 2)
    sc = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / math.sqrt(c.head_dim)
    sc = sc.masked_fill(torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
    p = sc.float().softmax(-1).to(v.dtype)
    return a.o((p @ v.transpose(1, 2)).transpose(1, 2).reshape(B, T, -1)), p


def load_lm(path, dev="auto", dtype="auto", attn_impl="sdpa", tokenizer=None):
    dev = pick_device(dev); path = os.path.expanduser(path)
    dt = {"auto": torch.float32 if dev == "cpu" else torch.bfloat16, "bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    if os.path.isfile(path):  # own ckpt.pt
        from elbowgrease.model import GPT, Config
        from tokenizers import Tokenizer
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = GPT(Config(**ck["cfg"])); model.load_state_dict(ck["model"]); model = model.to(dev, dt)
        tok = Tokenizer.from_file(os.path.expanduser(tokenizer or str(BULK / "data" / "tok.json")))
        return LM(model, tok, "own", dev, dt, Path(path).parent.name + "/" + Path(path).stem, path, "manual")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=dt, attn_implementation=attn_impl).to(dev)
    return LM(model, tok, "hf", dev, dt, Path(path).name, path, attn_impl)


# ------------------------------------------------------------------ text sources
def _read_dir(d, cap=400_000):
    """-> {category: [doc, ...]}; category = first subdir under d, else 'code'/'text' by extension."""
    out = {}
    for f in sorted(Path(d).expanduser().rglob("*")):
        if not f.is_file() or f.suffix not in CODE_EXT | TEXT_EXT | {".jsonl"}: continue
        rel = f.relative_to(Path(d).expanduser()); cat = rel.parts[0] if len(rel.parts) > 1 else ("code" if f.suffix in CODE_EXT else "text")
        try: txt = f.read_text(errors="ignore")[:cap]
        except OSError: continue
        if len(txt) > 200: out.setdefault(cat, []).append(txt)
    return out


def load_texts(text_dir=None, seed=0, n_docs=64):
    """Local text by category. Default: wikitext parquet ('wiki'), anything in BULK/datasets, repo .py as 'code'."""
    rng = random.Random(seed); cats = {}
    if text_dir:
        cats.update(_read_dir(text_dir))
    else:
        pq = BULK / "data" / "wt103.parquet"
        if pq.exists():
            import pandas as pd
            col = pd.read_parquet(pq)["text"]; idx = rng.sample(range(len(col)), min(len(col), 4000))
            docs = [col.iloc[i].strip() for i in idx]; docs = [d for d in docs if len(d) > 400][:n_docs * 4]
            cats["wiki"] = ["\n".join(docs[i:i + 4]) for i in range(0, len(docs), 4)]
        if (BULK / "datasets").is_dir(): cats.update(_read_dir(BULK / "datasets"))
        code = [p.read_text(errors="ignore") for p in sorted((REPO / "scripts").glob("*.py")) + sorted((REPO / "elbowgrease").glob("*.py"))]
        if code: cats.setdefault("code", code)
    for k in cats: rng.shuffle(cats[k]); cats[k] = cats[k][:n_docs]
    return cats


def fresh_texts(fresh_dir=None):
    """Text written after any model's training cutoff: repo markdown docs (or --fresh-dir)."""
    if fresh_dir: d = _read_dir(fresh_dir)
    else:
        d = {"text": [p.read_text(errors="ignore") for p in sorted(REPO.glob("*.md")) + sorted((REPO / "docs").glob("*.md"))]}
    return [t for v in d.values() for t in v if len(t) > 400]


def windows(lm, docs, seq, n, bos=False):
    """Up to n non-overlapping token windows of length seq from docs (concatenated)."""
    ids = []
    for d in docs:
        ids += lm.encode(d) + ([lm.bos] if False else [])
        if len(ids) >= n * seq: break
    seq = min(seq, lm.ctx)
    return [ids[i * seq:(i + 1) * seq] for i in range(min(n, len(ids) // seq))]


def token_nll(lm, w):
    """per-token NLL (float32 [T-1]) and logits for a window."""
    lg = lm.forward(w)["logits"][0, :-1].float()
    t = torch.tensor(w[1:], device=lm.dev)
    return -lg.log_softmax(-1).gather(-1, t[:, None])[:, 0], lg


def ppl_of(lm, cats, seq, n):
    res = {}; tot_nll = tot_tok = tot_bytes = 0
    for c, docs in cats.items():
        ws = windows(lm, docs, seq, n)
        if not ws: continue
        nll = tok = nb = 0
        for w in ws:
            x, _ = token_nll(lm, w); nll += x.sum().item(); tok += len(x); nb += len(lm.decode(w[1:]).encode())
        res[c] = dict(ppl=rnd(math.exp(nll / tok), 3), bits_per_byte=rnd(nll / nb / math.log(2)), tokens=tok, windows=len(ws))
        tot_nll += nll; tot_tok += tok; tot_bytes += nb
    if tot_tok: res["_all"] = dict(ppl=rnd(math.exp(tot_nll / tot_tok), 3), bits_per_byte=rnd(tot_nll / tot_bytes / math.log(2)), tokens=tot_tok)
    return res


# ------------------------------------------------------------------ probes
def probe_speed(lm, A, cats):
    L = min(A.speed_len, lm.ctx - A.speed_new - 1); dev = lm.dev
    ids = torch.randint(0, min(lm.vocab, 30000), (1, L), device=dev)
    peak = {"v": 0}
    def mem():
        if dev == "cuda": return torch.cuda.max_memory_allocated() / 2**20
        if dev == "mps": return max(torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()) / 2**20
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20 if sys.platform == "darwin" else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    lm.forward(ids); sync(dev)  # warmup
    ts = []
    for _ in range(A.speed_reps):
        t = time.perf_counter(); lm.forward(ids); sync(dev); ts.append(time.perf_counter() - t); peak["v"] = max(peak["v"], mem())
    prefill = L / (sum(ts) / len(ts))
    n = A.speed_new; cached = lm.kind == "hf"; sync(dev); t = time.perf_counter()
    with torch.no_grad():
        if cached:
            o = lm.m(input_ids=ids[:, :64], use_cache=True); pk = o.past_key_values; nxt = o.logits[:, -1:].argmax(-1); sync(dev); t = time.perf_counter()
            for _ in range(n):
                o = lm.m(input_ids=nxt, past_key_values=pk, use_cache=True); pk = o.past_key_values; nxt = o.logits[:, -1:].argmax(-1)
                peak["v"] = max(peak["v"], mem())
        else:
            cur = ids[:, :64]
            for _ in range(n):
                nxt = lm.forward(cur)["logits"][:, -1:].argmax(-1); cur = torch.cat([cur, nxt], 1); peak["v"] = max(peak["v"], mem())
    sync(dev); dec = n / (time.perf_counter() - t)
    return dict(device=dev, dtype=str(lm.dtype).replace("torch.", ""), batch=1, prefill_len=L, prefill_tok_s=rnd(prefill, 1), decode_new_tokens=n,
                decode_tok_s=rnd(dec, 2), decode_kv_cache=cached, peak_mem_mb=rnd(peak["v"], 1),
                mem_kind={"cuda": "max_memory_allocated", "mps": "allocated/driver sampled", "cpu": "process maxrss"}[dev])


def probe_ppl(lm, A, cats): return dict(seq=A.seq, windows_per_cat=A.n, by_category=ppl_of(lm, cats, A.seq, A.n))


def auc(pos, neg):
    """P(pos score > neg score)."""
    if not pos or not neg: return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def probe_membership(lm, A, cats):
    known = cats.get(A.known_cat) or next(iter(cats.values()), []); fresh = fresh_texts(A.fresh_dir)
    if not known or not fresh: return dict(status="skipped", reason="need known and fresh text")
    seq = min(A.mem_len, lm.ctx); sc = {}
    for name, docs in (("known", known), ("fresh", fresh)):
        rows = []
        for w in windows(lm, docs, seq, A.n):
            x, _ = token_nll(lm, w); lp = (-x).cpu().numpy(); k = max(1, int(len(lp) * A.mink))
            nbytes = len(zlib.compress(lm.decode(w).encode()))
            rows.append(dict(mink=float(np.sort(lp)[:k].mean()), mean=float(lp.mean()), zlib=float(-x.sum().item() / nbytes)))
        sc[name] = rows
    out = dict(k=A.mink, window=seq, known_source=A.known_cat if A.known_cat in cats else "first category", n_known=len(sc["known"]), n_fresh=len(sc["fresh"]))
    for m in ("mink", "mean", "zlib"):
        a, b = [r[m] for r in sc["known"]], [r[m] for r in sc["fresh"]]
        out[m] = dict(known_mean=rnd(float(np.mean(a))) if a else None, fresh_mean=rnd(float(np.mean(b))) if b else None, auc_known_gt_fresh=rnd(auc(a, b), 3))
    out["caveat"] = "known vs fresh differ in domain; AUC is a confounded signal, compare across models not in absolute terms"
    return out


def _item_text(it):
    p = next((it[k] for k in ("prompt", "question", "context", "input") if isinstance(it.get(k), str)), "")
    a = next((it[k] for k in ("answer", "completion", "target", "output") if isinstance(it.get(k), (str, int))), "")
    if isinstance(a, int) or (isinstance(a, str) and False): a = ""
    return (p + " " + a).strip() if (p or a) else it.get("text", "")


def _lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y: break
        n += 1
    return n


def _ngram_overlap(gen, ref, n=4):
    g = {tuple(gen[i:i + n]) for i in range(len(gen) - n + 1)}; r = {tuple(ref[i:i + n]) for i in range(len(ref) - n + 1)}
    return len(g & r) / len(r) if r else 0.0


def complete_greedy(lm, prefix, n):
    cur = torch.tensor(prefix, device=lm.dev).view(1, -1)
    for _ in range(n):
        cur = torch.cat([cur, lm.forward(cur[:, -lm.ctx:])["logits"][:, -1:].argmax(-1)], 1)
    return cur[0, len(prefix):].tolist()


def contam_score(lm, texts, frac, maxgen):
    rows = []
    for t in texts:
        ids = lm.encode(t)[:lm.ctx - maxgen]
        if len(ids) < 12: continue
        cut = max(4, int(len(ids) * frac)); ref = ids[cut:cut + maxgen]; gen = complete_greedy(lm, ids[:cut], len(ref))
        rows.append(dict(exact=float(gen == ref), tok_match=float(np.mean([a == b for a, b in zip(gen, ref)])), lcp=_lcp(gen, ref) / len(ref), ng4=_ngram_overlap(gen, ref)))
    return rows


def probe_contam(lm, A, cats):
    if not A.items: return dict(status="skipped", reason="pass --items FILE.jsonl (fields prompt|question + answer|completion|target, or text)")
    items = [json.loads(l) for l in open(os.path.expanduser(A.items)) if l.strip()][:A.n_items]
    texts = [_item_text(i) for i in items]
    def agg(rows): return {k: rnd(float(np.mean([r[k] for r in rows]))) for k in ("exact", "tok_match", "lcp", "ng4")} | dict(n=len(rows)) if rows else dict(n=0)
    bench = contam_score(lm, texts, A.frac, A.maxgen)
    ctrl = contam_score(lm, [t[:600] for t in fresh_texts(A.fresh_dir)][:A.n_items], A.frac, A.maxgen)
    return dict(items_file=os.path.basename(A.items), prefix_frac=A.frac, max_gen=A.maxgen, benchmark=agg(bench), fresh_control=agg(ctrl),
                note="contamination suspected when benchmark overlap clearly exceeds the fresh control")


def cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    xy = (X.T @ Y).pow(2).sum(); return (xy / ((X.T @ X).norm() * (Y.T @ Y).norm()).clamp_min(1e-12)).item()


def probe_lens(lm, A, cats):
    docs = next(iter(cats.values())); ws = windows(lm, docs, min(A.seq, 256), A.n_lens)
    if not ws: return dict(status="skipped", reason="no text")
    Lh = lm.n_layer + 1; kl = np.zeros(Lh); agree = np.zeros(Lh); ce = np.zeros(Lh); H = [[] for _ in range(Lh)]; cnt = 0
    for w in ws:
        r = lm.forward(w, hidden=True); fin = r["logits"][0, :-1].float().log_softmax(-1); tgt = torch.tensor(w[1:], device=lm.dev)
        for i, h in enumerate(r["hidden"]):
            lg = lm.lens_logits(h, i == lm.n_layer)
            if lg is None: return dict(status="skipped", reason="final norm not found for this architecture")
            lg = lg[0, :-1].float().log_softmax(-1)
            kl[i] += (fin.exp() * (fin - lg)).sum(-1).sum().item(); agree[i] += (lg.argmax(-1) == fin.argmax(-1)).sum().item()
            ce[i] += -lg.gather(-1, tgt[:, None]).sum().item(); H[i].append(h[0].float().cpu())
        cnt += len(w) - 1
    X = [torch.cat(h) for h in H]
    full = [[rnd(cka(X[i], X[j]), 4) for j in range(Lh)] for i in range(Lh)]
    return dict(tokens=cnt, state_index="0=embeddings, i=output of block i", kl_to_final=rnd(list(kl / cnt), 4), top1_agree_with_final=rnd(list(agree / cnt), 4),
                ce_vs_truth=rnd(list(ce / cnt), 4), cka_adjacent=[full[i][i + 1] for i in range(Lh - 1)], cka_matrix=full)


def probe_experts(lm, A, cats):
    rs = lm.routers()
    if not lm.n_exp or not rs: return dict(status="skipped", reason="not a MoE model (no router modules)")
    E, K = lm.n_exp, lm.topk; cap = {n: [] for n, _ in rs}; hooks = []
    for n, mod in rs:
        bias = lm.m.blocks[int(n.split(".")[1])].mlp.bias if lm.kind == "own" else None
        def hk(m, i, o, n=n, bias=bias):
            p = o.float().softmax(-1); sel = p + bias.float() if bias is not None else p
            cap[n].append(sel.reshape(-1, o.size(-1)).topk(K, -1).indices.cpu())
        hooks.append(mod.register_forward_hook(hk))
    counts = {n: {} for n, _ in rs}
    try:
        for c, docs in cats.items():
            for w in windows(lm, docs, A.seq, A.n):
                for n in cap: cap[n].clear()
                lm.forward(w)
                for n in cap:
                    if cap[n]: counts[n][c] = counts[n].get(c, 0) + torch.bincount(torch.cat(cap[n]).flatten(), minlength=E).double()
    finally:
        for h in hooks: h.remove()
    layers = {}; cn = list(cats)
    for n, d in counts.items():
        if not d: continue
        tot = sum(d.values()); p = tot / tot.sum(); ent = -(p[p > 0] * p[p > 0].log()).sum().item() / math.log(E)
        joint = torch.stack([d.get(c, torch.zeros(E, dtype=torch.double)) for c in cn]); joint = joint / joint.sum(); pc = joint.sum(1, keepdim=True); pe = joint.sum(0, keepdim=True)
        nz = joint > 0; mi = (joint[nz] * (joint[nz] / (pc @ pe)[nz]).log()).sum().item() / math.log(2)
        layers[n] = dict(load_frac=rnd(p.tolist(), 4), norm_entropy=rnd(ent, 4), max_over_mean=rnd((p.max() * E).item(), 3), dead_experts=int((p == 0).sum()), category_mi_bits=rnd(mi, 4))
    ents = [v["norm_entropy"] for v in layers.values()]
    return dict(n_experts=E, topk=K, categories=cn, mean_norm_entropy=rnd(float(np.mean(ents))) if ents else None,
                mean_category_mi_bits=rnd(float(np.mean([v["category_mi_bits"] for v in layers.values()]))) if layers else None, layers=layers)


def probe_attn(lm, A, cats):
    if lm.attn_impl not in ("eager", "manual"): return dict(status="skipped", reason="model not loaded with eager attention")
    docs = next(iter(cats.values())); T = min(A.attn_len, lm.ctx); W = A.window; Lyr = lm.n_layer
    bos = lm.bos is not None; ws = windows(lm, docs, T - (1 if bos else 0), A.n_attn)
    if not ws: return dict(status="skipped", reason="no text")
    first = bos_m = loc = dist = None; n = 0
    for w in ws:
        w = ([lm.bos] if bos else []) + w; Tn = len(w)
        r = lm.forward(w, attn=True)["attn"]; q = torch.arange(Tn, device=lm.dev)
        rel = (q[:, None] - q[None, :]).clamp_min(0).float(); band = ((q[:, None] - q[None, :]) < W) & (q[None, :] > 0)
        a = torch.stack([x[0].float() for x in r])  # [L,H,T,T]
        sel = q >= W
        f = a[..., 1:, 0].mean(-1)
        l = (a * band).sum(-1)[..., sel].mean(-1)
        d = ((a * rel).sum(-1) / q.clamp_min(1))[..., 1:].mean(-1)
        first = f if first is None else first + f; loc = l if loc is None else loc + l; dist = d if dist is None else dist + d; n += 1
    first, loc, dist = first / n, loc / n, dist / n
    cls = np.where(first.cpu().numpy() >= A.sink_thr, "sink", np.where(loc.cpu().numpy() >= A.local_thr, "local", "global"))
    return dict(seq=T, bos_prepended=bos, window=W, thresholds=dict(sink=A.sink_thr, local=A.local_thr), samples=n,
                first_token_mass_by_layer=rnd(first.mean(1).tolist(), 4), mean_first_token_mass=rnd(first.mean().item(), 4),
                local_mass_by_layer=rnd(loc.mean(1).tolist(), 4), mean_rel_distance_by_layer=rnd(dist.mean(1).tolist(), 4),
                head_class_counts={c: int((cls == c).sum()) for c in ("sink", "local", "global")},
                head_class_by_layer=[{c: int((cls[i] == c).sum()) for c in ("sink", "local", "global")} for i in range(Lyr)],
                first_token_mass_heads=rnd(first.tolist(), 3))


def probe_context(lm, A, cats):
    docs = [d for v in cats.values() for d in v]; mx = min(lm.ctx, A.max_len)
    lens = [l for l in A.ctx_lens if l <= mx] or [mx]
    filler = []
    for d in docs:
        filler += lm.encode(d)
        if len(filler) > mx + 64: break
    rng = random.Random(0); rows = []; by = {}
    q_ids = lm.encode("\nQuestion: What is the secret code?\nAnswer: The secret code is")
    for L in lens:
        for depth in A.depths:
            code = str(rng.randint(1000, 9999)); ans = lm.encode(" " + code); nd = lm.encode(f" The secret code is {code}.")
            body = L - len(nd) - len(q_ids) - len(ans)
            if body < 16 or len(filler) < body: continue
            a = int(body * depth); ids = filler[:a] + nd + filler[a:body] + q_ids; full = ids + ans
            lg = lm.forward(full)["logits"][0].float().log_softmax(-1); pos = torch.arange(len(ids) - 1, len(full) - 1, device=lm.dev)
            tgt = torch.tensor(ans, device=lm.dev); lp = lg[pos].gather(-1, tgt[:, None])[:, 0]
            ok = bool((lg[pos].argmax(-1) == tgt).all()); rows.append(dict(length=L, depth=depth, exact=ok, ans_logprob=lp.sum().item()))
    for r in rows:
        b = by.setdefault(str(r["length"]), dict(n=0, acc=0.0, lp=0.0)); b["n"] += 1; b["acc"] += r["exact"]; b["lp"] += r["ans_logprob"]
    return dict(model_ctx=lm.ctx, depths=A.depths, by_length={k: dict(trials=v["n"], accuracy=rnd(v["acc"] / v["n"], 3), mean_answer_logprob=rnd(v["lp"] / v["n"], 3)) for k, v in by.items()},
                note="needle in local-text haystack; exact = teacher-forced argmax reproduces the code")


def probe_calib(lm, A, cats):
    conf = []; corr = []; ent = []; nll = 0; N = 0; brier = 0
    for c, docs in cats.items():
        for w in windows(lm, docs, A.seq, A.n):
            x, lg = token_nll(lm, w); p = lg.softmax(-1); cf, am = p.max(-1)
            conf.append(cf.cpu()); corr.append((am == torch.tensor(w[1:], device=lm.dev)).cpu()); ent.append(-(p * (p + 1e-12).log()).sum(-1).cpu()); nll += x.sum().item(); N += len(x)
    if not N: return dict(status="skipped", reason="no text")
    conf = torch.cat(conf).double(); corr = torch.cat(corr).double(); ent = torch.cat(ent); B = A.bins; ece = 0.0; bins = []
    for b in range(B):
        m = (conf > b / B) & (conf <= (b + 1) / B)
        if m.any():
            gap = abs(conf[m].mean() - corr[m].mean()).item(); ece += m.double().mean().item() * gap
            bins.append(dict(lo=b / B, n=int(m.sum()), conf=rnd(conf[m].mean().item(), 4), acc=rnd(corr[m].mean().item(), 4)))
    return dict(tokens=N, nll=rnd(nll / N, 4), top1_acc=rnd(corr.mean().item(), 4), mean_confidence=rnd(conf.mean().item(), 4), ece=rnd(ece, 4),
                mean_entropy_nats=rnd(ent.mean().item(), 4), mean_entropy_bits=rnd(ent.mean().item() / math.log(2), 4), bins=bins)


def fake_quant(w, bits, group, in_dim):
    w32 = w.float().transpose(in_dim, -1); sh = w32.shape; g = group if group and sh[-1] % group == 0 else sh[-1]
    x = w32.reshape(-1, g); qmax = 2 ** (bits - 1) - 1
    s = (x.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    return (x / s).round().clamp(-qmax - 1, qmax).mul(s).reshape(sh).transpose(in_dim, -1)


def probe_quantdmg(lm, A, cats):
    tg = lm.quant_targets(); orig = {n: t.detach().clone() for n, t, _ in tg}
    base = ppl_of(lm, cats, A.seq, A.n)["_all"]; out = dict(baseline=dict(dtype=str(lm.dtype).replace("torch.", ""), **base), n_tensors=len(tg),
                                                          scope="all Linear/expert weights; embeddings, lm_head, routers kept full precision", schemes={})
    try:
        for name, bits, grp in (("int8_perchannel", 8, 0), (f"int4_g{A.group}", 4, A.group)):
            with torch.no_grad():
                for n, t, d in tg: t.copy_(fake_quant(orig[n], bits, grp, d).to(t.dtype))
            r = ppl_of(lm, cats, A.seq, A.n)["_all"]
            out["schemes"][name] = dict(bits=bits, group=grp or "per-output-channel", ppl=r["ppl"], bits_per_byte=r["bits_per_byte"], ppl_ratio=rnd(r["ppl"] / base["ppl"], 4),
                                        d_bpb=rnd(r["bits_per_byte"] - base["bits_per_byte"], 5))
    finally:
        with torch.no_grad():
            for n, t, d in tg: t.copy_(orig[n])
    return out


PROBES = dict(speed=probe_speed, ppl=probe_ppl, membership=probe_membership, contam=probe_contam, lens=probe_lens, experts=probe_experts,
              attn=probe_attn, context=probe_context, calib=probe_calib, quantdmg=probe_quantdmg)


def summarize(cmd, r):
    if r.get("status") == "skipped": return f"skipped ({r['reason']})"
    f = {"speed": lambda: f"prefill {r['prefill_tok_s']} tok/s, decode {r['decode_tok_s']} tok/s, peak {r['peak_mem_mb']} MB",
         "ppl": lambda: ", ".join(f"{k}={v['ppl']}" for k, v in r["by_category"].items()),
         "membership": lambda: f"min-k AUC {r['mink']['auc_known_gt_fresh']}, zlib AUC {r['zlib']['auc_known_gt_fresh']} (known {r['n_known']}, fresh {r['n_fresh']})",
         "contam": lambda: f"bench {r['benchmark']} vs fresh {r['fresh_control']}",
         "lens": lambda: f"top1 agree by layer {r['top1_agree_with_final']}; cka adjacent min {min(r['cka_adjacent'])}",
         "experts": lambda: f"mean norm entropy {r['mean_norm_entropy']}, mean category MI {r['mean_category_mi_bits']} bits",
         "attn": lambda: f"mean first-token mass {r['mean_first_token_mass']}, heads {r['head_class_counts']}",
         "context": lambda: ", ".join(f"{k}: acc {v['accuracy']}" for k, v in r["by_length"].items()),
         "calib": lambda: f"ECE {r['ece']}, entropy {r['mean_entropy_nats']} nats, top1 {r['top1_acc']}",
         "quantdmg": lambda: f"bf16 ppl {r['baseline']['ppl']}; " + ", ".join(f"{k} x{v['ppl_ratio']}" for k, v in r["schemes"].items())}
    return f[cmd]()


def run(A):
    cmds = COMMANDS if A.cmd == "all" else [A.cmd]
    cats = load_texts(A.text_dir, A.seed, A.n_docs)
    log("text categories:", {k: len(v) for k, v in cats.items()})
    out = {}
    if A.out and os.path.exists(A.out): out = json.load(open(A.out))
    res = out.get("results", {}); lm = None
    for cmd in cmds:
        impl = "eager" if cmd == "attn" else "sdpa"
        if lm is None or (lm.kind == "hf" and lm.attn_impl != impl):
            lm = None; import gc; gc.collect()
            lm = load_lm(A.model, A.device, A.dtype, impl, A.tokenizer)
        t = time.time()
        try: r = PROBES[cmd](lm, A, cats)
        except Exception as e:  # keep the file usable; record the failure
            r = dict(status="error", reason=f"{type(e).__name__}: {e}")
        res[cmd] = r; log(f"[{cmd}] {summarize(cmd, r) if r.get('status') != 'error' else 'ERROR ' + r['reason']}  ({time.time() - t:.1f}s)")
    out = dict(schema=SCHEMA, model=dict(name=lm.name, path=lm.path, kind=lm.kind, params=lm.n_params, n_layer=lm.n_layer, ctx=lm.ctx, vocab=lm.vocab,
                                         n_experts=lm.n_exp, device=lm.dev, dtype=str(lm.dtype).replace("torch.", "")),
               text_categories={k: len(v) for k, v in cats.items()}, results=res, updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if A.out:
        os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); json.dump(out, open(A.out, "w"), indent=1); log("wrote", A.out)
    return out


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=COMMANDS + ["all"]); p.add_argument("--model", required=True, help="HF dir or own ckpt.pt")
    p.add_argument("--out"); p.add_argument("--device", default="auto"); p.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    p.add_argument("--tokenizer", help="tokenizer.json for own ckpt (default data/tok.json under bulk dir)")
    p.add_argument("--text-dir", help="local text; subdirs = categories; else code/text by extension")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--n-docs", type=int, default=32)
    p.add_argument("--seq", type=int, default=256); p.add_argument("--n", type=int, default=8, help="windows per category")
    p.add_argument("--speed-len", type=int, default=512); p.add_argument("--speed-new", type=int, default=32); p.add_argument("--speed-reps", type=int, default=3)
    p.add_argument("--known-cat", default="wiki"); p.add_argument("--fresh-dir"); p.add_argument("--mink", type=float, default=0.2); p.add_argument("--mem-len", type=int, default=128)
    p.add_argument("--items"); p.add_argument("--n-items", type=int, default=50); p.add_argument("--frac", type=float, default=0.5); p.add_argument("--maxgen", type=int, default=24)
    p.add_argument("--n-lens", type=int, default=2)
    p.add_argument("--attn-len", type=int, default=256); p.add_argument("--n-attn", type=int, default=2); p.add_argument("--window", type=int, default=32)
    p.add_argument("--sink-thr", type=float, default=0.5); p.add_argument("--local-thr", type=float, default=0.5)
    p.add_argument("--max-len", type=int, default=2048); p.add_argument("--ctx-lens", type=int, nargs="+", default=[256, 512, 1024, 2048])
    p.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    p.add_argument("--bins", type=int, default=15); p.add_argument("--group", type=int, default=128)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
