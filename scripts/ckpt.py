#!/usr/bin/env python
"""ckpt.py: weight-only checkpoint analysis (zoo issue #1, group B, items 37-54).

  ckpt.py inspect  PATH                tensors, shapes, dtypes, param breakdown by component
  ckpt.py stats    PATH                42-50: distributions, outliers, spectra, alpha, depth norms, sparsity, heads, experts, embeddings
  ckpt.py lineage  A B                 37-41: cosine/distance per tensor, low-rank delta, merge/upcycle/pruning hints
  ckpt.py compress PATH                51-54: quantization error, low-rank savings, entropy, removal candidates
  ckpt.py static   PATH                79-86 (scripts/ckpt_static.py): sections fake_precision, init_fossil, script_trained, frequency_recovery,
                                       position_embeddings, rope_bands, neuron_to_vocab, static_routing
                                       [--tokenizer tokenizer.json (default: next to the weights)] [--all-layers] [--rope-layout auto|interleaved|half]
                                       [--sections a,b] to run a subset
  `lineage A B` additionally writes (75-78, 87): delta_class {delta_kind, abliteration{abliteration_score, abliterated}, model_edit{edited_layers,
  edit_rank, model_edit}, requant{requant_score, bits, requantised}, frozen{frozen_components, frozen_layers, trained_components, frozen_param_share,
  recipe_guess}} and invariant_fingerprint {invariant_spectrum_corr_mean, vocab_gram_corr, hidden_lineage}
  [--shared-vocab N] [--invariant-max-matrices M] [--no-invariants]

PATH: a .safetensors file, a dir of them, or an elbowgrease ckpt.pt (train.py save()).
Tensors are loaded one at a time (safetensors safe_open / torch.load mmap). JSON to stdout or --out
(a dir, or a path ending in "/", gets <model>.<cmd>.json); human summary to stderr.
Big matrices are row/column-sampled to --max-dim for SVD (singular values rescaled; flagged "sampled").
"""
import argparse, glob, json, math, os, re, sys, time
import torch

SCHEMA = 1
SEED = 0


# ---------------------------------------------------------------- classifier (ported from zoo/py/import_tensors.py)
def classify(name):
    """-> (component, layer_index, expert_index)"""
    m = re.search(r"(?:layers|blocks|h)\.(\d+)\.", name); layer = int(m.group(1)) if m else None
    e = re.search(r"experts\.(\d+)\.", name); expert = int(e.group(1)) if e else None
    n = name
    if n.startswith(("mtp.", "model.mtp", "mtp_")) or ".mtp." in n: comp = "mtp"
    elif re.search(r"(^|\.)(vision|visual)\b|vision_tower|\.visual\.", n): comp = "vision"
    elif "engram.embed" in n: comp = "lookup_table"
    elif "engram" in n: comp = "lookup_proj"
    elif "shared_expert" in n or re.search(r"\.mlp\.shared\.", n): comp = "shared_expert"
    elif expert is not None or re.search(r"(^|\.)experts\.", n) or re.search(r"\.mlp\.w[123]$", n): comp = "routed_expert"   # per-expert, fused [E,...], or own stacked w1/w2/w3
    elif re.search(r"\.(gate|router)\.(weight|bias)|gate\.bias_vl|e_score_correction|\.mlp\.bias$", n): comp = "router"
    elif re.search(r"linear_attn", n): comp = "linear_attn"
    elif re.search(r"(self_attn|\.attn\.|\.attention\.)", n) or re.match(r"^(layers|blocks)\.\d+\.attn", n): comp = "attention"
    elif re.search(r"(mlp|ffn)\.", n): comp = "dense_mlp"
    elif re.search(r"embed_tokens|embed_in|^embed\.|^emb\.|wte|word_embeddings", n): comp = "embed_in"
    elif re.search(r"lm_head|embed_out|^head\.", n): comp = "lm_head"
    elif re.search(r"norm|ln_", n): comp = "norm"
    elif re.search(r"attention\.(masked_)?bias$|inv_freq|position_ids|rotary_emb\.", n): comp = "buffer"   # non-parameter buffers
    else: comp = "other"
    return comp, layer, expert


# ---------------------------------------------------------------- sources
class Source:
    """name -> (shape, dtype) + lazy get(name) returning the native-dtype tensor."""

    def __init__(self, path):
        from safetensors import safe_open
        self.path = os.path.abspath(os.path.expanduser(path)); self.kind = None; self.meta = {}; self._open = {}; self._files = {}; self._info = {}
        p = self.path
        if p.endswith(".pt") or p.endswith(".pth"):
            self.kind = "ckpt.pt"; self.dir = os.path.dirname(p)
            ck = torch.load(p, map_location="cpu", mmap=True, weights_only=False)
            self._sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
            self.meta = {k: ck[k] for k in ("step", "cfg") if isinstance(ck, dict) and k in ck}
            for k, v in self._sd.items(): self._info[k] = (list(v.shape), str(v.dtype).replace("torch.", ""))
        else:
            files = [p] if os.path.isfile(p) else sorted(glob.glob(os.path.join(p, "*.safetensors")))
            if not files: raise SystemExit(f"no .safetensors / ckpt.pt at {p}")
            self.kind = "safetensors"; self.dir = os.path.dirname(p) if os.path.isfile(p) else p
            self.files = files
            for f in files:
                with safe_open(f, "pt") as h:
                    for k in h.keys():
                        sl = h.get_slice(k); self._files[k] = f
                        self._info[k] = (list(sl.get_shape()), sl.get_dtype())
            self._dt = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
                        "I8": "int8", "U8": "uint8", "I16": "int16", "I32": "int32", "I64": "int64", "BOOL": "bool"}
            self._info = {k: (s, self._dt.get(d, d)) for k, (s, d) in self._info.items()}
        self.name = self._model_name()
        self.config = self._read_config()

    def _model_name(self):
        m = re.search(r"models--([^/]+)--([^/]+)", self.path)
        if m: return f"{m.group(1)}/{m.group(2)}"
        if os.path.isdir(self.path): return os.path.basename(self.path)
        stem = os.path.splitext(os.path.basename(self.path))[0]
        return os.path.basename(self.dir) if stem in ("model", "ckpt", "pytorch_model", "model_final") else stem

    def _read_config(self):
        c = {}
        cp = os.path.join(self.dir, "config.json")
        if os.path.exists(cp):
            try: c = json.load(open(cp))
            except Exception: pass
        cfg = self.meta.get("cfg") if self.meta else None
        if isinstance(cfg, dict):   # own format (elbowgrease Config)
            c.update(hidden_size=cfg.get("d"), num_attention_heads=cfg.get("n_head"), num_key_value_heads=cfg.get("n_kv"), head_dim=cfg.get("head_dim"),
                     num_hidden_layers=cfg.get("n_layer"), n_routed_experts=cfg.get("n_exp") or None, own_cfg=cfg)
        return c

    def names(self): return sorted(self._info)
    def info(self, k): return self._info[k]

    def get(self, k):
        if self.kind == "ckpt.pt": return self._sd[k]
        from safetensors import safe_open
        f = self._files[k]
        if f not in self._open: self._open[f] = safe_open(f, "pt")
        return self._open[f].get_tensor(k)

    def heads(self):
        c = self.config; H = c.get("num_attention_heads") or c.get("n_head"); d = c.get("hidden_size") or c.get("n_embd")
        hd = c.get("head_dim") or (d // H if H and d else None)
        return dict(n_head=H, n_kv=c.get("num_key_value_heads") or H, head_dim=hd, d=d)


def numel(shape): return int(math.prod(shape)) if shape else 1
def f32(t): return t.to(torch.float32) if t.is_floating_point() else t.to(torch.float32)

def r(x, n=6):
    """JSON-safe rounded float."""
    if x is None: return None
    x = float(x)
    if math.isnan(x) or math.isinf(x): return None
    if x == 0: return 0.0
    return float(f"{x:.{n}g}")


CHUNK = 8_000_000

def row_chunks(t):
    """yield (row_offset, float32 2-D chunk) over a tensor viewed as [-1, last]."""
    x = t.reshape(-1, t.shape[-1]) if t.dim() >= 2 else t.reshape(1, -1)
    step = max(1, CHUNK // max(1, x.shape[1]))
    for i in range(0, x.shape[0], step): yield i, x[i:i + step].to(torch.float32)


def is_matrix(name, shape):
    return len(shape) >= 2 and min(shape[-2:]) > 1 and numel(shape) >= 256


# ---------------------------------------------------------------- spectrum
def sample_matrix(t, max_dim):
    """2-D native tensor -> float32 matrix with each side <= max_dim, plus scale factor to restore singular values."""
    m, n = t.shape; sampled = False
    if m > max_dim:
        idx = torch.linspace(0, m - 1, max_dim).long(); t = t.index_select(0, idx); sampled = True
    if n > max_dim:
        idx = torch.linspace(0, n - 1, max_dim).long(); t = t.index_select(1, idx); sampled = True
    x = t.to(torch.float32)
    return x, math.sqrt((m * n) / (x.shape[0] * x.shape[1])), sampled


def spectrum(t, max_dim):
    """-> (singular values descending float64 tensor (rescaled), sampled flag, note)"""
    note = None
    if t.dim() == 3: t = t[0]; note = "slice0"
    elif t.dim() > 3: t = t.reshape(t.shape[0], -1); note = "flattened"
    x, sc, sampled = sample_matrix(t, max_dim)
    s = torch.linalg.svdvals(x.to(torch.float64) if x.numel() < 1_000_000 else x).to(torch.float64) * sc
    return s, sampled, note


def spec_metrics(s):
    s = s[s > 0] if (s > 0).any() else s
    if s.numel() == 0: return {}
    p = s / s.sum(); ent = -(p * torch.log(p.clamp_min(1e-300))).sum()
    s2 = s ** 2
    eps = torch.finfo(torch.float32).eps * s[0] * max(1, s.numel())
    smin = s[s > eps][-1] if (s > eps).any() else s[-1]
    out = dict(effective_rank=r(torch.exp(ent)), stable_rank=r(s2.sum() / s2[0]), sigma_max=r(s[0]), sigma_min=r(smin), condition=r(s[0] / smin), n_sv=int(s.numel()),
               top1_energy=r(s2[0] / s2.sum()))
    out.update(powerlaw_alpha(s2))
    return out


def powerlaw_alpha(lam, ncand=30):
    """WeightWatcher-style heavy-tail exponent of the empirical spectral density: discrete-free continuous power-law MLE
    on eigenvalues lam=s^2 of W^T W, xmin chosen by minimising the KS distance (Clauset et al.)."""
    lam = torch.sort(lam[lam > 0], descending=True).values
    n = lam.numel()
    if n < 20: return dict(alpha=None, alpha_xmin=None, alpha_ks=None, alpha_ntail=None)
    kmin, kmax = 8, max(9, int(n * 0.9))
    ks_idx = sorted(set(int(v) for v in torch.linspace(kmin, kmax, ncand).tolist()))
    best = None
    for k in ks_idx:                       # tail = top-k eigenvalues, xmin = k-th largest
        tail = lam[:k]; xmin = tail[-1]
        a = 1.0 + k / torch.log(tail / xmin).sum().clamp_min(1e-12)
        if not torch.isfinite(a): continue
        emp = torch.arange(1, k + 1, dtype=torch.float64) / k          # empirical P(X >= x) for descending tail
        mod = (tail / xmin) ** (1.0 - a)
        d = (emp - mod).abs().max().item()
        if best is None or d < best[0]: best = (d, a.item(), xmin.item(), k)
    if best is None: return dict(alpha=None, alpha_xmin=None, alpha_ks=None, alpha_ntail=None)
    return dict(alpha=r(best[1]), alpha_xmin=r(best[2]), alpha_ks=r(best[0]), alpha_ntail=best[3])


# ---------------------------------------------------------------- stats: per tensor
def tensor_stats(t, max_dim, svd=True):
    """t native tensor. -> dict of per-tensor stats."""
    shape = list(t.shape); out = {}
    if not (t.is_floating_point() or t.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32)):
        return dict(numeric=False)
    n = t.numel(); s1 = s2 = s3 = s4 = 0.0; amax = 0.0; zeros = 0; nan = 0
    colmax = None; colsq = None; rown = []
    for i, c in row_chunks(t):
        bad = ~torch.isfinite(c); nan += int(bad.sum())
        if nan: c = torch.where(bad, torch.zeros_like(c), c)
        d = c.to(torch.float64)
        s1 += d.sum().item(); s2 += (d * d).sum().item(); s3 += (d ** 3).sum().item(); s4 += (d ** 4).sum().item()
        a = c.abs(); amax = max(amax, a.max().item()); zeros += int((c == 0).sum())
        if t.dim() >= 2:
            cm = a.amax(0); colmax = cm if colmax is None else torch.maximum(colmax, cm)
            cs = (d * d).sum(0); colsq = cs if colsq is None else colsq + cs
            rown.append((d * d).sum(1).sqrt().to(torch.float32))
    mean = s1 / n; var = max(s2 / n - mean ** 2, 0.0); std = math.sqrt(var)
    m3 = s3 / n - 3 * mean * s2 / n + 2 * mean ** 3
    m4 = s4 / n - 4 * mean * s3 / n + 6 * mean ** 2 * s2 / n - 3 * mean ** 4
    out.update(numel=n, mean=r(mean), std=r(std), abs_max=r(amax), fro=r(math.sqrt(s2)),
               skew=r(m3 / std ** 3) if std > 0 else None, kurtosis=r(m4 / var ** 2 - 3) if var > 0 else None,   # excess kurtosis
               sparsity=r(zeros / n), nonfinite=nan)
    if t.dim() >= 2 and colmax is not None:
        med = colmax.median().item()
        ratio = colmax.max().item() / med if med > 0 else None
        thr = 6 * med if med > 0 else float("inf")
        idx = (colmax > thr).nonzero().flatten()
        top = torch.topk(colmax, min(5, colmax.numel()))
        out.update(channel_outlier_ratio=r(ratio), n_outlier_channels=int(idx.numel()), n_channels=int(colmax.numel()),
                   outlier_channels=[int(i) for i in top.indices[:5] if colmax[i] > thr] )
        rn = torch.cat(rown); cn = colsq.sqrt().to(torch.float32)
        rmed = rn.median().item(); cmed = cn.median().item()
        out.update(dead_rows_frac=r((rn <= 1e-3 * rmed).float().mean()) if rmed > 0 else None, dead_cols_frac=r((cn <= 1e-3 * cmed).float().mean()) if cmed > 0 else None,
                   row_norm_cv=r(rn.std() / rn.mean()) if rn.mean() > 0 else None)
    if svd and is_matrix(None, shape) and t.is_floating_point():
        try:
            s, sampled, note = spectrum(t, max_dim); out.update(spec_metrics(s)); out["svd_sampled"] = sampled
            if note: out["svd_note"] = note
        except Exception as e: out["svd_error"] = str(e)[:80]
    return out


def own_dtype_name(t): return str(t.dtype).replace("torch.", "")


# ---------------------------------------------------------------- inspect
def cmd_inspect(src, A):
    rows = []; byc = {}; byd = {}; total = 0; nbytes = 0
    for k in src.names():
        shape, dt = src.info(k); n = numel(shape); comp, layer, ex = classify(k)
        b = n * {"float32": 4, "bfloat16": 2, "float16": 2, "float64": 8, "int64": 8, "int32": 4, "int16": 2, "int8": 1, "uint8": 1, "bool": 1}.get(dt, 1) if not dt.startswith("float8") else n
        rows.append(dict(name=k, shape=shape, dtype=dt, numel=n, bytes=b, component=comp, layer=layer, expert=ex))
        c = byc.setdefault(comp, dict(params=0, bytes=0, tensors=0)); c["params"] += n; c["bytes"] += b; c["tensors"] += 1
        d = byd.setdefault(dt, dict(params=0, bytes=0, tensors=0)); d["params"] += n if comp != "buffer" else 0; d["bytes"] += b; d["tensors"] += 1
        nbytes += b
        if comp != "buffer": total += n   # buffers (masks, inv_freq) are not parameters
    for c in byc.values(): c["share"] = r(c["params"] / total)
    layers = sorted({x["layer"] for x in rows if x["layer"] is not None})
    names = {x["name"] for x in rows}
    tied = not any(x["component"] == "lm_head" for x in rows)
    res = dict(schema=SCHEMA, cmd="inspect", model=src.name, path=src.path, format=src.kind, total_params=total, total_bytes=nbytes, n_tensors=len(rows),
               n_layers=len(layers), layer_indices=[layers[0], layers[-1]] if layers else None, tied_embeddings=tied, is_moe=any(x["component"] == "routed_expert" for x in rows),
               by_component=byc, by_dtype=byd, tensors=rows, config_hint={k: src.config.get(k) for k in ("architectures", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size") if k in src.config})
    if src.kind == "ckpt.pt": res["ckpt_step"] = src.meta.get("step")
    print(f"{src.name}: {total/1e6:.2f}M params, {nbytes/1e6:.1f} MB, {len(rows)} tensors, {len(layers)} layers, tied={tied}", file=sys.stderr)
    for c, v in sorted(byc.items(), key=lambda kv: -kv[1]["params"]): print(f"  {c:14s} {v['params']/1e6:9.2f}M {100*v['share']:5.1f}%  ({v['tensors']} tensors)", file=sys.stderr)
    print("  dtypes: " + ", ".join(f"{d} {v['params']/1e6:.1f}M" for d, v in byd.items()), file=sys.stderr)
    return res


# ---------------------------------------------------------------- stats: model level
WRITE_RE = re.compile(r"(o_proj|attention\.dense|attn\.o\.|attn\.out|c_proj|down_proj|dense_4h_to_h|mlp\.w2|\.w2\.weight|out_proj)")

def depth_table(per):
    """Norms across depth from per-tensor stats. -> (table, weak_layers)"""
    L = {}
    for k, s in per.items():
        comp, layer, ex = classify(k)
        if layer is None or s.get("fro") is None: continue
        d = L.setdefault(layer, dict(fro_sq=0.0, write_sq=0.0, norm_absmean=[], norm_std=[]))
        if comp == "norm" or (s.get("numel", 2) and s.get("n_channels") is None and "norm" in k):
            d["norm_absmean"].append(s["fro"] / math.sqrt(max(s["numel"], 1)))
        else:
            d["fro_sq"] += s["fro"] ** 2
            if WRITE_RE.search(k): d["write_sq"] += s["fro"] ** 2
    table = {}
    for l, d in sorted(L.items()):
        table[str(l)] = dict(fro=r(math.sqrt(d["fro_sq"])), residual_write_fro=r(math.sqrt(d["write_sq"])), norm_param_rms=r(sum(d["norm_absmean"]) / len(d["norm_absmean"])) if d["norm_absmean"] else None)
    weak = []
    w = [(l, v["residual_write_fro"]) for l, v in ((int(a), b) for a, b in table.items()) if v["residual_write_fro"]]
    if len(w) >= 4:
        med = sorted(x for _, x in w)[len(w) // 2]
        weak = [dict(layer=l, residual_write_fro=x, rel_to_median=r(x / med)) for l, x in w if x < 0.5 * med]
    return table, weak


def head_analysis(src, per):
    """Dead / duplicate attention heads from q,k,v,o weights."""
    h = src.heads(); H, KV, hd = h["n_head"], h["n_kv"], h["head_dim"]
    if not (H and hd): return None
    names = src.names(); layers = sorted({classify(k)[1] for k in names if classify(k)[0] == "attention" and classify(k)[1] is not None})
    out = {}; dups = []; dead = []
    for l in layers:
        L = [k for k in names if classify(k)[1] == l and classify(k)[0] == "attention" and k.endswith("weight")]
        qs = ks = vs = os_ = None
        for k in L:
            low = k.lower()
            if "query_key_value" in low or "qkv" in low:
                w = f32(src.get(k)); d = w.shape[1]
                if w.shape[0] == 3 * H * hd:   # gpt-neox interleaved [H,3,hd,d]
                    w = w.view(H, 3, hd, d); qs, ks, vs = w[:, 0].reshape(H, -1), w[:, 1].reshape(H, -1), w[:, 2].reshape(H, -1)
            elif re.search(r"(q_proj|attn\.q\.|\.q\.weight|\.wq\.)", low) and "norm" not in low: w = f32(src.get(k)); qs = w.reshape(H, -1) if w.shape[0] == H * hd else None
            elif re.search(r"(k_proj|attn\.k\.|\.k\.weight)", low) and "norm" not in low: w = f32(src.get(k)); ks = w.reshape(KV, -1) if w.shape[0] == KV * hd else None
            elif re.search(r"(v_proj|attn\.v\.|\.v\.weight)", low): w = f32(src.get(k)); vs = w.reshape(KV, -1) if w.shape[0] == KV * hd else None
            elif WRITE_RE.search(low) and w_is_o(k): w = f32(src.get(k)); os_ = w.reshape(w.shape[0], H, hd).permute(1, 0, 2).reshape(H, -1) if w.shape[1] == H * hd else None
        rec = {}
        for nm, M in (("q", qs), ("k", ks), ("v", vs)):
            if M is None or M.shape[0] < 2: continue
            nrm = M.norm(dim=1); u = M / nrm.clamp_min(1e-12)[:, None]; C = u @ u.T; C.fill_diagonal_(-1)
            mx = C.max().item(); i, j = divmod(int(C.argmax()), C.shape[1])
            rec[nm + "_max_pair_cos"] = r(mx)
            if mx > 0.9: dups.append(dict(layer=l, tensor=nm, heads=[min(i, j), max(i, j)], cos=r(mx)))
        if os_ is not None:
            nrm = os_.norm(dim=1); med = nrm.median().item()
            rec["o_head_norm_min_rel"] = r(nrm.min() / med) if med > 0 else None
            for hh in (nrm < 0.1 * med).nonzero().flatten().tolist(): dead.append(dict(layer=l, head=hh, o_norm_rel=r(nrm[hh] / med)))
        out[str(l)] = rec
    return dict(n_head=H, n_kv=KV, head_dim=hd, per_layer=out, duplicate_heads=dups, dead_heads=dead)


def w_is_o(k): return bool(re.search(r"(o_proj|attention\.dense|attn\.o\.|attn\.out|attn\.c_proj|self_attn\.out_proj)", k))


def expert_analysis(src, per):
    names = src.names(); res = {}; bias = {}
    comp = {k: classify(k) for k in names}
    # per-expert named tensors: group by (layer, suffix after experts.N.)
    groups = {}
    for k, (c, l, e) in comp.items():
        if c != "routed_expert": continue
        if e is not None: groups.setdefault((l, re.sub(r"experts\.\d+\.", "experts.*.", k)), []).append((e, k))
        elif len(src.info(k)[0]) == 3: groups.setdefault((l, k), []).append((None, k))     # fused [E,...]
    for (l, key), items in sorted(groups.items(), key=lambda kv: (kv[0][0] if kv[0][0] is not None else -1, kv[0][1])):
        if items[0][0] is None: W = f32(src.get(items[0][1])); W = W.reshape(W.shape[0], -1)
        else:
            if len(items) < 2: continue
            W = torch.stack([f32(src.get(k)).flatten() for _, k in sorted(items)])
        E = W.shape[0]
        if E < 2: continue
        nrm = W.norm(dim=1); u = W / nrm.clamp_min(1e-12)[:, None]; C = (u @ u.T); off = C[~torch.eye(E, dtype=torch.bool)]
        mu = W.mean(0, keepdim=True); Wc = W - mu; uc = Wc / Wc.norm(dim=1).clamp_min(1e-12)[:, None]; Cc = uc @ uc.T; offc = Cc[~torch.eye(E, dtype=torch.bool)]
        rel = (W - mu).norm(dim=1) / mu.norm().clamp_min(1e-12)
        iu = torch.triu_indices(E, E, 1); pv = C[iu[0], iu[1]]; top = torch.topk(pv, min(3, pv.numel()))
        res[f"L{l}:{key}"] = dict(layer=l, n_experts=E, cos_mean=r(off.mean()), cos_max=r(off.max()), cos_centered_mean=r(offc.mean()), spread_rel_to_mean=r(rel.mean()),
                                  norm_cv=r(nrm.std() / nrm.mean()), top_pairs=[dict(pair=[int(iu[0][i]), int(iu[1][i])], cos=r(v)) for v, i in zip(top.values, top.indices)])
    for k, (c, l, e) in comp.items():
        if c == "router":
            t = f32(src.get(k))
            if k.endswith("bias") or t.dim() == 1:
                bias[k] = dict(layer=l, mean=r(t.mean()), std=r(t.std()), min=r(t.min()), max=r(t.max()), n=int(t.numel()))
            elif t.dim() == 2 and t.shape[0] >= 2:
                u = t / t.norm(dim=1).clamp_min(1e-12)[:, None]; C = u @ u.T; off = C[~torch.eye(t.shape[0], dtype=torch.bool)]
                bias[k] = dict(layer=l, kind="router_weight", n_experts=int(t.shape[0]), row_cos_mean=r(off.mean()), row_cos_max=r(off.max()), row_norm_cv=r(t.norm(dim=1).std() / t.norm(dim=1).mean()))
    if not res and not bias: return None
    gm = [v["cos_mean"] for v in res.values() if v["cos_mean"] is not None]
    summ = dict(mean_expert_cos=r(sum(gm) / len(gm)) if gm else None,
                upcycled_like=bool(gm and sum(gm) / len(gm) > 0.5))   # experts still close to each other -> likely upcycled / barely drifted
    return dict(groups=res, router=bias, summary=summ)


def embedding_analysis(src, max_dim, nsample=4000):
    names = src.names(); emb = next((k for k in names if classify(k)[0] == "embed_in" and len(src.info(k)[0]) == 2), None)
    if not emb: return None
    E = src.get(emb); V, d = E.shape; g = torch.Generator().manual_seed(SEED)
    Ef = E.to(torch.float32) if E.numel() <= 200_000_000 else E[:: max(1, V // 100000)].to(torch.float32)
    stride = max(1, V // Ef.shape[0]) if Ef.shape[0] != V else 1
    nrm = Ef.norm(dim=1); u = Ef / nrm.clamp_min(1e-12)[:, None]
    idx = torch.randperm(u.shape[0], generator=g)[:nsample]; S = u[idx]; C = S @ S.T; off = C[~torch.eye(S.shape[0], dtype=torch.bool)]
    mu = Ef.mean(0); aniso_mean = mu.norm().item() / nrm.mean().item()
    med = nrm.median().item(); mad = (nrm - med).abs().median().item() * 1.4826
    z = (nrm - med) / max(mad, 1e-12)
    low = torch.topk(nrm, max(1, int(0.005 * u.shape[0])), largest=False).indices
    cen = u[low].mean(0); cen = cen / cen.norm().clamp_min(1e-12)
    sim = u @ cen
    cand = torch.topk(nrm, min(20, nrm.numel()), largest=False).indices if (z < -3).any() else torch.topk(sim, min(20, sim.numel())).indices   # clearly collapsed norms first, else nearest the untrained centroid
    toks = None
    try:
        from tokenizers import Tokenizer
        tp = os.path.join(src.dir, "tokenizer.json")
        if os.path.exists(tp): toks = Tokenizer.from_file(tp)
    except Exception: pass
    cl = []
    for i in cand.tolist():
        tid = i * stride
        rec = dict(id=tid, norm=r(nrm[i]), cos_to_untrained_centroid=r(sim[i]), norm_z=r(z[i]))
        if toks is not None:
            try: rec["token"] = toks.id_to_token(tid)
            except Exception: pass
        cl.append(rec)
    # spectrum of the embedding: anisotropy in the SVD sense
    s, sampled, _ = spectrum(E, max_dim); m = spec_metrics(s)
    out = dict(tensor=emb, vocab=int(V), dim=int(d), sampled_rows=int(Ef.shape[0]) if Ef.shape[0] != V else None, norm_mean=r(nrm.mean()), norm_std=r(nrm.std()), norm_median=r(med),
               mean_pairwise_cos=r(off.mean()), mean_vector_ratio=r(aniso_mean), effective_rank=m.get("effective_rank"), top1_energy=m.get("top1_energy"),
               n_low_norm_z3=int((z < -3).sum()), frac_low_norm_z3=r((z < -3).float().mean()), undertrained_candidates=cl)
    # untied head drift
    head = next((k for k in names if classify(k)[0] == "lm_head" and len(src.info(k)[0]) == 2), None)
    if head is None: out["head"] = dict(tied=True)
    else:
        H = src.get(head); hs = src.info(head)[0]
        if list(H.shape) == [V, d] and Ef.shape[0] == V:
            Hf = H.to(torch.float32); hn = Hf.norm(dim=1); cs = (Hf * Ef).sum(1) / (hn * nrm).clamp_min(1e-12)
            out["head"] = dict(tied=False, tensor=head, shape=hs, row_cos_mean=r(cs.mean()), row_cos_min=r(cs.min()), rel_distance=r((Hf - Ef).norm() / Ef.norm()), norm_ratio=r(hn.mean() / nrm.mean()),
                               identical=bool(torch.equal(H, E)))
        else: out["head"] = dict(tied=False, tensor=head, shape=hs, note="shape differs from embedding")
    return out


def cmd_stats(src, A):
    t0 = time.time(); per = {}; names = src.names()
    for i, k in enumerate(names):
        t = src.get(k); s = tensor_stats(t, A.max_dim, svd=not A.no_svd); comp, layer, ex = classify(k)
        s.update(component=comp, layer=layer, expert=ex, shape=list(t.shape), dtype=own_dtype_name(t)); per[k] = s
        del t
        if A.verbose and i % 25 == 0: print(f"  [{i}/{len(names)}] {k} {time.time()-t0:.0f}s", file=sys.stderr)
    depth, weak = depth_table(per)
    heads = head_analysis(src, per)
    moe = expert_analysis(src, per)
    emb = embedding_analysis(src, A.max_dim)
    # aggregate per component
    comp_agg = {}
    for k, s in per.items():
        if s.get("numeric") is False or s.get("alpha") is None and s.get("kurtosis") is None: continue
        c = comp_agg.setdefault(s["component"], dict(n=0, kurt=[], alpha=[], eff=[], stable=[], outlier=[]))
        c["n"] += 1
        for key, f in (("kurt", "kurtosis"), ("alpha", "alpha"), ("eff", "effective_rank"), ("stable", "stable_rank"), ("outlier", "channel_outlier_ratio")):
            if s.get(f) is not None: c[key].append(s[f])
    med = lambda v: r(sorted(v)[len(v) // 2]) if v else None
    agg = {c: dict(n_tensors=v["n"], median_kurtosis=med(v["kurt"]), median_alpha=med(v["alpha"]), median_effective_rank=med(v["eff"]), median_stable_rank=med(v["stable"]), median_channel_outlier_ratio=med(v["outlier"])) for c, v in sorted(comp_agg.items())}
    dead_neurons = [dict(tensor=k, dead_rows_frac=s["dead_rows_frac"], dead_cols_frac=s["dead_cols_frac"]) for k, s in per.items()
                    if (s.get("dead_rows_frac") or 0) > 0 or (s.get("dead_cols_frac") or 0) > 0]
    res = dict(schema=SCHEMA, cmd="stats", model=src.name, path=src.path, max_dim=A.max_dim, n_tensors=len(per), by_component=agg, tensors=per, depth=depth, weak_layers=weak,
               heads=heads, moe=moe, embedding=emb, dead_neurons=dead_neurons, elapsed_s=r(time.time() - t0, 3))
    # summary
    print(f"{src.name}: stats over {len(per)} tensors in {time.time()-t0:.0f}s (max_dim={A.max_dim})", file=sys.stderr)
    for c, v in agg.items():
        print(f"  {c:14s} n={v['n_tensors']:3d} kurt~{v['median_kurtosis']} alpha~{v['median_alpha']} eff_rank~{v['median_effective_rank']} stable_rank~{v['median_stable_rank']} chan_outlier~{v['median_channel_outlier_ratio']}", file=sys.stderr)
    top_out = sorted(((s["channel_outlier_ratio"], k, s["n_outlier_channels"]) for k, s in per.items() if s.get("channel_outlier_ratio")), reverse=True)[:5]
    print("  worst outlier channels (max/median): " + "; ".join(f"{k} x{v:.0f} ({n}ch)" for v, k, n in top_out), file=sys.stderr)
    al = sorted(((s["alpha"], k) for k, s in per.items() if s.get("alpha")), reverse=True)
    if al: print(f"  alpha range {al[-1][0]:.2f} ({al[-1][1]}) .. {al[0][0]:.2f} ({al[0][1]}); WW rule of thumb: 2-6 well trained, >6 under-trained", file=sys.stderr)
    if weak: print(f"  weak layers (residual-write norm < 0.5x median): {[w['layer'] for w in weak]}", file=sys.stderr)
    if heads: print(f"  heads: {len(heads['duplicate_heads'])} duplicate pairs (cos>0.9), {len(heads['dead_heads'])} dead (o-norm<0.1x median)", file=sys.stderr)
    if moe: print(f"  moe: mean expert cos {moe['summary']['mean_expert_cos']} upcycled_like={moe['summary']['upcycled_like']}; router entries {len(moe['router'])}", file=sys.stderr)
    if emb: print(f"  embedding: mean pairwise cos {emb['mean_pairwise_cos']}, eff_rank {emb['effective_rank']}, {emb['n_low_norm_z3']} low-norm tokens (z<-3), head={emb['head']}", file=sys.stderr)
    if dead_neurons: print(f"  dead rows/cols in {len(dead_neurons)} tensors", file=sys.stderr)
    return res


# ---------------------------------------------------------------- compress
NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
                    0.07958029955625534, 0.16093020141124725, 0.24611230194950562, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])


def _groups(x, g):
    """x [rows, cols] -> [rows*ceil(cols/g), g] zero-padded groups, plus unpad fn."""
    rows, cols = x.shape; pad = (-cols) % g
    if pad: x = torch.nn.functional.pad(x, (0, pad))
    return x.reshape(-1, g), (lambda y: y.reshape(rows, cols + pad)[:, :cols])

def q_int(x, bits, g=None):
    qmax = 2 ** (bits - 1) - 1
    if g is None: sc = x.abs().amax(1, keepdim=True).clamp_min(1e-30) / qmax; return (x / sc).round().clamp(-qmax, qmax) * sc
    G, un = _groups(x, g); sc = G.abs().amax(1, keepdim=True).clamp_min(1e-30) / qmax
    return un((G / sc).round().clamp(-qmax, qmax) * sc)

def q_nf4(x, g=64):
    G, un = _groups(x, g); sc = G.abs().amax(1, keepdim=True).clamp_min(1e-30); y = G / sc
    mids = (NF4[1:] + NF4[:-1]) / 2; q = NF4[torch.bucketize(y, mids)]
    return un(q * sc)

def q_fp8(x, dt=torch.float8_e4m3fn):
    sc = 448.0 / x.abs().max().clamp_min(1e-30) if dt == torch.float8_e4m3fn else 57344.0 / x.abs().max().clamp_min(1e-30)
    return (x * sc).to(dt).to(torch.float32) / sc

QUANT = {"int8": lambda x: q_int(x, 8), "int4": lambda x: q_int(x, 4, 128), "nf4": lambda x: q_nf4(x, 64), "fp8_e4m3": q_fp8}

def quant_errors(t):
    """per-scheme (sum sq err, sum sq signal) over row chunks."""
    acc = {k: 0.0 for k in QUANT}; sig = 0.0
    for _, c in row_chunks(t):
        sig += (c.to(torch.float64) ** 2).sum().item()
        for k, fn in QUANT.items(): acc[k] += ((fn(c) - c).to(torch.float64) ** 2).sum().item()
    out = {}
    for k, e in acc.items():
        rel = math.sqrt(e / sig) if sig > 0 else 0.0
        out[k] = dict(rel_err=r(rel), sqnr_db=r(-20 * math.log10(rel)) if rel > 0 else None)
    return out


def byte_entropy(t):
    """Shannon entropy in bits/value summed over byte planes of the raw storage. -> (bits_per_value, per-plane)"""
    x = t.contiguous().reshape(-1)
    isz = x.element_size(); u = x.view(torch.uint8).reshape(-1, isz); planes = []
    for p in range(isz):
        h = torch.bincount(u[:, p].long(), minlength=256).double(); h = h[h > 0]; pr = h / h.sum()
        planes.append(-(pr * torch.log2(pr)).sum().item())
    return sum(planes), planes, isz


def lowrank_savings(s, shape, eps):
    """smallest rank r with relative Frobenius tail error <= eps. -> (rank, saving fraction vs dense m*n)"""
    m, n = shape[-2], shape[-1]
    e = s.double() ** 2; tot = e.sum()
    if tot <= 0: return None, None
    tail = (tot - e.cumsum(0)).clamp_min(0) / tot
    ok = (tail.sqrt() <= eps).nonzero()
    rk = int(ok[0]) + 1 if ok.numel() else int(s.numel())
    full = min(m, n)
    # scale rank if the spectrum was sampled (sv count capped at max_dim): rank is a lower bound there
    return rk, 1.0 - rk * (m + n) / (m * n)


def cmd_compress(src, A):
    t0 = time.time(); per = {}; names = src.names(); stat_like = {}
    for i, k in enumerate(names):
        t = src.get(k); shape = list(t.shape); n = t.numel(); rec = dict(shape=shape, dtype=own_dtype_name(t), numel=n)
        if t.is_floating_point() and n >= 1024:
            rec["quant"] = quant_errors(t)
            if is_matrix(k, shape):
                try:
                    s, sampled, note = spectrum(t, A.max_dim)
                    rk, sv = lowrank_savings(s, shape, A.target_err)
                    rec["lowrank"] = dict(target_rel_err=A.target_err, rank=rk, saving=r(sv), worthwhile=bool(sv is not None and sv > 0.05), sampled=sampled, note=note,
                                          rank_frac=r(rk / min(shape[-2:])) if rk else None)
                except Exception as e: rec["lowrank"] = dict(error=str(e)[:80])
        if n >= 1024 and t.dtype != torch.bool:
            bits, planes, isz = byte_entropy(t)
            rec["entropy"] = dict(bits_per_value=r(bits), storage_bits=isz * 8, lossless_ratio=r(bits / (isz * 8)), byte_planes=[r(p, 4) for p in planes])
        per[k] = rec; del t
        if A.verbose and i % 25 == 0: print(f"  [{i}/{len(names)}] {k} {time.time()-t0:.0f}s", file=sys.stderr)
    # totals
    comp = {}
    tot_params = 0; wq = {q: 0.0 for q in QUANT}
    for k, rec in per.items():
        c = classify(k)[0]; tot_params += rec["numel"]
        if "quant" not in rec: continue
        a = comp.setdefault(c, dict(params=0, **{q: 0.0 for q in QUANT}, lowrank_saved=0.0, lowrank_n=0, entropy_bits=0.0, storage_bits=0.0))
        a["params"] += rec["numel"]
        for q in QUANT: a[q] += (rec["quant"][q]["rel_err"] or 0) * rec["numel"]
        lr = rec.get("lowrank") or {}
        if lr.get("saving") is not None and lr["worthwhile"]: a["lowrank_saved"] += lr["saving"] * rec["numel"]; a["lowrank_n"] += 1
        if "entropy" in rec: a["entropy_bits"] += rec["entropy"]["bits_per_value"] * rec["numel"]; a["storage_bits"] += rec["entropy"]["storage_bits"] * rec["numel"]
    by_comp = {}
    for c, a in comp.items():
        p = a["params"]
        by_comp[c] = dict(params=p, mean_rel_err={q: r(a[q] / p) for q in QUANT}, lowrank_saving_frac=r(a["lowrank_saved"] / p), lowrank_tensors=a["lowrank_n"],
                          entropy_bits_per_value=r(a["entropy_bits"] / p), lossless_ratio=r(a["entropy_bits"] / a["storage_bits"]) if a["storage_bits"] else None)
    sens = sorted(((rec["quant"]["int4"]["rel_err"], k) for k, rec in per.items() if "quant" in rec and rec["quant"]["int4"]["rel_err"] is not None), reverse=True)[:10]
    # removal candidates (data-free proxies)
    per_stats = {}
    for k in names:
        comp_k, layer, ex = classify(k)
        if layer is not None and per[k].get("numel"):
            pass
    cands = removal_candidates(src, A)
    res = dict(schema=SCHEMA, cmd="compress", model=src.name, path=src.path, max_dim=A.max_dim, target_rel_err=A.target_err, n_tensors=len(per), total_params=tot_params,
               by_component=by_comp, most_quant_sensitive_int4=[dict(tensor=k, rel_err=v) for v, k in sens], tensors=per, removal_candidates=cands, elapsed_s=r(time.time() - t0, 3))
    print(f"{src.name}: compress over {len(per)} tensors in {time.time()-t0:.0f}s, low-rank target rel err {A.target_err}", file=sys.stderr)
    for c, v in by_comp.items():
        e = v["mean_rel_err"]
        print(f"  {c:14s} {v['params']/1e6:8.1f}M rel_err int8 {e['int8']} fp8 {e['fp8_e4m3']} nf4 {e['nf4']} int4 {e['int4']} | lowrank saves {v['lowrank_saving_frac']} | entropy {v['entropy_bits_per_value']} bits/val (x{v['lossless_ratio']})", file=sys.stderr)
    print("  int4-sensitive: " + ", ".join(f"{k}({v})" for v, k in sens[:4]), file=sys.stderr)
    print(f"  removal candidates: {len(cands['layers'])} layers, {len(cands['heads'])} heads, {len(cands['experts'])} expert pairs", file=sys.stderr)
    return res


def removal_candidates(src, A):
    """Data-free redundancy proxies: weak residual writes, adjacent-layer weight cosine, dead/duplicate heads, near-duplicate experts."""
    names = src.names(); by_layer = {}
    for k in names:
        c, l, e = classify(k)
        if l is None or c in ("norm",): continue
        by_layer.setdefault(l, {})[k] = None
    layers = sorted(by_layer); cand = []
    # residual-write norm per layer (reuse chunked frobenius)
    wr = {}
    for l in layers:
        sq = 0.0
        for k in by_layer[l]:
            if WRITE_RE.search(k) and len(src.info(k)[0]) >= 2:
                for _, c in row_chunks(src.get(k)): sq += (c.to(torch.float64) ** 2).sum().item()
        wr[l] = math.sqrt(sq)
    vals = sorted(v for v in wr.values() if v > 0); med = vals[len(vals) // 2] if vals else None
    # adjacent layer cosine on a signature tensor
    sig = {}
    for l in layers:
        ks = [k for k in by_layer[l] if WRITE_RE.search(k) and len(src.info(k)[0]) == 2]
        sig[l] = sorted(ks)[0] if ks else None
    cos = {}
    for a, b in zip(layers, layers[1:]):
        ka, kb = sig.get(a), sig.get(b)
        if ka and kb and src.info(ka)[0] == src.info(kb)[0]: cos[a] = _cos_sample(src.get(ka), src.get(kb))
    for l in layers:
        score = 0.0; why = []
        if med and wr[l] > 0 and wr[l] < 0.5 * med: score += 1 - wr[l] / med; why.append(f"residual-write norm {wr[l]/med:.2f}x median")
        c = cos.get(l)
        if c is not None and abs(c) > 0.5: score += abs(c); why.append(f"cos with layer {l+1} signature {c:.2f}")
        if score > 0: cand.append(dict(layer=l, score=r(score), reasons=why))
    cand.sort(key=lambda d: -d["score"])
    st_heads = head_analysis(src, {}) or {}
    ex = expert_analysis(src, {}) or {}
    pairs = []
    for key, g in (ex.get("groups") or {}).items():
        for p in g["top_pairs"]:
            if p["cos"] is not None and p["cos"] > 0.9: pairs.append(dict(group=key, pair=p["pair"], cos=p["cos"]))
    return dict(layers=cand[:10], heads=st_heads.get("dead_heads", []) + st_heads.get("duplicate_heads", []), experts=pairs,
                residual_write_fro={str(l): r(wr[l]) for l in layers}, adjacent_signature_cos={str(l): r(v) for l, v in cos.items()})


def _cos_sample(a, b, n=1_000_000):
    a = a.reshape(-1); b = b.reshape(-1)
    if a.numel() > n: idx = torch.linspace(0, a.numel() - 1, n).long(); a = a.index_select(0, idx); b = b.index_select(0, idx)
    a = a.to(torch.float64); b = b.to(torch.float64)
    return ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30)).item()


# ---------------------------------------------------------------- lineage
def norm_name(k):
    return re.sub(r"^(model|module|transformer)\.", "", k)


def pair_stats(ta, tb):
    """chunked dot/norms over overlapping region. -> dict"""
    m = [min(x, y) for x, y in zip(ta.shape, tb.shape)]
    sl = tuple(slice(0, d) for d in m); a = ta[sl]; b = tb[sl]
    dot = na = nb = nd = 0.0; ident = True
    for (i, ca), (_, cb) in zip(row_chunks(a), row_chunks(b)):
        ca = ca.to(torch.float64); cb = cb.to(torch.float64)
        dot += (ca * cb).sum().item(); na += (ca * ca).sum().item(); nb += (cb * cb).sum().item(); d = ca - cb; nd += (d * d).sum().item()
    cs = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else None
    return dict(cos=r(cs, 8) if cs is not None else None, rel_dist=r(math.sqrt(nd / na)) if na > 0 else None, norm_a=r(math.sqrt(na)), norm_b=r(math.sqrt(nb)),
                norm_ratio=r(math.sqrt(nb / na)) if na > 0 else None, identical=nd == 0.0)


def delta_lowrank(ta, tb, max_dim):
    if ta.dim() != 2 or min(ta.shape) < 16: return None
    d = (tb.to(torch.float32) if tb.numel() <= 20_000_000 else None)
    if d is None:   # sample rows consistently on both
        m = ta.shape[0]; idx = torch.linspace(0, m - 1, max_dim).long(); d = tb.index_select(0, idx).float() - ta.index_select(0, idx).float(); sc = math.sqrt(m / max_dim)
    else: d = d - ta.to(torch.float32); sc = 1.0
    m, n = d.shape
    if n > max_dim: d = d.index_select(1, torch.linspace(0, n - 1, max_dim).long()); sc *= math.sqrt(n / max_dim)
    if m > max_dim and sc == 1.0: d = d.index_select(0, torch.linspace(0, m - 1, max_dim).long()); sc *= math.sqrt(m / max_dim)
    s = torch.linalg.svdvals(d.double()) * sc
    e = s ** 2; tot = e.sum()
    if tot <= 0: return None
    cum = e.cumsum(0) / tot
    r95 = int((cum < 0.95).sum()) + 1; r99 = int((cum < 0.99).sum()) + 1
    mm = spec_metrics(s)
    return dict(rank95=r95, rank99=r99, effective_rank=mm.get("effective_rank"), stable_rank=mm.get("stable_rank"), rank95_frac=r(r95 / min(ta.shape)), full_rank=int(min(ta.shape)),
                lora_like=bool(r95 <= max(1, 0.05 * min(ta.shape)) and r95 <= 128))


def layer_ids(names):
    return sorted({classify(k)[1] for k in names if classify(k)[1] is not None})


def layer_map(SA, SB, na, nb, max_layers=64):
    """For each layer of B find the most similar A layer on a signature tensor. -> dict or None"""
    la, lb = layer_ids(SA.names()), layer_ids(SB.names())
    if not la or not lb or len(la) > max_layers or len(lb) > max_layers: return None
    def suffix_of(k): return re.sub(r"^.*?(?:layers|blocks|h)\.\d+\.", "", k)
    sa = {l: {suffix_of(k): k for k in SA.names() if classify(k)[1] == l} for l in la}
    sb = {l: {suffix_of(k): k for k in SB.names() if classify(k)[1] == l} for l in lb}
    common = [s for s in sa[la[0]] if s in sb[lb[0]] and len(SA.info(sa[la[0]][s])[0]) == 2 and SA.info(sa[la[0]][s])[0] == SB.info(sb[lb[0]][s])[0]]
    if not common: return None
    pri = [s for s in common if WRITE_RE.search(s)]; suf = (pri or common)[0]
    A_ = {l: SA.get(sa[l][suf]) for l in la if suf in sa[l]}; B_ = {l: SB.get(sb[l][suf]) for l in lb if suf in sb[l]}
    n = 500_000
    def vec(t):
        t = t.reshape(-1); idx = torch.linspace(0, t.numel() - 1, min(n, t.numel())).long(); return t.index_select(0, idx).to(torch.float32)
    VA = {l: vec(t) for l, t in A_.items()}; VB = {l: vec(t) for l, t in B_.items()}
    mapping = {}; mat = {}
    for l, vb in VB.items():
        best = None
        for m_, va in VA.items():
            c = (va @ vb / (va.norm() * vb.norm()).clamp_min(1e-30)).item()
            if best is None or c > best[1]: best = (m_, c)
        mapping[l] = best
    return dict(signature=suf, map={str(l): dict(a_layer=v[0], cos=r(v[1])) for l, v in mapping.items()}, raw=mapping)


def cmd_lineage(SA, SB, A):
    t0 = time.time()
    A_names = {norm_name(k): k for k in SA.names()}; B_names = {norm_name(k): k for k in SB.names()}
    common = sorted(set(A_names) & set(B_names))
    tens = {}; mism = []; dot = na = nb = 0.0; dist_sq = 0.0; cos_list = []; lora = []
    st = _static(); obs = st.DeltaObserver(st.hidden_dim(SB), A.max_dim)
    for i, nk in enumerate(common):
        ka, kb = A_names[nk], B_names[nk]; sa, sb = SA.info(ka)[0], SB.info(kb)[0]
        ta, tb = SA.get(ka), SB.get(kb)
        if not (ta.is_floating_point() and tb.is_floating_point()): continue
        comp, layer, ex = classify(nk)
        ps = pair_stats(ta, tb); rec = dict(component=comp, layer=layer, expert=ex, shape_a=sa, shape_b=sb, **ps)
        if sa != sb:
            rec["overlap_only"] = True; mism.append(dict(tensor=nk, shape_a=sa, shape_b=sb))
        else:
            obs.observe(nk, comp, layer, ta, tb, ps)
            if ps["cos"] is not None and not ps["identical"] and ta.dim() == 2 and ta.numel() >= 1024:
                try:
                    lr = delta_lowrank(ta, tb, A.max_dim)
                    if lr: rec["delta_lowrank"] = lr
                    if lr and lr["lora_like"]: lora.append(nk)
                except Exception as e: rec["delta_error"] = str(e)[:80]
            n_ = ta.numel(); na += (ps["norm_a"] ** 2); nb += (ps["norm_b"] ** 2)
            dot += (ps["cos"] or 0) * ps["norm_a"] * ps["norm_b"]; dist_sq += (ps["rel_dist"] or 0) ** 2 * ps["norm_a"] ** 2
            if ta.dim() >= 2 and ps["cos"] is not None: cos_list.append((ps["cos"], nk, ps["rel_dist"], ps["identical"]))
        tens[nk] = rec; del ta, tb
        if A.verbose and i % 25 == 0: print(f"  [{i}/{len(common)}] {nk} {time.time()-t0:.0f}s", file=sys.stderr)
    only_a = sorted(set(A_names) - set(B_names)); only_b = sorted(set(B_names) - set(A_names))
    cs = sorted(c for c, *_ in cos_list)
    med = cs[len(cs) // 2] if cs else None
    glob_cos = dot / math.sqrt(na * nb) if na > 0 and nb > 0 else None
    glob_rel = math.sqrt(dist_sq / na) if na > 0 else None
    n_ident = sum(1 for c in cos_list if c[3]); frac_ident = n_ident / len(cos_list) if cos_list else None
    rels = [c[2] for c in cos_list if c[2] is not None and not c[3] and c[2] > 0]
    cv = (torch.tensor(rels).std() / torch.tensor(rels).mean()).item() if len(rels) > 3 else None
    per_layer = {}
    for k, v in tens.items():
        if v["layer"] is not None and v["cos"] is not None and not v.get("overlap_only") and v["component"] != "norm":
            per_layer.setdefault(v["layer"], []).append(v["rel_dist"] or 0)
    layer_dist = {str(l): r(sum(x) / len(x)) for l, x in sorted(per_layer.items())}
    hints = []; verdict = None
    if med is None: verdict = "no comparable tensors (no shared names)"
    elif frac_ident and frac_ident > 0.999: verdict = "identical weights"
    elif med > 0.98: verdict = "same lineage: light modification of the same weights (fine-tune / merge / continued training)"
    elif med > 0.7: verdict = "same lineage: heavily modified (long continued training or strong fine-tune)"
    elif med > 0.2: verdict = "weakly related (partial reuse, e.g. shared init or heavy retraining)"
    else: verdict = "unrelated in weight space (cosines near random-init level)"
    if frac_ident is not None and 0.05 < frac_ident < 0.95: hints.append(f"{frac_ident:.0%} of weight tensors are bit-identical, rest changed: partial fine-tune / layer-wise merge / frozen parts")
    elif frac_ident and frac_ident >= 0.95 and frac_ident < 0.999: hints.append("nearly all tensors identical: small targeted edit")
    if lora: hints.append(f"low-rank delta (rank95 <= 5% of dim, <=128) in {len(lora)} tensors: LoRA-merged fine-tune likely")
    if cv is not None and cv < 0.25 and med and med > 0.3 and (glob_rel or 0) > 0: hints.append(f"relative delta nearly uniform across tensors (CV {cv:.2f}): consistent with weight averaging / task-arithmetic scaling, but also with plain uniform full fine-tuning")
    if mism: hints.append(f"{len(mism)} tensors have different shapes (compared on overlap): resized vocab/dims or pruning")
    if only_b and not only_a and not mism: hints.append("B has extra tensors absent in A (added heads/adapters?)")
    if only_a and not only_b: hints.append("A has tensors absent in B (removed layers/heads/components)")
    la, lb = layer_ids(A_names), layer_ids(B_names)
    lmap = None
    if la and lb and (len(la) != len(lb) or (med is not None and med < 0.9)):
        try: lmap = layer_map(SA, SB, A_names, B_names)
        except Exception as e: lmap = dict(error=str(e)[:100])
    lm_out = None
    if lmap and "raw" in lmap:
        raw = lmap["raw"]; used = [v[0] for _, v in sorted(raw.items())]; strong = [v for v in raw.values() if v[1] > 0.5]
        lm_out = dict(signature=lmap["signature"], map=lmap["map"])
        if len(strong) == len(raw):
            if len(set(used)) < len(used): hints.append(f"layer map reuses A layers {sorted({u for u in used if used.count(u) > 1})}: frankenmerge / depth upscaling")
            if len(set(used)) == len(used) and len(used) < len(la): hints.append(f"B layers match a subset of A layers (A layers {sorted(set(la) - set(used))} dropped): layer pruning / distillation lineage")
            if used != sorted(used): hints.append("layer order permuted relative to A")
        elif strong: hints.append(f"{len(strong)}/{len(raw)} B layers match an A layer (cos>0.5)")
    # upcycling
    up = upcycle(SA, SB, A) or upcycle(SB, SA, A, swapped=True)
    if up: hints.append(f"upcycling: routed experts initialised from a dense MLP (mean cos {up['mean_cos']}, mean rel drift {up['mean_rel_dist']})" + (" [A is MoE, B dense: reversed]" if up.get("swapped") else ""))
    hA = SA.heads(); hB = SB.heads()
    if hA.get("n_head") and hB.get("n_head") and hA["n_head"] != hB["n_head"]: hints.append(f"head count differs ({hA['n_head']} vs {hB['n_head']}): head pruning / architecture change")
    dclass = obs.finish(tens, med, frac_ident)
    inv = None
    if not getattr(A, "no_invariants", False):
        try: inv = st.invariant_fingerprint(SA, SB, A_names, B_names, common, A.max_dim, getattr(A, "invariant_max_matrices", 96), getattr(A, "shared_vocab", None), med)
        except Exception as e: inv = dict(error=f"{type(e).__name__}: {str(e)[:120]}")
    if inv and inv.get("hidden_lineage"): hints.append("hidden lineage: weight cosines say unrelated, but permutation/rotation-invariant fingerprints match (obfuscated copy?)")
    res = dict(schema=SCHEMA, cmd="lineage", model_a=SA.name, model_b=SB.name, path_a=SA.path, path_b=SB.path,
               summary=dict(verdict=verdict, global_cos=r(glob_cos, 8) if glob_cos is not None else None, global_rel_dist=r(glob_rel), median_tensor_cos=r(med, 8) if med is not None else None,
                            frac_identical=r(frac_ident), n_common=len(common), n_only_a=len(only_a), n_only_b=len(only_b), n_shape_mismatch=len(mism), rel_dist_cv=r(cv), n_lora_like=len(lora), hints=hints),
               per_layer_rel_dist=layer_dist, delta_class=dclass, invariant_fingerprint=inv, layer_map=lm_out, upcycle=up, only_a=only_a[:200], only_b=only_b[:200], shape_mismatch=mism, tensors=tens, elapsed_s=r(time.time() - t0, 3))
    print(f"lineage {SA.name}  vs  {SB.name}  ({time.time()-t0:.0f}s)", file=sys.stderr)
    print(f"  verdict: {verdict}", file=sys.stderr)
    print(f"  tensors: {len(common)} common, {len(only_a)} only A, {len(only_b)} only B, {len(mism)} shape mismatch; median cos {res['summary']['median_tensor_cos']}, global cos {res['summary']['global_cos']}, global rel dist {res['summary']['global_rel_dist']}, identical {res['summary']['frac_identical']}", file=sys.stderr)
    for h in hints: print(f"  hint: {h}", file=sys.stderr)
    print(f"  delta_kind: {dclass['delta_kind']} ({dclass['frozen']['recipe_guess']}); invariants: {inv}", file=sys.stderr)
    if cos_list:
        print("  most similar: " + ", ".join(f"{k}({c:.3f})" for c, k, *_ in sorted(cos_list, reverse=True)[:3]) + " | least similar: " + ", ".join(f"{k}({c:.3f})" for c, k, *_ in sorted(cos_list)[:3]), file=sys.stderr)
    return res


DENSE_SUF = {"gate_proj": "gate_proj", "up_proj": "up_proj", "down_proj": "down_proj", "w1": "w1", "w2": "w2", "w3": "w3"}

def upcycle(SD, SM, A, swapped=False):
    """Compare MoE (SM) experts with the dense MLP (SD) of the same layer. -> dict or None"""
    dn = {norm_name(k): k for k in SD.names()}; recs = []
    for k in SM.names():
        comp, layer, e = classify(k)
        if comp != "routed_expert": continue
        shape = SM.info(k)[0]; nk = norm_name(k)
        if e is not None: cand = [re.sub(rf"\.experts\.{e}\.", ".", nk)]
        elif len(shape) == 3: cand = [nk + ".weight", nk]
        else: continue
        dk = next((dn[c] for c in cand if c in dn), None)
        if dk is None: continue
        D = f32(SD.get(dk))
        if e is not None: slices = [(e, f32(SM.get(k)))]
        else: T = SM.get(k); slices = [(i, f32(T[i])) for i in range(T.shape[0])]
        for i, S in slices:
            if S.shape != D.shape and S.T.shape == D.shape: S = S.T
            if S.shape != D.shape: continue
            c = (S * D).sum() / (S.norm() * D.norm()).clamp_min(1e-30)
            recs.append((layer, i, c.item(), ((S - D).norm() / D.norm().clamp_min(1e-30)).item()))
    if not recs: return None
    mc = sum(x[2] for x in recs) / len(recs); md = sum(x[3] for x in recs) / len(recs)
    if mc < 0.3: return None
    byl = {}
    for l, i, c, d in recs: byl.setdefault(str(l), []).append(c)
    return dict(n_expert_tensors=len(recs), mean_cos=r(mc), mean_rel_dist=r(md), per_layer_mean_cos={l: r(sum(v) / len(v)) for l, v in sorted(byl.items(), key=lambda kv: int(kv[0]))}, swapped=swapped)


# ---------------------------------------------------------------- items 75-87 live in ckpt_static.py
def _static():
    import types
    d = os.path.dirname(os.path.abspath(__file__))
    if d not in sys.path: sys.path.insert(0, d)
    import ckpt_static
    ckpt_static.bind(sys.modules.get(__name__) or types.SimpleNamespace(**globals()))
    return ckpt_static


# ---------------------------------------------------------------- main
def write_out(res, out, name, cmd):
    s = json.dumps(res, sort_keys=True, indent=1, allow_nan=False)
    if not out: print(s); return
    p = os.path.expanduser(out)
    if os.path.isdir(p) or out.endswith("/"):
        os.makedirs(p, exist_ok=True); p = os.path.join(p, re.sub(r"[^A-Za-z0-9._-]+", "_", name) + f".{cmd}.json")
    else: os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    open(p, "w").write(s); print(f"wrote {p}", file=sys.stderr)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("inspect", "stats", "compress", "static"): sub.add_parser(c).add_argument("path")
    lp = sub.add_parser("lineage"); lp.add_argument("a"); lp.add_argument("b")
    lp.add_argument("--shared-vocab", type=int, default=None, help="use the first N token ids when vocab sizes differ (vocab-Gram fingerprint)")
    lp.add_argument("--invariant-max-matrices", type=int, default=96, help="cap on matrices in the invariant spectrum comparison")
    lp.add_argument("--no-invariants", action="store_true", help="skip the permutation/rotation-invariant fingerprint")
    sp = sub.choices["static"]; sp.add_argument("--tokenizer", help="tokenizer.json (default: next to the weights)"); sp.add_argument("--all-layers", action="store_true")
    sp.add_argument("--rope-layout", choices=["auto", "interleaved", "half"], default="auto"); sp.add_argument("--sections", help="comma list of sections to run")
    for c, p in sub.choices.items():
        p.add_argument("--out", help="output file, or dir / path ending in / for <model>.<cmd>.json")
        p.add_argument("--max-dim", type=int, default=1024, help="SVD sampling cap per side (default 1024)")
        p.add_argument("--verbose", "-v", action="store_true")
        if c in ("stats", "compress"): p.add_argument("--no-svd", action="store_true", help="skip spectra (stats)")
        if c == "compress": p.add_argument("--target-err", type=float, default=0.1, help="relative Frobenius error for low-rank savings (default 0.1)")
    A = ap.parse_args(argv)
    torch.manual_seed(SEED); torch.set_num_threads(min(4, torch.get_num_threads()))
    if A.cmd == "lineage":
        SA, SB = Source(A.a), Source(A.b); res = cmd_lineage(SA, SB, A); name = f"{SA.name}__vs__{SB.name}".replace("/", "_")
    else:
        S = Source(A.path); res = dict(inspect=cmd_inspect, stats=cmd_stats, compress=cmd_compress, static=lambda S, A: _static().cmd_static(S, A))[A.cmd](S, A); name = S.name.replace("/", "_")
    write_out(res, A.out, name, A.cmd)


if __name__ == "__main__":
    main()
