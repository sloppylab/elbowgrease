"""ckpt_static.py: weight-level analyses of zoo issue #1 section D, items 75-87. Imported lazily by ckpt.py.

  DeltaObserver / invariant_fingerprint  -> `ckpt.py lineage A B` sections `delta_class` (75-78) and `invariant_fingerprint` (87)
  cmd_static                              -> `ckpt.py static SRC` (79-86)
All analyses stream tensor by tensor and cap SVDs with sampling. Helpers (classify, Source, sample_matrix ...) come from the
ckpt module, bound with bind() by ckpt.py (avoids a circular import).
"""
import json, math, os, re, sys, time, unicodedata
import torch

ck = None


def bind(mod):
    global ck
    ck = mod


def r(x, n=6): return ck.r(x, n)


def pearson(a, b):
    a = a.double().flatten(); b = b.double().flatten(); a = a - a.mean(); b = b - b.mean()
    den = (a.norm() * b.norm()).item()
    return (a @ b).item() / den if den > 1e-300 else None


def ranks(x):
    idx = x.argsort(); out = torch.empty(len(x), dtype=torch.float64); out[idx] = torch.arange(len(x), dtype=torch.float64); return out


def spearman(a, b): return pearson(ranks(a.double()), ranks(b.double()))


# ---------------------------------------------------------------- shared helpers
MLP_COMPS = ("dense_mlp", "shared_expert", "routed_expert")


def hidden_dim(src):
    for k in src.names():
        if ck.classify(k)[0] == "embed_in" and len(src.info(k)[0]) == 2: return src.info(k)[0][1]
    c = src.config
    return c.get("hidden_size") or c.get("n_embd") or c.get("d_model")


def residual_axis(name, shape, d):
    """Axis of a 2-D write matrix that lies in the residual stream: 0 for nn.Linear (out, in), 1 for GPT-2 Conv1D (in, out) and
    embeddings [V, d]. Square matrices are decided by name (`.c_proj.` = Conv1D). None if no axis has size d."""
    if len(shape) != 2 or not d: return None
    a0, a1 = shape[0] == d, shape[1] == d
    if a0 and a1: return 1 if re.search(r"\.c_proj\.", name) else 0
    return 0 if a0 else (1 if a1 else None)


def is_write(name, shape):
    comp = ck.classify(name)[0]
    if len(shape) != 2: return False
    if comp == "embed_in": return True
    return comp in ("attention",) + MLP_COMPS and bool(ck.WRITE_RE.search(name)) and name.endswith("weight")


def find_embed(src):
    return next((k for k in src.names() if ck.classify(k)[0] == "embed_in" and len(src.info(k)[0]) == 2), None)


def find_head(src):
    return next((k for k in src.names() if ck.classify(k)[0] == "lm_head" and len(src.info(k)[0]) == 2), None)


def final_gain(src, d):
    for k in src.names():
        comp, layer, _ = ck.classify(k)
        if layer is None and comp == "norm" and len(src.info(k)[0]) == 1 and src.info(k)[0][0] == d and re.search(r"(^|\.)(norm|ln_f|final_layernorm|final_norm|norm_f)\.weight$", k):
            return k, src.get(k).float()
    return None, None


# ---------------------------------------------------------------- tokenizer (plain JSON, no `tokenizers` dependency)
def _byte_map():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_SCRIPTS = {"LATIN": "Latin", "CYRILLIC": "Cyrillic", "CJK": "CJK", "ARABIC": "Arabic", "DEVANAGARI": "Devanagari", "GREEK": "Greek", "HEBREW": "Hebrew",
            "THAI": "Thai", "HANGUL": "Hangul", "HIRAGANA": "Kana", "KATAKANA": "Kana"}
SCRIPT_NAMES = ["Latin", "Cyrillic", "CJK", "Arabic", "Devanagari", "Greek", "Hebrew", "Thai", "Hangul", "Kana", "digits", "punctuation", "other"]


def script_of(text):
    t = text.strip()
    if not t or "�" in t or t.startswith("<|"): return "other"
    cnt = {}
    for ch in t:
        if ch.isalpha():
            s = _SCRIPTS.get(unicodedata.name(ch, "").split(" ")[0], "other"); cnt[s] = cnt.get(s, 0) + 1
    if cnt: return max(cnt, key=cnt.get)
    if any(ch.isdigit() for ch in t): return "digits"
    if any(unicodedata.category(ch)[0] in "PS" for ch in t): return "punctuation"
    return "other"


CODE_RE = re.compile(r"[{}()\[\];=<>_*&|\\/#]|->|::")


def label_of(text):
    """script class, or "code" for code-like tokens (used by the neuron / expert labelling)."""
    s = script_of(text)
    return "code" if s in ("punctuation", "Latin", "other") and CODE_RE.search(text) else s


class Tok:
    """tokenizer.json read as JSON: id -> decoded text, token -> id, a frequency proxy (BPE merge rank / unigram score)."""

    def __init__(self, path):
        j = json.load(open(path)); m = j.get("model") or {}; self.path = path; self.type = m.get("type")
        dec = json.dumps(j.get("decoder")) + json.dumps(j.get("pre_tokenizer"))
        self.byte_level = "ByteLevel" in dec; self.vocab = {}; self.proxy = {}; self.proxy_kind = None
        if self.type == "Unigram":
            for i, (t, sc) in enumerate(m.get("vocab", [])): self.vocab[t] = i; self.proxy[i] = float(sc)
            self.proxy_kind = "unigram_score"
        else:
            self.vocab = dict(m.get("vocab", {}))
            if self.type == "BPE":
                rank = {}
                for i, mg in enumerate(m.get("merges", [])):
                    a, b = mg.split(" ", 1) if isinstance(mg, str) else mg
                    rank.setdefault(a + b, i)
                for t, i in self.vocab.items():
                    if t in rank: self.proxy[i] = -float(rank[t])
                self.proxy_kind = "bpe_merge_rank"
        for a in j.get("added_tokens", []) or []: self.vocab.setdefault(a["content"], a["id"])
        self.size = (max(self.vocab.values()) + 1) if self.vocab else 0
        self.tokens = [""] * self.size
        for t, i in self.vocab.items(): self.tokens[i] = t
        self._inv = _byte_map() if self.byte_level else None; self._text = {}; self._cls = {}

    def text(self, i):
        if i in self._text: return self._text[i]
        t = self.tokens[i] if 0 <= i < self.size else ""
        if self._inv is not None and all(c in self._inv for c in t): t = bytes(self._inv[c] for c in t).decode("utf-8", errors="replace")
        t = t.replace("▁", " "); self._text[i] = t; return t

    def cls(self, i):
        if i not in self._cls: self._cls[i] = label_of(self.text(i))
        return self._cls[i]

    def script(self, i): return script_of(self.text(i))


def load_tok(path):
    if not path or not os.path.exists(path): return None
    try: return Tok(path)
    except Exception: return None


# ================================================================ lineage: delta classification (75-78)
def distinct_rows(x):
    """x [S, n] -> distinct value count per row"""
    s = x.sort(dim=1).values
    return (s[:, 1:] != s[:, :-1]).sum(1) + 1


def requant_probe(ta, tb, nslice=24, size=4096):
    a = ta.reshape(-1); b = tb.reshape(-1); n = a.numel(); size = min(size, n)
    starts = torch.linspace(0, n - size, max(1, min(nslice, n // size))).long().unique()
    A = torch.stack([a[s:s + size] for s in starts.tolist()]).float(); B = torch.stack([b[s:s + size] for s in starts.tolist()]).float()
    d4 = distinct_rows(B).double(); g = size // 64 * 64
    dg = distinct_rows(B[:, :g].reshape(-1, 64)).double()
    D = (B - A).double(); c = D - D.mean(1, keepdim=True); v = (c ** 2).mean(1)
    ok = v > 0
    kurt = ((c ** 4).mean(1)[ok] / v[ok] ** 2 - 3) if ok.any() else torch.tensor([float("nan")], dtype=torch.float64)
    Ac = A.double() - A.double().mean(1, keepdim=True)
    cor = ((Ac * c).sum(1) / (Ac.norm(dim=1) * c.norm(dim=1)).clamp_min(1e-300))[ok] if ok.any() else torch.tensor([1.0], dtype=torch.float64)
    return dict(levels_4096=d4.median().item(), levels_group64_p95=torch.quantile(dg, 0.95).item(), delta_kurtosis=kurt.nanmedian().item(), delta_parent_corr=cor.abs().median().item())


def delta_svd(ta, tb, axis, max_dim, want_u):
    """Singular values (rescaled for sampling) of D = tb - ta and, for write matrices, the top left singular vector with the residual axis first."""
    if axis == 1: ta, tb = ta.T, tb.T
    m, n = ta.shape; ridx = cidx = None
    if not want_u and m > max_dim: ridx = torch.linspace(0, m - 1, max_dim).long()
    if n > max_dim: cidx = torch.linspace(0, n - 1, max_dim).long()

    def sub(t):
        if ridx is not None: t = t.index_select(0, ridx)
        if cidx is not None: t = t.index_select(1, cidx)
        return t.to(torch.float32)
    d = sub(tb) - sub(ta); sc = math.sqrt(m * n / (d.shape[0] * d.shape[1]))
    if want_u:
        U, S, _ = torch.linalg.svd(d.double() if d.numel() < 2_000_000 else d, full_matrices=False); return S.double() * sc, U[:, 0].float()
    return torch.linalg.svdvals(d.double() if d.numel() < 2_000_000 else d).double() * sc, None


def _ranges(xs):
    xs = sorted(set(xs)); out = []
    for x in xs:
        if out and x == out[-1][1] + 1: out[-1][1] = x
        else: out.append([x, x])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


class DeltaObserver:
    """Fed with (name, parent tensor, child tensor) pairs of equal shape while `lineage` streams; finish() builds the `delta_class` section."""

    def __init__(self, d, max_dim):
        self.d = d; self.max_dim = max_dim; self.rows = {}; self.u = {}; self.errors = []

    def observe(self, nk, comp, layer, ta, tb, ps):
        ident = bool(ps["identical"]); rec = dict(component=comp, layer=layer, numel=int(ta.numel()), ndim=ta.dim(), identical=ident)
        shape = list(ta.shape); axis = residual_axis(nk, shape, self.d) if is_write(nk, shape) else None
        rec["write"] = axis is not None
        try:
            if ta.dim() == 2 and not ident and min(shape) >= 2 and ta.numel() >= 256:
                s, u = delta_svd(ta, tb, axis, self.max_dim, axis is not None)
                e = s ** 2; tot = e.sum().item()
                if tot > 0:
                    cum = e.cumsum(0) / tot
                    rec.update(rank1_share=float(e[0] / tot), rank95=int((cum < 0.95).sum()) + 1, full_rank=min(shape), eff_rank=ck.spec_metrics(s).get("effective_rank"))
                    if u is not None: self.u[nk] = (u, float(e[0]))
            if ta.dim() >= 2 and ta.numel() >= 1024 and not ident and comp != "norm": rec["req"] = requant_probe(ta, tb)
        except Exception as ex: self.errors.append(f"{nk}: {str(ex)[:60]}")
        self.rows[nk] = rec

    # ---- 75
    def abliteration(self):
        W = {k: v for k, v in self.rows.items() if v["write"]}
        if not W: return dict(abliteration_score=None, abliterated=False, n_write_matrices=0)
        keys = [k for k in W if k in self.u]; cons = None
        if keys:
            M = torch.stack([self.u[k][0] * math.sqrt(self.u[k][1]) for k in keys]).double()
            cons = torch.linalg.svd(M, full_matrices=False)[2][0]
        per = {}; hits = 0
        for k in W:
            rs = W[k].get("rank1_share")
            if k in self.u and cons is not None:
                c = abs(float(self.u[k][0].double() @ cons)); per[k] = dict(rank1_share=r(rs), cos_consensus=r(c))
                if rs > 0.9 and c > 0.9: hits += 1
            else: per[k] = dict(rank1_share=None, cos_consensus=None)
        score = hits / len(W)
        return dict(abliteration_score=r(score), abliterated=bool(score > 0.5 and hits >= 4), n_write_matrices=len(W), n_rank1_aligned=hits, per_matrix=per)

    # ---- 76
    def model_edit(self):
        ch = {k: v for k, v in self.rows.items() if not v["identical"]}; n = len(ch)
        mats = {k: v for k, v in ch.items() if v.get("rank95") is not None}
        layers = sorted({v["layer"] for v in ch.values() if v["layer"] is not None})
        rank = max((v["rank95"] for v in mats.values()), default=None)
        ok = (1 <= n <= 8 and len(mats) == n and all(v["component"] in MLP_COMPS for v in ch.values())
              and all(v["rank95"] <= 8 and v["rank95"] <= 0.25 * v["full_rank"] for v in mats.values()))
        rome = bool(ok and all(v["rank1_share"] > 0.9 for v in mats.values()))
        return dict(model_edit=bool(ok), edited_layers=layers if ok else [], edit_rank=rank if ok else None, rome_like=rome, n_changed_tensors=n,
                    changed_tensors=sorted(ch)[:16], max_rank95_changed=rank)

    # ---- 77
    def requant(self):
        el = {k: v["req"] for k, v in self.rows.items() if "req" in v}; flagged = []; bits = []
        for k, q in el.items():
            lv = q["levels_4096"] if q["levels_4096"] <= 256 else (q["levels_group64_p95"] if q["levels_group64_p95"] <= 32 else None)
            if lv is not None and q["delta_kurtosis"] == q["delta_kurtosis"] and q["delta_kurtosis"] < -0.7 and q["delta_parent_corr"] < 0.3:
                flagged.append(k); bits.append(max(1, math.ceil(math.log2(max(lv, 2)) - 1e-9)))
        score = len(flagged) / len(el) if el else None
        b = max(set(bits), key=bits.count) if bits else None
        med = lambda f: r(sorted(q[f] for q in el.values())[len(el) // 2]) if el else None
        return dict(requant_score=r(score), bits=b, requantised=bool(score is not None and score > 0.5 and len(el) >= 2), n_eligible=len(el), n_flagged=len(flagged),
                    median_levels_4096=med("levels_4096"), median_delta_kurtosis=med("delta_kurtosis"), median_delta_parent_corr=med("delta_parent_corr"))

    # ---- 78
    def frozen(self, tens):
        tot = sum(v["numel"] for v in self.rows.values()) or 1; idp = sum(v["numel"] for v in self.rows.values() if v["identical"])
        byc = {}; byl = {}
        for k, v in self.rows.items():
            byc.setdefault(v["component"], []).append(v["identical"])
            if v["layer"] is not None: byl.setdefault(v["layer"], []).append(v["identical"])
        fc = sorted(c for c, x in byc.items() if all(x)); tc = sorted(c for c, x in byc.items() if not all(x))
        fl = sorted(l for l, x in byl.items() if all(x)); tl = sorted(l for l, x in byl.items() if not all(x))
        lowrank = sorted(k for k, v in self.rows.items() if not v["identical"] and v.get("rank95") is not None and v["ndim"] == 2 and
                         ((v["rank95"] <= max(2, 0.05 * v["full_rank"]) and v["rank95"] <= 128) or (tens.get(k) or {}).get("delta_lowrank", {}).get("lora_like")))
        n_ch2 = sum(1 for v in self.rows.values() if not v["identical"] and v.get("rank95") is not None)
        mods = sorted({k.split(".")[-2] for k in lowrank if "." in k})
        parts = []; fz = []
        if "embed_in" in fc: fz.append("embeddings")
        if "lm_head" in fc: fz.append("lm_head")
        if fl: fz.append(f"layers {_ranges(fl)}")
        fz += [c for c in fc if c not in ("embed_in", "lm_head", "norm", "buffer", "other") and not (fl and c not in ("embed_in", "lm_head"))]
        if fz: parts.append(" and ".join(fz) + " frozen")
        if lowrank and n_ch2 and len(lowrank) / n_ch2 >= 0.5: parts.append(f"LoRA-like low-rank update on {','.join(mods)}")
        elif tc: parts.append("full-rank update on " + ",".join(c for c in tc if c not in ("buffer",)))
        guess = "; ".join(parts) if parts else "no frozen tensors; no tensors changed" if not tc else "no frozen tensors"
        return dict(frozen_components=fc, frozen_layers=fl, trained_components=tc, trained_layers=tl, frozen_param_share=r(idp / tot), n_frozen_tensors=sum(v["identical"] for v in self.rows.values()),
                    n_tensors=len(self.rows), n_lowrank_changed=len(lowrank), n_changed_matrices=n_ch2, lowrank_modules=mods, recipe_guess=guess)

    def finish(self, tens, med_cos, frac_ident):
        ab = self.abliteration(); me = self.model_edit(); rq = self.requant(); fz = self.frozen(tens)
        n_changed = sum(1 for v in self.rows.values() if not v["identical"]); n = len(self.rows)
        lora_share = fz["n_lowrank_changed"] / fz["n_changed_matrices"] if fz["n_changed_matrices"] else 0.0
        n_ident = n - n_changed
        if n == 0: kind = "unrelated" if med_cos is not None and med_cos < 0.2 else "identical"
        elif n_changed == 0 or (frac_ident or 0) > 0.999: kind = "identical"
        elif med_cos is not None and med_cos < 0.2: kind = "unrelated"
        elif ab["abliterated"]: kind = "abliteration"
        elif me["model_edit"]: kind = "model_edit"
        elif rq["requantised"]: kind = "requantised"
        elif fz["n_lowrank_changed"] >= 1 and lora_share >= 0.5: kind = "lora_merged"
        elif n_ident / n >= 0.1 or float(fz["frozen_param_share"] or 0) >= 0.05: kind = "partial_finetune"
        else: kind = "full_finetune"
        ev = dict(median_tensor_cos=r(med_cos), frac_identical=r(frac_ident), abliteration_score=ab["abliteration_score"], model_edit_changed=me["n_changed_tensors"], requant_score=rq["requant_score"],
                  lowrank_share_of_changed=r(lora_share), frozen_param_share=fz["frozen_param_share"])
        return dict(delta_kind=kind, evidence=ev, abliteration=ab, model_edit=me, requant=rq, frozen=fz, errors=self.errors[:10])


# ================================================================ lineage: obfuscation-proof fingerprint (87)
def _logspec(t, max_dim, ngrid=64, top=0.9):
    s = ck.spectrum(t, max_dim)[0]; s = s[s > 0]
    if s.numel() < 8: return None
    s = s / s.norm(); L = torch.log(s)
    pos = torch.linspace(0, top * (L.numel() - 1), ngrid, dtype=torch.float64); lo = pos.floor().long(); hi = (lo + 1).clamp(max=L.numel() - 1); fr = pos - lo
    g = L[lo] * (1 - fr) + L[hi] * fr
    return g - g.mean()


def vocab_gram_corr(Ea, Eb, nv, n=512, seed=0):
    """Pearson correlation of the upper triangles of the centred cosine-similarity matrices of n sampled token rows (same ids in both models)."""
    g = torch.Generator().manual_seed(seed); ids = torch.randperm(nv, generator=g)[:min(n, nv)]
    def gram(E):
        X = E.index_select(0, ids).to(torch.float64); X = X - X.mean(0, keepdim=True); X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-12)
        C = X @ X.T; iu = torch.triu_indices(C.shape[0], C.shape[0], 1); return C[iu[0], iu[1]]
    return pearson(gram(Ea), gram(Eb)), int(len(ids))


def invariant_fingerprint(SA, SB, A_names, B_names, common, max_dim, max_mats, shared_vocab, med_cos):
    items = []
    for nk in common:
        sa, sb = SA.info(A_names[nk])[0], SB.info(B_names[nk])[0]
        if len(sa) == 2 and len(sb) == 2 and min(sa + sb) >= 16 and ck.numel(sa) >= 1024 and ck.numel(sb) >= 1024 and ck.classify(nk)[0] not in ("norm", "buffer"): items.append(nk)
    if len(items) > max_mats: items = [items[int(i)] for i in torch.linspace(0, len(items) - 1, max_mats).tolist()]
    groups = {}
    for nk in items:
        ta, tb = SA.get(A_names[nk]), SB.get(B_names[nk])
        if not (ta.is_floating_point() and tb.is_floating_point()): continue
        la, lb = _logspec(ta, max_dim), _logspec(tb, max_dim)
        if la is not None and lb is not None: groups.setdefault((tuple(ta.shape), tuple(tb.shape)), []).append((la, lb))
    cors = []; detrend = "group-template"
    for key, g in groups.items():
        if len(g) < 3: continue
        T = sum((a + b) / 2 for a, b in g) / len(g)
        for a, b in g:
            c = pearson(a - T, b - T)
            if c is not None: cors.append(c)
    if not cors:
        detrend = "poly3"; x = torch.linspace(-1, 1, 64, dtype=torch.float64); V = torch.stack([x ** i for i in range(4)], 1); P = V @ torch.linalg.pinv(V)
        for g in groups.values():
            for a, b in g:
                c = pearson(a - P @ a, b - P @ b)
                if c is not None: cors.append(c)
    spec = sum(cors) / len(cors) if cors else None
    ea, eb = find_embed(SA), find_embed(SB); gram = None; ngram = 0; note = None
    if ea and eb:
        Va, Vb = SA.info(ea)[0][0], SB.info(eb)[0][0]
        nv = Va if Va == Vb else (min(shared_vocab, Va, Vb) if shared_vocab else None)
        if nv: gram, ngram = vocab_gram_corr(SA.get(ea), SB.get(eb), nv)
        else: note = f"vocab sizes differ ({Va} vs {Vb}); pass --shared-vocab N"
    else: note = "no embedding in one model"
    hidden = bool(med_cos is not None and med_cos < 0.2 and ((gram is not None and gram > 0.9) or (spec is not None and spec > 0.99)))
    return dict(invariant_spectrum_corr_mean=r(spec), vocab_gram_corr=r(gram), hidden_lineage=hidden, n_spectrum_matrices=len(cors), spectrum_detrend=detrend, n_gram_tokens=ngram,
                note=note, plain_median_tensor_cos=r(med_cos))


# ================================================================ static: 79 fake precision
def precision_probe(t, nslice=16, size=4096):
    flat = t.reshape(-1); n = flat.numel(); size = min(size, n)
    starts = torch.linspace(0, n - size, max(1, min(nslice, n // size))).long().unique()
    X = torch.stack([flat[s:s + size] for s in starts.tolist()])
    out = {}
    if X.dtype == torch.float32:
        Xi = X.contiguous().view(torch.int32)
        out["low16_zero"] = float(((Xi & 0xFFFF) == 0).float().mean())
    Xf = X.float(); out["bf16_exact"] = float((Xf.to(torch.bfloat16).float() == Xf).float().mean())
    h = Xf.to(torch.float16).float(); out["fp16_exact"] = float(((h == Xf) & torch.isfinite(h)).float().mean())
    out["distinct_4096"] = distinct_rows(Xf).double().median().item()
    g = size // 64 * 64
    out["distinct_group64_p95"] = torch.quantile(distinct_rows(Xf[:, :g].reshape(-1, 64)).double(), 0.95).item() if g else None
    if t.dim() >= 2 and t.shape[-1] >= 32:
        rows = t.reshape(-1, t.shape[-1]); ri = torch.linspace(0, rows.shape[0] - 1, min(64, rows.shape[0])).long().unique()
        R = rows.index_select(0, ri)[:, :4096].float(); dr = distinct_rows(R).double()
        out["distinct_per_row_median"] = dr.median().item(); out["row_len"] = int(R.shape[1]); out["rows_le3_share"] = float((dr <= 3).float().mean())
    return out


def classify_precision(dtype, p):
    """-> (true precision label, true bits)"""
    row = p.get("rows_le3_share"); d4 = p["distinct_4096"]; g = p.get("distinct_group64_p95")
    if row is not None and row >= 0.9 and p.get("distinct_per_row_median", 9) <= 3: return ("binary", 1) if p["distinct_per_row_median"] <= 2 else ("ternary", 2)
    if d4 <= 2: return "binary", 1
    if d4 <= 16: return "int4-grid", 4
    if d4 <= 256: return "int8-grid", 8
    if g is not None and g <= 16 and d4 > 256: return "int4-grid", 4
    if dtype == "float32":
        if p["bf16_exact"] > 0.999: return "bf16", 16
        if p["fp16_exact"] > 0.999: return "fp16", 16
        return "fp32", 32
    return {"bfloat16": ("bf16", 16), "float16": ("fp16", 16), "float64": ("fp64", 64)}.get(dtype, (dtype, 8 if "8" in dtype else 16))


STORE_BITS = {"float32": 32, "bfloat16": 16, "float16": 16, "float64": 64}


def sec_precision(src, ctx):
    per = {}; byp = {}; wasted = 0.0; tot_bits = 0.0; fake_params = 0; total = 0
    for k in src.names():
        shape, dt = src.info(k)
        if len(shape) < 2 or ck.numel(shape) < 1024 or (dt not in STORE_BITS and not dt.startswith("float8")) or ck.classify(k)[0] in ("norm", "buffer"): continue
        t = src.get(k); p = precision_probe(t); lab, bits = classify_precision(dt, p); sb = STORE_BITS.get(dt, 8); n = ck.numel(shape)
        w = max(0.0, (sb - bits)) * n / 8; fake = bits < sb
        per[k] = dict(dtype=dt, true_precision=lab, true_bits=bits, fake=fake, wasted_bytes=int(w), **{a: r(b) for a, b in p.items()})
        byp[lab] = byp.get(lab, 0) + n; wasted += w; total += n; fake_params += n if fake else 0; del t
    if not total: return None
    tp = max(byp, key=byp.get)
    return dict(true_precision=tp, fake_precision=bool(fake_params / total > 0.5), wasted_bytes=int(wasted), fake_param_share=r(fake_params / total),
                param_share_by_precision={a: r(b / total) for a, b in sorted(byp.items())}, tensors=per)


# ================================================================ static: 80 init fossil
_MP = {}


def _mp_cdf(beta):
    key = round(beta, 3)
    if key not in _MP:
        b = key; lm, lp = (1 - math.sqrt(b)) ** 2, (1 + math.sqrt(b)) ** 2; N = 4000
        x = lm + (lp - lm) * (torch.arange(N, dtype=torch.float64) + 0.5) / N
        f = torch.sqrt(((lp - x) * (x - lm)).clamp_min(0)) / (2 * math.pi * b * x); c = f.cumsum(0); _MP[key] = (x, c / c[-1])
    return _MP[key]


def mp_fit(s, m, n, tol=0.1, iters=12):
    """s: singular values of an m x n matrix. Fit the Marchenko-Pastur bulk sigma robustly (median of the non-outlier part), count values inside the edge."""
    hi, lo = max(m, n), min(m, n); beta = lo / hi; x, cdf = _mp_cdf(beta)
    sa = torch.sort(s.double()).values; N = sa.numel(); nout = 0; sigma = None
    for _ in range(iters):
        nb = N - nout
        if nb < 4: break
        med = sa[(nb - 1) // 2].item(); q = 0.5 * nb / N
        lam = x[min(int(torch.searchsorted(cdf, torch.tensor([q], dtype=torch.float64))), len(x) - 1)].item()
        sigma = med / (math.sqrt(hi) * math.sqrt(lam)); edge = sigma * (math.sqrt(m) + math.sqrt(n))
        new = int((sa > edge * (1 + tol)).sum())
        if new == nout: break
        nout = min(new, N - 4)
    if sigma is None: return None, None
    return sigma, 1.0 - nout / N


def sec_init_fossil(src, ctx):
    init = next((src.config.get(k) for k in ("initializer_range", "init_std", "initializer_std") if isinstance(src.config.get(k), (int, float))), None)
    per = {}; byc = {}
    for k in src.names():
        shape, dt = src.info(k)
        if len(shape) < 2 or min(shape[-2:]) < 16 or ck.numel(shape) < 1024 or not (dt.startswith(("float", "bfloat"))): continue
        comp, layer, ex = ck.classify(k)
        if comp in ("buffer", "norm"): continue
        t = src.get(k)
        if t.dim() == 3: t = t[0]
        elif t.dim() > 3: t = t.reshape(t.shape[0], -1)
        x, sc, _ = ck.sample_matrix(t, ctx["max_dim"]); s = torch.linalg.svdvals(x.double() if x.numel() < 1_000_000 else x)
        sig, share = mp_fit(s, x.shape[0], x.shape[1]); del t
        if sig is None: continue
        per[k] = dict(component=comp, layer=layer, shape=list(shape), sigma=r(sig), fossil_share=r(share), sigma_over_init=r(sig / init) if init else None)
        byc.setdefault(comp, []).append(share)
    if not per: return None
    allv = [v["fossil_share"] for v in per.values()]
    return dict(fossil_share_mean=r(sum(allv) / len(allv)), fossil_share_by_component={c: r(sum(v) / len(v)) for c, v in sorted(byc.items())}, initializer_range=init,
                sigma_over_init_median=r(sorted(v["sigma_over_init"] for v in per.values())[len(per) // 2]) if init else None, n_matrices=len(per), tolerance=0.1, tensors=per)


# ================================================================ static: 81 trained-ness per script, 82 frequency recovery
def _embed_rows(src, name, cap=200_000_000):
    E = src.get(name); V = E.shape[0]
    stride = 1 if E.numel() <= cap else max(1, math.ceil(V / 100000))
    return (E if stride == 1 else E[::stride]).to(torch.float32), stride, V


def sec_scripts(src, ctx):
    tok = ctx["tok"]; emb = find_embed(src)
    if not emb: return None
    if tok is None: return dict(note="needs --tokenizer (tokenizer.json)")
    Ef, stride, V = _embed_rows(src, emb); nrm = Ef.norm(dim=1); u = Ef / nrm.clamp_min(1e-12)[:, None]
    low = torch.topk(nrm, max(3, int(0.005 * u.shape[0])), largest=False).indices
    cen = u[low].mean(0); cen = cen / cen.norm().clamp_min(1e-12); sim = u @ cen
    med = nrm.median().item(); mad = (nrm - med).abs().median().item() * 1.4826; z = (nrm - med) / max(mad, 1e-12)
    untr = (z < -3) | (sim > 0.9)
    per = {}
    for i in range(Ef.shape[0]):
        tid = i * stride
        if tid >= tok.size: continue
        c = tok.script(tid); a = per.setdefault(c, dict(tokens=0, untrained=0)); a["tokens"] += 1; a["untrained"] += int(untr[i])
    for a in per.values(): a["untrained_share"] = r(a["untrained"] / a["tokens"])
    trained = [c for c, a in per.items() if a["tokens"] >= 20 and a["untrained"] / a["tokens"] < 0.2]
    n = sum(a["tokens"] for a in per.values())
    return dict(per_script={c: per[c] for c in SCRIPT_NAMES if c in per}, scripts_trained=[c for c in SCRIPT_NAMES if c in trained], n_tokens=n, untrained_total=int(sum(a["untrained"] for a in per.values())),
                untrained_share=r(sum(a["untrained"] for a in per.values()) / max(n, 1)), rule="norm z < -3 or cos to lowest-norm centroid > 0.9", sampled_stride=stride)


def sec_frequency(src, ctx):
    tok = ctx["tok"]; emb = find_embed(src)
    if not emb: return None
    head = find_head(src); E = src.get(emb); U = src.get(head) if head else E
    V = min(E.shape[0], U.shape[0]); en = torch.cat([c.norm(dim=1) for _, c in ck.row_chunks(E[:V])])
    mean = torch.zeros(U.shape[1], dtype=torch.float64)
    for _, c in ck.row_chunks(U[:V]): mean += c.double().sum(0)
    mean = (mean / V); mean = (mean / mean.norm().clamp_min(1e-30)).float()
    proj = torch.cat([c @ mean for _, c in ck.row_chunks(U[:V])])
    out = dict(calibrated=False, note="estimate: embedding norm and the unembedding projection on the mean unembedding direction are frequency proxies, not calibrated against corpus counts",
               n_tokens=int(V), tied=head is None, spearman_norm_vs_unembed_proj=r(spearman(en, proj)), tokenizer_proxy=None, years=None)
    if tok is None or not tok.proxy: out["tokenizer_proxy"] = tok.proxy_kind if tok else None
    if tok is not None:
        out["tokenizer_proxy"] = tok.proxy_kind
        ids = torch.tensor([i for i in tok.proxy if i < V], dtype=torch.long)
        if ids.numel() >= 50:
            pr = torch.tensor([tok.proxy[int(i)] for i in ids], dtype=torch.float64)
            out["n_proxy_tokens"] = int(ids.numel()); out["spearman_norm_vs_proxy"] = r(spearman(en[ids], pr)); out["spearman_unembed_proj_vs_proxy"] = r(spearman(proj[ids], pr))
        med = proj.median().item(); sc = {}
        for y in range(1990, 2031):
            best = None
            for form in (str(y), "Ġ" + str(y), "▁" + str(y), " " + str(y)):
                i = tok.vocab.get(form)
                if i is not None and i < V: best = max(best, proj[i].item() - med) if best is not None else proj[i].item() - med
            if best is not None: sc[y] = max(best, 0.0)
        if len(sc) >= 5:
            pk = max(sc, key=sc.get); strong = [y for y, v in sc.items() if v > 0.5 * sc[pk]]
            out["years"] = {str(y): r(v) for y, v in sorted(sc.items())}; out["year_peak"] = pk; out["year_last_strong"] = max(strong) if sc[pk] > 0 else None
            out["years_found"] = len(sc)
    return out


# ================================================================ static: 83 learned positions, 84 RoPE bands
POS_RE = re.compile(r"(^|\.)(wpe|position_embeddings|embed_positions|pos_embed|position_embedding)(\.|$)")


def find_pos(src):
    return next((k for k in src.names() if POS_RE.search(k) and len(src.info(k)[0]) == 2 and src.info(k)[0][0] >= 8), None)


def sec_positions(src, ctx):
    k = find_pos(src)
    if not k: return None
    P = src.get(k).float(); n = P.shape[0]; nrm = P.norm(dim=1)
    cs = torch.zeros(n, dtype=torch.float32); cs[1:] = (P[1:] * P[:-1]).sum(1) / (P[1:].norm(dim=1) * P[:-1].norm(dim=1)).clamp_min(1e-12)
    tail = max(4, n // 20); ref = nrm[-tail:].median().item()
    dd = P.shape[1]; tol_n = max(0.1, 3 / math.sqrt(2 * dd)); tol_c = min(0.8, max(0.2, 4 / math.sqrt(dd)))   # random-init rows: norm CV ~ 1/sqrt(2d), cos std ~ 1/sqrt(d)
    like = ((nrm - ref).abs() <= tol_n * ref) & (cs.abs() < tol_c); nl = ~like
    trip = (nl[2:] & nl[1:-1] & nl[:-2]).nonzero().flatten()           # last 3 consecutive "trained-like" rows end the trained block (tolerates stray random rows)
    trained = int(trip[-1]) + 3 if trip.numel() else 0; run = n - trained
    if run < max(8, int(0.02 * n)): trained, run = n, 0
    declared = next((src.config.get(c) for c in ("max_position_embeddings", "n_positions", "n_ctx") if src.config.get(c)), None)
    idx = torch.linspace(0, n - 1, min(64, n)).long()
    return dict(tensor=k, n_positions=int(n), trained_positions=int(trained), declared_max_positions=declared, untrained_tail=int(run), trained_share=r(trained / n),
                norm_first=r(nrm[0]), norm_median=r(nrm.median()), tail_norm=r(ref), cos_prev_median=r(cs[1:].median()), cos_prev_tail=r(cs[-tail:].abs().mean()),
                sampled_positions=idx.tolist(), sampled_norm=[r(x) for x in nrm[idx]], sampled_cos_prev=[r(x) for x in cs[idx]])


def attn_weights(src, layer):
    h = src.heads(); H, KV, hd, d = h["n_head"], h["n_kv"], h["head_dim"], h["d"]
    if not (H and hd and d): return None
    q = kk = v = o = None
    for k in src.names():
        comp, l, _ = ck.classify(k)
        if l != layer or comp != "attention" or not k.endswith("weight"): continue
        low = k.lower()
        if "query_key_value" in low or "qkv" in low or "c_attn" in low:
            w = src.get(k).float()
            if w.shape[1] != d and w.shape[0] == d: w = w.T
            if "query_key_value" in low and KV == H and w.shape[0] == 3 * H * hd: w = w.reshape(H, 3, hd, d); q, kk, v = w[:, 0], w[:, 1], w[:, 2]
            elif w.shape[0] == (H + 2 * KV) * hd: q = w[:H * hd].reshape(H, hd, d); kk = w[H * hd:(H + KV) * hd].reshape(KV, hd, d); v = w[(H + KV) * hd:].reshape(KV, hd, d)
        elif re.search(r"(q_proj|attn\.q\.|\.q\.weight|\.wq\.)", low) and "norm" not in low:
            w = src.get(k).float(); q = w.reshape(H, hd, d) if w.shape == (H * hd, d) else None
        elif re.search(r"(k_proj|attn\.k\.|\.k\.weight)", low) and "norm" not in low:
            w = src.get(k).float(); kk = w.reshape(KV, hd, d) if w.shape == (KV * hd, d) else None
        elif re.search(r"(v_proj|attn\.v\.|\.v\.weight)", low):
            w = src.get(k).float(); v = w.reshape(KV, hd, d) if w.shape == (KV * hd, d) else None
        elif ck.w_is_o(k):
            w = src.get(k).float(); ax = residual_axis(k, list(w.shape), d)
            if ax == 1: w = w.T
            o = w.reshape(d, H, hd) if ax is not None and w.shape == (d, H * hd) else None
    return dict(H=H, KV=KV, hd=hd, d=d, q=q, k=kk, v=v, o=o)


ROPE_KEYS = ("rope_theta", "rotary_pct", "rotary_emb_base", "partial_rotary_factor", "rope_scaling", "rope_parameters", "rotary_dim", "rotary_ndims")
HALF_SPLIT_FREE = ("gptj",)


def uses_rope(src):
    if any(k in src.config for k in ROPE_KEYS): return True
    return find_pos(src) is None


def rope_pairs(hd, cfg):
    rot = hd
    if cfg.get("partial_rotary_factor"): rot = int(hd * cfg["partial_rotary_factor"])
    elif cfg.get("rotary_pct"): rot = int(hd * cfg["rotary_pct"])
    elif cfg.get("rotary_dim"): rot = int(cfg["rotary_dim"])
    elif cfg.get("rotary_ndims"): rot = int(cfg["rotary_ndims"])
    rot = max(2, min(hd, rot) // 2 * 2); return rot


def pair_energy(W, rot, layout):
    """W [heads, hd, d] -> Frobenius norm of every rotary pair [heads, rot/2]"""
    Pn = rot // 2; Wr = W[:, :rot, :]
    if layout == "half": return Wr.reshape(W.shape[0], 2, Pn, -1).pow(2).sum((1, 3)).sqrt()
    return Wr.reshape(W.shape[0], Pn, 2, -1).pow(2).sum((2, 3)).sqrt()


def sec_rope(src, ctx):
    if not uses_rope(src): return None
    h = src.heads(); H, KV, hd = h["n_head"], h["n_kv"], h["head_dim"]
    if not (H and hd): return None
    lay = ctx.get("rope_layout", "auto")
    if lay == "auto":
        mt = src.config.get("model_type")
        lay, why = (("half", f"auto: HF checkpoint (model_type {mt}) uses rotate_half") if mt and mt != "gptj" else ("interleaved", "auto: no HF model_type, assumed interleaved pairs (2i, 2i+1)"))
    else: why = "given by --rope-layout"
    rot = rope_pairs(hd, src.config); Pn = rot // 2; layers = sorted({ck.classify(k)[1] for k in src.names() if ck.classify(k)[0] == "attention" and ck.classify(k)[1] is not None})
    top = max(1, Pn // 4); per_layer = {}; prof = torch.zeros(Pn, dtype=torch.float64); nh = npos = 0; comlist = []
    for l in layers:
        w = attn_weights(src, l)
        if not w or w["q"] is None or w["k"] is None: continue
        eq = pair_energy(w["q"], rot, lay); ek = pair_energy(w["k"], rot, lay)
        if ek.shape[0] != eq.shape[0]: ek = ek.repeat_interleave(eq.shape[0] // ek.shape[0], 0)
        e = (eq * ek).double(); p = e / e.sum(1, keepdim=True).clamp_min(1e-300)
        com = (p * (torch.arange(Pn, dtype=torch.float64) / max(1, Pn - 1))).sum(1); ts = p[:, :top].sum(1); pos = ts > 0.5
        per_layer[str(l)] = dict(n_heads=int(p.shape[0]), positional=int(pos.sum()), semantic=int((~pos).sum()), com=[r(x) for x in com], top_quarter_share=[r(x) for x in ts])
        prof += p.sum(0); nh += p.shape[0]; npos += int(pos.sum()); comlist.append(com)
    if not nh: return None
    prof = prof / nh; com_all = torch.cat(comlist)
    return dict(layout_assumed=lay, layout_reason=why, rotary_dim=rot, n_freq_bands=Pn, n_heads=nh, positional_heads=npos, semantic_heads=nh - npos, positional_share=r(npos / nh),
                com_mean=r(com_all.mean()), low_band_energy_share=r(prof[Pn - top:].sum()), high_band_energy_share=r(prof[:top].sum()),
                band_profile=[r(x) for x in prof], note="band 0 = highest frequency; low_band_energy_share = lowest-frequency quarter", per_layer=per_layer)


# ================================================================ static: 85 neuron-to-vocab, OV circuits
def topk_tokens(U, vecs, k, gain=None):
    """U [V, d] (native dtype), vecs [d, n] float32 -> (values [k', n], ids [k', n]) of the top rows of U @ vecs, chunked over V."""
    V, d = U.shape; step = max(512, min(8192, 32_000_000 // max(d, 1))); bv = bi = None
    for i in range(0, V, step):
        c = U[i:i + step].to(torch.float32)
        if gain is not None: c = c * gain
        L = c @ vecs; v, ix = L.topk(min(k, L.shape[0]), dim=0); ix = ix + i
        if bv is None: bv, bi = v, ix
        else:
            v = torch.cat([bv, v]); ix = torch.cat([bi, ix]); bv, j = v.topk(min(k, v.shape[0]), dim=0); bi = ix.gather(0, j)
    return bv, bi


def _sample_layers(ls, all_layers):
    if all_layers or len(ls) <= 3: return list(ls)
    return sorted({ls[0], ls[len(ls) // 2], ls[-1]})


def sec_neuron_vocab(src, ctx):
    tok = ctx["tok"]; emb = find_embed(src); d = hidden_dim(src)
    if not emb or not d: return None
    head = find_head(src); E = src.get(emb); U = src.get(head) if head else E
    gname, gain = final_gain(src, d); V = min(E.shape[0], U.shape[0]); Uv = U[:V]
    lab = (lambda i: tok.cls(int(i))) if tok else None
    out = dict(final_norm_gain=gname, tied=head is None, tokenizer=bool(tok), k=20, per_layer={})
    # direct path
    g = torch.Generator().manual_seed(ck.SEED); ids = torch.randperm(V, generator=g)[:512]
    vals, ix = topk_tokens(Uv, E[ids].float().T.contiguous(), 2, gain)
    out["bigram_direct"] = dict(n_tokens=int(len(ids)), self_map_share=r((ix[0] == ids).float().mean()), mean_top1_logit_margin=r((vals[0] - vals[1]).mean()), tied=head is None,
                                note="argmax of W_U W_E[t]; a plausible-continuation check needs text, so only the self map is reported")
    layers = sorted({ck.classify(k)[1] for k in src.names() if ck.classify(k)[1] is not None and ck.classify(k)[0] in ("attention",) + MLP_COMPS})
    mono_tot = n_tot = 0; ov_all = []; cp = 0
    for l in _sample_layers(layers, ctx.get("all_layers")):
        rec = {}
        dn = [k for k in src.names() if ck.classify(k)[1] == l and ck.classify(k)[0] == "dense_mlp" and ck.WRITE_RE.search(k) and k.endswith("weight") and len(src.info(k)[0]) == 2]
        if dn:
            W = src.get(dn[0]); ax = residual_axis(dn[0], list(W.shape), d)
            if ax is not None:
                Wo = (W if ax == 0 else W.T); kn = Wo.shape[1]; idx = torch.linspace(0, kn - 1, min(256, kn)).long().unique()
                vals, ix = topk_tokens(Uv, Wo.index_select(1, idx).float().contiguous(), 20, gain)
                rec["n_neurons"] = int(len(idx)); rec["mean_top_logit"] = r(vals[0].mean())
                if lab:
                    census = {}; mono = 0; ex = []
                    for j in range(ix.shape[1]):
                        cl = [lab(i) for i in ix[:, j].tolist()]; c = max(set(cl), key=cl.count)
                        if cl.count(c) >= 0.8 * len(cl):
                            census[c] = census.get(c, 0) + 1; mono += 1
                            if len(ex) < 5: ex.append(dict(neuron=int(idx[j]), cls=c, tokens=[tok.text(int(i)) for i in ix[:5, j]]))
                        else: census["mixed"] = census.get("mixed", 0) + 1
                    rec.update(class_census=census, monosemantic_share=r(mono / len(idx)), examples=ex); mono_tot += mono; n_tot += len(idx)
        w = attn_weights(src, l)
        if w and w["o"] is not None and w["v"] is not None:
            H, KV, hd = w["H"], w["KV"], w["hd"]; us = []; vs = []; heads = []; A_ = []; B_ = []
            for hh in range(H):
                A = w["o"][:, hh, :]; B = w["v"][hh // max(1, H // KV)]
                Q, R = torch.linalg.qr(A); Um, S, Vh = torch.linalg.svd(R @ B, full_matrices=False)
                us.append(Q @ Um[:, 0]); vs.append(Vh[0]); A_.append(A); B_.append(B); heads.append(dict(head=hh, top_sv_share=r(S[0] ** 2 / (S ** 2).sum())))
            u = torch.stack(us, 1); v = torch.stack(vs, 1)
            wv, wi = topk_tokens(Uv, torch.cat([u, -u], 1).contiguous(), 10, gain)
            sg = torch.where(wv[0, :H] >= wv[0, H:], 1.0, -1.0); sel = torch.where(sg > 0, torch.arange(H), torch.arange(H) + H)
            rv, ri = topk_tokens(E[:V], (v * sg[None, :]).contiguous(), 10)
            sid = torch.randperm(V, generator=g)[:512]; Us = Uv.index_select(0, sid).float(); Es = E.index_select(0, sid).float()
            if gain is not None: Us = Us * gain
            for hh in range(H):
                dg = ((Us @ A_[hh]) * (Es @ B_[hh].T)).sum(1); rc = heads[hh]
                rc.update(copy_trace=r(dg.mean()), copy_score=r(dg.sum() / dg.abs().sum().clamp_min(1e-30)))
                col = int(sel[hh]); rc["writes_ids"] = wi[:, col].tolist(); rc["reads_ids"] = ri[:, hh].tolist()
                if tok: rc["writes"] = [tok.text(i) for i in rc["writes_ids"]]; rc["reads"] = [tok.text(i) for i in rc["reads_ids"]]
                cp += int(rc["copy_score"] is not None and rc["copy_score"] > 0.5 and rc["copy_trace"] > 0)
            ov_all += heads; rec["ov_heads"] = heads
        out["per_layer"][str(l)] = rec
    out["monosemantic_share"] = r(mono_tot / n_tot) if n_tot else None
    out["ov_copy_head_share"] = r(cp / len(ov_all)) if ov_all else None; out["n_ov_heads"] = len(ov_all)
    return out


# ================================================================ static: 86 expert routing
def sec_routing(src, ctx):
    tok = ctx["tok"]; emb = find_embed(src); d = hidden_dim(src)
    routers = {}
    for k in src.names():
        comp, l, _ = ck.classify(k)
        if comp == "router" and l is not None and len(src.info(k)[0]) == 2 and k.endswith("weight") and d in src.info(k)[0]: routers[l] = k
    if not routers or not emb: return None
    E = src.get(emb); ls = sorted(routers); pick = sorted({ls[0], ls[len(ls) // 2], ls[-1]}) if len(ls) > 2 else ls
    out = dict(approximation="layer-0 embeddings, no context", per_layer={})
    ents = []; spec = []
    for l in pick:
        W = src.get(routers[l]).float(); W = W if W.shape[1] == d else W.T; nE = W.shape[0]
        cands = [k for k in src.names() if ck.classify(k)[1] == l and ck.classify(k)[0] == "norm" and len(src.info(k)[0]) == 1 and src.info(k)[0][0] == d]
        nk = next((k for k in cands if re.search(r"post_attention|ln_2|ffn_norm|pre_feedforward|mlp", k)), None) or next(iter(sorted(cands)), None)
        gain = src.get(nk).float() if nk else None
        cnt = torch.zeros(nE, dtype=torch.float64); cls = [dict() for _ in range(nE)]; V = E.shape[0]
        for i in range(0, V, 8192):
            c = E[i:i + 8192].float(); x = c / c.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
            if gain is not None: x = x * gain
            top = (x @ W.T).argmax(1); cnt += torch.bincount(top, minlength=nE).double()
            if tok:
                for j, e in enumerate(top.tolist()):
                    if i + j < tok.size: lbl = tok.cls(i + j); cls[e][lbl] = cls[e].get(lbl, 0) + 1
        p = cnt / cnt.sum(); H = -(p[p > 0] * p[p > 0].log()).sum().item(); en = H / math.log(nE) if nE > 1 else None
        rec = dict(n_experts=nE, norm_used=nk, load_entropy_norm=r(en), max_load_share=r(p.max()), min_load_share=r(p.min()), load_share=[r(x) for x in p[:64]])
        ents.append(en)
        if tok:
            sp = 0; dom = []
            for e in range(nE):
                tot = sum(cls[e].values())
                if tot:
                    c = max(cls[e], key=cls[e].get); sh = cls[e][c] / tot; dom.append(dict(expert=e, dominant=c, share=r(sh), tokens=tot))
                    if sh >= 0.5 and tot >= 20 and c not in ("other",): sp += 1
            rec.update(specialised_experts=sp, dominant_class=dom[:64]); spec.append(sp)
        out["per_layer"][str(l)] = rec
    out["static_load_entropy_norm"] = r(sum(ents) / len(ents)); out["specialised_experts"] = r(sum(spec) / len(spec)) if spec else None
    out["layers"] = pick
    return out


# ================================================================ static: driver
SECTIONS = [("fake_precision", sec_precision), ("init_fossil", sec_init_fossil), ("script_trained", sec_scripts), ("frequency_recovery", sec_frequency),
            ("position_embeddings", sec_positions), ("rope_bands", sec_rope), ("neuron_to_vocab", sec_neuron_vocab), ("static_routing", sec_routing)]


def cmd_static(src, A):
    t0 = time.time(); tp = getattr(A, "tokenizer", None) or os.path.join(src.dir, "tokenizer.json"); tok = load_tok(tp)
    want = set(s for s in (getattr(A, "sections", None) or "").split(",") if s)
    ctx = dict(max_dim=A.max_dim, tok=tok, all_layers=getattr(A, "all_layers", False), rope_layout=getattr(A, "rope_layout", "auto"))
    res = dict(schema=ck.SCHEMA, cmd="static", model=src.name, path=src.path, tokenizer=tp if tok else None, max_dim=A.max_dim)
    for name, fn in SECTIONS:
        if want and name not in want: continue
        try: res[name] = fn(src, ctx)
        except Exception as e: res[name] = dict(error=f"{type(e).__name__}: {str(e)[:120]}")
        if A.verbose: print(f"  [{name}] {time.time()-t0:.0f}s", file=sys.stderr)
    res["elapsed_s"] = r(time.time() - t0, 3)
    print(f"{src.name}: static analysis in {time.time()-t0:.0f}s", file=sys.stderr)
    for name, _ in SECTIONS:
        v = res.get(name)
        if isinstance(v, dict):
            sc = {k: x for k, x in v.items() if isinstance(x, (int, float, bool, str)) and k not in ("note",)}
            print(f"  {name}: " + ", ".join(f"{k}={x}" for k, x in list(sc.items())[:6]), file=sys.stderr)
    return res
