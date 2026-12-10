"""Tests for ckpt.py items 75-87 (zoo issue #1 section D): delta classification, static weight analyses, invariant fingerprint.
Tiny synthetic checkpoints only (width <= 64, vocab <= 512, <= 4 layers)."""
import importlib.util, json, math, os, sys, types
import torch
from safetensors.torch import save_file

SCR = os.path.join(os.path.dirname(__file__), "..", "scripts")
spec = importlib.util.spec_from_file_location("ckpt_cli2", os.path.join(SCR, "ckpt.py"))
ck = importlib.util.module_from_spec(spec); sys.modules["ckpt_cli2"] = ck; spec.loader.exec_module(ck)
st = ck._static()

ARGS = dict(max_dim=64, verbose=False, tokenizer=None, sections=None, all_layers=False, rope_layout="auto")


def A(**kw): return types.SimpleNamespace(**{**ARGS, **kw})


def mk(dirp, seed=0, d=32, L=3, V=100, H=4, scale=0.05, **cfg):
    os.makedirs(dirp, exist_ok=True); g = torch.Generator().manual_seed(seed); t = {}
    t["model.embed_tokens.weight"] = torch.randn(V, d, generator=g)
    for l in range(L):
        p = f"model.layers.{l}."
        for n, s in (("self_attn.q_proj", (d, d)), ("self_attn.k_proj", (d, d)), ("self_attn.v_proj", (d, d)), ("self_attn.o_proj", (d, d)),
                     ("mlp.gate_proj", (64, d)), ("mlp.up_proj", (64, d)), ("mlp.down_proj", (d, 64))):
            t[p + n + ".weight"] = torch.randn(*s, generator=g) * scale
        t[p + "input_layernorm.weight"] = torch.ones(d); t[p + "post_attention_layernorm.weight"] = torch.ones(d)
    t["model.norm.weight"] = torch.ones(d)
    save(dirp, t, hidden_size=d, num_attention_heads=H, num_key_value_heads=H, head_dim=d // H, num_hidden_layers=L, vocab_size=V, model_type="llama", **cfg)
    return t


def save(dirp, t, **cfg):
    os.makedirs(dirp, exist_ok=True); save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(dirp, "model.safetensors"))
    json.dump(cfg, open(os.path.join(dirp, "config.json"), "w"))
    return str(dirp)


def lineage(pa, pb, **kw):
    res = ck.cmd_lineage(ck.Source(pa), ck.Source(pb), A(**kw)); json.dumps(res, allow_nan=False); return res


CFG = dict(hidden_size=32, num_attention_heads=4, num_key_value_heads=4, head_dim=8, num_hidden_layers=3, vocab_size=100, model_type="llama")


def child(tmp, name, t, fn, **cfg):
    t2 = {k: fn(k, v.clone()) for k, v in t.items()}; return save(tmp / name, t2, **{**CFG, **cfg}), t2


# ---------------------------------------------------------------- 75 abliteration
def test_residual_axis():
    assert st.residual_axis("model.layers.0.mlp.down_proj.weight", [32, 64], 32) == 0
    assert st.residual_axis("transformer.h.0.mlp.c_proj.weight", [64, 32], 32) == 1
    assert st.residual_axis("transformer.h.0.attn.c_proj.weight", [32, 32], 32) == 1
    assert st.residual_axis("model.layers.0.self_attn.o_proj.weight", [32, 32], 32) == 0
    assert st.residual_axis("model.embed_tokens.weight", [100, 32], 32) == 1


def test_abliteration_linear(tmp_path):
    t = mk(tmp_path / "a"); g = torch.Generator().manual_seed(5); rv = torch.randn(32, generator=g); rv /= rv.norm()
    P = torch.outer(rv, rv)

    def fn(k, w):
        if k.endswith(("o_proj.weight", "down_proj.weight")): return w - P @ w
        if k.endswith("embed_tokens.weight"): return w - w @ P
        return w
    pb, _ = child(tmp_path, "b", t, fn)
    res = lineage(str(tmp_path / "a"), pb); dc = res["delta_class"]
    assert dc["abliteration"]["abliterated"] and dc["abliteration"]["abliteration_score"] > 0.9 and dc["abliteration"]["n_write_matrices"] == 7
    assert dc["delta_kind"] == "abliteration" and not dc["model_edit"]["model_edit"]
    # control: a full-rank fine-tune of the same matrices is not abliteration
    pc, _ = child(tmp_path, "c", t, lambda k, w: w + 0.01 * torch.randn_like(w))
    dc2 = lineage(str(tmp_path / "a"), pc)["delta_class"]
    assert not dc2["abliteration"]["abliterated"] and dc2["delta_kind"] == "full_finetune"


def test_abliteration_conv1d_layout(tmp_path):
    g = torch.Generator().manual_seed(1); d = 32; t = {"transformer.wte.weight": torch.randn(100, d, generator=g)}
    for l in range(3):
        p = f"transformer.h.{l}."
        t[p + "attn.c_proj.weight"] = torch.randn(d, d, generator=g) * 0.05      # Conv1D: (in, out)
        t[p + "mlp.c_proj.weight"] = torch.randn(64, d, generator=g) * 0.05
        t[p + "mlp.c_fc.weight"] = torch.randn(d, 64, generator=g) * 0.05
    rv = torch.randn(d, generator=g); rv /= rv.norm(); P = torch.outer(rv, rv)
    pa = save(tmp_path / "a", t, n_embd=d)
    t2 = {k: (v - v @ P if k.endswith("c_proj.weight") else (v - v @ P if k.endswith("wte.weight") else v)) for k, v in t.items()}
    pb = save(tmp_path / "b", t2, n_embd=d)
    dc = lineage(pa, pb)["delta_class"]["abliteration"]
    assert dc["abliterated"] and dc["n_write_matrices"] == 7 and dc["abliteration_score"] > 0.9


# ---------------------------------------------------------------- 76 model edit, 77 requant, 78 frozen / kinds
def test_model_edit_rome(tmp_path):
    t = mk(tmp_path / "a"); g = torch.Generator().manual_seed(2)
    delta = torch.outer(torch.randn(32, generator=g), torch.randn(64, generator=g)) * 0.05
    pb, _ = child(tmp_path, "b", t, lambda k, w: w + delta if k == "model.layers.1.mlp.down_proj.weight" else w)
    res = lineage(str(tmp_path / "a"), pb)["delta_class"]
    me = res["model_edit"]
    assert me["model_edit"] and me["edited_layers"] == [1] and me["edit_rank"] == 1 and me["rome_like"] and res["delta_kind"] == "model_edit"
    # the same rank-1 change in an attention matrix is not a model edit
    pc, _ = child(tmp_path, "c", t, lambda k, w: w + delta[:, :32] if k == "model.layers.1.self_attn.o_proj.weight" else w)
    assert not lineage(str(tmp_path / "a"), pc)["delta_class"]["model_edit"]["model_edit"]


def test_requantised_16_levels(tmp_path):
    t = mk(tmp_path / "a")

    def q(k, w):
        if w.dim() < 2: return w
        step = w.abs().max() / 7
        return (w / step).round().clamp(-8, 7) * step
    pb, _ = child(tmp_path, "b", t, q)
    dc = lineage(str(tmp_path / "a"), pb)["delta_class"]; rq = dc["requant"]
    assert rq["requantised"] and rq["bits"] == 4 and rq["requant_score"] > 0.9 and dc["delta_kind"] == "requantised"
    assert rq["median_delta_kurtosis"] < -0.9 and rq["median_delta_parent_corr"] < 0.3
    # a small continuous perturbation is not a quantiser
    pc, _ = child(tmp_path, "c", t, lambda k, w: w + 0.002 * torch.randn_like(w))
    assert not lineage(str(tmp_path / "a"), pc)["delta_class"]["requant"]["requantised"]


def test_frozen_set_and_partial_finetune(tmp_path):
    t = mk(tmp_path / "a")
    pb, _ = child(tmp_path, "b", t, lambda k, w: w if ("embed_tokens" in k or ".layers.0." in k or k.startswith("model.layers.0.")) else w + 0.01 * torch.randn_like(w))
    dc = lineage(str(tmp_path / "a"), pb)["delta_class"]; fz = dc["frozen"]
    assert dc["delta_kind"] == "partial_finetune" and fz["frozen_layers"] == [0] and "embed_in" in fz["frozen_components"]
    assert "attention" in fz["trained_components"] and 0 < fz["frozen_param_share"] < 1
    assert "embeddings" in fz["recipe_guess"] and "layers 0 frozen" in fz["recipe_guess"]


def test_lora_merged_recipe(tmp_path):
    t = mk(tmp_path / "a"); g = torch.Generator().manual_seed(3)

    def fn(k, w):
        if k.endswith(("q_proj.weight", "v_proj.weight")): return w + torch.randn(32, 2, generator=g) @ torch.randn(2, 32, generator=g) * 0.05
        return w
    pb, _ = child(tmp_path, "b", t, fn)
    dc = lineage(str(tmp_path / "a"), pb)["delta_class"]
    assert dc["delta_kind"] == "lora_merged" and dc["frozen"]["lowrank_modules"] == ["q_proj", "v_proj"]
    assert "LoRA-like low-rank update on q_proj,v_proj" in dc["frozen"]["recipe_guess"] and "embeddings" in dc["frozen"]["recipe_guess"]


def test_identical_and_unrelated_kinds(tmp_path):
    mk(tmp_path / "a", 0); mk(tmp_path / "b", 0); mk(tmp_path / "c", 99)
    assert lineage(str(tmp_path / "a"), str(tmp_path / "b"))["delta_class"]["delta_kind"] == "identical"
    assert lineage(str(tmp_path / "a"), str(tmp_path / "c"))["delta_class"]["delta_kind"] == "unrelated"


# ---------------------------------------------------------------- 87 invariant fingerprint
def _rotate_permute(t, seed=7):
    g = torch.Generator().manual_seed(seed); d = 32
    Q = torch.linalg.qr(torch.randn(d, d, generator=g))[0]; perm = torch.randperm(64, generator=g); out = {}
    for k, w in t.items():
        if k.endswith("embed_tokens.weight"): out[k] = w @ Q
        elif k.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight")): out[k] = w @ Q
        elif k.endswith(("gate_proj.weight", "up_proj.weight")): out[k] = (w @ Q)[perm]
        elif k.endswith("o_proj.weight"): out[k] = Q.T @ w
        elif k.endswith("down_proj.weight"): out[k] = (Q.T @ w)[:, perm]
        else: out[k] = w
    return out


def test_invariant_fingerprint_rotated_permuted(tmp_path):
    t = mk(tmp_path / "a"); pb = save(tmp_path / "b", _rotate_permute(t), **CFG)
    res = lineage(str(tmp_path / "a"), pb); inv = res["invariant_fingerprint"]
    assert abs(res["summary"]["median_tensor_cos"]) < 0.2 and "unrelated" in res["summary"]["verdict"]
    assert inv["invariant_spectrum_corr_mean"] > 0.99 and inv["vocab_gram_corr"] > 0.99 and inv["hidden_lineage"] is True
    mk(tmp_path / "c", 99)
    ind = lineage(str(tmp_path / "a"), str(tmp_path / "c"))["invariant_fingerprint"]
    assert abs(ind["invariant_spectrum_corr_mean"]) < 0.3 and abs(ind["vocab_gram_corr"]) < 0.2 and ind["hidden_lineage"] is False


def test_vocab_gram_different_widths():
    g = torch.Generator().manual_seed(0); E = torch.randn(200, 32, generator=g)
    Q = torch.linalg.qr(torch.randn(48, 48, generator=g))[0]; E2 = torch.cat([E, torch.zeros(200, 16)], 1) @ Q * 3.0
    c, n = st.vocab_gram_corr(E, E2, 200); assert c > 0.999 and n == 200
    c0, _ = st.vocab_gram_corr(E, torch.randn(200, 48, generator=g), 200); assert abs(c0) < 0.1


# ---------------------------------------------------------------- 79 fake precision
def _static(tmp, t, sections, tok=None, **cfg):
    p = save(tmp, t, **{**CFG, **cfg}); res = st.cmd_static(ck.Source(p), A(sections=sections, tokenizer=tok)); json.dumps(res, allow_nan=False); return res


def test_fake_precision(tmp_path):
    g = torch.Generator().manual_seed(0)
    mats = lambda f: {"model.layers.0.mlp.up_proj.weight": f(torch.randn(64, 64, generator=g) * 0.05), "model.embed_tokens.weight": f(torch.randn(100, 32, generator=g))}
    r1 = _static(tmp_path / "bf", mats(lambda w: w.bfloat16().float()), "fake_precision")["fake_precision"]
    assert r1["true_precision"] == "bf16" and r1["fake_precision"] is True and r1["wasted_bytes"] > 0
    t = list(r1["tensors"].values())[0]; assert t["low16_zero"] > 0.99 and t["bf16_exact"] == 1.0
    r2 = _static(tmp_path / "fp", mats(lambda w: w), "fake_precision")["fake_precision"]
    assert r2["true_precision"] == "fp32" and r2["fake_precision"] is False and r2["wasted_bytes"] == 0
    r3 = _static(tmp_path / "h", mats(lambda w: w.half().float()), "fake_precision")["fake_precision"]
    assert r3["true_precision"] == "fp16" and r3["fake_precision"] is True
    r4 = _static(tmp_path / "i4", mats(lambda w: (w / (w.abs().max() / 7)).round() * (w.abs().max() / 7)), "fake_precision")["fake_precision"]
    assert r4["true_precision"] == "int4-grid" and r4["fake_precision"] is True
    def tern(w):
        sc = w.abs().mean(1, keepdim=True); return torch.sign(torch.randn_like(w)) * (torch.rand_like(w) < 0.6).float() * sc
    r5 = _static(tmp_path / "t", {"model.layers.0.mlp.up_proj.weight": tern(torch.randn(64, 64, generator=g))}, "fake_precision")["fake_precision"]
    assert r5["true_precision"] == "ternary" and r5["fake_precision"] is True
    r6 = _static(tmp_path / "b16", {"model.layers.0.mlp.up_proj.weight": (torch.randn(64, 64, generator=g) * 0.05).bfloat16()}, "fake_precision")["fake_precision"]
    assert r6["true_precision"] == "bf16" and r6["fake_precision"] is False


# ---------------------------------------------------------------- 80 init fossil
def test_init_fossil(tmp_path):
    g = torch.Generator().manual_seed(0)
    fresh = {"model.layers.0.mlp.up_proj.weight": torch.randn(64, 64, generator=g) * 0.02, "model.layers.1.mlp.up_proj.weight": torch.randn(64, 32, generator=g) * 0.02}
    res = _static(tmp_path / "f", fresh, "init_fossil", initializer_range=0.02)["init_fossil"]
    assert res["fossil_share_mean"] >= 0.95 and all(0.9 < v["sigma_over_init"] < 1.1 for v in res["tensors"].values())
    assert "dense_mlp" in res["fossil_share_by_component"]
    U = torch.linalg.qr(torch.randn(64, 16, generator=g))[0]; Vt = torch.linalg.qr(torch.randn(64, 16, generator=g))[0].T
    trained = {"model.layers.0.mlp.up_proj.weight": U @ torch.diag(torch.linspace(3, 1, 16)) @ Vt + torch.randn(64, 64, generator=g) * 0.02}
    res2 = _static(tmp_path / "t", trained, "init_fossil", initializer_range=0.02)["init_fossil"]
    assert res2["fossil_share_mean"] < 0.85 and 0.9 < list(res2["tensors"].values())[0]["sigma_over_init"] < 1.2


# ---------------------------------------------------------------- tokenizer + embedding fixture for 81, 82, 85, 86
def bl(s):
    inv = {b: c for c, b in st._byte_map().items()}; return "".join(inv[b] for b in s.encode("utf-8"))


def latin(i): return "Ġ" + "".join(chr(97 + (i // 26 ** j) % 26) for j in range(3))


GROUPS = [("Latin", 0, 200), ("Cyrillic", 200, 300), ("digits", 300, 350), ("Kana", 350, 400), ("CJK", 400, 450), ("punctuation", 450, 512)]


def make_tok(path):
    vocab = {}; merges = []
    for i in range(0, 200): vocab[latin(i)] = i; merges.append([latin(i)[:-1], latin(i)[-1]])
    for i in range(200, 300): vocab[bl(chr(0x430 + i % 32) + chr(0x430 + (i // 32) % 32) + "а")] = i
    for i in range(300, 350): vocab["Ġ" + str(1990 + i - 300 + 0)] = i                       # years 1990..2039 as single tokens
    for i in range(350, 400): vocab[bl(chr(0x30A1 + i - 350))] = i
    for i in range(400, 450): vocab[bl(chr(0x4E00 + i - 400))] = i
    for i in range(450, 512): vocab[bl(chr(0x2200 + i - 450))] = i                                  # math symbols = punctuation/symbol class
    json.dump(dict(model=dict(type="BPE", vocab=vocab, merges=merges), decoder=dict(type="ByteLevel"), pre_tokenizer=dict(type="ByteLevel")), open(path, "w"))
    return str(path)


def test_tokenizer_and_scripts():
    s = st.script_of
    assert (s("hello"), s("привет"), s("中文"), s("ال"), s("नम"), s("αβ"), s("אב"), s("กข"),
            s("한글"), s("ひら"), s("カナ"), s("2024"), s("!?"), s("  ")) == ("Latin", "Cyrillic", "CJK", "Arabic", "Devanagari", "Greek", "Hebrew", "Thai",
                                                                                              "Hangul", "Kana", "Kana", "digits", "punctuation", "other")


def tok_model(tmp, V=512, d=32, untied=True, seed=0):
    os.makedirs(tmp, exist_ok=True); tokp = make_tok(tmp / "tokenizer.json"); g = torch.Generator().manual_seed(seed)
    E = torch.randn(V, d, generator=g); t = {"model.embed_tokens.weight": E}
    return t, tokp, g


def test_script_trainedness(tmp_path):
    t, tokp, g = tok_model(tmp_path / "m"); E = t["model.embed_tokens.weight"]
    cen = torch.randn(32, generator=g); E[200:300] = cen * 0.01 + 0.0005 * torch.randn(100, 32, generator=g)      # untrained Cyrillic cluster
    res = _static(tmp_path / "m", t, "script_trained", tok=tokp)["script_trained"]
    ps = res["per_script"]
    assert ps["Cyrillic"]["untrained_share"] > 0.9 and ps["Latin"]["untrained_share"] < 0.05 and ps["Latin"]["tokens"] == 200
    assert "Latin" in res["scripts_trained"] and "Cyrillic" not in res["scripts_trained"] and "CJK" in res["scripts_trained"]
    assert ps["digits"]["tokens"] == 50 and ps["Kana"]["tokens"] == 50 and ps["punctuation"]["tokens"] == 62


# ---------------------------------------------------------------- 82 frequency
def test_frequency_recovery(tmp_path):
    t, tokp, g = tok_model(tmp_path / "m"); E = t["model.embed_tokens.weight"]; V, d = E.shape
    m = torch.randn(d, generator=g); m /= m.norm(); U = torch.randn(V, d, generator=g) * 0.1; i = torch.arange(V).float()
    fr = torch.where(i < 200, (200 - i) / 50.0, torch.zeros(V))                                 # Latin ids: merge rank = id, lower = more frequent
    E *= 0.3; E += m * 0 ; E *= (1 + fr[:, None] / 2)
    U += fr[:, None] * m
    for y in range(1990, 2040):                                                                    # years: strong up to 2023, weak afterwards
        U[300 + y - 1990] += m * (1 + (y - 1990) / 33 * 4 + (3 if y == 2023 else 0) if y <= 2023 else 0.2)
    t["lm_head.weight"] = U
    res = _static(tmp_path / "m", t, "frequency_recovery", tok=tokp)["frequency_recovery"]
    assert res["calibrated"] is False and res["tokenizer_proxy"] == "bpe_merge_rank"
    assert res["spearman_norm_vs_unembed_proj"] > 0.3 and res["spearman_norm_vs_proxy"] > 0.8 and res["spearman_unembed_proj_vs_proxy"] > 0.8
    assert res["year_peak"] == 2023 and res["year_last_strong"] == 2023 and res["years_found"] == 41
    # no tokenizer.json at all -> years null
    p2 = save(tmp_path / "n", {k: v for k, v in t.items()}, **CFG); r2 = st.cmd_static(ck.Source(p2), A(sections="frequency_recovery"))["frequency_recovery"]
    assert r2["years"] is None and r2["spearman_norm_vs_unembed_proj"] > 0.3


# ---------------------------------------------------------------- 83 positions
def test_trained_positions(tmp_path):
    g = torch.Generator().manual_seed(0); P = torch.zeros(128, 32); P[0] = torch.randn(32, generator=g)
    for k in range(1, 80): P[k] = 0.97 * P[k - 1] + 0.1 * torch.randn(32, generator=g)
    P[80:] = torch.randn(48, 32, generator=g) * 0.2
    t = {"transformer.wpe.weight": P, "transformer.wte.weight": torch.randn(100, 32, generator=g)}
    res = _static(tmp_path / "g", t, "position_embeddings", n_positions=128)["position_embeddings"]
    assert abs(res["trained_positions"] - 80) <= 2 and res["declared_max_positions"] == 128 and res["untrained_tail"] >= 46
    t["transformer.wpe.weight"] = torch.cumsum(torch.randn(128, 32, generator=g) * 0.1, 0)
    assert _static(tmp_path / "g2", t, "position_embeddings", n_positions=128)["position_embeddings"]["trained_positions"] == 128
    assert _static(tmp_path / "r", {"model.embed_tokens.weight": torch.randn(100, 32, generator=g)}, "position_embeddings")["position_embeddings"] is None


# ---------------------------------------------------------------- 84 RoPE bands
def _qk_model(tmp, pairs_q, layout):
    """4 heads (hd=8, 4 frequency pairs), 2 kv heads; energy only in the given pair indices."""
    g = torch.Generator().manual_seed(0); d = 32; rows = []
    for p in pairs_q: rows += [2 * p, 2 * p + 1] if layout == "interleaved" else [p, p + 4]
    def mat(nh):
        W = torch.randn(nh, 8, d, generator=g) * 0.001
        W[:, rows, :] += torch.randn(nh, len(rows), d, generator=g); return W.reshape(nh * 8, d)
    t = {"model.embed_tokens.weight": torch.randn(100, d, generator=g)}
    for l in range(2): t[f"model.layers.{l}.self_attn.q_proj.weight"] = mat(4); t[f"model.layers.{l}.self_attn.k_proj.weight"] = mat(2)
    return save(tmp, t, hidden_size=d, num_attention_heads=4, num_key_value_heads=2, head_dim=8, rope_theta=10000.0, model_type="llama")


def test_rope_band_usage(tmp_path):
    for layout in ("interleaved", "half"):
        res = st.sec_rope(ck.Source(_qk_model(tmp_path / f"hi_{layout}", [0], layout)), dict(rope_layout=layout))
        assert res["layout_assumed"] == layout and res["n_heads"] == 8 and res["positional_heads"] == 8 and res["positional_share"] == 1.0
        assert res["com_mean"] < 0.1 and res["low_band_energy_share"] < 0.05 and res["n_freq_bands"] == 4
        lo = st.sec_rope(ck.Source(_qk_model(tmp_path / f"lo_{layout}", [3], layout)), dict(rope_layout=layout))
        assert lo["semantic_heads"] == 8 and lo["com_mean"] > 0.9 and lo["low_band_energy_share"] > 0.95
    # wrong layout assumption is visibly different: energy in pair 0 of interleaved layout read as half-split lands in pairs 0 and 1
    auto = st.sec_rope(ck.Source(_qk_model(tmp_path / "au", [0], "half")), dict(rope_layout="auto"))
    assert auto["layout_assumed"] == "half" and "auto" in auto["layout_reason"]
    assert st.sec_rope(ck.Source(save(tmp_path / "gpt", {"transformer.wpe.weight": torch.randn(16, 32), "transformer.wte.weight": torch.randn(100, 32)}, n_embd=32, n_positions=16)), dict()) is None


# ---------------------------------------------------------------- 85 neuron-to-vocab, OV circuits
def test_neuron_to_vocab_and_ov(tmp_path):
    t, tokp, g = tok_model(tmp_path / "m"); V, d = t["model.embed_tokens.weight"].shape; E = t["model.embed_tokens.weight"]
    cdir = torch.randn(d, generator=g); cdir /= cdir.norm(); U = torch.randn(V, d, generator=g) * 0.3; U[200:300] = cdir * 3 + torch.randn(100, d, generator=g) * 0.1
    t["lm_head.weight"] = U
    for l in range(3):
        p = f"model.layers.{l}."; t[p + "mlp.down_proj.weight"] = torch.randn(d, 64, generator=g) * 0.05; t[p + "mlp.down_proj.weight"][:, :10] = cdir[:, None] * torch.rand(10, generator=g)[None, :] * 2 + 0.5 * cdir[:, None]
        Vm = torch.randn(d, d, generator=g) * 0.1; t[p + "self_attn.v_proj.weight"] = Vm
        t[p + "self_attn.o_proj.weight"] = torch.cat([Vm[h * 8:(h + 1) * 8].T for h in range(4)], 1)   # OV = V^T V per head: positive semidefinite
    t["model.norm.weight"] = torch.ones(d)
    res = _static(tmp_path / "m", t, "neuron_to_vocab", tok=tokp)["neuron_to_vocab"]
    assert sorted(res["per_layer"]) == ["0", "1", "2"]
    l0 = res["per_layer"]["0"]; assert l0["class_census"].get("Cyrillic", 0) >= 10 and l0["monosemantic_share"] >= 10 / 64 - 1e-6 and l0["n_neurons"] == 64
    assert res["monosemantic_share"] > 0.1 and res["bigram_direct"]["n_tokens"] == 512 and 0.0 <= res["bigram_direct"]["self_map_share"] <= 1.0
    heads = l0["ov_heads"]; assert len(heads) == 4 and all(len(h["writes"]) == 10 for h in heads)
    # embeddings are untied from U here, so give OV a genuine copy circuit: U = E
    t2 = dict(t); t2["lm_head.weight"] = E.clone()
    r2 = _static(tmp_path / "m2", t2, "neuron_to_vocab", tok=tokp)["neuron_to_vocab"]
    assert all(h["copy_score"] > 0.99 and h["copy_trace"] > 0 for h in r2["per_layer"]["1"]["ov_heads"]) and r2["ov_copy_head_share"] == 1.0
    t3 = dict(t2)
    for l in range(3): t3[f"model.layers.{l}.self_attn.o_proj.weight"] = -t2[f"model.layers.{l}.self_attn.o_proj.weight"]
    r3 = _static(tmp_path / "m3", t3, "neuron_to_vocab", tok=tokp)["neuron_to_vocab"]
    assert all(h["copy_score"] < -0.99 for h in r3["per_layer"]["1"]["ov_heads"]) and r3["ov_copy_head_share"] == 0.0
    # without a tokenizer only counts are reported
    os.remove(tmp_path / "m3" / "tokenizer.json") if (tmp_path / "m3" / "tokenizer.json").exists() else None
    r4 = _static(tmp_path / "m4", t3, "neuron_to_vocab")["neuron_to_vocab"]
    assert r4["tokenizer"] is False and r4["monosemantic_share"] is None and r4["per_layer"]["0"]["n_neurons"] == 64


# ---------------------------------------------------------------- 86 static routing
def test_static_expert_routing(tmp_path):
    g = torch.Generator().manual_seed(0); d = 32; os.makedirs(tmp_path / "m"); tokp = make_tok(tmp_path / "m" / "tokenizer.json")
    D = torch.linalg.qr(torch.randn(d, 4, generator=g))[0].T                                         # 4 orthonormal directions
    grp = torch.full((512,), 3); grp[:200] = 0; grp[200:300] = 1; grp[350:400] = 2
    E = D[grp] * 3 + torch.randn(512, d, generator=g) * 0.3
    t = {"model.embed_tokens.weight": E}
    for l in range(3):
        t[f"model.layers.{l}.mlp.gate.weight"] = D.clone(); t[f"model.layers.{l}.post_attention_layernorm.weight"] = torch.ones(d)
    res = _static(tmp_path / "m", t, "static_routing", tok=tokp)["static_routing"]
    assert res["approximation"] == "layer-0 embeddings, no context" and res["layers"] == [0, 1, 2]
    p = res["per_layer"]["0"]; assert p["n_experts"] == 4 and abs(p["load_share"][0] - 200 / 512) < 0.01 and p["specialised_experts"] == 3
    dom = {x["expert"]: x["dominant"] for x in p["dominant_class"]}
    assert dom[0] == "Latin" and dom[1] == "Cyrillic" and dom[2] == "Kana"
    ent = -sum(x * math.log(x) for x in (200 / 512, 100 / 512, 50 / 512, 162 / 512)) / math.log(4)
    assert abs(res["static_load_entropy_norm"] - ent) < 0.01 and res["specialised_experts"] == 3
    assert _static(tmp_path / "dense", {"model.embed_tokens.weight": E}, "static_routing")["static_routing"] is None


def test_static_cli_end_to_end(tmp_path):
    mk(tmp_path / "m"); out = tmp_path / "o"
    ck.main(["static", str(tmp_path / "m"), "--out", str(out) + "/", "--max-dim", "64"])
    j = json.load(open(next(out.glob("*.static.json"))))
    assert j["cmd"] == "static" and j["fake_precision"]["true_precision"] == "fp32" and "init_fossil" in j and "rope_bands" in j and j["static_routing"] is None
    mk(tmp_path / "b", 99); ck.main(["lineage", str(tmp_path / "m"), str(tmp_path / "b"), "--out", str(out) + "/", "--max-dim", "64"])
    l = json.load(open(next(out.glob("*.lineage.json")))); assert l["delta_class"]["delta_kind"] == "unrelated" and "vocab_gram_corr" in l["invariant_fingerprint"]
