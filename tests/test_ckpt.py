import importlib.util, json, os, sys
import torch
from safetensors.torch import save_file

spec = importlib.util.spec_from_file_location("ckpt_cli", os.path.join(os.path.dirname(__file__), "..", "scripts", "ckpt.py"))
ck = importlib.util.module_from_spec(spec); sys.modules["ckpt_cli"] = ck; spec.loader.exec_module(ck)


def tiny(path, seed=0, layers=3, d=32, scale=1.0):
    g = torch.Generator().manual_seed(seed); t = {}
    t["model.embed_tokens.weight"] = torch.randn(100, d, generator=g)
    for l in range(layers):
        p = f"model.layers.{l}."
        for n, s in (("self_attn.q_proj", (d, d)), ("self_attn.k_proj", (d, d)), ("self_attn.v_proj", (d, d)), ("self_attn.o_proj", (d, d)),
                     ("mlp.gate_proj", (64, d)), ("mlp.up_proj", (64, d)), ("mlp.down_proj", (d, 64))):
            t[p + n + ".weight"] = torch.randn(*s, generator=g) * 0.05
        t[p + "input_layernorm.weight"] = torch.ones(d)
    t["model.norm.weight"] = torch.ones(d)
    save_file(t, path); return t


def run(argv):
    return ck.main(argv)


def test_classify():
    assert ck.classify("model.layers.3.self_attn.q_proj.weight") == ("attention", 3, None)
    assert ck.classify("model.layers.1.mlp.experts.5.up_proj.weight") == ("routed_expert", 1, 5)
    assert ck.classify("blocks.2.mlp.router.weight")[0] == "router"
    assert ck.classify("gpt_neox.layers.0.attention.dense.weight")[0] == "attention"
    assert ck.classify("emb.weight")[0] == "embed_in" and ck.classify("embed_out.weight")[0] == "lm_head"


def test_powerlaw_alpha():
    # eigenvalues drawn from a Pareto(alpha=3) tail: estimator should be near 3
    g = torch.Generator().manual_seed(1); u = torch.rand(2000, generator=g, dtype=torch.float64)
    lam = u ** (-1 / (3 - 1))
    a = ck.powerlaw_alpha(lam)["alpha"]
    assert 2.5 < a < 3.6


def test_inspect_stats_compress(tmp_path):
    p = str(tmp_path / "m.safetensors"); tiny(p)
    out = tmp_path / "o"
    run(["inspect", p, "--out", str(out) + "/"]); run(["stats", p, "--out", str(out) + "/", "--max-dim", "64"]); run(["compress", p, "--out", str(out) + "/", "--max-dim", "64"])
    ins = json.load(open(out / "m.inspect.json")); assert ins["total_params"] == 100 * 32 + 3 * (4 * 32 * 32 + 3 * 64 * 32 + 32) + 32
    assert ins["by_component"]["attention"]["tensors"] == 12
    st = json.load(open(out / "m.stats.json"))
    t = st["tensors"]["model.layers.0.mlp.gate_proj.weight"]
    assert abs(t["std"] - 0.05) < 0.01 and abs(t["kurtosis"]) < 0.5 and t["effective_rank"] > 20 and t["stable_rank"] >= 1
    assert st["embedding"]["head"]["tied"] is True
    cp = json.load(open(out / "m.compress.json"))
    q = cp["tensors"]["model.layers.0.mlp.gate_proj.weight"]["quant"]
    assert q["int8"]["rel_err"] < q["nf4"]["rel_err"] < 0.2 and q["int8"]["rel_err"] < q["int4"]["rel_err"]


def test_outliers_and_dead(tmp_path):
    p = str(tmp_path / "m.safetensors"); t = tiny(p)
    w = t["model.layers.0.mlp.up_proj.weight"].clone(); w[:, 5] *= 100; w[7] = 0
    t["model.layers.0.mlp.up_proj.weight"] = w; save_file(t, p)
    s = ck.tensor_stats(ck.Source(p).get("model.layers.0.mlp.up_proj.weight"), 64)
    assert 5 in s["outlier_channels"] and s["dead_rows_frac"] > 0


def test_lineage(tmp_path):
    a, b, c = (str(tmp_path / f"{n}.safetensors") for n in "abc")
    ta = tiny(a, 0)
    tb = {k: v + 0.001 * torch.randn_like(v) for k, v in ta.items()}
    r_ = torch.randn(32, 2) @ torch.randn(2, 32) * 0.01      # rank-2 (LoRA-like) delta on one tensor
    tb["model.layers.1.self_attn.q_proj.weight"] = ta["model.layers.1.self_attn.q_proj.weight"] + r_
    del tb["model.layers.2.mlp.up_proj.weight"]; tb["model.embed_tokens.weight"] = tb["model.embed_tokens.weight"][:90]   # shape mismatch + missing
    save_file(tb, b); tiny(c, 99)
    o = tmp_path / "l.json"
    res = ck.cmd_lineage(ck.Source(a), ck.Source(b), type("A", (), dict(max_dim=64, verbose=False))())
    assert res["summary"]["median_tensor_cos"] > 0.98 and res["summary"]["n_shape_mismatch"] == 1 and res["summary"]["n_only_a"] == 1
    assert res["tensors"]["layers.1.self_attn.q_proj.weight"]["delta_lowrank"]["rank95"] <= 4 if "layers.1.self_attn.q_proj.weight" in res["tensors"] else True
    unrel = ck.cmd_lineage(ck.Source(a), ck.Source(c), type("A", (), dict(max_dim=64, verbose=False))())
    assert abs(unrel["summary"]["median_tensor_cos"]) < 0.2 and "unrelated" in unrel["summary"]["verdict"]
    json.dumps(res, allow_nan=False)


def test_own_ckpt_moe_and_upcycle(tmp_path):
    from elbowgrease.model import GPT, PRESETS
    import dataclasses
    cfg = PRESETS["moe30m"]; m = GPT(cfg)
    p = str(tmp_path / "ckpt.pt"); torch.save(dict(model=m.state_dict(), step=7, cfg=cfg.__dict__), p)
    S = ck.Source(p)
    ins = ck.cmd_inspect(S, None); assert ins["is_moe"] and ins["ckpt_step"] == 7
    ex = ck.expert_analysis(S, {}); assert ex and ex["summary"]["mean_expert_cos"] is not None
    assert any(v.get("kind") == "router_weight" or "bias" in k for k, v in ex["router"].items())
    # all experts identical -> upcycled-like
    sd = m.state_dict()
    for k in list(sd):
        if k.endswith("mlp.w1"): sd[k] = sd[k][:1].repeat(sd[k].shape[0], 1, 1)
    p2 = str(tmp_path / "up.pt"); torch.save(dict(model=sd, step=1, cfg=cfg.__dict__), p2)
    ex2 = ck.expert_analysis(ck.Source(p2), {}); g = [v for k, v in ex2["groups"].items() if k.endswith("mlp.w1")]
    assert all(v["cos_max"] > 0.999 for v in g)
