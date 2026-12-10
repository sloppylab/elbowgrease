import sys, importlib.util
from pathlib import Path
import pytest, torch
from elbowgrease.model import GPT, Config

spec = importlib.util.spec_from_file_location("probe", Path(__file__).resolve().parent.parent / "scripts" / "probe.py")
probe = importlib.util.module_from_spec(spec); sys.modules["probe"] = probe; spec.loader.exec_module(probe)


class ByteTok:
    def encode(self, t):
        class R: ids = [b % 250 + 1 for b in t.encode()]
        return R
    def decode(self, ids): return "".join(chr(i + 31) for i in ids)


def make(n_exp=0):
    torch.manual_seed(0)
    c = Config(vocab=256, d=32, n_layer=3, n_head=2, n_kv=1, head_dim=16, ffn=48, ctx=128, n_exp=n_exp, topk=2)
    return probe.LM(GPT(c).float(), ByteTok(), "own", "cpu", torch.float32, "tiny", "-", "manual")


CATS = {"a": ["hello world, this is some text about nothing. " * 40], "b": ["def f(x):\n    return x + 1\n" * 40]}
A = probe.parser().parse_args(["all", "--model", "x", "--seq", "32", "--n", "2", "--attn-len", "32", "--window", "8", "--ctx-lens", "64", "96",
                               "--speed-len", "32", "--speed-new", "4", "--speed-reps", "1", "--group", "16", "--mem-len", "32"])


def test_dense_all_probes_run():
    lm = make()
    for name in ("speed", "ppl", "lens", "attn", "context", "calib", "quantdmg", "experts"):
        r = probe.PROBES[name](lm, A, CATS)
        assert isinstance(r, dict)
        assert (name == "experts") == (r.get("status") == "skipped")
        probe.summarize(name, r)


def test_quant_restores_weights_and_int4_hurts():
    lm = make(); before = [p.clone() for p in lm.m.parameters()]
    r = probe.probe_quantdmg(lm, A, CATS)
    assert all(torch.equal(a, b) for a, b in zip(before, lm.m.parameters()))
    assert r["schemes"]["int4_g16"]["ppl_ratio"] >= r["schemes"]["int8_perchannel"]["ppl_ratio"] - 1e-3


def test_moe_routing_stats():
    lm = make(n_exp=4); r = probe.probe_experts(lm, A, CATS)
    assert r["n_experts"] == 4 and len(r["layers"]) == 3
    for v in r["layers"].values(): assert abs(sum(v["load_frac"]) - 1) < 1e-2 and 0 <= v["norm_entropy"] <= 1.0001


def test_fake_quant_levels():
    w = torch.randn(8, 32); q = probe.fake_quant(w, 4, 16, 1)
    assert q.shape == w.shape and q.reshape(-1, 16).unique(dim=None).numel() > 0
    assert all(len(set(row.tolist())) <= 16 for row in q.reshape(-1, 16))


def test_attn_rows_sum_to_one_and_lens_last_layer_exact():
    lm = make(); ids = torch.randint(1, 250, (1, 20)); r = lm.forward(ids, hidden=True, attn=True)
    assert torch.allclose(r["attn"][0].sum(-1), torch.ones(1, 2, 20), atol=1e-4)
    assert torch.allclose(lm.lens_logits(r["hidden"][-1], True), r["logits"], atol=1e-5)
    assert torch.allclose(lm.forward(ids)["logits"], r["logits"], atol=1e-4)  # manual path == module path


def test_cka_identity_and_auc():
    x = torch.randn(50, 8); assert abs(probe.cka(x, x) - 1) < 1e-5
    assert probe.auc([2, 3], [0, 1]) == 1.0
