"""Run the installed vLLM layer loops on CPU with small, deterministic stand-ins.

No vLLM model import or GPU kernel is needed. Only the named Python methods
from the pinned local installation are compiled here. Kernel math is simulated.
"""
import ast
import importlib.metadata as metadata
import unittest
from types import SimpleNamespace as NS

import torch
from torch import nn

from ced_worker import CONFIGS, IDENTITY, REBUILD, Route


def read_methods():
    pkg = metadata.distribution("vllm")
    assert pkg.version == "0.35.0"
    path = pkg.locate_file("vllm/models/deepseek_v41/nvidia/model.py")
    source = path.read_text()
    required = {"DeepseekV4DecoderLayer": ["forward"],
                "DeepseekV4Model": ["_run_layers", "_collapse"]}
    ns = dict(torch=torch, mhc_shifted_post_pre=shift, mhc_post_tilelang=post,
              boundary_all_reduce=lambda x: x, mhc_pre_delayed_tilelang=initial,
              hc_expand=lambda x, k: x[:, None, :].repeat(1, k, 1))
    for cls in ast.parse(source).body:
        if isinstance(cls, ast.ClassDef) and cls.name in required:
            for attr in cls.body:
                if isinstance(attr, ast.FunctionDef) and attr.name in required[cls.name]:
                    assert not attr.decorator_list
                    exec(compile("from __future__ import annotations\n" +
                                 ast.get_source_segment(source, attr), str(path), "exec"), ns)
    return ns


def merge(x, mix):
    return (x * mix.unsqueeze(-1)).sum(1)


def post(x, residual, coeff, carry):
    return residual * carry + x.unsqueeze(1) * coeff


def coefficients(x, fn):
    k = torch.arange(1, 5, dtype=x.dtype).reshape(1, 4)
    return (k[:, :, None] * 0.016, 0.99, (k * fn).softmax(1).expand(len(x), -1))


def initial(residual, fn, *args, x, norm_weight, **kw):
    a, b, pre = coefficients(residual, fn)
    return a, b, x * norm_weight, pre


def shift(x, residual, post_mix, res_mix, fn, *args, pre_mix, norm_weight, **kw):
    if isinstance(x, tuple):
        (x,) = x
    y = post(x, residual, post_mix, res_mix)
    a, b, pre = coefficients(y, fn)
    return y, a, b, merge(y, pre_mix) * norm_weight, pre, None


def norm(weight):
    result = nn.Linear(1, 1, bias=False)
    result.weight.data.fill_(weight)
    result.variance_epsilon = 1e-20
    return result


class FFN(nn.Module):
    def __init__(self, i):
        super().__init__()
        self.i = i
        cfg = NS(defer_moe_finalize_max_num_tokens=16 if i < 39 else 0)
        cfg.limit_deferred_moe_finalize = lambda n: setattr(cfg, "defer_moe_finalize_max_num_tokens", n)
        self.experts = NS(moe_config=cfg)

    def defers_finalize(self, n):
        return n <= self.experts.moe_config.defer_moe_finalize_max_num_tokens

    def forward(self, x, *args):
        return torch.tanh(x) + self.i * 0.03

    def forward_unfinalized(self, x, *args):
        return (self.forward(x),)


class Attention(nn.Module):
    def __init__(self, i, trace):
        super().__init__()
        self.i, self.trace = i, trace
        if i == 20:
            self.compress_ratio = 1
            self.indexer = NS(owns_k=True)
            self.compressor = NS(fused_wkv_wgate=nn.Identity())

    def forward(self, positions, x, other):
        self.trace.append(self.i)
        if self.i == 20:
            self.local = x.clone()
            self.global_in = self.compressor.fused_wkv_wgate(x)
            return 0.3 * x + self.global_in
        return 0.3 * x


class Block(nn.Module):
    def __init__(self, i, trace, methods, fused):
        super().__init__()
        self.mhc_stream = self.engram = None
        self.ampere_mhc = self.use_sequence_parallel = False
        self.fuse_mhc_all_reduce = fused
        self.hc_mult = 4
        self.hc_attn_fn = self.hc_attn_fn_broadcast = torch.tensor(-0.01 * (i + 1))
        self.hc_ffn_fn = torch.tensor(0.02 * (i + 1))
        self.hc_attn_scale = self.hc_attn_base = self.hc_ffn_scale = self.hc_ffn_base = None
        self.hc_sinkhorn_iters = self.hc_post_alpha = self.hc_eps = self.rms_norm_eps = None
        self.hc_attn_boundary_weight = self.hc_ffn_boundary_weight = None
        self.attn_norm = norm(1.0 + 0.01 * i)
        self.ffn_norm = norm(0.8)
        self.attn = Attention(i, trace)
        self.ffn = FFN(i)


class Backbone(nn.Module):
    def __init__(self, methods, fused):
        super().__init__()
        self.start_layer, self.end_layer, self.decoder_replay_start = 0, 40, 40
        self.decoder_replay_layers = self._mtp_hidden_buffer = None
        self.use_sequence_parallel = False
        self.aux_hidden_state_layers = ()
        self.fuse_mhc_all_reduce = fused
        self.config = NS(kv_source_layer_ids=[2, 8, 14, 20])
        self.trace = []
        self.layers = nn.ModuleList(Block(i, self.trace, methods, fused) for i in range(40))
        self._mega_gate_metadata = lambda _: None

    def forward(self, x):
        self.trace.clear()
        s = self._run_layers(range(40), x, torch.arange(len(x)), None,
                             None, None, None, None, {})
        return merge(self._collapse(*s[:4], {}, len(x)), s[4])


def reference(x, encoder, depth):
    """Direct recurrence with no delayed post-mix, no vLLM callbacks."""
    state = x[:, None, :].repeat(1, 4, 1)
    weights = torch.arange(1, 5, dtype=x.dtype)
    mix = torch.tensor([[1., 0., 0., 0.]])
    def reduce(h, w):
        return (h * w.unsqueeze(-1)).sum(1)
    for i in range(depth):
        if i == encoder:
            source = reduce(state, mix) * 1.2
        a = reduce(state, mix) * (1 + 0.01 * i)
        y = 0.3 * a
        if i == 20:
            local = a
            y = y + source
        state = 0.99 * state + 0.016 * weights[None, :, None] * y[:, None]
        z = reduce(state, (-0.01 * (i+1) * weights).softmax(0)[None]) * 0.8
        state = 0.99 * state + 0.016 * weights[None, :, None] * (z.tanh() + i * 0.03)[:, None]
        mix = (0.02 * (i+1) * weights).softmax(0)[None]
    return local, source, reduce(state, mix)


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.methods = read_methods()
        Block.forward = cls.methods["forward"]
        Backbone._run_layers = cls.methods["_run_layers"]
        Backbone._collapse = cls.methods["_collapse"]

    @torch.inference_mode()
    def test_packed_and_single(self):
        for fused in [True, False]:
            model = Backbone(self.methods, fused)
            route = Route(model, merge)
            for name in [*CONFIGS, IDENTITY, REBUILD, "E5_D20", "E20_D5", "E20_D20"]:
                route.select(name, audit=True)
                e, d = CONFIGS.get(name, (20, 20))
                for n in (32, 1, 3):
                    x = torch.linspace(-0.7, 0.8, n).view(n, 1)
                    actual = model(x)
                    local, source, final = reference(x, e, 20 + d)
                    attn = model.layers[20].attn
                    torch.testing.assert_close(attn.local, local)
                    torch.testing.assert_close(attn.global_in, source)
                    torch.testing.assert_close(actual, final)
                    self.assertEqual(model.trace, list(range(20 + d)))
                counts = route.report()
                self.assertEqual(counts["terminal"], 3)
                self.assertEqual(counts["single"], 1)
                self.assertEqual(counts["writes"], 3 if route.replace else 0)
                self.assertIsNone(route.source)
            self.assertTrue(model.layers[24].ffn.defers_finalize(1))
            self.assertNotIn("forward", vars(model.layers[5]))
            self.assertFalse(model.layers[20].attn.compressor.fused_wkv_wgate._forward_pre_hooks)

    def test_missing_projection_and_bad_config(self):
        model = Backbone(self.methods, False)
        route = Route(model, merge)
        with self.assertRaises(RuntimeError):
            route.select("E5_D5")
        route.select("E5_D20")
        model.layers[20].attn.compressor.fused_wkv_wgate = nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "bypassed"):
            model(torch.ones(1, 1))
        self.assertIsNone(route.source)


if __name__ == "__main__":
    unittest.main()
