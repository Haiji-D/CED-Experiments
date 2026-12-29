"""Runtime-only CED interventions for vLLM 0.35.0, NVIDIA, TP4, eager.

Each worker owns one adapter. Switch only between completed LLM.generate calls.
The weight objects, model config and the installed package are never rewritten.
"""
from types import FunctionType, MethodType

CONFIGS = {
    "E20_D20": (20, 20), "E5_D20": (5, 20), "E10_D20": (10, 20),
    "E15_D20": (15, 20), "E20_D10": (20, 10), "E20_D15": (20, 15),
    "E20_D5": (20, 5),
}
IDENTITY = "E20_D20_reinject"
REBUILD = "E20_D20_rebuild"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


class Route:
    """Own only the current packed forward's replacement and per-mode counters."""

    def __init__(self, model, collapse):
        self.model = model
        self.collapse = collapse
        self.d1 = model.layers[20]
        require(len(model.layers) == model.end_layer == model.decoder_replay_start == 40
                and model.start_layer == 0, "Expected 40 local layers and no replay")
        require(not model.use_sequence_parallel and model.decoder_replay_layers is None
                and not model.aux_hidden_state_layers and model._mtp_hidden_buffer is None,
                "Unsupported SP, replay, auxiliary outputs or speculative path")
        require(list(model.config.kv_source_layer_ids) == [2, 8, 14, 20]
                and self.d1.attn.compress_ratio == 1 and self.d1.attn.indexer.owns_k,
                "Expected the 1017 D1 global KV and index-key source")
        self.projection = self.d1.attn.compressor.fused_wkv_wgate
        self.native_run = model._run_layers
        self.active = False
        self.undo = []
        model._run_layers = self._run_layers
        self.select("E20_D20")

    def clear(self):
        require(not self.active, "Cannot switch while processing tokens")
        for restore in reversed(self.undo):
            restore()
        self.undo.clear()
        self.source = self.original = self.shadow = None

    def select(self, name, audit=False):
        require(name in CONFIGS or name in (IDENTITY, REBUILD), f"Unknown configuration {name}")
        self.clear()
        self.name = name
        self.audit = audit
        self.encoder, self.decoder = CONFIGS.get(name, (20, 20))
        self.depth = 20 + self.decoder
        self.replace = self.encoder != 20 or name in (IDENTITY, REBUILD)
        self.stats = dict(config=name, depth=self.depth, source=self.encoder,
                          calls=0, rows=0, single=0, writes=0, terminal=0)
        self.errors = []
        if self.depth < 40 and self.model.fuse_mhc_all_reduce:
            # In this version, a Marlin expert can defer the sum to the next
            # layer. The exit has no successor. Finalize the sum here and let
            # the original model._collapse do the TP reduction and post-mix.
            ffn = self.model.layers[self.depth - 1].ffn
            if ffn.defers_finalize(1):
                cfg = ffn.experts.moe_config
                previous = cfg.defer_moe_finalize_max_num_tokens
                self.undo.append(lambda: setattr(cfg, "defer_moe_finalize_max_num_tokens", previous))
                cfg.limit_deferred_moe_finalize(0)
                require(not ffn.defers_finalize(1), "Exit layer still defers its experts")
        if self.replace:
            self._tap_post()
            self.undo.append(self.projection.register_forward_pre_hook(self._replace_input).remove)
        if audit:
            self.undo.append(self.model.layers[self.depth - 1].register_forward_hook(
                self._terminal).remove)
            if self.depth < 40:
                self.undo.append(self.model.layers[self.depth].register_forward_pre_hook(
                    self._past_exit).remove)
        return dict(self.stats)

    def _tap_post(self):
        # Zero-based block k completes one-based block k's FFN post-mix.
        # Scope the interception to that *instance* only. The global module
        # namespace and all other layers keep the original fused kernel.
        successor = self.model.layers[self.encoder]
        require(successor.engram is None, "Cannot tap through an Engram boundary")
        orig = successor.forward.__func__
        symbol = "mhc_shifted_post_pre"
        require(symbol in orig.__code__.co_names, "vLLM mHC dispatch changed")
        kernel = orig.__globals__[symbol]

        def observe(*a, **kw):
            result = kernel(*a, **kw)
            if a[4] is successor.hc_attn_fn:
                require(self.active and self.source is None, "Duplicate or misplaced mHC tap")
                # result[0] is the completed four-stream representation. Use
                # the incoming FFN mix, never the successor's attention mix.
                h = self.collapse(result[0], kw["pre_mix"])
                normalized = self.d1.attn_norm(h)
                if self.name == IDENTITY:
                    # Re-feed the native fused value, separately measuring
                    # BF16 differences from the two-operation reconstruction.
                    self.source, self.shadow = result[3], normalized
                else:
                    self.source = normalized
            return result

        local = FunctionType(orig.__code__, dict(orig.__globals__, **{symbol: observe}),
                             orig.__name__, orig.__defaults__, orig.__closure__)
        local.__kwdefaults__ = orig.__kwdefaults__
        require("forward" not in vars(successor), "An external forward override is active")
        successor.forward = MethodType(local, successor)
        self.undo.append(lambda: delattr(successor, "forward"))

    def _replace_input(self, module, args):
        # vLLM calls only this projection for global KV. Its output also feeds
        # index K. Query, SWA KV and index weights still get the original x.
        (x,) = args
        h = self.source
        require(self.active and h is not None and self.original is None,
                "Global KV write without exactly one source")
        require(h.shape == x.shape and h.dtype == x.dtype and h.device == x.device,
                "Packed global KV source mismatch")
        self.original = x
        self.stats["writes"] += 1
        # Keep a strong reference until execute_in_parallel joins the streams.
        return (h,)

    def _terminal(self, layer, args, output):
        self.stats["terminal"] += 1

    @staticmethod
    def _past_exit(layer, args):
        raise RuntimeError("A decoder layer after the requested exit was executed")

    def _run_layers(self, layer_ids, hidden_states, positions, *args, **kwargs):
        import torch
        require(layer_ids == range(40) and not self.active,
                "Unexpected replay, split or nested forward")
        self.active = True
        try:
            state = self.native_run(range(self.depth), hidden_states, positions, *args, **kwargs)
            require(isinstance(state[0], torch.Tensor), "Unfinalized MoE at exit")
            n = positions.shape[0]
            if self.replace:
                require(self.original is not None and self.source.shape[0] == n,
                        "Global projection bypassed the tap")
                if self.audit:
                    # Only the tiny smoke pass computes diagnostics. No host
                    # barrier in the normal token loop.
                    h = self.source if self.shadow is None else self.shadow
                    ref = self.original.float()
                    self.errors.append(((h.float() - ref).norm() / ref.norm().clamp_min(1e-12)).detach())
            self.stats["calls"] += 1
            self.stats["rows"] += n
            self.stats["single"] += int(n == 1)
            return state
        finally:
            self.source = self.shadow = self.original = None
            self.active = False

    def report(self):
        import torch
        result = dict(self.stats)
        if self.errors:
            gap = torch.stack(self.errors).float().cpu()
            require(bool(gap.isfinite().all()), "Invalid KV-source diagnostics")
            result.update(relative_max=gap.max().item(), relative_mean=gap.mean().item())
        return result


class CedWorker:
    """vLLM worker_extension_cls methods are invoked by name on every TP rank."""

    def ced_select(self, name, audit=False):
        if not hasattr(self, "_ced_route"):
            from vllm.models.deepseek_v41.nvidia.model import DeepseekV4Model, hc_collapse_triton
            outer = self.get_model()
            lm = getattr(outer, "language_model", outer)
            require(isinstance(lm.model, DeepseekV4Model) and lm.specialized_decode is None,
                    "Expected native NVIDIA 1017 text backbone, standard decode")
            conf = self.vllm_config
            require(conf.model_config.enforce_eager and not conf.cache_config.enable_prefix_caching
                    and not conf.cache_config.swa_bounded_replay and conf.speculative_config is None
                    and not conf.parallel_config.use_ubatching,
                    "Use eager TP with prefix cache, microbatching and speculation off")
            self._ced_route = Route(lm.model, hc_collapse_triton)
        return self._ced_route.select(name, audit)

    def ced_report(self):
        return self._ced_route.report()
