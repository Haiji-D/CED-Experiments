"""Weight I/O settings for the two CED vLLM entry points."""


def engine_options(args, env):
    from vllm.engine.arg_utils import EngineArgs

    strategy = env["SAFETENSORS_LOAD_STRATEGY"].strip().lower()
    if strategy not in ("prefetch", "auto", "lazy"):
        raise ValueError("SAFETENSORS_LOAD_STRATEGY must be prefetch, auto or lazy")
    threads, block_mib = int(env["PREFETCH_THREADS"]), int(env["PREFETCH_BLOCK_MIB"])
    if min(threads, block_mib) < 1:
        raise ValueError("PREFETCH_THREADS and PREFETCH_BLOCK_MIB must be positive")
    runtime = dict(args, safetensors_load_strategy=None if strategy == "auto" else strategy,
                   safetensors_prefetch_num_threads=threads,
                   safetensors_prefetch_block_size=block_mib * 1024**2)
    # Exercise the same load-config conversion on the offline check path.
    config = EngineArgs(**runtime).create_load_config()
    print("CHECKPOINT_IO", f"strategy={config.safetensors_load_strategy or 'auto'}",
          f"threads_per_rank={config.safetensors_prefetch_num_threads}",
          f"block_bytes={config.safetensors_prefetch_block_size}", flush=True)
    return runtime


# Only this exact I/O-only revision can resume the pre-prefetch pilot.
# Keep rejecting changes to model code, questions, scoring or generation.
_BEFORE = {
    "layers.py": "c48cb03d879150bee9ecbc7506a0113a4789cf98e8869570df482ee348081534",
    "speed.py": "0f5cbc751f4c25d32026a7d18d71762cf8b84367305c848bff68cc841ab756d2",
}
_AFTER = {
    "layers.py": "66462cf9e41c9b3825ca9b52337a8a56f19e8eb099eb6b6832f44b6c8af69e36",
    "speed.py": "a342f519b80e149f90f626f90030a7d5ad82ff182e25dc5a1b256f3435754d1e",
}


def compatible_settings(previous, current):
    if previous == current:
        return True
    files = current["files"]
    if not all(files.get(k) == sha for k, sha in _AFTER.items()):
        return False
    return previous == dict(current, files={**files, **_BEFORE})
