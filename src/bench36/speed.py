"""Offline TP4 speed pilot for the unmodified E20/D20 baseline only."""
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from checkpoint_io import engine_options
from inputs import SIZES, prepare


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def run_batch(llm, params, rows, width):
    outputs = []
    started = perf_counter()
    for i in range(0, len(rows), width):
        batch = rows[i:i + width]
        prompts = [{"prompt_token_ids": row["prompt_token_ids"]} for row in batch]
        outputs.extend(llm.generate(prompts, params, use_tqdm=False))
    elapsed = perf_counter() - started
    records = []
    for row, result in zip(rows, outputs, strict=True):
        if list(result.prompt_token_ids) != row["prompt_token_ids"]:
            raise ValueError("Engine changed prompt ids: " + row["id"])
        (answer,) = result.outputs
        if answer.finish_reason not in ("length", "stop"):
            raise RuntimeError((row["id"], answer.finish_reason))
        records.append(dict(id=row["id"], ids=list(answer.token_ids),
                            finish=answer.finish_reason))
    return elapsed, records


def stats(rows, elapsed, tok, close, eos):
    # Completion = a clean stop AND a nonempty answer after </think>. No grading.
    n_done = 0
    for row in rows:
        ids = row["ids"]
        where = ids.index(close) if close in ids else None
        row["think_end"] = where
        after = [] if where is None else [i for i in ids[where + 1:] if i != eos]
        row["complete"] = row["finish"] == "stop" and bool(
            tok.decode(after, skip_special_tokens=True).strip())
        n_done += int(row["complete"])
    return dict(n=len(rows), seconds=round(elapsed, 3),
                output_tok_s=round(sum(len(r["ids"]) for r in rows) / elapsed, 2),
                avg_output=round(mean(len(r["ids"]) for r in rows), 1),
                truncated=sum(r["finish"] == "length" for r in rows),
                missing_close=sum(r["think_end"] is None for r in rows),
                complete=n_done, requests_min=round(len(rows) * 60 / elapsed, 3),
                complete_min=round(n_done * 60 / elapsed, 3))


def fixed_sweep(llm, mixed, count, limit, sides, sampling, root, summary, report):
    if not sides or sides[0] != 1 or any(w < 1 or count % w for w in sides) or count > len(mixed):
        raise ValueError("Invalid concurrency test widths or question count")
    fixed = sampling(limit, True)
    probe = mixed[:count]
    baseline = None
    for width in sides:
        run_batch(llm, sampling(min(8, limit), True), probe[:width], width)
        elapsed, rows = run_batch(llm, fixed, probe, width)
        if any(len(r["ids"]) != limit for r in rows):
            raise ValueError("Unexpected early stop in fixed-token test")
        if baseline is None:
            baseline = rows
            t1 = elapsed
        item = dict(width=width, n=count, seconds=round(elapsed, 3),
                    output_tok_s=round(count * limit / elapsed, 2),
                    speedup_vs_vllm_1=round(t1 / elapsed, 2),
                    same_first=sum(a["ids"][0] == b["ids"][0] for a, b in zip(baseline, rows)),
                    same_all=sum(a["ids"] == b["ids"] for a, b in zip(baseline, rows)))
        write_json(root / f"fixed_{width}.json", rows)
        report["fixed"].append(item)
        write_json(summary, report)
        print("FIXED", json.dumps(item), flush=True)


def main():
    env = os.environ
    model, root = Path(env["MODEL"]), Path(env["OUT"])
    sides = [int(w) for w in env["WIDTHS"].split()]
    limit, count = int(env["FIXED_NEW"]), int(env["FIXED_N"])
    n, cap, seed = int(env["SAMPLE_N"]), int(env["MAX_NEW"]), int(env["SEED"])
    ctx, effort = int(env["CTX"]), int(env["EFFORT"])
    if (not sides or sides[0] != 1 or sides != sorted(set(sides)) or count > n * 3
            or min(limit, n, cap, count) <= 0 or count % max(sides)
            or any(count % width for width in sides)):
        raise ValueError("Use ascending widths starting with 1, all dividing FIXED_N <= 3*SAMPLE_N")
    groups, tok, close, eos = prepare(model, Path(env["DATA"]), n, seed, effort)
    mixed = [row for trio in zip(*groups.values(), strict=True) for row in trio]
    if max(len(v["prompt_token_ids"]) for v in mixed) + max(cap, limit) > ctx:
        raise ValueError("Increase CTX to cover prompt and output. No silent input clipping.")
    write_json(root / "prompts.json", groups)

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.tokenizers import get_tokenizer
    if vllm.__version__ != "0.35.0":
        raise RuntimeError("This pilot targets vLLM 0.35.0")
    args = dict(model=str(model), tokenizer_mode="deepseek_v41",
                tensor_parallel_size=int(env["TP"]), distributed_executor_backend="mp",
                language_model_only=True, engram_config={"cpu_offload": env["OFFLOAD"] == "1"},
                enable_prefix_caching=False, swa_bounded_replay=False,
                max_model_len=ctx, max_num_seqs=max(sides),
                max_num_batched_tokens=int(env["BATCH_TOKENS"]),
                enforce_eager=env["EAGER"] == "1", gpu_memory_utilization=float(env["GPU_MEM"]),
                seed=seed, generation_config="vllm")
    args = engine_options(args, env)
    def sampling(k, fixed):
        return SamplingParams(temperature=0.0, n=1, max_tokens=k, ignore_eos=fixed,
                              detokenize=False, seed=seed)
    natural = sampling(cap, False)
    native = get_tokenizer(str(model), tokenizer_mode=args["tokenizer_mode"])
    if native.eos_token_id != eos:
        raise ValueError("Engine EOS mismatch")
    for row in mixed:
        ids = row["prompt_token_ids"]
        if native.encode(tok.decode(ids, skip_special_tokens=False),
                         add_special_tokens=False) != ids:
            raise ValueError("Tokenizer round trip failed on " + row["id"])
    report = dict(arch="E20/D20 unmodified", engine=vllm.__version__, torch=torch.__version__,
                  args=args, effort=effort, max_new=cap, fixed_new=limit, widths=sides,
                  sample_n=n, seed=seed, fixed=[], natural={})
    summary = root / "summary.json"
    write_json(summary, report)
    print(f"PREFLIGHT_OK n={len(mixed)} engine={vllm.__version__} eos={eos} close={close}", flush=True)
    if env["MODE"] == "check":
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() != args["tensor_parallel_size"]:
        raise RuntimeError("Run on the four-GPU node with the selected devices visible")
    import vllm._C_stable_libtorch  # noqa: F401
    import vllm._moe_C_stable_libtorch  # noqa: F401
    t0 = perf_counter()
    llm = LLM(**args)
    report["startup_s"] = round(perf_counter() - t0, 3)
    print("MODEL_READY", report["startup_s"], flush=True)
    fixed_sweep(llm, mixed, count, limit, sides, sampling, root, summary, report)
    if env["MODE"] == "quick":
        return
    for task, questions in groups.items():
        print(f"NATURAL_START {task} n={len(questions)} concurrency_cap={max(sides)}", flush=True)
        elapsed, rows = run_batch(llm, natural, questions, len(questions))
        item = stats(rows, elapsed, tok, close, eos)
        item["baseline_hours_at_pilot_cap"] = round(SIZES[task] * elapsed / len(rows) / 3600, 3)
        report["natural"][task] = item
        write_json(root / f"natural_{task}.json", rows)
        write_json(summary, report)
        print("NATURAL", task, json.dumps(item), flush=True)
    report["baseline_hours_at_pilot_cap"] = round(sum(
        x["baseline_hours_at_pilot_cap"] for x in report["natural"].values()), 3)
    report["incomplete"] = sum(x["n"] - x["complete"] for x in report["natural"].values())
    write_json(summary, report)
    print("PILOT_DONE", summary, "incomplete=", report["incomplete"], flush=True)


if __name__ == "__main__":
    main()
