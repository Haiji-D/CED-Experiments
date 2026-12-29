"""Seven independent generations with one resident eager vLLM TP4 engine."""
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from ced_worker import CONFIGS, IDENTITY, REBUILD, require
from checkpoint_io import engine_options, compatible_settings
from grading import references, grade
from inputs import SIZES, prepare
from speed import fixed_sweep, run_batch, stats

BASE = "E20_D20"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def select(llm, name, audit):
    workers = llm.collective_rpc("ced_select", args=(name, audit))
    require(len(workers) == 4 and all(w["config"] == name for w in workers),
            "TP workers disagree on configuration")


def counters(llm, name, audit, result=None):
    if result is None:
        result = llm.collective_rpc("ced_report")
    e, d = CONFIGS.get(name, (20, 20))
    require(len(result) == 4, "Missing rank")
    for w in result:
        require((w["config"], w["depth"], w["source"]) == (name, d + 20, e),
                f"Unexpected worker state {w}")
        require(w["calls"] > 0 and w["calls"] == result[0]["calls"]
                and w["rows"] == result[0]["rows"], f"Forward bypass or desync {w}")
        expected = w["calls"] if e < 20 or name in (IDENTITY, REBUILD) else 0
        require(w["writes"] == expected, f"Missing/extra D1 replacement {w}")
        if audit:
            require(w["terminal"] == w["calls"], f"Missing exit {w}")
            if e < 20:
                require(w["relative_max"] > 0, f"Unchanged global input in {name}")
    return result


def validate(llm, groups, params, root, max_gap):
    """Tiny unscored probes. Each case includes a single request and packed requests."""
    longest = max(groups["bbh"], key=lambda q: len(q["prompt_token_ids"]))
    tests = [[longest], [group[0] for group in groups.values()]]
    report = {"passed": False, "cases": {}}
    out = root / "validation.json"
    save(out, report)
    expected_rows = sum(len(q["prompt_token_ids"]) + params.max_tokens - 1
                        for batch in tests for q in batch)
    stages = ["native", IDENTITY, REBUILD, *CONFIGS, "restored"]
    for label in stages:
        name = BASE if label == "restored" else label
        if name != "native":
            select(llm, name, True)
        rows = []
        for batch in tests:
            _, part = run_batch(llm, params, batch, len(batch))
            rows.extend(part)
        item = {"rows": rows}
        report["cases"][label] = item
        require(all(len(r["ids"]) == params.max_tokens for r in rows), "Short fixed probe")
        if name != "native":
            w = llm.collective_rpc("ced_report")
            item["workers"] = w
            save(out, report)
            counters(llm, name, True, result=w)
            require(w[0]["calls"] >= len(tests) * params.max_tokens
                    and w[0]["rows"] >= expected_rows, "Prefill or decode bypassed adapter")
            if name in (IDENTITY, REBUILD):
                require(max(x["relative_max"] for x in w) <= max_gap,
                        "E20 collapse + D1 norm differs too much from fused E20")
            original = report["cases"]["native"]["rows"]
            item["same_first"] = sum(r["ids"][0] == o["ids"][0] for r, o in zip(rows, original))
            item["same_as_native"] = sum(r["ids"] == o["ids"] for r, o in zip(rows, original))
            save(out, report)
            if name == REBUILD:
                print("REBUILT_E20", item["same_as_native"], "of", len(rows),
                      "identical to native", flush=True)
            if name in (IDENTITY, BASE):
                require(rows == original, f"{label} changed native greedy tokens. See {out}")
        save(out, report)
        print("VALIDATE", label, item.get("workers", [{}])[0], flush=True)
    report["passed"] = True
    save(out, report)
    print("VALIDATION_OK", out, flush=True)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def check_inputs(root, model, groups, gold, settings):
    keys = [r["id"] for grp in groups.values() for r in grp]
    require(len(set(keys)) == len(keys) and set(keys) <= gold.keys(), "Question ID mismatch")
    paths = [model / f for f in ("config.json", "tokenizer.json", "model.safetensors.index.json")]
    paths += [Path(__file__).with_name(n) for n in
              ("layers.py", "ced_worker.py", "inputs.py", "grading.py", "speed.py")]
    settings.update(prompt_sha=digest(groups), gold_sha=digest(gold),
                    files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    manifest = root / "settings.json"
    if manifest.exists() and settings["mode"] not in ("check", "smoke"):
        previous = json.loads(manifest.read_text())
        require(compatible_settings(previous, settings),
                "Settings, code or inputs changed. Use a fresh RUN_ID in layers.sh")
        # Existing results keep the signature recorded when they were generated.
        settings = previous
    else:
        require(not (root / "results").exists(), "Refusing to reuse results without settings")
        save(manifest, settings)
    save(root / "prompts.json", groups)
    return digest(settings)


def summary(results, expected_n):
    rows = []
    hours = 0.
    for (config, task), data in results.items():
        n, sec = data["n"], data["seconds"]
        metrics = dict(config=config, task=task, **data,
                       accuracy=round(data["correct"] / n, 6),
                       output_tok_s=round(data["tokens"] / sec, 2),
                       requests_min=round(n * 60 / sec, 3),
                       complete_min=round(data["complete"] * 60 / sec, 3),
                       hours_full_at_current_cap=round(sec / n * SIZES[task] / 3600, 4))
        rows.append(metrics)
        hours += sec / n * SIZES[task] / 3600
    result = dict(groups=rows, finished=sum(d["n"] for d in rows), planned=expected_n)
    if result["finished"] == expected_n and len(rows) == len(CONFIGS) * len(SIZES):
        result["hours_all_at_current_cap"] = round(hours, 3)
    return result


def evaluate(llm, groups, params, tok, gold, close, eos, root, names, chunk, signature):
    totals = {}
    baseline = {}
    n = sum(map(len, groups.values())) * len(names)
    for name in names:
        ready = False
        for task, group in groups.items():
            key = name, task
            for start in range(0, len(group), chunk):
                if (root / "STOP").exists():
                    print("STOPPED after last complete shard", flush=True)
                    return
                qs = group[start:start + chunk]
                path = root / "results" / name / task / f"{start:06d}.json"
                if path.exists():
                    part = json.loads(path.read_text())
                    require(part["signature"] == signature and part["config"] == name
                            and [r["id"] for r in part["rows"]] == [r["id"] for r in qs],
                            f"Incompatible shard: {path}")
                else:
                    require(llm is not None, "GPU engine required for missing shards")
                    if not ready:
                        select(llm, name, False)
                        ready = True
                        previous_rows = 0
                    print("START", name, task, start, len(qs), flush=True)
                    elapsed, rows = run_batch(llm, params, qs, len(qs))
                    worker = counters(llm, name, False)
                    required = sum(len(q["prompt_token_ids"]) + len(r["ids"]) - 1
                                   for q, r in zip(qs, rows, strict=True))
                    require(worker[0]["rows"] - previous_rows >= required,
                            "Worker did not observe all prompt and generated prefixes")
                    previous_rows = worker[0]["rows"]
                    stats(rows, elapsed, tok, close, eos)
                    grade(rows, tok, gold)
                    part = dict(signature=signature, config=name, seconds=elapsed,
                                rows=rows, worker_cumulative=worker)
                    save(path, part)
                rows = part["rows"]
                sums = dict(n=len(rows), seconds=part["seconds"],
                            tokens=sum(len(r["ids"]) for r in rows),
                            correct=sum(r["correct"] for r in rows),
                            complete=sum(r["complete"] for r in rows),
                            missing_close=sum(r["think_end"] is None for r in rows),
                            truncated=sum(r["finish"] == "length" for r in rows),
                            empty_prediction=sum(not r["prediction"] for r in rows))
                if name == BASE:
                    baseline.update({r["id"]: r["correct"] for r in rows})
                if BASE in names:
                    sums.update(gained=sum(r["correct"] and not baseline[r["id"]] for r in rows),
                                lost=sum(not r["correct"] and baseline[r["id"]] for r in rows))
                total = totals.setdefault(key, dict.fromkeys(sums, 0))
                for k, value in sums.items():
                    total[k] += value
                report = summary(totals, n)
                save(root / "summary.json", report)
                tmp = root / "summary.csv.tmp"
                with tmp.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=report["groups"][0].keys())
                    writer.writeheader()
                    writer.writerows(report["groups"])
                tmp.replace(root / "summary.csv")
                print(f"PROGRESS {report['finished']}/{n}", name, task,
                      f"correct={total['correct']}/{total['n']} truncated={total['truncated']}",
                      flush=True)
    require(summary(totals, n)["finished"] == n, "Incomplete results")
    print("LAYERS_DONE", root / "summary.json", flush=True)


def main():
    env = os.environ
    mode = env["MODE"]
    root, model, data = map(Path, [env["OUT"], env["MODEL"], env["DATA"]])
    names = env["CONFIGS"].split()
    require(len(set(names)) == len(names) and names and set(names) <= CONFIGS.keys(),
            "Unknown or repeated config")
    require(BASE not in names or names[0] == BASE, "Put E20_D20 first for paired comparisons")
    sample = None if mode in ("full", "check") else int(env["PILOT_N"])
    seed, effort, cap, ctx, chunk, probe = [int(env[k]) for k in
        ("SEED", "EFFORT", "MAX_NEW", "CTX", "CHUNK", "PROBE_TOKENS")]
    require(int(env["TP"]) == 4 and min(chunk, cap) > 0 and probe >= 2,
            "Expected TP4, positive sizes and at least two probe tokens")
    groups, tok, close, eos = prepare(model, data, sample, seed, effort)
    gold = references(data)
    maximum = max(len(q["prompt_token_ids"]) for g in groups.values() for q in g)
    require(maximum + max(probe, cap) <= ctx, "Increase CTX. No prompt clipping allowed.")

    import vllm
    from vllm import LLM, SamplingParams
    require(vllm.__version__ == "0.35.0", "Pinned vLLM 0.35.0 required")
    args = dict(model=str(model), tokenizer_mode="deepseek_v41", tensor_parallel_size=4,
                language_model_only=True, distributed_executor_backend="mp", disable_log_stats=False,
                worker_extension_cls="ced_worker.CedWorker", enforce_eager=True,
                engram_config=dict(cpu_offload=env["OFFLOAD"] == "1"),
                enable_prefix_caching=False, swa_bounded_replay=False,
                max_model_len=ctx, max_num_seqs=int(env["CONCURRENCY"]),
                gpu_memory_utilization=float(env["GPU_MEM"]), seed=seed,
                max_num_batched_tokens=int(env["BATCH_TOKENS"]), generation_config="vllm")
    # Keep storage tuning separate from the experiment and its resume signature.
    runtime_args = engine_options(args, env)
    fixed = SamplingParams(temperature=0., n=1, max_tokens=probe, seed=seed,
                           ignore_eos=True, detokenize=False)
    natural = SamplingParams(temperature=0., n=1, max_tokens=cap, seed=seed, detokenize=False)
    settings = dict(args=args, mode=mode, sample=sample, version=vllm.__version__,
                    max_new=cap, effort=effort, configs=names, chunk=chunk,
                    probe=probe, e20_max_gap=float(env["E20_MAX_GAP"]))
    widths = [int(w) for w in env["WIDTHS"].split()]
    count, length = int(env["FIXED_N"]), int(env["FIXED_NEW"])
    if mode in ("pilot", "check") and widths:
        require(widths == sorted(set(widths)) and widths[0] == 1
                and max(widths) <= args["max_num_seqs"] and 0 < length <= ctx - maximum
                and 0 < count <= 3 * int(env["PILOT_N"]) and all(count % w == 0 for w in widths),
                "Adjust pilot WIDTHS/FIXED_N/PILOT_N/CONCURRENCY or set WIDTHS empty")
    settings.update(widths=widths, fixed_n=count, fixed_new=length)
    signature = check_inputs(root, model, groups, gold, settings)
    print("INPUTS_OK", signature, "longest", maximum, flush=True)
    if mode == "check":
        return
    if (root / "STOP").exists():
        print("STOP exists. Use resume for this mode.")
        return
    import torch
    require(torch.cuda.device_count() == 4, "Need four visible GPUs")
    t0 = perf_counter()
    llm = LLM(**runtime_args)
    print("ENGINE_READY seconds", round(perf_counter() - t0, 2), flush=True)
    validate(llm, groups, fixed, root, settings["e20_max_gap"])
    if mode == "pilot" and widths and not (root / "STOP").exists():
        sweep_path = root / "sweep.json"
        previous = json.loads(sweep_path.read_text()) if sweep_path.exists() else {}
        if len(previous.get("fixed", [])) != len(widths):
            select(llm, BASE, False)
            mixed = [row for trio in zip(*groups.values(), strict=True) for row in trio]
            def sampling(limit, ignore_eos):
                return SamplingParams(temperature=0., n=1, max_tokens=limit, seed=seed,
                                      ignore_eos=ignore_eos, detokenize=False)
            fixed_sweep(llm, mixed, count, length, widths, sampling, root, sweep_path,
                        {"fixed": [], "fixed_new": length, "config": BASE})
            counters(llm, BASE, False)
    if mode != "smoke":
        evaluate(llm, groups, natural, tok, gold, close, eos, root, names, chunk, signature)


if __name__ == "__main__":
    main()
