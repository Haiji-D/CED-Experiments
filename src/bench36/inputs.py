"""Build identical 1017 Think inputs for pilots or full evaluation. No labels in prompts."""
import csv
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from encoding import encode_messages, eos_token, thinking_start_token, thinking_end_token

SIZES = {"simpleqa": 1000, "bbh": 6511, "math": 5000}


def task_sets(data):
    for item in json.loads((data / "sources.json").read_text()):
        path = data / item["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Dataset checksum mismatch: {path}")
    # One-shot demonstrations, separated from the corresponding test sets.
    with (data / "verified.csv").open(encoding="utf-8-sig") as f:
        questions = [r["problem"] for r in csv.DictReader(f)]
    demo = "What is the chemical symbol for oxygen?"
    if demo in questions:
        raise ValueError("SimpleQA example overlaps the test split")
    yield "simpleqa", [(str(i), demo, "O", q) for i, q in enumerate(questions)]
    rows = []
    for path in sorted((data / "bbh").glob("*.parquet")):
        qlist = pq.read_table(path, columns=["input"])["input"].to_pylist()
        raw = (data / "shots" / (path.stem + ".txt")).read_text()
        question, answer = raw.split("\nQ: ")[1].split("\nA:", 1)
        if question.strip() in {q.strip() for q in qlist}:
            raise ValueError(f"BBH example overlaps test questions in {path.stem}")
        rows += [(f"{path.stem}/{i}", question.strip(), answer.strip(), q)
                 for i, q in enumerate(qlist)]
    yield "bbh", rows
    questions = pq.read_table(data / "math-test.parquet", columns=["problem"])["problem"].to_pylist()
    test = {q.strip() for q in questions}
    shot = next(r for r in pq.read_table(data / "math-train.parquet").to_pylist()
                if r["problem"].strip() not in test and r"\boxed" in r["solution"])
    yield "math", [(str(i), shot["problem"], shot["solution"], q)
                   for i, q in enumerate(questions)]


def prepare(model, data, n, seed, effort):
    cfg = json.loads((model / "config.json").read_text())
    if cfg["architectures"] != ["DeepseekV41ForCausalLM"] or cfg["text_config"]["num_hidden_layers"] != 40:
        raise ValueError("Expected the original V4.1 Flash 1017 HF checkpoint")
    idx = json.loads((model / "model.safetensors.index.json").read_text())
    shards = set(idx["weight_map"].values())
    if len(shards) != 48 or not all((model / f).is_file() for f in shards):
        raise FileNotFoundError("Incomplete 1017 HF checkpoint")
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    def one_id(s):
        (i,) = tok.encode(s, add_special_tokens=False).ids
        return i
    start, end, eos = map(one_id, [thinking_start_token, thinking_end_token, eos_token])
    if eos != cfg["eos_token_id"]:
        raise ValueError("EOS mismatch")
    instructions = {"simpleqa": "Give a concise factual answer.",
                    "bbh": "Follow the example's final answer format.",
                    "math": r"Put the final answer in \boxed{}."}
    groups = {}
    for task, rows in task_sets(data):
        take = len(rows) if n is None else n
        if len(rows) != SIZES[task] or not 1 <= take <= len(rows):
            raise ValueError((task, len(rows), n))
        random.Random(f"{seed}/{task}").shuffle(rows)
        groups[task] = []
        for key, q0, a0, q in rows[:take]:
            # Use the project's 1017 formatter once, bypass all engine chat templating.
            text = f"{instructions[task]}\n\nExample\nQ: {q0}\nA: {a0}\n\nQ: {q}\nA:"
            prompt = encode_messages([dict(role="user", content=text)],
                                     thinking_mode="thinking", reasoning_effort=effort)
            ids = tok.encode(prompt, add_special_tokens=False).ids
            if ids[-1] != start:
                raise ValueError("Missing Think prefix")
            groups[task].append({"id": f"{task}/{key}", "prompt_token_ids": ids})
        print(f"INPUT {task} test={len(rows)} sample={take} max_prompt="
              f"{max(len(v['prompt_token_ids']) for v in groups[task])}", flush=True)
    return groups, tok, end, eos
