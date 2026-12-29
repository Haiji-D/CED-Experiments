"""Generate matched retrieval and pointer-following prompts with the checkpoint tokenizer."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from collections import Counter

import numpy as np

COLORS = ("red", "blue", "green", "yellow", "black", "white")
LETTERS = "ABCDEFGHIJKLMNOP"
TASKS = ("single", "double", "hop1", "hop2")
SPLITS = ("train", "val", "test")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def settings():
    env = os.environ
    return dict(length=int(env["LENGTH"]), seed=int(env["SEED"]),
                counts={s: int(env[s.upper() + "_N"]) for s in SPLITS},
                single_depth=float(env["SINGLE_DEPTH"]),
                double_depths=list(map(float, env["DOUBLE_DEPTHS"].split())),
                tokenizer=sha256(Path(env["CKPT"]) / "tokenizer.json"),
                template=sha256(Path(env["MODEL"]) / "encoding/encoding.py"),
                generator=sha256(Path(__file__)))


def color_query(key):
    return f"What color is assigned to {key}? Reply with only the lowercase color name."


def color_groups(rng, count, cfg):
    keys = [f"K{i}" for i in rng.sample(range(10, 100), 20)]
    for _ in range(count // len(COLORS)):
        key = rng.choice(keys)
        yield [(dict(task="single", query=color_query(key), answer=color, key=key),
                [(cfg["single_depth"], f"{key} = {color}")]) for color in COLORS]

    # Each unordered color pair occurs equally often. Rotate a shuffled key list
    # so that each individual key occurs equally often in both positions.
    pairs = list(itertools.combinations(COLORS, 2))
    pairs *= count // (4 * len(pairs))
    rng.shuffle(pairs)
    for i, pair in enumerate(pairs):
        if i % len(keys) == 0:
            rng.shuffle(keys)
            shift = rng.randrange(1, len(keys))
        chosen = (keys[i % len(keys)], keys[(i + shift) % len(keys)])
        variants = []
        for colors in (pair, pair[::-1]):
            facts = [(depth, f"{key} = {color}") for depth, key, color
                     in zip(cfg["double_depths"], chosen, colors, strict=True)]
            for pos, key in enumerate(chosen):
                variants.append((dict(task="double", query=color_query(key), key=key,
                                      answer=colors[pos], position=pos), facts))
        yield variants


def graph_groups(rng, count):
    # Balance the start, intermediate and final labels independently in blocks of 16.
    orders = [False, True] * (count // 2)
    rng.shuffle(orders)
    for begin in range(0, count, len(LETTERS)):
        columns = []
        for _ in range(3):
            while True:
                column = rng.sample(LETTERS, len(LETTERS))
                if all(a != b for prev in columns for a, b in zip(prev, column)):
                    columns.append(column)
                    break
        for i, (start, middle, end) in enumerate(zip(*columns)):
            remaining = sorted(set(LETTERS) - {start, middle, end})
            rng.shuffle(remaining)
            cycle = [start, middle, end, *remaining]
            successor = dict(zip(cycle, cycle[1:] + cycle[:1]))
            sources = list(LETTERS)
            rng.shuffle(sources)
            a, b = sources.index(start), sources.index(middle)
            if (a < b) != orders[begin + i]:
                sources[a], sources[b] = sources[b], sources[a]
            facts = [((j + 1) / (len(sources) + 1), f"{x} -> {successor[x]}")
                     for j, x in enumerate(sources)]
            variants = []
            for steps, answer in [(1, middle), (2, end)]:
                query = (f"Start at {start}. Number of steps: {steps}. "
                         "Which node do you reach? Reply with one letter only.")
                variants.append((dict(task=f"hop{steps}", query=query, answer=answer,
                                      start=start, middle=middle, end=end), facts))
            yield variants


def build(directory, cfg):
    from tokenizers import Tokenizer
    sys.path.insert(0, str(Path(os.environ["MODEL"]) / "encoding"))
    from encoding import encode_messages

    tokenizer = Tokenizer.from_file(str(Path(os.environ["CKPT"]) / "tokenizer.json"))

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    def frame(query):
        content = "Read the records.\n[[BODY]]" + query
        chat = encode_messages([{"role": "user", "content": content}], thinking_mode="chat")
        return chat.split("[[BODY]]")

    rng = random.Random(cfg["seed"])
    length = cfg["length"]
    n = sum(cfg["counts"].values()) * len(TASKS)
    tokens = np.lib.format.open_memmap(directory / "tokens.npy", "w+", np.int32, (n, length))
    rows = []
    for split, count in cfg["counts"].items():
        groups = itertools.chain(color_groups(rng, count, cfg), graph_groups(rng, count))
        for group_no, group in enumerate(groups):
            group_id = f"{split}-{group_no:05d}"
            sample, facts = group[0]
            prefix, suffix = frame(sample["query"])
            overhead = len(encode(prefix)) + len(encode(suffix))
            fact_lengths = [len(encode(line + "\n")) for _, line in facts]
            # Each complete station record has eight tokens; " today" adds one.
            size, extra = divmod(length - overhead - sum(fact_lengths), 8)
            if size < 2 * len(facts):
                raise ValueError("Input length too short for the records")
            background = []
            for j in range(size):
                station, visitors = rng.randint(100, 999), rng.randint(10, 99)
                ending = " today.\n" if j < extra else ".\n"
                background.append(f"Station {station} recorded {visitors} visitors{ending}")
            slots = [round(depth * size) for depth, _ in facts]
            offsets = [len(encode(prefix)) + 8 * slot + min(slot, extra) + sum(fact_lengths[:i])
                       for i, slot in enumerate(slots)]
            for row, variant in group:
                prefix, suffix = frame(row["query"])
                lines = background.copy()
                for slot, (_, fact) in reversed(list(zip(slots, variant))):
                    lines.insert(slot, fact + "\n")
                prompt = prefix + "".join(lines) + suffix
                ids = encode(prompt)
                answer = encode(row["answer"])
                if len(ids) != length or len(answer) != 1 or encode(suffix + row["answer"]) != encode(suffix) + answer:
                    raise ValueError(f"Tokenization mismatch: {group_id} {row}")
                evidence = []
                for offset, (_, fact) in zip(offsets, variant):
                    fact_ids = encode(fact + "\n")
                    stop = offset + len(fact_ids)
                    if ids[offset:stop] != fact_ids:
                        raise ValueError(f"Misaligned evidence at {group_id} {fact}")
                    evidence.append(dict(text=fact, start=offset, stop=stop))
                idx = len(rows)
                tokens[idx] = ids
                rows.append(dict(id=idx, group=group_id, split=split, answer_id=answer[0],
                                 evidence=evidence, **row))
            if len(rows) % 600 == 0:
                print(f"Tokenized {len(rows)}/{n}")
    tokens.flush()
    validate(rows, tokens, cfg)
    with (directory / "examples.jsonl").open("w") as out:
        for row in rows:
            print(json.dumps(row), file=out)
    files = {file: sha256(directory / file) for file in ("examples.jsonl", "tokens.npy")}
    manifest = dict(config=cfg, files=files, samples=n, groups=len({r["group"] for r in rows}))
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))


def validate(rows, tokens, cfg):
    if len(rows) != len(tokens):
        raise ValueError("Incomplete dataset")
    for split, n in cfg["counts"].items():
        for task in TASKS:
            part = [r for r in rows if r["task"] == task and r["split"] == split]
            labels = LETTERS if task.startswith("hop") else COLORS
            if Counter(r["answer"] for r in part) != {x: n // len(labels) for x in labels}:
                raise ValueError(f"Unbalanced answers: {split} {task}")
            if task == "double":
                positions = [Counter(r["key"] for r in part if r["position"] == p) for p in (0, 1)]
                if positions[0] != positions[1]:
                    raise ValueError("Key position leakage")
    seen_graphs = set()
    for group, items in itertools.groupby(rows, key=lambda r: r["group"]):
        batch = list(items)
        task = batch[0]["task"]
        if task == "hop1":
            first, second = batch
            edges = dict(e["text"].split(" -> ") for e in first["evidence"])
            if (len(edges) != 16 or edges[first["start"]] != first["answer"]
                    or edges[first["answer"]] != second["answer"]
                    or np.count_nonzero(tokens[first["id"]] != tokens[second["id"]]) != 1):
                raise ValueError(f"Invalid graph pair {group}")
            graph = tuple(sorted(edges.items()))
            if graph in seen_graphs:
                raise ValueError(f"Duplicate graph {group}")
            seen_graphs.add(graph)
        else:
            for row in batch:
                record = row["evidence"][row.get("position", 0)]["text"]
                if record != f"{row['key']} = {row['answer']}":
                    raise ValueError(f"Invalid key/value pair {group}")


def main():
    path = Path(os.environ["DATA_DIR"])
    cfg = settings()
    if any(n <= 0 or n % 240 for n in cfg["counts"].values()):
        raise ValueError("Each split size per task must be a positive multiple of 240")
    early, late = cfg["double_depths"]
    if not (0 < early < late < 1 and 0 < cfg["single_depth"] < 1):
        raise ValueError("Invalid insertion depths")
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / "dataset"
            stage.mkdir()
            build(stage, cfg)
            stage.rename(path)
    meta = json.loads((path / "manifest.json").read_text())
    if meta["config"] != cfg:
        raise RuntimeError(f"Dataset configuration changed. Use a new DATA_DIR: {path}")
    for name, digest in meta["files"].items():
        if sha256(path / name) != digest:
            raise RuntimeError(f"Dataset checksum mismatch: {name}")
    print(f"DATA_READY: {meta['samples']} examples, {meta['groups']} groups, length {cfg['length']}")


if __name__ == "__main__":
    main()
