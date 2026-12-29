"""Dataset and activation storage shared by extraction and analysis."""
import json
import os
from pathlib import Path

import numpy as np

from dataset import TASKS, sha256


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_rows():
    with (Path(os.environ["DATA_DIR"]) / "examples.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def extraction_order(rows, per_task):
    # Start with training examples only and keep these results in the full run.
    if per_task < 1:
        raise ValueError("SMOKE_PER_TASK must be positive")
    by_task = [[r["id"] for r in rows if r["split"] == "train" and r["task"] == task]
               for task in TASKS]
    if any(len(ids) < per_task for ids in by_task):
        raise ValueError("Not enough training examples for smoke test")
    first = [ids[i] for i in range(per_task) for ids in by_task]
    done = set(first)
    return first + [r["id"] for r in rows if r["id"] not in done]


def extraction_config():
    env = os.environ
    model = Path(env["MODEL"]) / "inference"
    config = json.loads((model / "config.json").read_text())
    shards = []
    for rank in range(int(env["TP"])):
        name = f"model{rank}-mp{env['TP']}.safetensors"
        stat = (Path(env["CKPT"]) / name).stat()
        shards.append([name, stat.st_size, stat.st_mtime_ns])
    return dict(dataset=sha256(Path(env["DATA_DIR"]) / "manifest.json"),
                model=Path(env["MODEL"]).name, shards=shards, layers=config["n_layers"],
                dim=config["dim"], vocab=config["vocab_size"], length=int(env["LENGTH"]),
                source={p.name: sha256(p) for p in (
                    model / "config.json", model / "model.py", model / "kernel.py",
                    model / "engram.py", Path(__file__), Path(__file__).with_name("extract.py"))},
                smoke_per_task=int(env["SMOKE_PER_TASK"]), save_every=int(env["SAVE_EVERY"]))


def batches(rows, cfg):
    order = extraction_order(rows, cfg["smoke_per_task"])
    smoke = cfg["smoke_per_task"] * len(TASKS)
    size = cfg["save_every"]
    if size <= 0:
        raise ValueError("SAVE_EVERY must be positive")
    folder = Path(os.environ["RESULT_DIR"]) / "features"
    for begin, end in [(0, smoke), (smoke, len(order))]:
        for start in range(begin, end, size):
            ids = order[start:min(end, start + size)]
            yield folder / f"{start:05d}.npz", ids


def load_batch(path, ids, cfg):
    with np.load(path, allow_pickle=False) as data:
        batch = dict(data)
    shape = (len(ids), cfg["layers"])
    if (batch["ids"].tolist() != ids or batch["hidden"].shape != (*shape, cfg["dim"])
            or not np.isfinite(batch["hidden"]).all()):
        raise ValueError(f"Invalid features or row IDs in {path}")
    for key in ("rank", "prob", "top1"):
        if batch[key].shape != shape or not np.isfinite(batch[key]).all():
            raise ValueError(f"Invalid {key} in {path}")
    return batch
