"""One TP forward per prompt. Capture only the last position after each backbone block."""
import json
import os
from pathlib import Path
import sys
import time
from zipfile import BadZipFile

import numpy as np
import torch
import torch.distributed as dist

from dataset import TASKS
from records import batches, extraction_config, load_batch, read_rows, write_json
from compatibility import compatible_extraction


def load_backbone(cfg, rank):
    from safetensors.torch import load_model
    from transformers import AutoTokenizer

    root = Path(os.environ["MODEL"])
    sys.path[:0] = [str(root / "inference"), str(root / "encoding")]
    from model import ModelArgs, Transformer

    args = ModelArgs(**json.loads((root / "inference/config.json").read_text()))
    args.max_batch_size = 1
    args.max_seq_len = cfg["length"]
    args.temperature = 0
    tokenizer = AutoTokenizer.from_pretrained(os.environ["CKPT"], local_files_only=True)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = Transformer(args, tokenizer)
    weight_path = Path(os.environ["CKPT"]) / cfg["shards"][rank][0]
    load_model(model, str(weight_path))
    model.requires_grad_(False).eval()
    torch.set_default_device("cuda")
    return model, tokenizer


class LastTokenReadout:
    def __init__(self, model):
        self.model = model
        self.states = []
        for block in list(model.layers)[:-1]:
            block.register_forward_hook(self.capture)

    def capture(self, block, inputs, output):
        residual, pre_mix = output
        # Exactly the collapse used by Transformer.forward before its final norm.
        # Slice first so no hook keeps the full sequence alive.
        self.states.append(block.hc_pre(residual[:, -1:], pre_mix[:, -1:]))

    def capture_final(self, norm, inputs, output):
        # Recomputing hc_pre and RMSNorm on a single token can round differently
        # from the full prefill. Copy both sides of the actual final RMSNorm.
        self.states.append(inputs[0][:, -1:].clone())
        self.normalized_last = output[:, -1:].clone()

    @torch.inference_mode()
    def run(self, tokens, answer, *, verify=True):
        self.states.clear()
        self.normalized_last = None
        with self.model.norm.register_forward_hook(self.capture_final):
            prediction, reference, _ = self.model(tokens, 0)
        if self.normalized_last is None or len(self.states) != len(self.model.layers):
            raise RuntimeError("Missing backbone hook output")
        states = torch.cat(self.states, dim=0)  # layers x 1 x dim
        # The redundant projection is a diagnostic only. Never use it as data.
        checks = {}
        if verify:
            last = self.model.head(self.normalized_last)
            torch.testing.assert_close(last, reference, atol=1e-4, rtol=1e-5)
            checks["max_error"] = (last - reference).abs().max().item()
        if not torch.equal(reference.argmax(-1), prediction):
            raise RuntimeError("H40 prediction disagrees with model.forward")
        earlier = self.model.head(self.model.norm(states[:-1]))
        logits = torch.cat((earlier, reference))
        if not (torch.isfinite(logits).all() & torch.isfinite(states).all()):
            raise FloatingPointError("Non-finite hidden state or Logit Lens output")
        gold = logits[:, answer]
        ranks = (logits > gold[:, None]).sum(-1) + 1
        probability = (gold - logits.logsumexp(-1)).exp()
        return dict(hidden=states[:, 0].float().cpu().numpy(),
                    rank=ranks.int().cpu().numpy(), prob=probability.cpu().numpy(),
                    top1=logits.argmax(-1).int().cpu().numpy(), **checks)


def resume_point(folder, cfg, rows):
    manifest = folder / "extraction.json"
    previous = cfg
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        if not compatible_extraction(previous, cfg):
            raise RuntimeError("Incompatible previous run. Set a fresh RUN_NAME in run.sh.")
    else:
        write_json(manifest, cfg)
    (folder / "features").mkdir(exist_ok=True)
    done = 0
    for path, ids in batches(rows, cfg):
        if not path.exists():
            break
        try:
            load_batch(path, ids, cfg)
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            print(f"Recomputing from {path}: {error}")
            break
        done += len(ids)
    print(f"Validated checkpoints: {done}/{len(rows)}")
    if previous != cfg:
        write_json(folder / "extraction.before_smoke_only.json", dict(previous, completed=done))
        write_json(manifest, cfg)
    return done


def save_batch(path, ids, records, peaks, seconds):
    temporary = path.with_suffix(".tmp")
    arrays = {name: np.stack([r[name] for r in records]) for name in records[0]}
    with temporary.open("wb") as stream:
        np.savez(stream, ids=ids, peak_gib=peaks, seconds=seconds, **arrays)
    temporary.replace(path)


def smoke_report(folder, cfg, rows):
    count = cfg["smoke_per_task"] * len(TASKS)
    peaks, errors, seconds = [], [], 0
    correct = dict.fromkeys(TASKS, 0)
    for path, ids in batches(rows, cfg):
        batch = load_batch(path, ids, cfg)
        peaks.append(batch["peak_gib"])
        errors.extend(batch["max_error"])
        seconds += float(batch["seconds"])
        for idx, token in zip(ids, batch["top1"][:, -1]):
            row = rows[idx]
            correct[row["task"]] += int(token == row["answer_id"])
        if len(errors) == count:
            break
    report = dict(samples=count, correct=correct, peak_reserved_gib=np.max(peaks, axis=0).tolist(),
                  max_logit_error=float(max(errors)), seconds=seconds)
    write_json(folder / "smoke.json", report)
    print("SMOKE_PASSED", report)


def extract(rank):
    folder = Path(os.environ["RESULT_DIR"])
    data = Path(os.environ["DATA_DIR"])
    cfg = extraction_config()
    rows = read_rows()
    tokens = np.load(data / "tokens.npy", mmap_mode="r")
    if tokens.shape != (len(rows), cfg["length"]):
        raise ValueError("Unexpected token array shape")
    count = resume_point(folder, cfg, rows) if rank == 0 else 0
    cursor = torch.tensor([count], device="cuda")
    dist.broadcast(cursor, src=0)
    done = int(cursor.item())
    smoke = cfg["smoke_per_task"] * len(TASKS)
    if done >= smoke and rank == 0:
        smoke_report(folder, cfg, rows)
    if done == len(rows):
        return

    if rank == 0:
        print("Loading local TP checkpoint", cfg["model"], "torch", torch.__version__)
    model, tokenizer = load_backbone(cfg, rank)
    lens = LastTokenReadout(model)
    dist.barrier(device_ids=[rank])
    initial = done
    start = time.monotonic()
    offset = 0
    for path, ids in batches(rows, cfg):
        offset += len(ids)
        if offset <= done:
            continue
        torch.cuda.reset_peak_memory_stats()
        begin = time.monotonic()
        records = []
        for idx in ids:
            row = rows[idx]
            if done < smoke:
                prompt = tokenizer.decode(tokens[idx].tolist(), clean_up_tokenization_spaces=False)
                encoded = tokenizer.encode(prompt + row["answer"], add_special_tokens=False)
                if encoded != tokens[idx].tolist() + [row["answer_id"]]:
                    raise ValueError(f"Chat template or label mismatch at {idx}")
            x = torch.tensor(tokens[idx].copy(), device="cuda", dtype=torch.long)[None, :]
            result = lens.run(x, row["answer_id"], verify=done < smoke)
            if rank == 0:
                records.append(result)
        peak = torch.tensor([torch.cuda.max_memory_reserved() / 2**30], device="cuda", dtype=torch.float32)
        peaks = [torch.empty_like(peak) for _ in range(dist.get_world_size())]
        dist.all_gather(peaks, peak)
        done = offset
        if rank == 0:
            gib = [round(p.item(), 3) for p in peaks]
            save_batch(path, ids, records, gib, time.monotonic() - begin)
            elapsed = time.monotonic() - start
            avg = elapsed / (done - initial)
            print(f"{time.strftime('%F %T')} {done}/{len(rows)} | {avg:.2f} s/example | "
                  f"ETA {(len(rows) - done) * avg / 3600:.2f} h | peak GiB {gib}")
            if done == smoke:
                smoke_report(folder, cfg, rows)
        dist.barrier(device_ids=[rank])
    if rank == 0:
        print("EXTRACTION_COMPLETE")


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.device_count() != int(os.environ["TP"]):
        raise RuntimeError("Visible GPU count differs from TP")
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(4)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    try:
        extract(local_rank)
    finally:
        dist.destroy_process_group()
