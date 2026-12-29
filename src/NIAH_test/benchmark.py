"""One torchrun job per input length, using the checkpoint's reference runtime."""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path


def make_prompt(tokenizer, encode_messages, length, depth, seed):
    rng = random.Random(seed)
    answer = str(rng.randrange(10000000, 100000000))
    template = encode_messages([{"role": "user", "content":
        "Read the following station records.\n[[RECORDS]]\n"
        "What is the eight-digit verification code for station Polaris? Reply with the digits only."
    }], thinking_mode="chat")
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    before, after = map(encode, template.split("[[RECORDS]]"))
    needle = encode(f"\nStation Polaris has verification code {answer}.\n")
    budget = length - len(before) - len(after) - len(needle)
    if budget < 1 or not 0 <= depth <= 100:
        raise ValueError("Invalid input length or depth")
    records = []
    while len(records) < budget:
        lines = []
        for _ in range(128):
            code = rng.randrange(10000000, 99999999)
            if str(code) == answer:
                code = 99999999 if answer != '99999999' else 10000000
            lines.append(f"Station R-{rng.randrange(100000)} has verification code {code}.\n")
        records.extend(encode("".join(lines)))
    offset = round(budget * depth / 100)
    ids = before + records[:offset] + needle + records[offset:budget] + after
    assert len(ids) == length
    return ids, answer, len(before) + offset


def run(a):
    import torch
    import torch.distributed as dist
    from safetensors.torch import load_model
    from transformers import AutoTokenizer
    sys.path[:0] = [str(a.model / "inference"), str(a.model / "encoding")]
    from generate import generate, encode_messages, Transformer, ModelArgs

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(4)
    args = ModelArgs(**json.loads((a.model / "inference/config.json").read_text()))
    args.max_batch_size = 1
    args.max_seq_len = a.length + a.output
    limit = json.loads((a.model / "config.json").read_text())["text_config"]["max_position_embeddings"]
    if args.max_seq_len > limit:
        raise ValueError(f"Input + output exceeds model limit {limit}")
    args.temperature = 0
    tokenizer = AutoTokenizer.from_pretrained(a.ckpt, local_files_only=True)
    with torch.device("cuda"):
        model = Transformer(args, tokenizer)
    load_model(model, str(a.ckpt / f"model{rank}-mp{dist.get_world_size()}.safetensors"))
    torch.set_default_device("cuda")
    model.eval()
    for trial in range(a.trials):
        for depth in a.depths:
            seed = f"{a.seed}/{trial}/{a.length}/{depth}"
            ids, expected, position = make_prompt(tokenizer, encode_messages, a.length, depth, seed)
            dist.barrier()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            output = generate(model, [ids], a.output, tokenizer.eos_token_id)[0]
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            memory = torch.cuda.max_memory_reserved() / 2**30
            peaks = [None] * dist.get_world_size()
            dist.all_gather_object(peaks, memory)
            if rank == 0:
                reply = tokenizer.decode(output).strip()
                row = dict(input_tokens=len(ids), output_tokens=len(output), depth_percent=depth,
                           needle_token_offset=position, seed=seed, expected=expected, reply=reply,
                           correct=reply == expected, seconds=elapsed, peak_reserved_GiB=peaks)
                with (a.results / "trials.jsonl").open("a") as f:
                    print(json.dumps(row), file=f)
                print(row, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("model", "ckpt", "results"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("length", "output", "trials", "seed"):
        p.add_argument("--" + name, type=int, required=True)
    p.add_argument("--depths", type=int, nargs="+", required=True)
    a = p.parse_args()
    import torch
    try:
        run(a)
    except torch.cuda.OutOfMemoryError:
        (a.results / f"oom-{a.length}").touch()
        raise
