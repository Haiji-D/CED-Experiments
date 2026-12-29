"""Run isolated capacity probes and refine the first CUDA OOM interval."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(os.environ["RUN_DIR"])
rows = root / "trials.jsonl"
lengths = sorted(set(map(int, os.environ["LENGTHS"].split())))
depths = os.environ["DEPTHS"].split()
trials = int(os.environ["TRIALS"])
step = int(os.environ["RESOLUTION"])
if not lengths or min(lengths) <= 0 or trials < 1 or not depths or step < 1:
    raise ValueError("Invalid sweep configuration")
low, high = 0, None
while lengths or (high is not None and high - low > step):
    n = lengths.pop(0) if lengths else (low + high) // 2
    print(f"Testing {n} input tokens", flush=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node", os.environ["TP"],
           str(Path(__file__).with_name("benchmark.py")), "--length", str(n),
           "--model", os.environ["MODEL"], "--ckpt", os.environ["CKPT"],
           "--results", str(root), "--output", os.environ["OUTPUT"],
           "--seed", os.environ["SEED"], "--trials", str(trials), "--depths", *depths]
    result = subprocess.run(cmd)
    data = [json.loads(s) for s in rows.read_text().splitlines()] if rows.exists() else []
    counts = {}
    for row in data:
        hits = counts.setdefault(row["input_tokens"], [0, 0])
        hits[0] += int(row["correct"])
        hits[1] += 1
    if result.returncode == 0:
        if counts.get(n, [0, 0])[1] != trials * len(depths):
            sys.exit("Incomplete trial records")
        low = n
    elif (root / f"oom-{n}").exists():
        high = n
        lengths.clear()
    else:
        sys.exit(f"Runtime failure at {n} tokens. See traceback. Capacity undetermined.")
    summary = dict(largest_completed_input=max(counts, default=None),
                   largest_full_sweep_input=low or None, smallest_cuda_oom_input=high,
                   largest_all_correct_input=max((k for k,v in counts.items()
                       if v == [trials * len(depths)] * 2), default=None),
                   correct_and_completed=counts)
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)
    if not low and high is not None:
        break
