"""Stage public datasets for the CED throughput test on the connected host only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import csv
import io
import json
import time

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2] / "exp/bench36/data"
BBH = "lukaemon/bbh"
MATH = "SevenAIGmbH/MATH-lighteval"
SIMPLE = "google/simpleqa-verified"


def fetch(spec):
    name, url = spec
    file = ROOT / name
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        for n in range(3):
            try:
                with urlopen(url, timeout=30) as response:
                    data = response.read()
                if name.endswith(".parquet"):
                    pq.read_metadata(io.BytesIO(data))
                elif name.endswith(".txt") and b"\nQ: " not in data:
                    raise ValueError(name)
                tmp = file.with_suffix(file.suffix + ".part")
                tmp.write_bytes(data)
                tmp.replace(file)
                break
            except Exception:
                if n == 2:
                    print("Failed", name, url, flush=True)
                    raise
                time.sleep(1 + n)
    return dict(name=name, url=url, sha256=sha256(file.read_bytes()).hexdigest())


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for repo in (BBH, MATH, SIMPLE):
        with urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=20) as f:
            meta[repo] = json.load(f)
    def hf(repo, path):
        return f"https://huggingface.co/datasets/{repo}/resolve/{meta[repo]['sha']}/{path}"
    files = [("verified.csv", hf(SIMPLE, "simpleqa_verified.csv"))]
    for split in ("test", "train"):
        files.append((f"math-{split}.parquet", hf(MATH, f"data/{split}-00000-of-00001.parquet")))
    for entry in meta[BBH]["siblings"]:
        path = entry["rfilename"]
        if not path.endswith(".parquet"):
            continue
        task = path.split("/")[0]
        files.append((f"bbh/{task}.parquet", hf(BBH, path)))
        files.append((f"shots/{task}.txt", "https://raw.githubusercontent.com/suzgunmirac/"
                      f"BIG-Bench-Hard/main/cot-prompts/{task}.txt"))
    with ThreadPoolExecutor(max_workers=6) as pool:
        manifest = list(pool.map(fetch, files))
    counts = [len(list(csv.DictReader((ROOT / "verified.csv").open()))),
              sum(pq.read_metadata(f).num_rows for f in (ROOT / "bbh").glob("*.parquet")),
              pq.read_metadata(ROOT / "math-test.parquet").num_rows]
    print("SimpleQA Verified, BBH, MATH", counts)
    if counts != [1000, 6511, 5000] or len(manifest) != 57:
        raise ValueError("Unexpected split sizes")
    (ROOT / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
