"""Fetch the public evaluation files on the connected node. No dataset scripts run."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import requests

ROOT = Path(os.environ['DATA_ROOT'])
DATA = {
    'pg19': ('emozilla/pg19', 'data/test-00000-of-00001-29a571947c0b5ccc.parquet'),
    'wiki103': ('Salesforce/wikitext', 'wikitext-103-raw-v1/test-00000-of-00001.parquet'),
    'longbench2': ('zai-org/LongBench-v2', 'data.json'),
    'longmem': ('xiaowu0162/longmemeval-cleaned', 'longmemeval_s_cleaned.json'),
    'hotpot': ('hotpotqa/hotpot_qa', 'distractor/validation-00000-of-00001.parquet'),
    'gsm8k': ('openai/gsm8k', 'main/test-00000-of-00001.parquet'),
    'math500': ('HuggingFaceH4/MATH-500', 'test.jsonl'),
    'humaneval': ('openai/openai_humaneval', 'openai_humaneval/test-00000-of-00001.parquet'),
    'csqa': ('tau/commonsense_qa', 'data/validation-00000-of-00001.parquet'),
    'mmlu': ('cais/mmlu', 'all/test-00000-of-00001.parquet'),
    'trivia': ('mandarjoshi/trivia_qa', 'rc.nocontext/validation-00000-of-00001.parquet'),
}


def fetch(name):
    repo, path = DATA[name]
    url = f'https://huggingface.co/datasets/{repo}/resolve/main/{path}'
    directory = path.rpartition('/')[0]
    api = f'https://huggingface.co/api/datasets/{repo}/tree/main/{directory}'
    dest = ROOT / 'raw' / (name + Path(path).suffix)
    for i in range(3):
        try:
            resp = requests.get(api, timeout=30)
            resp.raise_for_status()
            meta = next(x for x in resp.json() if x['path'] == path)
            sha = meta.get('lfs', {}).get('oid')
            def verify(file):
                if file.stat().st_size != meta['size']:
                    raise ValueError('File size mismatch')
                with file.open('rb') as fp:
                    h = hashlib.sha256()
                    for part in iter(lambda: fp.read(1024*1024), b''):
                        h.update(part)
                if sha and h.hexdigest() != sha:
                    raise ValueError('Unexpected file digest')
                return h.hexdigest()
            if dest.exists():
                checksum = verify(dest)
            else:
                with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
                    local = Path(tmp) / dest.name
                    with requests.get(url, timeout=(20,120), stream=True) as r, local.open('wb') as fp:
                        r.raise_for_status()
                        for part in r.iter_content(1024*1024):
                            fp.write(part)
                    checksum = verify(local)
                    local.replace(dest)
            print(name, meta['size'], checksum[:12], flush=True)
            return dict(dataset=name, source=url, size=meta['size'], sha256=checksum,
                        path=str(dest.relative_to(ROOT)), source_file_oid=meta['oid'])
        except Exception as exc:
            print(name, type(exc).__name__, flush=True)
            if i == 2:
                raise
            time.sleep(2**i)


if __name__ == '__main__':
    (ROOT / 'raw').mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(fetch, DATA))
    (ROOT / 'sources.json').write_text(json.dumps(rows, indent=2) + '\n')

    # Preserve the original fields, including answers, for offline scoring.
    # The separate length audit explicitly allow-lists input fields per task.
    import gzip
    import pyarrow.parquet as pq
    (ROOT / 'portable').mkdir(exist_ok=True)
    for row in rows:
        path = ROOT / row['path']
        if path.suffix != '.parquet':
            continue
        file = pq.ParquetFile(path)
        out = ROOT / 'portable' / (row['dataset'] + '.jsonl.gz')
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            local = Path(tmp) / out.name
            with gzip.open(local,'wt',encoding='utf-8',compresslevel=2) as sink:
                for batch in file.iter_batches(batch_size=128):
                    for r in batch.to_pylist():
                        sink.write(json.dumps(r,ensure_ascii=False)+'\n')
            local.replace(out)
        print('offline',out.name,file.metadata.num_rows,flush=True)
