"""Last-query attention profiling for the local DeepSeek 1017 TP checkpoint."""
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from dataset import TASKS, sha256
from records import extraction_config, read_rows, write_json

FIELDS = ('window', 'compressed', 'sink', 'mass_a', 'mass_b', 'hit_a', 'hit_b',
          'av_norm', 'av_error')


def spans(row):
    ev = row['evidence']
    if row['task'].startswith('hop'):
        edges = {e['text']: e for e in ev}
        a, b, c = (row[k] for k in ('start', 'middle', 'end'))
        ev = [edges[f'{a} -> {b}'], edges[f'{b} -> {c}']]
    elif row.get('position') == 1:
        ev = ev[::-1]
    return [(e['start'], e['stop']) for e in ev] + [(0, 0)] * (2 - len(ev))


def measure(q, kv, sink, idx, scale, out, ratio, bounds):
    # Only one query, no dense sequence-by-sequence matrix.
    length = q.size(1)
    ids = idx[0, -1].long()
    valid = ids >= 0
    values = kv[0].index_select(0, ids.clamp_min(0)).float()
    scores = (q[0, -1].float() @ values.T) * scale
    scores.masked_fill_(~valid, -torch.inf)
    prob = torch.cat((scores, sink[:, None].float()), dim=1).softmax(1)
    weights = prob[:, :-1]
    compressed = ids >= length
    start = torch.where(compressed, (ids - length) * ratio, ids)
    stop = start + torch.where(compressed, ratio, 1)
    masks = [valid & (start < hi) & (stop > lo) for lo, hi in bounds]
    mass = weights @ torch.stack([valid & ~compressed, compressed, *masks]).float().T
    av = out[0, -1].float()
    norm = av.norm(dim=1)
    # Scale error by the RMS value magnitude to handle near-zero AV.
    rms = (weights @ values.square().sum(1)).sqrt()
    err = (weights @ values - av).norm(dim=1) / rms.clamp_min(1e-6)
    return torch.stack([mass[:, 0], mass[:, 1], prob[:, -1], mass[:, 2], mass[:, 3],
                        *(m.any().float().expand_as(norm) for m in masks), norm, err], 1)


def setup():
    env = os.environ
    cfg = extraction_config()
    root = Path(env['DATA_DIR'])
    folder = Path(env['RESULT_DIR'])
    model = json.loads((Path(env['MODEL']) / 'inference/config.json').read_text())
    cfg.update(split=env['SPLIT'], heads=model['n_heads'], fields=list(FIELDS),
               ratios=model['compress_ratios'][:cfg['layers']], code=sha256(Path(__file__)))
    if sys.argv[1] == 'prepare':
        for file, digest in json.loads((root / 'manifest.json').read_text())['files'].items():
            if sha256(root / file) != digest:
                raise ValueError(file)
    rows = read_rows()
    parts = [[r for r in rows if r['split'] == cfg['split'] and r['task'] == task]
             for task in TASKS]
    order = [r for group in zip(*parts, strict=True) for r in group]
    tokens = np.load(root / 'tokens.npy', mmap_mode='r')
    assert tokens.shape == (len(rows), cfg['length'])
    assert 0 < cfg['smoke_per_task'] <= len(parts[0]) and cfg['save_every'] > 0
    for r in order:
        assert rows[r['id']] == r
        for lo, hi in spans(r):
            assert (lo, hi) == (0, 0) or 0 <= lo < hi <= cfg['length']
    assert all(a['group'] == b['group'] and spans(a) == spans(b)
               for a, b in zip(parts[2], parts[3], strict=True))
    manifest = folder / 'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != cfg:
            raise ValueError('Configuration changed. Choose a new RUN_NAME.')
    elif sys.argv[1] == 'prepare':
        (folder / 'features').mkdir(parents=True, exist_ok=True)
        write_json(manifest, cfg)
    return cfg, folder, order, tokens


def batches(cfg, folder, rows):
    smoke = len(TASKS) * cfg['smoke_per_task']
    for lo, hi in [(0, smoke), (smoke, len(rows))]:
        for i in range(lo, hi, cfg['save_every']):
            yield folder / 'features' / f'{i:05d}.npz', rows[i:min(hi, i+cfg['save_every'])]


def check(data, rows, cfg):
    x = data['metrics']
    assert data['ids'].tolist() == [r['id'] for r in rows]
    assert data['pred'].shape == (len(rows),)
    assert x.shape == (len(rows), cfg['layers'], cfg['heads'], len(FIELDS))
    if not np.isfinite(x).all() or not np.allclose(x[..., :3].sum(-1), 1, atol=1e-4):
        raise ValueError('Invalid probability or nonfinite metrics')
    if x[..., -1].max() > float(os.environ['MAX_AV_ERROR']):
        raise ValueError(f'AV reconstruction error {x[..., -1].max()}')
    return x


@torch.inference_mode()
def run(cfg, folder, rows, tokens, rank):
    from extract import load_backbone
    remaining = []
    done = 0
    for path, group in batches(cfg, folder, rows):
        if path.exists():
            with np.load(path) as d:
                check(d, group, cfg)
            done += len(group)
        else:
            remaining.append((path, group))
    if not remaining:
        return
    if rank == 0:
        print('Loading TP4', cfg['model'], 'completed', done)
    backbone, _ = load_backbone(cfg, rank)
    import model
    original = model.sparse_attn
    records = []

    def observe(q, kv, sink, idx, scale):
        out = original(q, kv, sink, idx, scale)
        ratio = cfg['ratios'][len(records)]
        records.append(measure(q, kv, sink, idx, scale, out, ratio, bounds))
        return out

    model.sparse_attn = observe
    dist.barrier(device_ids=[rank])
    start = time.monotonic()
    initial = done
    try:
        for path, group in remaining:
            results, predictions = [], []
            for row in group:
                bounds = spans(row)
                records.clear()
                x = torch.tensor(tokens[row['id']].copy(), device='cuda', dtype=torch.long)[None]
                pred, logits, _ = backbone(x, 0)
                assert len(records) == cfg['layers'] and torch.equal(pred, logits.argmax(-1))
                local = torch.stack(records)
                gathered = [torch.empty_like(local) for _ in range(dist.get_world_size())]
                dist.all_gather(gathered, local)
                if rank == 0:
                    results.append(torch.cat(gathered, 1).cpu().numpy())
                    predictions.append(pred.item())
            done += len(group)
            if rank == 0:
                data = dict(ids=np.array([r['id'] for r in group]), pred=np.array(predictions),
                            metrics=np.stack(results))
                values = check(data, group, cfg)
                temp = path.with_suffix('.tmp')
                with temp.open('wb') as stream:
                    np.savez(stream, **data)
                temp.replace(path)
                avg = (time.monotonic()-start)/(done-initial)
                print(f'{done}/{len(rows)} {avg:.2f} s/example ETA {(len(rows)-done)*avg/3600:.2f} h',
                      'max AV error', values[..., -1].max(), 'rank0 peak GiB',
                      round(torch.cuda.max_memory_reserved()/2**30, 2))
                if done == cfg['smoke_per_task'] * len(TASKS):
                    print('SMOKE_PASSED')
            dist.barrier(device_ids=[rank])
    finally:
        model.sparse_attn = original


def analyze(cfg, folder, rows):
    sums = {t: np.zeros((cfg['layers'], cfg['heads'], len(FIELDS))) for t in TASKS}
    correct = dict.fromkeys(TASKS, 0)
    n = len(rows) // len(TASKS)
    for path, group in batches(cfg, folder, rows):
        with np.load(path) as d:
            metrics = check(d, group, cfg)
            for row, pred, x in zip(group, d['pred'], metrics, strict=True):
                task = row['task']
                sums[task] += x
                correct[task] += int(pred == row['answer_id'])
    means = {t: x/n for t, x in sums.items()}
    write_json(folder / 'accuracy.json', dict(samples_per_task=n, correct=correct))
    with (folder / 'heads.csv').open('w', newline='') as out, (folder / 'contrasts.csv').open('w', newline='') as diff:
        writer, contrasts = csv.writer(out), csv.writer(diff)
        writer.writerow(['task', 'layer', 'head', 'n', *FIELDS])
        contrasts.writerow(['layer', 'head', 'double_target_minus_other', 'hop2_minus_hop1_edge2'])
        for i, h in np.ndindex(cfg['layers'], cfg['heads']):
            for task, arr in means.items():
                values = arr[i, h].tolist()
                if task == 'single':
                    values[4] = values[6] = ''
                writer.writerow([task, i+1, h, n, *values])
            # Both hop tasks include exactly the same graphs in the same order.
            contrasts.writerow([i+1, h, means['double'][i,h,3]-means['double'][i,h,4],
                                means['hop2'][i,h,4]-means['hop1'][i,h,4]])


if __name__ == '__main__':
    config, output, samples, inputs = setup()
    if sys.argv[1] == 'prepare':
        print('PREPARED', len(samples), config['split'], config['layers'], config['heads'])
    elif sys.argv[1] == 'analyze':
        analyze(config, output, samples)
    else:
        local_rank = int(os.environ['LOCAL_RANK'])
        assert torch.cuda.device_count() == int(os.environ['TP'])
        torch.cuda.set_device(local_rank)
        torch.set_num_threads(4)
        dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
        try:
            run(config, output, samples, inputs, local_rank)
        finally:
            dist.destroy_process_group()
