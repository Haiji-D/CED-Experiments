"""Time-boxed Head experiment. All decisions about heads use validation only."""
import csv
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

import profile_heads as ph
from dataset import TASKS, sha256
from records import write_json

env = os.environ
ROOT = Path(env['NIGHT_DIR'])
SEED = int(env['SELECT_SEED'])
K = int(env['HEADS_PER_HALF'])


def prepare():
    val = ph.setup()
    env.update(SPLIT='test', RESULT_DIR=str(ROOT))
    test = ph.setup()
    cfg = dict(code=sha256(Path(__file__)), seed=SEED, per_half=K,
               validation=sha256(val[1]/'config.json'), test=sha256(ROOT/'config.json'))
    manifest = ROOT/'night.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != cfg:
            raise ValueError('Choose a fresh NIGHT_NAME for changed settings')
    elif sys.argv[1] == 'prepare':
        write_json(manifest, cfg)
    assert 1 <= K <= 16
    assert not {r['group'] for r in val[2]} & {r['group'] for r in test[2]}
    return val, test


def selection(folder):
    with (folder/'contrasts.csv').open() as stream:
        scores = list(csv.DictReader(stream))
    rng = random.Random(SEED)
    plan = {}
    for task, key in [('color','double_target_minus_other'), ('graph','hop2_minus_hop1_edge2')]:
        chosen = []
        for lo, hi in [(3,20), (21,40)]:
            pool = [r for r in scores if lo <= int(r['layer']) <= hi]
            pool.sort(key=lambda r: -float(r[key]))
            chosen.extend([[int(r['layer']), int(r['head'])] for r in pool[:K]])
        control = []
        for layer, head in chosen:
            pool = [h for h in range(64) if [layer,h] not in chosen+control]
            control.append([layer,rng.choice(pool)])
        plan[task] = dict(candidate=chosen, random=control)
    return plan


def units(rows):
    # Each round contains intact Double groups and matched Hop1/Hop2 examples.
    # Three rounds include twelve examples per task and two full Single groups.
    parts = {t: [r for r in rows if r['task'] == t] for t in TASKS}
    for i in range(0, len(parts['double']), 4):
        yield parts['double'][i:i+4]
        yield [r for j in range(i,i+4) for r in (parts['hop1'][j],parts['hop2'][j])]
        if i % 12 != 8:
            j = i//12*12 + (i%12)//4*6
            yield parts['single'][j:j+6]


def family(row):
    return 'graph' if row['task'].startswith('hop') else 'color'


def score(logits, row):
    z = logits[0].float()
    gold = z[row['answer_id']]
    best, ids = z.topk(2)
    rival = torch.where(ids[0] == row['answer_id'], best[1], best[0])
    return torch.stack([z.argmax().float(), gold-z.logsumexp(0), gold-rival])


def save(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **data)
    tmp.replace(path)


class Recorder:
    def __init__(self, model, cfg, rank):
        self.original = model.sparse_attn
        self.cfg = cfg
        self.rank = rank
        model.sparse_attn = self.observe

    def observe(self, q, kv, sink, idx, scale):
        out = self.original(q, kv, sink, idx, scale)
        layer = self.layer
        self.layer += 1
        if self.mask is None:
            self.records.append(ph.measure(q,kv,sink,idx,scale,out,
                                           self.cfg['ratios'][layer],self.bounds))
        else:
            for l,h in self.mask:
                if l == layer+1 and h//out.size(2) == self.rank:
                    out[0,-1,h%out.size(2)].zero_()
                    self.erased += 1
        return out

    @torch.inference_mode()
    def forward(self, backbone, tokens, row, mask=None):
        self.layer, self.erased = 0, 0
        self.records, self.bounds, self.mask = [], ph.spans(row), mask
        x = torch.tensor(tokens[row['id']].copy(), device='cuda', dtype=torch.long)[None]
        pred, logits, _ = backbone(x, 0)
        assert self.layer == self.cfg['layers'] and torch.equal(pred, logits.argmax(-1))
        result = score(logits,row).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError(row['id'])
        if mask is not None:
            assert self.erased == sum(h//16 == self.rank for _,h in mask)
            return result
        local = torch.stack(self.records)
        all_heads = [torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(all_heads,local)
        return result, torch.cat(all_heads,1).cpu().numpy() if self.rank == 0 else None


def work(val, test, rank):
    from extract import load_backbone
    model_state = None
    start = time.monotonic()
    forwards = 0
    timer = torch.zeros(1,device='cuda',dtype=torch.long)

    def ready(n):
        nonlocal model_state, start
        if rank == 0:
            left = int(env['END_TIME'])-time.time()-int(env['RESERVE_SECONDS'])
            estimate = (time.monotonic()-start)/forwards if forwards else 12
            timer.fill_(int(left > n*estimate*1.05))
            if left <= n*estimate*1.05:
                print('BUDGET_STOP', forwards, 'new forwards')
        dist.broadcast(timer,src=0)
        if not timer.item():
            return False
        if model_state is None:
            if rank == 0:
                print('Loading 1017 TP4')
            backbone, tokenizer = load_backbone(val[0],rank)
            import model
            model_state = (Recorder(model,val[0],rank),backbone)
            dist.barrier(device_ids=[rank])
            start = time.monotonic()
        return True

    for cfg, folder, rows, tokens in (val,test):
        for path, group in ph.batches(cfg,folder,rows):
            if path.exists():
                with np.load(path) as data:
                    ph.check(data,group,cfg)
                    if folder == ROOT:
                        assert data['scores'].shape == (len(group),3)
                continue
            if not ready(len(group)):
                return
            observer, backbone = model_state
            results = [observer.forward(backbone,tokens,r) for r in group]
            forwards += len(group)
            if rank == 0:
                scores = np.stack([r[0] for r in results])
                data = dict(ids=np.array([r['id'] for r in group]),pred=scores[:,0].astype(int),
                            scores=scores,metrics=np.stack([r[1] for r in results]))
                ph.check(data,group,cfg)
                save(path,data)
                done = int(path.stem)+len(group)
                print(cfg['split'],done,'/',len(rows),'s/fwd',round((time.monotonic()-start)/forwards,2),
                      'max AV error',data['metrics'][...,-1].max())
                if done == 4*cfg['smoke_per_task']:
                    print('SMOKE_PASSED')
            dist.barrier(device_ids=[rank])
        if rank == 0:
            ph.analyze(cfg,folder,rows)
            if folder == val[1]:
                write_json(ROOT/'heads_selected.json',selection(folder))
            print(cfg['split'],'PROFILE_COMPLETE')
        dist.barrier(device_ids=[rank])

    plan = json.loads((ROOT/'heads_selected.json').read_text())
    for i, group in enumerate(units(test[2])):
        path = ROOT/f'paired_{i:03d}.npz'
        if path.exists():
            with np.load(path) as d:
                validate_pair(d,group)
            continue
        if not ready(2*len(group)):
            return
        observer, backbone = model_state
        results = [[observer.forward(backbone,test[3],r,plan[family(r)][condition])
                    for condition in ('candidate','random')] for r in group]
        forwards += 2*len(group)
        if rank == 0:
            data = dict(ids=np.array([r['id'] for r in group]),scores=np.array(results))
            validate_pair(data,group)
            save(path,data)
            print('PAIRED',i+1,'new forwards',forwards,'remaining minutes',
                  round((int(env['END_TIME'])-time.time())/60,1))
        dist.barrier(device_ids=[rank])


def validate_pair(d,group):
    assert d['ids'].tolist() == [r['id'] for r in group]
    assert d['scores'].shape == (len(group),2,3) and np.isfinite(d['scores']).all()


def report(val,test):
    clean = {}
    counts = {}
    for cfg,folder,rows,_ in (val,test):
        count = 0
        for path,group in ph.batches(cfg,folder,rows):
            if path.exists():
                with np.load(path) as d:
                    ph.check(d,group,cfg)
                    count += len(group)
                    if folder == ROOT:
                        clean.update(zip(d['ids'],d['scores'],strict=True))
        counts[cfg['split']] = count
        if count == len(rows):
            ph.analyze(cfg,folder,rows)
    if counts['test'] == len(test[2]) and counts['val'] == len(val[2]):
        plan = selection(val[1])
        with (ROOT/'replication.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['family','set','layer','head','validation_contrast','test_contrast'])
            tables = []
            for folder in [val[1],ROOT]:
                with (folder/'contrasts.csv').open() as stream:
                    tables.append({(int(r['layer']),int(r['head'])):r for r in csv.DictReader(stream)})
            for name,key in [('color','double_target_minus_other'),('graph','hop2_minus_hop1_edge2')]:
                for condition,pairs in plan[name].items():
                    for l,h in pairs:
                        w.writerow([name,condition,l,h,*[t[l,h][key] for t in tables]])
    summary = {}
    with (ROOT/'paired.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','group','task','gold','condition','prediction','logp','margin'])
        for i,group in enumerate(units(test[2])):
            path = ROOT/f'paired_{i:03d}.npz'
            if not path.exists():
                continue
            with np.load(path) as d:
                validate_pair(d,group)
                for row,ablation in zip(group,d['scores'],strict=True):
                    idx = row['id']
                    values = np.vstack([clean[idx],ablation])
                    for name,(pred,logp,margin) in zip(('clean','candidate','random'),values):
                        w.writerow([idx,row['group'],row['task'],row['answer_id'],name,int(pred),logp,margin])
                    stats = np.column_stack([values[:,0] == row['answer_id'],np.exp(values[:,1]),values[:,1:]])
                    summary.setdefault(row['task'],[]).append(stats)
    result = dict(profile_counts=counts,paired={})
    for task,stats in summary.items():
        m = np.mean(stats,axis=0,dtype=np.float64)
        result['paired'][task] = dict(n=len(stats))
        for label,x in zip(('clean','candidate','random','random_minus_candidate'),[*m,m[2]-m[1]]):
            result['paired'][task][label] = dict(zip(('accuracy','gold_probability','gold_logp','margin'),x.tolist()))
    write_json(ROOT/'summary.json',result)
    print('PROFILE_COUNTS',counts,'PAIRED_COUNTS',{k:len(v) for k,v in summary.items()})


if __name__ == '__main__':
    val,test = prepare()
    if sys.argv[1] == 'prepare':
        groups = list(units(test[2]))
        assert sorted(r['id'] for g in groups for r in g) == sorted(r['id'] for r in test[2])
        print('PREPARED',len(val[2]),len(test[2]),len(groups),'units')
    elif sys.argv[1] == 'analyze':
        report(val,test)
    else:
        rank = int(env['LOCAL_RANK'])
        assert torch.cuda.device_count() == int(env['TP']) == 4
        torch.cuda.set_device(rank)
        torch.set_num_threads(4)
        dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
        try:
            work(val,test,rank)
        finally:
            dist.destroy_process_group()
