"""Offline description of refreshes within the Decoder's shared 1:1 Global KV."""
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from dataset import TASKS, sha256
from records import read_rows, write_json

root, data, out = (Path(os.environ[k]) for k in ('HEAD_RUN', 'DATA_DIR', 'RESULT_DIR'))
seed, draws = (int(os.environ[k]) for k in ('SEED', 'BOOTSTRAPS'))
cfg = json.loads((root/'config.json').read_text())
positions = json.loads((root/'positions.json').read_text())
assert sha256(data/'manifest.json') == cfg['dataset']
assert sha256(data/'examples.jsonl') == json.loads((data/'manifest.json').read_text())['files']['examples.jsonl']
src = [21,25,29,33,37]
indices = [cfg['index_sources'].index(s) for s in src]
assert all(cfg['ratios'][s-1]==1 for s in src)
rows = {r['id']:r for r in read_rows() if r['split']=='test'}
assert Counter(r['task'] for r in rows.values())==dict.fromkeys(TASKS,240)
seen=set()
pairs=defaultdict(list)
coverage=Counter()
for file in sorted((root/'test').glob('*_clean.npz')):
    with np.load(file,allow_pickle=False) as batch:
        ids, slots = batch['ids'].tolist(),batch['slots'].astype(np.int32)
    assert slots.shape==(len(ids),8,4,512)
    for i,z in zip(ids,slots,strict=True):
        r=rows[i]
        assert i not in seen and file.stem==r['group']+'_clean'
        seen.add(i)
        t=r['task']
        family='graph' if t.startswith('hop') else t
        names=cfg['positions'][family]
        assert positions[str(i)]['pos'][names.index('last')]==cfg['length']-1
        for pos in ['last','question_mark']:
            q=names.index(pos)
            ix=z[indices,q,:]
            assert ix.min()>=0 and ix.max()<=positions[str(i)]['pos'][q] and np.all(np.diff(ix,axis=1)>0)
            sets=[set(v.tolist()) for v in ix]
            for j,(a,b) in enumerate(zip(sets,sets[1:])):
                keep=len(a & b)
                assert keep==np.intersect1d(ix[j],ix[j+1],assume_unique=True).size
                pairs[pos,src[j],src[j+1]].append((i,512-keep))
            for j,s in enumerate(sets):
                value=positions[str(i)]['spans'][0][1]-1
                coverage[t,src[j],pos]+=int(value in s)
assert seen==set(rows)
for r in csv.DictReader((root/'test_routes.csv').open()):
    s,pos=int(r['index_source']),r['position']
    if s in src and pos in ('last','question_mark'):
        assert abs(coverage[r['task'],s,pos]/int(r['n'])-float(r['value_a_hit']))<1e-8
print('Verified',len(seen),'unique prompts and first-value coverage against Head 2.')
summary={}
with (out/'turnover.csv').open('w',newline='') as stream:
    w=csv.writer(stream)
    w.writerow(['position','from_layer','to_layer','task','n','groups','new_slots_mean','new_fraction','ci025','ci975'])
    for (pos,a,b),v in pairs.items():
        tab={}
        for task in TASKS:
            sub=[(i,n) for i,n in v if rows[i]['task']==task]
            g,idx=np.unique([rows[i]['group'] for i,_ in sub],return_inverse=True)
            changes=np.array([n for _,n in sub])/512
            group_mean=np.bincount(idx,weights=changes)/np.bincount(idx)
            assert np.isclose(group_mean.mean(),changes.mean())
            rng=np.random.default_rng(seed)
            samples=group_mean[rng.integers(len(g),size=(draws,len(g)))].mean(1)
            w.writerow([pos,a,b,task,len(sub),len(g),changes.mean()*512,changes.mean(),*np.quantile(samples,[.025,.975])])
            tab[task]=round(100*changes.mean(),3)
        tab['all']=round(100*np.mean([n/512 for _,n in v]),3)
        print(pos,a,b,tab)
        summary[f'{pos}_{a}_{b}']=tab
write_json(out/'summary.json',dict(metric='100 * (512 - common IDs) / 512',seed=seed,draws=draws,
           source=sha256(root/'config.json'),dataset=cfg['dataset'],test_prompts=len(seen),pct=summary))
