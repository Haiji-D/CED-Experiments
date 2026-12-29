"""Independent checks for the fixed 1017 full-prefill experiment."""
import json
from pathlib import Path

import numpy as np
import torch

from records import extraction_order


def check_pairs(rows, tokens, cfg):
    """Check everything except the intended variation is identical within a pair."""
    for ids in cfg['schedule']:
        group = [rows[i] for i in ids]
        r = group[0]
        assert all(x['group']==r['group'] and x['split']==r['split'] for x in group)
        ref = tokens[ids[0]]
        names = cfg['positions'][r['task']]
        def at(name):
            return r['pos'][names.index(name)]
        def diff(a,b):
            return np.flatnonzero(tokens[a]!=tokens[b]).tolist()
        if r['task']=='single':
            assert len(group)==len({x['answer'] for x in group})==6
            assert all(diff(i,ids[0])==[at('fact1_value')] for i in ids[1:])
        elif r['task']=='double':
            a,b,c,d = ids
            assert [x['position'] for x in group]==[0,1,0,1]
            assert [x['answer'] for x in group[:2]]==[x['answer'] for x in group[2:]][::-1]
            assert diff(a,b)==diff(c,d)==[at('key_number')]
            assert diff(a,c)==diff(b,d)==[at('fact1_value'),at('fact2_value')]
        else:
            a,b = ids
            assert [x['task'] for x in group]==['hop1','hop2']
            assert all(rows[a][k]==rows[b][k] for k in ('start','middle','end','evidence'))
            assert diff(a,b)==[at('step')]
        assert all(x['pos']==r['pos'] for x in group)
        assert at('last')==len(ref)-1 and max(e['stop'] for e in r['evidence'])<=at('query_start')-128
    print('PAIRS_OK',len(cfg['schedule']),'groups')


def attention_error(q, kv, sink, idx, scale, out, mode, layer):
    """Reference from the original (unsliced) indices, before inverse RoPE.

    Infer the branch from the slot's address, independently of choose() and MODES.
    Float64 here only covers a few queries on the first forward of each condition.
    """
    n = q.size(1)
    pos = torch.tensor([0,1,127,128,n-12,n-1],device=q.device,dtype=torch.long)
    full = idx[0].index_select(0,pos).long()
    local = (full>=0) & (full<n)
    glob = full>=n
    # Check the actual causal bounds and slot counts, including the first empty CSA2 row.
    p = pos[:,None]
    bad = (full < -1).any() | (local & ((full>p) | (full<=p-128))).any()
    bad = bad | (local.sum(1)!=(pos+1).clamp_max(128)).any()
    ratio = 2 if layer<=20 else 1
    expected = ((pos+1)//ratio).clamp_max(512) if layer>2 else torch.zeros_like(pos)
    bad = bad | (glob.sum(1)!=expected).any() | (glob & ((full-n+1)*ratio>p+1)).any()
    allowed = local | glob
    if layer>2:
        stage = 'enc' if layer<=20 else 'dec'
        if stage+'_no_global' in mode:
            allowed = local
        elif stage+'_no_local' in mode:
            allowed = glob
    values = kv[0].index_select(0,full.clamp_min(0).flatten()).reshape(*full.shape,-1).double()
    query = q[0].index_select(0,pos).double()
    score = (query @ values.transpose(1,2)) * scale
    score.masked_fill_(~allowed[:,None,:],-torch.inf)
    bias = sink.double()[None,:,None].expand(len(pos),-1,1)
    w = torch.cat((score,bias),dim=-1).softmax(-1)[...,:-1]
    ref = w @ values
    actual = out[0].index_select(0,pos).double()
    rms = (w * values.square().sum(-1)[:,None,:]).sum(-1).sqrt()
    err = (actual-ref).norm(dim=-1)/rms.clamp_min(1e-6)
    return err.max().masked_fill(bad,torch.inf)


def layer_reference(path, cfg, rows, i):
    """Locate a Layer 1 checkpoint by its extraction order, including the smoke prefix."""
    root = Path(path).parents[1]
    meta = json.loads((root/'extraction.json').read_text())
    for key in ('dataset','shards','model','layers','dim','length'):
        if meta[key]!=cfg[key]:
            raise ValueError(f'Incompatible Layer 1 reference: {key}')
    order = extraction_order(rows,meta['smoke_per_task'])
    start = order.index(i)
    smoke = meta['smoke_per_task']*4
    start -= (start-(smoke if start>=smoke else 0))%meta['save_every']
    with np.load(root/'features'/f'{start:05d}.npz') as f:
        return f['hidden'][f['ids'].tolist().index(i)]


def check_clean(bits, reference):
    # H40 is captured by Layer 1 before the real final norm, so allow BF16 rounding.
    last = torch.from_numpy(bits[:,-1].copy()).view(torch.bfloat16).float().numpy()
    err = np.linalg.norm(last-reference,axis=1)/np.maximum(np.linalg.norm(reference,axis=1),1e-8)
    if not np.isfinite(err).all() or err.max()>0.01:
        raise ValueError(f'Clean last state disagrees with Layer 1 at H{err.argmax()+1}: {err.max()}')
    return float(err.max())
