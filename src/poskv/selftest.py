"""Exercise the CPU path on temporary synthetic measurements with real prompt pairs."""
import csv
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

import analyze
from audit import attention_error, check_clean, layer_reference
from runner import Capture, LABELS, MODES, read_rows, save, setup, smoke, write_json


def real_probe_test(cfg, rows):
    # Use the earlier run's final prompt position to exercise full-size probe matrices.
    ref = Path(os.environ['LAYER_REF']).parents[1]/'features'
    states = np.empty((len(rows),cfg['dim']),dtype=np.int16)
    seen = np.zeros(len(rows),dtype=bool)
    for path in sorted(ref.glob('*.npz')):
        with np.load(path) as z:
            ids = z['ids']
            assert not seen[ids].any()
            states[ids] = torch.from_numpy(z['hidden'][:,19]).bfloat16().view(torch.int16).numpy()
            seen[ids] = True
    assert seen.all()
    for i in (0,cfg['schedule'][0][0],len(rows)-1):
        old=layer_reference(os.environ['LAYER_REF'],cfg,rows,i)
        bits=torch.from_numpy(old).bfloat16().view(torch.int16).numpy()
        assert check_clean(bits[:,None],old)==0 and np.array_equal(bits[19],states[i])
    for task in analyze.TASKS:
        part = [r for r in rows if r['task']==task]
        assert len({r['group'] for r in part}) == sum(
            len({r['group'] for r in part if r['split']==split}) for split in ['train','val','test'])
        spec = analyze.design(part,task)
        assert [len(idx) for idx in spec[1].values()]==[720,240,240]
        vals = analyze.fit(states[[r['id'] for r in part]],spec,list(map(float,os.environ['RIDGES'].split())))
        assert all(len(hit)==240 for hit,_,_ in vals.values())
        print('OLD_LAYER1_H20_LAST',task,{k:round(float(a[0].mean()),4) for k,a in vals.items()})
        if task=='double':
            # Simulate identical hidden states before the question changes.
            x=states[[r['id'] for r in part]]
            x[1::2]=x[::2]
            negative=analyze.fit(x,spec,[0.1])
            for key,expected in [('asked_vs_other',0.5),('both_queries_prefer_target',0.)]:
                assert negative[key][0].mean()==negative[key][2]==expected
            print('PAIRED_NULL_OK')


def branch_test():
    cap = Capture.__new__(Capture)
    cap.errors = None
    sink = object()
    cap.model = SimpleNamespace(layers=[SimpleNamespace(attn=SimpleNamespace(attn_sink=sink))]*40)
    idx = torch.arange(640, dtype=torch.int32).expand(1, 3, -1).clone()
    idx[..., 128:] += 16384
    idx[:, 0, 128:] = -1
    def attend(q, kv, s, chosen, scale):
        assert s is sink
        cap.kept = chosen
        return torch.ones((1, 3, 1, 8))
    cap.orig = attend
    for mode, (enc, dec) in MODES.items():
        cap.mode, cap.layer = mode, 0
        for layer in range(1, 41):
            out = cap.attend(None, None, sink, idx[..., :128] if layer<=2 else idx, 1.)
            branch = 'local' if layer<=2 else enc if layer<=20 else dec
            expected = {'both':idx, 'global':idx[..., 128:], 'local':idx[..., :128]}[branch]
            assert torch.equal(expected, cap.kept)
            assert out[:, 0].mean() == int(not (3<=layer<=20 and enc=='global'))
            assert out[:, 1:].min() == 1
    cap.mode, cap.states, cap.pos = 'clean', [], torch.tensor([1, 3])
    x = torch.arange(40).reshape(1, 5, 8).bfloat16()
    cap.capture(SimpleNamespace(hc_pre=lambda a,b:a+b), (), (x, x))
    bits = cap.states[0].view(torch.int16).numpy()
    np.testing.assert_array_equal(analyze.decode(bits), 2*x.float().numpy()[0, [1, 3]])


def numerical_test():
    """Cross-check the production wrapper using dense PyTorch attention on CPU."""
    gen=torch.Generator().manual_seed(42)
    n=1536
    q=torch.randn((1,n,2,8),generator=gen).bfloat16()
    kv=torch.randn((1,2*n,8),generator=gen).bfloat16()
    sink=torch.tensor([.5,-.8])
    pos=[0,1,127,128,n-12,n-1]
    scale=8**-.5
    cap=Capture.__new__(Capture)
    cap.model=SimpleNamespace(layers=[SimpleNamespace(attn=SimpleNamespace(attn_sink=sink))]*40)
    def dense(q,kv,sink,kept,scale):
        y=torch.zeros_like(q)
        for p in pos:
            ids=kept[0,p]
            v=kv[0,ids[ids>=0].long()].float()
            # An extra zero-valued key with a head-specific logit implements the sink.
            vals=torch.cat((v,torch.zeros(1,v.shape[1])))
            mask=torch.zeros(q.size(2),len(vals))
            mask[:,-1]=sink
            y[0,p]=torch.nn.functional.scaled_dot_product_attention(
                q[0,p].float(),vals,vals,attn_mask=mask,scale=scale)
        return y
    cap.orig=dense
    peak=0.
    for layer in (1,2,3,20,21,40):
        idx=torch.full((1,n,128 if layer<=2 else 640),-1,dtype=torch.int32)
        for p in pos:
            local=torch.arange(max(0,p-127),p+1)
            idx[0,p,:len(local)]=local
            if layer>2:
                end=(p+1)//(2 if layer<=20 else 1)
                glob=n+torch.arange(max(0,end-512),end)
                idx[0,p,128:128+len(glob)]=glob
        for mode in MODES:
            cap.layer,cap.mode,cap.errors=layer-1,mode,[]
            out=cap.attend(q,kv,sink,idx,scale)
            err=cap.errors[0].item()
            assert err<.01,(mode,layer,err)
            peak=max(peak,err)
            if layer==3 and mode=='enc_no_local':
                swapped=attention_error(q,kv,sink,idx,scale,out,'enc_no_global',layer).item()
                assert swapped>float(os.environ['MAX_AV_ERROR'])
    print('NUMERICAL_CHECK_OK',peak,'reversed_branch_error',swapped)


def pipeline(root):
    env = os.environ
    cfg = json.loads((Path(env['RESULT_DIR'])/'config.json').read_text())
    raw = read_rows()
    with np.load(env['LAYER_REF']) as ref:
        assert [r['answer_id'] for r in raw] == ref['answer_id'].tolist()
        assert ref['top1'].shape == (4800,40)
    counts, rows, groups = Counter(), [], []
    for ids in cfg['schedule']:
        first = raw[ids[0]]
        key = first['split'], first['task']
        if counts[key] >= 2:
            continue
        counts[key] += 1
        groups.append(list(range(len(rows), len(rows)+len(ids))))
        for i in ids:
            rows.append(dict(raw[i], id=len(rows), pos=[3,4]))
    assert len(rows) == 72
    cfg.update(dim=8, layers=2, schedule=groups, positions={
        'single':['fact1_pre','fact1_value'], 'double':['key_prefix','key_number'],
        'hop1':['space','step'], 'hop2':['space','step']})
    write_json(root/'config.json', cfg)
    write_json(root/'positions.json', [r['pos'] for r in rows])
    (root/'manifest.json').write_bytes((Path(env['DATA_DIR'])/'manifest.json').read_bytes())
    (root/'examples.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    np.savez(root/'ref.npz', top1=np.array([[r['answer_id']] for r in rows]))
    for mode in ['clean', *cfg['modes']]:
        (root/mode).mkdir()
    gen = torch.Generator().manual_seed(2026)
    for ids in groups:
        for mode in ['clean']+(cfg['modes'] if rows[ids[0]]['split']=='test' else []):
            outputs = []
            for i in ids:
                r = rows[i]
                z = np.zeros(3+len(LABELS), np.float32)
                z[0] = r['answer_id'] if mode=='clean' else 0
                z[3+LABELS.index(r['answer'])] = 1.
                h = torch.randn((40,2,8), generator=gen).bfloat16().view(torch.int16).numpy()
                if mode=='clean' and outputs:
                    h[:,0]=outputs[0][1][:,0]
                outputs.append((z,h if mode=='clean' else None))
            save(root,cfg,rows,mode,ids,outputs)
    env.update(RESULT_DIR=str(root), DATA_DIR=str(root), LAYER_REF=str(root/'ref.npz'), BOOTSTRAPS='50')
    analyze.main()
    out = root/'analysis'
    audit = json.loads((out/'kv_audit.json').read_text())
    assert audit['test_samples']==24 and not audit['clean_layer1_prediction_mismatches']
    with (out/'prefix_checks.csv').open() as f:
        checks=list(csv.DictReader(f))
        assert len(checks)==18 and all(r['pairs']==r['identical_before'] and r['identical_at_change']=='0' for r in checks)
    with (out/'kv_effects.csv').open() as f:
        for line in csv.DictReader(f):
            if line['metric']=='accuracy' and line['reference']=='clean':
                assert np.isclose(float(line['reference_minus_condition']),1.)
                assert np.isclose(float(line['ci025']),1.)
    scores = (out/'position_scores.csv').read_bytes()
    assert len(scores.splitlines()) == 1+2*2*11 and len(list(out.glob('*.png'))) == 11
    with (out/'position_scores.csv').open() as f:
        paired=[r for r in csv.DictReader(f) if r['target']=='both_queries_prefer_target']
        assert len(paired)==4 and all(r['n_test']=='4' and r['unit']=='query_pair' and
                                     r['n_groups']=='2' and r['ridge_selected_by']=='asked_color' for r in paired)
    analyze.probes(root,out,cfg,rows,groups)
    assert (out/'position_scores.csv').read_bytes()==scores


if __name__ == '__main__':
    smoke()
    branch_test()
    numerical_test()
    with TemporaryDirectory() as temp, TemporaryDirectory() as prepared:
        os.environ['RESULT_DIR'] = prepared
        _, cfg, _, rows, _ = setup(True)
        print('PREPARED',cfg['forwards'],'forwards',cfg['state_gib'],'GiB hidden')
        real_probe_test(cfg,rows)
        pipeline(Path(temp))
    print('CPU_PIPELINE_PASSED')
