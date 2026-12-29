"""Offline checks on real prompt IDs and temporary synthetic attention observations."""
import csv
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch

from analysis import Profiles, calibrate, contrasts, load, outputs, reached, report, select
from collect import check_metrics, erase, measure, score
from design import (FIELDS, POSITIONS, RATIOS, SOURCES, VALUE, conditions, family,
                    path_for, setup)
from main import save,stop_requested
from extend import coverage


def check_measure():
    # Uniform over three real KV slots and sink. One padded -1 slot.
    q = torch.zeros(1,8,3,2)
    kv = torch.ones(1,12,2)
    ids = torch.tensor([[[7,8,9,-1]]*8])
    m,_ = measure(q,kv,torch.zeros(3),ids,1,torch.full_like(q,.75),2,
                  torch.tensor([6,7]),torch.tensor([[1,3],[3,4],[0,0]]))
    assert m.shape==(2,3,11)
    assert torch.allclose(m[0,0,:3],torch.tensor([.25,.5,.25]))
    assert m[1,1,4]==0 and m[0,1,5:].tolist()==[.5,.25,0,.25,.25,0]
    # Ratio 1. Compare independent per-query reference using actual, uneven scores.
    torch.manual_seed(2026)
    q,kv,sink = torch.randn(1,8,3,2),torch.randn(1,16,2),torch.randn(3)
    idx = torch.tensor([[[i,8,9,10,-1] for i in range(8)]])
    av = torch.zeros_like(q)
    pos = [4,5,6,7]
    ref = []
    for i in pos:
        v = kv[0,[i,8,9,10]]
        w = torch.cat([q[0,i]@v.T*.125,sink[:,None]],-1).softmax(1)
        av[0,i] = w[:,:-1]@v
        ref.append(w[:,2])
    m,_ = measure(q,kv,sink,idx,.125,av,1,torch.tensor(pos),torch.tensor([[0,2]]))
    torch.testing.assert_close(m[...,6],torch.stack(ref))
    assert m[...,4].max()<1e-5
    # Production model sets BF16 as default; extreme finite logits should still normalize.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        extreme,_ = measure(q.bfloat16(),kv.bfloat16(),sink*1e4,idx,1.,av.bfloat16(),
                            1,torch.tensor(pos),torch.tensor([[0,2]]))
        assert extreme.dtype==torch.float32 and torch.isfinite(extreme).all()
        torch.testing.assert_close(extreme[...,:3].sum(-1),torch.ones(4,3,dtype=torch.float32))
    finally:
        torch.set_default_dtype(previous)
    for defect in [np.nan,2.0]:
        failed = m[None,None].numpy().copy()
        failed[0,0,2,1,0]=defect
        try:
            check_metrics(failed,[17],dict(max_av_error=.05))
        except ValueError as error:
            assert 'id=17 layer=1 query=2 head=1' in str(error)
        else:
            raise AssertionError('Invalid attention row accepted')
    for rank in range(4):
        out = torch.ones(1,8,16,2)
        assert erase(out,rank,[(0,0),(17,1),(37,2),(63,3)],pos)==1
        assert (out[0,:,:,0]==0).nonzero().tolist()==[[pos[rank],[0,1,5,15][rank]]]
    z = torch.tensor([[3.,4.,5.,1.]])
    assert score(z,1,torch.tensor([0,2]))[[0,2,3,4]].tolist()==[2.,-1.,3.,5.]


def synthetic(g,sites):
    records = []
    for row in g:
        s = np.zeros(25,np.float32)
        s[0] = row['answer_id']
        if sites:
            s[2] = -1
        rec = {'scores':s}
        if not sites:
            x = np.zeros((40,4,64,len(FIELDS)),np.float32)
            x[...,0] = 1
            x[2:,...,:2] = .5
            x[...,3] = np.linspace(.1,2.,64)
            slots = []
            for source in SOURCES:
                targets = {(hi-1)//RATIOS[source-1] for lo,hi in row['spans']}
                pool = sorted(
                    targets | set([i for i in range(600) if i not in targets][:512-len(targets)]))
                slots.append([pool]*4)
            for l in (2,20):
                if row['task']=='double':
                    x[l,3,3,VALUE:VALUE+2]=.18
                    x[l,0,5,VALUE]=.12
                elif row['task']=='hop1':
                    x[l,2,7,VALUE]=.18
                elif row['task']=='hop2':
                    x[l,1,8,VALUE+1]=.16
            x[...,5:VALUE]=x[...,VALUE:]
            rec.update(metrics=x,slots=np.array(slots,np.int16))
        records.append(rec)
    return records


def check_setup(tmp):
    os.environ.update(RESULT_DIR=tmp, MIN_GROUPS='2', BOOTSTRAPS='50')
    root,cfg,tokens,val,test = setup(check_files=True)
    assert setup()[1]==cfg
    assert len(set(r['id'] for g in val+test for r in g)) == sum(map(len,val+test))
    assert not set(r['group'] for g in val for r in g) & set(r['group'] for g in test for r in g)
    print('REAL_DATA_OK',sum(map(len,val)),sum(map(len,test)))
    for g in val+test:
        assert all(len(r['pos'])==len(POSITIONS[family(r)]) for r in g)
    gs = [next(g for g in test if family(g[0])==f) for f in ('double','graph','single')]
    val = [g for f in ('double','graph') for g in [g for g in val if family(g[0])==f][:2]]
    for g in val:
        d = save(path_for(root,g,'clean'),g,[],synthetic(g,[]),cfg)
        hits = reached(d['slots'],g)
        assert not hits[:,:2].any() and hits[:,2:,:,:2].all()
        if family(g[0])=='graph':
            hits[0,...,1]=False
            assert not list(contrasts(g,d['metrics'],hits))[1][3].any()
    plan = calibrate(root,cfg,val)
    assert calibrate(root,cfg,val)==plan
    assert not select(Profiles(),cfg)['select']['enc']['candidate']
    for role,(head,pos) in zip(('joint','select','first','second'),((3,3),(5,0),(7,2),(8,1))):
        for stage,l in [('enc',3),('dec',21)]:
            spec = plan[role][stage]
            assert spec['candidate']==[[l,head,pos]]
            cl,ch,cp = spec['control'][0]
            assert (cl,cp)==(l,pos) and ch not in (3,5,7,8)
    for g in gs:
        for name,sites in conditions(g,plan).items():
            path = path_for(root,g,name)
            save(path,g,sites,synthetic(g,sites),cfg)
            load(root,g,name,sites,cfg)
    report(root,cfg,val,gs)
    summary = json.loads((root/'summary.json').read_text())
    assert summary['completed_comparisons']['hop2/second_dec']==1
    assert summary['completed_comparisons']['double/select_enc']==4
    assert len(list(csv.DictReader((root/'replication.csv').open())))==32
    path_for(root,gs[0],'select_enc_control').unlink()
    from analysis import effect_table
    assert 'double/select_enc' not in effect_table(root,cfg,gs,plan)
    r = gs[1][1]
    score_row = np.zeros(25)
    score_row[0] = r['answer_id']
    score_row[cfg['labels'].index(r['end'])+3]=4
    score_row[cfg['labels'].index(r['middle'])+3]=7
    assert outputs(r,score_row,cfg)['D_minus_B']==-3
    stats = coverage(root,val,gs,plan)
    assert stats['remaining']==4 and stats['complete_test_groups']==2
    assert stats['remaining_by_task']=={'double':4}
    assert len(test)==340 and sum(map(len,test))==960
    os.environ['END_TIME']='1'
    (root/'start_epoch').write_text('1')
    assert not stop_requested(root)
    (root/'STOP').touch()
    assert stop_requested(root)
    (root/'STOP').unlink()
    assert not stop_requested(root)


if __name__=='__main__':
    check_measure()
    with tempfile.TemporaryDirectory() as tmp:
        check_setup(tmp)
    print('HEAD2_TESTS_PASSED')
