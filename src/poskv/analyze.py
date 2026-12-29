"""CPU-only analysis of the frozen position tensors and matched branch scores."""
import csv
import json
import os
from pathlib import Path
from collections import defaultdict

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from dataset import COLORS, LETTERS, TASKS, sha256
from runner import paths, checked, write_json, LABELS
from records import read_rows

ENV = os.environ


def weights(rows,cfg):
    groups,inverse = np.unique([r['group'] for r in rows],return_inverse=True)
    n = len(groups)
    rng = np.random.default_rng(cfg['seed'])
    draws = rng.multinomial(n,np.full(n,1/n),size=int(ENV['BOOTSTRAPS']))
    return draws[:,inverse]/(n*np.bincount(inverse)[inverse])


def metrics(r,z,cfg):
    pred,logp,margin = z[:3]
    l = dict(zip(LABELS,z[3:].astype(float),strict=True))
    ids = dict(zip(LABELS,cfg['label_ids'],strict=True))
    out = dict(accuracy=float(pred==r['answer_id']),gold_logp=logp,
               gold_probability=np.exp(float(logp)),vocab_margin=margin)
    if r['task']=='double':
        other = r['evidence'][1-r['position']]['text'].split()[-1]
        out.update(target_minus_other=l[r['answer']]-l[other], predict_other=float(pred==ids[other]))
    if r['task'].startswith('hop'):
        a,b,d = (r[k] for k in ('start','middle','end'))
        ref = np.mean([l[k] for k in LETTERS if k not in (a,b,d)])
        out.update(D_minus_B=l[d]-l[b],D_minus_rest=l[d]-ref,B_minus_rest=l[b]-ref,
                   predict_D=float(pred==ids[d]),predict_B=float(pred==ids[b]))
    return out


def prefix_controls(root,out,cfg,rows,groups):
    """Before a one-token change, a causal model has the same input prefix.

    Report deviations rather than silently treating numerical jitter as signal.
    """
    totals=defaultdict(list)
    for ids in groups:
        r=rows[ids[0]]
        task=r['task']
        if task=='single':
            change='fact1_value'
            pairs=[(0,i) for i in range(1,6)]
        elif task=='double':
            change='key_number'
            pairs=[(0,1),(2,3)]
        else:
            change='step'
            pairs=[(0,1)]
        j=cfg['positions'][task].index(change)
        assert j>=1 and r['pos'][j]-r['pos'][j-1]==1
        _,path=paths(root,rows,'clean',ids)
        x=decode(np.load(path,mmap_mode='r')[:,:cfg['layers'],j-1:j+1])
        for a,b in pairs:
            diff=np.linalg.norm(x[a]-x[b],axis=-1)
            rms=np.maximum(np.linalg.norm(x[a],axis=-1),1e-8)
            totals[task if task!='hop1' else 'graph',r['split'],change].append(diff/rms)
    with (out/'prefix_checks.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['family','split','change','layer','pairs','identical_before','max_relative_diff_before',
                    'identical_at_change','mean_relative_diff_at_change'])
        for key,values in totals.items():
            a=np.stack(values)
            if np.any(a[:,:,0]>0) or np.any(a[:,:,1]==0):
                print('PREFIX_CHECK_REVIEW',*key,'max before',a[:,:,0].max(),'same at change',int((a[:,:,1]==0).sum()))
            for layer in range(cfg['layers']):
                before,at=a[:,layer].T
                w.writerow([*key,layer+1,len(a),int((before==0).sum()),before.max(),int((at==0).sum()),at.mean()])


def kv_analysis(root,out,cfg,rows,groups,reference):
    # Require every row of a background in every comparison.
    scores = defaultdict(dict)
    mismatches = []
    for ids in groups:
        is_test = rows[ids[0]]['split']=='test'
        for mode in ['clean']+(cfg['modes'] if is_test else []):
            batch = checked(root,cfg,rows,mode,ids)
            for i,z in zip(ids,batch,strict=True):
                if mode=='clean' and z[0]!=reference[i]:
                    mismatches.append(i)
                if is_test:
                    scores[i][mode] = z
    modes = ['clean',*cfg['modes']]
    assert len(scores)==sum(r['split']=='test' for r in rows)
    with (out/'kv_trials.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['id','group','task','answer','mode','pred_id','gold_logp','vocab_margin',*LABELS])
        for i in sorted(scores):
            r=rows[i]
            for mode in modes:
                z=scores[i][mode]
                w.writerow([i,r['group'],r['task'],r['answer'],mode,int(z[0]),*z[1:]])
    table={}
    for task in TASKS:
        part=[rows[i] for i in sorted(scores) if rows[i]['task']==task]
        by_mode={}
        for mode in modes:
            items=[metrics(r,scores[r['id']][mode],cfg) for r in part]
            by_mode[mode]={k:np.array([s[k] for s in items],float) for k in items[0]}
        table[task]=part,by_mode
    h1,x1=table['hop1']
    h2,x2=table['hop2']
    assert [r['group'] for r in h1]==[r['group'] for r in h2]
    graph_keys=['D_minus_B','D_minus_rest','B_minus_rest','predict_B','predict_D']
    table['hop2_minus_hop1']=h2,{m:{k:x2[m][k]-x1[m][k] for k in graph_keys} for m in modes}
    joint='enc_no_local_dec_no_global'
    with (out/'kv_effects.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['task','metric','n','groups','reference','condition','reference_mean',
                    'condition_mean','reference_minus_condition','ci025','ci975'])
        for task,(part,values) in table.items():
            wt=weights(part,cfg)
            for metric in values['clean']:
                v={k:d[metric] for k,d in values.items()}
                pairs=[('clean',m,v['clean'],v[m]) for m in cfg['modes']]
                if {joint,'enc_no_local','dec_no_global'}.issubset(v):
                    pairs.extend([
                        ('enc_no_local',joint,v['enc_no_local'],v[joint]),
                        ('dec_no_global',joint,v['dec_no_global'],v[joint]),
                        ('DG_loss_with_EL_off','DG_loss_with_EL_on',
                         v['enc_no_local']-v[joint],v['clean']-v['dec_no_global'])])
                for ref,mode,a,b in pairs:
                    ci=np.quantile(wt@(a-b),[.025,.975])
                    w.writerow([task,metric,len(part),len({r['group'] for r in part}),ref,mode,
                                a.mean(),b.mean(),(a-b).mean(),*ci])
    write_json(out/'kv_audit.json',dict(clean_layer1_prediction_mismatches=mismatches,
               test_samples=len(scores),test_forwards=len(scores)*len(modes)))
    print('KV_ANALYSIS_COMPLETE',len(scores),'test prompts. Layer1 mismatches',len(mismatches))


def targets(task,part):
    if task=='single':
        return {'color':np.array([COLORS.index(r['answer']) for r in part])}
    if task=='double':
        colors=np.array([[COLORS.index(e['text'].split()[-1]) for e in r['evidence']] for r in part])
        return {'first_color':colors[:,0],'second_color':colors[:,1],
                'asked_position':np.array([r['position'] for r in part]),
                'asked_color':np.array([COLORS.index(r['answer']) for r in part])}
    return {k:np.array([LETTERS.index(r[k]) for r in part]) for k in ['middle','end']}


def decode(bits):
    # Exact BF16 to float32 conversion without an FP16 intermediate.
    return (bits.view(np.uint16).astype(np.uint32)<<16).view(np.float32)


def design(part,task):
    t=targets(task,part)
    idx={split:np.flatnonzero([r['split']==split for r in part]) for split in ('train','val','test')}
    train=idx['train']
    matrices=[]
    names={}
    offset=0
    for name,y in t.items():
        size=2 if name=='asked_position' else (16 if task.startswith('hop') else 6)
        matrices.append(np.eye(size)[y[train]])
        names[name]=slice(offset,offset+size)
        offset+=size
    return t,idx,np.concatenate(matrices,axis=1),names


def fit(bits,spec,grid):
    # Dual ridge classifier with unpenalized intercept; one factorization for all targets.
    labels,idx,y,columns=spec
    x=decode(bits)
    assert np.isfinite(x).all()
    train=idx['train']
    rest=np.concatenate((idx['val'],idx['test']))
    x-=x[train].mean(axis=0,dtype=np.float64).astype(np.float32)
    sd=x[train].std(axis=0,dtype=np.float64).astype(np.float32)
    x/=np.where(sd>0,sd,1.)
    a=x[train]
    gram=(x@a.T).astype(np.float64)/x.shape[1]
    kernel=gram[train]
    cross=gram[rest]
    intercept=y.mean(0)
    kernel=(kernel+kernel.T)*.5
    scores=[]
    for ridge in grid:
        k=kernel.copy()
        k.flat[::len(k)+1]+=ridge
        coeff=cho_solve(cho_factor(k,check_finite=False),y-intercept,check_finite=False)
        scores.append(cross@coeff+intercept)
    scores=np.array(scores)
    nval=len(idx['val'])
    result={}
    for name,col in columns.items():
        correct=scores[:,:nval,col].argmax(-1)==labels[name][idx['val']]
        val=correct.mean(-1)
        best=int(val.argmax())
        test=scores[best,nval:,col]
        result[name]=(test.argmax(-1)==labels[name][idx['test']],grid[best],val[best])
        if name=='asked_color':
            # Derive both summaries from the same validation-selected six-way readout.
            ids=rest
            target=labels[name][ids]
            other=np.where(labels['asked_position'][ids]==0,
                           labels['second_color'][ids],labels['first_color'][ids])
            chosen=scores[best,:,col]
            delta=chosen[np.arange(len(ids)),target]-chosen[np.arange(len(ids)),other]
            prefer=(delta>0).astype(float)+.5*(delta==0)
            result['asked_vs_other']=(prefer[nval:],grid[best],prefer[:nval].mean())
            assert nval%2==0 and len(test)%2==0
            both=(delta[::2]>0)&(delta[1::2]>0)
            # Duplicating the pair indicator gives each background its original bootstrap weight.
            result['both_queries_prefer_target']=(np.repeat(both[nval//2:],2),grid[best],both[:nval//2].mean())
    return result


def blocks(root,cfg,rows,groups,task):
    # Bound memory below the CPU node's cgroup cap. Read contiguous layer slices from each file.
    subset=[g for g in groups if any(rows[i]['task']==task for i in g)]
    ids=sorted(i for g in subset for i in g if rows[i]['task']==task)
    part=[rows[i] for i in ids]
    if task=='double':
        assert all(a['group']==b['group'] and a['position']==0 and b['position']==1 and
                   a['evidence']==b['evidence'] for a,b in zip(part[::2],part[1::2],strict=True))
    index={i:j for j,i in enumerate(ids)}
    def layers(lo,hi):
        buf=np.empty((hi-lo,len(cfg['positions'][task]),len(ids),cfg['dim']),dtype=np.int16)
        for g in subset:
            _,h=paths(root,rows,'clean',g)
            x=np.load(h,mmap_mode='r')
            for k,i in enumerate(g):
                if i in index:
                    buf[:,:,index[i],:]=x[k,lo:hi]
        return buf
    return part,layers


def probes(root,out,cfg,rows,groups):
    grid=list(map(float,ENV['RIDGES'].split()))
    block=int(ENV.get('PROBE_LAYER_BLOCK','4'))
    assert min(grid)>0 and block>0
    # Shard the expensive CPU fits so analysis can resume independently of extraction.
    signature=dict(data=sha256(root/'config.json'),code=sha256(Path(__file__)),grid=grid,
                   bootstraps=int(ENV['BOOTSTRAPS']))
    cache=out/'probes'
    cache.mkdir(exist_ok=True)
    meta=cache/'settings.json'
    if meta.exists() and json.loads(meta.read_text())!=signature:
        raise RuntimeError('Probe settings changed. Choose a new analysis cache.')
    write_json(meta,signature)
    with (out/'position_scores.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['task','target','layer','position','position_name','accuracy',
                         'ci025','ci975','ridge','validation_accuracy','n_test','unit','n_groups','ridge_selected_by'])
        for task in TASKS:
            names=cfg['positions'][task]
            part,read=blocks(root,cfg,rows,groups,task)
            spec=design(part,task)
            test=[part[i] for i in spec[1]['test']]
            wt=weights(test,cfg)
            for lo in range(0,cfg['layers'],block):
                hi=min(cfg['layers'],lo+block)
                files=[cache/f'{task}_{l+1:02d}.npz' for l in range(lo,hi)]
                buf=None if all(p.exists() for p in files) else read(lo,hi)
                for j,path in enumerate(files):
                    if not path.exists():
                        cells=[fit(x,spec,grid) for x in buf[j]]
                        keys=list(cells[0])
                        val=np.array([[[cell[k][1],cell[k][2]] for k in keys] for cell in cells])
                        hit=np.array([[cell[k][0] for k in keys] for cell in cells],dtype=np.float32)
                        tmp=path.with_suffix('.tmp')
                        with tmp.open('wb') as stream:
                            np.savez(stream,targets=keys,hit=hit,params=val,ids=[r['id'] for r in test])
                        tmp.replace(path)
                    with np.load(path) as z:
                        keys=z['targets'].tolist()
                        hit,val=z['hit'],z['params']
                        assert z['ids'].tolist()==[r['id'] for r in test]
                    ci=np.quantile(hit@wt.T,[.025,.975],axis=-1)
                    for p,name in enumerate(names):
                        for k,key in enumerate(keys):
                            paired=key=='both_queries_prefer_target'
                            selector='asked_color' if paired or key=='asked_vs_other' else key
                            writer.writerow([task,key,lo+j+1,p,name,hit[p,k].mean(),
                                             *ci[:,p,k],*val[p,k],len(test)//2 if paired else len(test),
                                             'query_pair' if paired else 'prompt',len({r['group'] for r in test}),selector])
                    f.flush()
                    print('PROBE_LAYER',task,lo+j+1)
                del buf


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tables=defaultdict(list)
    with (out/'position_scores.csv').open() as f:
        for r in csv.DictReader(f):
            tables[r['task'],r['target']].append(r)
    for (task,target),data in tables.items():
        names=[r['position_name'] for r in data if int(r['layer'])==1]
        z=np.array([float(r['accuracy']) for r in data]).reshape(-1,len(names))
        fig,ax=plt.subplots(figsize=(max(12,len(names)*.26),7),layout='constrained')
        im=ax.imshow(z,aspect='auto',origin='lower',vmin=0,vmax=1,cmap='viridis',interpolation='nearest')
        ax.set_xticks(range(len(names)),names,rotation=75,ha='right',fontsize=8)
        ticks=[l for l in (1,5,10,15,20,25,30,35,40) if l<=len(z)]
        ax.set_yticks(np.array(ticks)-1,ticks)
        if len(z)>20:
            ax.axhline(19.5,color='white',ls='--',lw=1)
        ax.set_ylabel('Backbone layer')
        ax.set_title(f'{task}   /   {target.replace("_"," ")}   ·   held-out accuracy',loc='left')
        fig.colorbar(im,ax=ax)
        fig.savefig(out/f'{task}_{target}.png',dpi=150)
        plt.close(fig)


def main():
    root=Path(ENV['RESULT_DIR'])
    cfg=json.loads((root/'config.json').read_text())
    rows=read_rows()
    assert cfg['dataset']==sha256(Path(ENV['DATA_DIR'])/'manifest.json')
    for r,pos in zip(rows,json.loads((root/'positions.json').read_text()),strict=True):
        r['pos']=pos
    groups=cfg['schedule']
    out=root/'analysis'
    out.mkdir(exist_ok=True)
    with np.load(ENV['LAYER_REF']) as ref:
        kv_analysis(root,out,cfg,rows,groups,ref['top1'][:,-1])
    prefix_controls(root,out,cfg,rows,groups)
    probes(root,out,cfg,rows,groups)
    plots(out)


if __name__=='__main__':
    main()
