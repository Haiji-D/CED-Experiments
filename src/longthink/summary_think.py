"""Per-question summaries, paired accuracy including failures, and stage profiles."""
from collections import Counter, defaultdict
from pathlib import Path
import os
import csv
import json
import numpy as np

from records import write_json
from trace_think import FIELDS, PHASES, SOURCES


def read_result(path,r,mode,cfg):
    with np.load(path,allow_pickle=False) as f:
        keys=['step','phase','active','mass','options','agreement','overlap','av_error']
        data={k:f[k] for k in keys}
        data.update({k:f[k].item() for k in ('uid','mode','gold','prompt','tokens','thought_tokens',
                                             'closed','ended','choice','format','strict')})
        assert f['fields'].tolist()==list(FIELDS)
        assert (data['uid'],data['mode'],data['gold'],data['prompt'])==(r['uid'],mode,r['gold'],r['n'])
        steps,phases=data['step'],data['phase']
        n=len(steps)
        routes=f['route_ids']
        assert routes.shape==(n,5,512)
        assert (routes>=0).all() and (routes<(r['n']+steps)[:,None,None]).all()
        assert (np.diff(routes,axis=2)>0).all()
        data['route_ids']=routes
        assert steps[0]==0 and np.all(np.diff(steps)>0) and steps[-1]<data['tokens']<=cfg['budget']
        assert phases[0]=='prompt' and set(phases)<=set(PHASES)
        expected=(mode=='reuse_think') & np.isin(phases,['prompt','thinking'])
        assert np.array_equal(expected,data['active'])
        assert np.all(data['overlap'][expected]==1.) and np.all(data['overlap'][:,0]==1.)
        assert data['options'].shape==(n,40,4) and np.isfinite(data['options']).all()
        assert data['agreement'].shape==(n,40) and data['agreement'][:,-1].all()
        assert data['av_error'].max()<.05
        mass=data['mass']
        assert mass.shape==(n,40,64,len(FIELDS)) and np.isfinite(mass).all()
        assert np.max(np.abs(mass[:,:,:,:3].sum(-1)-1))<.001
        assert np.max(np.abs(mass[:,:,:,3:8].sum(-1)+mass[:,:,:,2]-1))<.001
        assert not np.any(mass[:,:2,:,1])
        return data


def table(path,rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def phases_of(d):
    for phase in PHASES:
        sel=d['phase']==phase
        if sel.any(): yield phase,sel
    for step in (1,32,128,512,1024,2048,4096):
        sel=(d['phase']=='thinking')&(d['step']==step)
        if sel.any(): yield f'think_{step}',sel


def route_stats(d,labels):
    # Each decoder slot has one original position. Count a position as new
    # only relative to the preceding selection at this same generation step.
    ids=d['route_ids']
    doc=(ids<len(labels)) & (labels[ids.clip(max=len(labels)-1)]==0)
    fresh=np.zeros_like(doc)
    for step in range(len(ids)):
        for j in range(1,len(SOURCES)):
            fresh[step,j]=~np.isin(ids[step,j],ids[step,j-1])
    return np.stack([doc.mean(2),fresh.mean(2),(fresh & doc).mean(2)],axis=-1)


def report(root,final=True):
    info=json.loads((root/'manifest.json').read_text())
    modes=info['cfg']['modes']
    scores,pairs,stage_rows,layer_rows=[],[],[],[]
    route_rows=[]
    aggregate=defaultdict(list)
    for r in info['rows']:
        runs={}
        for mode in modes:
            path=root/'results'/f"{r['row']}_{mode}.npz"
            if not path.is_file(): continue
            d=read_result(path,r,mode,info['cfg'])
            right=int(d['choice']==r['gold'])
            row=dict(row=r['row'],difficulty=r['difficulty'],subdomain=r['subdomain'],
                     correct=right,**{k:v for k,v in d.items() if not isinstance(v,np.ndarray)})
            runs[mode]=row
            scores.append(row)
            if final:
                with np.load(root/'prompts'/f"{r['row']}.npz",allow_pickle=False) as a:
                    route=route_stats(d,a['labels'])
            for phase,sel in phases_of(d):
                if final:
                    for j,(doc,fresh,new_doc) in enumerate(route[sel].mean(0)):
                        route_rows.append(dict(row=r['row'],mode=mode,phase=phase,layer=SOURCES[j],
                            prev_layer=SOURCES[j-1] if j else '',document=doc,
                            replaced=fresh if j else '',new_document_positions=new_doc if j else ''))
                # Average over captured positions within a question first.
                mass=d['mass'][sel].mean(0)
                overlaps=d['overlap'][sel].mean(0)
                agree=d['agreement'][sel].mean(0)
                opts=d['options'][sel].argmax(-1)
                probed=(opts=='ABCD'.index(r['gold'])).mean(0)
                aggregate[mode,phase].append((mass,agree,probed))
                for name,sl in [('Encoder',slice(0,20)),('Decoder',slice(20,40))]:
                    stats=dict(zip(FIELDS,mass[sl].mean((0,1))))
                    stage_rows.append(dict(row=r['row'],mode=mode,phase=phase,side=name,steps=int(sel.sum()),
                                        correct=right,**stats,**{'overlap_'+str(l):v if name=='Decoder' else ''
                                        for l,v in zip(SOURCES,overlaps)}))
        if len(runs)==2:
            a,b=runs['clean'],runs['reuse_think']
            pairs.append(dict(row=r['row'],prompt=r['n'],clean=a['correct'],reuse=b['correct'],
                         delta=b['correct']-a['correct'],both_valid=int(a['format']==b['format']=='valid'),
                         clean_status=a['format'],reuse_status=b['format'],
                         clean_think=a['thought_tokens'],reuse_think=b['thought_tokens'],
                         changed_valid_choice=int(a['format']==b['format']=='valid' and a['choice']!=b['choice'])))
    if not scores: return
    table(root/'questions.csv',scores)
    table(root/'pairs.csv',pairs)
    table(root/'stages.csv',stage_rows)
    totals={}
    for mode in modes:
        part=[x for x in scores if x['mode']==mode]
        if not part: continue
        ok=sum(x['correct'] for x in part)
        totals[mode]=dict(n=len(part),correct=ok,accuracy=ok/len(part),
                          strict_correct=sum(x['strict'] and x['correct'] for x in part),
                          formats=dict(Counter(x['format'] for x in part)),
                          median_thought=float(np.median([x['thought_tokens'] for x in part])))
    if pairs:
        diff=np.array([p['delta'] for p in pairs])
        rng=np.random.default_rng(int(os.environ['SEED']))
        ci=np.quantile(rng.choice(diff,(int(os.environ['NBOOT']),len(diff))).mean(1),[.025,.975])
        totals['paired']=dict(n=len(pairs),both_valid=sum(p['both_valid'] for p in pairs),
             lost=int((diff<0).sum()),gained=int((diff>0).sum()),delta_pp=float(diff.mean()*100),
             bootstrap95_pp=(ci*100).tolist() if len(diff)>1 else None)
    write_json(root/'metrics.json',totals)
    if not final: return
    arrays={}
    for (mode,phase),items in aggregate.items():
        mass,agree,probed=[np.mean(u,axis=0) for u in zip(*items)]
        arrays[mode+'_'+phase]=mass
        for i,stats in enumerate(mass.mean(1)):
            layer_rows.append(dict(mode=mode,phase=phase,n=len(items),layer=i+1,**dict(zip(FIELDS,stats)),
                              next_top1_agreement=agree[i],gold_letter_lens=probed[i]))
    table(root/'layers.csv',layer_rows)
    table(root/'routes.csv',route_rows)
    np.savez(root/'heads.npz',fields=FIELDS,**arrays)
    print(json.dumps(totals,indent=2))
    plot(root,totals,arrays,aggregate,route_rows)


def plot(root,totals,arrays,aggregate,route_rows):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    font=os.environ['REPORT_FONT']
    fm.fontManager.addfont(font)
    plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(1,3,figsize=(15,4.9),layout='constrained')
    labels={'prompt':'读完题目','thinking':'推理中','boundary':'推理结束','answer':'作答中'}
    for phase,color in zip(PHASES,('#527499','#bb6428','#297f75','#80427d')):
        key='clean_'+phase
        if key not in arrays: continue
        avg=arrays[key].mean(1)
        for ax,num in zip(axes[:2],[3,5]):
            ax.plot(range(1,41),avg[:,num]*100,c=color,label=f'{labels[phase]} (n={len(aggregate["clean",phase])})')
    for ax,title in zip(axes,['原文获得的注意力（%）','已生成推理获得的注意力（%）']):
        ax.axvline(20.5,c='#8191a6',ls='--')
        ax.set(title=title,xlabel='层号',xlim=(1,40),ylim=(0,100))
        ax.legend(frameon=False,fontsize=9)
    for i,(mode,label) in enumerate([('clean','正常重选'),('reuse_think','推理时固定名单')]):
        if mode not in totals: continue
        t=totals[mode]
        axes[2].bar(i,t['accuracy']*100,width=.55,color=['#24629b','#cb743b'][i])
        axes[2].text(i,t['accuracy']*100+2,f"{t['correct']} / {t['n']}",ha='center')
    axes[2].set(title='完整回答准确率（%）',ylim=(0,112))
    axes[2].set_xticks([0,1],['正常重选','推理时固定名单'])
    for ax in axes: ax.spines[['right','top']].set_visible(False)
    fig.suptitle('LongBench v2 多文档问答 · Think     前两图为正常模型，按题平均，右图计入未完成题',fontsize=15)
    fig.savefig(root/'overview.png',dpi=180)
    plt.close(fig)
    show=[p for p in PHASES if 'clean_'+p in arrays]
    if not show: return
    fig,ax=plt.subplots(1,len(show),squeeze=False,figsize=(5*len(show),5),layout='constrained')
    for col,p in enumerate(show):
        a=ax[0,col]
        img=a.imshow(arrays['clean_'+p][:,:,3]*100,aspect='auto',vmin=0,vmax=100,cmap='Blues',
                     extent=(-.5,63.5,40.5,.5),interpolation='nearest')
        a.axhline(20.5,c='#f27d42',lw=1)
        a.set(xlabel='头编号',ylabel='层号',title=f'{labels[p]}  n={len(aggregate["clean",p])}')
    fig.colorbar(img,ax=ax.ravel().tolist(),label='分给文档的权重（%）')
    fig.savefig(root/'heads.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
    for ax,metric,title in zip(axes,['document','replaced','new_document_positions'],
                              ['来自原文','与上一轮相比新选入','新选入且来自原文']):
        layers=SOURCES if metric=='document' else SOURCES[1:]
        for phase in show:
            group=[x for x in route_rows if x['mode']=='clean' and x['phase']==phase]
            means=[np.mean([x[metric] for x in group if x['layer']==l]) for l in layers]
            ax.plot(layers,np.array(means)*100,'o-',label=f'{labels[phase]} (n={len(group)//5})')
        ax.set(xticks=layers,ylim=(0,100),xlabel='重选层号',ylabel='占全部 512 个位置的比例（%）',title=title)
        ax.legend(fontsize=9,frameon=False)
        ax.spines[['right','top']].set_visible(False)
    fig.suptitle('正常模型每次重选时，有多少位置换成了原文中的其他位置？',fontsize=15)
    fig.savefig(root/'routes.png',dpi=175)
    plt.close(fig)


if __name__ == '__main__':
    report(Path(os.environ['RESULT_DIR']), final=True)
