"""Paired estimates. Average windows per book before computing intervals."""
from collections import defaultdict
import csv
import json
import os
from pathlib import Path

import numpy as np


def table(path,rows):
    tmp=path.with_suffix('.part')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def report(root,final=True):
    m=json.loads((root/'manifest.json').read_text())
    cfg=m['cfg']
    modes=cfg['modes']
    data=defaultdict(lambda:defaultdict(list))
    paths=defaultdict(lambda:defaultdict(list))
    details=[]
    for item in m['rows']:
        for n in item['lengths']:
            file=root/'scores'/f"{item['i']:04d}_{n}.npz"
            if not file.exists(): continue
            with np.load(file,allow_pickle=False) as f:
                assert f['modes'].tolist()==modes and f['gold'].shape==(cfg['tail'],)
                losses=f['nll'].astype(np.float64).mean(1)
                accuracy=(f['pred']==f['gold']).mean(1)
                assert np.isfinite(losses).all()
                key=(item['source'],n)
                data[key][item['doc']].append(np.stack([losses,accuracy],axis=1))
                paths[key][item['doc']].append(f['routes'])
                details.append(dict(source=item['source'],doc=item['doc'],window=item['i'],
                                    tokens=n,**dict(zip(modes,losses))))
    if not data:
        print('No completed groups yet.')
        return
    rows,route_rows=[],[]
    rng=np.random.default_rng(cfg['seed'])
    reps=int(os.environ['BOOTSTRAPS']) if final else 0
    def add(source,n,contrast,diff,abs_nll=None):
        mean=diff.mean(0)
        low=high=''
        if reps and len(diff)>1:
            draws=rng.integers(0,len(diff),(reps,len(diff)))
            low,high=np.quantile(diff[draws,0].mean(1),[.025,.975])
        rows.append(dict(source=source,tokens=n,contrast=contrast,documents=len(diff),
                         mean_nll='' if abs_nll is None else abs_nll,
                         delta_nll=mean[0],ci_low=low,ci_high=high,delta_acc_pp=100*mean[1]))
    bydoc={}
    for key,values in sorted(data.items()):
        source,n=key
        docs=sorted(values)
        y=np.stack([np.mean(values[d],axis=0) for d in docs])
        bydoc[key]=dict(zip(docs,y))
        for i,mode in enumerate(modes):
            add(source,n,mode+'-clean',y[:,i]-y[:,0],y[:,i,0].mean())
        if 'no_far' in modes and 'matched' in modes:
            add(source,n,'no_far-matched',y[:,modes.index('no_far')]-y[:,modes.index('matched')])
        route=np.mean([np.mean(paths[key][d],axis=0) for d in docs],axis=0)
        for layer,(overlap,far) in zip((21,25,29,33,37),route):
            route_rows.append(dict(source=source,tokens=n,layer=layer,documents=len(docs),
                                   overlap_21=overlap,far_fraction=far))
    # Restrict comparisons across lengths to the same windows, even on partial reruns.
    short,long=cfg['lengths'][0],cfg['lengths'][-1]
    full=defaultdict(dict)
    for row in details:
        if row['source']=='pg19':
            full[row['doc'],row['window']][row['tokens']]=row
    pairs=defaultdict(list)
    for (doc,_),d in full.items():
        if short in d and long in d:
            pairs[doc].append([[(d[long][mode]-d[long]['clean'])-(d[short][mode]-d[short]['clean']),
                                0.] for mode in modes])
    if pairs and long!=short:
        x=np.stack([np.mean(v,axis=0) for v in pairs.values()])
        for i,mode in enumerate(modes[1:],1):
            add('pg19',f'{long}-{short}',mode+'-clean',x[:,i])
            rows[-1]['delta_acc_pp']=''
    tag='' if final else 'live_'
    table(root/(tag+'summary.csv'),rows)
    table(root/(tag+'routes.csv'),route_rows)
    table(root/(tag+'windows.csv'),details)
    print('ANALYSIS',len(details),'groups',root/(tag+'summary.csv'))
    if not final: return
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    font=os.environ['REPORT_FONT']
    fm.fontManager.addfont(font)
    plt.rcParams['font.family']=fm.FontProperties(fname=font).get_name()
    fig,axes=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    for ax,chosen,label in zip(axes,[['reuse21-clean'],['no_far-matched'],['no_global-clean','no_local-clean']],
            ['沿用第 21 层名单相对正常重选','遮远处相对随机遮同量位置','关整条读取路径相对正常模型']):
        ax.axhline(0,color='#a4b0bf',lw=1)
        for k,cond in enumerate(chosen):
            part=[r for r in rows if r['source']=='pg19' and type(r['tokens']) is int and r['contrast']==cond]
            if not part: continue
            c=['#1f639b','#c25927'][k]
            x=np.arange(len(part))+(.05*k)
            ax.plot(x,[r['delta_nll'] for r in part],'o-',color=c,
                    label='关闭全局' if k==0 else '关闭局部')
            for j,r in enumerate(part):
                if r['ci_low']!='': ax.vlines(x[j],r['ci_low'],r['ci_high'],color=c,lw=2)
            ax.set_xticks(np.arange(len(part)),[str(r['tokens']//1024)+'K' for r in part])
        ax.set_title(label,fontsize=13)
        ax.set_xlabel('输入长度')
        ax.spines[['top','right']].set_visible(False)
        if len(chosen)>1 and ax.get_legend_handles_labels()[0]: ax.legend(frameon=False)
    axes[0].set_ylabel('每 token 预测损失变化（nat）')
    fig.suptitle('PG-19  ·  同一段原文的配对对照，按书平均，竖线为 95% 区间',fontsize=15)
    fig.savefig(root/'results.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    report(Path(os.environ['RESULT_DIR']))
