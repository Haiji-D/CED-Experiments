"""Supplement the short CED report using existing test tables. No model or fitting."""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from plots import canvas, cells, finish, lineaxis, legend, teal, blue, amber, ink, light, muted
tables, layer, kv, head = (Path(os.environ[k]) for k in ('REPORT_TABLE','LAYER_DIR','KV_DIR','HEAD_DIR'))
modes=['clean','enc_no_local','enc_no_global','dec_no_local','dec_no_global','enc_no_local_dec_no_global']
labels=['完整','关 E-Local','关 E-Global','关 D-Local','关 D-Global','同关']
def counts(ax, nums, names, denom, colors=None):
    ys=np.arange(len(nums))
    ax.barh(ys, nums, height=.55, color=colors or teal)
    ax.set_yticks(ys,names)
    ax.set_xlim(0,denom*1.23)
    ax.invert_yaxis()
    ax.set_xticks(np.linspace(0,denom,5));ax.set_axisbelow(True)
    ax.grid(axis='x',color=light)
    for y,v in enumerate(nums):
        ax.text(v+denom*.017,y,f'{v}/{denom}',va='center',size=10)

# Layer: split comparison and paired probes.
p=pd.read_csv(layer/'diagnostics/probe_split_scores.csv')
f=canvas('同一层分别读出中间信息和答案','左、中图为每层的测试命中率。右图固定 H40，比较训练、验证和测试命中率（%）。',4.72,top=1.43,bottom=.65)
f.subplots_adjust(left=.065,right=.978)
a,b,c=f.subplots(1,3,gridspec_kw={'width_ratios':[1,1,1.04],'wspace':.39})
for ax,title,items in [(a,'双键 · 所问记录和颜色',[('position','问哪条'),('double','所问颜色')]),(b,'两跳 · B 和 D',[('middle','中间节点 B'),('hop2','答案 D')])]:
    lineaxis(ax);ax.set_title(title)
    for (key,label),color in zip(items,[teal,blue]):
        sub=p[p.target==key].sort_values('layer')
        assert len(sub)==40
        ax.plot(sub.layer,sub.test_pct,label=label,color=color)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.28),ncol=2,fontsize=10,columnspacing=.8,handlelength=1.35)
t=p[p.layer==40].set_index('target').loc[['position','double','middle','hop2']]
assert list(t.test_correct_240)==[240,240,214,22]
cells(c,t[['train_pct','val_pct','test_pct']],['训练','验证','测试'],['问哪条','颜色','B','D'],fmt='{:.1f}',fs=10)
c.set_title('H40 · 分组留出核验')
finish(f,'targets')

d=pd.read_csv(layer/'offline/double.csv').query("split=='test'").copy()
d['ok']=(d.asked==d.probe_asked)&(d.unasked==d.probe_unasked)
d['pair']=(d.id//2)
assert d.groupby('pair').size().eq(2).all() and d.groupby('pair').asked_position.nunique().eq(2).all()
n=[(d.asked==d.probe_asked).sum(),(d.unasked==d.probe_unasked).sum(),d.ok.sum(),(d.unasked==d.conditional_unasked).sum()]
both=[d.groupby('pair').ok.all().sum(),d.groupby('group').ok.all().sum()]
assert n==[238,213,212,169] and both==[95,38]
f=canvas('H20 末位的两种颜色','左图按题计数，末行先按所问颜色分组，再从剩余五色中选。右图要求同一正文的每个版本都读对两种颜色。',4.35,top=1.32,bottom=.54)
f.subplots_adjust(left=.145,right=.96)
a,b=f.subplots(1,2,gridspec_kw={'width_ratios':[1.3,1],'wspace':.57})
counts(a,n,['问到的颜色','没问的颜色','同题两色都对','分组后读未问色'],240,[teal,blue,teal,amber]);a.set_title('每道题 · 读对题数')
counts(b,[100*both[0]/120,100*both[1]/60],['换问两版','换问换色四版'],100,[teal,blue])
for x,z,den in zip(b.texts,both,[120,60]): x.set_text(f'{z}/{den}')
b.set_title('同一背景 · 通过比例（%）')
finish(f,'colors')

m=pd.read_csv(tables/'head_matches.csv')
order=pd.MultiIndex.from_product([['joint','select','first','second'],['enc','dec']])
def means(split):
    return m[m.split==split].groupby(['role','stage']).mean(numeric_only=True).loc[order]
v,t=means('val'),means('test')
assert (m.query("split=='test'").score_diff>0).sum()==24
f=canvas('四种注意力行为在新样本上的表现','每行平均三个指定的头和位置。左图单位为注意力百分点，只在同一行内比较。右图比较头输出向量的平均长度。',5.25,top=1.35,bottom=.48)
f.subplots_adjust(left=.174,right=.963)
a,b=f.subplots(1,2,gridspec_kw={'width_ratios':[1.14,1],'wspace':.14})
rows=[r+' · '+s for r in ['共同关注','目标选择','第一条边','第二条边变化'] for s in ['E','D']]
cells(a,100*np.c_[v.conditional_candidate,t.conditional_candidate,t.conditional_control],
      ['验证候选','测试候选','测试对照'],rows,fmt='{:.2f}',hi=80)
a.set_title('角色分数')
for j,(k,label,col) in enumerate([('av_norm_candidate','候选',teal),('av_norm_control','对照',blue)]):
    y=np.arange(8)+.26*(j-.5)
    b.barh(y,t[k],height=.24,label=label,color=col)
    for x,h in zip(t[k],y): b.text(x+.15,h,f'{x:.1f}',va='center',size=8.5)
b.set_ylim(7.5,-.5);b.set_xlim(0,17);b.set_yticks([]);b.set_axisbelow(True)
b.grid(axis='x',color=light);b.set_title('测试集输出向量长度')
b.legend(loc='lower right',ncol=2,fontsize=9,facecolor='white',frameon=True,edgecolor='white')
finish(f,'replication')

q=pd.read_csv(tables/'double_kv_pairs.csv').set_index('mode').loc[modes]
assert list(q.both_correct)==[120,0,44,85,0,0]
f=canvas('正文不动，分别问前后两条记录','每行是 120 对问题。前两列分别看单问，第三列要求两问都对，第四列统计两次输出同一个 token 的对数。',4.2,top=1.08,bottom=.52)
f.subplots_adjust(left=.162,right=.957)
cells(f.subplots(),q[['ask_first_hit','ask_second_hit','both_correct','same_pred']],['问前一条答对','问后一条答对','两问都答对','两次输出相同'],labels,hi=120)
finish(f,'pair')

eff=pd.read_csv(kv/'kv_effects.csv')
z=eff.query("task=='hop2_minus_hop1' and metric=='D_minus_B' and reference=='clean'").set_index('condition').loc[modes[1:]]
vals=np.r_[z.reference_mean.iloc[0],z.condition_mean]
g=pd.read_csv(layer/'offline/graphs.csv').query("split=='test'")
changes=[g.delta_middle.mean(),g.delta_end.mean()]
assert len(g)==240 and np.isclose(changes[1]-changes[0],vals[0],atol=.002)
f=canvas('同一张图，只把步数从 1 换成 2','左图是终点 D 相对中间节点 B 的分差变化。右图拆开看完整模型的两个字母，各自减去其余 13 个无关字母的平均分。',4.65,top=1.36,bottom=.51)
f.subplots_adjust(left=.148,right=.955)
a,b=f.subplots(1,2,gridspec_kw={'width_ratios':[1.55,1],'wspace':.39})
for ax,vs,ns,xlim,title in [(a,vals,labels,(-.65,6.3),'六种条件 · D 与 B 的相对分差变化'),(b,changes,['B','D'],(-5.95,1.55),'完整模型 · 分别看 B 和 D')]:
    ax.axvline(0,lw=1,color=muted)
    ax.barh(np.arange(len(vs)),vs,height=.45,color=[amber if x<0 else teal for x in vs])
    ax.set_yticks(np.arange(len(vs)),ns);ax.invert_yaxis();ax.set_xlim(*xlim);ax.set_title(title)
    ax.grid(axis='x',color=light);ax.set_axisbelow(True)
    for y,x in enumerate(vs):
        ax.text(x+.09 if x>-.5 else x-.09,y,f'{x:+.3f}',va='center',ha='left' if x>-.5 else 'right',fontsize=10)
finish(f,'step')

r=pd.read_csv(tables/'paired_layer_kv.csv')
t=r.pivot(index='task',columns='mode',values='retained').loc[['single','double','hop1','hop2'],modes]
assert list(t.clean)==[239,238,82,1] and list(t.dec_no_global)==[33,32,0,0]
f=canvas('H20 探针和完整模型都答对的题，干预后还对几题？','数字为保留题数，颜色深浅为各行保留比例。每行分母取完整模型一列。两跳只有一道题符合筛选条件。',3.85,top=1.13,bottom=.56)
f.subplots_adjust(left=.105,right=.955)
ax=f.subplots()
cells(ax,t.div(t.clean,axis=0)*100,labels,['单键','双键','一跳','两跳'])
for txt,count in zip(ax.texts,t.values.ravel()): txt.set_text(str(count))
finish(f,'retention')
print('Verified six plots from existing result files.',flush=True)
