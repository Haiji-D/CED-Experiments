"""Rebuild the 12 selected exhibits from saved measurements only."""
import os,sys,json,shutil,csv,html,zipfile,base64
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, font_manager as fm,colors
from PIL import Image
root=Path(os.environ['DEST'])
meta=Path('exp/report/selected_gallery')
data=root/'数据表'
for p in (root,meta,data):p.mkdir(exist_ok=True,parents=True)
ink='#16334c'; blue='#225cac'; orange='#c25a18'; teal='#00796c'; gray='#516a81'
font=os.environ['REPORT_FONT'];fm.fontManager.addfont(font)
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,'text.color':ink,'axes.labelcolor':ink,'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlepad':8})
tasks=['single','double','hop1','hop2']; cn=['单键','双键','一跳','两跳']
ps=[['key','question_mark','instruction_end','last']]*2+[['start','steps','question_mark','last']]*2
pn=[['键名数字','问号','指令末尾','回答前末位']]*2+[['起点字母','步数','问号','回答前末位']]*2
r=Path('exp/report/ced16k'); l=Path('exp/layer1/layer1_16k'); h=Path('exp/head2/head2_16k_full')
kv=Path('exp/poskv/poskv_16k/analysis'); nat=Path('exp/overnight/pg19_reselect_v1')
read=pd.read_csv
def export(df,name):
    df.to_csv(data/(name+'.csv'),index=False,encoding='utf-8-sig')
def note(key,title,sub):
    (meta/(key+'.json')).write_text(json.dumps([key,title,sub],ensure_ascii=False))
    print(key,title)
def page(key,title,sub,nr=2,nc=2,**kw):
    f,axs=plt.subplots(nr,nc,figsize=(15,8.65),squeeze=False)
    opts=dict(top=.812,left=.078,right=.965,bottom=.09,hspace=.38,wspace=.20);opts.update(kw);f.subplots_adjust(**opts)
    f.text(.043,.926,key[:3]+'    '+title,size=21,weight='bold')
    f.text(.044,.873,sub,size=12,color=gray)
    f._info=(key,title,sub)
    return f,axs.flatten()
def save(f):
    key,title,sub=f._info
    f.savefig(root/(key+'.png'),dpi=int(os.environ['FIG_DPI']),pil_kwargs={'compress_level':2})
    plt.close(f);note(key,title,sub)
def matrix(ax,v,x,y,fmt='.1f',cmap='Blues',lo=None,hi=None,fs=11,labels=None):
    v=np.asarray(v,float)
    im=ax.imshow(v,cmap=cmap,vmin=lo,vmax=hi,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(x)),x);ax.set_yticks(range(len(y)),y)
    for (i,j),z in np.ndenumerate(v):
        if np.isfinite(z):
            value=labels[i][j] if labels is not None else format(z,fmt)
            ax.text(j,i,value,ha='center',va='center',color='white' if np.mean(im.cmap(im.norm(z))[:3])<.56 else ink,fontsize=fs)
    return im
def gridheads(key,title,sub,mats,names,limit,cmap='Blues',low=0,norm=None):
    f,axs=page(key,title,sub,left=.065,right=.898,bottom=.09,wspace=.16,hspace=.37)
    for ax,z,label in zip(axs,mats,names):
        opt=dict(vmin=low,vmax=limit) if norm is None else dict(norm=norm)
        im=ax.imshow(z,aspect='auto',origin='lower',interpolation='nearest',cmap=plt.get_cmap(cmap).with_extremes(bad='#c7cfd9'),extent=(-.5,63.5,.5,40.5),**opt)
        ax.set(yticks=[1,5,10,15,20,25,30,35,40],xticks=[0,8,16,24,32,40,48,56,63],ylabel='层号')
        ax.set_title(label,loc='left');ax.axhline(20.5,c='#ed842c',lw=1,ls='--')
    cb=f.colorbar(im,cax=f.add_axes([.918,.135,.014,.635]))
    if norm is not None:
        ticks=np.linspace(0,1,6)**2*limit
        cb.set_ticks(ticks,labels=[f'{a:.2g}' for a in ticks])
    f.text(.48,.021,'头编号  0–63      /      橙色虚线下方为 Encoder，上方为 Decoder',ha='center',color=gray)
    save(f)
def heads():
    df=read(h/'test_profiles.csv')
    assert len(df)==4*4*40*64 and (df.n==240).all()
    export(df,'2.2_全部头')
    fields=['window','global','sink','av_norm','fact_a','slot_a','fact_b','slot_b']
    for ti,t in enumerate(tasks):
        sub=df[df.task==t].sort_values(['layer','head'])
        names=['Local 局部权重','Global 全局权重','Sink 权重','AV 输出向量范数','目标记录权重','目标值槽权重','另一条记录权重','另一值槽权重']
        if ti>=2:names[4:]=['第一条边权重','第一步终点槽权重','第二条边权重','第二步终点槽权重']
        for k,field in enumerate(fields):
            if ti==0 and k>5:continue
            scale=1 if k==3 else 100
            mats=[sub[sub.position==p][field].values.reshape(40,64)*scale for p in ps[ti]]
            maximum=100 if k<2 else max(float(df[field].max())*scale,1e-6)
            norm=colors.PowerNorm(.5,vmin=0,vmax=maximum) if k>=2 and k!=3 else None
            text='每格为 240 题的均值。'+('颜色越深，头输出的向量越长。' if k==3 else '颜色越深，分配的注意力越多（%）。')+('使用平方根色阶以显示小权重。' if norm else '')+'四个面板分别对应四个查询位置。'
            gridheads(f'2.2_{ti+1}{k+1}_{t}_{field}',cn[ti]+'  ·  '+names[k],text,mats,pn[ti],maximum,'YlGnBu',norm=norm)
    sel=read(h/'test_roles.csv');sel=sel[sel.role=='select'].sort_values(['layer','head'])
    export(sel,'2.3_换问')
    for j,col in enumerate(['conditional','raw']):
        mats=[sel[sel.position==p][col].values.reshape(40,64)*100 for p in ps[1]]
        for z in mats:z[:2]=np.nan
        gridheads('2.3_0'+str(j+1)+'_'+col,'换问后，哪些头更关注被问的颜色？  ·  '+['两问都能看到两色','全部 120 对'][j],
          '目标色权重减另一色（百分点），按背景平均。蓝色偏目标色，红色偏另一色，灰色无全局读取。'+['仅保留两问均双覆盖的配对。','未选中的槽记零。'][j],mats,pn[1],100,'RdBu',-100)
if sys.argv[1]=='heads':
    heads();sys.exit()
def position():
    d=read(kv/'position_scores.csv');d=d[d.task=='single']
    export(d,'3.1_单键位置')
    z=d.pivot(index='layer',columns='position',values='accuracy').values*100
    assert z.shape==(40,44) and np.isfinite(z).all()
    labels=['颜色前','颜色','换行','下一词']+['+'+str(n+j) for n in [64,128,256,512,1024,2048,4096] for j in (-1,0,1)]+['正文末','What','color','is','assigned','to','K','键名数字','?','Reply','with','only','the','lowercase','color','name','.','助手标记','回答前']
    assert len(labels)==44
    f,(a,)=page('3.1_01_position','单键  ·  哪些位置能读出原文中的颜色？','横轴按文本顺序展示全部 44 个采样位置，间隔不等距。纵轴从下往上看，颜色越深表示探针越准确。六选一随机水平为 16.7%。',1,1,left=.066,right=.917,bottom=.176,top=.786)
    im=a.imshow(z,aspect='auto',interpolation='nearest',origin='lower',cmap='YlGnBu',vmin=0,vmax=100,extent=(-.5,43.5,.5,40.5))
    a.set_yticks([1,3,5,9,12,15,20,21,25,29,33,37,40])
    a.set_ylabel('层号',size=13);a.set_xticks(range(44),labels,rotation=60,ha='right',rotation_mode='anchor')
    for j in (3.5,24.5,25.5,33.5,41.5):a.axvline(j,c='white',lw=1.2)
    a.axhline(20.5,c='#fc7c22',ls='--',lw=2)
    for j,t in [(1.5,'原记录'),(14,'后续正文  ·  + 数字表示与颜色相隔的 token 数'),(29.5,'问题'),(37.5,'回答指令'),(42.5,'模板')]:
        a.text(j,41.25,t,ha='center',color=ink,size=11)
    f.colorbar(im,cax=f.add_axes([.931,.21,.012,.55])).set_label('读出正确率（%）')
    f.text(.06,.028,'橙线下方为 Encoder，上方为 Decoder。每格单独训练读出器，显示该位置所含的线索，不能直接确定信息经过的路径。',color=gray)
    save(f)
def lines(key,title,series,lo=1,unit='准确率（%）',limits=(-4,104),tip='',ci=False,rand=False,log=False):
    f,axs=page(key,title,tip,hspace=.5,bottom=.145)
    xs=np.arange(lo,41)
    for j,(a,t) in enumerate(zip(axs,tasks)):
        a.grid(axis='y',c='#dce4ed',lw=.7);a.set_axisbelow(True)
        a.set_xlim(lo,40);a.axvline(20.5,c='#9dabbc',ls='--',lw=1)
        a.set_xticks([1,5,10,15,20,25,30,35,40] if lo==1 else [20,24,28,32,36,38,40])
        a.set_title(cn[j],loc='left',size=13);a.set_ylabel(unit)
        if limits:a.set_ylim(*limits)
        if log:a.set_yscale('log')
        for n,(label,get) in enumerate(series):
            y=get(t);col=[teal,orange,blue,'#8c4ca5'][n]
            if ci:
                y,low,high=y
                a.fill_between(xs,low,high,color=col,alpha=.2)
            a.plot(xs,np.array(y),label=label,c=col,lw=2.1,marker='o',ms=2.7)
        if rand:a.axhline(100/(6 if j<2 else 16),c=orange,ls=':',lw=1.8,label='随机猜测')
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False,bbox_to_anchor=(.5,.025))
    save(f)
def layer():
    s=read(l/'paper_figures/by_task.csv');p=read(r/'layer_trajectory.csv')
    d=read('exp/layer3/preview_16k/fixed_prefix.csv');d=d[d.split=='test'].merge(p,on=['task','layer'])
    export(s,'1.1_三种逐层读出');export(p,'1.2_概率和排名');export(d,'1.4_早退')
    def sel(t,m):return s[(s.task==t)&(s.readout==m)].sort_values('layer')
    def get(df,k,factor=1):
        return lambda t:df[df.task==t].sort_values('layer')[k].values*factor
    lines('1.1_01_probe','逐层探针  ·  到哪一层能读出答案？',[('线性探针',lambda t:sel(t,'probe')[['accuracy_pct','ci95_low_pct','ci95_high_pct']].values.T)],tip='横轴为层号，虚线分隔第 20 和 21 层。每类测试 240 题，阴影为 95% 区间。橙色点线为随机猜测水平。',ci=True,rand=True)
    lines('1.2_01_lens','同一位置上的三种读法',[(lab,lambda t,m=m:sel(t,m).accuracy_pct) for lab,m in zip(['线性探针','原输出头 · 候选集','原输出头 · 全词表'],['probe','lens_labels','lens_vocab'])],tip='横轴为层号。候选集限制在六色或十六个字母中，全词表要求首个输出 token 严格匹配。')
    for j,(col,title) in enumerate([('mean_prob','正确词的平均概率（%）'),('median_rank','正确词的中位排名')]):
        lines('1.2_0'+str(j+2)+'_'+col,'原模型逐层读出  ·  '+title,[(title,get(p,col,1 if j else 100))],unit='排名（对数轴）' if j else '概率（%）',limits=(180000,.8) if j else (-3,104),log=bool(j),tip='横轴为层号，纵轴越靠上表示正确词'+('在全词表排名越靠前，第一名位于顶部。' if j else '获得的概率越大。每类 240 题。'))
    for key,path,title,expl in [('1.2_04_margin','ced16k/double_matched_margin','双键  ·  目标颜色与另一颜色的分差','同一问题比较两条记录。右图分差为目标色得分减另一色得分。'),('1.3_01_history','ced16k_brief/colors','H20 末位  ·  能否同时读出两条记录？','左侧按题，右侧按同文换问的 120 对或换问换色的 60 个背景计数。')]:
        shutil.copyfile('_idea_discussion/figures/'+path+'.png',root/(key+'.png'));note(key,title,expl)
    export(read(r/'double_matched_margin.csv'),'1.2_双键分差')
    export(read(l/'offline/double.csv').query("split=='test'"),'1.3_双键逐题')
    lines('1.4_01_exit','固定前缀  ·  从哪一层开始预测稳定？',[(label,get(d,col,100/240)) for col,label in zip(['exact_hits','trimmed_hits','same_as_h40','stable_through_final'],['严格命中','去空白后命中','与 H40 一致','此层至 H40 一直一致'])],lo=20,unit='占比（%）',tip='横轴是尝试读出的层号。预测稳定也可能一直答错。这里用已有前向结果做筛查，尚未实际截层生成。')
    lines('1.4_02_flip','提前读出  ·  哪些题的对错改变了？',[('原本答对，提前读错',get(d,'lost_from_h40')),('原本答错，提前读对',get(d,'gained_over_h40'))],lo=20,unit='题数',limits=None,tip='每个深度都与 H40 的同一道题比较。每类 240 题，四个面板分别标度，以便看清少量变化。')
def routes():
    d=read(h/'test_routes.csv');export(d,'2.1_证据覆盖')
    sources=[3,9,15,21,25,29,33,37]
    for j,(k,lab) in enumerate([('value_a_hit','目标颜色或第一条边'),('value_b_hit','另一颜色或第二条边'),('both_hit','两条关键记录同时')]):
        f,axs=page(f'2.1_0{j+1}_'+k,'检索覆盖率  ·  '+lab+'入选','每列是一次选择，列头标出共享这份名单的层组。每行是一个查询位置，数字为命中率（%）。H1–2 只有局部读取。',left=.104,wspace=.31,hspace=.43)
        for i,(t,a) in enumerate(zip(tasks,axs)):
            a.set_title(cn[i],loc='left')
            if i==0 and j:
                a.text(.5,.5,'单键只有一条记录，此指标不适用',ha='center',color=gray,transform=a.transAxes);a.axis('off');continue
            v=d[d.task==t].pivot(index='position',columns='index_source',values=k).loc[ps[i],sources].values*100
            matrix(a,v,['3–8','9–14','15–20','21–24','25–28','29–32','33–36','37–40'],pn[i],lo=50,hi=100,fs=10)
        save(f)
    d=read('exp/layer2/route_preview_16k/turnover.csv');export(d,'2.1_重选')
    f,axs=page('2.1_04_turnover','相邻两轮之间换了多少位置？','每轮选 512 个全局位置。表内数字为本轮新增位置占比（%）。旧实验的相邻重选统计覆盖问号和回答前末位。',1,2,top=.72,bottom=.22)
    for a,pos,lab in zip(axs,['question_mark','last'],['问号','回答前末位']):
        a.set_title(lab)
        v=d[d.position==pos].pivot(index='task',columns='to_layer',values='new_fraction').loc[tasks].values*100
        matrix(a,v,['21→25','25→29','29→33','33→37'],cn,lo=0,hi=75,fs=14)
    save(f)
if sys.argv[1]=='base':
    position();layer();routes();sys.exit()
def branches():
    m=['clean','enc_no_local','enc_no_global','dec_no_local','dec_no_global','enc_no_local_dec_no_global']
    labs=['完整模型','关 E-Local','关 E-Global','关 D-Local','关 D-Global','同时关闭']
    d=read(r/'kv_outcomes.csv');export(d,'4.1_分支指标')
    intro='E 为 Encoder 的 H3–20，D 为 Decoder。最后一行同时关 E-Local 与 D-Global。每列 240 题。'
    for j,items in enumerate([[('hits','答对题数'),('hits','准确率（%）'),('prob','正确词平均概率（%）'),('logp_loss','正确词对数概率损失')],[('margin','正确词减最强竞争词的分差'),('same','预测未变'),('lost','原来答对，干预后答错'),('gained','原来答错，干预后答对')]]):
        f,axs=page('4.1_0'+str(j+1)+'_kv',['分支消融  ·  准确率和概率','分支消融  ·  输出分差与逐题翻转'][j],intro, left=.125,wspace=.34,hspace=.44)
        for k,(a,(col,lab)) in enumerate(zip(axs,items)):
            a.set_title(lab)
            z=d.pivot(index='mode',columns='task',values=col).loc[m,tasks].values
            if col=='prob':z=z*100
            if j==0 and k==1:z=z/2.4
            matrix(a,z,cn,labs,fmt='.2f' if (j==0 and k>0) or col=='margin' else '.0f',fs=10)
        save(f)
    d=read(r/'kv_output_types.csv');export(d,'4.2_输出类型')
    f,axs=page('4.2_01_types','分支消融后，模型输出什么？','每条横柱合计 240 题。最后一行同时关 E-Local 和 D-Global。一跳正确答案是 B，两跳正确答案是 D。',left=.12,right=.975,wspace=.31,hspace=.65,bottom=.15)
    for j,(a,t) in enumerate(zip(axs,tasks)):
        p=d[d.task==t].set_index('mode').loc[m]
        keys=['gold_color','distractor','other','outside'] if j<2 else ['start','middle','end','other','outside']
        names=['正确色','另一色','其他色','集合外'] if j<2 else ['起点 A','中间 B','终点 D','其他','集合外']
        acc=np.zeros(6)
        for k,label,c in zip(keys,names,([teal,orange,blue,'#78548e'] if j<2 else [orange,teal,blue,'#8794a2','#78548e'])):
            v=p[k].values
            a.barh(range(6),v/2.4,left=acc/2.4,height=.7,color=c,label=label)
            for i,n in enumerate(v):
                if n>=16:a.text((acc[i]+n/2)/2.4,i,str(n),ha='center',va='center',color='white',size=9)
            acc+=v
        assert np.all(acc==240)
        a.set(yticks=range(6),yticklabels=labs,xlim=(0,100),xticks=[0,25,50,75,100],xticklabels=['0','25%','50%','75%','100%'])
        a.invert_yaxis();a.set_title(cn[j]+'  ·  柱内为题数',loc='left')
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.105),ncol=5,frameon=False,fontsize=9,columnspacing=1,handlelength=1)
    save(f)
    f,axs=page('4.2_02_counts','输出类型逐项计数与最高频输出','每个面板最右列为出现最多的 token 及次数，EOS 表示提前结束。底色仅表示各类题数。同时关闭指 E-Local 和 D-Global。',left=.109,right=.975,wspace=.29,hspace=.43)
    for j,(a,t) in enumerate(zip(axs,tasks)):
        p=d[d.task==t].set_index('mode').loc[m]
        keys=['gold_color','distractor','other','outside'] if j<2 else ['start','middle','end','other','outside']
        names=['正确色','另一色','其他色','集合外'] if j<2 else ['起点 A','中间 B','终点 D','其他','集合外']
        v=np.column_stack([p[keys].values,np.zeros(6)])
        txt=v.astype(int).astype(str).astype('U30')
        for i,(s,n) in enumerate(zip(p.modal_text,p.modal_n)):
            txt[i,-1]=('EOS' if 'sentence' in s else s.strip("'"))+' ×'+str(n)
        matrix(a,v,names+['最高频'],labs,labels=txt,lo=0,hi=240,fs=9.5);a.set_title(cn[j],loc='left')
    save(f)
    d=read(r/'double_kv_pairs.csv');export(d,'4.3_换问配对')
    f,(a,)=page('4.3_01_pairs','双键  ·  改问另一条记录后，能跟着换答案吗？','每行 120 对。前两列为题数，后两列为配对数。最后一行同时关 E-Local 和 D-Global。两问答案不同也可能都错。',1,1,left=.185,bottom=.16,top=.78)
    matrix(a,d.set_index('mode').loc[m,['ask_first_hit','ask_second_hit','both_correct','same_pred']],['问第一条正确','问第二条正确','两问都正确','两次输出相同'],labs,fmt='.0f',fs=17,lo=0,hi=120)
    save(f)
def natural():
    s=read(nat/'summary.csv');q=read(nat/'routes.csv')
    export(s,'5.1_自然文本');export(q,'5.1_重选位置')
    names=['PG-19 · 2K','PG-19 · 8K','PG-19 · 16K','WikiText · 2K']
    labels=['正常','沿用 H21','遮远处','随机遮等量','关 D-Global','关 D-Local']
    f,axs=page('5.1_01_quality','自然文本  ·  六种读取方式对下一个 token 预测的影响','都在相同的 512 个末段位置打分。准确率变化越负、负对数似然（NLL）增加越多，预测越差。先在书内平均，再对文档平均。',1,2,left=.117,right=.976,wspace=.33,top=.743,bottom=.22)
    p=s[s.contrast.str.endswith('-clean') & (s.tokens!='16384-2048')]
    assert len(p)==24
    for a,col,title in zip(axs,['delta_acc_pp','mean_nll'],['准确率相对正常模型的变化（百分点）','平均 NLL']):
        a.set_title(title);matrix(a,p[col].values.reshape(4,6).T,['PG 2K','PG 8K','PG 16K','Wiki 2K'],labels,fmt='.3f',cmap='Oranges_r' if col=='delta_acc_pp' else 'Blues')
    f.text(.105,.088,'PG-19 共 91 本书、350 个片段，每段取三种输入长度。WikiText-103 共 40 篇，各取 2K。沿用 H21 只固定同一预测位置跨层的访问名单。',color=gray)
    save(f)
    f,axs=page('5.1_02_nll','读不到远处信息，和随机少读同样多的位置，损失一样吗？','横轴是 NLL 增量，点越靠右损失越大。横线表示按文档重采样的 95% 区间。最后一行单独比较遮远处和等量随机遮挡。',left=.15,wspace=.45,hspace=.5)
    for a,(_,g),lab in zip(axs,s[~s.tokens.str.contains('-')].groupby(['source','tokens'],sort=False),names):
        v=g.iloc[1:];x=v.delta_nll.values
        a.errorbar(x,range(6),xerr=np.stack([x-v.ci_low.values,v.ci_high.values-x]),fmt='o',capsize=3,c=teal)
        a.set_yticks(range(6),labels[1:]+['遮远处减随机']);a.invert_yaxis();a.set_title(lab,loc='left');a.grid(axis='x',alpha=.25)
    save(f)
    f,axs=page('5.1_03_routes','共享全局记忆  ·  重选后还剩多少原位置？','左图将每轮 512 个位置与同一查询的 H21 比较。右图统计每轮位置中，距离当前预测位置至少 128 个 token 的比例。',1,2,top=.75,bottom=.22)
    for a,col,title in zip(axs,['overlap_21','far_fraction'],['与 H21 的重合率（%）','远距离位置占比（%）']):
        for j,(_,v) in enumerate(q.groupby(['source','tokens'],sort=False)):
            a.plot(v.layer,100*v[col],marker=['o','s','^','x'][j],label=names[j],lw=2,c=[blue,teal,orange,'#8b50a3'][j],ls='--' if j==3 else '-')
        a.set(xticks=[21,25,29,33,37],xlabel='重选层号',ylim=(0 if col=='overlap_21' else 75,103));a.grid(alpha=.2);a.set_title(title)
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.07),ncol=4,frameon=False)
    save(f)
    f,axs=page('5.1_04_length','PG-19  ·  改变前文长度，干预代价如何变化？','同一批片段保持末段不变。每条线对应一种对照，横轴为总输入长度。WikiText 只有 2K，已在前面单独列出。',1,2,top=.75,bottom=.22)
    for a,col,title in zip(axs,['delta_nll','delta_acc_pp'],['NLL 相对正常模型增加量','准确率变化（百分点）']):
        for j,lab in enumerate(labels):
            a.plot(range(3),p[col].values.reshape(4,6)[:3,j],marker='o',ls='--' if j==0 else '-',lw=2,label=lab)
        a.set_xticks(range(3),['2K','8K','16K']);a.grid(alpha=.2);a.set_title(title)
    f.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.07),ncol=6,frameon=False)
    save(f)
if sys.argv[1]=='end':
    branches();natural();sys.exit()
def pack():
    sections=['逐层探针','原输出头读出','H20 历史信息','早退筛查','证据检索','全部头画像','换问偏好','单键信息位置','分支消融','输出类型','换问表现','自然文本重选']
    keys=['1.1','1.2','1.3','1.4','2.1','2.2','2.3','3.1','4.1','4.2','4.3','5.1']
    cards=[json.loads(path.read_text()) for path in sorted(meta.glob('*.json'))]
    assert {c[0][:3] for c in cards}==set(keys)
    notes=['先看绿色曲线在哪层离开随机水平，再对比四类任务。','同层比较三条线。能训练分类器读出颜色，离直接输出正确 token 还有多远？','区分每题、每对、每个背景三种分母。能读出另一条记录不等于保留全部历史。','看严格命中和预测稳定是否同步。中间层首词稳定不保证多步生成可以提前停止。','每列是一次共同选择。检索命中后，各头仍可给该位置不同权重。','每图一个任务和指标，四格对应四个查询位置。按相同层号和头号比较，读图时留意色标范围。','同一正文只换提问。正值说明头偏向目标色。灰色代表没有全局读取。','从左到右看原记录、后文、问题和回答前。向上看深度变化。44 列按顺序排，未对其他位置插值。','先对比同一列内完整模型与四条单关，再看同时关闭。E 为前段，D 为后段。','看错误是选错了记录、重复了起点，还是输出合法集合以外的词。','同文换问两次。两问都对要求更高，改变答案也有可能都错。','先看沿用 H21 与关闭 D-Global 的差别。六种条件均在相同的 512 个末段位置评分。']
    opts=''.join(f'<option value="{k}">{k}　{n}</option>' for k,n in zip(keys,sections))
    guide=['# CED 12 项汇报全图','双击 00_打开图集.html，用浏览器离线打开。顶部按实验或图片跳转，左右方向键逐图翻页，点击图放大，F11 全屏。','原图为 PNG。数字表在数据表子目录。四类受控任务均为 16K 非思考模式，每类 240 题。']
    for k,name,msg in zip(keys,sections,notes):
        guide+=['## '+k+' '+name,msg]+[f'- [{key}.png]({key}.png)　{title}' for key,title,sub in cards if key[:3]==k]
    (root/'00_读图说明.md').write_text('\n\n'.join(guide))
    page_html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CED · 12 项实验结果</title>
<style>*{box-sizing:border-box}body{margin:0;font:16px system-ui,sans-serif;background:#edf2f7;color:#16334c}header{background:#112d47;display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px;padding:11px;color:white}select,button{border:0;border-radius:6px;padding:8px;font:inherit;cursor:pointer;max-width:90vw}#pic{width:36vw}button{background:#e2ecee;color:#13334b}#main{display:block;margin:10px auto;max-width:99vw;max-height:calc(100vh - 135px);width:auto;cursor:zoom-in;box-shadow:0 4px 17px #15293b14}#main.big{max-width:none;max-height:none;cursor:zoom-out}footer{text-align:center;padding:2px 10px 10px;font-size:15px}#cap{font-weight:bold;color:#096c66;margin-right:12px}small{margin-left:10px;color:#597286}@media(max-width:830px){#pic{width:90vw}header{font-size:13px}}</style>
<header><b>CED　实验全图</b><select id="group">OPTIONS</select><select id="pic"></select><button id="prev">← 上一张</button><span id="num"></span><button id="next">下一张 →</button></header><img id="main" alt="实验结果"><footer><span id="cap"></span><span id="tip"></span><small>点击图放大 · F11 全屏</small></footer>
<script>
const cards=CARDS, notes=NOTES, urls=URLS, el=id=>document.getElementById(id),img=el('main'),pic=el('pic'),gr=el('group');
let i=0;
function show(j){
i=Math.min(cards.length-1,Math.max(0,j));const c=cards[i],group=c[0].slice(0,3);
gr.value=group;pic.innerHTML='';cards.forEach(([key,title],n)=>{if(key.startsWith(group))pic.add(new Option(key.slice(4,6)+'　'+title,n))});pic.value=i;
img.className='';img.src=urls[i];img.alt=c[1];el('num').textContent=(i+1)+' / '+cards.length;el('cap').textContent=group;el('tip').textContent=notes[gr.selectedIndex];location.hash=c[0];window.scrollTo(0,0)}
gr.onchange=()=>{show(cards.findIndex(c=>c[0].startsWith(gr.value)));gr.blur()};pic.onchange=()=>{show(+pic.value);pic.blur()};
el('prev').onclick=()=>show(i-1);el('next').onclick=()=>show(i+1);img.onclick=()=>img.classList.toggle('big');
window.onkeydown=e=>{if(e.target.tagName=='SELECT')return;if(e.key=='ArrowLeft')show(i-1);if(e.key=='ArrowRight')show(i+1);if(e.key=='Escape')img.className=''};
window.onhashchange=()=>{let n=cards.findIndex(c=>c[0]==location.hash.slice(1));if(n>=0&&i!=n)show(n)};show(cards.findIndex(c=>c[0]==location.hash.slice(1)));
</script></html>""".replace('OPTIONS',opts).replace('CARDS',json.dumps(cards,ensure_ascii=False)).replace('NOTES',json.dumps(notes,ensure_ascii=False))
    path=root/'00_打开图集.html'
    urls=[]
    for key,_,_ in cards:
        p=root/(key+'.png')
        with Image.open(p) as im:im.verify()
        urls.append('data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode())
    path.write_text(page_html.replace('URLS',json.dumps(urls)))
    archive=root.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for p in root.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(root.parent))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('OK',len(cards),[sum(c[0][:3]==k for c in cards) for k in keys])
if sys.argv[1]=='all':
    heads();position();layer();routes();branches();natural()
pack()
