"""Chinese-language figures for the four-view CED report. Use the checked result tables only."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter

font=os.environ['REPORT_FONT']
fm.fontManager.addfont(font)
ink='#162C48'; muted='#526981'; teal='#007D75'; blue='#2861A6'; amber='#CA5925'; light='#DCE6F0'; purple='#8153A4'
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,'axes.titlesize':13,'axes.labelcolor':muted,
 'xtick.color':muted,'ytick.color':muted,'axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':light,'xtick.major.size':0,'ytick.major.size':0,'axes.titlecolor':ink,
 'axes.unicode_minus':False,'legend.frameon':False,'text.color':ink,'axes.titlepad':10,'lines.linewidth':2.25,
 'savefig.facecolor':'white','figure.facecolor':'white','pdf.fonttype':42})
cm=LinearSegmentedColormap.from_list('lagoon',['#F2F6FA','#B4DAD8','#5FB1AD','#197E86','#113955'])
warm=LinearSegmentedColormap.from_list('loss',['#F4F6FA','#FCE0C0','#E78451','#9E372F'])
def canvas(title,subtitle,height=5.6,w=12,top=1.18,bottom=.55):
    f=plt.figure(figsize=(w,height))
    f.text(.028,1-.21/height,title,va='top',fontsize=18,weight='bold')
    f.text(.029,1-.65/height,subtitle,va='top',color=muted,fontsize=11.2)
    f.subplots_adjust(top=1-top/height,bottom=bottom/height,left=.07,right=.973)
    return f
def finish(f,key):
    f.savefig(Path(os.environ['REPORT_FIG'])/(key+'.png'),dpi=170)
    plt.close(f)
def lineaxis(ax,late=False):
    ax.set_ylim(-3,104)
    ax.set_yticks([0,25,50,75,100])
    ax.yaxis.set_major_formatter(PercentFormatter(100,0))
    if not late:
        ax.axvspan(20.5,40.5,facecolor='#F0F5FA',zorder=-2)
        ax.axvline(20.5,color=muted,lw=.9,ls='--')
        ax.set_xticks([1,5,10,15,20,25,30,35,40])
        ax.set_xlim(.5,40.5)
    else:
        ax.set_xticks(range(32,41))
        ax.set_xlim(31.8,40.2)
    ax.set_axisbelow(True);ax.grid(axis='y',color=light,lw=.8)
def legend(f,ax,n=3):
    f.legend(*ax.get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.012),ncol=n,fontsize=11)
def cells(ax,a,xlabels,ylabels,fmt='{:.0f}',lo=0,hi=100,cmap=cm,fs=11):
    a=np.asarray(a)
    ax.imshow(a,aspect='auto',cmap=cmap,vmin=lo,vmax=hi,interpolation='nearest')
    ax.set_xticks(range(len(xlabels)),xlabels)
    ax.set_yticks(range(len(ylabels)),ylabels)
    ax.tick_params(pad=8)
    for (i,j),val in np.ndenumerate(a):
        ax.text(j,i,fmt.format(val),ha='center',va='center',fontsize=fs,color='white' if (val-lo)/(hi-lo)>.60 else ink)
    for y in np.arange(.5,len(ylabels)-1): ax.axhline(y,lw=1.4,color='white')
    for x in np.arange(.5,len(xlabels)-1): ax.axvline(x,lw=1.4,color='white')
    ax.spines.bottom.set_visible(False)

def render(d):
    tasks,names,modes,cond=[d[k] for k in ['tasks','names','modes','cond']]
    by,fixed,depth,profile,route,effects,pos,kt,ke,categories=[d[k] for k in ['by','fixed','depth','profile','route','effects','pos','kt','ke','categories']]
    layers=np.arange(1,41)
    f=canvas('同一段输入，沿 40 层观察四类问题','1017 参考实现   /   H1 起算    ·    图中标记各次写入或重选的起始层    ·    16,384 token',4.5,top=.9,bottom=.16)
    ax=f.add_axes([.025,.035,.95,.75]);ax.set_axis_off()
    def box(x,y,w,h,label,face,col,size):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.003,rounding_size=.02',edgecolor='none',facecolor=face))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size,color=col)
    for j,(lab,bg,col) in enumerate([('Encoder   /   H1 – H20','#E2F3EF',teal),('Decoder   /   H21 – H40','#E6EFFB',blue)]):
        st=.005+j*.505;box(st,.77,.48,.19,lab,bg,col,14)
        for a,b in ([(1,2),(3,8),(9,14),(15,20)] if j==0 else [(21,24),(25,28),(29,32),(33,36),(37,40)]):
            idx=a-1-20*j
            box(st+.024*idx,.53,.024*(b-a+1)-.006,.19,'1–2' if a==1 else f'H{a}–{b}',col,'white',10 if a==1 else 11)
    ax.text(.247,.45,'H1–2 仅 Local     ·     H3、9、15 更新压缩记忆及索引',ha='center',va='center',color=teal)
    ax.text(.747,.45,'H21 从 H20 写一次记忆     ·     每四层重选位置',ha='center',va='center',color=blue)
    for j,(label,q) in enumerate([('Layer','第几层能读出？'),('Head','哪些头改变预测？'),('Position','在哪个位置能读出？'),('KV 分支','关闭哪路会改变输出？')]):
        box(.005+.25*j,.055,.238,.27,'','#F3F6FA',ink,11)
        ax.text(.124+.25*j,.244,label,ha='center',va='center',size=12.5,weight='bold')
        ax.text(.124+.25*j,.13,q,ha='center',va='center',size=11)
    finish(f,'00_architecture')

    for late in [False,True]:
        f=canvas(*([ '末层的答案、格式与预测一致性','横轴为读出层号，固定同一输入前缀。蓝色要求从当前层到 H40 每一层都预测相同的 token。'] if late else
                    ['回答前末位的三种读出','横轴为层号，浅蓝底为 Decoder。每条曲线每层 240 题，原输出头同时按候选标签和全词表评分。']),7.0,top=1.3,bottom=.85)
        axs=f.subplots(2,2,gridspec_kw={'wspace':.20,'hspace':.45}).ravel()
        for ax,task,label in zip(axs,tasks,names):
            lineaxis(ax,late);ax.set_title(label,loc='left')
            if late:
                s=fixed[(fixed.task==task)&(fixed.layer>=32)]
                z=depth[(depth.task==task)&(depth.layer>=32)]
                for a,c,ls,lab in [(s.trimmed_hits,teal,'-','去空白后命中'),(z.stable_through_final,blue,'--','持续与 H40 相同'),(s.exact_hits,amber,':','严格命中')]:
                    ax.plot(s.layer,a/2.4,color=c,ls=ls,marker='o',ms=3.6,label=lab)
            else:
                s=by[by.task==task]
                for k,c,ls,lab in [('probe',teal,'-','线性探针'),('lens_labels',blue,'--','原头 · 候选内'),('lens_vocab',amber,'-','原头 · 全词表')]:
                    z=s[s.readout==k]
                    ax.fill_between(layers,z.ci95_low_pct,z.ci95_high_pct,color=c,alpha=.11,lw=0)
                    ax.plot(layers,z.accuracy_pct,color=c,ls=ls,label=lab)
        legend(f,axs[0])
        finish(f,'02_late' if late else '01_layer')

    f=canvas('检索位置持续更换，目标槽经常仍在集合中','左图为末位覆盖率（%），单键看一个值，其余看两个值同时入选。右图仅比较 Decoder 内的相邻两组。',4.65,top=1.42,bottom=.67)
    ax,b=f.subplots(1,2,gridspec_kw={'width_ratios':[1.35,1],'wspace':.20})
    z=route[route.position=='last'].copy()
    z['hit']=z.both_hit.fillna(z.value_a_hit)
    m=z.pivot(index='task',columns='index_source',values='hit').loc[tasks]*100
    cells(ax,m,m.columns,names,'{:.1f}',lo=80,fs=9.4)
    ax.set_title('值槽覆盖率  /  索引源层号',loc='left')
    r=pd.read_csv('exp/layer2/route_preview_16k/turnover.csv')
    for k,c,lab in [('last',blue,'回答前末位'),('question_mark',teal,'问号')]:
        z=r[r.position==k].groupby('to_layer').new_fraction.mean()*100
        xx=np.arange(4)
        b.plot(xx,z,'o-',color=c,label=lab)
        for i,val in enumerate(z):
            b.text(i,val+ (2.7 if (k=='last')==(i==2) else -3.25),f'{val:.1f}',ha='center',color=c,fontsize=10)
    b.set_xticks(xx,['H25','H29','H33','H37']); b.set_xlim(-.25,3.3)
    b.set_ylim(22,72);b.set_yticks([25,35,45,55,65]);b.yaxis.set_major_formatter(PercentFormatter(100,0))
    b.grid(axis='y',color=light);b.legend(loc='upper right');b.set_title('相对上一组新选的槽占比',loc='left')
    finish(f,'03_route')

    f=canvas('同一个检索集合，各头赋给目标的权重不同','双键测试集   /   格子为目标值槽减另一值槽的平均注意力，单位为百分点。只统计两个问法都能访问两个值槽的配对。',6.1,top=1.38,bottom=.62)
    roles=pd.read_csv(d['h']/'test_roles.csv')
    axes=f.subplots(2,1,gridspec_kw={'hspace':.47})
    f.subplots_adjust(right=.892)
    for ax,k,lab in zip(axes,['key','last'],['键名数字位置','回答前末位']):
        m=roles[(roles.position==k)&(roles.role=='select')].pivot(index='head',columns='layer',values='conditional')
        im=ax.imshow(100*m,origin='lower',cmap='RdBu',vmin=-90,vmax=90,interpolation='nearest',aspect='auto',extent=(.5,40.5,-.5,63.5))
        ax.set_ylabel('头号');ax.set_yticks([0,15,31,47,63]);ax.set_xticks([1,3,5,9,13,15,20,25,29,33,37,40])
        ax.axvline(20.5,color=ink,ls='--',lw=.9)
        ax.set_title(lab,loc='left');ax.set_facecolor('#E0E1E6')
        spots=d['rep'].query("role=='select' and split=='test' and kind=='candidate' and position==@k")
        ax.scatter(spots.layer,spots['head'],s=64,edgecolors=amber,facecolors='none',lw=1.3,clip_on=False)
    f.colorbar(im,cax=f.add_axes([.92,.11,.013,.66]),ticks=[-90,-45,0,45,90])
    finish(f,'04_heads')

    f=canvas('消融三个候选头后，答案分差如何改变','横轴为对照消融分差减候选消融分差，正值表示候选消融让分差更小。横线为按背景配对重采样的 95% 区间。',5.85,top=1.1,bottom=.94)
    f.subplots_adjust(left=.198,right=.965)
    ax=f.subplots()
    ax.axvline(0,ls='--',color=muted,lw=1.1);ax.grid(axis='x',color=light,lw=.7);ax.set_axisbelow(True)
    lab=[]
    for j,(t,r,desc) in enumerate([('single','select','单键 · 目标选择（迁移）'),('double','joint','双键 · 共同关注'),('double','select','双键 · 目标选择'),('hop1','first','一跳 · 第一条边'),('hop1','second','一跳 · 第二条边变化'),('hop2','first','两跳 · 第一条边'),('hop2','second','两跳 · 第二条边变化')]):
        lab.append(desc)
        for s,col,m,dy in [('enc',teal,'o',.14),('dec',blue,'s',-.14)]:
            z=effects.query("metric=='vocab_margin' and task==@t and role==@r and stage==@s").iloc[0]
            x=z.control_minus_candidate
            ax.errorbar(x,6-j+dy,xerr=[[x-z.control_minus_candidate_ci025],[z.control_minus_candidate_ci975-x]],color=col,fmt=m,ms=6,lw=2,capsize=3,label=('Encoder' if s=='enc' else 'Decoder') if not j else None)
    ax.set_xlim(-.78,.78);ax.set_yticks(range(7),lab[::-1]);ax.tick_params(axis='y',pad=9)
    ax.set_xlabel('正确 token 相对全词表最强竞争项的分差变化（logit）')
    legend(f,ax)
    finish(f,'05_effects')

    def maps(key,title,sub,panels,ncol,height):
        f=canvas(title,sub,height,top=1.35,bottom=.55)
        nrow=len(panels)//ncol
        f.subplots_adjust(left=.097,right=.913)
        axs=f.subplots(nrow,ncol,squeeze=False,gridspec_kw={'hspace':.41,'wspace':.31}).ravel()
        for ax,(task,target,caption,sites) in zip(axs,panels):
            z=pos[(pos.task==task)&(pos.target==target)].pivot(index='position_name',columns='layer',values='accuracy')
            keys,labs=zip(*sites)
            mat=z.loc[list(keys)].to_numpy()*100
            im=ax.imshow(mat,aspect='auto',cmap=cm,vmin=0,vmax=100,interpolation='nearest')
            ax.set_yticks(np.arange(len(labs)),labs);ax.tick_params(axis='y',labelsize=10,pad=6)
            ticks=[1,5,10,15,20,25,30,35,40]
            ax.set_xticks(np.array(ticks)-1,ticks)
            ax.set_title(caption,loc='left',fontsize=12.5)
            ax.axvline(19.5,color='white',lw=1.2)
            ax.axvline(19.5,color=ink,lw=.95,ls='--')
        f.colorbar(im,cax=f.add_axes([.933,.20,.012,.54]),ticks=[0,25,50,75,100],format=PercentFormatter(100,0))
        finish(f,key)

    tail=[('body_end','正文末'),('query_start','提问开头'),('key_prefix','键前缀 K'),('key_number','键名数字'),('question_mark','问号'),('instruction_end','指令末'),('assistant','助手标记'),('last','回答前末位')]
    single=[('fact1_pre','事实值前'),('fact1_value','颜色本身'),('fact1_newline','换行'),('fact1_next','下一词')]+[('fact1_plus'+str(x),'+'+str(x)) for x in [64,127,128,129,256,512,1024,2048,4096]]+tail
    maps('06_position_single','单键颜色在正文与问题各位置的可读性','每行是一个采样位置，行间距不代表实际距离。横轴为层号，虚线分隔 H20 与 H21。颜色越深，线性读出越准。',[('single','color','六分类测试准确率   /   +n 表示距颜色向后 n 个 token',single)],1,7.05)
    double=[('fact1_value','第一条值'),('fact2_value','第二条值')]+tail
    maps('07_position_double','双键任务中，两条记录与目标颜色在各位置的可读性','每格使用该位置与该层的独立读出。下排右图使用同一六分类探针的两个颜色分数，按成对问题计分。',[
      ('double',k,cap,double) for k,cap in [('first_color','第一条记录的颜色'),('second_color','第二条记录的颜色'),('asked_color','当前问题指定的颜色'),('both_queries_prefer_target','同历史换问，两次都更偏好对应颜色')]],2,7.1)
    graph=[('edge1_value','边 1 终点'),('edge2_value','边 2 终点'),('body_end','正文末'),('start','起点字母'),('step','步数'),('question_mark','问号'),('instruction_end','指令末'),('last','回答前末位')]
    maps('08_position_graph','同图换问，追踪两个节点在深度与位置上的变化','横轴为层号。路径用 A → B → D 表示，边按路径顺序标注。横向比较两个读出目标，纵向比较两种问法。',[
        (t,k,cap+'   /   '+label,graph) for t,cap in [('hop1','问一步'),('hop2','问两步')] for k,label in [('middle','读出 B'),('end','读出 D')]],2,6.65)

    f=canvas('移除分支后，准确率与正确答案概率的变化','每格对应 240 条测试输入。左图数字是答对的题数，右图是完整模型减干预模型的平均正确答案对数概率，越大表示损失越大。',5.3,top=1.43,bottom=.61)
    f.subplots_adjust(left=.191,right=.97)
    axs=f.subplots(1,2,gridspec_kw={'wspace':.15})
    for ax,k,cap in zip(axs,['hits','logp_loss'],['严格首 token 命中数','正确答案 log 概率损失（nat）']):
        m=kt.pivot(index='mode',columns='task',values=k).loc[modes,tasks]
        ishit=k=='hits'
        cells(ax,m,names,cond if ishit else ['']*6,'{:.0f}' if ishit else '{:.2f}',lo=0 if ishit else -.3,hi=240 if ishit else 13.2,cmap=cm if ishit else warm)
        ax.set_title(cap,loc='left')
    finish(f,'09_kv')

    f=canvas('关闭不同分支，预测会落到不同类型的 token 上','每条横柱为 240 题。双键按两个已有颜色区分，图输入按 A → B → D 区分。灰色为首 token 落在合法标签集合外。',7.6,top=1.31,bottom=.96)
    f.subplots_adjust(left=.196)
    axs=f.subplots(2,1,gridspec_kw={'hspace':.65})
    for ax,t,title,codes,colors,labels in [(axs[0],'double','双键',['gold_color','distractor','other','outside'],[teal,amber,blue,'#B9C5D0'],['目标颜色','另一记录的颜色','其他合法颜色','集合外']),
        (axs[1],'hop1','一跳',['middle','start','end','other','outside'],[teal,amber,purple,blue,'#B9C5D0'],['正确终点 B','题中起点 A','后继 D','其他合法字母','集合外'])]:
        x=categories[categories.task==t].set_index('mode').loc[modes]
        lft=np.zeros(6)
        for k,c,label in zip(codes,colors,labels):
            vals=x[k].to_numpy()
            ax.barh(range(6),vals,left=lft,label=label,color=c,height=.75)
            for i,val in enumerate(vals):
                if val>=12: ax.text(lft[i]+val/2,i,str(val),ha='center',va='center',color=ink if k=='outside' else 'white',size=10)
            lft+=vals
        ax.set_yticks(range(6),cond);ax.tick_params(axis='y',pad=8)
        ax.set_xlim(0,240);ax.set_xticks([]);ax.invert_yaxis()
        ax.spines.bottom.set_visible(False)
        ax.legend(loc='upper center',bbox_to_anchor=(.48,-.02),ncol=len(codes),fontsize=10)
        ax.set_title(title,loc='left',pad=4)
    finish(f,'10_types')

    f=canvas('先关掉 Encoder Local，会如何改变 Decoder Global 的影响？','每条线连接 E-Local 开启和关闭时，再去掉 D-Global 产生的平均 log 概率损失。误差线是按背景或关系图重采样的 95% 区间。',4.65,top=1.25,bottom=.79)
    ax=f.subplots();ax.axhline(0,color=muted,ls='--',lw=1)
    ax.grid(axis='y',color=light);ax.set_axisbelow(True)
    for j,t in enumerate(tasks):
        z=ke[(ke.task==t)&(ke.metric=='gold_logp')]
        zz=pd.concat([z[(z.reference=='clean')&(z.condition==modes[4])],z[(z.reference==modes[1])&(z.condition==modes[5])]])
        y=zz.reference_minus_condition.to_numpy()
        ax.plot([j-.105,j+.105],y,color='#b2c1cf',lw=2)
        for i,(c,m,label) in enumerate([(blue,'o','E-Local 开启'),(amber,'s','E-Local 关闭')]):
            ax.errorbar(j+(i-.5)*.21,y[i],yerr=[[y[i]-zz.ci025.iloc[i]],[zz.ci975.iloc[i]-y[i]]],color=c,capsize=4,fmt=m,ms=7,label=label if j==0 else None)
            ax.text(j+(i-.5)*.21,y[i]+(.62 if i==0 else -1.0),f'{y[i]:.2f}',color=c,ha='center')
    ax.set_xticks(range(4),names);ax.set_ylim(-1.5,6.5);ax.set_xlim(-.5,3.5);ax.set_ylabel('移除 D-Global 的额外损失（nat）')
    legend(f,ax,2)
    finish(f,'11_interaction')

    f=canvas('同一批双键输入，键名位置先出现目标偏好','上图比较两个位置的线性探针和末位原输出头。下图在相同位置比较全部 64 个头的平均注意力差。横轴为层号。',6.4,top=1.35,bottom=.91)
    f.subplots_adjust(left=.09)
    a,b=f.subplots(2,1,gridspec_kw={'hspace':.51})
    lineaxis(a)
    for k,lab,col in [('key_number','键名数字',teal),('last','回答前末位',blue)]:
        m=d['bridge'].query('position==@k')
        a.plot(layers,m.color_acc*100,color=col,label='探针 · '+lab)
        b.plot(layers,m.mean_head_diff*100,color=col,label=lab)
    a.plot(layers,m.last_vocab_acc*100,color=amber,label='原输出头 · 末位',ls='--')
    a.set_title('当前问题的目标颜色命中率',loc='left')
    b.set_title('目标值槽减另一值槽的平均注意力（百分点）',loc='left')
    b.set_ylim(-.45,7.45);b.set_yticks([0,2,4,6]);b.set_xticks([1,5,9,15,20,25,30,35,37,40]);b.set_xlim(.5,40.5)
    b.axvspan(20.5,40.5,facecolor='#F0F5FA',zorder=-2)
    b.grid(axis='y',color=light);b.set_axisbelow(True);b.axvline(20.5,color=muted,lw=.9,ls='--')
    for x,y,col in [(9,6.469,teal),(37,5.791,blue)]:
        b.text(x,y+.36,f'H{x}   {y:.2f}',color=col,ha='center',fontsize=10)
    f.legend(a.get_legend_handles_labels()[0],['键名数字','回答前末位','原输出头 · 末位'],loc='lower center',ncol=3,bbox_to_anchor=(.5,.015))
    finish(f,'12_alignment')
    print('Report charts completed.')
