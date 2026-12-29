"""Compare untruncated 1017 input lengths to the local and shared attention budgets."""
from pathlib import Path
import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import NullLocator

root = Path(os.environ['DATA_ROOT'])
dest = Path(os.environ['LENGTH_PLOT'])
dest.parent.mkdir(exist_ok=True, parents=True)
font = os.environ['REPORT_FONT']
fm.fontManager.addfont(font)
plt.rcParams['font.family'] = fm.FontProperties(fname=font).get_name()
navy, slate, orange = '#15334d','#50677b','#b74515'
tasks = [('pg19','PG-19 · 整本书'), ('wiki103','WikiText · 单篇'),
         ('Single-Document QA','LongBench v2 · 单文档'),
         ('Multi-Document QA','LongBench v2 · 多文档'), ('longmem','LongMemEval · 会话'), ('hotpot','HotpotQA · 十段'),
         ('gsm8k','GSM8K'),('math500','MATH-500'),('humaneval','HumanEval'),
         ('csqa','CommonsenseQA'),('mmlu','MMLU'),('trivia','TriviaQA')]
fig, ax = plt.subplots(figsize=(14.2,7.9))
fig.subplots_adjust(left=.242,right=.86,top=.79,bottom=.15)
ax.set_xscale('log',base=2)
ax.set_xlim(8,2**22)
ax.set_ylim(len(tasks)-.3,-.7)
ax.spines[:].set_visible(False)
for start,stop in [(1.5,5.5),(8.5,11.5)]:
    ax.axhspan(start,stop,color='#f1f6fb',zorder=-2)
for k,t in [(128,'局部窗口 128'),(512,'D 全局 512'),(16384,'D 候选上限 16,384')]:
    ax.axvline(k,c=orange,lw=1.05,ls=(0,(4,3)),zorder=-1)
    ax.text(k,-.95,t,color=orange,fontsize=11,ha='center')
trans=ax.get_yaxis_transform()
ax.text(1.035,-.95,'中位数',transform=trans,fontsize=12,color=navy)
for i,(name,label) in enumerate(tasks):
    group=name.endswith(' QA')
    data='longbench2' if group else name
    with (root/(data+'.csv')).open() as f:
        v=[int(r['tokens']) for r in csv.DictReader(f) if not group or r['group']==name]
    lo,p10,m,p90,hi=np.percentile(v,[0,10,50,90,100])
    c=['#167462','#1e5fa6','#773e98','#99501e'][int(i>=2)+int(i>=6)+int(i>=9)]
    ax.hlines(i,lo,hi,lw=1.5,color=c,alpha=.47)
    ax.hlines(i,p10,p90,lw=6,color=c,alpha=.77)
    ax.scatter(m,i,s=85,color=c,zorder=3,edgecolors='white',linewidths=1.4)
    ax.text(1.035,i,f'{m:,.1f}'.removesuffix('.0'),va='center',color=c,transform=trans,fontsize=13)
ax.set_yticks(range(len(tasks)),[r[1] for r in tasks],fontsize=12.5)
xt=[16,64,256,1024,4096,16384,65536,262144,1048576,4194304]
ax.set_xticks(xt,['16','64','256','1K','4K','16K','64K','256K','1M','4M'],fontsize=11)
ax.xaxis.set_minor_locator(NullLocator())
ax.tick_params(axis='both',length=0,pad=9,colors=navy)
fig.text(.04,.924,'模型读完题时，有多少内容可供全局检索？',fontsize=22,color=navy)
fig.text(.04,.868,'圆点是中位数，粗线覆盖中间 80% 的样本，细线从最短延伸到最长。横轴按倍数排列。',fontsize=13,color=slate)
fig.text(.04,.036,'1017 分词器  ·  横轴单位为 token。书籍和百科按原文统计，其余按主模式计入模板，均未加入模型生成的内容。D 表示 Decoder。',fontsize=11.8,color=slate)
fig.savefig(dest,dpi=165)
