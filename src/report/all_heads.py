"""Local vs global attention for all 40 x 64 heads, averaged over double-key prompts."""
import csv,os
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
fm.fontManager.addfont(os.environ['REPORT_FONT'])
ink='#172f48'
plt.rcParams.update({'font.family':fm.FontProperties(fname=os.environ['REPORT_FONT']).get_name(),'font.size':11,'text.color':ink,'axes.unicode_minus':False})
data={}
with open(os.environ['PROFILE']) as stream:
    for r in csv.DictReader(stream):
        if r['task']!='double' or r['position'] not in ('key','last'):continue
        k=(r['position'],int(r['layer']),int(r['head']))
        assert k not in data and int(r['n'])==240
        w,g,s=map(float,(r['window'],r['global'],r['sink']))
        assert abs(w+g+s-1)<1e-6 and w+g>0
        data[k]=(w,g)
assert len(data)==5120
cmap=LinearSegmentedColormap.from_list('branches',['#006753','#38b89c','#f8f8f4','#75a9ea','#173d91'])
f=plt.figure(figsize=(15,8.85),facecolor='white')
f.text(.052,.941,'局部与全局注意力分配  ·  40 层 × 每层 64 个头',fontsize=21,weight='bold')
f.text(.053,.891,'双键测试集 240 题均值    /    每格代表一个头，左右两图的同一格代表同一层、同一头。只比较两路权重，未分给正文的权重不计入。',color='#526981',fontsize=12)
for x,pos,cap,layer,a,b in [(.059,'key','读到问题中的编号时',9,9,11),(.549,'last','准备回答时',37,44,51)]:
    ax=f.add_axes([x,.235,.417,.565])
    mass=np.array([[data[pos,l,h] for h in range(64)] for l in range(1,41)])
    share=mass[:,:,1]/mass.sum(axis=2)
    im=ax.imshow(share,cmap=cmap,vmin=0,vmax=1,aspect='auto',interpolation='nearest',extent=[-.5,63.5,40.5,.5])
    ax.set_title(cap,fontsize=15,color=ink,pad=11,loc='left')
    ax.set_xticks([0,8,16,24,32,40,48,56,63])
    ax.set_yticks([1,5,9,15,20,25,30,35,37,40])
    ax.tick_params(length=0,pad=5,labelcolor=ink)
    ax.set_ylabel('层号',color=ink);ax.set_xlabel('头号',color=ink,labelpad=3)
    for side in ax.spines.values():side.set_visible(False)
    ax.axhline(20.5,color='white',lw=2)
    ax.axhline(20.5,color=ink,lw=1,ls='--')
    for h in (a,b):
        for col,lw in [('white',3.3),('#ee6800',1.8)]:
            ax.add_patch(Rectangle((h-.68,layer-.68),1.36,1.36,fill=False,ec=col,lw=lw))
    for t in ax.get_yticklabels():
        if t.get_text()==str(layer):t.set_color('#c15000');t.set_fontweight('bold')
    f.text(x+.208,.136,f'橙框  ·  第 {layer} 层     {a} 号头局部占 {1-share[layer-1,a]:.1%}      {b} 号头全局占 {share[layer-1,b]:.1%}',ha='center',fontsize=12,color=ink)
    print(pos,layer,a,b,share[layer-1,[a,b]],flush=True)
bar=f.add_axes([.233,.062,.534,.023]);c=f.colorbar(im,cax=bar,orientation='horizontal')
c.outline.set_visible(False); c.set_ticks([0,.25,.5,.75,1]);c.set_ticklabels(['全局 0%','25%','50%  两路相同','75%','全局 100%'])
bar.tick_params(length=0,pad=5,labelcolor=ink)
f.text(.216,.072,'偏向局部 SWA',ha='right',va='center',color='#006753',fontsize=13,weight='bold')
f.text(.784,.072,'偏向全局 Global',ha='left',va='center',color='#173d91',fontsize=13,weight='bold')
f.savefig(os.environ['DEST'],dpi=180)
