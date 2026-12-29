"""Explain SWA / Global on existing Head test profiles. No model calls."""
from pathlib import Path
import csv, os
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.patches import FancyBboxPatch
fm.fontManager.addfont(os.environ['REPORT_FONT'])
plt.rcParams.update({'font.family':fm.FontProperties(fname=os.environ['REPORT_FONT']).get_name(),'font.size':12})
with Path(os.environ['PROFILE']).open() as stream:
    records={(int(r['layer']),r['position'],int(r['head'])):r for r in csv.DictReader(stream) if r['task']=='double'}
ink='#152E49'; swa='#02766A'; glob='#295CA7'; gray='#B9C7D5'
f=plt.figure(figsize=(11,5.65))
def note(x,y,msg,col=ink,size=12,ha='left'):
    f.text(x,y,msg,color=col,fontsize=size,ha=ha,va='center')
def box(x,y,w,lab,color):
    f.add_artist(FancyBboxPatch((x,y-.04),w,.08,transform=f.transFigure,facecolor=color,edgecolor='none',boxstyle='round,pad=.003,rounding_size=.009'))
    note(x+w/2,y,lab,'white',12,'center')
note(.035,.924,'同一层的 64 个头都可以同时读两路信息',size=20)
box(.04,.797,.22,'SWA   最近 128 个位置',swa)
note(.279,.797,'+',size=18,ha='center')
box(.30,.797,.25,'Global   最多 512 个槽',glob)
note(.576,.797,'→',size=19,ha='center')
box(.601,.797,.35,'每个头自己分配权重，汇成一个输出',ink)
note(.04,.65,'双键测试集 240 题的平均注意力分配',size=14)
note(.86,.65,'SWA',swa,11,'center');note(.945,.65,'Global',glob,11,'center')
for j,(layer,pos,heads,lab) in enumerate([(9,'key',[9,11],'H9    键名数字'),(37,'last',[44,51],'H37  回答前末位')]):
    mid=.505-j*.238
    note(.04,mid,lab,size=12)
    for i,head in enumerate(heads):
        y=mid+.049-i*.098
        r=records[layer,pos,head]
        a,b,c=[float(r[k]) for k in ['window','global','sink']]
        assert int(r['n'])==240 and abs(a+b+c-1)<1e-5
        note(.215,y,f'{head} 号头',size=11,ha='center')
        ax=f.add_axes([.268,y-.03,.533,.06])
        ax.set_xlim(0,1);ax.set_ylim(-.5,.5);ax.axis('off')
        for w,x,col in [(a,0,swa),(b,a,glob),(c,a+b,gray)]:
            ax.barh([0],[w],left=[x],height=1,color=col,linewidth=0)
        note(.86,y,f'{a:.2%}',swa,11,'center')
        note(.945,y,f'{b:.2%}',glob,11,'center')
note(.04,.076,'每条代表一个头，灰色是未分给任何正文位置的权重。H9 的 Global 是两 token 一槽，H37 是一 token 一槽。','#536780',10.4)
f.savefig(os.environ['DEST'],dpi=160)
plt.close(f)
print('Saved',os.environ['DEST'])
