"""Plot evidence coverage and Decoder selection changes for all 40 layers."""
import os, csv, json
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle

font = os.environ['REPORT_FONT']
fm.fontManager.addfont(font)
plt.rcParams['font.family'] = fm.FontProperties(fname=font).get_name()
with open(os.environ['PROFILE']) as f:
    data = {(r['task'], int(r['index_source'])): r for r in csv.DictReader(f) if r['position']=='last'}
with open(os.environ['TURNOVER']) as f:
    delta = json.load(f)['pct']
starts = [3,9,15,21,25,29,33,37]
navy, orange = '#17334c', '#c34512'
fig, ax = plt.subplots(figsize=(16,7.25))
fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(-4.25,40.9), ylim=(8.7,-1.85))
ax.axis('off')
def label(x,y,t,size=16,c=navy,align='center'):
    ax.text(x,y,t,ha=align,va='center',color=c,fontsize=size)
def box(x,y,w,h,c,t,size=17,ink='white'):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='white',lw=2))
    label(x+w/2,y+h/2,t,size,ink)
label(-3.8,-1.38,'①  回答前，关键记录都入选的题目占比',20,navy,'left')
label(40,-1.38,'橙色层号选出新名单，右侧各层沿用至下一次重选',15,orange,'right')
label(-1.9,-.49,'层号')
for k in range(1,41):
    label(k-.5,-.49,str(k),15,orange if k in starts else navy)
for j,t in enumerate(['单键','双键','一跳','两跳']):
    label(-1.9,j+.5,t)
box(0,0,2,4,'#e6ecf1','仅\n局\n部',15,'#637589')
for a,b in zip(starts,starts[1:]+[41]):
    for j,t in enumerate(['single','double','hop1','hop2']):
        r=data[t,a]
        v=float(r['value_a_hit' if j==0 else 'both_hit'])*100
        box(a-1,j,b-a,1,plt.cm.Blues(.5+.4*(v-80)/20),f'{v:.1f}%')
    label((a+b)/2-1,4.32,f'{a}–{b-1} 层',13)
label(-3.8,5.19,'②  Decoder 重新选位置时，新名单中有多少是上次没有的？',19,navy,'left')
for j,(pos,name) in enumerate([('last','末位'),('question_mark','问号')]):
    label(-1.9,6.4+j,name)
    for a in starts[-4:]:
        val=delta[f'{pos}_{a-4}_{a}']['all']
        box(a-1,5.9+j,4,1,plt.cm.GnBu(.59+.31*(val-30)/35),f'{val:.1f}%')
box(0,5.9,20,2,'#f0f4f7','第 1–20 层不参与 Decoder 名单比较',16,'#546879')
box(20,5.9,4,2,'#dbe6ec','首份名单',14,navy)
for a in starts[-4:]:
    label(a+1,8.24,f'{a} 对 {a-4} 层',13)
fig.savefig(os.environ['DEST'],dpi=180)
