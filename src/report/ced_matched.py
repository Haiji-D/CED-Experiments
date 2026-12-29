"""Read the saved layer experiment. Compare each queried color with its own distractor."""
import csv
import os
from pathlib import Path
import numpy as np
from matplotlib import font_manager as fm
import matplotlib.pyplot as plt


def read():
    root = Path(os.environ['LAYER_RUN'])
    with (root/'offline/double.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split']=='test']
    ids = np.array([int(r['id']) for r in rows])
    assert len(set(ids)) == len(rows) == 240
    assert len({r['group'] for r in rows}) == 60
    with np.load(root/'offline/candidate_logits.npz') as cache:
        z = cache['scores'][ids].astype('float64')
        labels = cache['labels'].tolist()
        token_ids = cache['token_ids']
    assert z.shape == (240,40,22) and np.isfinite(z).all()
    i = np.arange(len(rows))
    a,b = ([labels.index(r[key]) for r in rows] for key in ('asked','unasked'))
    assert all(x!=y and max(x,y)<6 for x,y in zip(a,b))
    diff = z[i,:,a] - z[i,:,b]
    np.testing.assert_allclose(diff[:,-1], [float(r['margin']) for r in rows],atol=1e-5)
    with np.load(root/'analysis/lens.npz') as native:
        assert np.array_equal(native['answer_id'][ids],token_ids[a])
        assert np.array_equal(native['top1'][ids,-1],token_ids[z[:,-1].argmax(1)])
    with (root/'paper_figures/by_task.csv').open() as f:
        counts = {(int(r['layer']),r['readout']):int(r['correct'])
                  for r in csv.DictReader(f) if r['task']=='double'}
    data = []
    for h,vals in enumerate(diff.T,1):
        data.append(dict(layer=h,n=len(rows),mean_margin=vals.mean(),median_margin=np.median(vals),
                         asked_wins=int((vals>0).sum()),ties=int((vals==0).sum()),
                         probe=counts[h,'probe'],six_colors=counts[h,'lens_labels'],
                         vocabulary=counts[h,'lens_vocab']))
    return data


def main():
    data = read()
    with open(os.environ['OUT_CSV'],'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    font = os.environ['REPORT_FONT']
    fm.fontManager.addfont(font)
    plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.size':11,
                         'text.color':'#152e41','axes.labelcolor':'#284459','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(13.7,4.8))
    fig.subplots_adjust(bottom=.21,top=.76,left=.065,right=.97,wspace=.24)
    fig.text(.045,.892,'同一批双键题，模型从哪一层开始更偏向被问的颜色？',fontsize=18,weight='bold')
    fig.text(.045,.82,'测试集 240 题   /   回答前最后一个位置   /   竖虚线左侧为 Encoder，右侧为 Decoder',color='#496079')
    h=np.arange(1,41)
    for ax in axes:
        ax.axvspan(1,20.5,color='#eff6fa')
        ax.axvline(20.5,ls='--',lw=1.1,c='#8399a8')
        ax.grid(axis='y',alpha=.25)
        ax.spines[['top','right','left']].set_visible(False)
        ax.set(xticks=[1,5,10,15,20,25,30,35,40],xlim=(1,40.4),xlabel='层号')
    for key,name,col in [('probe','外接探针选对颜色','#147e76'),('asked_wins','原输出头更偏向目标色','#d17317'),
                         ('vocabulary','全词表严格答对','#365ca4')]:
        axes[0].plot(h,[r[key] for r in data],label=name,c=col,lw=2.2)
    axes[0].set(ylim=(-5,252),yticks=[0,60,120,180,240],ylabel='题数')
    axes[0].legend(frameon=True,loc='lower left',bbox_to_anchor=(.35,.13),fontsize=9.6,
                   facecolor='white',framealpha=.95,edgecolor='none')
    axes[1].plot(h,[r['mean_margin'] for r in data],lw=2.3,c='#d17317')
    axes[1].set(ylim=(-1,21),yticks=[0,5,10,15,20],ylabel='平均分差（目标色减另一色）')
    for layer,offset in [(20,(0,12)),(31,(-23,12)),(36,(-35,11)),(40,(3,-32))]:
        v=data[layer-1]['mean_margin']
        axes[1].scatter(layer,v,c='#ad5511',s=24,zorder=4)
        axes[1].annotate(f'H{layer}  {v:.2f}',(layer,v),xytext=offset,textcoords='offset points',
                         ha='center' if layer<40 else 'right',fontsize=9.6,
                         arrowprops=dict(arrowstyle='-',color='#956037') if layer==40 else None)
    fig.text(.045,.047,'左图橙线只比较题中两种颜色，蓝线要求原输出头在整个词表中选对首个 token。右图的分差大于零，表示目标色得分平均更高。',fontsize=10.5)
    fig.savefig(os.environ['DEST'],dpi=155)
    plt.close(fig)
    print('Verified all 240 final margins and token predictions. H20',data[19], 'H40',data[-1])


if __name__=='__main__':
    main()
