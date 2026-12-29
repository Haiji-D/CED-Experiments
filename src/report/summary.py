"""Offline tables and figures from completed CED runs. No weight loading or fitting."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
from tokenizers import Tokenizer

env=os.environ
out,fig,data=[Path(env[k]) for k in ('REPORT_TABLE','REPORT_FIG','REPORT_DATA')]
seed,draws=int(env['REPORT_SEED']),int(env['REPORT_DRAWS'])
l=Path('exp/layer1/layer1_16k')
v=Path('exp/poskv/poskv_16k/analysis')
h=Path('exp/head2/head2_16k_full')
read=pd.read_csv
def load(path): return json.loads(path.read_text())
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def save(df,name):
    df.to_csv(out/(name+'.csv'),index=False,float_format='%.9g')
def ci(x,group):
    tmp=pd.DataFrame({'x':np.asarray(x),'group':np.asarray(group)})
    m=tmp.groupby('group').x.mean().to_numpy()
    assert np.isclose(np.mean(m),tmp.x.mean())
    idx=np.random.default_rng(seed).integers(0,len(m),(draws,len(m)))
    return np.quantile(m[idx].mean(1),[.025,.975])

tasks=['single','double','hop1','hop2']
names=['单键','双键','一跳','两跳']
modes=['clean','enc_no_local','enc_no_global','dec_no_local','dec_no_global','enc_no_local_dec_no_global']
cond=['完整模型','关 E-Local','关 E-Global','关 D-Local','关 D-Global','关 E-Local 和 D-Global']
cfg=load(h/'config.json')
vc=load(v.parent/'config.json')
ds=load(data/'manifest.json')
assert sha(data/'manifest.json')==cfg['dataset']==vc['dataset']==load(l/'extraction.json')['dataset']
assert ds['files']['examples.jsonl']==sha(data/'examples.jsonl')
assert ds['config']['tokenizer']==sha(Path(env['REPORT_TOKENIZER']))
tok=Tokenizer.from_file(env['REPORT_TOKENIZER'])
rows=pd.DataFrame([json.loads(x) for x in (data/'examples.jsonl').read_text().splitlines()]).set_index('id')
test=rows[rows.split=='test']
assert rows.groupby('group').split.nunique().max()==1 and len(test)==960 and test.group.nunique()==340
assert rows.groupby(['task','split']).size().unstack()[['train','val','test']].eq([720,240,240]).all().all()
lens=np.load(l/'analysis/lens.npz')
pr=np.load(l/'analysis/probes.npz')
lr=read(l/'analysis/layer_scores.csv')
by=read(l/'paper_figures/by_task.csv')
fixed=read('exp/layer3/preview_16k/fixed_prefix.csv').query("split=='test'")
assert np.array_equal(lens['answer_id'],rows.answer_id)
profile=read(h/'test_profiles.csv')
route=read(h/'test_routes.csv')
rep=read(h/'replication.csv')
effects=read(h/'effects.csv')
ht=read(h/'trials.csv')
old=read(h.parent/'head2_16k/trials.csv')
kv=read(v/'kv_trials.csv')
ke=read(v/'kv_effects.csv')
pos=read(v/'position_scores.csv')
assert len(profile)==40960 and len(effects)==132 and len(ke)==264
assert len(pos)==22720 and pos[['task','layer','target','position']].duplicated().sum()==0
assert len(ht)==7680 and len(kv)==5760
assert not ht.duplicated(['id','condition']).any() and not kv.duplicated(['id','mode']).any()
pd.testing.assert_frame_equal(old.sort_values(['id','condition']).reset_index(drop=True),
    ht.merge(old[['id','condition']],on=['id','condition']).sort_values(['id','condition']).reset_index(drop=True))
for table,key in [(ht,'condition'),(kv,'mode')]:
    clean=table[table[key]=='clean'].set_index('id').sort_index()
    assert np.array_equal(clean.index,test.index)
    assert np.array_equal(clean.pred_id,lens['top1'][test.index,-1])
    assert table.group.tolist()==rows.loc[table.id,'group'].tolist()
    assert table.answer.tolist()==rows.loc[table.id,'answer'].tolist()
    table['correct']=table.pred_id.to_numpy()==rows.loc[table.id,'answer_id'].to_numpy()
    table['same']=table.pred_id.to_numpy()==clean.loc[table.id,'pred_id'].to_numpy()
    table['baseline']=clean.loc[table.id,'pred_id'].to_numpy()==rows.loc[table.id,'answer_id'].to_numpy()
    table['loss']=table.baseline & ~table.correct
    table['rescue']=~table.baseline & table.correct
    table['decoded']=table.pred_id.map({k:tok.decode([int(k)],skip_special_tokens=False).strip() for k in table.pred_id.unique()})
    table['trim']=table.decoded==table.answer
    table['valid']=[x in (cfg['labels'][6:] if t.startswith('hop') else cfg['labels'][:6]) for x,t in zip(table.decoded,table.task)]
    assert table.groupby('id').size().eq(6 if key=='mode' else np.where(test.task=='single',5,9)).all()
    for t,g in table.groupby('task'):
        assert g.groupby(key).size().eq(240).all()
print('Audited',len(rows),'prompts;',len(old),'overlapping Head rows;',len(kv),'KV rows; all clean Top-1 agree.')
base=kv.query("mode=='clean'").set_index('id')
kt=[]; paired=[]; layers=[]
def prop(x): return 100*float(np.mean(x))
for task in tasks:
    ids=test.index[test.task==task]
    groups=test.loc[ids,'group']
    assert np.array_equal(ids,pr[task+'_ids'])
    probe=pr[task+'_pred']==pr[task+'_labels'][:,None]
    assert np.allclose(probe.mean(0),lr.query("target==@task and method=='probe'").accuracy)
    top=lens['top1'][ids]; hit=top==lens['answer_id'][ids,None]
    assert np.array_equal(hit[:,19:].sum(0),fixed.query('task==@task').exact_hits)
    same=top==top[:,[-1]]
    stable=np.logical_and.accumulate(same[:,::-1],axis=1)[:,::-1]
    for j in range(40):
        layers.append([task,j+1,probe[:,j].sum(),hit[:,j].sum(),same[:,j].sum(),stable[:,j].sum(),
                       np.median(lens['rank'][ids,j]),lens['prob'][ids,j].mean()])
    for mode in modes:
        z=kv.query('task==@task and mode==@mode').set_index('id').loc[ids]
        a=base.loc[ids]
        goldloss=a.gold_logp-z.gold_logp
        if mode!='clean':
            raw=ke.query("task==@task and reference=='clean' and condition==@mode").set_index('metric')
            for col,metric in [('correct','accuracy'),('gold_logp','gold_logp'),('vocab_margin','vocab_margin')]:
                assert np.isclose(raw.loc[metric,'condition_mean'],z[col].mean(),atol=1e-5)
        kt.append([task,mode,int(z.correct.sum()),z.trim.sum(),z.valid.sum(),z.same.sum(),z.loss.sum(),z.rescue.sum(),
                   z.pred_id.nunique(),int(z.pred_id.value_counts().max()),z.gold_logp.mean(),np.exp(z.gold_logp).mean(),z.vocab_margin.mean(),
                   goldloss.mean(),*ci(goldloss,groups)])
        # Cross-tabulate successes, never interpret conditioning on baseline success as an intervention.
        ok=probe[:,19] & hit[:,-1]
        paired.append([task,mode,probe[:,19].sum(),ok.sum(),(ok & z.correct.to_numpy()).sum(),(ok & ~z.correct.to_numpy()).sum()])
kt=pd.DataFrame(kt,columns='task mode hits trimmed valid same lost gained distinct max_count logp prob margin logp_loss ci025 ci975'.split())
save(kt,'kv_outcomes')
cross=pd.DataFrame(paired,columns='task mode probe20 probe20_and_native_correct retained lost'.split())
save(cross,'paired_layer_kv')
depth=pd.DataFrame(layers,columns='task layer probe_hits native_hits same_final stable_through_final median_rank mean_prob'.split())
save(depth,'layer_trajectory')
save(ht.groupby(['task','condition'],as_index=False)[['correct','loss','rescue','same','valid','trim']].sum(),'head_flips')
pair=rep.pivot(index=['role','stage','pair','split','position','layer'],columns='kind',values=['head','conditional','av_norm'])
pair.columns=['_'.join(k) for k in pair.columns]
pair=pair.reset_index()
pair['norm_ratio']=pair.av_norm_candidate/pair.av_norm_control
pair['score_diff']=pair.conditional_candidate-pair.conditional_control
save(pair,'head_matches')
pf=profile.query("position=='last'").copy()
assert np.allclose(profile[['global','window','sink']].sum(1),1,atol=1e-5)
pf['block']=pd.cut(pf.layer,[0,2,20,40],labels=['early','enc','dec'])
save(pf.groupby(['task','block'],observed=True,as_index=False)[['window','global','sink','slot_a','slot_b']].mean(),'head_mass')
# Within-background, query-paired comparison at two stages. Candidate and control act on three sites each.
du=ht[ht.task=='double'].copy()
du['gap']=[row[r.answer]-row[r.evidence[1-int(r.position)]['text'].split()[-1]] for row,r in zip(du.to_dict('records'),rows.loc[du.id].itertuples())]
gaps=du.pivot(index=['group','id'],columns='condition',values='gap').groupby(level=0).mean()
for role in ['joint','select']:
    for stage in ['enc','dec']:
        key=role+'_'+stage
        gaps[key]=gaps[key+'_control']-gaps[key+'_candidate']
        assert np.isclose(gaps[key].mean(),effects.query("role==@role and stage==@stage and metric=='target_minus_other'").control_minus_candidate.item(),atol=2e-6)
save(gaps.reset_index(),'double_head_gaps')
print('Head control-candidate positive groups', (gaps[['joint_enc','joint_dec','select_enc','select_dec']]>0).sum().to_dict())
labelids=dict(zip(cfg['labels'],cfg['label_ids']))
for col in ['start','middle','end']:
    kv['is_'+col]=kv.pred_id.to_numpy()==rows.loc[kv.id,col].map(labelids).to_numpy()
# Classify by literal token, not just canonical label. 'outside' includes non-exact tokens.
categories=[]
for task in tasks:
    for mode in modes:
        z=kv.query('task==@task and mode==@mode').copy()
        p=z.pred_id.value_counts()
        topid=int(p.index[0])
        if task.startswith('hop'):
            pool=cfg['label_ids'][6:]
            code=np.select([z.is_start,z.is_middle,z.is_end,z.pred_id.isin(pool)],['start','middle','end','other'],'outside')
        elif task=='double':
            other=[labelids[r.evidence[1-int(r.position)]['text'].split()[-1]] for r in rows.loc[z.id].itertuples()]
            code=np.select([z.correct,z.pred_id==other,z.pred_id.isin(cfg['label_ids'][:6])],['gold','distractor','other'],'outside')
        else:
            code=np.select([z.correct,z.pred_id.isin(cfg['label_ids'][:6])],['gold','other'],'outside')
        categories.append([task,mode,topid,repr(tok.decode([topid],skip_special_tokens=False)),p.iloc[0],*[(code==k).sum() for k in ['gold','distractor','start','middle','end','other','outside']]])
categories=pd.DataFrame(categories,columns='task mode modal_token_id modal_text modal_n gold_color distractor start middle end other outside'.split())
assert categories.iloc[:,5:].sum(axis=1).eq(240).all()
save(categories,'kv_output_types')
prefix=read(v/'prefix_checks.csv')
assert prefix.identical_before.eq(prefix.pairs).all() and prefix.identical_at_change.eq(0).all()
assert prefix.max_relative_diff_before.max()==0
contrasts=[]
for task in tasks:
    ids=test.index[test.task==task]
    groups=test.loc[ids,'group']
    positions=vc['positions'][task]
    for layer in range(1,41):
        with np.load(v/'probes'/f'{task}_{layer:02}.npz') as cache:
            keys=cache['targets'].tolist()
            mat=cache['hit']
            assert np.array_equal(cache['ids'],ids)
        sub=pos[(pos.task==task)&(pos.layer==layer)]
        means=sub.pivot(index='position_name',columns='target',values='accuracy').loc[positions,keys]
        assert np.allclose(mat.mean(2),means.to_numpy(),atol=1e-7)
        if task=='single':
            pairs=[('color','key_number','body_end'),('color','fact1_plus4096','fact1_pre'),('color','fact1_plus127','fact1_plus128')]
        elif task=='double':
            pairs=[(k,a,b) for k in ['asked_color','both_queries_prefer_target','asked_position'] for a,b in [('key_number','key_prefix'),('key_number','last')]]
        else:
            pairs=[(k,'last','start') for k in ['middle','end']]
        for key,p1,p2 in pairs:
            x,y=mat[[positions.index(p1),positions.index(p2)],keys.index(key)].astype(float)
            if key=='both_queries_prefer_target':
                assert np.array_equal(x[::2],x[1::2]) and np.array_equal(y[::2],y[1::2])
            contrasts.append([task,layer,key,p1,p2,x.mean(),y.mean(),(x-y).mean(),*ci(x-y,groups)])
        if task=='double':
            assert (mat[positions.index('key_prefix'),keys.index('both_queries_prefer_target')]==0).all()
pc=pd.DataFrame(contrasts,columns='task layer target left right left_mean right_mean delta ci025 ci975'.split())
save(pc,'position_contrasts')
print('Validated',len(pos),'position summaries and',prefix.pairs.sum(),'paired layer/prefix checks')
joint=ke[ke.reference=='DG_loss_with_EL_off'].copy()
save(joint,'kv_interaction')
for task in tasks:
    p=kt[kt.task==task].set_index('mode')
    for col,metric in [('logp','gold_logp'),('margin','vocab_margin'),('hits','accuracy')]:
        contrast=(p.loc[modes[1],col]-p.loc[modes[5],col])-(p.loc[modes[0],col]-p.loc[modes[4],col])
        if col=='hits': contrast/=240
        assert np.isclose(contrast,joint.query("task==@task and metric==@metric").reference_minus_condition.item(),atol=2e-6)
print('Checked EL x DG repeated contrasts; no new forward or probe fitting.')
# Same background and same color assignment, two different keys exactly once.
double_pairs=[]
for mode in modes:
    z=kv.query("mode==@mode and task=='double'").set_index('id').sort_index()
    rr=rows.loc[z.index]
    assert (rr.position.to_numpy().reshape(-1,2)==[0,1]).all()
    assert all(x==y for x,y in zip(rr.evidence.iloc[::2],rr.evidence.iloc[1::2]))
    hit=z.correct.to_numpy().reshape(-1,2)
    pred=z.pred_id.to_numpy().reshape(-1,2)
    label=rr.answer_id.to_numpy().reshape(-1,2)
    first,second=pred==label[:,[0]],pred==label[:,[1]]
    grp=rr.group.to_numpy()[::2]
    both=hit.all(1)
    double_pairs.append([mode,*hit.sum(0),both.sum(),first.all(1).sum(),second.all(1).sum(),(pred==label[:,::-1]).all(1).sum(),
                         (pred[:,0]==pred[:,1]).sum(),*ci(both,grp),*ci(hit[:,1].astype(float)-hit[:,0],grp)])
dqc=pd.DataFrame(double_pairs,columns='mode ask_first_hit ask_second_hit both_correct always_first always_second both_swapped same_pred both_ci025 both_ci975 second_minus_first_ci025 second_minus_first_ci975'.split())
save(dqc,'double_kv_pairs')
print(dqc.to_string(index=False))
# Key digit and final token are identical sampling sites in the two pipelines.
hq=load(h/'positions.json')
vp=load(v.parent/'positions.json')
ii=test.index[test.task=='double']
for i in ii:
    for k,j in [('key_number',0),('last',3)]:
        assert hq[str(i)]['pos'][j]==vp[i][vc['positions']['double'].index(k)]
align=[]
for label,p,k in [('key_number','key','key_number'),('last','last','last')]:
    fp=profile[(profile.task=='double')&(profile.position==p)].copy()
    fp['diff']=fp.slot_a-fp.slot_b
    am=fp.groupby('layer')['diff'].mean()
    z=pos[(pos.task=='double')&(pos.position_name==k)]
    for layer in range(1,41):
        score=z[z.layer==layer].set_index('target').accuracy
        align.append([label,layer,am[layer],score.asked_color,score.both_queries_prefer_target,
                      depth.query("task=='double' and layer==@layer").native_hits.item()/240])
bridge=pd.DataFrame(align,columns='position layer mean_head_diff color_acc both_pair_acc last_vocab_acc'.split())
save(bridge,'double_depth_alignment')
assert len(pair)==48 and pair.query("split=='test'").score_diff.gt(0).all()
assert all((ke[ke.reference=='clean'].groupby('task').size()>0))
from plots import render
render(globals())
