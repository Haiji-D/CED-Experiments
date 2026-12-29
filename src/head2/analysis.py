"""Background-level paired statistics. No candidate selection on test examples."""
from collections import Counter, defaultdict
import csv
import json
import os
import random

import numpy as np

from collect import validate
from design import (LABELS, POSITIONS, RATIOS, ROLES, SOURCES, SOURCE_ID, STAGES,
                    VALUE, WIDTH, conditions, family, path_for, write_json)

SHAPE = (40,4,64)
NAMES = ('joint','select','first','second')


def load(root, group, name, sites, cfg):
    with np.load(path_for(root,group,name),allow_pickle=False) as f:
        d = dict(f)
    validate(d,group,sites,cfg)
    return d


def reached(slots,group):
    # One indicator per value-containing slot and index group, shared across heads.
    hits = np.zeros((len(group),40,4,WIDTH),bool)
    for i,row in enumerate(group):
        pos = np.array([hi-1 for lo,hi in row['spans']])
        for j,source in enumerate(SOURCES):
            targets = pos//RATIOS[source-1]
            seen = (slots[i,j,:,:,None] == targets).any(axis=1)
            hits[i,SOURCE_ID==j,:,:len(targets)] = seen
    return hits


def pair_mean(values, valid):
    # Same background with colors swapped. Every background gets at most one vote.
    count = valid.sum(0)[...,None]
    summed = (values * valid[...,None]).sum(0)
    return summed/np.maximum(1,count), count[...,0]>0


def contrasts(group,x,hits):
    """Return role, raw contrast, conditional contrast, support, unadjusted change.
    All inputs are complete groups. Query pairs remain intact until after subtraction.
    """
    val = x[...,VALUE:]
    a,b = val[...,0], val[...,1]
    ok_a, ok_b = hits[...,0],hits[...,1]
    if family(group[0])=='double':
        both = ok_a & ok_b
        together = np.minimum(a,b)
        # Null reference: uniform weight per selected global slot, holding global mass fixed.
        joint,eligible = pair_mean(together-x[...,1]/512,both)
        yield 'joint',together.mean(0),joint,eligible,joint
        # Target-minus-other is already oriented to the queried key in each version.
        diff = a-b
        paired = (diff[::2]+diff[1::2])/2
        switch,eligible = pair_mean(paired, both[::2]&both[1::2])
        yield 'select',diff.mean(0),switch,eligible,switch
    elif family(group[0])=='graph':
        # Ignore the two path edges and any other edge touching a path node.
        r = group[0]
        path_nodes = {r['start'],r['middle'],r['end']}
        by_start = {e['start']:e['text'] for e in r['evidence']}
        other = [j for j,(lo,_) in enumerate(r['spans'])
                 if path_nodes.isdisjoint(by_start[lo].split(' -> '))]
        assert len(other)==12
        def reference(weights, eligible):
            ok = eligible[...,other]
            count = ok.sum(-1)
            mean = (weights[...,other]*ok[:,:,None,:]).sum(-1)/count.clip(min=1)[...,None]
            return mean,count>0
        ref,ok = reference(val[0],hits[0])
        yield 'first',a[0],a[0]-ref,ok_a[0]&ok,a[0]
        ref,ok = reference(val[1]-val[0],hits[0]&hits[1])
        delta = b[1]-b[0]
        valid = ok_b[0]&ok_b[1]&ok
        # The start letter precedes the changed step count. Keep it as a negative control.
        yield 'second',delta,delta-ref,valid,delta


class Moments:
    def __init__(self):
        self.count = 0
        self.n = np.zeros(SHAPE[:2]+(1,),int)
        self.s, self.sq, self.raw, self.delta, self.strength = np.zeros((5,*SHAPE))
        self.halves = np.zeros((2,*SHAPE))

    def add(self,raw,contrast,valid,delta,strength):
        ok = valid[...,None]
        self.n += ok
        self.s += contrast*ok
        self.sq += contrast**2*ok
        self.halves[self.count%2] += contrast*ok
        self.raw += raw
        self.delta += delta*ok
        self.strength += strength
        self.count += 1

    def stats(self):
        n = self.n.clip(min=1)
        m = self.s/n
        se = np.sqrt(np.maximum(self.sq-self.s*m,0)/(n-1).clip(min=1)/n)
        return m,se,self.delta/n,self.strength/max(self.count,1)


class Profiles:
    def __init__(self):
        self.roles = {k:Moments() for k in NAMES}
        self.task = defaultdict(lambda:np.zeros((*SHAPE,10)))
        self.num = Counter()
        self.routes = defaultdict(lambda:np.zeros((40,4,3)))
        self.neg = 0.0

    def add(self,group,data):
        x = data['metrics']
        hits = reached(data['slots'],group)
        if np.any((x[...,VALUE:]>0)&~hits[:,:,:,None,:]):
            raise ValueError('Value-slot mass outside saved top-k')
        if family(group[0])=='graph':
            self.neg = max(self.neg,float(np.abs(x[0,:,0]-x[1,:,0]).max()))
        for i,r in enumerate(group):
            t = r['task']
            self.num[t]+=1
            ha,hb = hits[i,...,0],hits[i,...,1]
            self.routes[t] += np.stack([ha,hb,ha&hb],-1)
            v = x[i]
            a,b = v[...,VALUE], v[...,VALUE+1]
            self.task[t] += np.stack([v[...,0],v[...,1],v[...,2],v[...,3],
                                      v[...,5],v[...,6],a,b,np.minimum(a,b),
                                      np.divide(a,v[...,1],out=np.zeros_like(a),where=v[...,1]>1e-10)],-1)
        for name,raw,score,valid,delta in contrasts(group,x,hits):
            self.roles[name].add(raw,score,valid,delta,x[...,3].mean(0))

    def write(self,root,split):
        with (root/f'{split}_routes.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['task','index_source','position','n','value_a_hit','value_b_hit','both_hit'])
            for task,n in self.num.items():
                for l in SOURCES:
                    for p,label in enumerate(POSITIONS['graph' if task.startswith('hop') else task]):
                        rates = self.routes[task][l-1,p]/n
                        w.writerow([task,l,label,n,*([rates[0],'',''] if task=='single' else rates)])
        with (root/f'{split}_profiles.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['task','layer','head','position','n','window','global','sink','av_norm',
                        'fact_a','fact_b','slot_a','slot_b','min_slot','slot_a_share_global'])
            for task,n in self.num.items():
                labels = POSITIONS['graph' if task.startswith('hop') else task]
                means = self.task[task]/n
                for l,p,h in np.ndindex(SHAPE):
                    v = means[l,p,h].tolist()
                    if task=='single':
                        v[5]=v[7]=v[8]=''
                    w.writerow([task,l+1,h,labels[p],n,*v])
        with (root/f'{split}_roles.csv').open('w',newline='') as f:
            w = csv.writer(f)
            w.writerow(['role','layer','head','position','groups','eligible','raw','conditional',
                        'se','conditional_before_reference','av_norm'])
            for role,obj in self.roles.items():
                if not obj.count:
                    continue
                m,se,delta,strength = obj.stats()
                labels = POSITIONS['double' if role in ROLES['double'] else 'graph']
                for l,p,h in np.ndindex(SHAPE):
                    n = obj.n[l,p,0]
                    w.writerow([role,l+1,h,labels[p],obj.count,n,obj.raw[l,p,h]/obj.count,
                                m[l,p,h] if n else '',se[l,p,h] if n>1 else '',
                                delta[l,p,h] if n else '',strength[l,p,h]])


def select(profiles,cfg):
    """Validation only. Stable direction across alternating groups, no forced winners."""
    rng = random.Random(cfg['seed'])
    plan,excluded = {},set()
    for role,obj in profiles.roles.items():
        m,se,delta,norm = obj.stats()
        strong = ((obj.n>=cfg['min_groups']) & (m>=cfg['min_effect']) &
                  (m>cfg['z']*se) & (obj.halves>0).all(0))
        if role=='second':
            strong[:,0,:] = False
            strong &= delta>=cfg['min_effect']
        plan[role] = {}
        for stage,(lo,hi) in STAGES.items():
            choices = [(int(l)+1,int(h),int(p)) for l,p,h in np.argwhere(strong)
                       if lo<=l+1<=hi]
            choices.sort(key=lambda z: -m[z[0]-1,z[2],z[1]])
            chosen = []
            for l,h,p in choices:
                if all((l,h)!=(cl,ch) for cl,ch,_ in chosen):
                    chosen.append([l,h,p])
                    excluded.add((l,h))
                if len(chosen)==cfg['top_k']:
                    break
            plan[role][stage] = {'candidate':chosen,'control':[]}
    for role,stages in plan.items():
        norm = profiles.roles[role].stats()[3]
        for spec in stages.values():
            for l,h,p in spec['candidate']:
                pool = [j for j in range(64) if (l,j) not in excluded and
                        all((l,j)!=(cl,ch) for cl,ch,_ in spec['control'])]
                pool.sort(key=lambda j:abs(norm[l-1,p,j]-norm[l-1,p,h]))
                spec['control'].append([l,rng.choice(pool[:cfg['match_pool']]),p])
    return plan


def calibrate(root,cfg,groups):
    profiles = Profiles()
    for g in groups:
        profiles.add(g,load(root,g,'clean',[],cfg))
    plan = select(profiles,cfg)
    file = root/'selection.json'
    if file.exists() and json.loads(file.read_text())!=plan:
        raise RuntimeError('Frozen selection mismatch')
    write_json(file,plan)
    print('SELECTION_FROZEN', {r:{s:len(d['candidate']) for s,d in stages.items()}
                               for r,stages in plan.items()},flush=True)
    return plan


def outputs(row,score,cfg):
    pred,logp,margin = score[:3]
    logits = dict(zip(LABELS,score[3:].astype(float),strict=True))
    ids = dict(zip(LABELS,cfg['label_ids'],strict=True))
    result = {'accuracy':float(pred==row['answer_id']), 'gold_logp':float(logp),
              'gold_probability':float(np.exp(float(logp))), 'vocab_margin':float(margin)}
    if row['task']=='double':
        other = row['evidence'][1-row['position']]['text'].split()[-1]
        result.update(target_minus_other=logits[row['answer']]-logits[other],
                      predict_other=float(pred==ids[other]))
    elif family(row)=='graph':
        a,b,d = [row[k] for k in ('start','middle','end')]
        ref = np.mean([logits[k] for k in LABELS[6:] if k not in (a,b,d)])
        result.update(D_minus_B=logits[d]-logits[b], B_minus_rest=logits[b]-ref,
                      D_minus_rest=logits[d]-ref, predict_B=float(pred==ids[b]),
                      predict_D=float(pred==ids[d]),predict_else=float(pred not in (ids[b],ids[d])))
    return result


def effect_table(root,cfg,groups,plan):
    """Use only within-group complete conditions for a given role and stage."""
    samples = defaultdict(list)
    paired = Counter()
    with (root/'trials.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['group','id','task','answer','condition','pred_id','gold_logp','vocab_margin',*LABELS])
        for g in groups:
            scores = {}
            for name,sites in conditions(g,plan).items():
                if not path_for(root,g,name).exists():
                    continue
                s = load(root,g,name,sites,cfg)['scores']
                scores[name] = [outputs(r,x,cfg) for r,x in zip(g,s,strict=True)]
                for r,x in zip(g,s,strict=True):
                    w.writerow([r['group'],r['id'],r['task'],r['answer'],name,int(x[0]),*x[1:]])
            if 'clean' not in scores:
                continue
            for role in ROLES[family(g[0])]:
                for stage in STAGES:
                    prefix = f'{role}_{stage}'
                    names = ['clean',prefix+'_candidate',prefix+'_control']
                    if not all(n in scores for n in names):
                        continue
                    by_task = {}
                    for task in sorted({r['task'] for r in g}):
                        idx = [i for i,r in enumerate(g) if r['task']==task]
                        paired[f'{task}/{prefix}'] += len(idx)
                        by_task[task] = {}
                        for key in scores['clean'][idx[0]]:
                            triple = np.array([np.mean([scores[n][i][key] for i in idx]) for n in names])
                            samples[task,role,stage,key].append(triple)
                            by_task[task][key] = triple
                    if 'hop2' in by_task:
                        for key in ('D_minus_B','B_minus_rest','D_minus_rest','predict_B','predict_D'):
                            samples['hop2_minus_hop1',role,stage,key].append(
                                by_task['hop2'][key]-by_task['hop1'][key])
    rng = np.random.default_rng(cfg['seed'])
    with (root/'effects.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['task','role','stage','metric','groups','clean','candidate','control',
                    'clean_minus_candidate','clean_minus_control','control_minus_candidate',
                    'control_minus_candidate_ci025','control_minus_candidate_ci975'])
        for key,items in sorted(samples.items()):
            x = np.asarray(items)
            clean,ablate,ctrl = x.mean(0)
            delta = x[:,2]-x[:,1]
            ci = ['','']
            if len(x)>1:
                draw = rng.integers(len(x),size=(cfg['bootstraps'],len(x)))
                ci = np.quantile(delta[draw].mean(1),[.025,.975])
            w.writerow([*key,len(x),clean,ablate,ctrl,clean-ablate,clean-ctrl,ctrl-ablate,*ci])
    return dict(paired)


def replication(root,plan,profiles):
    with (root/'replication.csv').open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['role','stage','kind','pair','layer','head','position','split','groups',
                    'eligible','conditional','se','raw','av_norm'])
        for role,stages in plan.items():
            positions = POSITIONS['graph' if role in ROLES['graph'] else 'double']
            for stage,spec in stages.items():
                for kind,sites in spec.items():
                    for i,(l,h,p) in enumerate(sites):
                        for split,pr in profiles.items():
                            obj = pr.roles[role]
                            m,se,_,norm = obj.stats()
                            n = obj.n[l-1,p,0]
                            j = (l-1,p,h)
                            w.writerow([role,stage,kind,i,l,h,positions[p],split,obj.count,n,
                                        m[j] if n else '',se[j] if n>1 else '',
                                        obj.raw[j]/obj.count if obj.count else '',
                                        norm[j] if obj.count else ''])


def report(root,cfg,val,test):
    profiles,summary = {},{}
    plan_file = root/'selection.json'
    plan = json.loads(plan_file.read_text()) if plan_file.exists() else None
    with np.load(os.environ['LAYER_REF']) as ref:
        baseline = ref['top1'][:,-1]
    for split,groups in [('val',val),('test',test)]:
        pr = profiles[split] = Profiles()
        mismatch,peak = [],0.0
        for group in groups:
            if not path_for(root,group,'clean').exists():
                continue
            data = load(root,group,'clean',[],cfg)
            pr.add(group,data)
            peak = max(peak,float(data['metrics'][...,4].max()))
            mismatch.extend([r['id'] for r,x in zip(group,data['scores'],strict=True)
                             if baseline[r['id']]!=x[0]])
        pr.write(root,split)
        summary[split] = dict(profiled=dict(pr.num),layer1_prediction_mismatch_ids=mismatch,
                              max_av_error=peak,max_pre_step_difference=pr.neg)
    if plan is not None:
        replication(root,plan,profiles)
        summary['completed_comparisons'] = effect_table(root,cfg,test,plan)
        summary['no_candidates'] = [f'{r}/{s}' for r,stages in plan.items()
                                    for s,spec in stages.items() if not spec['candidate']]
    write_json(root/'summary.json',summary)
    print('AUDIT',summary,flush=True)
