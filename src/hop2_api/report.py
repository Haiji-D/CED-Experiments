"""Pair the hosted one-token answer with the local full-vocabulary H40 prediction."""
from collections import Counter
from pathlib import Path
import csv
import json
import numpy as np
from tokenizers import Tokenizer
from replay import read,save,check,data,base,model,out,settings


def summarize(rows):
    counts=Counter()
    for r in rows:
        for k in ('local','api'):
            counts[k+'_hits']+=r[k]==r['gold']
            counts[k+'_first_hop']+=r[k]==r['middle']
            counts[k+'_valid']+=r[k] in list('ABCDEFGHIJKLMNOP')
            counts[k+'_normalized_hits']+=r[k].strip().upper()==r['gold']
        counts['same_prediction']+=r['api']==r['local']
        counts['both_correct']+=r['api']==r['gold']==r['local']
        counts['api_only']+=r['api']==r['gold']!=r['local']
        counts['local_only']+=r['local']==r['gold']!=r['api']
    return dict(n=len(rows),**counts)


def main():
    m=read(out/'manifest.json')
    assert m['settings']==settings
    raw=list(map(json.loads,(data/'examples.jsonl').read_text().splitlines()))
    tok=Tokenizer.from_file(str(model)+'-TP4/tokenizer.json')
    with np.load(base/'analysis/lens.npz') as ref:
        local=ref['top1'][:,-1]
        gold=ref['answer_id']
    rows=[]
    fingerprints=Counter()
    for key,sha in m['requests'].items():
        i=int(key)
        item=read(out/'records'/f'{i}.json')
        ans=check(item,i,sha)
        r=raw[i]
        assert r['id']==i and r['split']=='test' and r['task']=='hop2'
        assert gold[i]==r['answer_id']
        order=[e['text'].split()[0] for e in r['evidence']]
        first=order.index(r['start'])<order.index(r['middle'])
        loc=tok.decode([int(local[i])],skip_special_tokens=False)
        res=item['response']
        fingerprints[str(res.get('system_fingerprint'))]+=1
        rows.append(dict(id=i,group=r['group'],start=r['start'],middle=r['middle'],gold=r['answer'],
                         forward=first,local=loc,api=ans,local_hit=loc==r['answer'],api_hit=ans==r['answer'],
                         same=ans==loc,prompt_tokens=res['usage']['prompt_tokens'],
                         finish=res['choices'][0]['finish_reason'],request_sha256=sha))
    assert len(set(r['id'] for r in rows))==len(rows)==240
    assert len({r['group'] for r in rows})==240
    summary={'all':summarize(rows),'forward':summarize([r for r in rows if r['forward']]),
             'reversed':summarize([r for r in rows if not r['forward']]),
             'finish':dict(Counter(r['finish'] for r in rows)), 'fingerprints':dict(fingerprints),
             'usage_prompt':sum(r['prompt_tokens'] for r in rows),'settings':settings}
    with (out/'paired.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save(out/'summary.json',summary)
    print('REPORT_COMPLETE',json.dumps(summary))


if __name__=='__main__':
    main()
