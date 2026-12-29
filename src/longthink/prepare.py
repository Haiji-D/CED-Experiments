"""Offline LongBench v2 preflight. No truncation and no gold answers in the input."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from dataset import sha256
from records import write_json
from encoding import encode_messages, eos_token, thinking_start_token, thinking_end_token


def user_text(row):
    opts='\n'.join(k+'. '+row['choice_'+k] for k in 'ABCD')
    return row['context']+'\n\n'+row['question']+'\n'+opts+'\nGive only the letter of the correct choice.'


def prepare():
    e=os.environ
    root=Path(e['RESULT_DIR'])
    src=Path(e['DOMAIN_ROOT'])
    ckpt=Path(e['CKPT'])
    model=Path(e['MODEL'])
    raw=src/'raw/longbench2.json'
    lengths=src/'longbench2.csv'
    tokpath=ckpt/'tokenizer.json'
    assert e['TP']=='4'
    tok=Tokenizer.from_file(str(tokpath))
    def single(s):
        ids=tok.encode(s,add_special_tokens=False).ids
        assert len(ids)==1, s
        return ids[0]
    files=[raw,lengths,tokpath,model/'encoding/encoding.py',model/'inference/model.py',
           model/'inference/config.json',model/'inference/kernel.py',Path(__file__),Path('src/layer1/extract.py')]
    limit=int(e['MAX_PROMPT'])
    budget=int(e['MAX_NEW'])
    effort=int(e['EFFORT'])
    # Lengths are measured with the exact same template at effort 75.
    assert effort==75 and 1024<limit<=16384 and 0<budget<=32768
    modes=e['MODES'].split()
    assert modes in (['clean'],['clean','reuse_think'])
    cfg=dict(task=e['TASK'],limit=limit,budget=budget,effort=effort,length=limit+budget,
             stride=int(e['STRIDE']),modes=modes,letters=[single(k) for k in 'ABCD'],
             begin=single(thinking_start_token),close=single(thinking_end_token),eos=single(eos_token),
             sources={path.name:sha256(path) for path in files},
             shards=[[p.name,p.stat().st_size] for p in [ckpt/f'model{i}-mp4.safetensors' for i in range(4)]])
    assert cfg['stride']>0
    inf=json.loads((model/'inference/config.json').read_text())
    assert inf['index_source_layers']==[2,8,14,20,24,28,32,36] and inf['kv_source_layers']==[2,8,14,20]
    assert inf['window_size']==128 and inf['index_topk']==512 and inf['n_heads']==64
    assert inf['compress_ratios'][:40]==[0]*2+[2]*18+[1]*20
    root.mkdir(exist_ok=True,parents=True)
    for sub in ['prompts','results']: (root/sub).mkdir(exist_ok=True)
    manifest=root/'manifest.json'
    if manifest.exists():
        info=json.loads(manifest.read_text())
        if info['cfg']!=cfg: raise RuntimeError('Inputs/settings changed. Set a fresh RUN_NAME.')
        rows=info['rows']
    else:
        with lengths.open() as f:
            selected={int(r['row']):int(r['tokens']) for r in csv.DictReader(f)
                      if r['group']==cfg['task'] and int(r['tokens'])<=limit}
        assert selected, 'No eligible full prompts'
        doc=json.loads(raw.read_bytes())
        assert len(doc)==503
        rows=[]
        for idx,n in sorted(selected.items(), key=lambda z:z[1]):
            row=doc[idx]
            assert row['domain']==cfg['task'] and row['answer'] in list('ABCD')
            message=user_text(row)
            prompt=encode_messages([dict(role='user',content=message)],thinking_mode='thinking',reasoning_effort=effort)
            pos=prompt.index(message)
            end=pos+len(row['context'])
            enc=tok.encode(prompt,add_special_tokens=False)
            ids=np.array(enc.ids,dtype=np.int32)
            assert len(ids)==n<=limit and ids[-1]==cfg['begin']
            # 0 = context, 1 = question/options/instruction, 2 = generation, 3 = template.
            # A boundary token is assigned according to the first character it represents.
            labels=np.array([0 if pos<=lo<end else 1 if end<=lo<pos+len(message) else 3
                             for lo,hi in enc.offsets],dtype=np.uint8)
            assert labels[0]==labels[-1]==3 and (labels==0).sum()>1024 and (labels==1).any()
            path=root/'prompts'/f'{idx}.npz'
            with path.open('wb') as out: np.savez(out,ids=ids,labels=labels)
            rows.append(dict(row=idx,uid=row['_id'],gold=row['answer'],n=n,difficulty=row['difficulty'],
                             subdomain=row['sub_domain'],digest=sha256(path)))
        assert len({r['uid'] for r in rows})==len(rows)
        write_json(manifest,dict(cfg=cfg,rows=rows))
    for r in rows:
        path=root/'prompts'/f"{r['row']}.npz"
        assert sha256(path)==r['digest']
        with np.load(path,allow_pickle=False) as a:
            assert a['ids'].shape==a['labels'].shape==(r['n'],)
            assert a['ids'][-1]==cfg['begin']
    print('THINK_DATA_READY',len(rows),cfg['task'],min(r['n'] for r in rows),max(r['n'] for r in rows),
          'tokens, effort',effort,'max_new',budget,'modes',modes)


if __name__=='__main__':
    prepare()
