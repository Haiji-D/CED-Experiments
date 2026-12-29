"""Screen fixed-prefix depths from the existing native head. No truncated execution."""
from pathlib import Path
import csv
import json
import os

import numpy as np
from tokenizers import Tokenizer

from dataset import sha256, TASKS
from records import read_rows, write_json

env=os.environ
data,base,tokpath,out=[Path(env[k]) for k in ('DATA_DIR','REFERENCE','TOKENIZER','RESULT_DIR')]
tol=float(env['TOLERANCE_PP'])
draws=int(env['BOOTSTRAPS'])
seed=int(env['SEED'])
cfg=json.loads((base/'extraction.json').read_text())
manifest=json.loads((data/'manifest.json').read_text())
assert cfg['dataset']==sha256(data/'manifest.json')
assert manifest['files']['examples.jsonl']==sha256(data/'examples.jsonl')
assert manifest['config']['tokenizer']==sha256(tokpath)
tok=Tokenizer.from_file(str(tokpath))
rows=read_rows()
lens=base/'analysis/lens.npz'
with np.load(lens) as scores:
    top=scores['top1'][:,19:]
    gold=scores['answer_id']
assert top.shape==(4800,21) and gold.tolist()==[r['answer_id'] for r in rows]
meta=dict(source_sha256=sha256(lens),seed=seed,draws=draws,tol_pp=tol,validation_screen={})
clean={int(i):tok.decode([int(i)],skip_special_tokens=False).strip() for i in np.unique(top)}
with (out/'fixed_prefix.csv').open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['task','split','layer','decoder_layers','n','groups','exact_hits','trimmed_hits','same_as_h40',
                     'lost_from_h40','gained_over_h40','loss_pp','ci025_pp','ci975_pp'])
    for task in TASKS:
        for split in ('val','test'):
            ids=[r['id'] for r in rows if r['task']==task and r['split']==split]
            assert len(ids)==240
            pred=top[ids]
            hit=pred==gold[ids,None]
            trimmed=np.array([[clean[int(t)]==rows[i]['answer'] for t in top[i]] for i in ids])
            same=pred==pred[:,-1:]
            lost=hit[:,-1:] & ~hit
            gained=hit & ~hit[:,-1:]
            diff=lost.astype(float)-gained
            groups,which=np.unique([rows[i]['group'] for i in ids],return_inverse=True)
            n=len(groups)
            assert len(set(np.bincount(which)))==1
            rng=np.random.default_rng(seed)
            w=rng.multinomial(n,np.full(n,1/n),size=draws)[:,which]/len(ids)
            ci=np.quantile(100*(w@diff),[.025,.975],axis=0)
            if split=='val':
                # Descriptive threshold, no claim of generalization or actual early exit.
                start=next(j for j in range(21) if np.all(100*diff[:,j:].sum(0)<=tol*len(ids)))
                meta['validation_screen'][task]=dict(first_layer=20+start,final_hits=int(hit[:,-1].sum()))
            for j in range(21):
                writer.writerow([task,split,20+j,j,len(ids),n,hit[:,j].sum(),trimmed[:,j].sum(),
                                 same[:,j].sum(),lost[:,j].sum(),gained[:,j].sum(),
                                 100*diff[:,j].mean(),*ci[:,j]])
write_json(out/'preview.json',meta)
print('FIXED_PREFIX_COMPLETE',meta)
