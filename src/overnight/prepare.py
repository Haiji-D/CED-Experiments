"""Create deterministic, matched natural text windows. No test labels or model calls."""
import gzip
import json
import os
from pathlib import Path
import re
import numpy as np
from tokenizers import Tokenizer
from dataset import sha256
from records import write_json

env=os.environ
root=Path(env['RESULT_DIR'])
data=Path(env['TEXT_DIR'])
ckpt=Path(env['CKPT'])
inf=Path(env['MODEL'])/'inference'
lengths=sorted(set(map(int,env['LENGTHS'].split())))
size=max(lengths)
tail=int(env['TARGETS'])
modes=env['CONDITIONS'].split()
assert modes[0]=='clean' and len(set(modes))==len(modes)
assert set(modes)<=set('clean reuse21 no_far matched no_global no_local'.split())
assert min(lengths)>=2048 and 1<=tail<=min(lengths)-1024 and size<=16384
assert int(env['TP'])==4 and int(env['BLOCK'])>0
config=json.loads((inf/'config.json').read_text())
assert (config['window_size'],config['index_topk'],config['n_heads'],config['n_layers'])==(128,512,64,40)
assert config['kv_source_layers']==[2,8,14,20] and config['index_source_layers']==[2,8,14,20,24,28,32,36]
assert config['compress_ratios'][20:40]==[1]*20
paths=[data/'pg19.jsonl.gz',data/'wiki103.jsonl.gz',ckpt/'tokenizer.json',inf/'config.json',inf/'model.py',inf/'kernel.py',inf/'engram.py',Path('src/layer1/extract.py'),Path(__file__)]
cfg=dict(length=size,lengths=lengths,tail=tail,modes=modes,seed=int(env['SEED']),
         segments=int(env['SEGMENTS']),wiki=int(env['WIKI_ARTICLES']),vocab=config['vocab_size'],
         block=int(env['BLOCK']),sources={p.name:sha256(p) for p in paths},
         shards=[[p.name,p.stat().st_size] for p in [ckpt/f'model{i}-mp4.safetensors' for i in range(4)]])
manifest=root/'manifest.json'
root.mkdir(parents=True,exist_ok=True)
(root/'scores').mkdir(exist_ok=True)

def texts(name):
    with gzip.open(data/(name+'.jsonl.gz'),'rt') as f:
        for line in f:
            yield json.loads(line)['text']

def wiki():
    lines=[]
    for text in texts('wiki103'):
        if re.fullmatch(r' = [^=].* = \n',text) and ''.join(lines).strip():
            yield ''.join(lines)
            lines=[]
        lines.append(text)
    if lines: yield ''.join(lines)

def build():
    rng=np.random.default_rng(cfg['seed'])
    tokenizer=Tokenizer.from_file(str(ckpt/'tokenizer.json'))
    def encode(text):
        return np.array(tokenizer.encode(text,add_special_tokens=False).ids,dtype=np.int32)
    rows=[]
    def append(name,doc,part,ids,offset,lens):
        i=len(rows)
        np.save(root/f'text_{i:04d}.npy',ids)
        rows.append(dict(i=i,source=name,doc=doc,part=part,offset=offset,lengths=lens))
    for doc,text in enumerate(texts('pg19')):
        x=encode(text)
        n=min(cfg['segments'],len(x)//(size+1))
        # One randomly located non-overlapping segment per stratum.
        for j in range(n):
            lo=j*len(x)//n
            hi=(j+1)*len(x)//n
            start=int(rng.integers(lo,hi-size))
            append('pg19',doc,j,x[start:start+size+1],start,lengths)
    articles=[]
    for doc,text in enumerate(wiki()):
        x=encode(text)
        if len(x)>min(lengths): articles.append((doc,x))
    rng.shuffle(articles)
    for doc,x in articles[:cfg['wiki']]:
        n=min(lengths)
        start=int(rng.integers(len(x)-n))
        append('wiki103',doc,0,x[start:start+n+1],start,[n])
    rng.shuffle(rows)
    rows.sort(key=lambda r:r['part'])
    assert rows and any(r['source']=='pg19' for r in rows)
    # Start with one matched book across all lengths and conditions.
    first=next(i for i,r in enumerate(rows) if r['source']=='pg19')
    rows.insert(0,rows.pop(first))
    for r in rows:
        r['digest']=sha256(root/f"text_{r['i']:04d}.npy")
    write_json(manifest,dict(cfg=cfg,rows=rows))

if not manifest.exists(): build()
m=json.loads(manifest.read_text())
if cfg!=m['cfg']: raise RuntimeError('Settings or inputs changed. Choose a new RUN_NAME.')
for r in m['rows']:
    path=root/f"text_{r['i']:04d}.npy"
    assert r['digest']==sha256(path)
    x=np.load(path,allow_pickle=False)
    assert x.shape==(max(r['lengths'])+1,) and x.min()>=0 and x.max()<cfg['vocab']
    for n in r['lengths']:
        assert np.array_equal(x[-n-1:][-tail:],x[-tail:])
print('PREPARED',len(m['rows']),'passages',sum(len(r['lengths']) for r in m['rows'])*len(modes),'forwards')
