"""CPU smoke tests. All outputs go to a temporary directory, never the experiment."""
from contextlib import redirect_stdout
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import os
import json

import torch
import numpy as np
from tokenizers import Tokenizer
from trace_think import FIELDS, Observer, answer, profile, replace_last
from runner import generate, run
from summary_think import report,read_result


def attention(q,kv,sink,idx,scale):
    v=kv[0,idx[0,-1].long()].float()
    w=(q[0,-1].float()@v.T)*scale
    p=torch.cat([w,sink[:,None]],dim=1).softmax(1)
    # Only the last row is observed in this no-GPU test.
    return (p[:,:-1]@v)[None,None]


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn=SimpleNamespace(attn_sink=torch.zeros(64))
    def hc_pre(self,x,w): return x
    def forward(self,x): return x,x


class Toy:
    def __init__(self,mod,sequence):
        self.mod,self.sequence,self.step=mod,sequence,0
        self.layers=[Block() for _ in range(40)]
        self.norm=torch.nn.Identity()
        self.head=lambda x:x[:,-1]

    def __call__(self,tokens,start):
        n=tokens.size(1)+start
        off=n if start==0 else 128
        target=self.sequence[self.step]
        self.step+=1
        hidden=torch.zeros(1,1,12)
        hidden[0,0,target]=1.
        q=torch.rand(1,1,64,3).expand(1,tokens.size(1),64,3)
        local=torch.arange(n-128,n)
        if start: local=local.remainder(128)
        for i,block in enumerate(self.layers,1):
            ratio=2 if i<=20 else 1
            m=0 if i<3 else n//ratio
            shift=(i-21)//4 if i>20 else 0
            idx=local if not m else torch.cat([local,off+torch.arange(m-512-shift,m-shift)])
            kv=torch.rand(1,off+m,3)
            original=idx.clone()
            self.mod.sparse_attn(q,kv,block.attn.attn_sink,idx.int()[None,None],.5)
            assert torch.equal(original,idx)
            block(hidden)
        return torch.tensor([target]),self.head(hidden),None


class Letters:
    @staticmethod
    def decode(ids,**kwargs): return ''.join('ABCD'[k] for k in ids)


def smoke():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg=json.loads((Path(os.environ['RESULT_DIR'])/'manifest.json').read_text())['cfg']
    tok=Tokenizer.from_file(str(Path(os.environ['CKPT'])/'tokenizer.json'))
    assert answer(tok,[cfg['letters'][0],cfg['close'],cfg['letters'][2],cfg['eos']],cfg)['choice']=='C'
    assert not answer(tok,[cfg['letters'][0],cfg['eos']],cfg)['choice']
    assert not answer(tok,[cfg['close'],cfg['letters'][0]],cfg)['choice']
    assert not answer(tok,[cfg['close'],cfg['close'],cfg['letters'][0],cfg['eos']],cfg)['choice']
    # Ensure the intervention doesn't change any prefill query except the last.
    a=torch.arange(1920,dtype=torch.int32).reshape(1,3,640)
    b=replace_last(a,torch.ones(512,dtype=torch.int32),True,25)
    assert torch.equal(a[:,:2],b[:,:2]) and torch.equal(a[:,-1,:128],b[:,-1,:128])
    assert b[:,-1,128:].eq(1).all() and torch.equal(replace_last(a,None,False,25),a)
    # Ring wrap: slot 0 at absolute position 1280. Only this slot has nonzero values.
    n=1281
    labels=torch.zeros(n,dtype=torch.long)
    labels[-1]=2
    q=torch.zeros(1,1,1,1)
    kv=torch.zeros(1,128+n,1)
    idx=torch.cat([torch.arange(128),128+torch.arange(512)]).int()[None,None]
    stats,err=profile(q,kv,torch.zeros(1),idx,1.,q,n,21,labels)
    assert err.item()==0 and abs(stats[0,5].item()-1/641)<1e-6
    cfg=dict(begin=11,close=9,eos=10,budget=8,stride=2,modes=['clean','reuse_think'])
    r=dict(row=0,uid='toy',gold='B',n=1200,difficulty='toy',subdomain='toy')
    regions=np.zeros(1200,dtype=np.uint8)
    regions[-100:]=1
    regions[-2:]=3
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/'results').mkdir()
        (root/'prompts').mkdir()
        np.savez(root/'prompts/0.npz',labels=regions)
        (root/'manifest.json').write_text(json.dumps(dict(cfg=cfg,rows=[r])))
        for mode in cfg['modes']:
            module=SimpleNamespace(sparse_attn=attention)
            net=Toy(module,[4,5,6,9,1 if mode=='clean' else 2,10])
            obs=Observer(net,module,torch.arange(4))
            result=generate(obs,np.ones(1200,dtype=np.int64),regions,mode,cfg,Letters(),
                            lambda *args:False,device='cpu')
            obs.close()
            assert result['phase'].tolist()==['prompt','thinking','thinking','boundary','answer']
            assert result['thought_tokens']==3
            dst=root/'results'/f'0_{mode}.npz'
            np.savez_compressed(dst,**result,mode=mode,uid=r['uid'],gold=r['gold'],fields=FIELDS,prompt=r['n'])
            read_result(dst,r,mode,cfg)
        with redirect_stdout(io.StringIO()):
            report(root, final=False)
            report(root)
        assert json.loads((root/'metrics.json').read_text())['paired']['lost']==1
        assert (root/'overview.png').stat().st_size>1000 and (root/'heads.png').stat().st_size>1000
        assert (root/'routes.png').stat().st_size>1000
        import csv
        with (root/'routes.csv').open() as f:
            rows=[x for x in csv.DictReader(f) if x['prev_layer']]
        assert rows and all(float(x['replaced'])==(1/512 if x['mode']=='clean' or
                           x['phase'] in ('boundary','answer') else 0) for x in rows)
        # A restart must validate both checkpoints and never load weights.
        flag=torch.zeros(1,dtype=torch.int32)
        with patch.object(torch,'zeros',return_value=flag), patch.object(torch.distributed,'broadcast'), \
             patch('extract.load_backbone',side_effect=AssertionError('Unexpected load on resume')):
            run(0,root)
        assert json.loads((root/'status.json').read_text())==dict(state='complete',done=2,total=2)
    print('THINK_CPU_TEST_OK')


if __name__=='__main__':
    def copy_one(peers,x): peers[0].copy_(x)
    with patch.object(torch.distributed,'get_world_size',return_value=1), \
         patch.object(torch.distributed,'get_rank',return_value=0), \
         patch.object(torch.distributed,'all_gather',side_effect=copy_one), \
         patch.object(torch.distributed,'all_reduce'):
        smoke()
