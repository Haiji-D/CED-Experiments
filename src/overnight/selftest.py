"""Small no-GPU end-to-end exercise of scoring, masking, reload and paired analysis."""
from pathlib import Path
import json
from types import SimpleNamespace
import tempfile
from unittest.mock import patch
import csv
import numpy as np
import torch
import measure
from analyze import report


def sparse(q,kv,sink,idx,scale):
    # Only compute last row, which is checked against an independent implementation.
    j=idx[0,-1].long()
    v=kv[0,j[j>=0]]
    w=torch.cat([v @ q[0,-1,0]*scale,sink]).softmax(0)
    out=torch.zeros_like(q)
    out[0,-1,0]=w[:-1]@v
    return out


class Toy:
    def __init__(self,module):
        self.module=module
        self.layers=[SimpleNamespace(attn=SimpleNamespace(attn_sink=torch.zeros(1))) for i in range(40)]
        self.norm=torch.nn.Identity()
        self.head=lambda x:x[:,-1]
    def __call__(self,inputs,start):
        n=inputs.size(1)
        q=torch.rand(1,n,1,7)
        kv=torch.rand(1,2*n,7)
        idx=torch.full((1,n,640),-1,dtype=torch.int32)
        end=torch.arange(n-12,n,dtype=torch.int32)[:,None]
        idx[0,-12:,:128]=end-torch.arange(127,-1,-1,dtype=torch.int32)
        for nlayer,layer in enumerate(self.layers,1):
            if nlayer in measure.SOURCES:
                idx[0,-12:,128:]=n+end-torch.arange(511,-1,-1,dtype=torch.int32)-(nlayer-21)
            self.module.sparse_attn(q,kv,layer.attn.attn_sink,idx,1.)
        x=self.norm(torch.nn.functional.one_hot(inputs,7).float()*3.)
        z=self.head(x)
        return z.argmax(1),z,None


def main():
    torch.set_num_threads(1)
    cfg=dict(modes='clean reuse21 no_far matched no_global no_local'.split(),lengths=[2048,4096],
             tail=12,block=5,seed=7)
    mod=SimpleNamespace(sparse_attn=sparse)
    rec=measure.Recorder(Toy(mod),mod,cfg)
    ids=torch.arange(2049)%7
    values=[rec.evaluate(ids,m,7) for m in cfg['modes']]
    assert np.array_equal(values[0][1],ids[-13:-1].numpy())
    expected=np.log(np.exp(3)+6)
    np.testing.assert_allclose(values[0][0], expected,rtol=1e-5)
    rec.close()
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/'scores').mkdir()
        rows=[dict(i=i,doc=i,source='pg19',lengths=cfg['lengths']) for i in range(3)]
        (root/'manifest.json').write_text(json.dumps(dict(rows=rows,cfg=cfg)))
        for i in range(3):
            for n in cfg['lengths']:
                path=root/'scores'/f'{i:04d}_{n}.npz'
                losses=np.stack([v[0] for v in values]).astype(float)
                losses[1]+=n/2048+i
                np.savez(path,nll=losses,pred=np.stack([v[1] for v in values]),gold=ids[-12:].numpy(),
                         modes=cfg['modes'],routes=measure.route_stats(rec.base,2048))
                measure.checkpoint(path,cfg,ids[-12:].numpy())
        report(root,False)
        report(root)
        rows=list(csv.DictReader((root/'summary.csv').open()))
        a=[float(r['delta_nll']) for r in rows if r['contrast']=='reuse21-clean']
        np.testing.assert_allclose(a,[2,3,1])
        assert (root/'results.png').stat().st_size>1000
    print('CPU_PIPELINE_OK')


if __name__=='__main__':
    with patch.object(measure.dist,'all_reduce'),patch.object(measure.dist,'get_rank',return_value=0):
        main()
