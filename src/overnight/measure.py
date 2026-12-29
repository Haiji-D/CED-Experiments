"""TP4 teacher-forced evaluation. Intervene only on decoder queries predicting the matched tail."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

from dataset import sha256
from records import write_json

ROOT=Path(os.environ['RESULT_DIR'])
SOURCES=(21,25,29,33,37)


def masks(clean,n,rng):
    # clean: [5 selection rounds, tail, 512]. Global slot j is stored as n+j.
    size=clean.size(1)
    t=torch.arange(n-size,n,device=clean.device)[None,:,None]
    loc=clean-n
    if not ((loc>=0)&(loc<=t)).all().item() or not (loc[:,:,1:]>loc[:,:,:-1]).all().item():
        raise RuntimeError('Unexpected global slot order, duplicate, or future token')
    near=(t-loc)<128
    kept=near.sum(-1,keepdim=True)
    # Identical random choices across TP ranks. Sample uniformly without replacement.
    order=torch.from_numpy(rng.random(tuple(clean.shape)).argsort(axis=-1)).to(clean.device)
    far_removed=clean.masked_fill(~near,-1)
    control=clean.masked_fill(order>=kept,-1)
    assert torch.equal((control>=0).sum(-1),(far_removed>=0).sum(-1))
    return {'no_far':far_removed,'matched':control}


def patch(idx,mode,layer,tail,base,alternates):
    if layer<21 or mode=='clean' or (mode=='reuse21' and layer<25):
        return idx
    out=idx.clone()
    row=out[0,-tail:]
    if mode=='no_global':
        row[:,128:]=-1
    elif mode=='no_local':
        row[:,:128]=-1
    elif mode=='reuse21':
        row[:,128:]=base[0]
    else:
        row[:,128:]=alternates[mode][(layer-21)//4]
    return out


def route_stats(base,n):
    # True overlap with layer 21 and fractional presence of far positions.
    x=base.long().cpu().numpy()-n
    t=np.arange(n-x.shape[1],n)[:,None]
    seen=np.zeros((len(t),n),dtype=bool)
    j=np.arange(len(t))[:,None]
    seen[j,x[0]]=True
    return np.asarray([[seen[j,y].mean(),(t-y>=128).mean()] for y in x])


class Recorder:
    def __init__(self,model,module,cfg):
        self.model,self.mod,self.cfg=model,module,cfg
        self.orig=module.sparse_attn
        self.tail=cfg['tail']
        module.sparse_attn=self.attend
        self.hook=model.norm.register_forward_hook(self.norm)
        self.checked=set()

    def close(self):
        self.mod.sparse_attn=self.orig
        self.hook.remove()

    def norm(self,module,args,result):
        self.hidden=result[0,-self.tail:].clone()

    def attend(self,q,kv,sink,idx,scale):
        self.layer+=1
        layer=self.layer
        assert self.model.layers[layer-1].attn.attn_sink is sink
        if layer<21:
            return self.orig(q,kv,sink,idx,scale)
        assert idx.shape==(1,self.n,640) and kv.size(1)==2*self.n
        if self.mode=='clean' and layer in SOURCES:
            self.collected.append(idx[0,-self.tail:,128:].clone())
        sel=patch(idx,self.mode,layer,self.tail,self.base,self.alternates)
        out=self.orig(q,kv,sink,sel,scale)
        if self.verify and layer in SOURCES:
            # Independent reference for the changed rows, including the learned sink.
            chosen=sel[0,-1].long()
            vec=kv[0].index_select(0,chosen.clamp_min(0)).float()
            z=(q[0,-1].float() @ vec.T)*scale
            z.masked_fill_(chosen[None,:]<0,-torch.inf)
            prob=torch.cat((z,sink.float()[:,None]),1).softmax(1)[:,:-1]
            rms=(prob @ vec.square().sum(1)).sqrt().clamp_min(1e-6)
            self.errors.append(((out[0,-1].float()-prob@vec).norm(dim=-1)/rms).max())
        return out

    @torch.inference_mode()
    def evaluate(self,ids,mode,seed):
        self.n=ids.numel()-1
        self.mode,self.layer,self.hidden=mode,0,None
        self.verify=(self.n,mode) not in self.checked
        self.errors=[]
        if mode=='clean':
            self.base,self.alternates,self.collected=None,{},[]
        pred,ref,_=self.model(ids[:-1].unsqueeze(0),0)
        assert self.layer==40 and self.hidden.shape[0]==self.tail
        assert torch.equal(pred,ref.argmax(-1))
        if mode=='clean':
            self.base=torch.stack(self.collected)
            self.alternates=masks(self.base,self.n,np.random.default_rng(seed))
        if self.verify:
            err=torch.stack(self.errors).max()
            dist.all_reduce(err,op=dist.ReduceOp.MAX)
            if not 0<=err.item()<.05:
                raise RuntimeError(f'Sparse attention reference mismatch {err.item()}')
            torch.testing.assert_close(self.model.head(self.hidden[-1:][None]),ref,atol=1e-4,rtol=1e-5)
            self.checked.add((self.n,mode))
            if dist.get_rank()==0:
                print('CHECK_OK',self.n,mode,'AV error',round(err.item(),6))
        loss,top=[],[]
        gold=ids[-self.tail:]
        for i in range(0,self.tail,self.cfg['block']):
            h=self.hidden[i:i+self.cfg['block']]
            z=self.model.head(h[:,None,:])
            # Score the final row with the native logits, independently validated above.
            if i+len(h)==self.tail:
                z[-1].copy_(ref[0])
            loss.append(z.logsumexp(-1)-z.gather(1,gold[i:i+len(h),None]).squeeze(1))
            top.append(z.argmax(-1))
        losses=torch.cat(loss).cpu().numpy()
        if not np.isfinite(losses).all() or losses.min() < -1e-4:
            raise FloatingPointError('Nonfinite or negative token loss')
        return losses,torch.cat(top).int().cpu().numpy()


def checkpoint(path,cfg,gold):
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f['gold'],gold)
        assert f['modes'].tolist()==cfg['modes']
        assert f['nll'].shape==f['pred'].shape==(len(cfg['modes']),cfg['tail'])
        assert f['routes'].shape==(5,2) and np.isfinite(f['routes']).all()
        assert np.isfinite(f['nll']).all()
        return f['nll'].mean(1)


def run(rank):
    from extract import load_backbone
    info=json.loads((ROOT/'manifest.json').read_text())
    cfg,rows=info['cfg'],info['rows']
    jobs=[(r,n) for r in rows for n in r['lengths']]
    stop=ROOT/'STOP'
    flag=torch.zeros(1,dtype=torch.int,device='cuda')
    rec=None
    completed=0
    fresh=0
    try:
        if rank==0:
            signature=ROOT/'measure.sha256'
            digest=sha256(Path(__file__))
            if signature.exists() and signature.read_text()!=digest:
                raise RuntimeError('Measured code changed. Set a fresh RUN_NAME.')
            signature.write_text(digest)
        for r,n in jobs:
            file=ROOT/'scores'/f"{r['i']:04d}_{n}.npz"
            if rank==0:
                state=2 if stop.exists() else 0
                if state==0 and file.exists():
                    x=np.load(ROOT/f"text_{r['i']:04d}.npy")
                    checkpoint(file,cfg,x[-cfg['tail']:])
                    state=1
                flag.fill_(state)
            dist.broadcast(flag,0)
            state=flag.item()
            if state==2: break
            if state==1:
                completed+=1
                continue
            if rec is None:
                if rank==0: print('LOADING 1017 TP4',completed,'/',len(jobs),'groups')
                model,_=load_backbone(cfg,rank)
                import model as model_module
                rec=Recorder(model,model_module,cfg)
                dist.barrier(device_ids=[rank])
                start=time.monotonic()
            x=np.load(ROOT/f"text_{r['i']:04d}.npy")[-n-1:]
            ids=torch.tensor(x,dtype=torch.long,device='cuda')
            values=[]
            for mode in cfg['modes']:
                if rank==0: flag.fill_(int(stop.exists()))
                dist.broadcast(flag,0)
                if flag.item(): break
                values.append(rec.evaluate(ids,mode,cfg['seed']+r['i']*65536+n))
            if len(values)!=len(cfg['modes']): break
            completed+=1
            fresh+=1
            if rank==0:
                tmp=file.with_suffix('.pending')
                with tmp.open('wb') as f:
                    np.savez(f,nll=np.stack([a for a,b in values]),pred=np.stack([b for a,b in values]),
                             gold=x[-cfg['tail']:],modes=cfg['modes'],routes=route_stats(rec.base,n))
                scores=checkpoint(tmp,cfg,x[-cfg['tail']:])
                tmp.replace(file)
                if fresh==1: print('SMOKE_PASSED',file.name)
                avg=(time.monotonic()-start)/fresh
                eta=round((len(jobs)-completed)*avg/3600,2)
                print(time.strftime('%F %T'),f'{completed}/{len(jobs)}',file.stem,'NLL',scores.round(4),
                      'ETA_h',eta,'peak_GiB',round(torch.cuda.max_memory_reserved()/2**30,2))
                write_json(ROOT/'status.json',dict(groups=completed,total=len(jobs),last=file.name,
                           state='running',eta_hours=eta))
                if fresh%int(os.environ['REPORT_EVERY'])==0:
                    from analyze import report
                    report(ROOT,final=False)
            dist.barrier(device_ids=[rank])
        if rank==0:
            status='complete' if completed==len(jobs) else 'stopped'
            write_json(ROOT/'status.json',dict(groups=completed,total=len(jobs),state=status))
            print(status,completed)
    finally:
        if rec: rec.close()


def test():
    n,tail=2048,12
    idx=torch.zeros(1,n,640,dtype=torch.int32)
    end=torch.arange(n-tail,n,dtype=torch.int32)[:,None]
    idx[0,-tail:,:128]=end-torch.arange(127,-1,-1,dtype=torch.int32)
    base=torch.stack([n+end-torch.arange(511,-1,-1,dtype=torch.int32)-i for i in range(5)])
    idx[0,-tail:,128:]=base[1]
    initial=idx.clone()
    alt=masks(base,n,np.random.default_rng(1))
    assert (alt['no_far'][0]>=0).sum()==128*tail
    assert (alt['no_far'][-1]>=0).sum()==124*tail
    for mode in ['clean','reuse21','no_far','matched','no_global','no_local']:
        y=patch(idx,mode,25,tail,base,alt)
        assert torch.equal(y[:,:-tail],initial[:,:-tail])
        assert torch.equal(patch(idx,mode,20,tail,base,alt),initial)
        if mode=='reuse21':
            assert torch.equal(y[0,-tail:,128:],base[0])
            assert torch.equal(patch(idx,mode,21,tail,base,alt),initial)
        if mode=='no_local': assert y[0,-tail:,:128].eq(-1).all()
        if mode=='no_global': assert y[0,-tail:,128:].eq(-1).all()
        assert torch.equal(idx,initial)
    assert np.isclose(route_stats(base,n)[1,0],511/512)
    print('MASK_TEST_OK')


if __name__=='__main__':
    if sys.argv[1]=='test':
        test()
    else:
        rank=int(os.environ['LOCAL_RANK'])
        assert torch.cuda.device_count()==int(os.environ['WORLD_SIZE'])==4
        torch.cuda.set_device(rank)
        torch.set_num_threads(4)
        dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
        try: run(rank)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        dist.destroy_process_group()
