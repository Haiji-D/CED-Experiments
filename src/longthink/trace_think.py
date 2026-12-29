"""Measurements at matched events in a native 1017 prefill or decode step."""
import re
import numpy as np
import torch
import torch.distributed as dist

SOURCES=(21,25,29,33,37)
FIELDS=('local','global','sink','document','question','reasoning','template','answer','global_doc','global_reason')
PHASES=('prompt','thinking','boundary','answer')


def answer(tokenizer,ids,cfg):
    """Only parse text between a unique closing token and EOS. No thought-based fallback."""
    close,eos=cfg['close'],cfg['eos']
    ended=bool(ids) and ids[-1]==eos
    out={'tokens':len(ids),'thought_tokens':ids.index(close) if close in ids else len(ids)-int(ended),
         'closed':close in ids,'ended':ended,'choice':'','format':'','strict':False}
    if not ended:
        out['format']='truncated_answer' if close in ids else 'truncated_think'
    elif ids.count(close)!=1 or cfg['begin'] in ids:
        out['format']='invalid_boundary'
    else:
        s=tokenizer.decode(ids[ids.index(close)+1:-1],skip_special_tokens=False).strip()
        out['strict']=s in list('ABCD')
        match=re.fullmatch(r'(?i)(?:(?:the\s+)?(?:final\s+)?answer\s*(?:is|:)?\s*)?(?:\*\*)?\(?([A-D])\)?(?:\*\*)?[.。]?',s)
        if match:
            out['choice']=match[1].upper()
            out['format']='valid'
        else:
            out['format']='invalid_answer'
    return out


def phase_at(step,closed_at,stride):
    # step counts tokens already generated. The last prompt token predicts thought #1.
    if step==0: return 'prompt'
    if closed_at is None:
        if step in (1,16,32,64) or step%stride==0: return 'thinking'
    elif step==closed_at: return 'boundary'
    elif step-closed_at in (1,2,4,8,16,32) or (step-closed_at)%stride==0: return 'answer'
    return None


def replace_last(idx,base,active,layer):
    # All decoder layers use the same absolute KV addressing for this forward.
    if not active or layer<25: return idx
    changed=idx.clone()
    changed[0,-1,128:]=base
    return changed


def profile(q,kv,sink,idx,scale,out,n,layer,labels):
    """One row per head. Map ring-buffer addresses and two-token slots to source spans."""
    ids=idx[0,-1].long()
    valid=ids>=0
    prefill=q.size(1)>1
    offset=n if prefill else 128
    ratio=2 if layer<=20 else 1
    assert kv.size(1)==offset+(n//ratio if layer>=3 else 0)
    global_mask=valid & (ids>=offset)
    local=valid & ~global_mask
    # Ring slot j contains the most recent absolute position congruent to j modulo 128.
    local_pos=ids if prefill else n-1-(n-1-ids).remainder(128)
    start=torch.where(global_mask,(ids-offset)*ratio,local_pos)
    end=start+global_mask.long()*(ratio-1)
    # No zero padding is expected for a >1K input at the last query.
    bad=(~valid).any() | (end>=n).any() | (start<0).any() | (local.sum()!=128)
    pos1=labels.index_select(0,start.clamp(0,n-1))
    pos2=labels.index_select(0,end.clamp(0,n-1))
    keys=kv[0].index_select(0,ids.clamp_min(0)).float()
    score=q[0,-1].float()@keys.T*scale
    score.masked_fill_(~valid[None,:],-torch.inf)
    p=torch.cat([score,sink.float()[:,None]],1).softmax(1)
    w=p[:,:-1]
    # Divide mass equally for a slot straddling two regions. No claim about
    # which of the two tokens dominated the model's learned compression gate.
    categories=torch.arange(5,device=ids.device)
    membership=((pos1[:,None]==categories).float()+(pos2[:,None]==categories).float())*.5
    masks=torch.cat([local[:,None].float(),global_mask[:,None].float(),
                     membership,membership[:,[0,2]]*global_mask[:,None]],dim=1)
    r=w@masks
    stats=torch.cat([r[:,:2],p[:,-1:],r[:,2:]],dim=1)
    rms=(w@keys.square().sum(1)).sqrt().clamp_min(1e-6)
    err=((w@keys-out[0,-1].float()).norm(dim=-1)/rms).max().masked_fill(bad,torch.inf)
    return stats,err


class Observer:
    def __init__(self,net,module,letters):
        self.net,self.module=net,module
        self.letters=letters
        self.orig=module.sparse_attn
        module.sparse_attn=self.attend
        self.handles=[layer.register_forward_hook(self.capture) for layer in list(net.layers)[:-1]]

    def close(self):
        self.module.sparse_attn=self.orig
        for h in self.handles: h.remove()

    def capture(self,layer,inputs,output):
        if self.record:
            residual,pre=output
            self.states.append(layer.hc_pre(residual[:,-1:],pre[:,-1:]))

    def attend(self,q,kv,sink,idx,scale):
        self.layer+=1
        layer=self.layer
        if layer==21:
            self.base=idx[0,-1,128:].clone()
        chosen=replace_last(idx,self.base,self.active,layer)
        out=self.orig(q,kv,sink,chosen,scale)
        if self.record:
            assert self.net.layers[layer-1].attn.attn_sink is sink
            stats,err=profile(q,kv,sink,chosen,scale,out,self.n,layer,self.labels)
            self.profiles.append(stats)
            self.errors.append(err)
            if layer in SOURCES:
                self.routes.append(chosen[0,-1,128:].clone()-(self.n if q.size(1)>1 else 128))
        return out

    @torch.inference_mode()
    def forward(self,tokens,start,record,active,labels):
        self.record,self.active,self.labels=record,active,labels
        self.n=start+tokens.size(1)
        self.layer,self.base=0,None
        self.profiles,self.states,self.routes,self.errors=[],[],[],[]
        pred,logits,_=self.net(tokens,start)
        assert self.layer==40
        if not record: return pred,None
        local=torch.stack(self.profiles).contiguous()
        err=torch.stack(self.errors).max()
        peers=[torch.empty_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(peers,local)
        dist.all_reduce(err,op=dist.ReduceOp.MAX)
        peak=float(err.item())
        if not 0<=peak<.05:
            raise RuntimeError(f'Attention reconstruction failed at {self.n}, error {peak}')
        states=torch.cat(self.states,dim=0)
        earlier=self.net.head(self.net.norm(states))
        full=torch.cat([earlier,logits],0).float()
        if not torch.isfinite(full).all().item(): raise FloatingPointError('Invalid layer logits')
        if dist.get_rank()!=0: return pred,None
        mass=torch.cat(peers,dim=1).cpu().numpy()
        option_logits=full.index_select(1,self.letters).cpu().numpy()
        agreement=full.argmax(-1).eq(pred.reshape(())).cpu().numpy()
        routes=torch.stack(self.routes).long().cpu().numpy()
        assert routes.shape==(5,512) and routes.min()>=0 and routes.max()<self.n
        assert np.all(np.diff(routes,axis=1)>0)
        if active: assert (routes==routes[0]).all()
        overlap=np.isin(routes,routes[0]).mean(axis=1)
        return pred,dict(mass=mass,options=option_logits,agreement=agreement,overlap=overlap,
                         av_error=peak,route_ids=routes.astype(np.int32))
