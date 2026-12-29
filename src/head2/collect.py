"""Small FP32 side calculation over four query rows, preserving native model output."""
import numpy as np
import torch
import torch.distributed as dist

from design import FIELDS, SOURCE_ID, SOURCES, WIDTH, RATIOS


def measure(q, kv, sink, idx, scale, out, ratio, pos, bounds):
    # The 1017 full-prefill window cache is the original prompt, followed by global slots.
    length = q.size(1)
    ids = idx[0].index_select(0, pos).long()
    valid = ids.ge(0)
    values = kv[0].index_select(0, ids.clamp_min(0).flatten()).view(*ids.shape, -1).float()
    scores = torch.bmm(q[0].index_select(0, pos).float(), values.transpose(1,2)) * scale
    scores.masked_fill_(~valid[:,None,:], -torch.inf)
    # Normalize the small side calculation in FP64. Keep it separate from native BF16 AV.
    probs = torch.cat([scores, sink.float()[None,:,None].expand(len(pos),-1,1)], -1).softmax(
        -1,dtype=torch.float64)
    weights = probs[...,:-1]
    glob = ids >= length
    start = torch.where(glob, (ids-length)*ratio, ids)[:,:,None]
    stop = start + torch.where(glob, ratio, 1)[:,:,None]
    lo, hi = bounds.unbind(-1)
    real = valid[:,:,None] & (hi > lo)
    fact = real & (start < hi) & (stop > lo)
    value = real & (start <= hi-1) & (stop > hi-1)
    # Direct reductions for the partition, no GEMM precision settings or TF32 rounding.
    win_mass = weights.masked_fill(~(valid & ~glob)[:,None,:],0).sum(-1)
    global_mass = weights.masked_fill(~glob[:,None,:],0).sum(-1)
    masks = torch.cat([fact,value],-1)
    mass = torch.bmm(weights,masks.double())
    av = out[0].index_select(0,pos).float()
    err = (torch.bmm(weights.float(),values)-av).norm(dim=-1)
    rms = (weights*values.square().sum(-1)[:,None,:]).sum(-1).sqrt()
    scalar = torch.stack([win_mass,global_mass,probs[...,-1],av.norm(dim=-1),
                          err/rms.clamp_min(1e-6)],-1)
    return torch.cat([scalar,mass],-1).float(), ids


def erase(out, rank, sites, positions):
    changed = 0
    local = out.size(2)
    for head, query in sites:
        if head//local == rank:
            out[0, positions[query], head%local].zero_()
            changed += 1
    return changed


def score(logits, gold, label_ids):
    z = logits[0].float()
    top, ids = z.topk(2)
    rival = torch.where(ids[0]==gold, top[1], top[0])
    stats = torch.stack([z.argmax().float(), z[gold]-z.logsumexp(0), z[gold]-rival])
    return torch.cat([stats,z.index_select(0,label_ids)])


class Recorder:
    def __init__(self, model_module, backbone, cfg, rank):
        self.module = model_module
        self.backbone = backbone
        self.rank = rank
        self.label_ids = torch.tensor(cfg['label_ids'],device='cuda',dtype=torch.long)
        self.original = model_module.sparse_attn
        self.module.sparse_attn = self.observe

    def close(self):
        self.module.sparse_attn = self.original

    def observe(self,q,kv,sink,idx,scale):
        layer = self.layer
        self.layer += 1
        if self.backbone.layers[layer].attn.attn_sink is not sink or q.size(2)!=16:
            raise RuntimeError('Unexpected attention layer or TP layout')
        out = self.original(q,kv,sink,idx,scale)
        if self.mask:
            self.changed += erase(out, self.rank, self.mask.get(layer+1,()),self.positions)
            return out
        measured, ids = measure(q,kv,sink,idx,scale,out,RATIOS[layer],self.pos,self.bounds)
        self.records.append(measured)
        if RATIOS[layer]:
            # Save the actual global slot IDs, not the concatenated indices or token offsets.
            assert ids.shape[-1] == 128+512
            slots = (ids[:,128:]-q.size(1)).int()
            if layer+1 in SOURCES:
                self.indices.append(slots)
            else:
                self.mismatches.append((slots!=self.indices[SOURCE_ID[layer]]).any())
        return out

    @torch.inference_mode()
    def forward(self,tokens,row,sites):
        self.layer, self.changed = 0,0
        self.mask, self.records, self.indices, self.mismatches = {},[],[],[]
        self.positions = row['pos']
        for layer,head,query in sites:
            self.mask.setdefault(layer,[]).append((head,query))
        if not sites:
            padded = row['spans']+[[0,0]]*(WIDTH-len(row['spans']))
            self.pos = torch.tensor(self.positions,device='cuda',dtype=torch.long)
            self.bounds = torch.tensor(padded,device='cuda',dtype=torch.long)
        x = torch.tensor(tokens[row['id']].copy(),device='cuda',dtype=torch.long)[None]
        pred,logits,_ = self.backbone(x,0)
        assert self.layer==40 and torch.equal(pred,logits.argmax(-1))
        scores = score(logits,row['answer_id'],self.label_ids).cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Invalid logits, row {row['id']}")
        result = {'scores':scores}
        if sites:
            assert self.changed==sum(h//16==self.rank for _,h,_ in sites)
            return result
        if torch.stack(self.mismatches).any().item():
            raise RuntimeError('Shared top-k changed within an index group')
        # A fixed-size gather on every rank. Do not retain any prompt-sized tensors.
        local = torch.stack(self.records)
        gathered = [torch.empty_like(local) for _ in range(4)]
        dist.all_gather(gathered,local)
        slots = torch.stack(self.indices)
        routes = [torch.empty_like(slots) for _ in range(4)]
        dist.all_gather(routes, slots)
        if self.rank==0:
            if not all(torch.equal(slots,s) for s in routes):
                raise RuntimeError('Inconsistent TP routing')
            result.update(metrics=torch.cat(gathered,dim=2).cpu().numpy(),
                          slots=slots.cpu().numpy().astype(np.int16))
        return result


def check_metrics(x, ids, cfg):
    def fail(mask, reason):
        i,l,p,h = np.unravel_index(mask.argmax(),mask.shape)
        vals = dict(zip(FIELDS[:5],x[i,l,p,h,:5].tolist()))
        raise ValueError(f'{reason}, id={ids[i]} layer={l+1} query={p} head={h} {vals}')

    bad = ~np.isfinite(x).all(-1)
    if bad.any():
        fail(bad, 'Nonfinite metrics')
    bad = np.abs(x[...,:3].sum(-1,dtype=np.float64)-1)>1e-4
    if bad.any():
        fail(bad, 'Window + global + sink failed')
    bad = x[...,4]>cfg['max_av_error']
    if bad.any():
        fail(bad, 'Native AV differs from reconstructed AV')


def validate(d, group, sites, cfg):
    n = len(group)
    assert d['ids'].tolist()==[r['id'] for r in group]
    assert d['sites'].tolist()==sites
    scores = d['scores']
    assert scores.shape==(n,3+len(cfg['labels'])) and np.isfinite(scores).all()
    assert np.all((scores[:,0]>=0) & (scores[:,0]<cfg['vocab']))
    assert (scores[:,1] <= 1e-4).all()
    if sites:
        return
    x,slots = d['metrics'],d['slots']
    assert x.shape==(n,40,4,64,len(FIELDS)) and slots.shape==(n,8,4,512)
    check_metrics(x,d['ids'],cfg)
    assert x.min()>=0
    assert not x[:,:2,...,1].any() and not x[:,:2,...,5:].any()
    assert (x[...,5+WIDTH:] <= x[...,5:5+WIDTH]+1e-5).all()
    assert (x[...,5:5+WIDTH].sum(-1) <= x[...,1]+1e-4).all()
    assert slots.min()>=0 and (np.diff(slots.astype(np.int32),axis=-1)>0).all()
    for j,s in enumerate(SOURCES):
        assert np.all(slots[:,j,:,-1] < ((np.array([r['pos'] for r in group])+1)//RATIOS[s-1]))
