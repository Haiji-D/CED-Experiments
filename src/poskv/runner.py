"""Single-load TP4 position capture and paired KV deletion for DeepSeek 1017."""
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist

from dataset import COLORS, LETTERS, sha256
from records import extraction_config, read_rows, write_json
from audit import attention_error, check_clean, check_pairs, layer_reference

ENV = os.environ
LABELS = list(COLORS)+list(LETTERS)
# One-based layers. The pure-local layers 1 and 2 stay intact in every condition.
MODES = {'clean':('both','both'), 'enc_no_local':('global','both'),
         'enc_no_global':('local','both'), 'dec_no_global':('both','local'),
         'dec_no_local':('both','global'), 'enc_no_local_dec_no_global':('global','local')}


def positions(r,tok,ids,distances):
    ev = r['evidence']
    graph = r['task'].startswith('hop')
    enc = tok.encode(r['query'],add_special_tokens=False)
    base = len(ids)-2-len(enc.ids)
    assert ids[base:-2].tolist()==enc.ids and tok.id_to_token(int(ids[-1]))=='</think>'
    p = {}
    if graph:
        by_edge = {e['text']: e for e in ev}
        a,b,c = r['start'],r['middle'],r['end']
        ev = [by_edge[f'{a} -> {b}'],by_edge[f'{b} -> {c}']]
    for i,e in enumerate(ev):
        v = e['stop']-2
        assert tok.decode(ids[e['start']:v+1].tolist())==e['text']
        assert tok.decode([int(ids[v])]).strip()==e['text'].split()[-1]
        prefix = ('edge' if graph else 'fact')+str(i+1)
        p[prefix+'_pre'] = v-1
        p[prefix+'_value'] = v
        p[prefix+'_newline'] = v+1
        if not graph:
            p[prefix+'_next'] = v+2
            for d in distances:
                if v+d+1>=base-1:
                    continue
                for offset in (d-1,d,d+1):
                    p[f'{prefix}_plus{offset}'] = v+offset
    p['body_end'] = base-1
    if graph:
        assert tok.id_to_token(int(ids[-16]))==r['task'][-1]
        assert tok.decode([int(ids[-23])]).strip()==r['start']
        labels = {-23:'start',-16:'step',-9:'question_mark'}
    else:
        assert tok.decode(ids[-13:-11].tolist()).strip()==r['key']
        labels = {-13:'key_prefix',-12:'key_number',-11:'question_mark'}
    labels.update({base-len(ids):'query_start',-3:'instruction_end',-2:'assistant',-1:'last'})
    for j in range(base-len(ids),0):
        p[labels.get(j,'suffix'+str(j))] = len(ids)+j
    assert len(set(p.values()))==len(p)
    return p


def schedule(rows,seed):
    pools = defaultdict(dict)
    for r in rows:
        name = 'graph' if r['task'].startswith('hop') else r['task']
        pools[r['split'],name].setdefault(r['group'],[]).append(r['id'])
    rng = random.Random(seed)
    lists = {}
    for key,pool in pools.items():
        groups = list(pool.values())
        rng.shuffle(groups)
        lists[key] = groups
    # Each round: one Single, alternating 1/2 Double and six paired graphs per 40 single groups.
    def rounds(split):
        s,d,g = [lists[split,k] for k in ('single','double','graph')]
        for i in range(len(s)):
            yield [s[i]]+[v for part in (d,g) for v in part[i*len(part)//len(s):(i+1)*len(part)//len(s)]]
    train,val,test = map(lambda s:list(rounds(s)),('train','val','test'))
    order = []
    for i in range(len(test)):
        for block in [test[i],val[i],*train[3*i:3*i+3]]:
            order.extend(block)
    assert sorted(i for group in order for i in group)==list(range(len(rows)))
    return order


def setup(prepare=False):
    from tokenizers import Tokenizer
    root,data = Path(ENV['RESULT_DIR']),Path(ENV['DATA_DIR'])
    ENV.update(SMOKE_PER_TASK='1',SAVE_EVERY='1')
    cfg = extraction_config()
    del cfg['smoke_per_task'],cfg['save_every']
    config = json.loads((Path(ENV['MODEL'])/'inference/config.json').read_text())
    assert cfg['layers']==40 and config['compress_ratios'][:40]==[0]*2+[2]*18+[1]*20
    assert config['window_size']==128 and config['index_topk']==512 and cfg['length']==16384
    cfg['source']['runner.py']=sha256(Path(__file__))
    cfg['source']['audit.py']=sha256(Path(__file__).with_name('audit.py'))
    cfg['max_av_error']=float(ENV['MAX_AV_ERROR'])
    modes=ENV['INTERVENTIONS'].split()
    assert len(set(modes))==len(modes) and set(modes)<=set(MODES)-{'clean'}
    cfg.update(modes=modes,seed=int(ENV['SEED']),distances=list(map(int,ENV['DISTANCES'].split())))
    tokpath=Path(ENV['CKPT'])/'tokenizer.json'
    if prepare:
        m=json.loads((data/'manifest.json').read_text())
        for name,digest in m['files'].items():
            assert sha256(data/name)==digest
        assert m['config']['tokenizer']==sha256(tokpath)
    tok=Tokenizer.from_file(str(tokpath))
    rows=read_rows()
    tokens=np.load(data/'tokens.npy',mmap_mode='r')
    assert tokens.shape==(4800,16384) and len(rows)==4800
    cfg['labels']=LABELS
    label_ids=[tok.encode(k,add_special_tokens=False).ids for k in LABELS]
    assert all(len(x)==1 for x in label_ids)
    cfg['label_ids']=[x[0] for x in label_ids]
    cfg['positions']={}
    for i,r in enumerate(rows):
        assert r['id']==i and [r['answer_id']]==label_ids[LABELS.index(r['answer'])]
        p=positions(r,tok,tokens[i],cfg['distances'])
        assert cfg['positions'].setdefault(r['task'],list(p))==list(p)
        r['pos']=list(p.values())
    cfg['schedule']=schedule(rows,cfg['seed'])
    if prepare:
        check_pairs(rows,tokens,cfg)
        layer_reference(ENV['LAYER_REF'],cfg,rows,cfg['schedule'][0][0])
    jobs=[]
    for group in cfg['schedule']:
        r=rows[group[0]]
        for mode in ['clean']+(modes if r['split']=='test' else []):
            jobs.append((mode,group))
    cfg['forwards']=sum(len(group) for mode,group in jobs)
    cfg['state_gib']=round(sum(len(r['pos']) for r in rows)*cfg['layers']*cfg['dim']*2/2**30,2)
    manifest=root/'config.json'
    if manifest.exists():
        if cfg!=json.loads(manifest.read_text()):
            raise RuntimeError('Different extraction config. Use a new RUN_NAME.')
        if [r['pos'] for r in rows]!=json.loads((root/'positions.json').read_text()):
            raise RuntimeError('Position list does not match the input data.')
    elif prepare:
        for mode in ['clean']+modes:
            (root/mode).mkdir(parents=True,exist_ok=True)
        write_json(root/'positions.json',[r['pos'] for r in rows])
        write_json(manifest,cfg)
    else:
        raise FileNotFoundError(manifest)
    return root,cfg,tokens,rows,jobs


def choose(idx,layer,mode):
    if layer<=2:
        assert idx.shape[-1]==128
        return idx
    assert idx.shape[-1]==640
    branch=MODES[mode][int(layer>20)]
    if branch=='local':
        return idx[...,:128].contiguous()
    if branch=='global':
        return idx[...,128:].contiguous()
    return idx


class Capture:
    def __init__(self,backbone,module,rank,cfg):
        self.model,self.module,self.rank=backbone,module,rank
        self.orig=module.sparse_attn
        self.verified=set()
        self.max_error=cfg['max_av_error']
        self.labels=torch.tensor(cfg['label_ids'],device='cuda',dtype=torch.long)
        self.hooks=[]
        if rank==0:
            self.hooks=[layer.register_forward_hook(self.capture) for layer in backbone.layers]
        module.sparse_attn=self.attend

    def close(self):
        self.module.sparse_attn=self.orig
        for hook in self.hooks:
            hook.remove()

    def attend(self,q,kv,sink,idx,scale):
        self.layer+=1
        assert self.model.layers[self.layer-1].attn.attn_sink is sink
        # Keep original KV indices (including their full-prefill offset) and learned sink.
        kept=choose(idx,self.layer,self.mode)
        out=self.orig(q,kv,sink,kept,scale)
        if 3<=self.layer<=20 and MODES[self.mode][0]=='global':
            # No completed two-token slot for the very first query.
            out[:,0].zero_()
        if self.errors is not None:
            self.errors.append(attention_error(q,kv,sink,idx,scale,out,self.mode,self.layer))
        return out

    def capture(self,block,inputs,output):
        if self.mode=='clean':
            x,w=output
            self.states.append(block.hc_pre(x.index_select(1,self.pos),w.index_select(1,self.pos))[0])

    @torch.inference_mode()
    def forward(self,mode,r,tokens):
        self.mode,self.layer,self.states=mode,0,[]
        self.errors=None if mode in self.verified else []
        if mode=='clean' and self.rank==0:
            self.pos=torch.tensor(r['pos'],device='cuda',dtype=torch.long)
        inp=torch.tensor(tokens[r['id']].copy(),device='cuda',dtype=torch.long)[None]
        pred,logits,_=self.model(inp,0)
        assert self.layer==40 and torch.equal(pred,logits.argmax(-1))
        if self.errors is not None:
            errors=torch.stack(self.errors)
            dist.all_reduce(errors,op=dist.ReduceOp.MAX)
            peak=errors.max().item()
            if not np.isfinite(peak) or peak>self.max_error:
                raise RuntimeError(f'Attention mismatch {mode} H{errors.argmax().item()+1} {peak}')
            self.verified.add(mode)
            if self.rank==0:
                print('ATTENTION_CHECK_OK',mode,'max_error',peak, 'H',errors.argmax().item()+1)
        if self.rank!=0:
            return
        z=logits[0].float()
        top,ids=z.topk(2)
        gold=r['answer_id']
        stats=torch.stack([pred.reshape(()).float(),z[gold]-z.logsumexp(0),
                           z[gold]-torch.where(ids[0]==gold,top[1],top[0])])
        result=torch.cat([stats,z.index_select(0,self.labels)]).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError(f"Nonfinite score at {r['id']} {mode}")
        hidden=None
        if mode=='clean':
            h=torch.stack(self.states)
            assert h.dtype==torch.bfloat16 and h.shape[0]==40
            if not torch.isfinite(h).all().item():
                raise FloatingPointError(f"Nonfinite state at {r['id']}")
            hidden=h.view(torch.int16).cpu().numpy()
        return result,hidden


def paths(root,rows,mode,ids):
    file=root/mode/rows[ids[0]]['group']
    return file.with_suffix('.npz'),file.with_suffix('.npy')


def checked(root,cfg,rows,mode,ids):
    file,h=paths(root,rows,mode,ids)
    with np.load(file,allow_pickle=False) as data:
        assert data['ids'].tolist()==ids and data['mode'].item()==mode
        scores=data['scores']
        assert scores.shape==(len(ids),3+len(LABELS)) and np.isfinite(scores).all()
        assert np.all((scores[:,0]>=0)&(scores[:,0]<cfg['vocab'])) and np.all(scores[:,1]<=1e-4)
        if mode=='clean':
            x=np.load(h,mmap_mode='r')
            assert x.dtype==np.int16 and x.shape==(len(ids),40,len(rows[ids[0]]['pos']),cfg['dim'])
            assert data['pos'].tolist()==[rows[i]['pos'] for i in ids]
    return scores


def save(root,cfg,rows,mode,ids,outputs):
    file,h=paths(root,rows,mode,ids)
    if mode=='clean':
        # Store BF16 bit patterns as signed int16. Commit scores last as the completion marker.
        tmp=h.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.save(stream,np.stack([x[1] for x in outputs]))
        tmp.replace(h)
    tmp=file.with_suffix('.pending')
    with tmp.open('wb') as stream:
        np.savez(stream,ids=ids,mode=mode,pos=[rows[i]['pos'] for i in ids],
                 scores=np.stack([x[0] for x in outputs]))
    tmp.replace(file)
    checked(root,cfg,rows,mode,ids)


def run(root,cfg,tokens,rows,jobs,rank):
    from extract import load_backbone
    stop=root/'STOP'
    flag=torch.zeros(1,device='cuda',dtype=torch.int32)
    def broadcast(value):
        if rank==0:
            flag.fill_(int(value))
        dist.broadcast(flag,src=0)
        return flag.item()
    with np.load(ENV['LAYER_REF']) as ref:
        base=ref['top1'][:,-1]
        base_prob=ref['prob'][:,-1]
        assert [r['answer_id'] for r in rows]==ref['answer_id'].tolist()
    recorder=None
    done=new=0
    passed=set()
    try:
        for mode,ids in jobs:
            file,_=paths(root,rows,mode,ids)
            exists=rank==0 and file.exists()
            if exists:
                checked(root,cfg,rows,mode,ids)
            if broadcast(exists):
                done+=len(ids)
                continue
            if broadcast(rank==0 and stop.exists()):
                break
            if recorder is None:
                if not rank:
                    print('LOADING',cfg['model'],'TP4','resumed',done,'total',cfg['forwards'])
                backbone,tokenizer=load_backbone(cfg,rank)
                import model
                recorder=Capture(backbone,model,rank,cfg)
                dist.barrier(device_ids=[rank])
                start=time.monotonic()
            outputs=[]
            for i in ids:
                if broadcast(rank==0 and stop.exists()):
                    break
                record=recorder.forward(mode,rows[i],tokens)
                if not rank:
                    if mode=='clean' and 'clean' not in passed and not outputs:
                        old=layer_reference(ENV['LAYER_REF'],cfg,rows,i)
                        err=check_clean(record[1],old)
                        print('CLEAN_STATE_OK',i,'max_error',err)
                    outputs.append(record)
                    if new<3:
                        print('WARMUP',i,mode,'top1',int(record[0][0]),'Layer1',base[i])
                new+=1
            else:
                done+=len(ids)
                if rank==0:
                    mismatches=sum(x[0][0]!=base[i] for x,i in zip(outputs,ids)) if mode=='clean' else None
                    if mode=='clean' and 'clean' not in passed:
                        probs=np.exp(np.array([x[0][1] for x in outputs],dtype=np.float64))
                        if mismatches or not np.allclose(probs,base_prob[ids],atol=1e-5,rtol=1e-4):
                            raise RuntimeError(f'First clean group differs from Layer 1: {ids}')
                        print('CLEAN_REFERENCE_OK',ids)
                    save(root,cfg,rows,mode,ids,outputs)
                    avg=(time.monotonic()-start)/new
                    print(f"{time.strftime('%F %T')} {done}/{cfg['forwards']} {file.stem} {mode}",
                          f"{avg:.2f} s/fwd ETA {(cfg['forwards']-done)*avg/3600:.2f}h",
                          'peak GiB',round(torch.cuda.max_memory_reserved()/2**30,2),
                          'clean_mismatches',mismatches)
                    if mode not in passed:
                        passed.add(mode)
                        print('CHECKPOINT_OK',mode)
                        if len(passed)==1+len(cfg['modes']):
                            print('SMOKE_PASSED')
                    write_json(root/'status.json',dict(done=done,total=cfg['forwards'],last=file.name,
                                                       mode=mode,seconds_per_forward=avg))
                dist.barrier(device_ids=[rank])
                continue
            break
        if not rank:
            status='EXTRACTION_COMPLETE' if done==cfg['forwards'] else 'STOP_REQUESTED'
            write_json(root/'status.json',dict(done=done,total=cfg['forwards'],state=status))
            print(status,done)
    finally:
        if recorder:
            recorder.close()


def smoke():
    idx=torch.arange(640).view(1,1,-1).expand(1,3,-1)
    for mode,(enc,dec) in MODES.items():
        for layer in range(1,41):
            x=idx[...,:128] if layer<=2 else idx
            y=choose(x,layer,mode)
            branch='both' if layer<=2 else (dec if layer>20 else enc)
            expected={'local':x[...,:128],'global':x[...,128:],'both':x}[branch]
            torch.testing.assert_close(y,expected)
    print('BRANCH_TEST_PASSED')


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('prepare','test'):
        smoke()
        root,cfg,tokens,rows,jobs=setup(True)
        print('PREPARED',cfg['forwards'],'forwards',cfg['state_gib'],'GiB hidden',
              'positions',{t:len(p) for t,p in cfg['positions'].items()})
    else:
        rank=int(ENV['LOCAL_RANK'])
        assert torch.cuda.device_count()==int(ENV['WORLD_SIZE'])==4
        torch.cuda.set_device(rank)
        torch.set_num_threads(4)
        dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
        try:
            run(*setup(),rank)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        dist.destroy_process_group()
