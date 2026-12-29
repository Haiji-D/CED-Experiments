"""TP4 native autoregressive Think, with a paired, phase-specific retrieval intervention."""
import os
import sys
import time
import json
from pathlib import Path
import traceback

import torch
import torch.distributed as dist
import numpy as np

from dataset import sha256
from records import write_json
from trace_think import answer, phase_at, Observer, FIELDS, PHASES
from summary_think import report, read_result


@torch.inference_mode()
def generate(obs,prompt,regions,mode,cfg,tokenizer,notify,device='cuda'):
    """Follow the checkpoint's prefill + one-token decode contract with greedy decoding."""
    n=len(prompt)
    tokens=torch.empty((1,n+cfg['budget']),dtype=torch.long,device=device)
    tokens[0,:n]=torch.as_tensor(prompt,dtype=torch.long,device=device)
    labels=torch.full((tokens.size(1),),2,dtype=torch.long,device=device)
    labels[:n]=torch.as_tensor(regions,dtype=torch.long,device=device)
    outputs,points=[],[]
    closed=None
    interval=int(os.environ['PING'])
    for step in range(cfg['budget']):
        if step%interval==0 and notify(step,closed): return None
        phase=phase_at(step,closed,cfg['stride'])
        start=n+step-1 if step else 0
        # Only the final prompt query and subsequent queries predicting thought tokens
        # (including the one predicting </think>) receive the experimental mask.
        active=closed is None and mode=='reuse_think'
        pred,point=obs.forward(tokens[:,start:n+step],start,phase is not None,active,labels)
        if dist.is_initialized(): dist.broadcast(pred,src=0)
        token=int(pred.item())
        if point is not None:
            point.update(step=step,phase=phase,active=active)
            points.append(point)
        outputs.append(token)
        if token==cfg['eos']: break
        tokens[0,n+step]=token
        if token==cfg['close'] and closed is None:
            closed=step+1
            labels[n+step]=3
        elif closed is not None:
            labels[n+step]=4
    # Only final response metadata and aggregate measurements leave this routine.
    if not points: return {}
    result={key:np.stack([p[key] for p in points]) for key in points[0]}
    result.update(answer(tokenizer,outputs,cfg))
    return result


def run(rank,root):
    from extract import load_backbone
    manifest=json.loads((root/'manifest.json').read_text())
    cfg,rows=manifest['cfg'],manifest['rows']
    modes=cfg['modes']
    tasks=[(r,mode) for r in rows for mode in modes]
    if rank==0:
        signature=root/'method.json'
        current={name:sha256(Path(__file__).with_name(name)) for name in ('runner.py','trace_think.py')}
        if signature.exists() and json.loads(signature.read_text())!=current:
            raise RuntimeError('Method changed. Set a fresh RUN_NAME.')
        write_json(signature,current)
    flag=torch.zeros(1,dtype=torch.int32,device='cuda')
    def synced(value):
        if rank==0: flag.fill_(int(value))
        dist.broadcast(flag,src=0)
        return int(flag.item())
    obs=None
    stop=root/'STOP'
    completed=0
    try:
        for r,mode in tasks:
            dst=root/'results'/f"{r['row']}_{mode}.npz"
            exists=rank==0 and dst.is_file()
            if exists: read_result(dst,r,mode,cfg)
            if synced(exists):
                completed+=1
                continue
            if synced(rank==0 and stop.exists()): break
            if obs is None:
                if rank==0: print('LOADING 1017 TP4 Think',completed,'/',len(tasks))
                net,tokenizer=load_backbone(cfg,rank)
                import model
                assert tokenizer.eos_token_id==cfg['eos'] and net.temperature==0
                obs=Observer(net,model,torch.tensor(cfg['letters'],device='cuda',dtype=torch.long))
                dist.barrier(device_ids=[rank])
            now=time.monotonic()
            def notify(step,closed):
                if rank==0:
                    print(time.strftime('%F %T'),f'{completed}/{len(tasks)}',r['row'],mode,
                          'prompt',r['n'],'generated',step,'closed_at',closed,
                          'seconds',round(time.monotonic()-now,1))
                    write_json(root/'status.json',dict(state='running',done=completed,total=len(tasks),
                               row=r['row'],mode=mode,generated=step,closed_at=closed))
                return synced(rank==0 and stop.exists())
            with np.load(root/'prompts'/f"{r['row']}.npz",allow_pickle=False) as data:
                result=generate(obs,data['ids'],data['labels'],mode,cfg,tokenizer,notify)
            if result is None: break
            completed+=1
            if rank==0:
                tmp=dst.with_suffix('.pending')
                with tmp.open('wb') as out:
                    np.savez_compressed(out,**result,mode=mode,uid=r['uid'],gold=r['gold'],
                                        fields=FIELDS,prompt=r['n'])
                read_result(tmp,r,mode,cfg)
                tmp.replace(dst)
                print('THINK_SAVED',completed,'/',len(tasks),dst.name,'status',result['format'],
                      'correct',result['choice']==r['gold'],'thought_tokens',result['thought_tokens'],
                      'peak_GiB',round(torch.cuda.max_memory_reserved()/2**30,2))
                if completed==len(modes): print('THINK_SMOKE_PASSED')
                report(root,final=False)
            dist.barrier(device_ids=[rank])
        if rank==0:
            write_json(root/'status.json',dict(state='complete' if completed==len(tasks) else 'stopped',
                                               done=completed,total=len(tasks)))
    finally:
        if obs: obs.close()


if __name__=='__main__':
    rank=int(os.environ['LOCAL_RANK'])
    assert torch.cuda.device_count()==int(os.environ['WORLD_SIZE'])==4
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    try: run(rank,Path(os.environ['RESULT_DIR']))
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    dist.destroy_process_group()
