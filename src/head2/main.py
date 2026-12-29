"""TP4 worker, shared STOP flag and immutable per-group checkpoints."""
import json
import os
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist

from analysis import load, report
from extend import coverage, prepare_full
from collect import Recorder, validate, check_metrics
from design import conditions, family, path_for, setup, write_json


def save(path, group, sites, rows, cfg):
    data = dict(ids=np.array([r['id'] for r in group]), sites=np.asarray(sites,dtype=np.int32),
                **{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    validate(data,group,sites,cfg)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.savez(stream,**data)
    tmp.replace(path)
    return data


def stop_requested(root):
    return (root/'STOP').exists()


def run(root,cfg,tokens,val,test,rank):
    from extract import load_backbone
    plan = json.loads((root/'selection.json').read_text())
    count = 0
    started = None
    remaining = 0
    if rank==0:
        initial = coverage(root,val,test,plan)
        remaining = initial['remaining']
        write_json(root/'status.json',dict(reason='RUNNING',**initial))
        print('RESUMING',initial,flush=True)
    observer = None
    flag = torch.zeros(1,device='cuda',dtype=torch.int32)
    with np.load(os.environ['LAYER_REF']) as ref:
        baseline = ref['top1'][:,-1]

    def broadcast(value):
        if rank==0:
            flag.fill_(int(value))
        dist.broadcast(flag,src=0)
        return int(flag.item())

    def stop_if_needed():
        if broadcast(rank==0 and stop_requested(root)):
            if rank==0:
                print('STOP_REQUESTED',count,'new forwards')
                write_json(root/'status.json',dict(reason='STOP_REQUESTED',forwards_this_launch=count))
            return True
        return False

    def execute(group,plan,index,total):
        nonlocal observer,count,started
        split = group[0]['split']
        specs = conditions(group,plan)
        # Rank 0 alone inspects files. All ranks take identical branches even with delayed NFS visibility.
        pending = []
        for name,sites in specs.items():
            exists = rank==0 and path_for(root,group,name).exists()
            if exists:
                load(root,group,name,sites,cfg)
            if not broadcast(exists):
                pending.append((name,sites))
        if not pending:
            return True
        if stop_if_needed():
            return False
        if observer is None:
            if rank==0:
                print('LOADING',cfg['model'],'TP4, no time limit')
            backbone,tokenizer = load_backbone(cfg,rank)
            import model
            observer = Recorder(model,backbone,cfg,rank)
            dist.barrier(device_ids=[rank])
            started = time.monotonic()
        for name,sites in pending:
            rows = []
            for r in group:
                if stop_if_needed():
                    return False
                record = observer.forward(tokens,r,sites)
                count += 1
                if rank==0:
                    if name=='clean':
                        check_metrics(record['metrics'][None],[r['id']],cfg)
                    rows.append(record)
                    if count<=4:
                        print('WARMUP',count,'id',r['id'],'top1',int(record['scores'][0]),
                              'layer1 top1',int(baseline[r['id']]))
            if rank==0:
                data = save(path_for(root,group,name),group,sites,rows,cfg)
                avg = (time.monotonic()-started)/count
                print(f"{split} {index}/{total} {group[0]['group']} {family(group[0])} {name}",
                      f"{count}/{remaining} new forwards, {avg:.2f} s/fwd,",
                      f"ETA {(remaining-count)*avg/3600:.2f} h,",
                      f"rank0 peak {torch.cuda.max_memory_reserved()/2**30:.2f} GiB")
                if name=='clean' and count==len(group):
                    print('SMOKE_PASSED',split,'max AV error',float(data['metrics'][...,4].max()))
            dist.barrier(device_ids=[rank])
        return True

    try:
        # The frozen validation set and sites have already been checked by prepare.
        for i,g in enumerate(test,1):
            if not execute(g,plan,i,len(test)):
                return
        if rank==0:
            final = coverage(root,val,test,plan)
            if final['remaining'] or final['complete_test_groups']!=len(test):
                raise RuntimeError(f'Incomplete run: {final}')
            write_json(root/'coverage.json',final)
            write_json(root/'status.json',dict(reason='COMPLETE',forwards_this_launch=count,**final))
            print('ALL_GROUPS_COMPLETE',final)
    finally:
        if observer is not None:
            observer.close()


def main():
    mode = sys.argv[1]
    root,cfg,tokens,val,test = setup(check_files=mode=='prepare')
    if mode=='prepare':
        prepare_full(root,cfg,val,test)
        print('PREPARED','validation prompts',sum(map(len,val)),'test groups',len(test),
              'sample positions',val[0][0]['pos'],val[1][0]['pos'])
        return
    if mode=='analyze':
        report(root,cfg,val,test)
        plan = json.loads((root/'selection.json').read_text())
        write_json(root/'coverage.json',coverage(root,val,test,plan))
        return
    rank = int(os.environ['LOCAL_RANK'])
    assert torch.cuda.device_count()==4 and int(os.environ['WORLD_SIZE'])==4
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
    try:
        run(root,cfg,tokens,val,test,rank)
    except BaseException:
        # A single-rank validation failure can otherwise hang in NCCL teardown
        # while the other ranks are blocked at a barrier. Let torchrun reap peers.
        print(f'HEAD2_FAILED rank={rank}', file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(1)
    else:
        dist.destroy_process_group()


if __name__=='__main__':
    main()
