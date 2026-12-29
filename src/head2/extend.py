"""Extend the capped run to every test background, retaining its frozen design."""
from collections import Counter
import json
import os
from pathlib import Path
import shutil

from analysis import load, calibrate
from design import conditions, path_for, write_json, sha256


def check_source(old,cfg):
    # Only the scheduling, driver and test harness can differ. In particular all
    # attention, model, label and analysis code must still have identical hashes.
    expected = dict(cfg)
    source = dict(cfg['source'])
    del source['extend.py']
    source.update({'main.py':'bc5c78e832d3e54d13b9ede59d87c07827843d10331f23f55a9ac8ddf1857b56',
                   'test_head2.py':'f216cdc12b84ab2c78854efc553ea23757cf25650871bd0dc13de85791a6013e'})
    expected.update(source=source,single_groups=3,single_period=20,schedule=old['schedule'])
    if old!=expected:
        raise RuntimeError('Source run incompatible with full run. Check model, data, code and controls.')
    n = cfg['val_units']
    if old['schedule'][:n]!=cfg['schedule'][:n]:
        raise RuntimeError('Validation groups differ from the frozen run')
    groups = set(map(tuple,cfg['schedule'][n:]))
    if not set(map(tuple,old['schedule'][n:])).issubset(groups):
        raise RuntimeError('Original test groups missing or reordered internally')


def coverage(root,val,test,plan):
    done = total = groups = 0
    missing = Counter()
    for group in val+test:
        complete = True
        for name in conditions(group,plan):
            total += len(group)
            if path_for(root,group,name).is_file():
                done += len(group)
            else:
                complete = False
                missing.update(r['task'] for r in group)
        if complete and group[0]['split']=='test':
            groups += 1
    return dict(test_groups=len(test),complete_test_groups=groups,forwards=total,
                saved=done,remaining=total-done,remaining_by_task=dict(missing))


def prepare_full(root,cfg,val,test):
    previous = Path(os.environ['SOURCE_DIR'])
    if previous.resolve()==root.resolve():
        raise ValueError('Keep the original run and the extended run in separate directories')
    old = json.loads((previous/'config.json').read_text())
    check_source(old,cfg)
    counts = Counter(r['task'] for g in test for r in g)
    if counts!={task:240 for task in ('single','double','hop1','hop2')} or len(
            {r['id'] for g in test for r in g})!=960:
        raise ValueError(f'Expected the complete 960-prompt test split, got {counts}')
    plan = json.loads((previous/'selection.json').read_text())
    frozen = root/'selection.json'
    if frozen.exists() and json.loads(frozen.read_text()) != plan:
        raise RuntimeError('Candidate or control sites changed')
    copied = 0
    # Copy atomically, never write to the original run. Re-running is idempotent.
    for group in val+test:
        for name,sites in conditions(group,plan).items():
            src = path_for(previous,group,name)
            dst = path_for(root,group,name)
            if not dst.exists() and src.is_file():
                tmp = dst.with_suffix('.importing')
                shutil.copyfile(src,tmp)
                if sha256(src)!=sha256(tmp):
                    raise RuntimeError(f'Checkpoint copy failed: {src}')
                tmp.replace(dst)
                copied += len(group)
            if dst.is_file():
                load(root,group,name,sites,cfg)
            elif group[0]['split']=='val':
                raise RuntimeError(f'Original validation file missing: {src}')
    if not frozen.exists():
        write_json(frozen,plan)
    # Verify that the recorded validation measurements still yield the exact same sites.
    calibrate(root,cfg,val)
    stats = coverage(root,val,test,plan)
    write_json(root/'coverage.json',stats)
    print('FULL_TEST',dict(counts),'copied forwards',copied,'coverage',stats,flush=True)
