"""Offline design for the fixed 1017 TP4 checkpoint and Layer 1 tokenized data."""
from collections import defaultdict
import json
import os
from pathlib import Path
import random

import numpy as np

from dataset import COLORS, LETTERS, sha256
from records import extraction_config, read_rows, write_json

LABELS = list(COLORS) + list(LETTERS)
POSITIONS = {'double': ['key', 'question_mark', 'instruction_end', 'last'],
             'graph': ['start', 'steps', 'question_mark', 'last']}
POSITIONS['single'] = POSITIONS['double']
ROLES = {'double': ('joint', 'select'), 'graph': ('first', 'second'), 'single': ('select',)}
STAGES = {'enc': (3, 20), 'dec': (21, 40)}
SOURCES = (3, 9, 15, 21, 25, 29, 33, 37)
SOURCE_ID = np.searchsorted(SOURCES, np.arange(1, 41), side='right') - 1
RATIOS = [0]*2 + [2]*18 + [1]*20
WIDTH = 16
FIELDS = ['window', 'global', 'sink', 'av_norm', 'av_error'] + [
    f'{k}_{i}' for k in ('fact', 'value_slot') for i in range(WIDTH)]
VALUE = 5 + WIDTH
ENV = os.environ


def family(row):
    return 'graph' if row['task'].startswith('hop') else row['task']


def annotate(row, tok, ids):
    graph = family(row) == 'graph'
    # Verify every offset against the tokenizer rather than relying on the template alone.
    q = row['query']
    enc = tok.encode(q, add_special_tokens=False)
    base = len(ids) - len(enc.ids) - 2
    assert ids[base:-2].tolist() == enc.ids
    assert tok.id_to_token(int(ids[-1])) == '</think>'
    def token_at(char):
        return base + next(i for i, (lo,hi) in enumerate(enc.offsets) if lo <= char < hi)
    evidence = row['evidence']
    if graph:
        pos = [token_at(len('Start at ')), token_at(q.index('steps: ')+7),
               token_at(q.index('?')), len(ids)-1]
        first = f"{row['start']} -> {row['middle']}"
        second = f"{row['middle']} -> {row['end']}"
        by_text = {e['text']: e for e in evidence}
        evidence = [by_text[first], by_text[second]] + [
            e for e in evidence if e['text'] not in (first, second)]
        assert len(evidence) == WIDTH
        assert tok.id_to_token(int(ids[pos[1]])) == row['task'][-1]
    else:
        pos = [token_at(q.index(row['key'])+len(row['key'])-1),
               token_at(q.index('?')), token_at(len(q)-1), len(ids)-1]
        if row.get('position') == 1:
            evidence = evidence[::-1]
        assert evidence[0]['text'] == f"{row['key']} = {row['answer']}"
    spans = []
    for e in evidence:
        lo, hi = e['start'], e['stop']-1  # omit newline; last token of fact is the value
        assert tok.decode(ids[lo:hi].tolist()) == e['text']
        assert tok.decode([int(ids[hi])]) == '\n'
        assert tok.decode([int(ids[hi-1])]).strip() == e['text'].split()[-1]
        assert hi < pos[0]-128
        spans.append([lo, hi])
    row.update(pos=pos, spans=spans)


def make_groups(rows, tokens, cfg):
    grouped = defaultdict(list)
    for row in rows:
        if row['split'] in ('val', 'test'):
            grouped[row['group']].append(row)
    rng = random.Random(cfg['seed'])
    pools = defaultdict(list)
    for group in grouped.values():
        r = group[0]
        fam = family(r)
        if fam == 'double':
            assert len(group) == 4 and [x['position'] for x in group] == [0,1,0,1]
            for a,b in (group[:2], group[2:]):
                assert a['evidence'] == b['evidence'] and a['spans'] == b['spans'][::-1]
                assert np.array_equal(tokens[a['id'],:a['pos'][0]],tokens[b['id'],:b['pos'][0]])
            assert [x['answer'] for x in group[:2]] == [x['answer'] for x in group[2:]][::-1]
        if fam == 'graph':
            a,b = group
            assert a['task']=='hop1' and b['task']=='hop2' and a['spans']==b['spans']
            assert np.flatnonzero(tokens[a['id']] != tokens[b['id']]).tolist() == [a['pos'][1]]
        if fam == 'single':
            assert len(group) == 6
        pools[r['split'],fam].append(group)

    def ordered(split, fam):
        # Complete groups only. Balance Double color pairs and graph edge order in the prefix.
        buckets = defaultdict(list)
        for g in pools[split,fam]:
            key = (tuple(sorted(r['answer'] for r in g[:2])) if fam=='double'
                   else g[0]['spans'][0][0] < g[0]['spans'][1][0] if fam=='graph' else 0)
            buckets[key].append(g)
        for b in buckets.values():
            rng.shuffle(b)
        result = []
        while any(buckets.values()):
            keys = list(buckets)
            rng.shuffle(keys)
            result.extend(buckets[k].pop() for k in keys if buckets[k])
        return result

    def interleave(split, nd, ng, ns):
        double, graphs, single = [ordered(split,f) for f in ('double','graph','single')]
        assert 0 < nd <= len(double) and 0 < ng <= len(graphs) and 0 <= ns <= len(single)
        schedule = []
        priority_ng = min(ng, 2*nd) if split=='test' else ng
        for i in range(nd):
            schedule.append(double[i])
            schedule.extend(graphs[i*priority_ng//nd:(i+1)*priority_ng//nd])
            if ns and i % cfg['single_period'] == 0 and i//cfg['single_period'] < ns:
                schedule.append(single[i//cfg['single_period']])
        schedule.extend(graphs[priority_ng:ng])
        assert len(schedule) == nd+ng+ns
        return schedule
    return (interleave('val',cfg['val_double'],cfg['val_graph'],0),
            interleave('test',60,240,cfg['single_groups']))


def setup(check_files=False):
    from tokenizers import Tokenizer
    root, data = Path(ENV['RESULT_DIR']), Path(ENV['DATA_DIR'])
    # Layer 1 manifest helper expects two inactive Layer 1 batching options.
    ENV.update(SMOKE_PER_TASK="1", SAVE_EVERY="1")
    cfg = extraction_config()
    del cfg["smoke_per_task"], cfg["save_every"]
    model = json.loads((Path(ENV['MODEL'])/'inference/config.json').read_text())
    assert cfg['layers']==40 and model['n_heads']==64 and len(cfg['shards'])==4
    assert tuple(i+1 for i in model['index_source_layers']) == SOURCES
    assert model['compress_ratios'][:40] == RATIOS and model['window_size']==128 and model['index_topk']==512
    manifest = json.loads((data/'manifest.json').read_text())
    tokenizer_path = Path(ENV['CKPT'])/'tokenizer.json'
    if check_files:
        for name, digest in manifest['files'].items():
            assert sha256(data/name) == digest
        assert sha256(tokenizer_path) == manifest['config']['tokenizer']
    rows = read_rows()
    tokens = np.load(data/'tokens.npy',mmap_mode='r')
    assert tokens.shape==(len(rows),cfg['length']) and cfg['length']==16384
    tok = Tokenizer.from_file(str(tokenizer_path))
    label_ids = [tok.encode(label,add_special_tokens=False).ids for label in LABELS]
    assert all(len(x)==1 for x in label_ids)
    for i,r in enumerate(rows):
        assert r['id']==i and r['answer_id']==label_ids[LABELS.index(r['answer'])][0]
        if r['split']!='train':
            annotate(r,tok,tokens[i])
    cfg.update({k.lower():int(ENV[k]) for k in ('VAL_DOUBLE','VAL_GRAPH','SINGLE_GROUPS',
               'SINGLE_PERIOD','SEED','TOP_K','MIN_GROUPS','MATCH_POOL','BOOTSTRAPS')})
    cfg.update(min_effect=float(ENV['MIN_EFFECT']), max_av_error=float(ENV['MAX_AV_ERROR']),
               z=float(ENV['MIN_Z']),fields=FIELDS,labels=LABELS,positions=POSITIONS,
               label_ids=[x[0] for x in label_ids],index_sources=list(SOURCES),ratios=RATIOS)
    assert 1 <= cfg['top_k'] <= 8 and cfg['match_pool'] > 0 and cfg['min_groups'] >= 2
    assert cfg['bootstraps']>0 and cfg['single_period']>0
    val,test = make_groups(rows,tokens,cfg)
    cfg.update(schedule=[[r['id'] for r in g] for g in val+test], val_units=len(val))
    cfg['source'].update({p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')})
    path = root/'config.json'
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise RuntimeError('Configuration changed. Set a fresh RUN_NAME before running.')
    elif check_files:
        for split in ('val','test'):
            (root/split).mkdir(parents=True,exist_ok=True)
        write_json(path,cfg)
        write_json(root/'positions.json', {str(r['id']):dict(pos=r['pos'],spans=r['spans'])
                                          for g in val+test for r in g})
    else:
        raise RuntimeError('Run prepare first')
    return root,cfg,tokens,val,test


def conditions(group,plan):
    result = {'clean': []}
    if group[0]['split']=='test':
        for role in ROLES[family(group[0])]:
            for stage in STAGES:
                selections = plan[role][stage]
                if selections['candidate']:
                    for kind in ('candidate','control'):
                        result[f'{role}_{stage}_{kind}'] = selections[kind]
    return result


def path_for(root,group,name):
    r = group[0]
    return root/r['split']/f"{r['group']}_{name}.npz"
