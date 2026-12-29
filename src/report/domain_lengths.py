"""CPU-only size audit of untruncated evaluation inputs with the local 1017 tokenizer."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import csv
import gzip
import json
import os
import re
import sys

from tokenizers import Tokenizer

root = Path(os.environ['DATA_ROOT'])
sys.path.insert(0, str(Path(os.environ['MODEL']) / 'encoding'))
from encoding import encode_messages

tok = Tokenizer.from_file(os.environ['TOKENIZER'])
effort = int(os.environ['EFFORT'])
qa_domains = {'Single-Document QA','Multi-Document QA'}


def records(name):
    if name == 'longmem':
        with (root / 'raw/longmem.json').open() as file:
            yield from json.load(file)
    elif name == 'longbench2':
        with (root / 'raw/longbench2.json').open() as file:
            yield from json.load(file)
    else:
        path = (root / 'raw/math500.jsonl' if name=='math500'
                else root / 'portable' / (name+'.jsonl.gz'))
        with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as stream:
            for row in stream:
                yield json.loads(row)


def articles():
    lines = []
    for r in records('wiki103'):
        text = r['text']
        if re.fullmatch(r' = [^=].* = \n', text) and ''.join(lines).strip():
            yield ''.join(lines)
            lines = []
        lines.append(text)
    if ''.join(lines).strip():
        yield ''.join(lines)


def make_content(name, r):
    if name=='longmem':
        # Deliberately omit session IDs, answer and annotations from the model input.
        parts = []
        for date,turns in zip(r['haystack_dates'],r['haystack_sessions'],strict=True):
            parts.append('Session date: '+date)
            parts.extend(turn['role']+': '+turn['content'] for turn in turns)
        parts.extend(['Question date: '+r['question_date'],r['question'],
                      'Give only the short final answer.'])
        return '\n'.join(parts)
    if name == 'longbench2':
        choices = [r['choice_'+key] for key in 'ABCD']
        prefix = r['context']+'\n\n'
    elif name == 'hotpot':
        docs = r['context']
        joined = '\n\n'.join(title+'\n'+''.join(sentences) for title,sentences
                             in zip(docs['title'],docs['sentences'],strict=True))
        return joined+'\n\n'+r['question']+'\nGive only the short final answer.'
    elif name in {'csqa','mmlu'}:
        choices = r['choices']['text'] if name=='csqa' else r['choices']
        if name=='csqa':
            assert r['choices']['label']==list('ABCDE')
        prefix = ''
    elif name in {'gsm8k','math500'}:
        return r['question' if name=='gsm8k' else 'problem']+'\nPut the final answer in \\boxed{}.'
    elif name=='humaneval':
        return 'Complete this Python function. Return only the complete Python code.\n'+r['prompt']
    elif name=='trivia':
        return r['question']+'\nGive only the short final answer.'
    else:
        raise ValueError(name)
    opts = '\n'.join(f'{key}. {text}' for key,text in zip('ABCDE',choices))
    return prefix+r['question']+'\n'+opts+'\nGive only the letter of the correct choice.'


def examples(name):
    if name=='wiki103':
        for i,article in enumerate(articles()):
            yield (i, 'raw', '', article)
        return
    mode = {'pg19':'raw','trivia':'chat'}.get(name, 'thinking')
    seen = set()
    variants = defaultdict(set)
    if name=='trivia':
        for entry in records(name):
            variants[entry['question_id']].add((entry['question'],entry['answer']['normalized_value']))
    for i,r in enumerate(records(name)):
        if name=='longbench2' and r['domain'] not in qa_domains:
            continue
        if name=='longmem' and (r['question_id'].endswith('_abs') or
                                 r['question_type'] not in ('multi-session','temporal-reasoning')):
            continue
        if name=='trivia':
            key = r['question_id']
            if key in seen or len(variants[key])!=1:
                continue
            seen.add(key)
        if name=='pg19':
            yield (i,mode,'',r['text'])
            continue
        group=r.get('domain',r.get('subject',''))
        if name=='longmem':
            session_ids=r['haystack_session_ids']
            marked={k for k,turns in zip(session_ids,r['haystack_sessions'],strict=True)
                    if any(turn.get('has_answer') for turn in turns)}
            annotated=set(r['answer_session_ids'])
            ok=bool(annotated) and marked==annotated and all(session_ids.count(k)==1 for k in annotated)
            group=r['question_type']+('_aligned' if ok else '_check')
        if name=='hotpot':
            c,s=r['context'],r['supporting_facts']
            valid=all(c['title'].count(t)==1 and 0<=j<len(c['sentences'][c['title'].index(t)])
                      for t,j in zip(s['title'],s['sent_id'],strict=True))
            group='valid_support_indices' if valid else 'check_support_indices'
        s=encode_messages([dict(role='user',content=make_content(name,r))],
                          thinking_mode=mode, reasoning_effort=effort)
        yield (i,mode,group,s)


def measure(row):
    i,mode,group,s=row
    return dict(row=i,mode=mode,group=group,tokens=len(tok.encode(s,add_special_tokens=False)))


def summarize(rows):
    lengths=sorted(r['tokens'] for r in rows)
    sizes=(128,512,1025,4096,8192,16384,24576,32768,65536)
    return dict(n=len(rows),min=lengths[0],median=median(lengths),max=lengths[-1],
                **{f'le_{k}':sum(t<=k for t in lengths) for k in sizes})


if __name__=='__main__':
    summary=root/'length_summary.json'
    results=json.loads(summary.read_text()) if summary.exists() else {}
    with ThreadPoolExecutor(max_workers=int(os.environ['CPU_WORKERS'])) as pool:
        for name in os.environ['AUDIT_NAMES'].split():
            rows=list(pool.map(measure,examples(name)))
            with (root/(name+'.csv')).open('w') as sink:
                writer=csv.DictWriter(sink,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            results[name]=summarize(rows)
            if name=='longbench2':
                for d in sorted(qa_domains):
                    results[d]=summarize([r for r in rows if r['group']==d])
            if name in ('hotpot','longmem'):
                results[name]['support']=Counter(r['group'] for r in rows)
            print(name,results[name],flush=True)
    (root/'length_summary.json').write_text(json.dumps(results,indent=2)+'\n')
