"""Replay the archived test inputs with the internal chat API. Only the user turn is sent."""
import datetime
import hashlib
import http.client
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from tokenizers import Tokenizer

env = os.environ
data,base,model,out = [Path(env[k]) for k in ('DATA_DIR','BASELINE','MODEL','RESULT_DIR')]
settings = dict(model=env['API_MODEL'], temperature=int(env['TEMPERATURE']), max_tokens=int(env['MAX_TOKENS']),
                stream=False, thinking={'type':'disabled'})
sys.path.insert(0,str(model/'encoding'))
from encoding import encode_messages


def read(p):
    return json.loads(p.read_text())


def save(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def cases():
    meta=read(data/'manifest.json')
    assert digest(data/'manifest.json')==read(base/'extraction.json')['dataset']
    for name,value in meta['files'].items():
        assert digest(data/name)==value
    tokfile=Path(str(model)+'-TP4')/'tokenizer.json'
    assert digest(tokfile)==meta['config']['tokenizer']
    assert digest(model/'encoding/encoding.py')==meta['config']['template']
    tok=Tokenizer.from_file(str(tokfile))
    left,right=encode_messages([dict(role='user',content='[[BODY]]')],thinking_mode='chat').split('[[BODY]]')
    tokens=np.load(data/'tokens.npy',mmap_mode='r')
    rows=list(map(json.loads,(data/'examples.jsonl').read_text().splitlines()))
    test=[r for r in rows if r['split']=='test' and r['task']=='hop2']
    assert len(test)==len({r['group'] for r in test})==240
    for r in test:
        i=r['id']
        ids=tokens[i].tolist()
        full=tok.decode(ids,skip_special_tokens=False)
        assert full.startswith(left) and full.endswith(right) and len(ids)==16384
        content=full[len(left):-len(right)]
        assert content.startswith('Read the records.\n') and content.endswith(r['query'])
        msgs=[dict(role='user',content=content)]
        rebuilt=encode_messages(msgs,thinking_mode='chat')
        assert full==rebuilt and tok.encode(rebuilt,add_special_tokens=False).ids==ids
        edges=dict(re.findall(r'^([A-P]) -> ([A-P])$',content,re.M))
        a=re.search(r'Start at ([A-P])\. Number of steps: 2\.',content)[1]
        assert len(edges)==16 and edges[a]==r['middle'] and edges[edges[a]]==r['answer']==r['end']
        assert tok.token_to_id(r['answer'])==r['answer_id']
        body=dict(settings,messages=msgs)
        payload=json.dumps(body,sort_keys=True,ensure_ascii=False).encode()
        yield i,payload,hashlib.sha256(payload).hexdigest()


def check(obj,i,sha):
    assert obj['id']==i and obj['sha256']==sha and obj['status']==200
    res=obj['response']
    assert res['model']==settings['model'] and res['usage']['prompt_tokens']==16384
    assert res['usage']['completion_tokens']==1 and len(res['choices'])==1
    c=res['choices'][0]
    assert not c['message'].get('reasoning_content') and isinstance(c['message']['content'],str)
    return c['message']['content']


def main():
    url=urlsplit(env['CED_API_BASE_URL'].rstrip('/'))
    if url.scheme!='https' or not url.hostname or url.username or url.query or url.fragment:
        raise ValueError("Expected a trusted HTTPS base URL")
    key=env['CED_API_KEY']
    headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
    lock=threading.Lock()
    next_at=0.
    tries=int(env['TRIES'])
    def request(case):
        nonlocal next_at
        i,payload,sha=case
        path=out/'records'/f'{i}.json'
        for attempt in range(tries):
            with lock:
                time.sleep(max(0,next_at-time.monotonic()))
                next_at=time.monotonic()+60/float(env['RPM'])
            conn=http.client.HTTPSConnection(url.hostname,url.port,timeout=int(env['TIMEOUT']))
            delay=2**attempt
            try:
                conn.request('POST',url.path+'/chat/completions',payload,headers)
                res=conn.getresponse()
                raw=res.read()
                if res.status==200:
                    obj=dict(id=i,when=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                             status=200,sha256=sha,response=json.loads(raw))
                    check(obj,i,sha)
                    save(path,obj)
                    return
                if res.status not in (408,429) and res.status<500:
                    raise RuntimeError(f'id {i}: HTTP {res.status}')
                retry=res.getheader('Retry-After','')
                if retry.isdigit():
                    delay=max(delay,int(retry))
                print('retry',i,'HTTP',res.status,delay)
            except (OSError,http.client.HTTPException,json.JSONDecodeError) as exc:
                print('retry',i,type(exc).__name__,delay)
            finally:
                conn.close()
            if attempt+1<tries:
                time.sleep(delay)
        raise RuntimeError(f'id {i} exceeded retry budget')
    todo=[]
    hashes={}
    for i,payload,sha in cases():
        path=out/'records'/f'{i}.json'
        hashes[i]=sha
        if path.exists():
            check(read(path),i,sha)
        else:
            todo.append((i,payload,sha))
    save(out/'manifest.json',dict(settings=settings,input_sha256=digest(data/'tokens.npy'),
         dataset=digest(data/'manifest.json'),requests=hashes,token_count=16384))
    print('TOKEN_ROUNDTRIP_OK',len(hashes),'cached',len(hashes)-len(todo),'to_call',len(todo),time.ctime())
    with ThreadPoolExecutor(int(env['WORKERS'])) as pool:
        futures=[pool.submit(request,c) for c in todo]
        try:
            for j,f in enumerate(as_completed(futures),len(hashes)-len(todo)+1):
                f.result()
                if j%10==0 or j<=3:
                    print(time.ctime(),j,'/ 240 verified')
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    print('REPLAY_COMPLETE',time.ctime())


if __name__=='__main__':
    main()
