"""Local, content-free operational metrics and bounded retrieval context."""
import math
import re
from collections import Counter
from .retrieval import tokens

def excerpt(text, question, limit=800):
    if len(text)<=limit:
        return text
    weights=set(tokens(question))
    candidates=[0,len(text)-limit]
    candidates.extend(m.end() for m in re.finditer(r'[。！？]|\.\s+',text) if m.end()+limit<=len(text))
    def score(start):
        words=set(tokens(text[start:start+limit]))
        return sum(1+min(len(w),10) for w in weights & words)
    start=max(candidates,key=score)
    return text[start:start+limit]

def metrics(store, run):
    cursor=0
    counts=Counter()
    delays={'model':[], 'search':[]}
    while True:
        events=store.events(run['id'],cursor)
        if not events:
            break
        cursor=events[-1]['id']
        for e in events:
            d=e['detail']
            if not isinstance(d,dict):
                continue
            if e['kind']=='model_attempt':
                name='model'
                outcome=d['outcome']
            elif e['kind']=='research_tool' and d.get('tool')=='search_papers':
                name='search'
                sources=d.get('sources',[])
                good=sum(s['status']=='succeeded' for s in sources)
                outcome='failed' if not good else 'ok' if good==len(sources) else 'partial'
            else:
                continue
            counts[name+'_'+outcome]+=1
            if 'elapsed_ms' in d:
                delays[name].append(d['elapsed_ms'])
    def summary(values):
        ordered=sorted(values)
        return {'n':len(values), **{f'p{q}':ordered[math.ceil(len(values)*q/100)-1] if values else None for q in (50,95)}}
    usage=run.get('usage') or {}
    return dict(status=run['status'],model_calls=run['model_calls'],tokens=usage.get('total_tokens'),
                active_ms=usage.get('active_ms'),outcomes=dict(counts),
                latency_ms={k:summary(v) for k,v in delays.items()})

