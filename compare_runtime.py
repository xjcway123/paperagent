"""Matched offline replays. No provider credentials, external searches or existing run data."""
import os
os.environ['PAPERAGENT_DEMO_ONLY']='1'
import asyncio
import hashlib
import json
import statistics
import tempfile
import time
from pathlib import Path
from backend.paperagent.settings import Settings
from backend.paperagent.service import RunService
from backend.paperagent.models import RunInput
from backend.paperagent.offline_review import QUESTIONS, TOPIC


async def one(engine,agentic):
    with tempfile.TemporaryDirectory() as folder:
        service=RunService(Settings(data=Path(folder),api_key=''))
        request=RunInput(mode='review',topic=TOPIC,advanced_review=True,offline_review=True,
                         hybrid_search=True,verify_evidence=True,library_first=True,
                         agentic_search=agentic,runtime=engine).model_dump()
        rid=service.store.create(request)
        durations=[]
        for answer,status in [(None,'awaiting_library'),({'query':None},'awaiting_rq'),(QUESTIONS,'needs_review')]:
            t=time.perf_counter()
            await service.execute(rid,resume=answer is not None,questions=answer)
            durations.append(round((time.perf_counter()-t)*1000,2))
            run=service.store.get(rid)
            if run['status']!=status or run['model_calls']:
                raise RuntimeError((engine,status,run['status'],run['error']))
        result=run['result']
        await service.close()
        return dict(engine=engine,ms=round(sum(durations),2),stages_ms=durations,
                    report_sha256=hashlib.sha256(result['report_markdown'].encode()).hexdigest(),
                    citations=result['cited_paper_ids'],
                    outcomes={k:v['status'] for k,v in result['sections'].items()},
                    tools={k:[c['tool'] for c in v['calls']] for k,v in result['research_traces'].items()})


async def main():
    output={'scope':'Fixed offline fixtures, five RQs. Wall time excludes human pauses. No external API.',
            'scenarios':{}}
    engines=['langgraph','lite']
    for flag in (True,False):
        rows=[]
        for i in range(7):
            pair={}
            for engine in (engines if i%2==0 else engines[::-1]):
                pair[engine]=await one(engine,flag)
            match={k:pair['lite'][k]==pair['langgraph'][k] for k in ('report_sha256','citations','outcomes','tools')}
            print(flag,i,match,[pair[e]['ms'] for e in engines],flush=True)
            if i:
                rows.append(dict(match=match,results=pair))
        output['scenarios']['agentic' if flag else 'fixed']={
            'median_ms':{e:round(statistics.median(r['results'][e]['ms'] for r in rows),2) for e in engines},
            'pairs':rows}
        Path(__file__).with_name('docs').joinpath('runtime_comparison.json').write_text(
            json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    if not all(all(r['match'].values()) for s in output['scenarios'].values() for r in s['pairs']):
        raise SystemExit('Outputs differ; inspect docs/runtime_comparison.json')

if __name__=='__main__':
    asyncio.run(main())
