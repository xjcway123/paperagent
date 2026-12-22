"""Deterministic evidence checks, no API, no personal files."""
import os
os.environ['PAPERAGENT_DEMO_ONLY']='1'
import json
from pathlib import Path
from backend.paperagent.local_ops import excerpt
from backend.paperagent.research_harness import grounded_rows
from backend.paperagent.workflow import cite_check

def run():
    examples=[]
    for topic,number in [('precision','82.5'),('recall','73.2'),('accuracy','91.4'),('coverage','68.1')]:
        sentence=f'The measured {topic} was {number} percent.'
        text='Background about a separate experiment. '*40+sentence
        sample=excerpt(text,topic)
        paper={'id':'P1','abstract':text}
        expected={'paper_id':'P1','summary':sentence,'quote':sentence}
        checks={}
        for label,changes,accept in [('valid',{},True),('wrong_number',{'summary':'score 99.9'},False),
                        ('fake_quote',{'quote':'This never appeared in the source.'},False),
                        ('wrong_source',{'paper_id':'P2'},False)]:
            verified=grounded_rows([{**expected,**changes}],[paper])
            checks[label]=bool(verified)==accept
        checks['citation']=not cite_check('Result [P1]',['P1']) and bool(cite_check('Result [P2]',['P1']))
        checks['retained']=sentence in sample and sample in text
        examples.append(dict(topic=topic,checks=checks,original_chars=len(text),excerpt_chars=len(sample)))
    report=dict(data='synthetic structural checks only',passed=sum(sum(x['checks'].values()) for x in examples),
                total=sum(len(x['checks']) for x in examples),examples=examples)
    Path(__file__).with_name('docs').joinpath('local_eval.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report['passed'],report['total'])
    if report['passed']!=report['total']:
        raise SystemExit(1)
if __name__=='__main__':
    run()

