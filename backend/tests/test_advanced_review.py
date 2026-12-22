"""Run the actual FastAPI + LangGraph + SQLite pipeline, with local fixture tools only."""
import tempfile
import time
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient

from backend.paperagent.main import create_app
from backend.paperagent.settings import Settings
from backend.paperagent.offline_review import QUESTIONS, TOPIC, DemoModel, DemoSearch
from backend.paperagent.service import RunService


class ReviewIntegration(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        folder=self.stack.enter_context(tempfile.TemporaryDirectory())
        self.config=replace(Settings(),data=Path(folder),api_key='')
        self.start()

    def start(self):
        self.service=RunService(self.config)
        self.client=self.stack.enter_context(TestClient(create_app(self.config,self.service),
            base_url='http://127.0.0.1',headers={'X-PaperAgent':'local'}))

    def post(self,path,**payload):
        r=self.client.post(path,json=payload)
        self.assertEqual(r.status_code,202,r.text)
        return r.json()['id']

    def wait(self,rid,status='needs_review'):
        for _ in range(600):
            run=self.client.get('/api/runs/'+rid).json()
            if run['status'] not in ('queued','running') and rid not in self.service.tasks:
                self.assertEqual(run['status'],status,str(run.get('error')))
                return run
            time.sleep(.025)
        self.fail(('stuck',run['stage']))

    def initial(self,questions=QUESTIONS,agentic=True,status='needs_review'):
        rid=self.post('/api/runs',topic=TOPIC,mode='review',offline_review=True,agentic_search=agentic)
        self.wait(rid,'awaiting_library')
        path='/api/runs/'+rid
        self.post(path+'/library')
        self.wait(rid,'awaiting_rq')
        self.post(path+'/confirm-rq',questions=questions)
        return self.wait(rid,status)

    def test_end_to_end(self):
        run=self.initial()
        result=run['result']
        self.assertTrue(result['demo'])
        self.assertFalse(result['model_called'])
        self.assertEqual(run['model_calls'],0)
        self.assertEqual(result['research_traces']['RQ1']['stop_reason'],'covered')
        self.assertEqual(result['research_traces']['RQ1']['rounds'],1)
        self.assertEqual(result['sections']['RQ3']['status'],'revised')
        self.assertEqual(result['sections']['RQ3']['rounds'],1)
        self.assertEqual(result['sections']['RQ5']['status'],'insufficient')
        self.assertEqual(result['sections']['RQ5']['used_paper_ids'],[])
        self.assertIn('91%',result['sections']['RQ1']['markdown'])
        self.assertIn('模拟',result['report_markdown'])
        path='/api/runs/'+run['id']
        self.assertEqual(self.client.get(path+'/export/markdown').text,result['report_markdown'])
        bib=self.client.get(path+'/export/bibtex').text
        ris=self.client.get(path+'/export/ris').text
        self.assertEqual(bib.count('@misc{'),len(result['cited_paper_ids']))
        for paper in result['papers']:
            self.assertEqual(paper['title'] in ris, paper['id'] in result['cited_paper_ids'])
        self.assertEqual(self.client.post(path+'/rq/RQ1/retry').status_code,409)
        event=self.client.get(path+'/events?after=1')
        self.assertIn('event: done',event.text)
        self.assertIn('rq_critic',event.text)

    def test_restart_revise_reorder_and_siblings(self):
        run=self.initial()
        path='/api/runs/'+run['id']
        self.start()  # a separate application and in-memory task map, same saved SQLite files
        qs=[QUESTIONS[1],QUESTIONS[0],'缓存命中时的延迟如何？',QUESTIONS[3]]
        child=self.wait(self.post(path+'/continue',questions=qs))['result']
        mem=child['memory']
        self.assertEqual(mem['updated'],['RQ3'])
        self.assertEqual(mem['reused'],['RQ1','RQ2','RQ4'])
        self.assertEqual(child['sections']['RQ2'],run['result']['sections']['RQ1'])
        self.assertEqual(child['rq_evidence']['RQ2']['id'],'RQ2')
        self.assertEqual(mem['version'],2)
        self.assertEqual(mem['project_id'],run['id'])
        sibling=self.wait(self.post(path+'/continue',questions=QUESTIONS,refresh=[QUESTIONS[0]]))['result']
        self.assertEqual(sibling['memory']['updated'],['RQ1'])
        self.assertEqual(sibling['memory']['version'],3)
        self.assertEqual(self.client.get(path).json()['result'],run['result'])

    def test_year_filter_and_fresh_candidates(self):
        run=self.initial()
        path='/api/runs/'+run['id']
        child=self.wait(self.post(path+'/continue',questions=QUESTIONS,query='新增文献',since_year=2026))
        result=child['result']
        self.assertEqual(result['memory']['reused'],[])
        self.assertEqual([p['year'] for p in result['papers']],[2026])
        self.assertIn('21',result['sections']['RQ3']['markdown'])
        self.assertNotIn('82%',result['report_markdown'])
        reopened=self.wait(self.post('/api/runs/'+child['id']+'/continue',questions=QUESTIONS,since_year=None))
        self.assertIn('82%',reopened['result']['report_markdown'])
        self.assertEqual(reopened['result']['memory']['reused'],[])

    def test_no_agent_and_invalid_input(self):
        run=self.initial(agentic=False)
        self.assertEqual(run['result']['research_traces']['RQ1']['stop_reason'],'agent_disabled')
        self.assertNotIn('91%',run['result']['report_markdown'])
        p='/api/runs/'+run['id']+'/continue'
        for payload in [{'questions':[QUESTIONS[0]]*2},{'questions':QUESTIONS,'query':'https://invalid'},
                        {'questions':QUESTIONS,'refresh':['不存在的研究问题']}]:
            self.assertEqual(self.client.post(p,json=payload).status_code,400)
        self.assertEqual(self.client.post('/api/runs',json={'topic':TOPIC,'mode':'deepseek','offline_review':True}).status_code,400)
        self.assertEqual(self.client.post('/api/runs',json={'topic':TOPIC,'mode':'review','advanced_review':True}).status_code,400)

    def test_failure_isolated_and_only_failed_question_retried(self):
        original=DemoModel.json
        async def fail_one(model,messages,schema):
            if schema.__name__=='ReviewAssessment' and QUESTIONS[1] in messages[-1]['content']:
                raise TimeoutError('controlled')
            return await original(model,messages,schema)
        with patch.object(DemoModel,'json',fail_one):
            run=self.initial()
        result=run['result']
        self.assertEqual(result['rq_evidence']['RQ2']['status'],'failed')
        self.assertEqual(result['sections']['RQ1']['status'],'approved')
        self.post('/api/runs/'+run['id']+'/rq/RQ2/retry')
        revised=self.wait(run['id'])['result']
        self.assertEqual(revised['sections']['RQ1'],result['sections']['RQ1'])
        self.assertEqual(revised['sections']['RQ2']['status'],'approved')

    def test_only_failed_critic_is_retried(self):
        original=DemoModel.json
        async def fail_one(model,messages,schema):
            if schema.__name__=='SectionVerdict' and QUESTIONS[1] in messages[-1]['content']:
                raise TimeoutError('controlled')
            return await original(model,messages,schema)
        with patch.object(DemoModel,'json',fail_one):
            run=self.initial()
        result=run['result']
        self.assertTrue(result['sections']['RQ2']['retryable'])
        self.assertFalse(result['sections']['RQ5']['retryable'])
        with patch.object(DemoSearch,'search',side_effect=AssertionError('unexpected search')) as lookup:
            self.post('/api/runs/'+run['id']+'/rq/RQ2/retry')
            revised=self.wait(run['id'])['result']
            lookup.assert_not_called()
        self.assertEqual(result['rq_evidence'],revised['rq_evidence'])
        self.assertEqual(revised['sections']['RQ2']['status'],'approved')
        self.assertEqual(revised['sections']['RQ3'],result['sections']['RQ3'])

    def test_restart_after_checkpoint_does_not_repeat_search(self):
        from backend.paperagent.advanced_review import AdvancedReview
        async def stop(*args,**kwargs):
            raise RuntimeError('injected interruption')
        with patch.object(AdvancedReview,'critique',stop):
            run=self.initial(status='failed')
        self.start()
        with patch.object(DemoSearch,'search',side_effect=AssertionError('unexpected search')) as lookup:
            self.post('/api/runs/'+run['id']+'/resume')
            revised=self.wait(run['id'])['result']
            lookup.assert_not_called()
        self.assertEqual(revised['sections']['RQ3']['status'],'revised')

    def test_demo_never_uses_configured_provider(self):
        def forbidden(rid):
            raise AssertionError('offline test contacted configured service')
        self.service.llm_factory=forbidden
        self.service.search=None
        self.assertTrue(self.initial()['result']['demo'])

    def test_online_route_with_injected_sources_and_model(self):
        # Exercise the non-demo path without any HTTP calls or credentials.
        self.config=replace(self.config,api_key="test-key")
        self.start()
        self.service.search=DemoSearch()
        self.service.llm_factory=lambda rid:DemoModel()
        rid=self.post('/api/runs',topic=TOPIC,mode='review',advanced_review=True,
                      sources=['crossref'],agentic_search=True)
        path='/api/runs/'+rid
        self.wait(rid,'awaiting_library')
        self.post(path+'/library')
        self.wait(rid,'awaiting_rq')
        self.post(path+'/confirm-rq',questions=QUESTIONS)
        run=self.wait(rid)
        self.assertFalse(run['result']['demo'])
        self.assertEqual(run['result']['sections']['RQ3']['status'],'revised')
        self.assertTrue(run['usage']['active_ms']>0)
        self.assertEqual(run['model_calls'],0)

