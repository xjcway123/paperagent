import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.paperagent.main import create_app
from backend.paperagent.service import RunService
from backend.paperagent.settings import Settings
from backend.paperagent.models import Paper


class ConfirmReviewTest(unittest.TestCase):
    def test_pauses_before_supplement_and_uses_edited_questions(self):
        calls = []
        limits = []
        abstract = 'The review categorizes retrieval quality measures.'
        class Search:
            async def search(self, query, sources, limit):
                calls.append(query)
                limits.append(limit)
                return [Paper(title='A Survey of Retrieval', doi='10.1/test', abstract=abstract).model_dump()], []
        attempts = []
        class Model:
            async def json(self, messages, schema):
                if schema.__name__ == 'EvidenceRows':
                    from backend.paperagent.llm import ModelError
                    attempts.append(messages[1]['content'])
                    if len(attempts)==2:raise ModelError('模拟RQ2失败')
                    return {'rows':[{'paper_id':'P1','summary':'评价指标分类','quote':abstract}]}
                return {
                    'SearchQueries': {'topic':'retrieval quality', 'review':'retrieval survey'},
                    'Cards': {'cards':[{'paper_id':'P1','summary':'检索评价指标的分类','quote':abstract}]},
                    'ReviewPlan': {'framework':'评价指标分类 [P1]', 'questions':[
                        {'question':'有哪些常见指标？','query':'metrics'},
                        {'question':'如何评估检索质量？','query':'retrieval evaluation'}]},
                    'EditedQueries': {'queries':['precision and recall']},
                }[schema.__name__]
            async def chat(self, messages):
                return {'content':'RQ1 指标分类 [P1]\nRQ2 检索评价 [P1]'}

        with tempfile.TemporaryDirectory() as folder:
            settings = replace(Settings(), data=Path(folder), api_key='mock')
            service = RunService(settings, search=Search(), llm_factory=lambda _: Model())
            with TestClient(create_app(settings, service), base_url='http://127.0.0.1',
                            headers={'X-PaperAgent':'local'}) as client:
                response = client.post('/api/runs', json={'mode':'review','topic':'检索质量研究','rq_count':2,'max_papers':20})
                self.assertEqual(response.status_code,202)
                path = '/api/runs/'+response.json()['id']
                def wait_for(*statuses):
                    for _ in range(100):
                        run = client.get(path).json()
                        if run['status'] in (*statuses, 'failed'):
                            return run
                        time.sleep(.03)
                    self.fail('Task did not reach its expected state')
                draft = wait_for('awaiting_rq')
                self.assertEqual(draft['status'],'awaiting_rq',draft.get('error'))
                self.assertEqual(calls,['retrieval quality','retrieval survey'])
                self.assertEqual(limits,[20,8])
                self.assertEqual(len(draft['result']['paper_summaries']),1)
                self.assertEqual(client.get(path+'/export/markdown').status_code,409)
                self.assertEqual(client.post(path+'/confirm-rq',json={'questions':['测试问题只有一个']}).status_code,400)
                edited = ['精确率和召回率如何比较？','如何评估检索质量？']
                self.assertEqual(client.post(path+'/confirm-rq',json={'questions':edited}).status_code,202)
                final = wait_for('needs_review')
                self.assertEqual(final['status'],'needs_review',final.get('error'))
                self.assertEqual(calls[2:],['precision and recall','retrieval evaluation'])
                self.assertEqual([q['question'] for q in final['result']['review_plan']['questions']],edited)
                self.assertEqual(client.post(path+'/confirm-rq',json={'questions':edited}).status_code,409)
                evidence=final['result']['rq_evidence']
                self.assertEqual(evidence['RQ1']['status'],'completed')
                self.assertEqual(evidence['RQ2']['status'],'failed')
                self.assertEqual(client.post(path+'/rq/RQ2/retry').status_code,202)
                retried=wait_for('needs_review')
                self.assertEqual(retried['result']['rq_evidence']['RQ1'],evidence['RQ1'])
                self.assertEqual(retried['result']['rq_evidence']['RQ2']['status'],'completed')
                self.assertEqual(len(attempts),3)
                self.assertEqual(calls[-1],'retrieval evaluation')

    def test_library_saves_additional_papers_before_five_questions_and_accepts_new_rq(self):
        questions = [{'question':f'How is retrieval metric {i} evaluated?', 'query':'retrieval metrics'}
                     for i in range(1, 6)]
        abstract = 'This paper describes the evaluation of retrieval quality.'
        class Search:
            async def search(self, query, sources, limit):
                identifier = 'more' if query == 'extra documents' else 'initial'
                return [Paper(title='Survey of Retrieval '+identifier, doi='10.1/'+identifier,
                              abstract=abstract).model_dump()], []
        class Model:
            async def json(self, messages, schema):
                return {
                    'SearchQueries': {'topic':'retrieval quality', 'review':'retrieval survey'},
                    'Cards': {'cards':[]},
                    'ReviewPlan': {'framework':'评价指标 [P1]', 'questions':questions},
                    'EditedQueries': {'queries':['additional evaluation']},
                    'EvidenceRows': {'rows':[{'paper_id':'P1','summary':'评价检索质量','quote':abstract}]},
                }[schema.__name__]
            async def chat(self, messages):
                return {'content':'如何评价检索质量？'}

        with tempfile.TemporaryDirectory() as folder:
            settings = replace(Settings(), data=Path(folder), api_key='mock')
            service = RunService(settings, search=Search(), llm_factory=lambda _: Model())
            with TestClient(create_app(settings, service), base_url='http://127.0.0.1',
                            headers={'X-PaperAgent':'local'}) as client:
                response=client.post('/api/runs',json={'mode':'review','topic':'retrieval metrics','library_first':True})
                path='/api/runs/'+response.json()['id']
                def wait_for(status):
                    for _ in range(100):
                        run=client.get(path).json()
                        if run['status'] in (status,'failed'):
                            self.assertEqual(run['status'],status,run.get('error'))
                            return run['result']
                        time.sleep(.03)
                    self.fail(f'Expected {status}')
                first=wait_for('awaiting_library')
                self.assertEqual(len(first['papers']),1)
                self.assertEqual(first['papers'][0]['abstract'],abstract)
                self.assertEqual(client.post(path+'/library',json={'query':'extra documents'}).status_code,202)
                self.assertEqual(len(wait_for('awaiting_library')['papers']),2)
                self.assertEqual(client.post(path+'/library',json={}).status_code,202)
                self.assertEqual(len(wait_for('awaiting_rq')['review_plan']['questions']),5)
                self.assertEqual(client.post(path+'/polish-rq',json={'question':'How is quality evaluated?'}).json()['question'],'如何评价检索质量？')
                approved=[q['question'] for q in questions]+['How robust are the reported metrics?']
                self.assertEqual(client.post(path+'/confirm-rq',json={'questions':approved}).status_code,202)
                final=wait_for('needs_review')
                self.assertEqual(len(final['rq_evidence']),6)
                self.assertIn('## 总体汇总',final['report_markdown'])


