import hashlib,json,tempfile,time,unittest
from pathlib import Path
from dataclasses import replace
import httpx
from fastapi.testclient import TestClient
from backend.paperagent.main import create_app
from backend.paperagent.service import RunService
from backend.paperagent.settings import Settings
from backend.paperagent.llm import DeepSeek,ModelError
from backend.paperagent.paper_flow import validate_plan,document_evidence,prune_plan
from backend.paperagent.slr_extract import ModelExtractor,normalize
from test_web_slr import synthetic_pdf

QUOTE='Synthetic neural translation evidence.'
def plan():
    bound={'value':QUOTE,'quote':QUOTE,'evidence_id':'REF:PAGE:1'}
    return {'suitable':True,'title':bound,'paper_kind':'empirical','kind_evidence':bound,
        'research_questions':[dict(bound,value='合成研究的问题',origin='inferred')],
        'methods':[dict(bound,value='合成研究方法')],'reported_selection_or_evaluation_rules':[],
        'search_query':'neural code translation'}

class ProtocolTests(unittest.TestCase):
    def test_bad_optional_fields_are_explicitly_rejected(self):
        value=plan();value['methods'][0]['quote']='Nonexistent source quote'
        cleaned,rejected=prune_plan(value,[{'id':'REF:PAGE:1','text':QUOTE}])
        self.assertEqual(cleaned['methods'],[])
        self.assertEqual(rejected[0]['field'],'methods')
        validate_plan(cleaned,[{'id':'REF:PAGE:1','text':QUOTE}])
    def test_declarative_objective_is_inferred_question(self):
        value=plan();value['research_questions'][0]['origin']='explicit'
        cleaned,_=prune_plan(value,[{'id':'REF:PAGE:1','text':QUOTE}])
        self.assertEqual(cleaned['research_questions'][0]['origin'],'inferred')
    def test_pdf_ligatures_and_line_wrap_are_normalized(self):
        self.assertEqual(normalize('ﬁne-tuning down-\nstream tasks'),'fine-tuning downstream tasks')
        self.assertIn('retrieval-augmented',normalize('retrieval-augmented'))
    def test_sampling_retains_spread_and_explicit_limits(self):
        pages=['x'*5000 for _ in range(100)];evidence=document_evidence(pages)
        self.assertLessEqual(len(evidence),24);self.assertLessEqual(sum(len(e['text']) for e in evidence),70000)
        self.assertEqual(evidence[0]['page'],1)
        # Budget must not silently drop the end of the paper.
        self.assertIn(100,[e['page'] for e in evidence])
    def test_protocol_cannot_invent_quote_or_suitable_document(self):
        evidence=[{'id':'REF:PAGE:1','text':QUOTE}]
        self.assertEqual(validate_plan(plan(),evidence)['paper_kind'],'empirical')
        bad=plan();bad['methods'][0]['quote']='Nonexistent source quote'
        with self.assertRaises(ValueError):validate_plan(bad,evidence)
        bad=plan();bad['suitable']=False
        with self.assertRaises(ModelError):validate_plan(bad,evidence)

class AdaptiveApiTests(unittest.TestCase):
    def test_other_pdf_protocol_progress_and_grounded_result(self):
        with tempfile.TemporaryDirectory() as folder:
            settings=replace(Settings(),data=Path(folder),api_key="test-key")
            class Search:
                async def search(self,*args):return [],[{'source':'arxiv','status':'succeeded','rows':0}]
            service=RunService(settings,search=Search())
            def respond(request):
                messages=json.loads(request.content)['messages']
                if 'suitable' in messages[0]['content']:value=plan()
                else:
                    source=json.loads(messages[1]['content'])['evidence'][0]
                    value={'facts':[{'dimension':'RQ1','value':QUOTE,'quote':QUOTE,'evidence_id':source['id']}]}
                return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(value)}}],
                    'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20}})
            service.llm_factory=lambda rid:DeepSeek(settings,service.store,rid,httpx.MockTransport(respond))
            with TestClient(create_app(settings,service),base_url='http://127.0.0.1') as client:
                h={'X-PaperAgent':'local'}
                doc=client.post('/api/documents',headers=h,files={'file':('other-study.pdf',synthetic_pdf())}).json()
                self.assertFalse(doc['slr_compatible'])
                body={'topic':'Other study','mode':'paper','document_ids':[doc['id']],'sources':['arxiv'],'allow_full_text':False}
                self.assertEqual(client.post('/api/runs',headers=h,json=body).status_code,400)
                body['allow_full_text']=True
                created=client.post('/api/runs',headers=h,json=body);self.assertEqual(created.status_code,202)
                rid=created.json()['id']
                for _ in range(200):
                    run=client.get('/api/runs/'+rid).json()
                    if run['status'] in ('needs_review','failed','completed'):break
                    time.sleep(.02)
                self.assertEqual(run['status'],'needs_review',run.get('error'))
                protocol=client.get('/api/runs/'+rid+'/protocol').json()
                self.assertTrue(protocol['adaptive']);self.assertEqual(protocol['paper_kind'],'empirical')
                self.assertEqual(len(protocol['research_questions']),1)
                self.assertEqual(protocol['research_questions'][0]['origin'],'inferred')
                self.assertNotIn('quality_threshold',protocol)
                self.assertFalse(run['result']['audit']['experiment_reproduced'])
                self.assertEqual(len(run['result']['model_extractions']),1)
                self.assertNotIn('synthetic-key',json.dumps(run))
                self.assertEqual(client.get('/api/runs/'+rid+'/export/json').status_code,200)

class RqTests(unittest.IsolatedAsyncioTestCase):
    async def test_first_node_failure_can_resume_with_budget_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            settings=replace(Settings(),data=Path(folder),api_key="test-key")
            class Search:
                async def search(self,*args):return [],[]
            service=RunService(settings,search=Search());blob=synthetic_pdf()
            doc=service.store.add_document('test.pdf',28,[],blob)
            uploads=settings.data/'uploads';uploads.mkdir();(uploads/(doc['id']+'.pdf')).write_bytes(blob)
            failed=[False]
            def respond(request):
                if not failed[0]:failed[0]=True;return httpx.Response(401)
                messages=json.loads(request.content)['messages']
                if 'suitable' in messages[0]['content']:value=plan()
                else:
                    e=json.loads(messages[1]['content'])['evidence'][0]
                    value={'facts':[{'dimension':'RQ1','value':QUOTE,'quote':QUOTE,'evidence_id':e['id']}]}
                return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(value)}}]})
            service.llm_factory=lambda rid:DeepSeek(settings,service.store,rid,httpx.MockTransport(respond))
            rid=service.store.create({'topic':'Test','mode':'paper','document_ids':[doc['id']],
                'max_papers':3,'sources':['arxiv'],'allow_full_text':True})
            await service.execute(rid)
            self.assertEqual(service.store.get(rid)['status'],'failed')
            self.assertEqual(service.store.get(rid)['model_calls'],1)
            await service.execute(rid,resume=True)
            result=service.store.get(rid)
            self.assertEqual(result['status'],'needs_review',result['error'])
            self.assertEqual(result['model_calls'],3)
    async def test_rq_not_in_paper_protocol_is_rejected(self):
        class Fake:
            async def json(self,*args):return {'facts':[{'dimension':'RQ8','value':QUOTE,'quote':QUOTE,'evidence_id':'E1'}]}
        with self.assertRaises(ModelError):
            await ModelExtractor(Fake()).extract({'id':'REF','title':'test'},[{'id':'E1','text':QUOTE}],[{'id':'RQ1'}],True)
