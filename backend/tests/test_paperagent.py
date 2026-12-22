import asyncio,copy,json,tempfile,unittest,sys
from dataclasses import replace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import httpx
from fastapi.testclient import TestClient
from paperagent.settings import Settings
from paperagent.store import Store
from paperagent.service import RunService
from paperagent.main import create_app
from paperagent.models import RunInput,Paper
from paperagent.sources import AcademicSearch,deduplicate,demo_papers,parse_arxiv,parse_crossref
from paperagent.retrieval import retrieve,extract_pdf
from paperagent.workflow import cite_check,Pipeline
from paperagent.llm import DeepSeek,ModelError

class FakeSearch:
    def __init__(self):self.calls=0
    async def search(self,query,sources,limit):
        self.calls+=1;papers=demo_papers(3)
        for p in papers:p.update(source='test_source',sources=['test_source'],verification='source_metadata')
        return papers,[{'source':'arxiv','query':query,'status':'succeeded','rows':3}]
    async def verify(self,paper):return 'verified'

class ModelStub:
    """Protocol stub, NOT a real model. Used to validate graph/control invariants."""
    def __init__(self,bad_citation=False,fail_reader=False):self.bad=bad_citation;self.fail_reader=fail_reader;self.writes=0
    async def chat(self,messages,tools=None,json_mode=False):
        if tools:return {'role':'assistant','content':None,'tool_calls':[{'id':'test_call_1','type':'function','function':{'name':'search_papers','arguments':json.dumps({'query':'retrieval augmented generation','sources':['arxiv']})}}]}
        self.writes+=1
        return {'role':'assistant','content':'## 研究概览\n证据显示检索与生成可以结合 [P99]。' if self.bad else '## 研究概览\n检索与生成结合的示例，证据仅为摘要 [P1]。'}
    async def json(self,messages,schema):
        if schema.__name__=='ReadingOutput':
            if self.fail_reader:raise ModelError('模拟读取失败')
            return {'cards':[{'paper_id':'P1','key_points':['仅摘要支持的概述'],'limitations':['未阅读全文'],'evidence_ids':['P1:A1']}]}
        return {'needs_revision':self.bad,'issues':['引用不存在'] if self.bad else []}

class Tests(unittest.TestCase):
    def test_strong_identifier_merge_does_not_merge_weak_titles(self):
        one=Paper(title='A study',doi='10.1/ABC',sources=['crossref']).model_dump()
        two=Paper(title='A study',doi='10.1/abc',sources=['other']).model_dump()
        three=Paper(title='A study',doi='10.2/def',sources=['other']).model_dump()
        values=deduplicate([one,two,three],10)
        self.assertEqual(len(values),2);self.assertEqual(values[0]['sources'],['crossref','other'])
        self.assertIn('same_title_without_matching_identifier',values[1]['conflicts'])
    def test_arxiv_doi_alias_and_version_merge(self):
        a=Paper(title='A',arxiv_id='2005.11401v2').model_dump()
        b=Paper(title='A',doi='10.48550/arXiv.2005.11401').model_dump()
        self.assertEqual(len(deduplicate([a,b],8)),1)
    def test_invalid_and_grouped_citation_detected(self):
        self.assertTrue(cite_check('错误 [P1, P99]',{'P1'}))
        self.assertFalse(cite_check('正确 [P1]',{'P1'}))
        self.assertTrue(cite_check('无引用',{'P1'}))
    def test_parse_arxiv_and_crossref(self):
        xml='<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2005.11401v1</id><title>A paper</title><summary>text</summary><published>2020-05-22</published><author><name>A Author</name></author></entry></feed>'
        self.assertEqual(parse_arxiv(xml)[0]['arxiv_id'],'2005.11401')
        cr=parse_crossref([{'title':['Title'],'DOI':'10.1/a','abstract':'<jats:p>Evidence</jats:p>','issued':{'date-parts':[[2020]]}}])[0]
        self.assertEqual(cr['abstract'],'Evidence');self.assertEqual(cr['year'],2020)
    def test_retrieval_lexical_ranking_and_no_match(self):
        chunks=[{'text':'retrieval augmented generation','page':2},{'text':'unrelated cooking recipes','page':9}]
        self.assertEqual(retrieve('retrieval',chunks)[0]['page'],2)
        self.assertEqual(retrieve('quantum',chunks),[])
    def test_invalid_pdf_rejected(self):
        with self.assertRaises(ValueError):extract_pdf(b'not a PDF')
    def test_uploaded_pdf_preserves_page_chunks(self):
        path=Path(__file__).resolve().parents[2]/'examples/local_excerpt_demo.pdf'
        pages,chunks=extract_pdf(path.read_bytes())
        self.assertEqual(pages,2);self.assertEqual({c['page'] for c in chunks},{1,2})
        self.assertIn('Synthetic',chunks[0]['text'])
    def test_store_budget_persists(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=Store(Path(tmp));rid=store.create(RunInput(topic='test topic').model_dump())
            store.use_model(rid,1)
            with self.assertRaises(ValueError):Store(Path(tmp)).use_model(rid,1)

class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.settings=replace(Settings(),data=Path(self.tmp.name),api_key="test-key")
    async def asyncTearDown(self):self.tmp.cleanup()
    async def test_demo_has_no_source_or_model_calls(self):
        search=FakeSearch();model=ModelStub();service=RunService(self.settings,search,llm_factory=lambda _:model)
        rid=service.store.create(RunInput(topic='demo topic').model_dump());await service.execute(rid)
        run=service.store.get(rid)
        self.assertEqual(run['status'],'needs_review');self.assertTrue(run['result']['demo'])
        self.assertEqual(search.calls,0);self.assertEqual(model.writes,0)
        self.assertEqual(run['model_calls'],0);self.assertTrue((Path(self.tmp.name)/'checkpoints.sqlite3').exists())
    async def test_mocked_model_tool_loop_and_report(self):
        service=RunService(self.settings,FakeSearch(),llm_factory=lambda _:ModelStub())
        req=RunInput(topic='research topic',mode='deepseek',sources=['arxiv']).model_dump()
        rid=service.store.create(req);await service.execute(rid);run=service.store.get(rid)
        self.assertEqual(run['status'],'completed');self.assertIn('[P1]',run['result']['report_markdown'])
        self.assertEqual(run['result']['papers'][0]['verification'],'verified')
    async def test_invalid_citation_stops_after_one_revision(self):
        model=ModelStub(bad_citation=True);service=RunService(self.settings,FakeSearch(),llm_factory=lambda _:model)
        rid=service.store.create(RunInput(topic='research topic',mode='deepseek',sources=['arxiv']).model_dump())
        await service.execute(rid);run=service.store.get(rid)
        self.assertEqual(run['status'],'failed');self.assertIsNone(run['result']);self.assertEqual(model.writes,2)
    async def test_failure_checkpoint_can_resume(self):
        failing=ModelStub(fail_reader=True);good=ModelStub();service=RunService(self.settings,FakeSearch(),llm_factory=lambda _:failing)
        rid=service.store.create(RunInput(topic='research topic',mode='deepseek',sources=['arxiv']).model_dump())
        await service.execute(rid);self.assertEqual(service.store.get(rid)['status'],'failed')
        service.llm_factory=lambda _:good;await service.execute(rid,resume=True)
        self.assertEqual(service.store.get(rid)['status'],'completed')
    async def test_pdf_content_not_sent_without_consent(self):
        model=ModelStub();service=RunService(self.settings,FakeSearch(),llm_factory=lambda _:model)
        doc=service.store.add_document('local.pdf',1,[{'page':1,'text':'PRIVATE_DOCUMENT_TEXT retrieval'}],b'%PDF-test')
        rid=service.store.create(RunInput(topic='retrieval topic',mode='deepseek',sources=['arxiv'],document_ids=[doc['id']],allow_full_text=False).model_dump())
        await service.execute(rid);report=service.store.get(rid)['result']
        self.assertNotIn('PRIVATE_DOCUMENT_TEXT',json.dumps(report));self.assertTrue(any('未授权' in s for s in report['warnings']))
    async def test_reject_unknown_model_tool(self):
        class Bad(ModelStub):
            async def chat(self,*a,**kw):return {'tool_calls':[{'id':'1','function':{'name':'execute_shell','arguments':'{}'}}]}
        service=RunService(self.settings,FakeSearch(),llm_factory=lambda _:Bad())
        rid=service.store.create(RunInput(topic='test topic',mode='deepseek').model_dump());await service.execute(rid)
        self.assertEqual(service.store.get(rid)['status'],'failed')
    async def test_deepseek_protocol_uses_tools_and_keeps_key_out_of_data(self):
        captured=[]
        def handler(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200,json={'choices':[{'message':{'role':'assistant','content':'ok'},'finish_reason':'stop'}], 'usage':{'total_tokens':4}})
        store=Store(self.settings.data);rid=store.create(RunInput(topic='test topic').model_dump())
        model=DeepSeek(self.settings,store,rid,httpx.MockTransport(handler))
        await model.chat([{'role':'user','content':'hi'}],tools=[{'type':'function','function':{'name':'test'}}])
        self.assertIn('tools',captured[0]);self.assertEqual(captured[0]['thinking'],{'type':'disabled'})
        self.assertNotIn(self.settings.api_key,json.dumps(store.get(rid)))
    async def test_partial_source_failure_is_recorded(self):
        def handler(request):
            if request.url.host=='export.arxiv.org':return httpx.Response(403)
            return httpx.Response(200,json={'message':{'items':[{'DOI':'10.1/x','title':['Test'],'issued':{'date-parts':[[2020]]}}]}})
        search=AcademicSearch(Store(self.settings.data),httpx.MockTransport(handler))
        papers,status=await search.search('topic',['arxiv','crossref'],3)
        self.assertEqual(len(papers),1);self.assertEqual([s['status'] for s in status],['failed','succeeded'])
    async def test_same_title_with_wrong_identifier_is_not_verified(self):
        def handler(request):return httpx.Response(200,json={'message':{'DOI':'10.1/other','title':['Same title'],'issued':{'date-parts':[[2020]]}}})
        search=AcademicSearch(Store(self.settings.data),httpx.MockTransport(handler))
        paper=Paper(title='Same title',year=2020,doi='10.1/expected').model_dump()
        self.assertEqual(await search.verify(paper),'mismatch')
    async def test_cancel_before_task_starts_does_not_leave_queued_run(self):
        service=RunService(self.settings,FakeSearch(),llm_factory=lambda _:ModelStub())
        rid=service.store.create(RunInput(topic='test topic').model_dump());service.launch(rid)
        self.assertTrue(service.cancel(rid));await asyncio.sleep(.01)
        self.assertEqual(service.store.get(rid)['status'],'cancelled');await service.close()
    async def test_provider_auth_error_is_safe(self):
        store=Store(self.settings.data);rid=store.create(RunInput(topic='test topic').model_dump())
        model=DeepSeek(self.settings,store,rid,httpx.MockTransport(lambda _:httpx.Response(401,json={'error':'no'})))
        with self.assertRaises(ModelError) as ctx:await model.chat([{'role':'user','content':'test'}])
        self.assertNotIn(self.settings.api_key,str(ctx.exception));self.assertEqual(store.get(rid)['model_calls'],1)

class APITests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.settings=replace(Settings(),data=Path(self.tmp.name),api_key='')
        self.client=TestClient(create_app(self.settings),base_url='http://localhost');self.client.__enter__()
    def tearDown(self):self.client.__exit__(None,None,None);self.tmp.cleanup()
    def test_key_not_exposed_and_live_mode_requires_key(self):
        self.assertNotIn('api_key',self.client.get('/api/config').json())
        r=self.client.post('/api/runs',headers={'X-PaperAgent':'local'},json={'topic':'research topic','mode':'deepseek'})
        self.assertEqual(r.status_code,400)
    def test_cross_origin_and_missing_header_rejected(self):
        self.assertEqual(self.client.post('/api/runs',json={'topic':'research topic'}).status_code,403)
        self.assertEqual(self.client.get('/api/config',headers={'Origin':'https://malicious.example'}).status_code,403)
    def test_invalid_run_and_upload_rejected(self):
        self.assertEqual(self.client.get('/api/runs/../../secret').status_code,404)
        self.assertEqual(self.client.post('/api/documents',headers={'X-PaperAgent':'local'},files={'file':('x.pdf',b'not PDF')}).status_code,400)
    def test_completed_demo_export_and_sse(self):
        import time
        r=self.client.post('/api/runs',headers={'X-PaperAgent':'local'},json={'topic':'RAG and agents demo'})
        self.assertEqual(r.status_code,202);rid=r.json()['id']
        for _ in range(100):
            run=self.client.get('/api/runs/'+rid).json()
            if run['status'] in ('needs_review','completed','failed'):break
            time.sleep(.03)
        self.assertEqual(run['status'],'needs_review')
        for kind in ('markdown','json','bibtex','ris'):
            response=self.client.get('/api/runs/'+rid+'/export/'+kind);self.assertEqual(response.status_code,200)
        response=self.client.get('/api/runs/'+rid+'/events');self.assertIn('event: done',response.text)

if __name__=='__main__':unittest.main()
