import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace
import httpx
from backend.paperagent.local_ops import excerpt, metrics
from backend.paperagent.sources import AcademicSearch
from backend.paperagent.mcp_search import server
from backend.paperagent.store import Store
from backend.paperagent.research_harness import fixed_first
from backend.paperagent.main import create_app
from backend.paperagent.settings import Settings
from fastapi.testclient import TestClient

class Local(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store=Store(Path(folder.name))
        self.rid=self.store.create({'topic':'sensitive'})

    def test_excerpt(self):
        text="unrelated. "*180+"precision 87.3% in 2023"
        sample=excerpt(text,"precision",90)
        self.assertIn('87.3%',sample)
        self.assertIn(sample,text)
        self.assertLessEqual(len(sample),90)

    async def test_transient(self):
        calls=[]
        def handler(req):
            calls.append(1)
            if len(calls)==1:
                raise httpx.ReadTimeout('timeout')
            return httpx.Response(200,json={'message':{'items':[]}})
        search=AcademicSearch(self.store,httpx.MockTransport(handler))
        with patch('backend.paperagent.sources.asyncio.sleep',new=AsyncMock()):
            _,status=await search.search('precision',['crossref'],2)
        self.assertEqual(status[0]['status'],'succeeded')
        self.assertEqual(len(calls),2)

    async def test_failed_snapshot(self):
        search=AsyncMock()
        search.search.side_effect=[([],[{'source':'arxiv','status':s}]) for s in ('failed','succeeded')]
        pipe=SimpleNamespace(store=self.store,rid=self.rid,search=search,
             ask=AsyncMock(return_value=dict(accepted=[],coverage=dict(rows=[],complete=False,gaps=['missing']),critical_gap=False)))
        for s in ('partial','completed','completed'):
            _,_,trace=await fixed_first(pipe,'RQ1',{'query':'precision','question':'precision?'},[],['arxiv'],allow_escalation=False)
            self.assertEqual(trace['status'],s)
        self.assertEqual(search.search.await_count,2)

    async def test_mcp(self):
        search=AsyncMock()
        search.search.return_value=([{'title':'Title','internal':'secret'}],[{'status':'succeeded'}])
        app=server(search,2)
        self.assertEqual([t.name for t in await app.list_tools()],['search_papers'])
        result=await app.call_tool('search_papers',{'query':'precision'})
        self.assertIn('Title',str(result))
        self.assertNotIn('secret',str(result))
        for args in ({'query':' PRECISION '},{'query':'https://bad'},{'query':'abc','source':'other'}):
            with self.assertRaises(Exception):
                await app.call_tool('search_papers',args)
        await app.call_tool('search_papers',{'query':'recall'})
        with self.assertRaises(Exception):
            await app.call_tool('search_papers',{'query':'budget'})
        self.assertEqual(search.search.await_count,2)

    def test_metrics(self):
        for i in range(201):
            self.store.event(self.rid,'rq','research_tool',{'tool':'search_papers','elapsed_ms':i,
                'query':'sensitive','sources':[{'status':'succeeded'}]})
        with TestClient(create_app(Settings(data=self.store.data)),base_url='http://localhost') as client:
            data=client.get('/api/runs/'+self.rid+'/metrics').json()
            self.assertNotIn('sensitive',json.dumps(data))
            self.assertEqual(data['latency_ms']['search'],{'n':201,'p50':100,'p95':190})
            self.assertEqual(data['outcomes']['search_ok'],201)

    def test_skill_scope(self):
        from backend.paperagent.skills import load
        self.assertIn("最多2次",load("plan").format(limit=2))
        with self.assertRaises(ValueError):
            load('../other')

    async def test_stdio(self):
        import sys
        from mcp import ClientSession,StdioServerParameters
        from mcp.client.stdio import stdio_client
        params=StdioServerParameters(command=sys.executable,args=['-m','backend.paperagent.mcp_search'])
        async with stdio_client(params) as (read,write):
            async with ClientSession(read,write) as client:
                await client.initialize()
                self.assertEqual([t.name for t in (await client.list_tools()).tools],['search_papers'])
                self.assertTrue((await client.call_tool('search_papers',{'query':'x'})).isError)

    async def test_assessment_recovery(self):
        search=AsyncMock()
        search.search.return_value=([],[{'source':'crossref','status':'succeeded'}])
        ask=AsyncMock(side_effect=[ValueError('invalid'),dict(accepted=[],coverage=dict(rows=[],complete=False,gaps=[]),critical_gap=False)])
        pipe=SimpleNamespace(store=self.store,rid=self.rid,search=search,ask=ask)
        for s in ('partial','completed'):
            _,_,trace=await fixed_first(pipe,'RQ1',{'query':'precision','question':'precision?'},[],['crossref'],allow_escalation=False)
            self.assertEqual(trace['status'],s)
        self.assertEqual(ask.await_count,2)

