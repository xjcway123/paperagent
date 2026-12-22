import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from backend.paperagent.models import Paper
from backend.paperagent.store import Store
from backend.paperagent.research_harness import ALLOWED, ResearchHarness, fixed_first


class HarnessTest(unittest.IsolatedAsyncioTestCase):
    async def test_fixed_first_screens_and_obeys_escalation_quota(self):
        from unittest.mock import AsyncMock, patch
        abstract='This benchmark measures retrieval precision on sampled queries.'
        relevant=Paper(title='Precision benchmark',doi='10.1/precision',abstract=abstract).model_dump()
        irrelevant=Paper(title='Bread recipes',doi='10.1/bread',abstract='A recipe for bread.').model_dump()
        row={'paper_id':'C1','summary':'检索精确率基准','quote':abstract}
        query={'question':'Does the benchmark measure recall and precision?','query':'retrieval precision'}
        with tempfile.TemporaryDirectory() as folder:
            store=Store(Path(folder))
            search=AsyncMock()
            search.search.return_value=([relevant,irrelevant],[{'source':'arxiv','status':'succeeded','rows':2}])
            ask=AsyncMock(return_value={'accepted':[row],'critical_gap':True,
                'coverage':{'complete':False,'gaps':['缺少召回率证据'],'rows':[row]}})
            pipe=SimpleNamespace(rid=store.create({'mode':'review'}),store=store,ask=ask,search=search)
            with patch.object(ResearchHarness,'run',new=AsyncMock(return_value=([],[],{'plan':[],'calls':[],'status':'completed'}))) as runner:
                records,_,trace=await fixed_first(pipe,'RQ1',query,[],['arxiv'],allow_escalation=False)
                self.assertEqual([p['title'] for p in records],['Precision benchmark'])
                self.assertEqual(trace['calls'][1]['rejected_papers'],['Bread recipes'])
                self.assertFalse(trace['escalated'])
                runner.assert_not_awaited()
                _,_,escalated=await fixed_first(pipe,'RQ1',query,[],['arxiv'],allow_escalation=True)
                self.assertTrue(escalated['escalated'])
                runner.assert_awaited_once()
                search.search.assert_awaited_once()

    async def test_sufficient_grounded_library_skips_search_and_sdk(self):
        abstract='Precision measures how many retrieved items are relevant.'
        papers=[Paper(id=f'P{i}',title='Retrieval precision evaluation',abstract=abstract).model_dump()
                for i in (1,2)]
        async def assess(instruction,payload,schema):
            return {'complete':True,'gaps':[],'rows':[
                {'paper_id':p['id'],'summary':'精确率衡量检索项的相关性','quote':abstract} for p in papers]}
        with tempfile.TemporaryDirectory() as folder:
            store=Store(Path(folder))
            pipe=SimpleNamespace(rid=store.create({'mode':'review'}),store=store,ask=assess)
            records, sources, trace=await ResearchHarness(pipe,'RQ1',
                {'question':'How is retrieval precision evaluated?', 'query':'retrieval precision'},
                papers,['arxiv']).run()
            self.assertEqual((records,sources),([],[]))
            self.assertTrue(trace['coverage']['complete'])
            self.assertEqual(len(trace['coverage']['rows']),2)
            self.assertEqual([c['tool'] for c in trace['calls']],['assess_library'])

    async def test_real_sdk_tool_routing_budget_and_task_memory(self):
        queries = []
        calls = [
            [('read_research_memory', {})],
            [('save_search_plan', {'steps':['Search evaluation benchmarks']})],
            [('search_papers', {'query':q}) for q in ('benchmark alpha','benchmark beta','benchmark gamma')],
            [],
        ]
        class Client:
            async def chat(self, messages, tools=None):
                assert {tool['function']['name'] for tool in tools} == ALLOWED
                if messages[-1]['role']=='tool':
                    assert messages[-1]['tool_call_id']
                actions=calls.pop(0)
                return {'content':'Done' if not actions else None,'tool_calls':[
                    {'id':f'call_{len(calls)}_{i}', 'function':{'name':name,'arguments':json.dumps(args)}}
                    for i,(name,args) in enumerate(actions)]}

        class Search:
            async def search(self, query, sources, limit):
                queries.append(query)
                assert sources==['arxiv'] and limit==2
                return [
                    Paper(title=query,doi='10.1/'+query.replace(' ','-'),abstract='An evaluation benchmark.').model_dump(),
                    Paper(title='Unrelated recipe',doi='10.1/recipe',abstract='A guide to baking bread.').model_dump(),
                ], [{'source':'arxiv','status':'succeeded','rows':2}]

        with tempfile.TemporaryDirectory() as folder:
            store=Store(Path(folder))
            rid=store.create({'mode':'review','topic':'benchmarks'})
            async def screen(instruction,payload,schema):
                return {'rows':[{'paper_id':'C1','summary':'涉及评价基准','quote':'An evaluation benchmark.'}]}
            pipe=SimpleNamespace(rid=rid,store=store,llm=Client(),search=Search(),ask=screen)
            question={'question':'Which benchmarks were evaluated?', 'query':'benchmark evaluation'}
            records, _, trace=await ResearchHarness(pipe,'RQ1',question,[],['arxiv']).run()
            self.assertEqual(len(queries),2)
            self.assertEqual(len(records),2)
            self.assertTrue(all(p['title']!='Unrelated recipe' for p in records))
            self.assertTrue(all('Unrelated recipe' in c['rejected_papers'] for c in trace['calls']
                                if c['tool']=='screen_candidates'))
            self.assertEqual(trace['status'],'completed')
            self.assertEqual(trace['plan'],['Search evaluation benchmarks'])
            resumed=await ResearchHarness(pipe,'RQ1',question,[],['arxiv']).run(retry=True)
            self.assertEqual(resumed[2],trace)
            self.assertEqual(len(queries),2)

