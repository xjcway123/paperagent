"""Offline fixed, replanned and failing workers. No retrieval or model network."""
import asyncio
import itertools
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend.paperagent.models import Paper
from backend.paperagent.store import Store
from backend.paperagent.research_harness import ResearchHarness
from backend.paperagent.review_scheduler import schedule, select_candidates


def paper(title, aspect):
    return Paper(title=title, abstract=f'The study reports {aspect}.', doi='10.9999/'+title).model_dump()


def success():
    return [{'source':'arxiv','status':'succeeded','rows':1}]


A, B, C = paper('A','precision'),paper('B','precision'),paper('C','recall')


class SchedulerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        store = Store(Path(folder.name))
        self.request = {'sources':['arxiv'], 'agentic_search':True}
        self.pipe = SimpleNamespace(search=self, ask=self.assess, store=store,
                                    rid=store.create(self.request))
        self.questions = [{'query':f'term {n}', 'question':str(n)} for n in range(1,6)]
        self.running = self.peak = 0
        self.initial = [A,B]
        self.broken = ''
        self.extra = C
        self.calls = []
        self.needs = ['precision','recall']

    async def search(self, query, sources, limit):
        self.running += 1
        self.peak = max(self.peak,self.running)
        try:
            await asyncio.sleep(.01)
            if query == self.broken:
                raise TimeoutError('must not be persisted')
            return self.initial, success()
        finally:
            self.running -= 1

    async def assess(self,instruction,payload,schema):
        self.assertEqual(schema.__name__, 'ReviewAssessment')
        rows = []
        for p in payload['papers']:
            for aspect in self.needs:
                if aspect in p['abstract']:
                    rows.append({'paper_id':p['id'],'aspect':aspect,
                                 'summary':aspect,'quote':p['abstract']})
        return {'aspects':self.needs,'priority':int(payload['question']),
                'next_query':'find '+','.join(a for a in self.needs if a not in [r['aspect'] for r in rows]),
                'rows':rows}

    async def process(self, count=1, ids=None):
        async def run(harness):
            self.calls.append((harness.rq,harness.question['query']))
            result = self.extra.pop(0) if isinstance(self.extra,list) else self.extra
            return [result],success(),{'plan':[],'calls':[],'status':'completed'}
        with patch.object(ResearchHarness,'run',new=run):
            return await schedule(self.pipe,self.questions[:count],[],self.request,active_ids=ids)

    async def test_bounded_parallel_priority_and_retry_slots(self):
        self.broken='term 2'
        output=await self.process(5)
        self.assertEqual(self.peak,3)
        self.assertEqual(list(output), ['RQ1','RQ2','RQ3','RQ4','RQ5'])
        self.assertEqual({rq for rq,_ in self.calls},{'RQ4','RQ5'})
        self.assertEqual(output['RQ1'][2]['stop_reason'],'slot_limit')
        self.assertEqual(output['RQ2'][2]['stop_reason'],'worker_timeout')
        self.assertNotIn('must not be persisted',str(output))
        self.broken=''
        recovered=await self.process(5,{'RQ2'})
        self.assertEqual(list(recovered),['RQ2'])
        self.assertEqual(recovered['RQ2'][2]['stop_reason'],'slot_limit')
        self.assertEqual(len(self.calls),2)

    async def test_reassess_selects_only_gap_filler_in_all_orders(self):
        for order in itertools.permutations([A,B,C]):
            self.initial = order[:2]
            self.extra = order[-1]
            selected,_,trace=(await self.process())['RQ1']
            self.assertEqual(trace['stop_reason'],'covered',order)
            self.assertEqual(len(selected),2)
            self.assertIn('C',[p['title'] for p in selected])
            self.assertEqual(trace['rounds'],int(order[-1] == C))

    async def test_unsupported_candidate_does_not_evict_real_evidence(self):
        self.extra=paper('Noise','no evidence')
        selected,_,trace=(await self.process())['RQ1']
        self.assertEqual([p['title'] for p in selected],['A','B'])
        self.assertEqual(trace['gaps'],['recall'])
        self.assertEqual(trace['rounds'],1)
        self.assertEqual(trace['stop_reason'],'no_progress')

    async def test_replanning_hard_limit(self):
        self.needs += ['cost','latency']
        self.extra=[C,paper('D','precision and cost')]
        selected,_,trace=(await self.process())['RQ1']
        self.assertEqual(trace['gaps'],['latency'])
        self.assertEqual([p['title'] for p in selected],['C','D'])
        self.assertEqual(trace['stop_reason'],'round_limit')
        self.assertEqual(len(self.calls),2)
        self.assertNotEqual(self.calls[0],self.calls[1])

    async def test_disabling_agent_prevents_escalation(self):
        self.request['agentic_search']=False
        trace=(await self.process())['RQ1'][2]
        self.assertEqual(trace['stop_reason'],'agent_disabled')
        self.assertEqual(self.calls,[])

    async def test_duplicate_is_a_terminal_condition(self):
        self.extra=A
        trace=(await self.process())['RQ1'][2]
        self.assertEqual(trace['stop_reason'],'no_new_paper')
        self.assertEqual(len(self.calls),1)

    async def test_sdk_blocks_repeated_search_and_reassesses_result(self):
        # Drive the real SDK with a scripted model; no network or provider credentials.
        queries = []
        class Search:
            async def search(self,query,sources,limit):
                queries.append(query)
                return ([A,B] if query == 'term 1' else [C]), success()

        responses = [
            [('save_search_plan', '{"steps":["Find recall evidence"]}')],
            [('search_papers','{"query":"term 1"}'), ('search_papers','{"query":"recall"}')],
            []
        ]
        class Client:
            async def chat(self,messages,tools=None):
                calls=responses.pop(0)
                return {'content':None if calls else 'Done','tool_calls':[
                    {'id':f'call_{len(responses)}_{index}',
                     'function':{'name':name,'arguments':args}}
                    for index,(name,args) in enumerate(calls)]}

        async def respond(instruction,payload,schema):
            if schema.__name__=='Screening':
                return {'rows':[{'paper_id':'C1','summary':'recall','quote':C['abstract']}]}
            return await self.assess(instruction,payload,schema)

        self.pipe.search=Search()
        self.pipe.llm=Client()
        self.pipe.ask=respond
        selected,_,trace=(await schedule(self.pipe,self.questions[:1],[],self.request))['RQ1']
        self.assertEqual(queries,['term 1','recall'])
        self.assertEqual([p['title'] for p in selected],['A','C'])
        self.assertEqual(trace['stop_reason'],'covered')
        self.assertTrue(any(call.get('status')=='duplicate' for call in trace['calls']))

    def test_legacy_gap_marker_survives_ranking_only(self):
        rows=select_candidates([A,B,{**C,'_supplement':True}])
        self.assertEqual([p['title'] for p in rows],['A','C'])
        self.assertNotIn('_supplement', rows[1])

