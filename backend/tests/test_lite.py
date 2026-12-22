import asyncio
import json
import unittest
from unittest.mock import AsyncMock, patch
from backend.tests import test_advanced_review as base
from backend.paperagent.lite_runtime import AgentLoop
from backend.paperagent.llm import ModelError


class LiteReview(base.ReviewIntegration):
    def post(self,path,**payload):
        if path=='/api/runs':
            payload['runtime']='lite'
        return super().post(path,**payload)

    def test_independent_and_real_loop(self):
        with patch('backend.paperagent.advanced_review.AdvancedReview.graph',side_effect=AssertionError), \
             patch('deepagents.create_deep_agent',side_effect=AssertionError):
            run=self.initial()
        events=self.service.store.events(run['id'])
        names={e['detail']['name'] for e in events if e['kind']=='lite_tool_end'}
        self.assertEqual(names,{'search_papers','save_search_plan'})
        self.assertEqual(run['input']['runtime'],'lite')

    def test_initialize_resumes_existing_evidence_stage(self):
        from backend.paperagent.advanced_review import AdvancedReview
        from backend.paperagent.lite_runtime import ReviewRunner
        run=self.initial()
        pipe=AdvancedReview(self.config,self.service.store,None,run['id'])
        runner=ReviewRunner(pipe)
        saved=self.service.store.cached(runner.key,max_age=None)
        for field in ('result','sections','rq_evidence'):
            saved['state'].pop(field,None)
        self.service.store.cache(runner.key,saved)
        with patch.object(pipe,'collect',side_effect=AssertionError('should not restart')):
            output=asyncio.run(runner.execute(run['input'],retry=''))
        self.assertEqual(output['result']['cited_paper_ids'],run['result']['cited_paper_ids'])

    def test_invalid_runtime(self):
        for kind in ('lite','missing'):
            response=self.client.post('/api/runs',json={'mode':'demo','topic':'test','runtime':kind})
            self.assertIn(response.status_code,(400,422))


def call(name='search_papers',args=None,ident='1'):
    return {'type':'function','id':ident,'function':{'name':name,'arguments':json.dumps(
        {'query':'precision'} if args is None else args)}}


class LoopTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model=AsyncMock()
        self.calls=[]
        async def search_papers(query):
            self.calls.append(query)
            return 'result'
        self.tools=[search_papers]

    async def test_batch_validated_before_side_effects(self):
        for bad in (call('other',ident='2'),call(args={'query':4},ident='2'),call(),
                    call(args={'query':'https://x'},ident='2'),call(args={'extra':3},ident='2')):
            self.model.chat.return_value={'tool_calls':[call(),bad]}
            with self.assertRaises(ModelError):
                await AgentLoop(self.model,self.tools,2).run('s','q')
        self.assertFalse(self.calls)

    async def test_hooks_steer(self):
        def after(name,result):
            loop.steer('new user constraint')
            return 'checked'
        loop=AgentLoop(self.model,self.tools,2,after=after)
        self.model.chat.side_effect=[{'tool_calls':[call()]},{'content':'ok'}]
        self.assertEqual(await loop.run('s','q'),'ok')
        history=self.model.chat.call_args.args[0]
        self.assertEqual(history[-1]['content'],'new user constraint')
        self.assertEqual(history[-2],{'role':'tool','content':'checked','tool_call_id':'1'})

    async def test_hook_block(self):
        self.model.chat.return_value={'tool_calls':[call()]}
        with self.assertRaises(ModelError):
            await AgentLoop(self.model,self.tools,2,before=lambda *_:False).run('s','q')
        self.assertFalse(self.calls)

    async def test_budgets(self):
        self.model.chat.return_value={'tool_calls':[call()]}
        with self.assertRaisesRegex(ModelError,'上限'):
            await AgentLoop(self.model,self.tools,1).run('s','q')
        self.assertEqual(self.model.chat.await_count,1)
        loop=AgentLoop(self.model,self.tools,2,context_chars=120)
        old=[{'role':'assistant','content':'a'*200},{'role':'tool','content':'x'}]
        last=[{'role':'user','content':'q'}]
        self.assertEqual(loop.context([], [old,last]),last)
        with self.assertRaises(ModelError):
            loop.context([],[old])

    async def test_timeout(self):
        async def search_papers(query):
            await asyncio.sleep(3)
        self.model.chat.return_value={'tool_calls':[call()]}
        with self.assertRaisesRegex(ModelError,'超时'):
            await AgentLoop(self.model,[search_papers],2,timeout=.01).run('s','q')


