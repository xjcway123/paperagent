"""Regression tests for cumulative review budgets; no external requests."""
import asyncio
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, AsyncMock

import httpx

from backend.paperagent.llm import DeepSeek, ModelError
from backend.paperagent.service import active_budget
from backend.paperagent.settings import Settings
from backend.paperagent.store import Store
from backend.paperagent.topic_review import TopicReview


class ReviewBudgetTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name))
        self.req = dict(mode='review',advanced_review=True,offline_review=False,
                        max_papers=5, library_first=True, hybrid_search=True, agentic_search=True)
        self.rid = self.store.create(self.req)
        self.cfg = replace(Settings(),api_key='fake',data=Path(tmp.name),
                           review_max_calls=8,review_max_tokens=10)

    def test_config_and_other_modes(self):
        with patch.dict('os.environ',{'PAPERAGENT_MAX_MODEL_CALLS':'3'}):
            pipe = TopicReview(replace(self.cfg,max_model_calls=3),self.store,None,self.rid)
            self.assertEqual(pipe.settings.max_model_calls,3)
        pipe = TopicReview(self.cfg,self.store,None,self.rid)
        self.assertEqual(pipe.settings.max_model_calls,8)
        self.assertEqual(pipe.settings.task_token_limit,10)
        for flag in ({'offline_review':True},{'advanced_review':False}):
            rid = self.store.create({**self.req,**flag})
            self.assertIsNone(TopicReview(self.cfg,self.store,None,rid).settings.task_token_limit)

    async def test_truncated_usage_stops_following_requests_across_restarts(self):
        def reply(req):
            return httpx.Response(200,json={'usage':{'prompt_tokens':11,'completion_tokens':10},
                                           'choices':[{'finish_reason':'length'}]})
        pipe = TopicReview(self.cfg,self.store,None,self.rid)
        model=DeepSeek(pipe.settings,self.store,self.rid,httpx.MockTransport(reply))
        with self.assertRaises(ModelError):
            await model.chat([])
        other=Store(self.cfg.data)
        with self.assertRaisesRegex(ValueError,'TOKEN_BUDGET_EXCEEDED'):
            other.use_model(self.rid,8,10)
        state=other.get(self.rid)
        self.assertEqual(state['usage']['total_tokens'],21)
        self.assertEqual(state['model_calls'],1)
        self.assertEqual(state['usage']['budget_stop'],'TOKEN_BUDGET_EXCEEDED')

    async def test_retry_also_reserves_a_call(self):
        attempts=[]
        def throttled(req):
            attempts.append(True)
            return httpx.Response(429)
        model=DeepSeek(replace(self.cfg,max_model_calls=1,task_token_limit=100),
                       self.store,self.rid,httpx.MockTransport(throttled))
        with patch('backend.paperagent.llm.asyncio.sleep',new=AsyncMock()):
            with self.assertRaisesRegex(ValueError,'MODEL_CALL_BUDGET_EXCEEDED'):
                await model.chat([])
        self.assertEqual(len(attempts),1)

    async def test_time_budget_counts_only_running_slices(self):
        cfg=replace(self.cfg,review_max_seconds=1)
        async with active_budget(self.store,self.rid,cfg):
            await asyncio.sleep(.02)
        used=self.store.get(self.rid)['usage']['active_ms']
        self.assertGreater(used,0)
        await asyncio.sleep(.03)
        self.assertEqual(self.store.get(self.rid)['usage']['active_ms'],used)
        self.store.set_active_ms(self.rid,980)
        with self.assertRaisesRegex(ValueError,'REVIEW_TIME_BUDGET_EXCEEDED'):
            async with active_budget(self.store,self.rid,cfg):
                await asyncio.sleep(1)
        self.assertGreaterEqual(self.store.get(self.rid)['usage']['active_ms'],999)
        with self.assertRaisesRegex(ValueError,'REVIEW_TIME_BUDGET_EXCEEDED'):
            async with active_budget(self.store,self.rid,cfg):
                self.fail('Expired review must not resume')
        other=self.store.create({**self.req,'offline_review':True})
        async with active_budget(self.store,other,replace(cfg,review_max_seconds=0)):
            pass
        self.assertNotIn('active_ms',self.store.get(other)['usage'])

