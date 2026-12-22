"""No network or model credentials required. The model is a scripted test double."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from backend.paperagent.llm import ModelError
from backend.paperagent.report_critic import review_section


QUOTE = "Latency fell by 30% in short queries on this benchmark."
PAPERS = [{"id": "P1", "abstract": QUOTE},
          {"id": "P2", "arxiv_id": "2501.11111", "abstract": "A different setting."}]
ABSTRACT = {"paper_id": "P1", "quote": QUOTE, "summary": "短查询耗时下降30%。", "scope": "abstract"}
PDF = {"paper_id": "P2", "quote": "On long queries latency grew by 18%.", "scope": "fulltext",
       "page": 4, "locator": "P2:PDF4", "source_url": "https://arxiv.org/pdf/2501.11111#page=4",
       "verification_status": "fulltext_supported", "summary": "长查询耗时增加18%。"}
PASS = {"approved": True, "issues": []}


def claim(text=ABSTRACT["summary"], key="E1"):
    return {"text": text, "evidence_ids": [key]}


def item(*cards):
    return {"question": "短查询与长查询的延迟如何变化？", "id": "RQ2", "rows": list(cards)}


def stub(*answers):
    return SimpleNamespace(ask=AsyncMock(side_effect=answers))


class SectionReviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_critic_reads_real_draft_and_only_accepted_claims_are_cited(self):
        draft = {"claims": [{**claim(),"aspects":["短查询"]}]}
        pipe = stub(draft, PASS)
        result = await review_section(pipe, item(ABSTRACT, PDF), PAPERS, aspects=["短查询"])
        self.assertEqual(result["status"], "approved")
        self.assertEqual(result["rounds"], 0)
        self.assertEqual(result["used_paper_ids"], ["P1"])
        self.assertIn("[P1]（摘要）", result["markdown"])
        critic_input = pipe.ask.await_args_list[1].args[1]
        self.assertEqual(critic_input["draft"], draft)
        self.assertEqual(critic_input["aspects"], ["短查询"])

    async def test_missing_aspect_is_explicit_and_unknown_mapping_rejected(self):
        bad = {"claims": [{**claim(),"aspects":["无关"]}]}
        good = {"claims": [{**claim(),"aspects":["短查询"]}]}
        result = await review_section(stub(bad,good,PASS),item(ABSTRACT),PAPERS,aspects=["短查询","长查询"])
        self.assertEqual(result["unanswered"],["长查询"])
        self.assertIn("长查询",result["markdown"])
        self.assertEqual(result["trace"][1]["draft"],bad["claims"])

    async def test_conflict_requires_local_rewrite_and_second_critique(self):
        bad = {"claims": [claim("不同查询的耗时均下降30%。")]}
        good = {"claims": [claim(), claim(PDF["summary"], "E2")]}
        pipe = stub(bad, {**PASS, "conflicts": ["长查询与短查询的条件不同"]}, good, PASS)
        result = await review_section(pipe, item(ABSTRACT, PDF), PAPERS)
        self.assertEqual(result["status"], "revised")
        self.assertEqual(result["rounds"], 1)
        self.assertEqual(result["used_paper_ids"], ["P1", "P2"])
        self.assertIn("[第4页](https://arxiv.org/pdf/2501.11111#page=4)", result["markdown"])
        self.assertNotIn("均下降", result["markdown"])
        revision = pipe.ask.await_args_list[2].args[1]
        self.assertEqual(revision["previous"], bad)
        self.assertIn("冲突", revision["issues"][0])
        self.assertEqual(pipe.ask.await_args_list[3].args[1]["draft"], good)

    async def test_wrong_paper_quote_page_and_source_fail_before_writing(self):
        records = [
            {**ABSTRACT, "paper_id": "P99"}, {**ABSTRACT, "quote": "Not present"},
            {**ABSTRACT, "page": 2}, {**PDF, "page": 8}, {**PDF, "locator": "P2:PDF9"},
            {**PDF, "source_url": "https://arxiv.org/pdf/2501.11112#page=4"},
            {**PDF, "verification_status": "unsupported"},
            {**PDF, "evidence_parts": [{**PDF, "page": 3}]},
        ]
        pipe = stub()
        result = await review_section(pipe, item(*records), PAPERS)
        self.assertEqual(result["status"], "insufficient")
        self.assertEqual(result["used_paper_ids"], [])
        self.assertEqual(len(result["issues"]), len(records))
        pipe.ask.assert_not_awaited()

    async def test_multipage_anchors_include_all_actual_supporting_pages(self):
        extra = {"page": 2, "quote": "The protocol sampled long queries.",
                 "source_url": "https://arxiv.org/pdf/2501.11111#page=2"}
        row = {**PDF, "evidence_parts": [extra, PDF]}
        pipe = stub({"claims": [claim(PDF["summary"])]}, PASS)
        result = await review_section(pipe, item(row), PAPERS)
        self.assertEqual(result["used_evidence"][0]["pages"], [2, 4])
        self.assertIn("#page=2", result["markdown"])
        self.assertIn("#page=4", result["markdown"])

    async def test_invalid_claims_cannot_override_citations_units_or_numbers(self):
        for candidate in [claim(key="E9"), claim("短查询耗时下降30个百分点。"),
                          claim("耗时下降31%。"), claim("下降30%，见第30页。"),
                          claim("来源 [P2]"), claim("参见 https://example.org")]:
            with self.subTest(claim=candidate):
                draft = {"claims": [candidate]}
                pipe = stub(draft, draft, draft)
                result = await review_section(pipe, item(ABSTRACT), PAPERS)
                self.assertEqual(result["status"], "needs_review")
                self.assertEqual(result["rounds"], 2)
                self.assertEqual(result["stop_reason"], "revision_limit")
                self.assertEqual(result["claims"], [])
                self.assertEqual(result["used_paper_ids"], [])
                self.assertEqual(pipe.ask.await_count, 3)

    async def test_no_unsupported_results_are_rendered_after_critic_exhaustion(self):
        pipe = stub(*([{"claims": [claim()]}, {"approved": False, "issues": ["条件缺失"]}] * 3))
        result = await review_section(pipe, item(ABSTRACT), PAPERS)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(pipe.ask.await_count, 6)
        self.assertNotIn("30%", result["markdown"])
        self.assertNotIn("[P1]", result["markdown"])

    async def test_budget_timeout_and_empty_answer_are_conservative(self):
        for exc, reason in [(ValueError("MODEL_CALL_BUDGET_EXCEEDED"), "budget_exhausted"),
                            (TimeoutError(), "model_error"), (ModelError("private"), "model_error"),
                            ({"approved": "not-a-bool", "issues": []}, "model_error")]:
            result = await review_section(stub({"claims": [claim()]}, exc), item(ABSTRACT), PAPERS)
            self.assertEqual(result["stop_reason"], reason)
            self.assertNotIn("private", str(result))
            self.assertFalse(result["used_paper_ids"])
        result = await review_section(stub({"claims": []}), item(ABSTRACT), PAPERS)
        self.assertEqual(result["status"], "insufficient")

    async def test_cancellation_propagates_to_parent(self):
        with self.assertRaises(asyncio.CancelledError):
            await review_section(stub(asyncio.CancelledError()), item(ABSTRACT), PAPERS)

