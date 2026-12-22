import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,patch

from backend.paperagent.evidence_verifier import EvidenceVerifier,arxiv_pdf_url,scope_issue
from backend.paperagent.store import Store


class EvidenceVerifierTest(unittest.IsolatedAsyncioTestCase):
    def test_comparison_and_metric_reliability_need_relevant_quotes(self):
        comparison='无参考评估与传统人工标注的一致性如何？'
        self.assertTrue(scope_issue(comparison,'This benchmark contains human annotated claims.'))
        self.assertFalse(scope_issue(comparison,'Reference-free scores showed moderate agreement with human judgments.'))
        metric='RAG评估指标在检测幻觉方面的可靠性和局限是什么？'
        self.assertTrue(scope_issue(metric,'7/8 models update their attribution after a factor is neutralized.'))
        self.assertFalse(scope_issue(metric,'The faithfulness metric had low agreement with human ratings.'))
        effect='检索质量如何影响生成答案的事实性与幻觉率？'
        self.assertTrue(scope_issue(effect,'The model reaches an F1 score of 0.453.'))
        self.assertFalse(scope_issue(effect,'Retrieval improvement decreased hallucination errors.'))
        self.assertTrue(scope_issue('多跳RAG的证据检索与答案忠实性表现如何？','F1 improves on HotpotQA.'))
        self.assertTrue(scope_issue('哪些公开基准用于证据归因？','An improved tool retrieval benchmark.'))

    async def test_repeated_verification_reuses_exact_result(self):
        quote='The evaluation includes 3 benchmarks.'
        paper={'id':'P1','abstract':quote}
        item={'id':'RQ1','query':'evaluation benchmarks','question':'Which benchmarks are used?',
              'status':'completed','rows':[{'paper_id':'P1','summary':'采用 3 个基准','quote':quote,'scope':'abstract'}]}
        with tempfile.TemporaryDirectory() as folder:
            pipe=SimpleNamespace(store=Store(Path(folder)),settings=SimpleNamespace(model='stub'),
                ask=AsyncMock(return_value={'rows':[{'id':'E1','verdict':'supported','reason':'匹配'}]}))
            verifier=EvidenceVerifier(pipe,[paper])
            first=await verifier.verify(item)
            second=await verifier.verify(item)
            self.assertEqual(second['rows'],first['rows'])
            self.assertTrue(second['verification']['result_cache_hit'])
            pipe.ask.assert_awaited_once()
            await verifier.verify({**item,'question':'Which evaluation datasets are reported?'})
            self.assertEqual(pipe.ask.await_count,2)

    async def test_no_abstract_claims_still_attempts_open_fulltext(self):
        quote='The authors compare four retrieval evaluation benchmarks.'
        pipe=SimpleNamespace(ask=AsyncMock(return_value={'rows':[{
            'chunk_id':'P1:D1','summary':'研究比较了检索评估基准','quote':quote}]}))
        with patch('backend.paperagent.evidence_verifier.open_pdf',new=AsyncMock(return_value=[
            {'page':4,'text':quote}])):
            result=await EvidenceVerifier(pipe,[{'id':'P1','arxiv_id':'2501.12345'}]).verify_once(
                {'query':'retrieval evaluation benchmarks','question':'Which retrieval benchmarks are compared?',
                 'status':'insufficient','rows':[],'selected_paper_ids':['P1']})
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['rows'][0]['page'],4)
        self.assertEqual(result['verification']['fulltext_supported'],1)

    async def test_only_supported_claims_and_page_bound_original_quotes_survive(self):
        papers=[
            {'id':'P1','arxiv_id':'2501.12345','title':'Benchmark','abstract':'The paper evaluates multiple benchmarks.'},
            {'id':'P2','title':'Another evaluation','abstract':'No score is reported.'},
            {'id':'P3','title':'A supported claim','abstract':'The evaluation includes 3 benchmarks.'},
        ]
        def row(paper,summary,quote):
            return {'paper_id':paper,'summary':summary,'quote':quote,'scope':'abstract','locator':paper+':A1'}
        item={'id':'RQ1','query':'benchmark evaluation score accuracy','question':'How was model quality evaluated?',
              'status':'completed','rows':[
                  row('P1','准确率为 91%。','The paper evaluates multiple benchmarks.'),
                  row('P2','准确率为 95%。','No score is reported.'),
                  row('P3','评估使用了 3 个基准。','The evaluation includes 3 benchmarks.'),
              ]}
        responses=[
            {'rows':[{'id':'E1','verdict':'supported','reason':'摘要提到评估','missing_details':['摘要未报告准确率']},
                     {'id':'E2','verdict':'unsupported','reason':'摘要缺结果'},
                     {'id':'E3','verdict':'supported','reason':'原句报告了基准数量'}]},
            {'rows':[{'id':'E2','chunk_id':'E1:C1','quote':'Accuracy reached 91% on the benchmark.','reason':'错误的论文'},
                     {'id':'E1','chunk_id':'E1:C1','quote':'Accuracy reached 91% on the benchmark.','reason':'全文报告准确率'}]},
        ]
        store=SimpleNamespace(cached=lambda *args,**kwargs:None,cache=lambda *args:None)
        pipe=SimpleNamespace(ask=AsyncMock(side_effect=responses),store=store,settings=SimpleNamespace(model='stub'))
        with patch('backend.paperagent.evidence_verifier.open_pdf',new=AsyncMock(return_value=[
            {'page':7,'text':'Accuracy reached 91% on the benchmark.'}])) as fetch:
            result=await EvidenceVerifier(pipe,papers).verify_once(item)
        self.assertEqual([row['paper_id'] for row in result['rows']],['P1','P3'])
        self.assertEqual(result['rows'][0]['page'],7)
        self.assertTrue(result['rows'][0]['source_url'].endswith('#page=7'))
        self.assertEqual(result['insufficient_evidence'][0]['fulltext_status'],'no_arxiv_pdf')
        self.assertEqual(result['verification']['fulltext_supported'],1)
        fetch.assert_awaited_once_with(pipe,'https://arxiv.org/pdf/2501.12345')

    def test_pdf_url_uses_only_arxiv_identifier(self):
        self.assertIsNone(arxiv_pdf_url({'url':'https://elsewhere.com/document.pdf'}))
        self.assertIsNone(arxiv_pdf_url({'arxiv_id':'../private'}))
        self.assertEqual(arxiv_pdf_url({'doi':'10.48550/arXiv.2501.12345'}),
                         'https://arxiv.org/pdf/2501.12345')



