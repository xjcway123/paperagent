import unittest
import tempfile
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock
from backend.paperagent.slr_extract import validate_evidence, ModelExtractor, Extracted
from backend.paperagent.llm import ModelError

EVIDENCE=[{'id':'P1:ABSTRACT','text':'We translate Java to Python using a Transformer model.'}]
FACT={'dimension':'RQ1','value':'Java到Python','evidence_id':'P1:ABSTRACT','quote':'translate Java to Python'}

class EvidenceTests(unittest.TestCase):
    def test_real_quote_and_whitespace(self):
        self.assertEqual(validate_evidence({'facts':[FACT]},EVIDENCE)['facts'][0]['value'],'Java到Python')
    def test_fabricated_quote_or_source_or_duplicate_rejected(self):
        for facts in ([dict(FACT,quote='Fabricated benchmark result')],
                      [dict(FACT,evidence_id='P99:ABSTRACT')],[FACT,FACT]):
            with self.assertRaises(ValueError):validate_evidence({'facts':facts},EVIDENCE)
    def test_schema_limits_and_unknown_dimensions(self):
        with self.assertRaises(ValueError):Extracted.model_validate({'facts':[dict(FACT,dimension='QA1')]})
    def test_unsupported_number_rejected(self):
        with self.assertRaises(ValueError):
            validate_evidence({'facts':[dict(FACT,value='准确率提升99%')]},EVIDENCE)

class FakeModel:
    def __init__(self,results):self.results=iter(results);self.calls=0
    async def json(self,messages,schema):
        self.calls+=1;return schema.model_validate(next(self.results)).model_dump()

class ExtractTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_exhaustion_preserves_valid_documents(self):
        from backend.paperagent.slr import ProtocolReplay, RQS
        with tempfile.TemporaryDirectory() as folder:
            fake=SimpleNamespace(rid='test',settings=SimpleNamespace(model='mock'),
                store=SimpleNamespace(get=lambda _: {'model_calls':12,'usage':{}}))
            runner=ProtocolReplay('unused',folder,llm=fake)
            runner.pages=['']*4+[' '.join(needle for _,_,needle in RQS)]+['']*23
            state={'protocol':{'reference':{'title':'Reference'},'research_questions':[{'id':rq} for rq,_,_ in RQS]},
                'papers':[{'id':'P1','title':'One','abstract':'Abstract one'}, {'id':'P2','title':'Two','abstract':'Abstract two'}]}
            with patch('backend.paperagent.slr_extract.ModelExtractor.extract',new=AsyncMock(side_effect=[
                    {'paper_id':'REF','facts':[]},{'paper_id':'P1','facts':[]},ValueError('MODEL_CALL_BUDGET_EXCEEDED')])):
                result=await runner.extraction(state)
            self.assertEqual(len(result['model_extractions']),2)
            self.assertEqual(result['model_errors'][0]['paper_id'],'P2')
            self.assertEqual(result['model_usage']['calls'],12)
    async def test_retry_grounding_and_preserve_unknown_rqs(self):
        model=FakeModel([{'facts':[dict(FACT,evidence_id='P99')]},{'facts':[FACT]}])
        result=await ModelExtractor(model).extract({'id':'P1','title':'Example'},EVIDENCE,[{'id':'RQ1'},{'id':'RQ2'}])
        self.assertEqual(model.calls,2)
        self.assertIsNone(result['rq_findings']['RQ2'])
        self.assertFalse(result['semantic_verified'])
        self.assertTrue(result['facts'][0]['quote_matched'])
    async def test_invalid_grounding_stops_after_one_retry(self):
        bad={'facts':[dict(FACT,quote='This quote does not exist')]}
        model=FakeModel([bad,bad])
        with self.assertRaises(ModelError):
            await ModelExtractor(model).extract({'id':'P1','title':'Example'},EVIDENCE,[{'id':'RQ1'}])
        self.assertEqual(model.calls,2)
    async def test_partial_rejection_is_visible_and_not_published(self):
        result={'facts':[FACT,dict(FACT,dimension='RQ2',quote='This quote does not exist')]}
        model=FakeModel([result,result])
        row=await ModelExtractor(model).extract({'id':'P1','title':'Example'},EVIDENCE,[{'id':'RQ1'},{'id':'RQ2'}])
        self.assertEqual(len(row['facts']),1)
        self.assertEqual(row['status'],'partial_extraction_needs_review')
        self.assertEqual(row['rejected_facts'][0]['dimension'],'RQ2')
        self.assertIsNone(row['rq_findings']['RQ2'])
