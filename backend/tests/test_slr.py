import tempfile
import unittest
from pathlib import Path
import httpx
from backend.paperagent.slr import ProtocolReplay, QA, quality_total, screen

class SlrRules(unittest.TestCase):
    def test_unknown_is_not_partial_or_pass(self):
        self.assertEqual(quality_total([None]*10),{'total':None,'lower':-10,'upper':10,'decision':'pending'})
        self.assertEqual(quality_total([1]*10)['decision'],'pass')
        self.assertEqual(quality_total([1]*8+[-1]*2)['decision'],'fail')
        values=[1]*10;values[1]=0;values[2]=0
        self.assertEqual(quality_total(values)['total'],8)
        for index in (0,5,8,9):
            values=[1]*10;values[index]=0
            with self.assertRaises(ValueError):quality_total(values)
    def test_missing_metadata_requires_manual_review(self):
        self.assertEqual(screen({'title':'Neural code translation','year':None})[0],'manual_needed')
        self.assertEqual(screen({'title':'Code translation','year':2026})[0],'excluded')
        self.assertEqual(screen({'title':'Reference','arxiv_id':'2505.07425','year':2025})[0],'excluded')

class SlrNetwork(unittest.IsolatedAsyncioTestCase):
    async def test_failure_is_not_success_or_fake_candidates(self):
        def denied(request):return httpx.Response(403)
        with tempfile.TemporaryDirectory() as folder:
            runner=ProtocolReplay('unused',folder,transport=httpx.MockTransport(denied))
            state=await runner.search({'protocol':{'original_databases':['arXiv','IEEE Xplore']}})
            self.assertEqual(state['papers'],[])
            self.assertEqual([s['status'] for s in state['sources']],['failed','failed','skipped_no_connector'])
    async def test_reference_fingerprint_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf=Path(folder)/'wrong.pdf';pdf.write_bytes(b'not the source paper')
            with self.assertRaises(ValueError):await ProtocolReplay(pdf,folder).protocol({})
