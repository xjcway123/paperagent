import hashlib,io,json,tempfile,time,unittest
from dataclasses import replace
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from pypdf import PdfWriter
from pypdf.generic import NameObject,DictionaryObject,DecodedStreamObject
from backend.paperagent.main import create_app
from backend.paperagent.service import RunService
from backend.paperagent.settings import Settings
from backend.paperagent.llm import DeepSeek
from backend.paperagent.slr import RQS
from backend.paperagent.sources import demo_papers

def synthetic_pdf():
    writer=PdfWriter()
    text='Synthetic neural translation evidence. '+' '.join(n for _,_,n in RQS)
    for _ in range(28):
        page=writer.add_blank_page(width=600,height=800)
        page[NameObject('/Resources')]=DictionaryObject({NameObject('/Font'):DictionaryObject({NameObject('/F1'):
            DictionaryObject({NameObject('/Type'):NameObject('/Font'),NameObject('/Subtype'):NameObject('/Type1'),NameObject('/BaseFont'):NameObject('/Helvetica')})})})
        stream=DecodedStreamObject();stream.set_data(('BT /F1 12 Tf 50 700 Td ('+text+') Tj ET').encode())
        page[NameObject('/Contents')]=writer._add_object(stream)
    out=io.BytesIO();writer.write(out);return out.getvalue()

class WebSlrTests(unittest.TestCase):
    def test_upload_consent_seven_nodes_live_results_original_and_exports(self):
        blob=synthetic_pdf()
        with tempfile.TemporaryDirectory() as folder:
            from pathlib import Path
            settings=replace(Settings(),data=Path(folder),api_key="test-key")
            service=RunService(settings)
            def response(request):
                payload=json.loads(request.content);data=json.loads(payload['messages'][1]['content']);e=data['evidence'][0]
                value={'facts':[{'dimension':'RQ1','value':'Synthetic neural translation evidence.',
                    'evidence_id':e['id'],'quote':'Synthetic neural translation evidence.'}]}
                return httpx.Response(200,json={'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':json.dumps(value)}}],
                    'usage':{'prompt_tokens':10,'completion_tokens':20,'total_tokens':30}})
            service.llm_factory=lambda rid:DeepSeek(settings,service.store,rid,httpx.MockTransport(response))
            async def search(runner,state):
                runner.event('search');papers=demo_papers(2)
                for p in papers:p['abstract']='Synthetic neural translation evidence.'
                return {'papers':papers,'sources':[{'source':'arxiv','status':'succeeded','rows':2}]}
            with patch('backend.paperagent.slr.EXPECTED_SHA256',hashlib.sha256(blob).hexdigest()),patch('backend.paperagent.web_slr.WebSLR.search',search):
                with TestClient(create_app(settings,service),base_url='http://127.0.0.1') as client:
                    headers={'X-PaperAgent':'local'}
                    doc=client.post('/api/documents',headers=headers,files={'file':('../reference.pdf',blob,'application/pdf')}).json()
                    self.assertTrue(doc['slr_compatible']);self.assertEqual(doc['name'],'reference.pdf')
                    body={'topic':'Synthetic protocol test','mode':'slr','document_ids':[doc['id']],'allow_full_text':False}
                    self.assertEqual(client.post('/api/runs',headers=headers,json=body).status_code,400)
                    body['allow_full_text']=True
                    created=client.post('/api/runs',headers=headers,json=body)
                    self.assertEqual(created.status_code,202);rid=created.json()['id']
                    for _ in range(200):
                        run=client.get('/api/runs/'+rid).json()
                        if run['status'] in ('needs_review','completed','failed'):break
                        time.sleep(.02)
                    self.assertEqual(run['status'],'needs_review',run.get('error'))
                    self.assertEqual(run['result']['workflow'],'slr')
                    self.assertEqual(len(run['result']['model_extractions']),3)
                    self.assertEqual(run['model_calls'],3)
                    self.assertEqual(len(client.get('/api/runs/'+rid+'/extractions').json()),3)
                    self.assertEqual(client.get('/api/documents/'+doc['id']+'/pdf').content,blob)
                    events=service.store.events(rid)
                    self.assertTrue({'protocol','search','screen','quality','extract','synthesis','audit'}<={e['stage'] for e in events})
                    self.assertIn('event: done',client.get('/api/runs/'+rid+'/events').text)
                    for kind in ('markdown','json','bibtex','ris'):
                        self.assertEqual(client.get('/api/runs/'+rid+'/export/'+kind).status_code,200)
                    self.assertNotIn('synthetic-test-key',json.dumps(run))
    def test_wrong_paper_and_missing_document_rejected(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as folder:
            settings=replace(Settings(),data=Path(folder),api_key="test-key")
            with TestClient(create_app(settings),base_url='http://127.0.0.1') as client:
                h={'X-PaperAgent':'local'};body={'topic':'Protocol test','mode':'slr','allow_full_text':True}
                self.assertEqual(client.post('/api/runs',headers=h,json=body).status_code,400)
                doc=client.post('/api/documents',headers=h,files={'file':('wrong.pdf',synthetic_pdf())}).json()
                self.assertFalse(doc['slr_compatible']);body['document_ids']=[doc['id']]
                self.assertEqual(client.post('/api/runs',headers=h,json=body).status_code,400)
                self.assertEqual(client.get('/api/documents/not-a-document/pdf').status_code,404)
