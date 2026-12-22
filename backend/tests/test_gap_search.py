import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.paperagent.experiment_scopes import mixed_experiments
from backend.paperagent.gap_search import comparison_windows, fill_evidence_gap, study_representatives
from backend.paperagent.models import Paper
from backend.paperagent.store import Store
from backend.paperagent.study_bundle import anchored_parts, annotated_dataset_table_claim, average_table_claim, evidence_windows, grouped_table_claim, verification_key, verify_bundles


class GapSearchTests(unittest.IsolatedAsyncioTestCase):
    def test_stitch_keeps_contiguous_text_on_same_page(self):
        overlap=' overlap text '*10
        left={'page':6,'text':'Reference-free method.'+overlap}
        right={'page':6,'text':overlap+'Agreement with human judgments.'}
        self.assertEqual(len(comparison_windows([left,right])),1)
        self.assertIn('Reference-free method.',comparison_windows([left,right])[-1]['text'])
        self.assertIn('Agreement with human judgments.',comparison_windows([left,right])[-1]['text'])
        self.assertEqual(len(comparison_windows([left,{**right,'page':7}])),2)

    def test_shared_paper_and_dataset_are_merged(self):
        rows=[
            {'paper_id':'P1','summary':'95.0 percent','study_dataset':'WikiEval'},
            {'paper_id':'P1','summary':'Qualitative result'},
            {'paper_id':'P2','summary':'Another study on WikiEval','study_dataset':'Wiki Eval'},
            {'paper_id':'P3','summary':'Separate study','study_dataset':'MTRAG'},
        ]
        self.assertEqual([r['paper_id'] for r in study_representatives(rows,[])],['P1','P3'])

    def test_bundle_rejects_wrong_metric_and_numbers(self):
        windows={
            'method':{'id':'method','page':1,'text':'The method is fully reference-free.'},
            'human':{'id':'human','page':6,'text':'We use human annotations on a new dataset.'},
            'result':{'id':'result','page':7,'text':'Verifiableness had a Pearson correlation of 0.69.'},
        }
        url='https://arxiv.org/pdf/2608.11238'
        accepted=anchored_parts({'claim':'答案可验证性相关系数为0.69'},windows,url)
        self.assertEqual([part['page'] for part in accepted],[1,6,7])
        self.assertEqual(accepted[-1]['source_url'],url+'#page=7')
        self.assertFalse(anchored_parts({'claim':'答案可验证性相关系数为0.99'},windows,url))
        self.assertFalse(anchored_parts({'claim':'检索nDCG与可验证性均为0.69'},windows,url))
        self.assertFalse(anchored_parts({'claim':'答案可验证性相关系数为0.69'},
                                        {k:v for k,v in windows.items() if k!='human'},url))

    def test_grouped_table_reads_only_verifiability_columns(self):
        columns='Prec. nDCG. Comp. Conc. Veri.'
        table=(f'Method Close-ended Open-ended Retriever Generator Retriever Generator {columns} {columns} '
               'Example0.55 0.43 0.52 0.47 0.40 0.49 0.43 0.47 0.36 0.69 '
               'Table 3: Agreement between human judgments. Pearson correlation.')
        windows={'method':{'text':'We proposeEXAMPLE, a reference-free evaluator.'},
                 'result':{'text':table.replace('Example0','EXAMPLE0')}}
        claim=grouped_table_claim('P1',windows)['claim']
        self.assertIn('0.40',claim)
        self.assertIn('0.69',claim)
        self.assertNotIn('0.55',claim)
        self.assertNotIn('0.52',claim)
        windows['result']['text']=windows['result']['text'].replace('Conc. Veri.','Veri. Conc.',1)
        self.assertIsNone(grouped_table_claim('P1',windows))

    def test_caption_finds_human_factuality_matrix_without_grouped_header(self):
        pages=[
            {'page':2,'text':'ExampleScore computes factual consistency from the context and claim.'},
            {'page':8,'text':'Type Metric XSF SE AVG ExampleScore 31.1 66.3 54.1 '
                'Table 4: Pearson correlation coefficients on human annotated factual consistency datasets. '
                'The average is in AVG.'},
            {'page':9,'text':'Type Metric A B AVG ExampleScore 0.31 0.66 0.54 '
                'Table 5: Mean factuality scores assigned by the models.'},
        ]
        windows=evidence_windows(pages)
        self.assertEqual({role:w['page'] for role,w in windows.items()},
                         {'method':2,'human':8,'result':8})
        self.assertIsNone(grouped_table_claim('P1',windows))
        self.assertTrue(anchored_parts({'claim':'ExampleScore 的事实一致性为54.1','method_name':'ExampleScore'},
                                       windows,'https://arxiv.org/pdf/2305.16739'))
        self.assertFalse(anchored_parts({'claim':'OtherScore 的事实一致性为54.1','method_name':'OtherScore'},
                                        windows,'https://arxiv.org/pdf/2305.16739'))
        self.assertNotIn('result',evidence_windows([pages[0],pages[2]]))

    def test_average_table_uses_ours_row_and_checks_column_count(self):
        table=('Type Metric XSF SE A VG Baseline 10.0 20.0 15.0Ours EXAMPLE -large '
               '31.1 66.3 54.1 Table 4: Instance-level Pearson correlation coefficients '
               'on human annotated factual consistency datasets.')
        windows={'result':{'text':table}}
        claim=average_table_claim('P1',windows)['claim']
        self.assertIn('54.1',claim)
        self.assertNotIn('15.0',claim)
        self.assertIsNone(average_table_claim('P1',{'result':{'text':table.replace('66.3 ', '')}}))

    def test_dataset_result_requires_labels_and_preserves_four_pages(self):
        windows={
            'method':{'id':'method','page':8,'text':'The final step inExampleMetricis weighting factual consistency using only abstracts as the source in QA.'},
            'human':{'id':'human','page':9,'text':'Because BioEval does not include those groups, we use sentences annotated as factual and all sentences annotated as non factual.'},
            'result':{'id':'result','page':12,'text':'Datasets Metrics Kendall Pearson AUC (CI) '
                'BioEval Other 11.1 22.2 31.0 [9.0, 10.0] Example Metric16.8 35.6 66.1 [48.8, 82.1]'},
            'method_input':{'id':'method_input','page':7,'text':'We extract answer entities from plain language summaries as gold answer.'},
        }
        candidate=annotated_dataset_table_claim('P1',windows)
        self.assertIn('35.6',candidate['claim'])
        self.assertNotIn('22.2',candidate['claim'])
        parts=anchored_parts(candidate,windows,'https://arxiv.org/pdf/2503.08890')
        self.assertEqual({p['role']:p['page'] for p in parts},
                         {'method':8,'human':9,'result':12,'method_input':7})
        windows['human']['text']='Because BioEval does not include those groups, we assign model scores.'
        self.assertIsNone(annotated_dataset_table_claim('P1',windows))

    def test_mixed_reference_settings_have_separate_scopes_and_pages(self):
        pages=[
            {'page':4,'text':'We select three popular reference-free metrics for analysis. '
                'We use the faithfulness-based variant of BARTScore. '
                'All reference-based metrics accept ref and hyp as inputs.'},
            {'page':5,'text':'Reference-free Reference-based GPTScore BARTScore UniEval UniEval_all '
                'MoverScore BERTScore ROUGE Meteor BLEU COH Newsroom 0.595 0.623 '
                'CON QAGS_CNN 0.583 0.680 0.618 0.633 0.353 0.507 0.418 0.326 0.082 '
                'Table 2: Each row represents the Spearman’s correlations of different metrics with human judgments.'},
        ]
        scope, windows, claim, dataset, rejection=mixed_experiments(pages,'https://arxiv.org/pdf/2403.14275')
        self.assertNotEqual(scope,rejection['experiment_id'])
        self.assertEqual(rejection['code'],'reference_required')
        self.assertEqual([p['page'] for p in rejection['evidence_parts']],[4,5])
        self.assertIn('0.680',claim)
        self.assertNotIn('0.507',claim)
        self.assertEqual(dataset,'QAGS_CNN')
        self.assertTrue(anchored_parts({'claim':claim},windows,'https://arxiv.org/pdf/2403.14275'))
        rows=[{'paper_id':'P1','study_sample_keys':['qagscnn','qagsxsum']},
              {'paper_id':'P2','study_dataset':'QAGS_CNN'}]
        self.assertEqual(len(study_representatives(rows,[])),1)

    def test_passage_cache_depends_on_page_and_existing_study_context(self):
        source='https://arxiv.org/pdf/2608.11238'
        first={'method':{'page':1,'text':'reference-free'}}
        key=verification_key('model','RQ',source,first,[])
        self.assertNotEqual(key,verification_key('model','RQ',source,first,[{'dataset':'WikiEval'}]))
        self.assertNotEqual(key,verification_key('model','RQ',source,
                                                  {'method':{'page':2,'text':'reference-free'}},[]))

    async def test_screened_rejection_is_reused_with_original_page(self):
        source={'page':1,'text':'The metric computes a similarity score for each token in the candidate sentence with each token in the reference sentence.'}
        paper={'id':'P1','arxiv_id':'1904.09675'}
        with tempfile.TemporaryDirectory() as directory:
            store=Store(Path(directory))
            pipe=SimpleNamespace(store=store,settings=SimpleNamespace(model='stub'),ask=AsyncMock())
            with patch('backend.paperagent.study_bundle.open_pdf',new=AsyncMock(return_value=[source])):
                first=await verify_bundles(pipe,'无参考摘要评估',[paper],[])
                replay=await verify_bundles(pipe,'无参考摘要评估',[{**paper,'id':'P7'}],[])
                self.assertEqual(first['screening_rejections'][0]['code'],'reference_required')
                self.assertEqual(first['screening_rejections'][0]['evidence_parts'][0]['page'],1)
                self.assertEqual(replay['rejection_cache_hits'],1)
                self.assertEqual(replay['screening_rejections'][0]['paper_id'],'P7')
                self.assertFalse(replay['rows'])
                pipe.ask.assert_not_awaited()

    async def test_only_insufficient_rq_searches_and_reuses_cached_citations(self):
        question='无参考评估与人工标注在RAG事实性上的一致性如何？'
        item={'id':'RQ3','status':'insufficient','question':question,'query':'human judgment reference free',
              'rows':[],'verification':{'pdfs':[]}}
        paper=Paper(title='Evaluation for question answering',arxiv_id='2505.11626',
            abstract='Reference-free evaluation agrees with human judgments.').model_dump()
        with tempfile.TemporaryDirectory() as directory:
            store=Store(Path(directory))
            search=AsyncMock()
            search.search.return_value=([paper],[{'source':'arxiv','status':'succeeded','rows':1}])
            pipe=SimpleNamespace(rid=store.create({'mode':'review'}),store=store,settings=SimpleNamespace(model='stub'),
                                 search=search,ask=AsyncMock(return_value={
                                     'rows':[{'id':'E1','verdict':'supported','reason':'direct comparison'}]}))
            previous={**item,'status':'completed','rows':[{'paper_id':'P99'}]}
            self.assertEqual((await fill_evidence_gap(pipe,previous,[],['arxiv']))[0],previous)
            search.search.assert_not_awaited()
            quote='Reference-free evaluation agrees with human judgments.'
            with patch('backend.paperagent.gap_search.EvidenceVerifier.discover_from_fulltext',new=AsyncMock(return_value={
                'rows':[{'paper_id':'P1','summary':'无参考评价与人工判断一致','quote':quote,'page':8}],
                'verification':{'pdfs':[{'paper_id':'P1','status':'opened'}]}})) as discover:
                first,papers,_=await fill_evidence_gap(pipe,item,[],['arxiv'])
                again,library,_=await fill_evidence_gap(pipe,item,[],['arxiv'])
                self.assertEqual(again,first)
                self.assertEqual(library,papers)
                self.assertEqual(papers[0]['id'],first['rows'][0]['paper_id'])
                self.assertEqual(first['status'],'completed')
                self.assertEqual(search.search.await_count,2)
                discover.assert_awaited_once()

