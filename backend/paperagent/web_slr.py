"""Web adapter for the same seven-node SLR graph used by the CLI."""
from .slr import ProtocolReplay
from .llm import DeepSeek

STAGES={'protocol':'协议确认','search':'文献检索','screen':'纳排筛选','quality':'质量评价',
        'extract':'模型抽取','synthesis':'综合报告','audit':'证据审计'}

class WebSLR(ProtocolReplay):
    def __init__(self,settings,store,search,rid,llm=None):
        self.store=store;self.rid=rid
        request=store.get(rid)['input'];self.document_id=request['document_ids'][0]
        super().__init__(settings.data/'uploads'/(self.document_id+'.pdf'),settings.data/'slr_runs'/rid,
            limit=request['max_papers'],llm=llm or DeepSeek(settings,store,rid),model_papers=4)
    def event(self,stage):
        node='extract' if stage.startswith(('model_extract_','extracted_')) else stage
        self.store.update(self.rid,stage=node)
        self.store.event(self.rid,node,'stage',STAGES.get(node,node)+(' · '+stage.split('_')[-1] if node=='extract' and '_' in stage else ''))
    async def audit(self,state):
        value=await super().audit(state)
        rows=state.get('model_extractions',[])
        reference={'id':'REF','title':state['protocol']['reference']['title'],'authors':[], 'year':2025,
            'url':'https://arxiv.org/abs/2505.07425','publication_type':'reference_review','verification':'local_sha256_matched',
            'sources':['uploaded_pdf'],'abstract':''}
        evidence=[]
        for row in rows:
            for i,fact in enumerate(row['facts']):
                evidence.append({'id':row['paper_id']+':FACT:'+str(i),'paper_id':row['paper_id'],
                    'kind':'参考论文原句' if row['paper_id']=='REF' else '候选摘要原句','text':fact['quote'],
                    'page':fact.get('page'),'document_id':self.document_id if row['paper_id']=='REF' else None,
                    'dimension':fact['dimension'],'value':fact['value'],'source_evidence_id':fact['evidence_id']})
        warnings=['范围：仅适用2505.07425v1；候选摘要最多抽取4篇。','质量评价及研究纳入须人工复核；未复现原文57篇完整研究集合。']
        if value['audit']['rejected_facts']:warnings.append('存在被程序拒绝的事实，详见抽取结果。')
        if state.get('model_errors'):warnings.append('部分模型抽取未完成，详见审计记录。')
        result={'workflow':'slr','demo':False,'model_called':True,'papers':[reference]+state['papers'],
            'evidence':evidence,'report_markdown':state['report'],'source_status':state['sources'],
            'warnings':warnings,'critique':{'needs_revision':True,'issues':warnings},
            'protocol':state['protocol'],'screening':state['screening'],'quality':state['quality'],
            'model_extractions':rows,'audit':value['audit'],'reference_document_id':self.document_id}
        return {**value,'result':result}
