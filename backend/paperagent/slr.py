"""Bounded, auditable protocol replay for arXiv:2505.07425v1; optional DeepSeek extraction.

Run from project root: python -m backend.paperagent.slr --pdf PATH --output PATH
This is a metadata pilot, not a reproduction of the authors' complete SLR.
"""
import argparse
import asyncio
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict

import httpx
from pypdf import PdfReader
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from .sources import parse_arxiv, parse_crossref, deduplicate
from .llm import ModelError

EXPECTED_SHA256 = '488307cd94f583a7d899a94d630dcdd0f6012fe652bae093bc6fd23b754a5dfa'
TERMS = ['code translation', 'code-to-code translation', 'program translation', 'code migration']
ARXIV_QUERY = '('+' OR '.join('all:"'+t+'"' for t in TERMS)+') AND (all:"deep learning" OR all:"large language model") AND submittedDate:[202001010000 TO 202502282359]'
RQS = [
    ('RQ1', '任务特征：语言对与翻译粒度', 'task characteristics'),
    ('RQ2', '预处理：清洗、去重与数据增强', 'preprocessing'),
    ('RQ3', '代码建模：文本、图结构与中间表示', 'code modeling'),
    ('RQ4', '模型构建：训练、微调、提示及增强策略', 'model construction'),
    ('RQ5', '后处理：错误检测、修复与优化', 'post-processing'),
    ('RQ6', '评价对象：基准、数据集及质量保障', 'evaluation subjects'),
    ('RQ7', '评价指标：静态匹配与动态执行', 'evaluation metrics'),
]
QA = [
    ('QA1','Relevance',False), ('QA2','Research objectives',True),
    ('QA3','Methodology description',True), ('QA4','Model details',True),
    ('QA5','Evaluation metrics',True), ('QA6','Evaluation subject description',False),
    ('QA7','Practical contribution',True), ('QA8','Replicability',True),
    ('QA9','Novelty and Originality',False), ('QA10','Publication Type and Venue',False),
]

def quality_total(scores):
    if len(scores)!=10: raise ValueError('需要10项质量评分')
    for value,(_,_,ternary) in zip(scores,QA):
        if value is not None and (type(value) is not int or value not in ([-1,0,1] if ternary else [-1,1])):
            raise ValueError('评分不符合论文表1；未知必须使用null')
    known=sum(v for v in scores if v is not None); missing=scores.count(None)
    return {'total':known if not missing else None,'lower':known-missing,'upper':known+missing,
            'decision':'pending' if missing else ('pass' if known>=8 else 'fail')}

def screen(p):
    year=p.get('year'); title=p['title'].lower()
    if year is not None and (year<2020 or year>2025): return 'excluded','outside_year_window'
    if p.get('arxiv_id')=='2505.07425': return 'excluded','reference_review_not_primary_study'
    if 'systematic literature review' in title or 'survey of' in title: return 'manual_needed','possible_secondary_study'
    return 'manual_needed','full_text_language_method_evaluation_length_and_exact_date_not_checked'

class State(TypedDict, total=False):
    request: dict
    protocol: dict
    sources: list
    papers: list
    screening: list
    quality: list
    extraction: list
    report: str
    audit: dict
    model_extractions: list
    model_usage: dict
    model_errors: list
    result: dict

class ProtocolReplay:
    def __init__(self,pdf,output,limit=8,transport=None,llm=None,model_papers=4):
        self.pdf=Path(pdf); self.output=Path(output); self.limit=limit; self.transport=transport
        self.pages=[]
        self.llm=llm;self.model_papers=model_papers
    def event(self,stage):
        print(json.dumps({'stage':stage,'time':datetime.now(timezone.utc).isoformat()},ensure_ascii=False),flush=True)
    async def protocol(self,state):
        self.event('protocol')
        if hashlib.sha256(self.pdf.read_bytes()).hexdigest()!=EXPECTED_SHA256:
            raise ValueError('本协议仅适用于提供的2505.07425v1 PDF；文件指纹不匹配')
        self.pages=[p.extract_text() or '' for p in PdfReader(self.pdf).pages]
        protocol={'reference':{'title':'A Systematic Literature Review on Neural Code Translation',
            'arxiv_id':'2505.07425v1','sha256':EXPECTED_SHA256,'pages':len(self.pages)},
            'original_databases':['IEEE Xplore','ACM Digital Library','SpringerLink','ScienceDirect','arXiv','Google Scholar'],
            'original_primary_studies':57,'original_count_is_not_this_run':True,
            'search_string':'("code translation" OR "code-to-code translation" OR "program translation" OR "code migration") AND ("deep learning" OR "large language model")',
            'operational_date_window':{'start':'2020-01-01','end_exclusive':'2025-03-01',
                'note':'2020来自论文研究范围；before March 2025按3月1日前解释；arXiv过滤提交日期，不能等同正式发表日期'},
            'inclusion':['neural code translation','English','new method or large-scale empirical study','performance evaluation'],
            'exclusion':['non-English','non-neural/non-translation focus','no empirical evaluation',
                'superseded conference version','short/NIER/tool-demo papers'],
            'quality':[{'id':i,'criterion':name,'allowed':[-1,0,1] if ternary else [-1,1]} for i,name,ternary in QA],
            'quality_threshold':8,'unknown_score':None,'independent_human_reviewers_required':2,
            'research_questions':[{'id':rq,'dimension':label} for rq,label,_ in RQS],
            'data_extraction_fields':['authors','year','title','venue','objective','models','methodology',
                'metrics','benchmarks_datasets','key_findings','limitations_future_directions'],
            'snowballing':{'backward':'not_performed','forward':'not_performed'},
            'method_evidence_pages':[5,6,7,8,9,10]}
        return {'protocol':protocol}
    async def search(self,state):
        self.event('search')
        async def one(source):
            params=({'search_query':ARXIV_QUERY,'start':0,'max_results':self.limit,'sortBy':'relevance'} if source=='arxiv' else
                {'query.bibliographic':'neural code translation deep learning large language model', 'rows':self.limit,
                 'filter':'from-pub-date:2020-01-01,until-pub-date:2025-02-28'})
            url='https://export.arxiv.org/api/query' if source=='arxiv' else 'https://api.crossref.org/works'
            status={'source':source,'url':url,'parameters':params,'limit':self.limit,
                'coverage':'original_database' if source=='arxiv' else 'supplement_not_original_database',
                'query_equivalence':'Boolean with submission-date proxy' if source=='arxiv' else 'lexical approximation, not Boolean equivalent'}
            try:
                async with httpx.AsyncClient(timeout=40,transport=self.transport,headers={'User-Agent':'PaperAgent/0.1 protocol-replay metadata-only'}) as client:
                    for attempt in range(2):
                        response=await client.get(url,params=params)
                        if response.status_code in (429,500,502,503,504) and attempt==0:
                            await asyncio.sleep(3); continue
                        response.raise_for_status();break
                # Preserve original tool payload for audit, separately from interpreted rows.
                self.output.mkdir(parents=True,exist_ok=True)
                (self.output/(source+'_response.txt')).write_text(response.text,encoding='utf8')
                rows=parse_arxiv(response.text) if source=='arxiv' else parse_crossref(response.json()['message']['items'])
                status.update(status='succeeded',rows=len(rows),retrieved_at=datetime.now(timezone.utc).isoformat())
                return rows,status
            except (httpx.HTTPError,ValueError,KeyError) as exc:
                status.update(status='failed',rows=0,error=type(exc).__name__)
                return [],status
        results=await asyncio.gather(one('arxiv'),one('crossref'))
        records=[p for rows,_ in results for p in rows]
        statuses=[s for _,s in results]+[{'source':s,'status':'skipped_no_connector'} for s in state['protocol']['original_databases'] if s!='arXiv']
        return {'papers':deduplicate(records,len(records)),'sources':statuses}
    async def screening(self,state):
        self.event('screen')
        return {'screening':[{'paper_id':p['id'],'title':p['title'],'status':screen(p)[0],'reason':screen(p)[1]} for p in state['papers']]}
    async def quality(self,state):
        self.event('quality')
        return {'quality':[{'paper_id':r['paper_id'],'scores':{q[0]:None for q in QA},
            **quality_total([None]*10),'reviewer_1':None,'reviewer_2':None,'consensus':None,
            'reason':'候选全文未取得，不据元数据推断评分'} for r in state['screening'] if r['status']!='excluded']}
    async def extraction(self,state):
        self.event('extract')
        # Reference structure only: exact excerpts checked against locally extracted PDF pages.
        evidence=[]
        for rq,label,needle in RQS:
            match=None
            for index in range(4,7):
                text=' '.join(self.pages[index].split()); pos=text.lower().find(needle)
                if pos>=0:
                    match={'page':index+1,'quote':text[max(0,pos-60):pos+len(needle)+160]};break
            if match is None: raise ValueError('参考论文RQ证据未找到：'+rq)
            evidence.append({'rq':rq,'dimension':label,'evidence_id':'REF:'+rq,**match,
                'scope':'reference_protocol_only','candidate_findings':None})
        model_rows=[];model_errors=[]
        if self.llm:
            from .slr_extract import ModelExtractor
            extractor=ModelExtractor(self.llm)
            reference_evidence=[{'id':f'REF:PAGE:{i+1}','page':i+1,'text':' '.join(text.split())[:7000]}
                for i,text in enumerate(self.pages) if 10<=i<27]
            reference=await extractor.extract({'id':'REF','title':state['protocol']['reference']['title']},
                reference_evidence,state['protocol']['research_questions'],reference=True)
            model_rows.append(reference)
            self.output.mkdir(parents=True,exist_ok=True)
            (self.output/'model_REF.json').write_text(json.dumps(reference,ensure_ascii=False,indent=2),encoding='utf8')
            self.event('extracted_REF')
            for paper in [p for p in state['papers'] if screen(p)[0]!='excluded' and p.get('abstract')][:self.model_papers]:
                self.event('model_extract_'+paper['id'])
                try:
                    row=await extractor.extract(paper,[{'id':paper['id']+':ABSTRACT','text':paper['abstract'][:6000]}],
                        state['protocol']['research_questions'])
                except (ValueError,ModelError) as exc:
                    # Preserve valid earlier extractions even when a later item exhausts the budget.
                    model_errors.append({'paper_id':paper['id'],'error':str(exc) if isinstance(exc,ModelError) or str(exc)=='MODEL_CALL_BUDGET_EXCEEDED' else '抽取失败'})
                    if str(exc)=='MODEL_CALL_BUDGET_EXCEEDED':break
                    continue
                model_rows.append(row)
                (self.output/('model_'+paper['id']+'.json')).write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf8')
                self.event('extracted_'+paper['id'])
            usage=self.llm.store.get(self.llm.rid)
            return {'extraction':evidence,'model_extractions':model_rows,'model_errors':model_errors,
                'model_usage':{'model':self.llm.settings.model,'calls':usage['model_calls'],'tokens':usage['usage']}}
        return {'extraction':evidence,'model_extractions':[],'model_usage':{},'model_errors':[]}
    async def synthesis(self,state):
        self.event('synthesis')
        pending=sum(r['status']=='manual_needed' for r in state['screening']); excluded=len(state['screening'])-pending
        text=['# PaperAgent：神经代码翻译综述协议演练','',
            ('执行性质：本地PDF解析 + 在线元数据检索 + DeepSeek证据绑定抽取。' if self.llm else
             '执行性质：真实本地PDF解析 + 在线元数据小规模检索 + 确定性规则流程；未调用DeepSeek。'),
            '参考论文：arXiv:2505.07425v1。该论文是协议依据，不计入本次初级研究。','',
            '## 本次运行',f'- 去重后候选：{len(state["papers"])}；规则排除：{excluded}；待全文复核：{pending}；确认纳入：0。',
            '- 原作者报告57篇，本次未复现其完整研究集合。检索按每源上限截断，不是穷尽检索。',
            '- 仅连接原始数据库中的arXiv；Crossref为补充。其余5个原始数据库、前后向滚雪球尚未执行。',
            '- 元数据由实际API响应解析，未逐条二次核验。摘要不能支持全文质量评分或实验结论。','',
            '## 按论文逻辑执行',
            '1. 固定7个RQ、检索式与纳排规则（原文第5—7页）。',
            '2. 检索arXiv与Crossref，保存参数、响应和来源状态；失败不算成功。',
            '3. DOI/arXiv标识去重；未知语言、篇幅、评估与版本关系留待复核。',
            '4. 按表1保留10项评价：二元±1、三元-1/0/+1，阈值8；未知用null，不作0分。',
            '5. 建立RQ证据矩阵；启用模型时抽取参考论文结果片段和候选摘要，候选全文尚未抽取。',
            '6. 生成有限范围报告，并检查遗漏环节；两名人工独立评价与协商未完成。','',
            '## 七个研究问题的原文定位']
        text += [f'- {r["rq"]}：{r["dimension"]}；PDF第{r["page"]}页，证据 `{r["evidence_id"]}`。' for r in state['extraction']]
        if state.get('model_extractions'):
            text += ['', '## DeepSeek实际抽取结果',json.dumps(state['model_usage'],ensure_ascii=False),
                '以下为模型生成、引文位置已匹配的待复核抽取。位置匹配不证明概括含义正确；参考综述的发现不替代候选全文。']
            for row in state['model_extractions']:
                text += ['',f'### {row["paper_id"]}：{row["title"]}',f'证据范围：{row["scope"]}']
                if row.get('rejected_facts'):text += ['校验拒绝的维度：'+json.dumps(row['rejected_facts'],ensure_ascii=False)]
                text += [f'- **{f["dimension"]}**：{f["value"]}（证据 `{f["evidence_id"]}`）\n  > {f["quote"]}' for f in row['facts']]
            if state.get('model_errors'):text+=['','未完成的抽取：'+json.dumps(state['model_errors'],ensure_ascii=False)]
        text += ['', '## 本次候选（尚未纳入）']+[f'- {p["id"]}：[{p["title"]}]({p["url"]})（{p.get("year") or "年份未知"}）。' for p in state['papers']]
        text += ['', '## 来源执行状态']+[f'- {s["source"]}：{s["status"]}；记录数 {s.get("rows", "—")}。' for s in state['sources']]
        text += ['', '## 下一步验收条件','取得候选全文并逐项绑定页码证据；两名评审独立填写评分、处理分歧；补齐原数据库与滚雪球；对模型抽取作人工语义核验后再综合候选研究结果。',
            '', '说明：PDF页眉的ACM模板年份与占位DOI不能作为正式出版证据。日期过滤与Crossref词法检索均是已记录的方法偏差。']
        return {'report':'\n'.join(text)+'\n'}
    async def audit(self,state):
        self.event('audit')
        checks={'reference_hash_matched':True,'seven_rqs':len(state['extraction'])==7,
            'unknown_scores_preserved':all(q['total'] is None and q['decision']=='pending' for q in state['quality']),
            'all_source_requests_succeeded':all(s['status']=='succeeded' for s in state['sources'][:2]),
            'model_called':bool(state.get('model_extractions')),'model_usage':state.get('model_usage',{}),
            'model_documents':len(state.get('model_extractions',[])),
            'quote_matches':sum(len(r['facts']) for r in state.get('model_extractions',[])),
            'rejected_facts':sum(len(r.get('rejected_facts',[])) for r in state.get('model_extractions',[])),
            'model_errors':state.get('model_errors',[]),
            'semantic_verified':False,'confirmed_included':0,'full_slr_reproduced':False,
            'human_review_completed':False,'status':'needs_review'}
        self.output.mkdir(parents=True,exist_ok=True)
        for name,value in [('protocol',state['protocol']),('sources',state['sources']),('candidates',state['papers']),
                           ('screening',state['screening']),('quality',state['quality']),('rq_evidence',state['extraction']),('audit',checks)]:
            (self.output/(name+'.json')).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
        candidate_extraction=[{'paper_id':p['id'],'status':'awaiting_full_text',
            'fields':{field:None for field in state['protocol']['data_extraction_fields']},
            'rq_findings':{rq:None for rq,_,_ in RQS},'evidence':[]} for p in state['papers']
            if screen(p)[0]!='excluded']
        (self.output/'candidate_extraction.json').write_text(json.dumps(candidate_extraction,ensure_ascii=False,indent=2),encoding='utf8')
        (self.output/'model_extractions.json').write_text(json.dumps(state.get('model_extractions',[]),ensure_ascii=False,indent=2),encoding='utf8')
        (self.output/'report.md').write_text(state['report'],encoding='utf8')
        for name,rows in [('screening',state['screening']),('quality',[{'paper_id':q['paper_id'],**q['scores'],'total':q['total'],'decision':q['decision']} for q in state['quality']])]:
            if rows:
                with (self.output/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        return {'audit':checks}
    def graph(self,saver=None):
        graph=StateGraph(State); nodes=['protocol','search','screening','quality','extraction','synthesis','audit']
        for name in nodes:graph.add_node(name,getattr(self,name))
        graph.add_edge(START,nodes[0])
        for left,right in zip(nodes,nodes[1:]):graph.add_edge(left,right)
        graph.add_edge(nodes[-1],END)
        return graph.compile(checkpointer=saver)

async def run(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    llm=None
    if args.deepseek:
        from .settings import Settings
        from .store import Store
        from .llm import DeepSeek
        settings=Settings();store=Store(settings.data/'slr')
        if not settings.api_key:raise ValueError('请先在本地.env配置DeepSeek密钥')
        rid=store.create({'mode':'slr_deepseek','limit':args.limit,'model_papers':args.model_papers})
        llm=DeepSeek(settings,store,rid)
    replay=ProtocolReplay(args.pdf,output,args.limit,llm=llm,model_papers=args.model_papers)
    # Checkpoint contains local protocol/metadata only; never the PDF bytes or API key.
    try:
        async with AsyncSqliteSaver.from_conn_string(str(output/'checkpoints.sqlite3')) as saver:
            result=await replay.graph(saver).ainvoke({}, {'configurable':{'thread_id':datetime.now(timezone.utc).isoformat()}})
        if llm:store.update(rid,status='needs_review',result=result['audit'])
    except Exception:
        if llm:store.update(rid,status='failed',error='SLR流程失败；保留检查点及已成功的逐篇抽取')
        raise
    print(json.dumps(result['audit'],ensure_ascii=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf',required=True);parser.add_argument('--output',required=True)
    parser.add_argument('--limit',type=int,choices=range(1,21),default=8)
    parser.add_argument('--deepseek',action='store_true',help='向官方DeepSeek发送公开参考论文片段与候选摘要进行抽取')
    parser.add_argument('--model-papers',type=int,choices=range(1,9),default=4)
    asyncio.run(run(parser.parse_args()))
