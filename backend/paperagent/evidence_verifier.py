"""Verify each claim, then try the corresponding public arXiv PDF for missing support."""
import asyncio
import hashlib
import json
import re
from typing import Literal

import httpx
from pydantic import BaseModel, Field

from .llm import ModelError
from .retrieval import extract_pdf, rank_fulltext, retrieve, retrieval_variant
from .slr_extract import normalize, validate_evidence

ARXIV_ID = re.compile(r'(?:\d{4}\.\d{4,5}|[a-z][a-z0-9.-]*/\d{7})(?:v[1-9]\d*)?', re.I)
PDF_LIMIT = 12 * 1024 * 1024
REFERENCE_FREE = re.compile(r'\breference[\s‑–-]*free\b|\breferenceless\b|without (?:gold |ground.truth )?references?|无参考|无需参考答案', re.I)
HUMAN_JUDGMENT = re.compile(r'human (?:ground.truth|judg\w*|rat\w*|annotat\w*|evaluat\w*|expert\w*|label\w*)|human.?(?:annotated|labeled|judged|rated|evaluated)|人工(?:评估|标注|评级)|人类(?:判断|评估)', re.I)
COMPARISON = re.compile(r'agree\w*|correlat\w*|align\w*|consisten\w*|compar\w*|versus|\bvs\b|outperform\w*|inter.annotator|差异|一致|相关|优于|比较', re.I)
METRIC_TARGET = re.compile(r'指标|度量|\bmetrics?\b|\bmeasures?\b',re.I)
RELIABILITY = re.compile(r'可靠|局限|有效性|敏感性|reliab\w*|limitation\w*|validity|sensitivity',re.I)
EVALUATOR_SIGNAL = re.compile(
    r'\bmetrics?\b|\bevaluat(?:or|ors|ion method|ion methods)\b|\bjudg(?:e|es|ment|ments)\b|'
    r'\bfaithfulness (?:score|metric)\b|\bmeasure\w*\b|inter.annotator|'
    r'(?:correlation|agreement) with (?:human|expert)|指标|评估器|评分方法', re.I)
FACTUAL_OUTCOME = re.compile(r'事实性|幻觉|忠实|事实错误|factual\w*|hallucinat\w*|faithful\w*|groundedness',re.I)
RETRIEVAL_EFFECT = re.compile(r'(?:检索质量.*影响|retrieval quality.*(?:effect|impact|influenc))',re.I)
MULTIHOP = re.compile(r'多跳|\bmulti[\s-]*hop\b',re.I)
GENERIC_SCORE = re.compile(r'\bF1\b|F1分数|饱和度|review saturation',re.I)
EVIDENCE_METRIC = re.compile(r'evidence recall|retrieval recall|retrieval precision|supporting.fact recall|证据召回|检索召回|检索精度',re.I)
ATTRIBUTION_QUESTION = re.compile(r'归因|\battribution\b|\bprovenance\b',re.I)
BENCHMARK_QUESTION = re.compile(r'基准|\bbenchmarks?\b',re.I)
TOOL_RETRIEVAL = re.compile(r'tool retrieval|工具检索|工具推荐',re.I)


def comparison_issue(question, quote):
    """For human-versus-reference-free RQs, require direct comparative evidence."""
    if not (REFERENCE_FREE.search(question) and HUMAN_JUDGMENT.search(question) and COMPARISON.search(question)):
        return ''
    if not all(pattern.search(quote) for pattern in (REFERENCE_FREE,HUMAN_JUDGMENT,COMPARISON)):
        return '引文没有同时给出无参考评估、人工评估与两者的直接比较或一致性结果'
    return ''


def off_scope_metric(question, text):
    if ATTRIBUTION_QUESTION.search(question) and BENCHMARK_QUESTION.search(question) and TOOL_RETRIEVAL.search(text):
        if not re.search(r'evidence attribution|source attribution|citation attribution|证据归因|来源归因',text,re.I):
            return '工具检索基准没有评价生成答案对检索证据的归因'
    if not (GENERIC_SCORE.search(text) and FACTUAL_OUTCOME.search(question)):
        return ''
    if RETRIEVAL_EFFECT.search(question) and not FACTUAL_OUTCOME.search(text):
        return '任务分数或综述饱和度未直接衡量生成答案的事实性或幻觉'
    if MULTIHOP.search(question) and not (FACTUAL_OUTCOME.search(text) or EVIDENCE_METRIC.search(text)):
        return '通用任务分数没有区分证据检索与答案忠实性'
    return ''


def scope_issue(question, quote):
    issue=comparison_issue(question,quote)
    if issue:
        return issue
    if METRIC_TARGET.search(question) and RELIABILITY.search(question) and not EVALUATOR_SIGNAL.search(quote):
        return '引文陈述模型或系统结果，未给出评价指标、评估器或其可靠性证据'
    return off_scope_metric(question,quote)


def eligible_passage(question,text):
    return not comparison_issue(question,text) and (
        not (METRIC_TARGET.search(question) and RELIABILITY.search(question)) or bool(EVALUATOR_SIGNAL.search(text)))


class AbstractVerdict(BaseModel):
    id: str
    verdict: Literal['supported', 'partial', 'unsupported']
    reason: str = Field(max_length=350)
    missing_details: list[str] = Field(default_factory=list,max_length=5)


class AbstractReview(BaseModel):
    rows: list[AbstractVerdict] = Field(max_length=8)


class FulltextMatch(BaseModel):
    id: str
    chunk_id: str
    quote: str = Field(min_length=12,max_length=500)
    reason: str = Field(max_length=350)


class FulltextReview(BaseModel):
    rows: list[FulltextMatch] = Field(max_length=8)

class DiscoveredClaim(BaseModel):
    chunk_id: str
    summary: str = Field(min_length=5,max_length=400)
    quote: str = Field(min_length=12,max_length=500)


class Discovery(BaseModel):
    rows: list[DiscoveredClaim] = Field(max_length=5)


def arxiv_pdf_url(paper):
    identifier = paper.get('arxiv_id') or ''
    doi = paper.get('doi') or ''
    if not identifier and doi.lower().startswith('10.48550/arxiv.'):
        identifier = doi[len('10.48550/arxiv.'):]
    if ARXIV_ID.fullmatch(identifier):
        return 'https://arxiv.org/pdf/' + identifier
    return None


async def open_pdf(pipe, url):
    key = 'oa-arxiv-v1:' + url
    cached = pipe.store.cached(key)
    if cached is not None:
        return cached
    async with httpx.AsyncClient(timeout=25,follow_redirects=False,
                                 headers={'User-Agent':'PaperAgent/0.1 open scholarly PDF verification'}) as client:
        async with client.stream('GET',url) as response:
            response.raise_for_status()
            blob = bytearray()
            async for chunk in response.aiter_bytes():
                blob.extend(chunk)
                if len(blob)>PDF_LIMIT:
                    raise ValueError('开放PDF超过大小限制')
    _, chunks = await asyncio.to_thread(extract_pdf, bytes(blob))
    pipe.store.cache(key,chunks)
    return chunks


def match_in_chunk(summary, quote, chunk):
    validate_evidence({'facts':[{'dimension':'claim','value':summary,'quote':quote,
                                'evidence_id':chunk['id']}]}, [{'id':chunk['id'],'text':chunk['text']}])


class EvidenceVerifier:
    def __init__(self, pipe, papers):
        self.pipe = pipe
        self.papers = {p['id']:p for p in papers}

    def claim_cache_key(self, question, row, abstract):
        payload=[self.pipe.settings.model,question,row['paper_id'],
                 normalize(row['summary']),normalize(row['quote']),abstract]
        return 'abstract-verdict-v3:'+hashlib.sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest()

    async def review_discovered(self, question, rows):
        pending=[]; accepted=[]; cache_hits=0
        for row in rows:
            key_data=[self.pipe.settings.model,question,row['source_url'],normalize(row['summary']),normalize(row['quote'])]
            key='fulltext-claim-v1:'+hashlib.sha256(json.dumps(key_data,ensure_ascii=False).encode()).hexdigest()
            cached=self.pipe.store.cached(key,max_age=None)
            if cached is None:
                pending.append((key,row))
            else:
                cache_hits+=1
                if cached.get('verdict')=='supported' and not cached.get('missing_details'):
                    accepted.append({**row,'semantic_verified':True,'verification_reason':cached['reason']})
        if not pending:
            return accepted,0,cache_hits
        try:
            result=await self.pipe.ask(
                '逐条核验原文是否直接回答RQ，且完整支持主张。比较型问题须含比较对象、实测结果，'
                '指标和数字必须出现在引文中。缺失条件列为missing_details；只在完整支持时给supported。',
                {'question':question,'claims':[{'id':f'E{i}','claim':r['summary'],'quote':r['quote']}
                    for i,(_,r) in enumerate(pending,1)]},AbstractReview)
        except (ModelError,ValueError):
            return accepted,len(pending),cache_hits
        decisions={d['id']:d for d in result['rows']}
        missing=0
        for i,(key,row) in enumerate(pending,1):
            verdict=decisions.get(f'E{i}')
            if not verdict:
                missing+=1
                continue
            self.pipe.store.cache(key,verdict)
            if verdict['verdict']=='supported' and not verdict.get('missing_details'):
                accepted.append({**row,'semantic_verified':True,'verification_reason':verdict['reason']})
        return accepted,missing,cache_hits

    async def discover_from_fulltext(self,item,*,pdf_limit=2,chunk_transform=None,prior_lexical=None):
        snippets=[]; pdfs=[]; rows=[]; retryable_errors=0; rankers=[]; pools={}
        hybrid=retrieval_variant(getattr(self.pipe,'settings',None))=='milvus-on-gap-v1'
        attempted=set()
        for paper_id in item.get('selected_paper_ids',[]):
            url=arxiv_pdf_url(self.papers.get(paper_id,{}))
            if not url:
                continue
            if len(pdfs)>=pdf_limit:
                break
            try:
                chunks=await open_pdf(self.pipe,url)
                if chunk_transform:
                    chunks=chunk_transform(chunks)
                pdfs.append({'paper_id':paper_id,'url':url,'status':'opened'})
            except Exception as exc:
                pdfs.append({'paper_id':paper_id,'url':url,'status':'unavailable','error':type(exc).__name__})
                continue
            eligible=[c for c in chunks if eligible_passage(item['question'],c['text'])]
            pools[paper_id]=(url,eligible)
            hits,ranker=await rank_fulltext(self.pipe,item['query']+' '+item['question'],eligible,
                          k=2 if hybrid else 3)
            rankers.append(ranker)
            snippets.extend({**chunk,'id':f'{paper_id}:D{i}','url':url,'paper_id':paper_id}
                            for i,chunk in enumerate(hits,1))
            attempted.update((url,c['page'],normalize(c['text'])) for c in hits)
        cache_hits=0; supplement_count=0
        if hybrid and prior_lexical is not None:
            # Resuming a completed lexical checkpoint requires the same caller-supplied
            # RQ/corpus; recheck each stored quote and page before preserving it.
            rows=[]
            for row in prior_lexical:
                pool=pools.get(row.get('paper_id'))
                if not pool or not row.get('semantic_verified'):
                    continue
                url,chunks=pool
                if row.get('source_url') != url+f'#page={row.get("page")}':
                    continue
                if any(c.get('page')==row['page'] and normalize(row['quote']) in normalize(c['text']) for c in chunks):
                    rows.append(row)
            cache_hits=len(rows)
        else:
            rows,errors=await self.extract_discovered(item,snippets,chunk_transform)
            retryable_errors+=errors
        if hybrid:
            if prior_lexical is None:
                rows,errors,cache_hits=await self.review_discovered(item['question'],rows)
                retryable_errors+=errors
            if not rows and not retryable_errors:
                query=item['query']+' '+item['question']
                by_paper=[]
                # Rank unseen eligible text by paper before merging to preserve source diversity.
                for paper_id,(url,chunks) in pools.items():
                    unseen=[c for c in chunks if (url,c['page'],normalize(c['text'])) not in attempted]
                    if not unseen:
                        continue
                    hits,ranker=await rank_fulltext(self.pipe,query,unseen,k=2,supplement=True)
                    rankers.append(ranker)
                    if ranker=='milvus':
                        by_paper.append([{**row,'url':url,'paper_id':paper_id} for row in hits])
                merged=[hits[i] for i in range(2) for hits in by_paper if i<len(hits)][:4]
                if merged:
                    supplements=[{**row,'id':f"{row['paper_id']}:M{i}"} for i,row in enumerate(merged,1)]
                    supplement_count=len(supplements)
                    novel,errors=await self.extract_discovered(item,supplements,chunk_transform)
                    retryable_errors+=errors
                    rows,errors,hits_cached=await self.review_discovered(item['question'],novel)
                    retryable_errors+=errors
                    cache_hits+=hits_cached
        return {**item,'rows':rows,'status':'completed' if rows else 'insufficient',
                'message':None if rows else '摘要和已查开放全文均未取得足够证据',
                'verification':{'checked':0,'abstract_supported':0,'fulltext_supported':len(rows),
                                'insufficient':0,'pdfs':pdfs,'retryable_errors':retryable_errors,
                                'fulltext_rankers':rankers,'milvus_candidates':supplement_count,
                                'fulltext_claim_cache_hits':cache_hits}}

    async def extract_discovered(self,item,snippets,chunk_transform):
        rows=[]; retryable_errors=0
        if snippets:
            try:
                result=await self.pipe.ask(
                    '摘要没有可核验主张。只从已定位的开放全文片段提取能直接回答RQ的单一主张，'
                    '附能完整支持它的逐字连续原句和chunk_id。不要补造条件、数字或跨论文结论。若无直接证据，rows为空。禁止提供攻击指导。'
                    + ('比较证据的片段要同时包含两种评估对象及实测结果。优先提取能从表格逐值核对的定量比较，严格限定在论文的数据集与指标定义内。主张聚焦RQ指定指标，不要把整体对齐描述为某个指标的结果。quote选取该片段内最相关的连续原句，最多500字符。' if chunk_transform else ''),
                    {'question':item['question'],'snippets':snippets},Discovery)
            except (ModelError,ValueError):
                result={'rows':[]}
                retryable_errors+=1
            lookup={chunk['id']:chunk for chunk in snippets}
            for candidate in result['rows']:
                chunk=lookup.get(candidate['chunk_id'])
                if chunk is None:
                    continue
                if chunk_transform and len(chunk['text'])<=4600 and not scope_issue(item['question'],chunk['text']):
                    candidate={**candidate,'quote':chunk['text']}
                if scope_issue(item['question'],candidate['quote']):
                    continue
                try:
                    match_in_chunk(candidate['summary'],candidate['quote'],chunk)
                except ValueError:
                    continue
                page=chunk['page']
                rows.append({**candidate,'scope':'fulltext','paper_id':chunk['paper_id'],'page':page,
                             'source_url':chunk['url']+f'#page={page}','locator':chunk['paper_id']+f':PDF{page}',
                             'semantic_verified':False,'verification_status':'fulltext_supported',
                             'verification_reason':'从开放全文片段直接抽取'})
        return list({(r['source_url'],normalize(r['summary']),normalize(r['quote'])):r for r in rows}.values()),retryable_errors

    async def verify(self, item):
        source_ids=sorted(set(item.get('selected_paper_ids',[]))|{row['paper_id'] for row in item['rows']})
        source_metadata=[self.papers.get(pid,{}) for pid in source_ids]
        payload=[self.pipe.settings.model,item,source_metadata]
        if retrieval_variant(self.pipe.settings) != 'lexical':
            payload.append(retrieval_variant(self.pipe.settings))
        key='verified-rq-v6:'+hashlib.sha256(json.dumps(payload,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        cached=self.pipe.store.cached(key)
        if cached is not None:
            return {**cached,'verification':{**cached['verification'],'result_cache_hit':True}}
        result=await self.verify_once(item)
        if (result['verification'].get('retryable_errors',0)==0 and
            'lexical_fallback' not in result['verification'].get('fulltext_rankers',[]) and all(
            pdf['status']=='opened' for pdf in result['verification']['pdfs'])):
            self.pipe.store.cache(key,result)
        return result

    async def verify_once(self, item):
        pending = list({(r['paper_id'],normalize(r['summary']),normalize(r['quote'])):r for r in item['rows']}.values())
        if not pending:
            return await self.discover_from_fulltext(item)
        claims=[]; verdicts={}; keys={}; cache_hits=0; local_checks=0
        for index, row in enumerate(pending,1):
            eid=f'E{index}'
            paper=self.papers.get(row['paper_id'],{})
            abstract=paper.get('abstract','')
            issue=scope_issue(item['question'],row['quote'])
            try:
                match_in_chunk(row['summary'],row['quote'],{'id':row['paper_id'],'text':abstract})
            except ValueError:
                issue='原引文或数字未通过程序校验'
            if issue:
                local_checks+=1
                verdicts[eid]={'verdict':'unsupported','reason':issue}
                continue
            key=self.claim_cache_key(item['question'],row,abstract)
            cached=self.pipe.store.cached(key,max_age=None)
            if cached is not None:
                cache_hits+=1
                verdicts[eid]=cached
                continue
            keys[eid]=key
            claims.append({'id':eid,'claim':row['summary'],'quote':row['quote']})
        retryable_errors=0
        if claims:
            try:
                response=await self.pipe.ask(
                    '依次核验：quote是否直接回答RQ要测的对象或指标，再查它是否完整支持claim。'
                    '模型表现不等于评价指标有效性，单边案例不等于两种方法一致性。'
                    '缺失的范围、数字、比较或相关性列入missing_details。全部成立才给supported。禁止攻击指导。',
                    {'question':item['question'],'claims':claims},AbstractReview)
            except (ModelError, ValueError):
                response={'rows':[]}
            for row in response['rows']:
                if row['id'] in keys:
                    verdicts[row['id']]=row
                    self.pipe.store.cache(keys[row['id']],row)
            retryable_errors+=sum(eid not in verdicts for eid in keys)
        supported={}; insufficient={}
        for index,row in enumerate(pending,1):
            eid=f'E{index}'
            verdict=verdicts.get(eid,{'verdict':'unchecked','reason':'模型核验未完成'})
            if verdict.get('missing_details'):
                verdict={**verdict,'verdict':'partial','reason':'；'.join(verdict['missing_details'])[:350]}
            if verdict['verdict']=='supported':
                supported[eid]={**row,'verification_status':'abstract_supported','verification_reason':verdict['reason']}
            else:
                insufficient[eid]={'id':eid,'paper_id':row['paper_id'],'summary':row['summary'],'quote':row['quote'],
                                   'reason':verdict['reason'],'abstract_verdict':verdict['verdict']}
        pdfs=[]; snippets={}; attempted={}; rankers=[]
        for eid,row in insufficient.items():
            if off_scope_metric(item['question'],row['summary']):
                row['fulltext_status']='off_scope'
                continue
            paper_id=row['paper_id']
            url=arxiv_pdf_url(self.papers.get(paper_id,{}))
            if not url:
                row['fulltext_status']='no_arxiv_pdf'
                continue
            if url not in attempted:
                if len(attempted)>=2:
                    row['fulltext_status']='pdf_budget'
                    continue
                try:
                    attempted[url]=await open_pdf(self.pipe,url)
                    pdfs.append({'paper_id':paper_id,'url':url,'status':'opened'})
                except (httpx.HTTPError,ValueError):
                    attempted[url]=[]
                    pdfs.append({'paper_id':paper_id,'url':url,'status':'unavailable'})
                except Exception as exc:
                    attempted[url]=[]
                    pdfs.append({'paper_id':paper_id,'url':url,'status':'parse_failed','error':type(exc).__name__})
            row['fulltext_status']='no_support_found'
            if not attempted[url]:
                row['fulltext_status']='unavailable'
                continue
            eligible=[c for c in attempted[url] if eligible_passage(item['question'],c['text'])]
            hits,ranker=await rank_fulltext(self.pipe,item['query']+' '+row['summary']+' '+row['quote'],eligible,k=2)
            rankers.append(ranker)
            for i,chunk in enumerate(hits,1):
                key=(url,chunk['page'],chunk['text'])
                candidate=snippets.setdefault(key,{'id':f'{eid}:C{i}','claim_ids':[],'page':chunk['page'],
                                                  'text':chunk['text'],'url':url})
                candidate['claim_ids'].append(eid)
        if snippets:
            try:
                matches=await self.pipe.ask(
                    '尝试用同一论文的全文片段支持原主张。只返回原引文本身能完整支持且回应RQ的条目。'
                    '每项注明claim id、chunk_id、从单一片段逐字复制的连续引文quote和简短reason。'
                    '数字和比较条件须在原句中。证据不足时省略，不修改主张，不输出攻击指导。',
                    {'question':item['question'],
                     'claims':[{k:row[k] for k in ('id','summary')} for row in insufficient.values()],
                     'chunks':[{k:s[k] for k in ('id','claim_ids','text')} for s in snippets.values()]},FulltextReview)
            except (ModelError,ValueError):
                matches={'rows':[]}
                retryable_errors+=1
            lookup={s['id']:s for s in snippets.values()}
            for match in matches['rows']:
                eid=match['id']
                row=insufficient.get(eid)
                chunk=lookup.get(match['chunk_id'])
                if not row or not chunk or eid not in chunk['claim_ids']:
                    continue
                if scope_issue(item['question'],match['quote']):
                    continue
                try:
                    match_in_chunk(row['summary'],match['quote'],chunk)
                except ValueError:
                    continue
                original=pending[int(eid[1:])-1]
                supported[eid]={**original,'scope':'fulltext','quote':match['quote'],'page':chunk['page'],
                                'source_url':chunk['url']+f'#page={chunk["page"]}',
                                'locator':row['paper_id']+f':PDF{chunk["page"]}',
                                'verification_status':'fulltext_supported','verification_reason':match['reason']}
                del insufficient[eid]
        rows=[supported[f'E{i}'] for i in range(1,len(pending)+1) if f'E{i}' in supported]
        return {**item,'rows':rows,'insufficient_evidence':list(insufficient.values()),
                'status':'completed' if rows else 'insufficient',
                'verification':{'checked':len(pending),'abstract_supported':sum(r['scope']=='abstract' for r in rows),
                                'fulltext_supported':sum(r['scope']=='fulltext' for r in rows),
                                'insufficient':len(insufficient),'pdfs':pdfs,'cache_hits':cache_hits,
                                'locally_rejected':local_checks,'model_abstract_checks':len(claims),
                                'unique_fulltext_chunks':len(snippets),'retryable_errors':retryable_errors,
                                'fulltext_rankers':rankers}}
