"""Bounded open-fulltext search for a verified RQ that still has no evidence."""
import hashlib
import json
import re
from pydantic import BaseModel, Field

from .evidence_verifier import (AbstractReview, EvidenceVerifier, REFERENCE_FREE, HUMAN_JUDGMENT,
                                COMPARISON, arxiv_pdf_url, eligible_passage)
from .llm import ModelError
from .models import Paper
from .retrieval import retrieve, retrieval_variant
from .sources import deduplicate, identity, norm_title
from .slr_extract import normalize


class GapQuery(BaseModel):
    query: str = Field(min_length=5,max_length=160)


def direct_comparison_rq(question):
    return bool(REFERENCE_FREE.search(question) and HUMAN_JUDGMENT.search(question) and COMPARISON.search(question))

def contiguous_pages(chunks):
    """Recover contiguous text across same-page chunk boundaries using exact overlap."""
    result=[]
    for chunk in chunks:
        if result and result[-1]['page']==chunk['page']:
            left,right=result[-1]['text'],chunk['text']
            overlap=next((width for width in range(min(160,len(left),len(right)),79,-1)
                          if left.endswith(right[:width])),0)
            if overlap:
                result[-1]={**chunk,'text':left+right[overlap:]}
                continue
        result.append(chunk)
    return [{**chunk,'text':normalize(chunk['text'])} for chunk in result]


def comparison_windows(chunks):
    normalized=contiguous_pages(chunks)
    # Prefer short, contiguous passages with both comparator names and an observed result.
    passages={}
    observed=re.compile(r'has shown|results? (?:show|indicate)|achiev\w*|observed|found that|consistent alignment',re.I)
    for chunk in normalized:
        sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z]|\d+\s+[A-Z])|(?<=Conclusion )(?=[A-Z])',chunk['text'])
        for start in range(len(sentences)):
            for end in range(start+1,min(start+7,len(sentences))+1):
                span=normalize(' '.join(sentences[start:end]))
                if len(span)>900:
                    break
                if all(pattern.search(span) for pattern in (REFERENCE_FREE,HUMAN_JUDGMENT,COMPARISON,observed)):
                    passages[(chunk['page'],span)]={**chunk,'text':span}
                    break
    selected=[]
    for chunk in sorted(passages.values(),key=lambda c:len(c['text'])):
        if not any(old['page']==chunk['page'] and old['text'] in chunk['text'] for old in selected):
            selected.append(chunk)
    tables=[chunk for chunk in normalized if len(chunk['text'])<=4600
            and all(pattern.search(chunk['text']) for pattern in
                    (REFERENCE_FREE,HUMAN_JUDGMENT,COMPARISON))
            and re.search(r'\bTable\s+\d+',chunk['text'],re.I)
            and len(re.findall(r'\b0\.\d+\b',chunk['text']))>=3]
    return tables[:1] or selected[:1] or normalized


def study_representatives(rows, papers):
    """Count a publication at most once, and merge known shared evaluation samples."""
    catalog = {p['id']: p for p in papers}
    groups = []
    for row in rows:
        paper = catalog.get(row['paper_id'], {})
        keys = {row['paper_id']}
        if paper.get('title'):
            keys.add('title:'+norm_title(paper['title']))
            keys.update(identity(Paper.model_validate(paper)))
        if row.get('study_dataset'):
            keys.add('dataset:'+norm_title(row['study_dataset']).replace('_',''))
        keys.update('dataset:'+norm_title(sample).replace('_','') for sample in row.get('study_sample_keys',[]))
        related = [(ids, members) for ids, members in groups if keys & ids]
        members = [row]
        for ids, previous in related:
            keys.update(ids)
            members.extend(previous)
            groups.remove((ids, previous))
        groups.append((keys, members))
    return [max(members,key=lambda r:(bool(r.get('semantic_verified')),
            len(re.findall(r'\d+(?:\.\d+)?',r.get('summary',''))))) for _,members in groups]


def needs_independent_gap(item, papers):
    rows = item.get('rows',[])
    return (bool(rows) and direct_comparison_rq(item['question'])
            and len(study_representatives(rows,papers)) < 2
            and not item.get('independent_gap'))


async def fill_evidence_gap(pipe, item, papers, enabled_sources, *, independent=False):
    if independent and not needs_independent_gap(item,papers):
        return item,papers,[]
    if not independent and (item['status']!='insufficient' or item['rows']):
        return item,papers,[]
    if 'arxiv' not in enabled_sources:
        return item,papers,[]
    rq = item['id']
    identity_set = [sorted(identity(Paper.model_validate(p))) for p in papers]
    digest=hashlib.sha256(json.dumps([item['question'],identity_set,pipe.settings.model],ensure_ascii=False).encode()).hexdigest()
    prior=study_representatives(item['rows'],papers) if independent else []
    if independent:
        digest=hashlib.sha256(json.dumps([digest,prior],sort_keys=True).encode()).hexdigest()
    version='independent-gap-v17' if independent else 'open-gap-v8'
    key=f'{version}:{pipe.rid}:{rq}:{digest}'
    if retrieval_variant(pipe.settings) != 'lexical':
        key += ':' + retrieval_variant(pipe.settings)
    saved=pipe.store.cached(key)
    if saved is not None:
        return saved['item'],saved['papers'],saved['sources']
    question=item['question']
    rag_comparison=direct_comparison_rq(question) and bool(re.search(r'(?<![a-z0-9])RAG(?![a-z0-9])',question,re.I))
    if independent and rag_comparison:
        queries=[
            '"human judgments" AND all:"faithfulness" AND all:"RAG"',
            '"reference free" AND all:"human" AND (ti:"RAG" OR all:"retrieval augmented generation")',
        ]
    elif rag_comparison:
        queries=[
            '"reference free" AND ti:"evaluation" AND ti:"question answering" AND all:"RAG"',
            '"reference free" AND all:"human" AND all:"RAG"',
        ]
    else:
        try:
            plan=await pipe.ask(
                '输出一条简短英文检索式，聚焦当前RQ中尚未取得的直接结果、对照或衡量指标。不要输出URL。',
                {'question':question,'missing':[r['reason'] for r in item.get('insufficient_evidence',[])][:4]},GapQuery)
            queries=[plan['query']]
        except (ModelError,ValueError):
            queries=[item['query']]
    records=[]; statuses=[]
    for query in queries:
        found, source=await pipe.search.search(query,['arxiv'],8)
        records.extend(found)
        statuses.extend(dict(s,purpose=rq+' · 缺口补检') for s in source)
        pipe.store.event(pipe.rid,'rq_evidence','research_tool',
            {'rq':rq,'tool':'search_papers','query':query,
             'sources':[{'name':s['source'],'status':s['status'],'rows':s.get('rows',0)} for s in source]})
    candidates=deduplicate(records,len(records))
    combined=deduplicate(papers+candidates,len(papers)+len(candidates))
    source_ids=set().union(*(identity(Paper.model_validate(p)) for p in candidates))
    matching=[p for p in combined if arxiv_pdf_url(p) and identity(Paper.model_validate(p))&source_ids]
    comparison=direct_comparison_rq(question)
    documents=[{'paper_id':p['id'],'text':p['title']+' '+p['abstract']} for p in matching]
    ranked=retrieve(item['query']+' '+('reference-free human judgments agreement comparison' if comparison else question),
                    documents,k=12)
    by_id={p['id']:p for p in matching}
    def priority(row):
        paper=by_id[row['paper_id']]
        title=paper['title']
        focused = rag_comparison and bool(REFERENCE_FREE.search(paper['abstract']) and
            re.search(r'evaluat\w*',title,re.I) and re.search(r'question answering',title,re.I))
        return bool(focused),eligible_passage(question,row['text']),row['score']
    ranked.sort(key=priority,reverse=True)
    initial={r['paper_id'] for r in item.get('verification',{}).get('pdfs',[])}
    fresh=[p['paper_id'] for p in ranked if p['paper_id'] not in initial]
    revisited=[p['id'] for p in papers if p['id'] in initial and arxiv_pdf_url(p)
               and REFERENCE_FREE.search(p['abstract'])
               and HUMAN_JUDGMENT.search(p['abstract']+' '+p['title'])]
    if independent:
        covered={r['paper_id'] for r in prior}
        covered_titles={norm_title(p['title']) for p in papers if p['id'] in covered}
        pool=[p for p in combined if arxiv_pdf_url(p) and p['id'] not in covered
              and norm_title(p['title']) not in covered_titles]
        if rag_comparison:
            pool=[p for p in pool if re.search(r'\bRAG\b|retrieval.augmented generation',p['title']+' '+p['abstract'],re.I)]
        pool.sort(key=lambda p: (
            bool(REFERENCE_FREE.search(p['abstract']) and HUMAN_JUDGMENT.search(p['abstract'])),
            bool(re.search(r'faithful|factual|grounded|verifiab',p['title']+' '+p['abstract'],re.I)), p['id'] in by_id),reverse=True)
        selected=[p['id'] for p in pool[:3]]
    else:
        selected=(revisited[:1]+fresh)[:3]
    if independent:
        from .study_bundle import verify_bundles
        recovered=await verify_bundles(pipe,question,[p for pid in selected for p in combined
                                                    if p['id']==pid],prior)
    else:
        recovered=await EvidenceVerifier(pipe,combined).discover_from_fulltext(
            {**item,'selected_paper_ids':selected},pdf_limit=3,
            chunk_transform=comparison_windows if comparison else None)
    rows=recovered['rows']
    decisions=recovered.get('decisions',[])
    unchecked=[r for r in rows if not r.get('semantic_verified')]
    if unchecked and not independent:
        try:
            reviewed=await pipe.ask(
                '复核候选引文是否直接回答RQ并完整支持主张。方法介绍、研究计划和同领域结果不算直接证据。'
                '比较型RQ必须明确两方及实测比较结果；没有实测就拒绝。逐条给出判定和缺失细节。',
                {'question':question,'claims':[{'id':f'E{i}','claim':r['summary'],'quote':r['quote']}
                                              for i,r in enumerate(unchecked,1)]},AbstractReview)
            decisions=reviewed['rows']
            accepted={r['id'] for r in decisions if r['verdict']=='supported' and not r.get('missing_details')}
            rows=[r for r in rows if r.get('semantic_verified')]+[
                {**r,'semantic_verified':True} for i,r in enumerate(unchecked,1) if f'E{i}' in accepted]
        except (ModelError,ValueError):
            rows=[r for r in rows if r.get('semantic_verified')]
            recovered['verification']['retryable_errors']+=1
    attempted=recovered['verification']['pdfs']
    note={'queries':queries,'candidates':len(candidates),'pdfs':attempted,'accepted':len(rows),
          'rejected':recovered.get('rejected',len(recovered['rows'])-len(rows)),'decisions':decisions}
    pipe.store.event(pipe.rid,'rq_evidence','status',f'{rq} · 定向全文补检保留 {len(rows)} 条')
    verified={**item.get('verification',{})}
    verified['fulltext_supported']=verified.get('fulltext_supported',0)+len(rows)
    result={**item,'rows':rows,'status':'completed' if rows else 'insufficient',
            'message':None if rows else '已定向检查开放全文，仍缺少直接支持RQ的证据',
            'verification':verified,'gap_search':note}
    if independent:
        unique=study_representatives(prior+rows,combined)
        note.update({'studies_before':len(prior),'studies_after':len(unique),'passage_cache_hits':recovered.get('passage_cache_hits',0),
                     'rejection_cache_hits':recovered.get('rejection_cache_hits',0),
                     'screening_rejections':recovered.get('screening_rejections',[])})
        result={**item,'rows':unique,'independent_gap':note}
    # Keep a complete citation catalog with the cached rows so the caller can resolve every paper ID.
    if (all(p['status']=='opened' for p in attempted) and not recovered['verification'].get('retryable_errors')
            and 'lexical_fallback' not in recovered['verification'].get('fulltext_rankers', [])):
        pipe.store.cache(key,{'item':result,'papers':combined,'sources':statuses})
    return result,combined,statuses
