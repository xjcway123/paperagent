"""The advanced topic-review graph. Each question owns its own failure boundary."""
import asyncio
import hashlib
import json
import re
from dataclasses import replace

from langgraph.graph import StateGraph, START, END
from .topic_review import TopicReview, ReviewState, EditedQueries
from .review_memory import inherit, YearSearch, fingerprint
from .review_scheduler import schedule, WORKERS
from .report_critic import review_section
from .evidence_verifier import EvidenceVerifier
from .gap_search import fill_evidence_gap, needs_independent_gap
from .sources import deduplicate, identity
from .models import Paper
from .workflow import bibliography
from .llm import ModelError


class AdvancedState(ReviewState, total=False):
    sections: dict
    reused: list[str]


def indexed(questions):
    return {f'RQ{i}': q for i,q in enumerate(questions,1)}


def source_ids(papers, records):
    keys = set().union(*(identity(Paper.model_validate(row)) for row in records))
    return [p['id'] for p in papers if identity(Paper.model_validate(p)) & keys]


def fail_item(rq,q,reason):
    return {'id':rq, **q, 'rows':[], 'status':'failed', 'message':reason,
            'selected_paper_ids':[]}


def uncited(reason):
    return {'markdown':reason,'issues':[reason],'used_paper_ids':[],
            'status':'needs_review','rounds':0,'trace':[],'used_evidence':[]}


class AdvancedReview(TopicReview):
    def __init__(self, settings, store, search, rid, llm=None):
        req = store.get(rid)['input']
        self.offline = req.get('offline_review',False)
        self.runtime = req.get("runtime","langgraph")
        self.parent = req.get('parent_run_id')
        if self.offline:
            from .offline_review import DemoModel, DemoSearch
            search, llm = DemoSearch(), DemoModel()
            settings = replace(settings, api_key='', model='offline-review-fixtures-1',
                               milvus_rank_url='')
        super().__init__(settings,store,YearSearch(search,req.get('since_year')),rid,llm)
        self.slots = asyncio.Semaphore(WORKERS)

    async def restore(self,state):
        return await inherit(self,state)

    async def expand(self,state):
        self.stage('rq_search','逐问题规划检索，优先补查关键的证据缺口')
        queries = {q['question']:q['query'] for q in state['plan']['questions']}
        edits = [q for q in state['approved_questions'] if q not in queries]
        if edits:
            try:
                replacements = (await self.ask(
                    '逐个将研究问题转换为英文检索词，顺序不变，输出 queries 数组。',edits,EditedQueries))['queries']
                if len(replacements)==len(edits):
                    queries.update(zip(edits,replacements))
            except (ModelError,ValueError):
                self.store.event(self.rid,'rq_search','warning','检索式转换失败，保留原问题')
        questions = []
        for q in state['approved_questions']:
            query = ' '.join(queries.get(q,'').split())
            questions.append({'question':q,'query':(query if len(query)>=3 and '://' not in query else q)[:180]})
        active = set(indexed(questions)) - set(state.get('reused',[]))
        return await self.search_questions(state,questions,active)

    async def search_questions(self,state,questions,active):
        jobs = await schedule(self,questions,state['papers'],state['request'],active_ids=active)
        traces = dict(state.get('research_traces',{}))
        ids = dict(state.get('rq_papers',{}))
        papers = state['papers'][:]
        statuses = [s for s in state['source_status'] if s.get('purpose') not in active]
        # A single writer assigns P IDs. Never reuse a worker-local D or C identifier.
        for rq,(records,sources,trace) in jobs.items():
            papers = deduplicate(papers+records,len(papers)+len(records))
            ids[rq] = source_ids(papers,records)
            traces[rq] = trace
            statuses.extend(dict(s,purpose=rq) for s in sources)
        added = papers[len(state['papers']):]
        cards = {**state['cards'], **await self.summaries(added)}
        return {'papers':papers,'cards':cards,'source_status':statuses,'rq_papers':ids,
                'research_traces':traces,'plan':{**state['plan'],'questions':questions}}

    async def bounded(self,stage,rq,op,fallback):
        async with self.slots:
            self.store.event(self.rid,stage,'status',f"{rq} · "+('核验证据' if stage=='rq_evidence' else '撰写与评审'))
            try:
                result = await asyncio.wait_for(op(),timeout=300)
            except Exception as exc:
                reason = ('等待超时' if isinstance(exc,TimeoutError) else
                          '模型或 Token 预算已用尽' if str(exc) in {'MODEL_CALL_BUDGET_EXCEEDED','TOKEN_BUDGET_EXCEEDED'} else
                          '当前问题处理失败')
                self.store.event(self.rid,stage,'warning',f'{rq} · {reason} ({type(exc).__name__})')
                result = fallback(reason)
            self.store.event(self.rid,stage,'status',f"{rq} · {result['status']}")
            return rq,result

    async def collect_evidence(self,state):
        self.stage('rq_evidence','并行核对每个问题的证据与原文')
        retry = state.get('retry_rq')
        questions = indexed(state['plan']['questions'])
        delta = {}
        if retry:
            delta = await self.search_questions(state,list(questions.values()),{retry})
            state = {**state,**delta}
        rows = dict(state.get('rq_evidence',{}))
        sections = dict(state.get('sections',{}))
        if retry:
            sections.pop(retry,None)
        papers = state['papers']
        active = [rq for rq in questions if rq not in rows]
        async def check(rq):
            q = questions[rq]
            trace = state['research_traces'][rq]
            chosen = state['rq_papers'][rq]
            if trace['stop_reason'] in {'worker_failed','worker_timeout','budget_exhausted','source_failed'} and not chosen:
                return fail_item(rq,q,'检索未完成，可单独重试')
            subset = [p for p in papers if p['id'] in chosen] if chosen else papers
            key = self.cache_key('evidence', [rq,q,subset,chosen])
            saved = self.store.cached(key)
            if saved is not None and not retry:
                return saved
            item = await self.evidence_for_rq(rq,q,subset,chosen,state['source_status'])
            if item['status']!='failed':
                item = await EvidenceVerifier(self,subset).verify(item)
                if not item['rows'] and item['verification'].get('retryable_errors'):
                    return {**item,'status':'failed','message':'核验请求未完成，请重试'}
                if item.get('rows') and not item['verification'].get('retryable_errors'):
                    self.store.cache(key,item)
            return item
        rows.update(await asyncio.gather(*(self.bounded('rq_evidence',rq,
                    lambda k=rq:check(k),lambda reason,k=rq:fail_item(k,questions[k],reason))
                    for rq in active)))
        statuses = list(state['source_status'])
        # Preserve the existing public full-text fallback. It shares the same RQ quota.
        new_cards = {}
        if not self.offline and state['request'].get('agentic_search') and 'arxiv' in state['request']['sources']:
            slot_key = f'review-scheduler:slots:{self.rid}'
            granted = set(self.store.cached(slot_key,max_age=None) or [])
            for rq in sorted(active,key=lambda k:-state['research_traces'][k]['priority']):
                item = rows[rq]
                independent = needs_independent_gap(item,papers)
                if (item['status']=='failed' or (not independent and item['status']!='insufficient')
                        or (rq not in granted and len(granted)>=2)):
                    continue
                trace = state['research_traces'][rq]
                if trace['rounds']>=2 or trace['stop_reason'] in {'duplicate_query','no_progress','no_new_paper'}:
                    continue
                granted.add(rq)
                self.store.cache(slot_key,sorted(granted))
                trace['rounds']+=1
                trace['decisions'].append('摘要核验未得到足够支撑，补查可公开访问的全文')
                try:
                    checked,expanded,more = await asyncio.wait_for(
                        fill_evidence_gap(self,item,papers,state['request']['sources'],independent=independent),
                        timeout=180)
                    rows[rq]=checked
                    statuses.extend(more)
                    papers=expanded
                except Exception as exc:
                    trace['decisions'].append('全文补查未完成，保留已核验结果')
                    self.store.event(self.rid,'rq_evidence','warning',rq+' · '+type(exc).__name__)
            new_cards = await self.summaries(papers[len(state['papers']):])
        ordered = {rq:rows[rq] for rq in questions}
        return {**delta,'rq_evidence':ordered,'sections':sections,'retry_rq':'',
                'papers':papers,'source_status':statuses,'cards':{**state['cards'],**new_cards},
                'research_traces':state['research_traces']}

    def cache_key(self,kind,parts):
        bits = json.dumps([fingerprint(self),parts],sort_keys=True,ensure_ascii=False)
        return f'advanced:{self.rid}:{kind}:'+hashlib.sha256(bits.encode()).hexdigest()

    async def critique(self,state):
        self.stage('rq_critic','逐段写作、独立评审，未通过的段落单独修订')
        sections = dict(state.get('sections',{}))
        async def one(rq):
            item=state['rq_evidence'][rq]
            if item['status']=='failed':
                return uncited('本项执行失败，可单独重试。')
            aspects=state['research_traces'][rq].get('aspects',[])
            key=self.cache_key('section',[item,aspects])
            saved=self.store.cached(key)
            if saved is not None:
                return saved
            section=await review_section(self,item,state['papers'],aspects=aspects)
            if section['status'] in ('approved','revised'):
                self.store.cache(key,section)
            return section
        sections.update(await asyncio.gather(*(self.bounded('rq_critic',rq,lambda k=rq:one(k),
                lambda reason:{**uncited(reason),'retryable':True})
                for rq in state['rq_evidence'] if rq not in sections)))
        return {'sections':{rq:sections[rq] for rq in state['rq_evidence']}}

    async def synthesize(self,state):
        self.stage('rq_synthesis','汇总通过核验的段落，生成实引清单')
        req = state['request']
        reused = state.get('reused',[])
        sections = state['sections']
        used = {pid for segment in sections.values() for pid in segment['used_paper_ids']}
        used.update(pid for pid in re.findall(r'\[(P\d+)\]',state['plan']['framework'])
                    if pid in state['review_ids'])
        refs = [p for p in state['papers'] if p['id'] in used]
        memory = {'project_id':req.get('project_id',self.rid),'version':req.get('version',1),
                  'parent_run_id':self.parent,'since_year':req.get('since_year'),'reused':reused,
                  'updated':[k for k in sections if k not in reused],'policy':fingerprint(self)}
        warnings = []
        report = [f"# {req['topic']} · v{memory['version']}"]
        if self.offline:
            warnings.append('固定模拟材料与模型响应，仅演示流程。未联网检索或调用真实模型。')
            report.append('> 离线示例 · '+warnings[0])
        if memory['since_year']:
            report.append(f"纳入范围为 {memory['since_year']} 年及以后，年份未知的文献已排除。")
        report += ['## 研究范围',state['plan']['framework']]
        for rq,item in state['rq_evidence'].items():
            s=sections[rq]
            report.extend([f"## {rq} {item['question']}",s['markdown']])
            if s['status'] in ('needs_review','insufficient'):
                warnings.append(f"{rq} · "+s['markdown'])
            elif s.get('unanswered'):
                warnings.append(f"{rq} · 尚缺核实结论的要点 "+'、'.join(s['unanswered']))
            if s['used_evidence']:
                report.append('### 引文依据')
                for card in s['used_evidence']:
                    locator = '摘要' if card['scope']=='abstract' else '全文第 '+', '.join(map(str,card['pages']))+' 页'
                    report.append(f"> [{card['paper_id']}] {locator} · "+' '.join(card['quote'].split()))
        report.extend(['## 实际引用文献',bibliography(refs) or '当前无通过核查的引用。'])
        report.append('各结论仅反映列出的材料与范围，正式引用前请核读原文。')
        result={'workflow':'review','demo':self.offline,'model_called':bool(self.store.get(self.rid)['model_calls']),
                'papers':state['papers'],'cited_paper_ids':[p['id'] for p in refs],
                'warnings':warnings,'critique':{'needs_revision':bool(warnings)},
                'report_markdown':'\n\n'.join(report),'review_plan':state['plan'],
                'review_ids':state['review_ids'],'paper_summaries':state['cards'],
                'rq_papers':state['rq_papers'],'rq_evidence':state['rq_evidence'],
                'research_traces':state['research_traces'],'source_status':state['source_status'],
                'sections':sections,'memory':memory,
                'evidence':[{'id':p['id']+':A1','paper_id':p['id'],'kind':'摘要','text':p['abstract']}
                            for p in state['papers'] if p.get('abstract')]}
        return {'result':result}

    def graph(self,checkpointer):
        graph=StateGraph(AdvancedState)
        if self.parent:
            graph.add_node('inherit',self.restore)
            graph.add_edge(START,'inherit')
            graph.add_edge('inherit','rq_search')
        else:
            for name,node in [('collect',self.collect),('library',self.library),
                              ('collect_more',self.add_papers),('summaries',self.read),
                              ('framework',self.framework),('confirm_rq',self.confirm)]:
                graph.add_node(name,node)
            graph.add_edge(START,'collect')
            graph.add_edge('collect','library')
            graph.add_conditional_edges('library',lambda s:'collect_more' if s['library_query'] else 'summaries',
                                        ['collect_more','summaries'])
            graph.add_edge('collect_more','library')
            graph.add_edge('summaries','framework')
            graph.add_edge('framework','confirm_rq')
            graph.add_edge('confirm_rq','rq_search')
        graph.add_node('rq_search',self.expand)
        graph.add_node('rq_evidence',self.collect_evidence)
        graph.add_node('rq_critic',self.critique)
        graph.add_node('rq_synthesis',self.synthesize)
        graph.add_edge('rq_search','rq_evidence')
        graph.add_edge('rq_evidence','rq_critic')
        graph.add_edge('rq_critic','rq_synthesis')
        graph.add_edge('rq_synthesis',END)
        return graph.compile(checkpointer=checkpointer)

