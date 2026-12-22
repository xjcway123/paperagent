"""Deep Agents tool loop restricted to per-RQ academic retrieval."""
import json
from time import perf_counter

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, convert_to_openai_messages
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field, PrivateAttr

from .llm import ModelError
from .retrieval import retrieve
from .sources import deduplicate
from .local_ops import excerpt
from .skills import load as skill
from .slr_extract import validate_evidence

ALLOWED = {'save_search_plan', 'read_research_memory', 'search_papers'}

class GroundedClaim(BaseModel):
    paper_id: str
    summary: str = Field(min_length=1,max_length=600)
    quote: str = Field(min_length=8,max_length=500)


class Coverage(BaseModel):
    complete: bool
    gaps: list[str] = Field(max_length=5)
    rows: list[GroundedClaim] = Field(max_length=5)


class Screening(BaseModel):
    rows: list[GroundedClaim] = Field(max_length=4)

class FixedAssessment(BaseModel):
    accepted: list[GroundedClaim] = Field(max_length=4)
    coverage: Coverage
    critical_gap: bool


def grounded_rows(rows, papers):
    evidence=[{'id': p['id'], 'text': p['abstract']} for p in papers]
    passed=[]
    for row in rows:
        try:
            validate_evidence({'facts':[{'dimension':'research', 'value':row['summary'],
                'quote':row['quote'], 'evidence_id':row['paper_id']}]}, evidence)
        except ValueError:
            continue
        passed.append({**row,'scope':'abstract','locator':row['paper_id']+':A1','semantic_verified':False})
    return passed


async def fixed_first(pipe, rq, question, library, sources, *, allow_escalation):
    """Screen fixed results and assess the combined pool in one structured request."""
    harness = ResearchHarness(pipe, rq, question, library, sources, coverage={}, search_limit=1, turn_limit=3)
    key = harness.key + ':fixed'
    snapshot = pipe.store.cached(key, max_age=None)
    if snapshot is None:
        started=perf_counter()
        records, statuses = await pipe.search.search(question['query'], sources, 2)
        assessment_ok=True
        search_ms=round((perf_counter()-started)*1000)
        candidates = [{**p, 'id':f'C{i}'} for i,p in enumerate(deduplicate(records,4),1) if p['abstract']]
        try:
            decision = await pipe.ask(
                '筛选固定检索候选，并判断现有论文加通过筛选的候选能否回答RQ。'
                'accepted只选摘要直接回答RQ至少一部分的C编号，必须给出连续原句。主题相似、不同应用、只提术语均排除。'
                'coverage.rows记录直接支持RQ的原句，可使用论文库P编号或已接受的C编号。'
                'critical_gap仅在缺少足以改变结论的核心比较、主要结果或关键限定条件时为true；一般背景或补充案例缺失不算。'
                'critical_gap为true时给出具体且可检索的gaps。只进行文献总结，不提供攻击或漏洞利用指导。',
                {'question':question['question'],'library':harness.library,
                 'candidates':[{k:p[k] for k in ('id','title','abstract')} for p in candidates]}, FixedAssessment)
        except (ModelError,ValueError):
            assessment_ok=False
            decision={'accepted':[],'coverage':{'complete':False,'gaps':['筛选或覆盖判定未完成'],'rows':[]},'critical_gap':False}
        accepted_rows = {r['paper_id']:r for r in grounded_rows(decision['accepted'],candidates)}
        accepted = [p for p in candidates if p['id'] in accepted_rows][:2]
        coverage = decision['coverage']
        rows = grounded_rows(coverage['rows'],harness.library+accepted)
        complete = bool(coverage['complete'] and not coverage['gaps'] and rows and len(rows)==len(coverage['rows']))
        critical = bool(not complete and decision['critical_gap'] and coverage['gaps'])
        screened = {'tool':'screen_candidates',
                    'accepted':[{'title':p['title'],'quote':accepted_rows[p['id']]['quote'],
                                 'reason':accepted_rows[p['id']]['summary']} for p in accepted],
                    'rejected_papers':[p['title'] for p in records if p['title'] not in {a['title'] for a in accepted}]}
        assessment={'tool':'assess_library','sufficient':complete,'gaps':coverage['gaps'],
                    'supported_rows':len(rows),'library_ids':[p['id'] for p in harness.library]}
        fixed_call={'tool':'search_papers','elapsed_ms':search_ms,'query':question['query'],'papers':[p['title'] for p in records],
                    'sources':[{'name':s['source'],'status':s['status'],'rows':s.get('rows',0)} for s in statuses]}
        snapshot={'assessed':assessment_ok,'accepted':accepted,'sources':statuses,'critical_gap':critical,'gaps':coverage['gaps'],
                  'calls':[fixed_call,screened,assessment]}
        if assessment_ok and any(s['status']=='succeeded' for s in statuses):
            pipe.store.cache(key,snapshot)
        for record in snapshot['calls']:
            pipe.store.event(pipe.rid,'rq_search','research_tool',{'rq':rq,**record})
    trace={'plan':['固定检索','筛选候选并核对关键证据'],'calls':list(snapshot['calls']),
           'status':'completed' if snapshot.get('assessed',True) and any(s['status']=='succeeded' for s in snapshot['sources']) else 'partial','critical_gap':snapshot['critical_gap'],'escalated':False}
    records, statuses = list(snapshot['accepted']), list(snapshot['sources'])
    if snapshot['critical_gap'] and allow_escalation:
        # Preflight already ran against the screened fixed results.
        harness.memory['coverage']={'complete':False,'gaps':snapshot['gaps'],'rows':[]}
        harness.library += [{k:p[k] for k in ('id','title','abstract')} for p in records]
        extra, extra_status, agent_trace = await harness.run()
        trace['escalated']=True
        trace['plan'] += agent_trace['plan']
        trace['calls'] += agent_trace['calls']
        trace['status']=agent_trace['status']
        # The old entry point still returns the complete pool. Mark new, screened
        # contributions only, so a duplicate from a second search gets no boost.
        first_count = len(deduplicate(records,len(records)))
        records=deduplicate(records+extra,len(records)+len(extra))
        for added in records[first_count:]:
            added['_supplement'] = True
        statuses+=extra_status
    elif snapshot['critical_gap']:
        note={'tool':'harness_status','message':'存在关键缺口，本轮 Deep Agents 名额已用完'}
        trace['calls'].append(note)
    return records, statuses, trace


class DeepSeekResearchModel(BaseChatModel):
    """Reuse PaperAgent's provider, accounting and timeout policy."""
    client: object
    turn_limit: int = 6
    _turns: int = PrivateAttr(default=0)

    @property
    def _llm_type(self):
        return 'paperagent-deepseek'

    def bind_tools(self, tools, **kwargs):
        schemas = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=[t for t in schemas if t.get('function', {}).get('name') in ALLOWED])

    def _generate(self, *args, **kwargs):
        raise NotImplementedError('Use the async research runner')

    async def _agenerate(self, messages, stop=None, run_manager=None, tools=None, **kwargs):
        self._turns += 1
        if self._turns > self.turn_limit:
            raise ModelError('已达到此RQ的规划轮次上限')
        message = await self.client.chat(convert_to_openai_messages(messages), tools=tools)
        calls = []
        for call in message.get('tool_calls') or []:
            function = call['function']
            if function['name'] not in ALLOWED:
                raise ModelError('模型请求了未授权工具')
            try:
                args = json.loads(function['arguments'])
            except (ValueError, TypeError):
                raise ModelError('工具参数不是有效的JSON') from None
            if not isinstance(args, dict):
                raise ModelError('工具参数必须为对象')
            calls.append({'name': function['name'], 'args': args, 'id': call['id']})
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content=message.get('content') or '', tool_calls=calls))])


class ResearchHarness:
    def __init__(self, pipe, rq, question, papers, sources, *, coverage=None, search_limit=2,
                 turn_limit=6, namespace='', blocked_queries=()):
        self.pipe = pipe
        self.rq = rq
        self.question = question
        self.sources = list(dict.fromkeys(sources))
        self.search_limit = search_limit
        self.turn_limit = turn_limit
        version = 'hybrid' if coverage is not None else 'v2'
        self.key = f'rq-research-{version}:{pipe.rid}:{rq}'
        if namespace:
            self.key += ':' + namespace
        self.blocked_queries = {' '.join(q.split()).casefold() for q in blocked_queries}
        self.memory = pipe.store.cached(self.key, max_age=None) or {
            'plan': [], 'calls': [], 'queries': [], 'papers': [], 'sources': []}
        if coverage is not None:
            self.memory.setdefault('coverage', coverage)
        ranked = retrieve(question['query'] + ' ' + question['question'], [
            {'id': p['id'], 'text': p['title'] + ' ' + p['abstract']} for p in papers if p.get('abstract')
        ], k=8)
        by_id = {p['id']:p for p in papers}
        self.library = [{k:by_id[row['id']][k] for k in ('id','title','abstract')} for row in ranked]

    async def assess_library(self):
        if 'coverage' in self.memory:
            return
        try:
            assessment = await self.pipe.ask(
                skill('coverage'),
                {'question':self.question['question'],'papers':self.library}, Coverage) if self.library else {'complete':False,'gaps':['没有检索到可用的库内摘要'],'rows':[]}
        except (ModelError, ValueError):
            assessment = {'complete':False,'gaps':['库内证据覆盖评估未完成'],'rows':[]}
        rows = grounded_rows(assessment['rows'],self.library)
        complete = (assessment['complete'] and not assessment['gaps'] and len(rows)==len(assessment['rows'])
                    and len({row['paper_id'] for row in rows})>=2)
        gaps = assessment['gaps'] or ([] if complete else ['现有可定位原句未充分覆盖研究问题'])
        self.memory['coverage'] = {'complete':complete,'gaps':gaps,'rows':rows,
                                  'selected_paper_ids':[p['id'] for p in self.library]}
        self.record('assess_library', sufficient=complete, gaps=gaps, supported_rows=len(rows),
                    library_ids=[p['id'] for p in self.library])

    async def screen(self, records):
        candidates = [{**p,'id':f'C{i}'} for i,p in enumerate(records,1) if p.get('abstract')]
        try:
            decision = await self.pipe.ask(
                skill('screen'),
                {'question':self.question['question'],'gaps':self.memory['coverage']['gaps'],
                 'papers':[{k:p[k] for k in ('id','title','abstract')} for p in candidates]}, Screening) if candidates else {'rows':[]}
        except (ModelError, ValueError):
            self.record('screen_candidates', message='筛选未完成，候选未进入证据池',
                        rejected_papers=[p['title'] for p in records])
            return []
        approved = {row['paper_id']:row for row in grounded_rows(decision['rows'],candidates)}
        self.record('screen_candidates', accepted=[{'title':p['title'],'quote':approved[p['id']]['quote'],
                    'reason':approved[p['id']]['summary']} for p in candidates if p['id'] in approved],
                    rejected_papers=[p['title'] for i,p in enumerate(records,1) if f'C{i}' not in approved])
        return [p for p in candidates if p['id'] in approved]

    def record(self, name, **detail):
        entry = {'tool': name, **detail}
        self.memory['calls'].append(entry)
        self.pipe.store.cache(self.key, self.memory)
        self.pipe.store.event(self.pipe.rid, 'rq_search', 'research_tool', {'rq': self.rq, **entry})

    async def run(self, *, retry=False):

        async def save_search_plan(steps: list[str]) -> str:
            """Save one to three short academic search and evidence selection steps."""
            plan = [s.strip()[:200] for s in steps[:3] if s.strip()]
            if not plan:
                return '请提供至少一个有效步骤。'
            self.memory['plan'] = plan
            self.record('save_search_plan', steps=plan)
            return '计划已保存。'

        async def read_research_memory() -> str:
            """Read the current RQ's saved queries and relevant papers from the existing library."""
            self.record('read_research_memory', query_count=len(self.memory['queries']),
                        library_ids=[p['id'] for p in self.library])
            return json.dumps({'plan': self.memory['plan'], 'queries': self.memory['queries'],
                               'library': [{'id': p['id'], 'excerpt': excerpt(p['abstract'],self.question['question'])} for p in self.library[:4]],
                               'results': [p['title'] for p in self.memory['papers']]}, ensure_ascii=False)

        async def search_papers(query: str) -> str:
            """Run one bounded scholarly metadata search against the selected academic sources."""
            query = ' '.join(query.split())
            normalized = query.casefold()
            if not self.memory['plan']:
                return '请先保存检索计划。'
            if self.memory['coverage']['complete']:
                return '库内证据已覆盖RQ，无需补检。'
            if not 3 <= len(query) <= 180 or '://' in query:
                return '请输入3至180字符的文献关键词。'
            if normalized in self.blocked_queries:
                self.record('harness_status',status='duplicate',message='已跳过前几轮用过的检索式')
                return '该查询已在前面执行，请只针对尚未覆盖的要点改写查询。'
            if len(self.memory['queries']) >= self.search_limit or normalized in self.memory['queries']:
                return '检索预算已满或查询重复。请用已有结果完成任务。'
            start = perf_counter()
            # Reserve the query before awaiting to enforce the cap under parallel tool calls.
            self.memory['queries'].append(normalized)
            try:
                records, statuses = await self.pipe.search.search(query, self.sources, 2)
            except Exception:
                self.record('search_papers', query=query, status='failed', elapsed_ms=round((perf_counter()-start)*1000), papers=[])
                return '学术来源检索失败。'
            added = []
            accepted = await self.screen(deduplicate(records,4))
            for candidate in accepted:
                prior = self.memory['papers']
                combined = deduplicate(prior + [candidate], len(prior) + 1)
                if len(combined) > len(prior):
                    self.memory['papers'] = combined
                    added.append(candidate)
                    break
            self.memory['sources'].extend(statuses)
            self.record('search_papers', query=query, elapsed_ms=round((perf_counter() - start) * 1000),
                        sources=[{'name': s['source'], 'status': s['status'], 'rows': s.get('rows', 0)} for s in statuses],
                        papers=[p['title'] for p in added])
            return json.dumps([{'title': p['title'], 'abstract': excerpt(p['abstract'],query,850)} for p in added], ensure_ascii=False)

        await self.assess_library()
        if self.memory['coverage']['complete']:
            self.memory['finished'] = True
            self.memory['plan'] = ['核对论文库摘要覆盖情况', '复用已有证据生成RQ总结']
            self.pipe.store.cache(self.key,self.memory)
        if retry and not any(s['status'] == 'succeeded' for s in self.memory['sources']):
            self.memory['queries'] = []
        if not self.memory.get('finished'):
            tools=[save_search_plan, read_research_memory, search_papers]
            system=skill('plan').format(limit=self.search_limit)
            payload=json.dumps({**self.question,'gaps':self.memory['coverage']['gaps']},ensure_ascii=False)
            try:
                if getattr(self.pipe,'runtime','langgraph')=='lite':
                    from .lite_runtime import AgentLoop
                    def emit(kind,detail):
                        self.pipe.store.event(self.pipe.rid,'rq_search','lite_'+kind,{'rq':self.rq,**detail})
                    await AgentLoop(self.pipe.llm,tools,self.turn_limit,emit=emit).run(system,payload)
                else:
                    from deepagents import create_deep_agent
                    model=DeepSeekResearchModel(client=self.pipe.llm,turn_limit=self.turn_limit)
                    agent=create_deep_agent(model=model,tools=tools,system_prompt=system)
                    await agent.ainvoke({'messages':[{'role':'user','content':payload}]},
                                        config={'recursion_limit':14})
                if not self.memory['plan'] or not any(s['status']=='succeeded' for s in self.memory['sources']):
                    self.record('harness_status', status='partial', message='未完成规划或检索')
                else:
                    self.memory['finished'] = True
                    self.pipe.store.cache(self.key, self.memory)
            except ModelError as exc:
                self.record('harness_status', status='partial', message=str(exc))
            except Exception as exc:
                self.record('harness_status', status='partial', message=type(exc).__name__)
        trace = {k: self.memory[k] for k in ('plan', 'calls', 'queries')}
        trace['coverage'] = self.memory['coverage']
        trace['status'] = 'completed' if self.memory.get('finished') else 'partial'
        return self.memory['papers'], self.memory['sources'], trace
