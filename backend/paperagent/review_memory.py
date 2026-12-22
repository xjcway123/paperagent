"""Explicit project lineage. A child reads an immutable snapshot, never unrelated runs."""
import hashlib
import json
from contextlib import closing
from .sources import deduplicate
from .store import dumps
from .retrieval import retrieval_variant

POLICY = 'review-p0-1'


def fingerprint(pipe):
    return hashlib.sha256(dumps([POLICY, pipe.settings.model,
        retrieval_variant(pipe.settings), pipe.settings.milvus_policy]).encode()).hexdigest()


def branch(store, parent, questions, refresh, query, year):
    old = parent['input']
    result = parent['result']
    project = result.get('memory', {}).get('project_id') or parent['id']
    request = {**old, 'parent_run_id':parent['id'], 'project_id':project,
               'since_year':year, 'resume_questions':questions, 'refresh':sorted(refresh),
               'additional_query':query, 'advanced_review':True, 'library_first':True,
               'hybrid_search':True, 'verify_evidence':True}
    # The API is single-user. Re-opened siblings get unique versions, too.
    with closing(store.connect()) as db, db:
        db.execute('''CREATE TABLE IF NOT EXISTS review_history(
            project TEXT, version INTEGER, run TEXT PRIMARY KEY, parent TEXT, snapshot TEXT,
            UNIQUE(project,version))''')
        db.execute('BEGIN IMMEDIATE')
        version = db.execute('SELECT coalesce(max(version),1)+1 FROM review_history WHERE project=?',
                             (project,)).fetchone()[0]
        request['version'] = version
        import uuid
        from .store import now
        child = uuid.uuid4().hex
        db.execute('INSERT INTO runs(id,input,status,stage,created_at,updated_at) VALUES(?,?,?,?,?,?)',
                   (child,dumps(request),'queued','queued',now(),now()))
        snapshot = {k:result.get(k,{}) for k in ('papers','review_plan','review_ids','paper_summaries',
            'rq_papers','rq_evidence','sections','research_traces','memory','source_status')}
        db.execute('INSERT INTO review_history VALUES(?,?,?,?,?)',
                   (project,version,child,parent['id'],dumps(snapshot)))
    store.event(child,'queued','status',f'已建立独立版本 v{version}，上版结果保留')
    return child


def snapshot(store, rid):
    with closing(store.connect()) as db:
        row = db.execute('SELECT snapshot FROM review_history WHERE run=?',(rid,)).fetchone()
    if not row:
        raise ValueError('未找到研究版本，无法复用')
    return json.loads(row[0])


class YearSearch:
    def __init__(self, search, since):
        self.upstream = search
        self.since = since

    async def search(self, query, sources, limit):
        records, statuses = await self.upstream.search(query, sources, limit)
        if self.since is None:
            return records, statuses
        accepted = [r for r in records if (r.get('year') or 0) >= self.since]
        return accepted, [{**s, 'since_year':self.since,
                            'year_excluded':len(records)-len(accepted)} for s in statuses]


async def inherit(pipe, state):
    req = state['request']
    parent = snapshot(pipe.store,pipe.rid)
    history = parent.get('memory', {})
    since = req.get('since_year')
    query = req.get('additional_query')
    changed_scope = since != history.get('since_year')
    old = parent['papers']
    # If a filter is relaxed, re-admit eligible records from ancestors in this branch.
    archive = old[:]
    if changed_scope:
        link, ancestor = req['parent_run_id'], history.get('parent_run_id')
        seen = set()
        while ancestor and link not in seen:
            seen.add(link)
            prior = snapshot(pipe.store, link)
            archive.extend(prior['papers'])
            link, ancestor = ancestor, prior.get('memory',{}).get('parent_run_id')
    papers = [p for p in archive if not since or (p.get('year') or 0) >= since]
    statuses = list(parent.get('source_status') or []) if not changed_scope else []
    if query:
        extra, source = await pipe.search.search(query,req['sources'],req['max_papers'])
        papers += extra
        statuses.extend(dict(s,purpose='增量检索') for s in source)
    papers = deduplicate(papers, len(papers))
    unchanged = (not changed_scope and history.get('policy')==fingerprint(pipe)
                 and not query and [p['id'] for p in papers]==[p['id'] for p in old])
    # Abstract cards are carried forward only if the paper and its text are unchanged.
    card_by_source = {(p.get('doi'),p.get('arxiv_id'),p['title'],p['abstract']):
                      parent['paper_summaries'].get(p['id']) for p in old}
    cards = {}
    for p in papers:
        match = card_by_source.get((p.get('doi'),p.get('arxiv_id'),p['title'],p['abstract']))
        if match and history.get('policy') == fingerprint(pipe):
            cards[p['id']] = {**match,'paper_id':p['id']}
    cards.update(await pipe.summaries([p for p in papers if p['id'] not in cards]))
    old_plan = parent['review_plan']
    by_text = {q['question']:f'RQ{i}' for i,q in enumerate(old_plan['questions'],1)}
    reused, sections, evidence, traces, ids = [], {}, {}, {}, {}
    questions = req['resume_questions']
    for index, question in enumerate(questions,1):
        rq = f'RQ{index}'
        original = by_text.get(question)
        item = parent['rq_evidence'].get(original)
        segment = parent['sections'].get(original)
        if (not unchanged or question in req['refresh'] or not item or item['status']=='failed'
                or not segment or segment['status']=='needs_review' or segment.get('retryable')):
            continue
        evidence[rq] = {**item, 'id':rq}
        sections[rq] = segment
        ids[rq] = parent['rq_papers'].get(original,[])
        traces[rq] = {**parent['research_traces'].get(original,{}),
                      'reused_from':original, 'elapsed_ms':0, 'rounds':0,
                      'decisions':[f'沿用上版 {original} 的已核验结果，本版未重复检索'],
                      'calls':[], 'stop_reason':'reused'}
        reused.append(rq)
    plan = {**old_plan}
    if changed_scope or query or list(by_text)!=questions:
        plan['framework'] = '按本版已确认的问题逐项整理证据、比较条件与尚存的研究缺口。'
    pipe.stage('inherit',f"版本 v{req['version']} 沿用 {len(reused)} 个问题，更新 {len(questions)-len(reused)} 个")
    return {'papers':papers,'cards':cards,'review_ids':[p['id'] for p in papers
            if p['publication_type']=='review' or 'survey' in p['title'].lower()],
            'plan':plan,'approved_questions':questions,'rq_papers':ids,
            'rq_evidence':evidence,'sections':sections,'research_traces':traces,
            'reused':reused,'source_status':statuses}

