import {useState} from 'react'
import {ArrowRight, ChevronDown, GitBranch, LoaderCircle, Plus, X} from 'lucide-react'
import Markdown from 'react-markdown'

export type ReviewMemory = {
  project_id: string
  version: number
  parent_run_id?: string|null
  reused: string[]
  updated: string[]
  since_year?: number|null
}
export type ReviewSection = {
  unanswered?: string[]
  trace?: {draft?:{text:string}[],round?:number,issues?:string[]}[]
  claims?: {text:string,aspects?:string[],evidence_ids:string[]}[]
  used_evidence?: {id:string,paper_id:string,scope:string,quote:string,pages:number[]}[]
  retryable?: boolean
  markdown: string
  status: 'approved'|'revised'|'needs_review'|'insufficient'
  rounds: number
  issues: string[]
  used_paper_ids: string[]
}
export type PlanTrace = {
  candidates?: {title:string,kept:boolean,aspects:string[],reason:string}[]
  aspects?: string[]
  gaps?: string[]
  priority?: number
  decisions?: string[]
  rounds?: number
  elapsed_ms?: number
  stop_reason?: string
  status: string
}
export type Revision = {
  questions: string[]
  refresh: string[]
  query?: string
  since_year: number|null
}
export type ReviewData = {
  memory?: ReviewMemory
  sections?: Record<string,ReviewSection>
  research_traces?: Record<string,PlanTrace>
  review_plan?: {questions: {question:string}[]}
  rq_evidence?: Record<string,{question:string;status:string}>
}

const clean = (q:string) => q.trim().replace(/\s+/g,' ')
const questionsOf = (data:ReviewData) => data.review_plan?.questions.map(q=>q.question) ||
  Object.entries(data.rq_evidence||{}).sort(([a],[b])=>a.localeCompare(b,'en',{numeric:true})).map(([,q])=>q.question)

type RevisionProps = {
  data: ReviewData
  offline: boolean
  busy: boolean
  onOpen: (id:string)=>void
  onRevise: (input:Revision)=>Promise<void>
}

export function RevisionPanel({data, offline, busy, onOpen, onRevise}:RevisionProps){
  const {memory}=data
  const original=questionsOf(data).map(clean)
  const [editing,setEditing]=useState(false)
  const [questions,setQuestions]=useState(original)
  const [refresh,setRefresh]=useState<string[]>([])
  const [query,setQuery]=useState('')
  const [year,setYear]=useState(String(memory?.since_year??''))
  const [error,setError]=useState('')
  const values=questions.map(clean)
  const scopeChanged=!!query.trim()||(year?Number(year):null)!==(memory?.since_year??null)
  const reuse:string[]=[],update:string[]=[]
  values.forEach((text,index)=>{
    const oldId='RQ'+(original.indexOf(text)+1)
    const evidence=data.rq_evidence?.[oldId]
    const section=data.sections?.[oldId]
    const canReuse=!scopeChanged && !!memory && !refresh.includes(text) && evidence && evidence.status!=='failed'
      && section && !section.retryable && section.status!=='needs_review'
    ;(canReuse?reuse:update).push('RQ'+(index+1))
  })
  const invalid=values.some(q=>q.length<5 || q.length>250) ? '每个研究问题需 5 到 250 字。' :
    new Set(values).size!==values.length ? '请合并重复的研究问题。' :
    query.includes('://') ? '请填写补检关键词，不使用网址。' :
    query.trim() && clean(query).length<3 ? '补检语句至少 3 个字符。' :
    year && (!/^\d{4}$/.test(year) || Number(year)<1900 || Number(year)>2100) ? '起始年份请填写 1900 至 2100 之间的整数。' : ''
  const submit = async () => {
    if (busy||invalid) return
    setError('')
    try {
      await onRevise({questions:values,refresh:refresh.filter(q=>values.includes(q)),since_year:year?Number(year):null,
        ...(query.trim()?{query:query.trim()}:{})})
    } catch(e){setError((e as Error).message)}
  }
  if (!original.length) return null
  return <div className="rev-panel">
    <div className="rev-overview">
      <div className="rev-versions">
        <GitBranch size={16}/>
        <strong>第 {memory?.version??1} 版</strong>
        {memory?.since_year&&<span>自 {memory.since_year} 年起</span>}
        {memory?.parent_run_id&&<>
          <span>复用 {memory.reused.length} 项 · 更新 {memory.updated.length} 项</span>
          <button disabled={busy} onClick={()=>onOpen(memory.parent_run_id!)}>查看上一版</button>
        </>}
      </div>
      <button className="rev-toggle" aria-expanded={editing} disabled={busy} onClick={()=>setEditing(!editing)}>
        继续研究 <ChevronDown size={14}/>
      </button>
    </div>
    {editing&&<div className="rev-body">
      <h3>基于当前报告生成新版本</h3>
      <p>修改或新增问题，保留未改动问题的可用证据。勾选「重新检索」可强制更新指定问题。原报告会保留在最近任务中。</p>
      {questions.map((q,i)=>{
        const originalQuestion=original.includes(values[i])
        return <div className="rev-row" key={i}>
          <label htmlFor={'revision-rq-'+i}>RQ{i+1}</label>
          <textarea id={'revision-rq-'+i} rows={2} placeholder="输入研究问题" maxLength={250} value={q} disabled={busy}
            onChange={e=>setQuestions(questions.map((prev,j)=>i===j?e.target.value:prev))}/>
          {originalQuestion ? <label className="rev-check">
            <input type="checkbox" checked={refresh.includes(values[i])} disabled={busy}
              onChange={e=>setRefresh(e.target.checked?[...refresh,values[i]]:refresh.filter(x=>x!==values[i]))}/>重新检索
          </label> : <span className="rev-recompute">将更新</span>}
          <button className="rev-remove" title="移除问题" aria-label={'移除 RQ'+(i+1)} disabled={busy||questions.length===1}
            onClick={()=>setQuestions(questions.filter((_,j)=>j!==i))}><X size={16}/></button>
        </div>
      })}
      <button className="rev-add" disabled={busy||questions.length>=10} onClick={()=>setQuestions([...questions,''])}><Plus size={15}/>新增问题</button>
      <div className="rev-filters">
        <label>补检语句（可选）<input value={query} placeholder="输入补充检索的关键词" disabled={busy} maxLength={180} onChange={e=>setQuery(e.target.value)}/></label>
        <label>起始年份（含）<input value={year} inputMode="numeric" disabled={busy} placeholder="不限" maxLength={4} onChange={e=>setYear(e.target.value)}/></label>
      </div>
      {!invalid&&<div className="rev-preview" aria-live="polite">
        <div><strong>预计复用</strong>{reuse.join('、')||'无'}</div>
        <div><strong>预计更新</strong>{update.join('、')||'无'}</div>
        <small>{scopeChanged?'调整年份范围或增加检索语句后，全部问题将重新核对。':'按新版编号预估。问题有改动、上次失败或仍待复核时会更新。模型和检索设置变化也可能影响复用。'}</small>
      </div>}
      <p>{offline?'本次继续使用固定样例，不调用在线服务。':'提交后将直接运行，在线模型按接口计费。'}</p>
      {(invalid||error)&&<p className="rev-validation" role="alert">{invalid||error}</p>}
      <div className="rev-submit">
        <button className="rev-cancel" disabled={busy} onClick={()=>setEditing(false)}>收起</button>
        <button className="primary" disabled={busy||!!invalid} onClick={submit}>
          {busy?<LoaderCircle size={14} className="spin"/>:<ArrowRight size={14}/>}生成新版本
        </button>
      </div>
    </div>}
  </div>
}

const sectionStatus:Record<string,string> = {
  approved:'评审通过', revised:'已修订', needs_review:'待人工复核', insufficient:'证据不足', failed:'执行失败',
}
const reason:Record<string,string> = {
  agent_disabled:'未启用智能补检',slot_limit:'补检名额已用完',no_new_paper:'没有新增论文',
  round_limit:'达到轮次上限',source_failed:'来源请求失败',duplicate_query:'检索式重复',
  worker_timeout:'子任务超时',worker_failed:'子任务失败',
  covered:'已覆盖必答要点', sufficient:'证据已充分', no_progress:'未获得新证据', no_new_evidence:'未获得新证据',
  budget_exhausted:'已达预算上限', max_rounds:'已达轮次上限', failed:'执行失败', reused:'复用已有结果',
}
type RetryProps={disabled:boolean;offline:boolean;onRetry:(id:string)=>void}
export function SectionRetry({id,disabled,offline,onRetry}:RetryProps&{id:string}){
  const [confirming,setConfirming]=useState(false)
  return <div className="rev-retry">
    {!confirming?<button className="rev-toggle" disabled={disabled} onClick={()=>setConfirming(true)}>仅重跑 {id} 评审</button>:<>
      <span>复用已提取的证据，仅重新评审 {id}。{!offline&&'在线模型按接口计费。'}</span>
      <button className="primary" disabled={disabled} onClick={()=>{setConfirming(false);onRetry(id)}}>确认重跑</button>
      <button className="rev-cancel" onClick={()=>setConfirming(false)}>取消</button>
    </>}
  </div>
}
export function ReviewDetails({data,onPaper,...retry}:RetryProps&{data:ReviewData;onPaper:(id:string)=>void}){
  const questions=questionsOf(data)
  return <div className="rq-overview">
    <p>各问题独立处理。检索记录说明资料从何而来，评审记录展示最终采纳的结论和引用。重要判断仍需核对原文。</p>
    {questions.map((question,i)=>{
      const id='RQ'+(i+1)
      const trace=data.research_traces?.[id]
      const section=data.sections?.[id]
      const reused=data.memory?.reused.includes(id)
      const status=data.rq_evidence?.[id]?.status==='failed'?'failed':section?.status
      return <details key={id} className="rq-card" open={i===0}>
        <summary>
          <b>{id}</b><strong>{question}</strong>
          {reused&&<span className="rq-status">沿用上一版</span>}
          <span className={'rq-status '+status}>{section?.retryable&&status!=='failed'?'评审失败':status?sectionStatus[status]||status:'未完成评审'}</span>
          <ChevronDown size={15}/>
        </summary>
        <div className="rq-body">
          {trace&&<div className="rq-meta">
            {trace.priority!=null&&<span>优先级 {trace.priority} / 5</span>}
            {trace.rounds!=null&&<span>补检 {trace.rounds} 轮</span>}
            {trace.elapsed_ms!=null&&!reused&&<span>检索耗时 {trace.elapsed_ms} ms</span>}
            {section&&<span>修订 {section.rounds} 轮</span>}
            {trace.stop_reason&&<span>停止原因 · {reason[trace.stop_reason]||trace.stop_reason}</span>}
          </div>}
          {!!trace?.aspects?.length&&<p><strong>必答要点</strong>{trace.aspects.join('、')}</p>}
          {!!trace?.gaps?.length&&<p><strong>检索缺口</strong>{trace.gaps.join('、')}</p>}
          {!!trace?.decisions?.length&&<><strong>调度记录</strong><ol>{trace.decisions.map((d,j)=><li key={j}>{d}</li>)}</ol></>}
          {!!trace?.candidates?.length&&<details className="rq-final"><summary>候选文献取舍 · {trace.candidates.length} 篇</summary>
            <ul>{trace.candidates.map((c,j)=><li key={j}><b>{c.kept?'入选':'未选'}</b> · {c.title}<br/>{c.reason} {c.aspects.join('、')}</li>)}</ul>
          </details>}
          {!!section?.issues?.length&&<><strong>评审意见</strong><ul>{section.issues.map((item,j)=><li key={j}>{item}</li>)}</ul></>}
          {!!section?.unanswered?.length&&<p><strong>尚无核实结论</strong>{section.unanswered.join('、')}</p>}
          {!!section?.rounds&&<details className="rq-final"><summary>查看修订前的草稿（未采纳）</summary>
            {section.trace?.filter(t=>t.draft&&(t.round??0)<section.rounds).map((t,i)=><div key={i}><b>第 {i+1} 稿</b>{t.draft?.map((c,j)=><p key={j}>{c.text}</p>)}</div>)}
          </details>}
          {!!section?.claims?.length&&<details className="rq-final"><summary>逐条核对结论与原文</summary>
            {section.claims.map((c,j)=><div key={j}><strong>{c.aspects?.join('、')}</strong><p>{c.text}</p>
              {section.used_evidence?.filter(e=>c.evidence_ids.includes(e.id)).map(e=><p key={e.id}><b>{e.paper_id} · {e.scope==='abstract'?'摘要':'全文第 '+e.pages.join('、')+' 页'}</b>　{e.quote}</p>)}
            </div>)}
          </details>}
          {section?.retryable&&status!=='failed'&&<SectionRetry id={id} {...retry}/>}
          {section&&<>
            <div className="rq-used"><strong>实际引用</strong>{section.used_paper_ids.length?
              section.used_paper_ids.map(pid=><button key={pid} onClick={()=>onPaper(pid)}>{pid}</button>):'无'}</div>
            {section.markdown&&<details className="rq-final"><summary>查看最终段落</summary>
              <Markdown components={{img:()=>null,a:({children})=><span>{children}</span>}}>{section.markdown}</Markdown>
            </details>}
          </>}
        </div>
      </details>
    })}
  </div>
}

