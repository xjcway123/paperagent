import {SciDocs} from './SciDocs';
import React,{useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import Markdown from 'react-markdown';
import {ArrowUpRight,ArrowRight,BookOpen,Check,ChevronRight,Clock,Download,FileText,FlaskConical,Layers,LoaderCircle,Plus,Search,ShieldCheck,Sparkles,Upload,X,RotateCcw,Square,ExternalLink} from 'lucide-react';
import './style.css';
import './review.css';
import {ReviewDetails,RevisionPanel,SectionRetry,type PlanTrace,type ReviewData,type Revision} from './ReviewPanel';

const demoTopic='检索系统中的精确率、召回率与推理延迟';

type Paper={id:string;title:string;authors:string[];year:number|null;abstract:string;url:string;publication_type:string;verification:string;sources:string[]};
type Evidence={id:string;paper_id:string;kind:string;text:string;page?:number};
type Fact={dimension:string;value:string;evidence_id:string;quote:string;page?:number};
type Extraction={paper_id:string;title:string;scope:string;facts:Fact[];rejected_facts:{dimension:string;reason:string}[];rq_findings:Record<string,Fact|null>};
type Bound={value:string;quote:string;page:number;evidence_id:string;origin?:string};
type Protocol={adaptive?:boolean;paper_kind:string;reference:{title:string};research_questions:(Bound&{id:string;dimension:string})[];methods:Bound[];reported_rules:Bound[];rejected_protocol_fields?:{field:string;index:number;reason:string}[];coverage:{selected_pages:number[];total_pages:number;limit:string}};
type LibraryDraft={workflow:"review_library";papers:Paper[];source_status:{source:string;status:string;rows?:number}[]};
type ReviewDraft={workflow:"review_draft";papers:Paper[];paper_summaries:Record<string,{summary:string;quote:string}>;review_plan:{framework:string;questions:{question:string;query:string}[]}};
type EvidencePart={role:string;label:string;quote:string;page:number;source_url:string};
type EvidenceRow={evidence_parts?:EvidencePart[];paper_id:string;summary:string;quote:string;locator:string;page?:number;source_url?:string;verification_status?:string;verification_reason?:string};
function EvidencePassages({row}: {row:EvidenceRow}) {
  if (!row.evidence_parts?.length) return <blockquote>{row.quote}</blockquote>;
  return <>{row.evidence_parts.map(part=><div key={part.role}><small>{part.label} · 第 {part.page} 页</small>
    <blockquote>{part.quote}</blockquote>
    {/^https:\/\/arxiv\.org\/pdf\//.test(part.source_url)&&<a className="paper-link" href={part.source_url} target="_blank" rel="noreferrer">打开原文页码</a>}
  </div>)}</>;
}
type RqEvidence={independent_gap?:{studies_before:number;studies_after:number;passage_cache_hits?:number;screening_rejections?:{paper_id:string;experiment_id?:string;reason:string;cache_hit:boolean;evidence_parts:EvidencePart[]}[];pdfs:{status:string}[]};gap_search?:{queries:string[];candidates:number;accepted:number;pdfs:{status:string}[]};insufficient_evidence?:{paper_id:string;summary:string;reason:string;fulltext_status?:string}[];verification?:{checked:number;abstract_supported:number;fulltext_supported:number;insufficient:number;locally_rejected?:number;cache_hits?:number;result_cache_hit?:boolean;fulltext_rankers?:string[]};selected_paper_ids?:string[];id:string;question:string;status:string;message?:string;rejected?:number;rows:EvidenceRow[]};
type ToolRecord={selected?:{title:string;aspects:string[]}[];sufficient?:boolean;gaps?:string[];supported_rows?:number;accepted?:{title:string;quote:string;reason:string}[];rejected_papers?:string[];tool:string;rq?:string;steps?:string[];query?:string;query_count?:number;library_ids?:string[];elapsed_ms?:number;sources?:{name?:string;source?:string;status:string;rows:number}[];papers?:string[];message?:string};
type ResearchTrace=PlanTrace&{plan:string[];calls:ToolRecord[];status:string};
type Result=ReviewData&{research_traces?:Record<string,ResearchTrace>;rq_evidence?:Record<string,RqEvidence>;report_markdown:string;papers:Paper[];evidence:Evidence[];warnings:string[];demo:boolean;workflow?:string;protocol?:Protocol;model_extractions?:Extraction[];audit?:unknown;source_status:{source:string;status:string;rows?:number;query?:string;error?:string;cached?:boolean}[]};
type Run={id:string;input:{runtime?:'langgraph'|'lite';offline_review?:boolean;advanced_review?:boolean;parent_run_id?:string;version?:number;since_year?:number|null;topic:string;mode:string;document_ids?:string[]};status:string;stage:string;created_at:string;updated_at:string;error?:string;model_calls:number;usage?:{total_tokens:number};result:Result|ReviewDraft|LibraryDraft|null};
type Event={id:number;created_at:string;stage:string;kind:string;detail:unknown};
type Document={id:string;name:string;pages:number;chunks:number;slr_compatible?:boolean};
type Config={configured:boolean;model:string;version:string};
function ResearchCall({record}:{record:ToolRecord}){
 const labels:Record<string,string>={save_search_plan:'保存检索计划',read_research_memory:'读取任务记忆',search_papers:'检索论文',harness_status:'运行状态',assess_library:'核对已有证据',screen_candidates:'筛选补检论文'};
 return <div className="fact"><b>{record.rq&&record.rq+' · '}{labels[record.tool]||record.tool}</b>
  {record.steps&&<ol>{record.steps.map((step,i)=><li key={i}>{step}</li>)}</ol>}
  {record.sufficient!==undefined&&<p>{record.sufficient?'已有证据可覆盖，跳过补检':'已有证据不足，允许补检'} · {record.supported_rows??0} 条可定位证据</p>}
  {!!record.gaps?.length&&<ul>{record.gaps.map((gap,i)=><li key={i}>{gap}</li>)}</ul>}
  {!!record.selected?.length&&<ul>{record.selected.map((paper,i)=><li key={i}>保留 {paper.title} · {paper.aspects.join('、')}</li>)}</ul>}
  {!!record.accepted?.length&&<ul>{record.accepted.map((item,i)=><li key={i}><strong>{item.title}</strong><p>{item.reason}</p><blockquote>{item.quote}</blockquote></li>)}</ul>}
  {!!record.rejected_papers?.length&&<p>未纳入：{record.rejected_papers.join('、')}</p>}
  {record.query&&<p>{record.query}{record.elapsed_ms!==undefined&&' · '+record.elapsed_ms+' ms'}</p>}
  {record.library_ids&&<p>复用论文 {record.library_ids.join('、')||'无'} · 已检索 {record.query_count??0} 次</p>}
  {!!record.sources?.length&&<p>{record.sources.map(s=>(s.name||s.source||'来源')+' '+(s.status==='succeeded'?s.rows+' 条':'失败')).join(' · ')}</p>}
  {!!record.papers?.length&&<ul>{record.papers.map((paper,i)=><li key={i}>{paper}</li>)}</ul>}
  {record.message&&<p>{record.message}</p>}
 </div>
}
const terminal=['completed','needs_review','failed','cancelled','interrupted','awaiting_rq','awaiting_library'];
const names:Record<string,string>={queued:'排队中',running:'执行中',completed:'已完成',needs_review:'需复核',failed:'执行失败',cancelled:'已取消',interrupted:'待恢复',awaiting_rq:'等待确认RQ',awaiting_library:'论文已保存'};
const stages=[['planner','检索规划',Search],['reader','阅读取证',BookOpen],['writer','报告撰写',FileText],['critic','证据校对',ShieldCheck],['synthesizer','研究汇总',Layers]] as const;
const reviewStages=[['collect','检索论文与综述',Search],['library','查看与补充论文',BookOpen],['summaries','逐篇总结',BookOpen],['framework','写作框架与RQ',FileText],['confirm_rq','确认或修改RQ',Check],['rq_search','按RQ补检',Layers],['rq_evidence','核对RQ证据',ShieldCheck],['rq_synthesis','按RQ汇总',FileText]] as const;
const slrStages=[['protocol','协议确认',FileText],['search','文献检索',Search],['screen','纳排筛选',Layers],['quality','质量评价',ShieldCheck],['extract','模型抽取',Sparkles],['synthesis','综合报告',BookOpen],['audit','证据审计',Check]] as const;
const paperStages=[['protocol','识别论文逻辑',FileText],['search','相关文献检索',Search],['screen','整理研究材料',Layers],['quality','核对评价规则',ShieldCheck],['extract','按问题抽取',Sparkles],['synthesis','生成分析报告',BookOpen],['audit','结果与证据审计',Check]] as const;
function ProtocolPanel({protocol:p,documentId}:{protocol:Protocol;documentId?:string}){
 const kinds:Record<string,string>={systematic_review:'系统综述',survey:'综述',empirical:'实证/实验论文',method:'方法论文',theoretical:'理论论文',other:'其他研究论文'};
 const block=(item:Bound,i:number)=><div className="fact" key={i}><p>{item.value}</p><blockquote>{item.quote}</blockquote>{documentId&&<a className="paper-link" target="_blank" rel="noreferrer" href={'/api/documents/'+documentId+'/pdf#page='+item.page}>原文第{item.page}页 <ExternalLink size={12}/></a>}</div>;
 return <div className="extraction-panel"><h3>{p.reference.title}</h3><p>模型识别类型：{kinds[p.paper_kind]||p.paper_kind} · 待人工确认</p>{!!p.rejected_protocol_fields?.length&&<div className="notice error">未采用的协议字段：{p.rejected_protocol_fields.map(f=>f.field+'（'+f.reason+'）').join('；')}</div>}<h4>研究问题</h4>{p.research_questions.length?p.research_questions.map((q,i)=><div key={q.id}><strong>{q.id} · {q.origin==='explicit'?'原文明确提出':'根据目的推导（待确认）'}</strong>{block(q,i)}</div>):<p>未识别有证据的RQ，保留方法字段抽取。</p>}<h4>原文方法 · 本次仅分析，未执行实验或训练</h4>{p.methods.map(block)}<h4>原文筛选/评价规则 · 不套用统一分数</h4>{p.reported_rules.length?p.reported_rules.map(block):<p>未识别可引用的评价规则。</p>}<p className="subtle">选择页码：{p.coverage.selected_pages.join('、')} / 全文{p.coverage.total_pages}页。{p.coverage.limit}</p></div>
}
function ExtractionPanel({rows,documentId}:{rows:Extraction[];documentId?:string}){
 return <div className="extraction-panel">{rows.length===0?<p>模型正在处理，完成一篇后会立即显示结果。</p>:rows.map(row=><details className="extraction-card" key={row.paper_id} open><summary><b>{row.paper_id} · {row.title}</b><small>{row.scope==='uploaded_paper_excerpt'?'上传论文 · 原文片段':row.scope==='reference_fulltext_excerpt'?'参考综述 · 全文片段':'候选文献 · 仅摘要'} · {row.facts.length}条抽取 · 待人工复核</small></summary>
  {row.facts.map((fact,i)=><div className="fact" key={i}><strong>{fact.dimension}</strong><p>{fact.value}</p><blockquote>{fact.quote}</blockquote><small>{fact.evidence_id} · 引文位置及数字检查通过</small>{fact.page&&documentId&&<a className="paper-link" target="_blank" rel="noreferrer" href={'/api/documents/'+documentId+'/pdf#page='+fact.page}>查看原文第{fact.page}页 <ExternalLink size={13}/></a>}</div>)}
  {row.rejected_facts.length>0&&<div className="notice error">已拒绝：{row.rejected_facts.map(f=>f.dimension+'（'+f.reason+'）').join('；')}</div>}
  <p className="subtle">未抽取的RQ：{Object.entries(row.rq_findings).filter(([,v])=>!v).map(([k])=>k).join('、')||'无'}。文本匹配不代表语义已核实。</p>
 </details>)}</div>
}
async function api<T>(path:string,options:RequestInit={}):Promise<T>{
 const res=await fetch('/api'+path,{...options,headers:{...(options.body instanceof FormData?{}:{'Content-Type':'application/json'}),'X-PaperAgent':'local',...options.headers}});
 if(!res.ok){const value=await res.json().catch(()=>({detail:'请求失败 HTTP '+res.status}));throw Error(typeof value.detail==='string'?value.detail:JSON.stringify(value.detail));}
 return res.json();
}
function LiveReview({events}:{events:Event[]}){
 const recent=new Map<string,string>()
 for(const e of events){
  if(e.kind!=='status'||typeof e.detail!=='string')continue
  const matches=e.detail.match(/^(RQ\d+)\s*·\s*(.*)/)
  if(matches)recent.set(matches[1],matches[2])
 }
 if(!recent.size)return null
 return <div className="rq-progress" aria-live="polite">
  {Array.from(recent.entries()).map(([id,label])=><span key={id}><b>{id}</b> {label}</span>)}
 </div>
}
function App(){
 const [config,setConfig]=useState<Config|null>(null),[history,setHistory]=useState<Run[]>([]),[current,setCurrent]=useState<Run|null>(null);
 const [topic,setTopic]=useState('检索增强生成与Agent工具使用：如何让研究报告更可追溯？'),[mode]=useState<string>('review');
 const [sources,setSources]=useState(['arxiv','crossref']),[limit,setLimit]=useState(6),[docs,setDocs]=useState<Document[]>([]),[consent,setConsent]=useState(false);
 const [events,setEvents]=useState<Event[]>([]),[tab,setTab]=useState('report'),[busy,setBusy]=useState(false),[error,setError]=useState(''),[connection,setConnection]=useState('');
 const [selectedPaper,setSelectedPaper]=useState('');
 const [epoch,setEpoch]=useState(0);
 const [agenticSearch,setAgenticSearch]=useState(true);
 const [runtime,setRuntime]=useState<'langgraph'|'lite'>('langgraph');
 const [offline,setOffline]=useState(false);
 const [catalog,setCatalog]=useState(true);
 const [viewId,setViewId]=useState('');
 const reviewMode=mode==='review'&&offline;
 async function openRun(id:string){
  setError('');
  setBusy(true);
  try {
   const run=await api<Run>('/runs/'+id);
   setCatalog(false);setTab('report');setSelectedPaper('');setCurrent(run);
   setRuntime(run.input.runtime||'langgraph');
   setOffline(!!run.input.offline_review);
   if(!run.input.offline_review)setTopic(run.input.topic);
   setViewId(id);
  }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 useEffect(()=>{
   if(viewId&&viewId===current?.id){
     document.querySelector('.workflow')?.scrollIntoView({block:'start'});
     setViewId('');
   }
 },[viewId,current?.id]);
 async function continueReview(input:Revision){
  if(!current||busy)return;
  setBusy(true);setError('');
  try{
   const value=await api<{id:string}>('/runs/'+current.id+'/continue',{method:'POST',body:JSON.stringify(input)});
   await openRun(value.id);loadHistory();
  }finally{setBusy(false)}
 }
 const [editedRqs,setEditedRqs]=useState<string[]>([]),[libraryQuery,setLibraryQuery]=useState('');
 const [partials,setPartials]=useState<Extraction[]>([]),[uploading,setUploading]=useState(false);
 const [protocol,setProtocol]=useState<Protocol|null>(null);
 const loadHistory=()=>api<Run[]>('/runs').then(rows=>setHistory(rows.filter(r=>['demo','deepseek','slr','paper','review'].includes(r.input.mode)))).catch(()=>{});
 useEffect(()=>{api<Config>('/config').then(setConfig).catch(e=>setError('无法连接后端：'+e.message));loadHistory();},[]);
 useEffect(()=>{
  if(!current?.id){setPartials([]);setProtocol(null);return;}let active=true;setEvents([]);setConnection('');setPartials([]);setProtocol(null);
  const rid=current.id;const es=new EventSource('/api/runs/'+rid+'/events');
  // SSE 重连会重放多条事件。合并同一批刷新，避免过期快照覆盖最新结果。
  let version=0;
  let pending:number|undefined;
  const refresh=()=>{
   const request=++version;
   api<Run>('/runs/'+rid).then(r=>{
    if(active&&version===request){
      setCurrent(old=>old?.id===rid?r:old)
      if(terminal.includes(r.status))setHistory(old=>old.map(x=>x.id===rid?{...x,status:r.status,stage:r.stage}:x))
    }
   }).catch(()=>{if(active&&es.readyState===2)setConnection('刷新任务失败，请从最近任务重新打开。')});
  };
  const loadPartial=()=>{if(['slr','paper'].includes(current.input.mode))api<Extraction[]>('/runs/'+rid+'/extractions').then(rows=>{if(active)setPartials(rows)}).catch(()=>{});};loadPartial();
  const loadProtocol=()=>{if(current.input.mode==='paper')api<Protocol|null>('/runs/'+rid+'/protocol').then(p=>{if(active)setProtocol(p)}).catch(()=>{});};loadProtocol();
  es.addEventListener('update',(message)=>{const event=JSON.parse((message as MessageEvent).data);if(!active)return;
   setEvents(old=>old.some(e=>e.id===event.id)?old:[...old,event].slice(-250));
   if(pending===undefined)pending=window.setTimeout(()=>{pending=undefined;if(active)refresh()},120);
   if(event.stage==='extract'||event.stage==='finished')loadPartial();
   if(['protocol','search','finished'].includes(event.stage))loadProtocol();
  });
  es.addEventListener('done',()=>{es.close();window.clearTimeout(pending);if(active){setConnection('');loadHistory();refresh()}});
  es.onopen=()=>{if(active)setConnection('')};es.onerror=()=>{if(active&&es.readyState!==2)setConnection('进度连接暂时中断，正在自动重连…')};
  return()=>{active=false;window.clearTimeout(pending);es.close()};
 },[current?.id,epoch]);
 async function create(){
  setError('');setBusy(true);
  try{const value=await api<{id:string}>('/runs',{method:'POST',body:JSON.stringify({topic:reviewMode?demoTopic:mode==='slr'?'神经代码翻译系统综述 · 七步流程':mode==='paper'?(docs[0]?.name||'论文自动分析'):topic,mode,sources:reviewMode?['arxiv','crossref']:sources,max_papers:reviewMode?6:limit,document_ids:mode==='review'?[]:docs.map(d=>d.id),allow_full_text:consent,library_first:mode==="review",rq_count:5,hybrid_search:true,verify_evidence:true,agentic_search:agenticSearch,advanced_review:mode==='review',offline_review:reviewMode,runtime:mode==="review"?runtime:"langgraph"})});
   setViewId(value.id);setCurrent(await api<Run>('/runs/'+value.id));setSelectedPaper('');setTab('report');loadHistory();
  }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 async function action(name:string){if(!current)return;setError('');try{await api('/runs/'+current.id+'/'+name,{method:'POST'});setCurrent(await api('/runs/'+current.id));if(name==='resume')setEpoch(v=>v+1);loadHistory();}catch(e){setError((e as Error).message)}}
 async function upload(file?:File){if(!file)return;setError('');setUploading(true);try{const form=new FormData();form.append('file',file);const doc=await api<Document>('/documents',{method:'POST',body:form});setDocs(old=>[...old,doc].slice(0,4));}catch(e){setError((e as Error).message)}finally{setUploading(false)}}
 const library=current?.result?.workflow==='review_library'?current.result as LibraryDraft:null;
 async function updateLibrary(more:boolean){
  if(!current)return;
  setBusy(true);setError('');
  try{
   await api('/runs/'+current.id+'/library',{method:'POST',body:JSON.stringify(more?{query:libraryQuery}:{})});
   setCurrent(await api<Run>('/runs/'+current.id));setEpoch(v=>v+1);loadHistory();
   if(more)setLibraryQuery('');
  }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 async function polishRq(index:number){
  if(!current)return;
  const original=editedRqs[index];
  setBusy(true);setError('');
  try{
   const response=await api<{question:string}>('/runs/'+current.id+'/polish-rq',{method:'POST',body:JSON.stringify({question:original})});
   setEditedRqs(old=>old.map((question,i)=>i===index&&question===original?response.question:question));
  }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 const draft=current?.result?.workflow==='review_draft'?current.result as ReviewDraft:null;
 useEffect(()=>{if(draft)setEditedRqs(draft.review_plan.questions.map(q=>q.question));else setEditedRqs([])},[current?.id,current?.status]);
 async function retryRq(rq:string){
  if(!current)return;
  setBusy(true);setError('');
  try{
   await api('/runs/'+current.id+'/rq/'+rq+'/retry',{method:'POST'});
   setCurrent(await api<Run>('/runs/'+current.id));setEpoch(v=>v+1);
  }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 async function confirmRqs(){
  if(!current)return;
  setError('');setBusy(true);
  try{
   await api('/runs/'+current.id+'/confirm-rq',{method:'POST',body:JSON.stringify({questions:editedRqs})});
   setCurrent(await api<Run>('/runs/'+current.id));setEpoch(v=>v+1);loadHistory();
  }catch(e){setError((e as Error).message)}finally{setBusy(false)}
 }
 const result=(draft||library)?null:current?.result as Result|null|undefined,active=!!current&&!terminal.includes(current.status),paper=result?.papers.find(p=>p.id===selectedPaper)||result?.papers[0];
 const shownStages=(current?.input.mode||mode)==='review'?reviewStages:(current?.input.mode||mode)==='paper'?paperStages:(current?.input.mode||mode)==='slr'?slrStages:stages;
 const stageId=current?.stage==='collect_more'?'library':current?.stage==='rq_critic'?'rq_synthesis':current?.stage;
 const stageIndex=shownStages.findIndex(s=>s[0]===stageId);
 const slrReady=mode==='paper'?(docs.length===1&&consent):mode!=='slr'||(docs.length===1&&docs[0].slr_compatible&&consent&&sources.includes('arxiv')&&sources.includes('crossref'));
 return <div className="app">
  <aside className="sidebar">
   <a className="brand" href="/"><span className="brand-mark"><BookOpen size={22}/></span><span>PaperAgent<small>RESEARCH WORKBENCH</small></span></a>
   <button className="new-task" disabled={busy} onClick={()=>{setCatalog(false);setOffline(false);setCurrent(null);setEvents([]);setError('');setTab('report');setLibraryQuery('');window.scrollTo(0,0)}}><Plus size={17}/>新的研究</button>
   <div className="nav-label">工作空间</div><div className="nav-item selected"><FlaskConical size={17}/>论文调研<span className="nav-dot"/></div>
   <div className="history-head"><span className="nav-label">最近任务</span><Clock size={13}/></div>
   <div className="history">{history.length===0?<div className="history-empty">你的研究记录将保存在这里。</div>:history.map(r=><button key={r.id} className={'history-item '+(current?.id===r.id?'chosen':'')} disabled={busy} onClick={()=>openRun(r.id)}><FileText size={15}/><span>{r.input.topic}<small>{r.input.offline_review?'离线 · ':''}{r.input.version?'v'+r.input.version+' · ':''}{names[r.status]} · {new Date(r.created_at).toLocaleDateString('zh-CN')}</small></span></button>)}</div>
   <div className="sidebar-bottom"><span className={'status-light '+(config?'online':'')}/><div>本地工作空间<small>记录存储在你的电脑上</small></div><ShieldCheck size={17}/></div>
  </aside>
  <main>
   <header className="topbar"><div>工作空间 <ChevronRight size={13}/><b>论文调研</b></div><select className="mobile-history" aria-label="最近研究" disabled={busy} value={current?.id||''} onChange={e=>e.target.value?openRun(e.target.value):setCurrent(null)}><option value="">最近研究</option>{history.map(r=><option value={r.id} key={r.id}>{r.input.offline_review?'离线 · ':''}{'v'+(r.input.version??1)+' · '+r.input.topic}</option>)}</select><span className="version">LOCAL · V{config?.version||'0.1.0'}</span></header>
   <div className="content">
    {error&&<div className="notice error" role="alert">{error}<button onClick={()=>setError('')} aria-label="关闭错误"><X size={15}/></button></div>}
    <div className="mode-switch" role="group" aria-label="工作区">
     <button aria-pressed={catalog} onClick={()=>setCatalog(true)}>真实论文库</button>
     <button aria-pressed={!catalog} onClick={()=>setCatalog(false)}>主题综述</button>
    </div>
    {catalog?<SciDocs/>:<>
    <section className="composer">
     <div className="section-kicker"><span className="number">01</span><h2>定义你的研究</h2><span>一个明确的问题，是好研究的开始</span></div>
     {mode==='slr'&&<div className="slr-guide"><b>神经代码翻译综述 · 七步协议</b><p>上传2505.07425v1.pdf，授权片段发送后即可运行。每源检索上限由下方设置，模型最多处理4篇候选摘要及参考论文结果片段。其他论文暂不适用；质量评分、纳入决定保留人工复核。</p></div>}
     {mode==='paper'&&<div className="slr-guide"><b>上传论文，自动识别研究逻辑</b><p>支持其他文本型研究论文，自动识别类型、研究问题、方法与评价规则，再据此抽取和核验。明确区分原文RQ与推导问题；最多抽取2篇相关文献摘要。原文的训练、实验、证明和人工评审不会自动复现。</p></div>}
     {mode==='review'&&<div className="mode-switch" role="group" aria-label="任务运行时">
      <button aria-pressed={runtime==='langgraph'} disabled={busy} onClick={()=>setRuntime('langgraph')}>LangGraph</button>
      <button aria-pressed={runtime==='lite'} disabled={busy} onClick={()=>setRuntime('lite')}>Python Lite</button>
     </div>}
     {reviewMode?<div className="offline-guide">
       <strong>{demoTopic}</strong>
       <p>使用固定论文和模拟模型。先查看论文库，再确认研究问题，最后检查补检与评审过程。无需密钥，不会访问在线文献或产生模型费用。</p>
     </div>:<> 
     <label className="field-label" htmlFor="topic">研究主题</label>
     <textarea id="topic" disabled={['slr','paper'].includes(mode)} value={mode==='paper'?'上传后根据论文正文自动生成研究问题与分析协议':mode==='slr'?'A Systematic Literature Review on Neural Code Translation · arXiv:2505.07425v1':topic} onChange={e=>setTopic(e.target.value)} maxLength={400} placeholder="例如：软件漏洞检测中的持续学习方法有哪些局限？"/>
     <div className="composer-options"><div className="source-control"><span>文献来源</span>{['arxiv','crossref'].map(s=><label className={'source-chip '+(sources.includes(s)?'checked':'')} key={s}><input type="checkbox" checked={sources.includes(s)} onChange={()=>setSources(old=>old.includes(s)?old.filter(x=>x!==s):[...old,s])}/>{sources.includes(s)&&<Check size={12}/>} {s==='arxiv'?'arXiv':'Crossref'}</label>)}</div><label className="count-control">{mode==='slr'?'每源检索上限':'主题论文上限'}<select value={limit} onChange={e=>setLimit(Number(e.target.value))}>{[3,6,8,12,16,20].map(n=><option key={n}>{n}</option>)}</select></label></div>
     {mode!=='review'&&<div className="attachments"><label className="upload"><Upload size={14}/>{uploading?'正在解析…':'上传PDF'}<input type="file" accept="application/pdf" disabled={uploading||docs.length>=(['slr','paper'].includes(mode)?1:4)} onChange={e=>{upload(e.target.files?.[0]);e.target.value=''}} hidden/></label><span>{mode==='paper'?'必选 · 一份文本型研究论文，≤20MB / 100页':mode==='slr'?'必选 · 仅支持2505.07425v1':'可选 · 文本型PDF，每份不超过20MB'}</span>{docs.map(d=><span className="doc" key={d.id}>{d.name}{mode==='slr'&&(d.slr_compatible?' · 版本匹配':' · 版本不匹配')}<button aria-label="移除文档" onClick={()=>setDocs(old=>old.filter(x=>x.id!==d.id))}><X size={12}/></button></span>)}</div>}
     {mode!=='review'&&docs.length>0&&<label className="consent"><input type="checkbox" checked={consent} onChange={e=>setConsent(e.target.checked)}/>允许将上传PDF中命中的片段发送给DeepSeek（默认仅本地保存）</label>}
     </>}
     <label className="consent"><input type="checkbox" checked={agenticSearch} onChange={e=>setAgenticSearch(e.target.checked)}/>关键证据不足时允许智能体补检（每任务最多 2 个 RQ）</label>
     <div className="composer-footer"><div className="mode"><span>{reviewMode?'本地模拟':'DeepSeek · 主题综述'}</span><small>{reviewMode?'结果仅用于流程演示':config?.configured?config.model+" · 按接口计费":"请配置 DeepSeek 密钥后开始"}</small></div><button className="primary" disabled={!config||busy||uploading||active||!slrReady||(!reviewMode&&(!config.configured||topic.trim().length<3||sources.length===0))} onClick={create}>{busy?<LoaderCircle size={16} className="spin"/>:<Sparkles size={16}/>}{reviewMode?'运行离线示例':'开始研究'}<ArrowRight size={15}/></button></div>
    </section>
    <section className="workflow">{current&&<div className="run-title"><span>{current.input.offline_review||current.input.mode==='demo'?'离线模拟':'在线任务'}</span>{current.input.advanced_review?(current.input.runtime==="lite"?"Python Lite · ":"LangGraph · "):""}{current.input.topic}</div>}<div className="workflow-heading"><div><span className="number">02</span><h2>研究流程</h2></div><span>{current?names[current.status]:'准备就绪'}</span></div><div className={'stages '+(shownStages.length>=7?'seven-stages':'')}>{shownStages.map(([id,title,Icon],i)=>{
     const done=(!!result&&!active&&['completed','needs_review'].includes(current?.status||''))||(stageIndex>i),now=stageId===id&&(active||['awaiting_rq','awaiting_library'].includes(current?.status||''));
     return <div key={id} className={'stage '+(done?'done ':'')+(now?'active':'')}><span className="stage-icon">{done?<Check size={17}/>:now&&active?<LoaderCircle size={17} className="spin"/>:<Icon size={17}/>}</span><div><strong>{title}</strong><small>{shownStages===reviewStages?['Search','Library','Summaries','Framework & RQ','Confirm','RQ Search','Evidence','Synthesis'][i]:shownStages.length===7?['Protocol','Search','Screen','Quality','Extract','Synthesis','Audit'][i]:['Planner','Reader','Writer','Critic','Synthesizer'][i]}</small></div><span className="stage-num">0{i+1}</span></div>})}</div>
     {current&&<div className="run-meta"><span>任务 {current.id.slice(0,8)} · 模型请求 {current.model_calls} 次{current.usage?.total_tokens?` · ${current.usage.total_tokens.toLocaleString()} tokens`:''}</span><div>{active&&<button onClick={()=>action('cancel')}><Square size={12}/>取消</button>}{['failed','cancelled','interrupted'].includes(current.status)&&<button onClick={()=>action('resume')}><RotateCcw size={13}/>从检查点恢复</button>}</div></div>}
     {active&&current?.input.advanced_review&&<LiveReview events={events}/>}
     {connection&&<p className="subtle">{connection}</p>}{current?.error&&<div className="notice error">{current.error}</div>}
    </section>
    {!result&&protocol?.adaptive&&<section className="results"><div className="results-heading"><h2>已识别的论文逻辑 · 实时生成</h2></div><ProtocolPanel protocol={protocol} documentId={current?.input.document_ids?.[0]}/></section>}
    {!result&&['slr','paper'].includes(current?.input.mode||'')&&partials.length>0&&<section className="results"><div className="results-heading"><h2>已完成的抽取 · 实时更新</h2></div><ExtractionPanel rows={partials} documentId={current?.input.document_ids?.[0]}/></section>}
    {active&&events.some(e=>e.kind==='research_tool')&&<section className="results">
      <div className="results-heading"><h2>RQ 检索计划与工具调用</h2></div>
      <div className="extraction-panel">{events.filter(e=>e.kind==='research_tool').map(e=><ResearchCall key={e.id} record={e.detail as ToolRecord}/>)}</div>
    </section>}
    {library&&<section className="results">
      <div className="results-heading"><h2>已保存的论文 · {library.papers.length} 篇</h2></div>
      <article className="markdown">
        {library.papers.map(p=><details key={p.id}><summary>[{p.id}] {p.title}</summary><p>{p.abstract||'来源未提供摘要'}</p>{/^https?:\/\//.test(p.url)&&<a href={p.url} target="_blank" rel="noreferrer">打开来源</a>}</details>)}
        {current?.status==='awaiting_library'&&<>
          <p className="subtle">最近检索：{library.source_status.slice(-4).map(s=>s.source+' '+(s.status==='succeeded'?(s.rows??0)+' 条':'未成功')).join(' · ')}</p>
          {current.input.offline_review?<p className="subtle">固定示例库已就绪，可直接生成研究问题。</p>:<>
          <label className="field-label" htmlFor="library-query">补充检索关键词</label>
          <input id="library-query" value={libraryQuery} maxLength={180} onChange={e=>setLibraryQuery(e.target.value)} placeholder="试试更具体的英文关键词"/>
          </>}
          <div className="rq-actions">
            {!current.input.offline_review&&<button className="primary" disabled={busy||library.papers.length>=60||libraryQuery.trim().length<3} onClick={()=>updateLibrary(true)}>继续检索并保存</button>}
            <button className="primary" disabled={busy} onClick={()=>updateLibrary(false)}>生成 5 个 RQ</button>
          </div>
        </>}
      </article>
    </section>}
    {draft&&<section className="results">
      <div className="results-heading"><h2>逐篇总结与综述写作框架</h2></div>
      <article className="markdown">
        {draft.papers.map(p=><details key={p.id}><summary>[{p.id}] {p.title}</summary><p>{draft.paper_summaries[p.id]?.summary||(p.abstract?'摘要总结未通过证据校验。':'未获取摘要。')}</p><p className="subtle">摘要</p><p>{p.abstract||'来源未提供摘要。'}</p>{draft.paper_summaries[p.id]&&<blockquote>{draft.paper_summaries[p.id].quote}</blockquote>}</details>)}
        <h3>综述写作框架</h3>
        <Markdown components={{img:()=>null}}>{draft.review_plan.framework}</Markdown>
        {current?.status==='awaiting_rq'&&<>
          <h3>确认研究问题</h3>
                    {editedRqs.map((question,i)=><div className="rq-editor" key={i}>
            <label className="field-label" htmlFor={'rq-'+i}>RQ{i+1}</label>
            <textarea id={'rq-'+i} value={question} maxLength={250} onChange={e=>setEditedRqs(old=>old.map((q,j)=>i===j?e.target.value:q))}/>
            <div className="rq-actions">{!current.input.offline_review&&<button className="tab" disabled={busy||question.trim().length<5} onClick={()=>polishRq(i)}>润色 RQ{i+1}</button>}
              <button className="tab" disabled={busy||editedRqs.length<=1} onClick={()=>setEditedRqs(old=>old.filter((_,j)=>i!==j))}>删除 RQ{i+1}</button></div>
          </div>)}
          <button className="tab" disabled={busy||editedRqs.length>=10} onClick={()=>setEditedRqs(old=>[...old,''])}>＋ 新增 RQ</button>
          <button className="primary" disabled={busy||!editedRqs.length||editedRqs.some(q=>q.trim().length<5)} onClick={confirmRqs}>确认 RQ 并开始补检</button>
        </>}
      </article>
    </section>}
    {!draft&&!library&&<section className="results"><div className="results-heading"><div><span className="number">03</span><h2>研究产出</h2>{result&&<span className="pill">{result.papers.length} 篇来源</span>}</div>{result&&<a className="export" href={'/api/runs/'+current?.id+'/export/markdown'}><Download size={14}/>导出报告</a>}</div>
     {!result?<div className="empty"><div className={'empty-icon '+(active?'working':'')}>{active?<LoaderCircle size={30} className="spin"/>:<BookOpen size={30}/>}</div><h3>{active?'正在构建证据链':'你的下一次研究，从这里开始'}</h3><p>{active?'研究进度会实时显示；检索结果、引用与报告将保存在此任务中。':'输入研究主题，开始检索与综述。'}</p>{events.length>0&&<div className="live-events">{events.slice(-4).map(e=><div key={e.id}><span>{new Date(e.created_at).toLocaleTimeString('zh-CN')}</span><b>{e.stage}</b>{typeof e.detail==='string'?e.detail:e.kind}</div>)}</div>}</div>:<>
      {result.demo&&<div className="demo-banner"><FlaskConical size={16}/><span>演示结果：使用固定论文样例，未调用DeepSeek，不代表对当前主题的实时检索或真实综述。</span></div>}
      {current&&result.workflow==='review'&&['completed','needs_review'].includes(current.status)&&
        <RevisionPanel key={current.id} data={result} offline={!!current.input.offline_review} busy={busy} onRevise={continueReview} onOpen={openRun}/>}

      <div className="tabs">{[['report','调研报告'],...(result.sections?[['review_details','调度与评审']]:[]),...(result.workflow==='paper'?[['protocol','论文逻辑与方法']]:[]),...(['slr','paper'].includes(result.workflow||'')?[['extractions','模型抽取与原文']]:[]),...(result.workflow==='review'?[['rq_evidence','RQ 证据表'],...(result.research_traces&&Object.keys(result.research_traces).length?[['research_trace','检索计划与工具']]:[])]:[]),['papers','论文与证据'],['sources','来源与执行记录']].map(([key,label])=><button key={key} className={tab===key?'tab active':'tab'} onClick={()=>setTab(key)}>{label}</button>)}<div className="downloads"><a href={'/api/runs/'+current?.id+'/export/bibtex'}>BibTeX <ArrowUpRight size={12}/></a><a href={'/api/runs/'+current?.id+'/export/ris'}>RIS <ArrowUpRight size={12}/></a><a href={'/api/runs/'+current?.id+'/export/json'}>JSON <ArrowUpRight size={12}/></a></div></div>
      {['slr','paper'].includes(result.workflow||'')&&<div className="demo-banner"><ShieldCheck size={16}/><span>{result.warnings.join(' ')}</span></div>}
      {tab==='review_details'&&<ReviewDetails key={current?.id} data={result} disabled={busy||!['completed','needs_review'].includes(current?.status||'')} offline={!!current?.input.offline_review} onRetry={retryRq} onPaper={id=>{setSelectedPaper(id);setTab('papers')}}/>}
      {tab==='protocol'&&result.protocol?.adaptive&&<ProtocolPanel protocol={result.protocol} documentId={current?.input.document_ids?.[0]}/>}
      {tab==='research_trace'&&<div className="extraction-panel">{Object.entries(result.research_traces||{}).map(([rq,trace])=><section key={rq} className="extraction-card">
        <h3>{rq} · {result.memory?.reused.includes(rq)?'沿用上一版':trace.status==='completed'?'检索完成':trace.status==='failed'?'检索失败':'检索部分完成'}</h3>
        {!!trace.plan?.length&&<ol>{trace.plan.map((step,i)=><li key={i}>{step}</li>)}</ol>}
        {trace.calls?.map((record,i)=><ResearchCall key={i} record={record}/>)}
      </section>)}</div>}
      {tab==='rq_evidence'&&<div className="extraction-panel">
        {result.rq_evidence ? Object.values(result.rq_evidence).sort((a,b)=>a.id.localeCompare(b.id,'en',{numeric:true})).map(item=><section className="extraction-card" key={item.id}>
          <h3>{item.id} · {item.question}</h3>
          <p>{item.status==='completed'?'已抽取，语义待复核':item.status==='failed'?'抽取失败':'证据不足'}{item.message?' · '+item.message:''}{item.rejected?' · 拒绝 '+item.rejected+' 条':''}</p>
          {item.status==='failed'&&<button className="primary" disabled={busy||active} onClick={()=>retryRq(item.id)}>重跑 {item.id}</button>}
          {item.status!=='failed'&&result.sections?.[item.id]?.retryable&&<SectionRetry key={current?.id} id={item.id} disabled={busy||!['completed','needs_review'].includes(current?.status||'')} offline={!!current?.input.offline_review} onRetry={retryRq}/>}
          {item.verification&&<p className="subtle">已核对 {item.verification.checked} 条 · 摘要支持 {item.verification.abstract_supported} · 全文支持 {item.verification.fulltext_supported} · 证据不足 {item.verification.insufficient}{item.verification.result_cache_hit?" · 已复用上次核验":item.verification.cache_hits?" · 复用 "+item.verification.cache_hits+" 条摘要判定":""}</p>}
          {item.verification?.fulltext_rankers?.includes("milvus")&&<p className="subtle">全文片段使用 Milvus 混合检索。</p>}
          {item.verification?.fulltext_rankers?.includes("lexical_fallback")&&<p className="subtle">部分全文片段已回退到词法检索。</p>}
          {item.independent_gap&&<p>独立研究覆盖 {item.independent_gap.studies_before} → {item.independent_gap.studies_after}，已检查 {item.independent_gap.pdfs.length} 篇候选全文{Boolean(item.independent_gap.passage_cache_hits)&&`，复用 ${item.independent_gap.passage_cache_hits} 段已核验原文`}</p>}
          {!!item.independent_gap?.screening_rejections?.length&&<details><summary>全文筛除依据</summary>
            <ul>{item.independent_gap.screening_rejections.map(rejection=><li key={rejection.paper_id+ (rejection.experiment_id??'')}>
              {rejection.paper_id} · {rejection.reason}{rejection.cache_hit&&'（复用缓存）'}
              {rejection.evidence_parts.map(part=>/^https:\/\/arxiv\.org\/pdf\//.test(part.source_url)&&<a className="paper-link" key={part.role} href={part.source_url} target="_blank" rel="noreferrer">{part.label} · 第 {part.page} 页</a>)}
            </li>)}</ul></details>}
          {item.gap_search&&<details><summary>定向全文补检 · 保留 {item.gap_search.accepted} 条</summary><p>候选 {item.gap_search.candidates} 篇，已打开 {item.gap_search.pdfs.filter(p=>p.status==='opened').length} 篇开放全文</p><ul>{item.gap_search.queries.map((query,i)=><li key={i}>{query}</li>)}</ul></details>}
          {item.insufficient_evidence?.map((row,i)=><div className="fact" key={'missing-'+i}><b>证据不足 · {row.paper_id}</b><p>{row.summary}</p><small>{row.reason}{row.fulltext_status==='no_arxiv_pdf'?' · 未找到可用 arXiv 标识':row.fulltext_status==='unavailable'?' · 开放全文无法取得':row.fulltext_status==='pdf_budget'?' · 全文检查额度已用完':row.fulltext_status==='off_scope'?' · 主张的评价对象与RQ不符':row.fulltext_status?' · 未在已查片段找到支持':''}</small></div>)}
          {item.rows.map((row,i)=><div className="fact" key={i}><b>{row.summary}</b><EvidencePassages row={row}/><small>{row.locator} · {row.page?'开放全文第 '+row.page+' 页':'摘要'}{row.verification_reason&&' · '+row.verification_reason}</small>{!row.evidence_parts?.length&&row.page&&row.source_url&&/^https:\/\/arxiv\.org\/pdf\//.test(row.source_url)&&<a className="paper-link" href={row.source_url} target="_blank" rel="noreferrer">打开原文页码</a>}<button className="tab" onClick={()=>{setSelectedPaper(row.paper_id);setTab('papers')}}>查看来源论文</button></div>)}
        </section>):<button className="primary" disabled={busy||active} onClick={()=>retryRq('initialize')}>使用已确认的 RQ 生成证据表</button>}
      </div>}
      {tab==='extractions'&&<ExtractionPanel rows={result.model_extractions||[]} documentId={current?.input.document_ids?.[0]}/>}
      {tab==='report'&&<article className="markdown"><Markdown components={{img:()=>null,a:({href,children})=>href&&/^https?:\/\//.test(href)?<a href={href} target="_blank" rel="noreferrer">{children}</a>:<span>{children}</span>}}>{result.report_markdown}</Markdown></article>}
      {tab==='papers'&&<div className="paper-layout"><div className="paper-list">{result.papers.map(p=><button className={'paper-item '+(paper?.id===p.id?'selected':'')} key={p.id} onClick={()=>setSelectedPaper(p.id)}><span className="paper-id">{p.id}</span><strong>{p.title}</strong><small>{p.year||'年份未知'} · {p.sources.join(' / ')}</small><span className="paper-state">{p.verification==='verified'?'元数据匹配':p.verification==='demo_not_verified'?'演示样例':p.verification}</span></button>)}</div>{paper&&<article className="paper-detail"><span className="eyebrow">{paper.id} · {paper.publication_type}</span><h3>{paper.title}</h3><p className="subtle">{paper.authors.join(', ')}</p>{paper.url&&<a href={paper.url} target="_blank" rel="noreferrer" className="paper-link">打开来源<ExternalLink size={13}/></a>}<h4>摘要</h4><p>{paper.abstract||'来源未提供摘要。'}</p>
{result.rq_evidence&&<><h4>对应研究问题</h4>{Object.values(result.rq_evidence).sort((a,b)=>a.id.localeCompare(b.id,'en',{numeric:true})).map(rq=><details key={rq.id}><summary>{rq.id} · {rq.question}</summary>{rq.rows.some(row=>row.paper_id===paper.id)?rq.rows.filter(row=>row.paper_id===paper.id).map((row,i)=><div className="fact" key={i}><p>{row.summary}</p><EvidencePassages row={row}/>{!row.evidence_parts?.length&&row.page&&row.source_url&&/^https:\/\/arxiv\.org\/pdf\//.test(row.source_url)&&<a className="paper-link" href={row.source_url} target="_blank" rel="noreferrer">开放全文第 {row.page} 页</a>}</div>):<p className="subtle">{rq.status==='failed'?'此 RQ 抽取失败。':rq.selected_paper_ids&&!rq.selected_paper_ids.includes(paper.id)?'这篇论文未进入此 RQ 的证据抽取范围。':'这篇论文暂无该 RQ 的已匹配证据。'}</p>}</details>)}</>}
<h4>可用证据</h4>{result.evidence.filter(e=>e.paper_id===paper.id).map(e=><div className="evidence" key={e.id}><small>{e.id} · {e.kind}{e.page?` · 第${e.page}页`:''}</small><p>{e.text}</p></div>)}{!result.evidence.some(e=>e.paper_id===paper.id)&&<p className="subtle">没有可用摘要或已授权片段，不对本文方法和效果作推断。</p>}</article>}</div>}
      {tab==='sources'&&<div className="source-results"><h3>检索来源</h3>{result.source_status.map((s,i)=><div className="source-row" key={i}><b>{s.source}</b><span>{s.status}{s.cached?' · 缓存':''}</span><span>{s.rows??'—'} 条</span><small>{'purpose' in s?String(s.purpose)+' · ':''}{s.query}{s.error?' · '+s.error:''}</small></div>)}<h3>执行事件</h3>{events.map(e=><div className="event-row" key={e.id}><time>{new Date(e.created_at).toLocaleTimeString('zh-CN')}</time><b>{e.stage}</b><span>{typeof e.detail==='string'?e.detail:JSON.stringify(e.detail)}</span></div>)}</div>}
     </>}
    </section>}
    </>}
    <footer>PaperAgent <span>·</span> 研究过程可见，证据边界清楚。<span className="footer-right">LangGraph · FastAPI · React</span></footer>
   </div>
  </main>
 </div>
}
createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>);


















