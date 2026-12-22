import React,{useState,useEffect} from 'react'
type Paper={id:string;title:string;abstract?:string}
export function SciDocs(){
 const [q,setQ]=useState(''),[examples,setExamples]=useState<Paper[]>([]),[rows,setRows]=useState<Paper[]>([])
 const [hits,setHits]=useState<(Paper & {method:string})[]>([])
 const [state,setState]=useState('加载索引中…')
 async function search(query:string){
  setQ(query);setHits([]);setRows([]);setState('检索中…')
  try{
   const r=await fetch('/api/scidocs?q='+encodeURIComponent(query))
   if(!r.ok)throw Error()
   const data=await r.json()
   setExamples(data.examples);setRows(data.results);setHits(data.comparison||[])
   setState(query&&!data.results.length?'没有匹配的英文词项。':'')
  }catch{setState('本地索引不可用，请检查 resources/scidocs.db。')}
 }
 useEffect(()=>{void search('')},[])
 return <section className="composer">
  <h2>真实论文检索</h2>
  <p>在 <a href="https://huggingface.co/datasets/BeIR/scidocs" target="_blank" rel="noreferrer">BEIR SciDocs</a> 的 25,657 条论文记录中检索英文标题与摘要。下方示例为原始查询标题，按 BM25 排序。</p>
  <form style={{display:'flex',gap:10}} onSubmit={e=>{e.preventDefault();void search(q)}}>
   <input style={{flex:1,minWidth:0,padding:12,border:'1px solid #c2d0d9',borderRadius:8}} value={q} maxLength={500} onChange={e=>setQ(e.target.value)} placeholder="输入英文论文标题或关键词"/>
   <button className="primary" disabled={!q.trim()||!!state.includes('中…')}>检索</button>
  </form>
  <p role="status">{state}</p>
  {!rows.length&&examples.map(p=><button style={{display:'block',textAlign:'left',margin:'12px 0'}} key={p.id} disabled={state.includes('中…')} onClick={()=>search(p.title)}>{p.title}</button>)}
  {!!hits.length&&<aside style={{padding:14,background:'#eef5f6',color:'#173443'}}>
   <b>GPU 离线实验 · 各方法首条结果</b>
   <p>仅展示与原始标题完全匹配的历史检索记录，未实时调用 GPU。下方列表为本机 BM25 结果。</p>
   {hits.map(h=><p key={h.method}><strong>{h.method}　</strong><a href={'https://www.semanticscholar.org/paper/'+h.id} target="_blank" rel="noreferrer">{h.title}</a></p>)}
  </aside>}
  {rows.map(p=><article key={p.id} style={{borderTop:'1px solid #d4dfe8',padding:'14px 0'}}>
   <a href={'https://www.semanticscholar.org/paper/'+p.id} target="_blank" rel="noreferrer"><b>{p.title}</b></a>
   <p style={{lineHeight:1.65}}>{p.abstract}</p>
  </article>)}
  {!!rows.length&&<button className="tab" onClick={()=>search('')}>查看原始题目</button>}
 </section>
}

