import React,{useEffect,useRef,useState} from 'react'
import {createPortal} from 'react-dom'
import {ArrowUpRight,Copy,BookOpen,X,ChevronRight} from 'lucide-react'

type Part={kind:string,text:string}
type Paragraph={number:number,page?:number,role:string,parts:Part[]}
type Trace={paragraphs:Paragraph[],source:string|null,warning:string}
type Evidence={
 id:string,quote:string,nature:string[],parts:Part[],display_location:string,
 location:{pdf_page?:number},citing_work:string,cited_work:string,reason:string,
 reference:string[],format:string,version:string,digest:string,url:string
}

function Excerpt({parts}:{parts:Part[]}){
 return <blockquote className="extract" lang="en">{parts.map(({kind,text},i)=>
   kind==='use'||kind==='marker'?<mark key={i} data-hit={kind}>{text}</mark>
   :<span key={i} data-hit={kind}>{text}</span>)}</blockquote>
}

export function EvidenceCard({task,row,labels}:{task:string,row:Evidence,labels:Record<string,string>}){
 const [open,setOpen]=useState(false)
 const [copied,setCopied]=useState('')
 const report='/files/'+task+'/W-11/report.html#ev-'+encodeURIComponent(row.id)
 const kinds={...labels,BACKGROUND:'背景提及',BASELINE:'基线比较',NEGATIVE:'局限或负面评价',INSPIRATION:'设计启发（未确认实施）'} as Record<string,string>
 async function copy(){
   try{await navigator.clipboard.writeText(row.quote);setCopied('已复制')}
   catch{setCopied('请手动选择原句复制')}
 }
 return <div className="quote" data-evidence={row.id}>
   <b>{row.nature.map(k=>kinds[k]||k).join(' · ')}</b>
   <Excerpt parts={row.parts}/>
   <small>{row.display_location}</small>
   <div className="proof-actions">
     <button className="read-original" onClick={()=>setOpen(true)}><BookOpen/>原文溯源</button>
     <button onClick={copy} aria-live="polite"><Copy/>{copied||'复制原句'}</button>
     <a target="_blank" rel="noreferrer" href={report}>署名与荣誉 <ArrowUpRight/></a>
   </div>
   {open&&createPortal(<Reader task={task} row={row} close={()=>setOpen(false)}/>,document.body)}
 </div>
}

function Reader({task,row,close}:{task:string,row:Evidence,close:()=>void}){
 const dialog=useRef<HTMLDialogElement>(null)
 const [data,setData]=useState<Trace>()
 useEffect(()=>{
   const el=dialog.current!
   el.showModal()
   const controller=new AbortController()
   fetch('/api/tasks/'+task+'/evidence/'+encodeURIComponent(row.id),{signal:controller.signal})
     .then(r=>{if(!r.ok)throw Error();return r.json()})
     .then(setData).catch(e=>{
       if(e.name!=='AbortError')setData({paragraphs:[],source:null,warning:'暂时无法读取原文，以下为存档引文。'})
     })
   return ()=>{controller.abort();el.close()}
 },[task,row.id])
 function jump(kind:string,initial=false){
   const body=dialog.current?.querySelector('.reader-body')
   const target=body?.querySelector('.extract [data-hit="'+kind+'"]')
   if(!body||!target)return
   const y=target.getBoundingClientRect().top-body.getBoundingClientRect().top
   if(!initial||y>body.clientHeight-65)body.scrollTop+=y-body.clientHeight*.4
 }
 React.useLayoutEffect(()=>{if(data)jump('marker',true)},[data])
 const hasHit=(kind:string)=>data?.paragraphs.some(p=>p.parts.some(part=>part.kind===kind))
 const source=(page?:number)=>'/files/'+task+'/W-09/'+data?.source+(page?'#page='+page:'')
 const page=row.location?.pdf_page
 return <dialog className="reader" ref={dialog} aria-label="原文溯源" onCancel={close}
   onClick={e=>{if(e.target===dialog.current)close()}}>
   <div className="reader-bar"><strong><BookOpen/>原文溯源</strong>
     <button aria-label="关闭原文" onClick={close}><X/></button></div>
   <div className="reader-body">
     <small>引用论文 · {row.format}　{row.version}</small>
     <h2>{row.citing_work}</h2>
     {data&&data.paragraphs.length>0&&<div className="reader-key">
       {hasHit('marker')&&<button onClick={()=>jump('marker')}><mark data-hit="marker">引用标记</mark></button>}
       {hasHit('use')&&<button onClick={()=>jump('use')}><mark data-hit="use">正向用途依据</mark></button>}
       {hasHit('quote')&&<button onClick={()=>jump('quote')}><span data-hit="quote">引用原句</span></button>}
     </div>}
     {!data&&<p role="status">正在核对原文快照…</p>}
     {data?.warning&&<p role="status">{data.warning}</p>}
     {data&&!data.paragraphs.length&&<><small>{row.display_location}</small><Excerpt parts={row.parts}/></>}
     {data?.paragraphs.map(p=>{
       const label=p.role+' · 第 '+p.number+' 段'
       const excerpt=<Excerpt parts={p.parts}/>
       return ['上文','下文'].includes(p.role)
         ? <details key={p.number}><summary>{label}<ChevronRight/></summary>{excerpt}</details>
         : <div className="reader-focus" key={p.number}>
           <div>{label}{p.page&&<a href={source(p.page)} target="_blank" rel="noreferrer">PDF 第 {p.page} 页 <ArrowUpRight/></a>}</div>{excerpt}</div>
     })}
     <h3>判定依据</h3>{row.reason}
     <h3>被引代表作</h3>{row.cited_work}
     {row.reference?.length>0&&<details><summary>参考文献条目<ChevronRight/></summary>
       {[row.reference].flat().map((ref,i)=><p key={i}>{ref}</p>)}</details>}
     {data?.source&&<small>已核对原文快照 · SHA-256<br/>{row.digest}</small>}
   </div>
   <div className="proof-actions">
     {data?.source&&<a className="read-original" href={source(page)} target="_blank" rel="noreferrer">
       {page?'打开 PDF 第 '+page+' 页':'打开 '+row.format+' 文本快照'}<ArrowUpRight/></a>}
     {row.url&&<a href={row.url} target="_blank" rel="noreferrer">论文来源页 <ArrowUpRight/></a>}
   </div>
 </dialog>
}
