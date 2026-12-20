import React,{useState} from 'react'
import {ArrowLeft,BookOpen,Check,ChevronRight,Play,RotateCcw,Search,X} from 'lucide-react'

type Work={
 id:string,title:string,date:string,citations:number|null,estimate:number|null,
 versions:string[],named:boolean,hits:string[],open:boolean
}
export type Preview={items:Work[],selection:string[],pinned?:string[],warnings:string[],manual:boolean,requests:number}

export function Representatives({data,values,back,refresh,confirm,busy,error}:{
 data:Preview,values:Record<string,string>,back:()=>void,refresh:(ids?:string[])=>void,
 confirm:(ids:string[],start:boolean)=>void,busy:boolean,error:string
}){
 const [chosen,choose]=useState<string[]>(()=>data.manual?data.selection:[])
 const [query,search]=useState('')
 const [limit,more]=useState(12)
 const splitIndexes=values['sources.citation_indexes'].split(/[,，]/).map(v=>v.trim())
 const goal=Number(values['positive_discovery.target_per_work'])
 const byId=new Map(data.items.map(w=>[w.id,w]))
 const ids=chosen.filter(id=>byId.has(id))
 const selected=ids.map(id=>byId.get(id)!)

 const pinned=data.manual?undefined:(data.pinned??data.selection)
 const pool=React.useMemo(()=>{
   const rank=new Map(pinned?.map((id,i)=>[id,i]))
   return [...data.items].sort((a,b)=>
     (rank.get(a.id)??rank.size)-(rank.get(b.id)??rank.size)||
     (b.citations??-1)-(a.citations??-1))
 },[data.items,pinned])
 const words=query.trim().toLowerCase().split(/\s+/)
 const matches=pool.filter(w=>words.every(q=>[w.title,...w.versions].join(' ').toLowerCase().includes(q)))
 const toggle=(id:string)=>choose(prev=>prev.includes(id)?prev.filter(k=>k!==id):[...prev,id])
 const risk=(w:Work)=>{
   const n=w.estimate??(w.versions.length===1?w.citations:null)
   if(n===null)return ''
   if(n===0)return w.estimate===0?'OpenAlex 区间内 0 条':'OpenAlex 总被引记录为 0'
   if(n<goal)return '少于每篇目标'
   return n<10?'引用储备较少':''
 }
 return <div className="grid picker">
   <section>
     <div className="pick-head">
       <div className="pick-tools">
         <button onClick={back} disabled={busy}><ArrowLeft/>调整条件</button>
         <button onClick={()=>refresh()} disabled={busy}><RotateCcw/>重新推荐</button>
       </div>
       <h2>选择代表作</h2>
       <p>共 {data.items.length} 篇作品，{data.manual?'按输入指定':'系统推荐'} {data.selection.length} 篇。推荐仅供参考，请自行勾选调查作品。</p>
       <small>区间估算取自 OpenAlex，未扣除重复版本或非论文记录。被引总数与正向引用数量不同。</small>
       {data.warnings.map(m=><p key={m} className="pick-warn">{m}</p>)}
       <label className="pick-search"><Search/><input type="search" aria-label="搜索代表作" placeholder="搜索题名或 OpenAlex ID"
         value={query} onChange={e=>{search(e.target.value);more(12)}}/></label>
       <small>共 {matches.length} 篇 · {pinned?.length?'推荐作品优先，其余按':'按'} OpenAlex 总被引量从高到低排列，未知排在最后</small>
     </div>
     {matches.slice(0,limit).map(w=>{
       const on=ids.includes(w.id)
       return <label className="pick-row" key={w.id} data-picked={on}>
         <input type="checkbox" checked={on} disabled={busy||(!on&&ids.length>=30)} onChange={()=>toggle(w.id)}/>
         <span>
           <small>{w.date}　{w.id} {w.open?' · 有全文线索':''}</small>
           <b>{w.title}</b>
           <span className="pick-tags">
             {data.selection.includes(w.id)&&<em>{data.manual?'指定':'推荐'}</em>}
             {w.named&&<em>题名命中</em>}
             {w.hits.map(hit=><em key={hit}>{hit}</em>)}
           </span>
           <span className="pick-meta">总被引 {w.citations??'未知'}{w.estimate!==null&&' · 区间估算 '+w.estimate+' 条'}
             {risk(w)&&<span>{risk(w)}</span>}</span>
         </span>
       </label>
     })}
     {!matches.length&&<p className="note">没有匹配的论文，请更换搜索词或调整代表作年份。</p>}
     {matches.length>limit&&<button className="pick-more" onClick={()=>more(limit+20)}>显示更多作品 <ChevronRight/></button>}
   </section>
   <button className="pick-jump" onClick={()=>document.getElementById('picked')?.scrollIntoView({block:'start'})}>
     已选 {ids.length} 篇 · 查看与确认 <ChevronRight/>
   </button>
   <aside id="picked">
     <div className="head"><BookOpen/> 已选 {ids.length} 篇</div>
     {selected.map((w,i)=><button className="pick-selected" key={w.id} aria-label={'移除 '+w.title} disabled={busy} onClick={()=>toggle(w.id)}>
       <span>{i+1}. {w.title}<small>{w.estimate!==null?'区间估算 '+w.estimate+' 条':'被引 '+(w.citations??'未知')}　{risk(w)}</small></span><X/></button>)}
     {!ids.length&&<p>请至少选择一篇代表作。</p>}
     {selected.some(w=>w.estimate===null)&&splitIndexes.includes('openalex')&&
       <button disabled={busy} onClick={()=>refresh(ids)}><Search/>核对所选作品的区间估算</button>}
     {ids.length===30&&<small>最多选择 30 篇。</small>}
     {selected.some(risk)&&<p className="pick-warn">部分作品引用储备有限，可能无法达到正向目标。可保留选择或更换作品。</p>}
     <dl><dt>每篇正向目标</dt><dd>{goal} 篇</dd><dt>总目标</dt><dd>{ids.length*goal} 个引用关系</dd>
     <dt>费用上限</dt><dd>＄{values['budget.max_model_estimated_usd']}</dd></dl>
     {error&&<p role="alert">{error}</p>}
     <button className="primary" disabled={busy||!ids.length} onClick={()=>confirm(ids,true)}><Play/>确认并启动调查</button>
     <button disabled={busy||!ids.length} onClick={()=>confirm(ids,false)}><Check/>仅保存所选配置</button>
     <small aria-live="polite">{busy?'正在处理，请稍候…':'本次预览联网 '+data.requests+' 次，未调用模型。确认后按勾选顺序锁定作品。'}</small>
   </aside>
 </div>
}
