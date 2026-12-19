import React,{useEffect,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {BookOpen,ArrowUpRight,History,Plus,ChevronRight,Check,Play,Pause,FileText,ArrowLeft,Download,Network} from 'lucide-react'
import {ArrowUp,ArrowDown,GripVertical,RotateCcw} from 'lucide-react'
import './style.css'
import {Representatives,type Preview} from './representatives'
import {EvidenceCard} from './evidence'

const stages=['选篇与索引','定向检索','声望核验','生成报告']
const labels:Record<string,string>={running:'调查中',created:'待启动',ready:'待继续',paused:'已暂停',failed:'需检查',completed:'已完成',pausing:'暂停中',interrupted:'已中断',yes:'开启',no:'关闭'}
const titles=['学者与身份线索','时间与代表作','文献来源','调用预算','关注方向与问题']
const sections=[['teacher'],['scope'],['sources','positive_discovery'],['budget'],['focus']]
const priorityNames:Record<string,string>={prestige:'作者声望',keywords:'关键词相关性',citation_types:'引用类型'}
const defaultOrder=Object.keys(priorityNames)
const missingFields:Record<string,string>={keywords:'focus.research_directions',citation_types:'focus.citation_types'}
function priorityState(values:Record<string,string>){
 const order=values['focus.priority']?.split(/[,，]/).map(v=>v.trim())||defaultOrder
 const enabled=order.filter(k=>k==='prestige'||values[missingFields[k]]?.split(/[,，]/).some(t=>t.trim()))
 return {order,enabled,summary:enabled.map(k=>priorityNames[k]).join(' → ')}
}
function PriorityEditor({values,change}:{values:Record<string,string>,change:(order:string[])=>void}){
 const {order,enabled,summary}=priorityState(values)
 const [drag,setDrag]=useState(''),[over,setOver]=useState('')
 function move(key:string,index:number){
   const next=order.filter(k=>k!==key)
   next.splice(index,0,key)
   change(next)
 }
 const first=order[0]
 return <section className="priority wide" aria-label="自定义优先级">
 <div className="priorityTitle">自定义优先级<small>拖动或使用箭头调整核查顺序</small></div>
 <ol>{order.map((key,i)=><li key={key} draggable
   className={over===key&&drag!==key?'drop':''}
   onDragStart={e=>{e.dataTransfer.setData('text/plain',key);e.dataTransfer.effectAllowed='move';setDrag(key)}}
   onDragOver={e=>{if(drag){e.preventDefault();setOver(key)}}}
   onDrop={e=>{e.preventDefault();if(drag)move(drag,i);setDrag('');setOver('')}}
   onDragEnd={()=>{setDrag('');setOver('')}}>
   <GripVertical/><b>{i+1}</b><span>{priorityNames[key]}{!enabled.includes(key)&&<small>未填写{key==='keywords'?'关键词':'关注引用类型'}，暂不参与排序</small>}</span>
   <button type="button" aria-label={'上移'+priorityNames[key]} disabled={i===0} onClick={()=>move(key,i-1)}><ArrowUp/></button>
   <button type="button" aria-label={'下移'+priorityNames[key]} disabled={i===order.length-1} onClick={()=>move(key,i+1)}><ArrowDown/></button>
 </li>)}</ol>
 <div aria-live="polite">
 {!enabled.includes(first)&&<button type="button" className="fillFirst" onClick={()=>document.getElementById(missingFields[first])?.focus()}>
   补充{first==='keywords'?'关键词':'关注引用类型'}以启用第一优先级 <ArrowUp/></button>}
 <small>{enabled.length===1?'可选条件均为空，自动使用作者声望优先。':'实际核查顺序为 '+summary}</small></div>
 <button type="button" className="restore" onClick={()=>change(defaultOrder)}><RotateCcw/>恢复默认排序</button>
 </section>
}
const api='/api/tasks'
async function request(url:string, body?:any){
 const r=await fetch(url,body?{method:'POST',headers:{'Content-Type':'application/json','X-Investigation':'local'},body:JSON.stringify(body)}:{})
 const data=await r.json()
 if(!r.ok) throw Error(data.detail)
 return data
}
const uses:Record<string,string>={ADOPT:'方法采用',EXTEND:'方法扩展',PRAISE:'正向评价',RESOURCE_REUSE:'资源复用',IMPLEMENTED_INSPIRATION:'受启发并实现'}
function splitTerms(value:string){
 return (value||'').split(/[,，]/).map(t=>t.trim()).filter(Boolean)
}
function IntentSummary({analysis:a}:{analysis:any}){
 if(!a?.goal||(!a.goal.question&&!a.groups.length))return null
 return <div className="intent">
   <div className="priorityTitle">调查目标 · {a.goal.label}<small>{a.fallback?'模型解析未成功，已使用本地规则':a.source==='model'?'模型解析':'本地规则'}</small></div>
   {['CORE','GENERAL'].map(category=>{
     const groups=a.groups.filter((g:any)=>g.category===category)
     return groups.length>0&&<div className="concepts" key={category}><b>{category==='CORE'?'核心':'通用'}</b>
       {groups.map((g:any)=><span key={g.originals[0]}>{g.originals.join(' / ')}</span>)}</div>
   })}
   {a.groups.length>0&&<details><summary>查看分类依据与别名 <ChevronRight/></summary>
     {a.groups.map((g:any)=><p key={g.originals[0]}>{g.terms.join(' / ')}<small>{g.reason}</small></p>)}</details>}
   <small>调查目标仅在优先级条件相同时辅助排序。引用用途以全文核查为准。</small>
 </div>
}
function App(){
 const [form,F]=useState<any>(),[values,V]=useState<Record<string,string>>({}),[page,P]=useState('new'),[jobs,J]=useState<any[]>([]),[job,T]=useState<any>(),[error,E]=useState(''),[busy,B]=useState(false),[limits,L]=useState<Record<string,string>>({})
 const [preview,setPreview]=useState<Preview>(),[revision,setRevision]=useState(0)
 const [proofs,Proofs]=useState<Record<string,any>>({})
 const open=(t:any)=>{T(t);L({});P('detail');E('')}
 useEffect(()=>{request('/api/form').then(f=>{F(f);V(f.values)}).catch(e=>E(e.message))},[])
 useEffect(()=>{
   if(page==='detail'&&job){
     const s=new EventSource(api+'/'+job.id+'/events')
     s.onmessage=e=>T(JSON.parse(e.data))
     return ()=>s.close()
   }
   const refresh=()=>request(api).then(J).catch(e=>E(e.message))
   refresh()
   const id=setInterval(refresh,8000)
   return ()=>clearInterval(id)
 },[page,job?.id])
 async function previewWorks(ids?:string[]){
   B(true);E('')
   try{
     const input=ids?{...values,'scope.representative_ids':ids.join(', ')}:values
     const result=await request('/api/representatives/preview',input)
     setPreview(result);setRevision(r=>r+1);P('preview');window.scrollTo(0,0)
   }catch(e:any){E(e.message)}finally{B(false)}
 }
 async function confirmWorks(ids:string[],start:boolean){
   B(true);E('')
   try{
     const task=await request(api,{...values,'scope.representative_ids':ids.join(', '),'scope.representative_count':String(ids.length)})
     open(task);window.scrollTo(0,0)
     if(start)open(await request(api+'/'+task.id+'/start',{}))
   }catch(e:any){E(e.message)}finally{B(false)}
 }
 async function act(action:string){
   B(true);E('')
   try{
     let t=job
     if(action==='create'){t=await request(api,values);open(t);return}
     const result=await request(api+'/'+t.id+'/'+action,action==='start'?limits:{})
     if(action==='partial-report')T(result)
     else open(result)
   }catch(e:any){E(e.message)}finally{B(false)}
 }
 const count=values['scope.representative_ids']?.split(/[,，]/).filter(Boolean).length||Number(values['scope.representative_count'])
 const active=job?.status==='running'||job?.status==='pausing'
 const base='/files/'+job?.id+'/W-11/'
 const canChoose=['paused','failed','interrupted','ready'].includes(job?.status)
 const partialBase='/files/'+job?.id+'/W-11-partial/'
 const done=job?.status==='completed'
 const selection:any[]=Object.values(job?.selected||{})
 const selected=selection.flatMap(x=>x.selected)
 useEffect(()=>{
   Proofs({})
   if(page!=="detail"||!done)return
   const controller=new AbortController()
   fetch(api+'/'+job.id+'/evidence',{signal:controller.signal}).then(r=>{
     if(!r.ok)throw Error()
     return r.json()
   }).then(rows=>{
     if(!controller.signal.aborted)Proofs(rows)
   }).catch(e=>{if(e.name!=="AbortError")E("无法加载证据附录")})
   return ()=>controller.abort()
 },[page,base,done])
 function reuse(){
   const inputs={...form.values}
   for(const [key] of form.fields){
     const [section,field]=key.split(".")
     const v=job.config[section]?.[field]
     if(v!==undefined) inputs[key]=Array.isArray(v)?v.join(", "):typeof v==="boolean"?(v?"yes":"no"):String(v)
   }
   V(inputs);P("new");E("")
 }
 return <><header><div><strong><Network/> 引文调查</strong><nav>
 <button className={page==='new'||page==='preview'?'on':''} disabled={busy} onClick={()=>{P('new');E('')}}><Plus/>新建调查</button>
 <button className={page==='detail'||page==='history'?'on':''} disabled={busy} onClick={()=>{P('history');E('')}}><History/>调查记录</button></nav>
 <small><i/> 本地工作台</small></div></header>
 <main><div className="intro"><div><b> SCHOLAR CITATION　 /　 俞凯</b>
 <h1>{page==='preview'?'代表作预览':page==='new'?'新建引用调查':page==='history'?'调查记录':done?'调查结果':'调查进度'}</h1>
 <p>{page==='preview'?values['teacher.name']+' · 引用区间 '+values['scope.citing_from']+' 至 '+values['scope.citing_to']:page==='new'?'选定代表作，追踪后续论文中有原文支持的采用、扩展、肯定与资源复用。':page==='history'?'查看已保存的配置、运行进度和证据报告。':job.id}</p></div>
 {page==='detail'&&<button onClick={()=>P('history')}><ArrowLeft/>返回记录</button>}</div>
 {page==='preview'&&preview&&<Representatives key={revision}
   data={preview} values={values} busy={busy} error={error} back={()=>{E('');P('new')}} refresh={ids=>previewWorks(ids||[])} confirm={confirmWorks}/>}
 {error&&page!=="new"&&page!=="preview"&&<p role="alert">{error}</p>}
 {page==='new'&&form&&<form onSubmit={e=>{e.preventDefault();if(!busy)previewWorks()}}>
 <section inert={busy}>{titles.map((title,i)=><details key={title} open={i<2||i===4}>
 <summary><em>0{i+1}</em>{title}<small>{i===4?'可选':i===3?'USD '+values['budget.max_model_estimated_usd']:''}</small><ChevronRight/></summary>
 <article>{form.fields.filter(([k]:string[])=>sections[i].includes(k.split(".")[0])).map(([key,label,kind]:string[])=>{
 if(key==='focus.citation_types'){
   const selected=splitTerms(values[key])
   return <fieldset className="wide useChoices" key={key}><legend>关注引用类型</legend>
   {Object.entries(uses).map(([code,name],index)=><label key={code}>
   <input type="checkbox" id={index===0?key:undefined} checked={selected.includes(code)}
     onChange={e=>V({...values,[key]:(e.target.checked?[...selected,code]:selected.filter(v=>v!==code)).join(', ')})}/>{name}</label>)}</fieldset>
 }
 if(key==='focus.research_directions')return <div key={key} className="wide">
   <label>关注关键词<input id={key} value={values[key]} placeholder="例如 ASR, speech corpus, LLM" onChange={e=>V({...values,[key]:e.target.value})}/></label>
   <small>用逗号分隔。启动后系统结合重点问题自动分类并识别别名，最多额外调用一次模型。</small>
   <div className="concepts">{splitTerms(values[key]).map((term,i)=><button key={i} type="button" aria-label={'移除'+term}
     onClick={()=>V({...values,[key]:splitTerms(values[key]).filter((_,j)=>j!==i).join(', ')})}>{term} ×</button>)}</div>
 </div>
 if(key==='focus.priority')return <PriorityEditor key={key} values={values} change={order=>V({...values,[key]:order.join(', ')})}/>
 const props={id:key,value:values[key],onChange:(e:any)=>V({...values,[key]:e.target.value})}
 return <label key={key} className={kind==='list'||key==='focus.question'?'wide':''}>{label}
 {kind.includes('|')?<select {...props}>{kind.split('|').map(k=><option key={k} value={k}>{labels[k]}</option>)}</select>:key==='focus.question'?<textarea {...props} placeholder="希望从引用原文中了解什么？"/>:<input {...props} placeholder={kind==='list'?'多项用逗号分隔':'选填'} type={kind==='date'?'date':['int','float'].includes(kind)?'number':'text'} min={kind==='int'&&!key.startsWith('budget')?1:0} step={kind==='float'?'any':1}/>}</label>})}
 <small className="wide">{['固定核对俞凯的 OpenAlex 身份。主页仅留档，ORCID 和 Semantic Scholar ID 将交叉核对。','年份用逗号分隔。指定作品后按 ID 列表确定数量。','引用索引可填 openalex、semantic_scholar，多个来源用逗号分隔。系统自动补取 Semantic Scholar 引用语境。','预算按任务累计，费用为模型预估值。','优先级只调整核查先后，所有证据执行相同核验标准。'][i]}</small></article></details>)}</section>
 <aside><div className="head"><BookOpen/> 调查摘要</div><h2>{values['teacher.name']}</h2><p>{values['teacher.institution']}</p>
 <dl><dt>代表作年份</dt><dd>{values['scope.representative_years'].replace(/[,，] */,' – ')}</dd><dt>代表作</dt><dd>{count} 篇</dd><dt>每篇正向目标</dt><dd>{values['positive_discovery.target_per_work']} 篇</dd><dt>总目标</dt><dd>{count*Number(values['positive_discovery.target_per_work'])} 个引用关系</dd><dt>核查顺序</dt><dd>{priorityState(values).summary}</dd><dt>预估费用上限</dt><dd>＄{values['budget.max_model_estimated_usd']}</dd></dl>
 {error&&<p role="alert">{error}</p>}<button className="primary" disabled={busy}>{busy?'正在读取论文索引…':'预览并选择代表作'} <ChevronRight/></button>
 <small>预览使用本地关键词规则，联网核对索引，不调用模型。每次预览独立受 HTTP 上限约束。</small>
 <button type="button" disabled={busy} onClick={()=>act('create')}>仅保存配置，跳过预览</button></aside></form>}
 {page==='history'&&<section>{jobs.map(t=><button className="row" key={t.id} onClick={()=>open(t)}><FileText/><span>{t.works[0]?.anchor.title||'俞凯 · 引用调查'}<small>{t.id}</small></span><b>{labels[t.status]}</b><ChevronRight/></button>)}{!jobs.length&&<aside>暂无调查记录</aside>}</section>}
 {page==='detail'&&job&&<div className="grid"><section>
 <details open><summary><i/>{labels[job.status]}<ChevronRight/></summary>
 <div className="steps">{stages.map((s,i)=><span key={s} className={job.status==='paused'&&job.stage==='discovery'&&i===1?'now':job.completed.length>i?'ok':i===job.completed.length?'now':''}>{job.completed.length>i?<Check/>:i+1} {s}</span>)}</div>
 <IntentSummary analysis={job.keyword_analysis}/>
 {job.progress?.message&&<p className="note">{job.progress.message}</p>}
 {job.selection_warnings?.map((m:string)=><p className="note" key={m}>{m}</p>)}
 {job.message&&<p role="alert">{job.message}</p>}
 {!job.works.length&&<p className="note">{active?'正在核对学者与论文索引，请稍候。':'启动后将联网核对学者身份并选择代表作。'}</p>}
 {job.works.map((w:any)=>{
 const c=job.coverage[w.key],s=job.selected[w.key]
 return <div className="work" key={w.key}><b>{w.publication_date.slice(0,4)} · {w.role}</b><h3>{w.anchor.title}</h3>
 {c?.citation_message&&<small>{c.citation_message}</small>}
 {job.contexts?.[w.key]&&<small>Semantic Scholar · {job.contexts[w.key].status==='FAILED'?'获取失败，引用数量未知':`已获取 ${job.contexts[w.key].retrieved} 条${job.contexts[w.key].status==='PARTIAL'?' · 分页或版本不完整':''}`}</small>}
 {c&&<><progress value={s?s.selected.length:c.positive_papers} max={c.target_positive_papers}/><p>初筛通过 {c.fragment_screening.FRAGMENT_POSITIVE||0}　取得全文 {c.fulltexts}　确认正向 {c.positive_papers} / {c.target_positive_papers}</p>
 {c.priority_labels&&<small>实际核查顺序为 {c.priority_labels.join(' → ')}</small>}
 {c.supplement?.checked>0&&<small>配额补查 {c.supplement.checked} 篇，取得全文 {c.supplement.fulltexts} 篇，定位 {c.supplement.located} 篇，新增正向 {c.supplement.positive} 篇 · 正文请求 {c.supplement.http_requests} 次 · {c.supplement.seconds} 秒</small>}
 {c.stop_reason==='BACKFILL_LIMIT'&&<small>已达到补查上限，仍有候选未经全文核查。</small>}
 {c.no_context_fulltext&&<small>无片段全文探查 {c.no_context_fulltext.checked} 篇，确认正向 {c.no_context_fulltext.positive} 篇</small>}
 {c.stop_reason==='FULLTEXT_PROBE_LIMIT'&&<small>无片段全文探查已结束，距目标还差 {c.target_positive_papers-c.positive_papers} 篇。</small>}
 {c.stop_reason==='CONTEXT_SOURCE_UNAVAILABLE'&&<small>引用来源中断，继续调查可补取缺失数据。</small>}
 {c.stop_reason==='CANDIDATES_EXHAUSTED'&&<small>已核查完符合条件的候选，距目标还差 {s?.shortfall??c.target_positive_papers-c.positive_papers} 篇</small>}</>}
 {s?.selected.map((r:any)=><details className="citation" key={r.paper_id}><summary className="paper"><em>{r.level}</em><span>{r.title}<small>{proofs[r.evidence_ids[0]]?.teacher?"俞凯共同署名 · ":""}{r.evidence_ids.length} 条原文证据</small></span><ChevronRight/></summary>
 {r.evidence_ids.map((id:string)=>proofs[id]
   ? <EvidenceCard key={job.id+id} task={job.id} row={proofs[id]} labels={uses}/>
   : <a key={id} target="_blank" href={base+"report.html#ev-"+id}>在报告中核对证据 <ArrowUpRight/></a>)}</details>)}</div>})}
 </details>
 {done&&<details open><summary>最终声望等级 · 按入选关系统计</summary><article>{['S','A','B','C','U'].map(l=><div className="wide grade" key={l}>{l}<progress max={selected.length||1} value={selected.filter(r=>r.level===l).length}/>{selected.filter(r=>r.level===l).length}</div>)}<small className="wide">C 为指标线索，U 为待核。</small></article></details>}
 </section><aside><div className="head">累计用量</div><dl>{[['HTTP 请求','http_requests'],['模型调用','model_calls'],['Token','model_reported_tokens'],['费用（美元）','model_estimated_usd']].map(([name,key])=><React.Fragment key={key}><dt>{name}</dt><dd>{Number((job.budget.usage?.[key]||0).toFixed(4))}</dd></React.Fragment>)}</dl>
 {canChoose&&<div className="resume-options">
   <strong>选择下一步</strong>
   <button className="primary" disabled={busy} onClick={()=>act('start')}><Play/>继续调查</button>
   <small>从断点继续联网核查，沿用累计用量。可在下方调整预算。</small>
   <button className="checkpoint-action" disabled={busy} onClick={()=>act('partial-report')}><FileText/>根据现有资料生成报告</button>
   <small>{job.works.length?'仅汇总已保存的材料。':'选篇尚未完成，当前报告仅能展示调查范围。'}不联网、不调用模型，之后仍可继续调查。</small>
 </div>}
 {job.partial_available&&<div className="checkpoint-links" role="status">
   <a target="_blank" rel="noreferrer" href={partialBase+'report.html'}>查看阶段报告 <ArrowUpRight/></a>
   <a href={partialBase+'evidence-appendix.csv'} download><Download/>阶段证据 CSV</a>
   <small>保留生成时的结果，继续调查后不会自动更新。</small>
 </div>}
 {!done&&job.report_available&&!active&&<a target="_blank" href={base+'report.html'}>查看已有报告 <ArrowUpRight/></a>}
 {done?<><a className="primary" target="_blank" href={base+'report.html'}>查看完整报告 <ArrowUpRight/></a><a href={base+'evidence-appendix.csv'} download><Download/> 下载证据 CSV</a></>:active?<button disabled={busy||job.status==='pausing'} onClick={()=>act('pause')}><Pause/>请求暂停</button>:<>
 {form?.fields.filter(([k]:string[])=>k.startsWith('budget.')).map(([k,label]:string[])=>{const key=k.split('.')[1];return <label key={k}>{label}<input type="number" min="0" value={limits[key]??job.config.budget[key]} onChange={e=>L({...limits,[key]:e.target.value})}/></label>})}
 {!canChoose&&<button className="primary" disabled={busy} onClick={()=>act('start')}><Play/>联网启动调查</button>}</>}
 <button onClick={reuse}><Plus/>复用表单设置</button>
 <details><summary>查看配置<ChevronRight/></summary><pre>{JSON.stringify(job.config,null,2)}</pre></details></aside></div>}
 </main></>
}
createRoot(document.getElementById('root')!).render(<App/>)
