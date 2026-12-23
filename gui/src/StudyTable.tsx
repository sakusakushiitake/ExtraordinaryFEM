import {useEffect,useState} from "react"
import {DesignResults} from "./DesignResults"
import {ArrowLeftRight,Download,Minimize2,Maximize2} from "lucide-react"
import {fmt,pc,save,Study,StudyCase} from "./types"

type Props={study:Study,show:(index:number,compare:boolean)=>void,canCompare:boolean}
function pathName(x:StudyCase){
 const a=x.start
 const extra=a?.ne_initial?"n₀ "+fmt(a.ne_initial):a?.seed_mesh?fmt(1e3*a.seed_mesh)+" mm":a?.reverse?"逆順":"順方向"
 return "P"+((x.path??0)+1)+" · "+extra
}
function conditions(x:StudyCase){
 const p=x.parameters,n=p["gas.N2"]
 if(x.rotation_passed!=null&&Object.keys(p).length===3&&n!=null&&p.pressure!=null&&p.microwave_power!=null){
  const gas=n===0?"Ar":n===1?"N₂":n===.5?"Ar / N₂ 等量":"N₂ "+fmt(100*n)+"%"
  return [gas,fmt(p.pressure)+" Pa",fmt(p.microwave_power)+" W"].join(" · ")
 }
 return Object.entries(p).map(([k,v])=>k+" = "+v).join(", ")
}
const keys=["stats.absorbed","stats.ne_avg","stats.dc_bias","wafer.ion_flux.mean","wafer.ion_flux.cv","wafer.N_flux.mean","wafer.N_flux.cv"]
const labels=["吸収 W","電子密度 m⁻³","DC V","イオン束","イオン CV","N 束","N CV"]

export function StudyTable({study,show,canCompare}:Props){
 const [large,expand]=useState(false)
 useEffect(()=>{
  if(!large)return
  const close=(ev:KeyboardEvent)=>{if(ev.key==="Escape")expand(false)}
  window.addEventListener("keydown",close)
  return ()=>window.removeEventListener("keydown",close)
 },[large])
 const [page,set]=useState(study.designs?"designs":"results")
 const designs=page==="designs"&&!!study.designs
 const curves=study.secants??[]
 const hasPaths=study.cases.some(x=>x.path!=null)
 const reversible=!study.designs&&study.cases.some(x=>x.rotation_passed!=null)
  &&study.cases.every(x=>x.error||x.rotation_passed!=null)
 const sensitivity=!designs&&page!=="results"&&curves.length>0
 const scaled=page==="scaled"
 const value=(x:StudyCase,key:string)=>{
  const [kind,field,sub]=key.split(".")
  return kind==="stats"?x.stats?.[field]:x.wafer?.[field]?.[sub]
 }
 function download(){
  // Use explicit numeric response columns, and quote variable names.
  const csv=(v:unknown)=>typeof v==="string"?'"'+(/^[=+@\-\s]/.test(v)?"'":"")+v.replaceAll('"','""')+'"':String(v??"")
  const axes=Array.from(new Set(study.cases.flatMap(c=>Object.keys(c.parameters))))
  const rotationKeys=reversible?["rotation","passed","iterations","local_energy_residual","floor_nodes","knot_corrections","short_history_at","relaxation_changed_at","relaxation_restart_at","error"]:[]
  const records=designs?[
   ["design","pareto","feasible","score",...axes,...study.goals!.map(g=>g.metric)],
   ...study.designs!.map(x=>[x.design,study.pareto?.includes(x.design),x.feasible,x.score,...axes.map(k=>x.parameters[k]),...study.goals!.map(g=>x.objectives?.[g.metric])])
  ]:sensitivity?[
   ["path","axis","start","end",...keys],
   ...curves.map(x=>[x.path+1,x.axis,x.start,x.end,...keys.map(k=>(scaled?x.elasticity:x.derivative)[k])])
  ]:[
   ["index","design","scenario","path","solution","seed_mesh_m","seed_ne_m-3","from","eligible",...axes,...rotationKeys,...keys],
   ...study.cases.map(x=>[x.index,x.design,x.scenario,(x.path??0)+1,x.solution,x.start?.seed_mesh,x.start?.ne_initial,x.continued_from,x.eligible,
      ...axes.map(k=>x.parameters[k]),...(reversible?[x.ar_n2_kinetics?.n2_rotation,x.rotation_passed??false,x.stats?.iterations,x.stats?.energy_local_residual,x.stats?.floor_nodes,
       x.stats?.energy_knot_corrections,x.stats?.rotation_restart_iteration,x.stats?.coupling_relaxation_iteration,x.stats?.coupling_restart_iteration,x.error]:[]),...keys.map(k=>value(x,k))])
  ]
  save("study_"+page+".csv",new Blob([records.map(row=>row.map(csv).join(",")).join("\n")],{type:"text/csv"}))
 }
 return <div className={"ledger studyReport"+(large?" studyLarge":"")}>
  <div className="auditTools">
   <select aria-label="設計探索の表示" value={sensitivity||designs?page:"results"} onChange={e=>set(e.target.value)}>
    {study.designs&&<option value="designs">設計案の比較</option>}
    <option value="results">条件ごとの解</option>
    {curves.length>0&&<><option value="slope">区間の感度</option><option value="scaled">相対感度</option></>}
   </select>
   {designs?<small>適合 {study.feasible_design_count} / {study.designs!.length} 案　計算 {study.solves} 回</small>:study.multiple_solutions?<span className="auditAlert">同じ設定で複数の解を検出</span>:reversible?<small>可逆回転 · 収束と収支の合格 {study.cases.filter(x=>x.rotation_passed).length} / {study.cases.length} 件</small>:<small>有効 {study.eligible_count} / {study.cases.length} 件</small>}
   <div className="spacer"/>
   <button onClick={()=>save("study.json",new Blob([JSON.stringify(study,null,2)],{type:"application/json"}))}>JSON</button>
   <button onClick={download} title="設計探索を保存"><Download/>CSV</button>
   <button aria-label={large?"元のサイズ":"設計パネルを拡大"} className="link" onClick={()=>expand(!large)}>{large?<Minimize2 size={16}/>:<Maximize2 size={16}/>}</button>
  </div>
  {designs?<DesignResults study={study} show={show}/>:sensitivity?<table><thead><tr>
   <th>経路</th><th>変数</th><th>区間</th>{labels.map(key=><th key={key}>{scaled?key.split(" ")[0]+(key.endsWith("CV")?" CV":""):key}</th>)}
  </tr></thead>
  <tbody>{curves.map((x,i)=><tr key={i}><td>P{x.path+1}</td><td>{x.axis}</td><td>{fmt(x.start)} → {fmt(x.end)}</td>
   {keys.map(k=><td key={k}>{fmt((scaled?x.elasticity:x.derivative)[k],4)}</td>)}</tr>)}</tbody></table>:
  <table className={reversible?"rotationTable":undefined}><thead><tr><th>条件</th>{hasPaths&&<th>経路・初期値</th>}<th>判定</th><th>操作</th>{reversible&&<><th>反復</th><th>局所残差</th></>}{labels.map(t=><th key={t}>{t}</th>)}</tr></thead>
  <tbody>{study.cases.map(x=><tr key={x.index}>
   <td>{x.design!=null&&<div>案 {x.design+1} · {x.scenario==="nominal"?"標準":x.scenario}</div>}{conditions(x)}</td>
   {hasPaths&&<td title={x.cold_retry|| (x.continued_from!=null?"条件 #"+x.continued_from+" から継続":"新しい初期値")}>{pathName(x)} {x.cold_retry?"再試行":x.continued_from!=null?"継続":""}</td>}
   <td title={x.error??x.excluded?.join(", ")} className={(x.solutions??0)>1?"auditAlert":""}>{x.error?"エラー":x.convergence?.extinct?"消炎":!x.convergence?.converged?"未収束":x.rotation_passed===false?"収支等を確認":x.index===study.best_index?"最良":!x.eligible?"対象外":x.feasible===false?"制約外":(x.solutions??0)>1?"解 "+x.solution+" / "+x.solutions:"収束"}</td>
   <td>{x.stats&&<div className="flex"><button onClick={()=>show(x.index,false)}>開く</button>
   {canCompare&&x.wafer?.ion_flux&&<button title="ウェハを比較" onClick={()=>show(x.index,true)}><ArrowLeftRight/></button>}</div>}</td>
   {reversible&&<><td>{x.stats?.iterations??"—"}</td><td>{x.stats?.energy_local_residual==null?"—":fmt(x.stats.energy_local_residual,3)}</td></>}
   {keys.map(key=>{
     const q=value(x,key)
     return <td key={key}>{q==null?"—":key.endsWith("cv")?pc(q):fmt(q,4)}</td>
   })}
  </tr>)}</tbody></table>}
  {!designs&&<p>{sensitivity?(scaled?"相対感度は区間両端の平均で規格化した変化率の比です。":"入力変数 1 単位あたりの差分です。CV は無次元です。")+" 解が飛ぶ区間では局所勾配として解釈できません。":"束の単位は m⁻² s⁻¹ です。解の番号は同一条件内で吸収電力が高い順です。動的安定性は判定していません。"}</p>}
 </div>
}
