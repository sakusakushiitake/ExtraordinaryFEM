import {useState} from "react"
import {Maximize2,Minimize2,Settings2} from "lucide-react"
import {fmt,pc,save,type Job,type Config,type Result} from "./types"

type Load={absorption:number,worst_absorption:number,coupling:number,radial_fraction:number}
type Parameters=Record<string,any>
type Choice={cost:number,dimensions_mm:number[],parameters:Parameters,nodes:number,loads:Load[],coarse_loads:Load[]}
export type Launchers={kind:"launchers",id:string,source:string,case:number|null,study:Parameters,
  candidates:Choice[],generations:number,elapsed_s:number,unique_evaluations:number,invalid:number,additional?:{id:string,case:number|null}[]}
export type LauncherUI={launchers:Launchers|null,applyLauncher:(c:Config)=>void}
type Props=LauncherUI&{id:string,which?:number,result:Result,jobs:Job[],busy:boolean,submit:(path:string,body:unknown)=>void}
const labels:Record<string,string>={divider_mm:"隔壁位置",width_mm:"開口幅",lower_height_mm:"下層高さ",
 upper_height_mm:"上層高さ",standoff_mm:"窓間隔",center_mm:"芯線半径",conductor_mm:"中間導体厚"}
const initial={slots_mm:[[36,103],[145,216]],divider_mm:[102,166],width_mm:[8,31],lower_height_mm:[3,16],
 upper_height_mm:[5,28],standoff_mm:[0,0],center_mm:[7,18],conductor_mm:[2,7],step_mm:.25,impedance:50}
const preset={screening:"window",generations:12,population:6,finalists:8,coarse_mm:4,fine_mm:2.5,
   seed:390,robustness:.55,crosstalk:.3,target_radius_mm:110,target_inner_absorption:null,window_mm:null}

export function LauncherPanel({launchers:report,applyLauncher,id,which,result,jobs,busy,submit}:Props){
 const [cfg,S]=useState<Parameters>(()=>{
  const c:Parameters={...preset,...report?.study}
  delete c.model;delete c.space;delete c.start_mm
  if(result.project.parameters.port_model!=="modal")c.screening="full"
  return c
 })
 const [space,D]=useState<Parameters>({...initial,...report?.study.space})
 const [additional,A]=useState(report?.additional||[])
 const [edit,X]=useState(!report),[open,O]=useState(false)
 const [look,L]=useState(0)
 const set=(k:string,v:unknown)=>S({...cfg,[k]:v,...(k==="screening"&&v==="full"?{window_mm:null}:{})})
 const dim=(k:string,v:unknown)=>D({...space,[k]:v})
 const slots:number[][]=space.slots_mm
 const candidates=report?.candidates
 const entry=candidates?.[look]
 const other=jobs.filter(j=>j.id!==id&&j.kind==="solve"&&j.state==="completed")
 function ranges(k:string,name:string,index?:number){
  const a:number[]=index==null?space[k]:slots[index]
  function field(i:number){
   return <input type="number" aria-label={name+(i?" 上限":" 下限")} value={a[i]} step={space.step_mm} min="0" onChange={e=>{
    const b=a.map((v,p)=>p===i?+e.target.value:v)
    dim(k,index==null?b:slots.map((u,j)=>j===index?b:u))
   }}/>
  }
  return <label key={name}>{name}<span>{field(0)} – {field(1)}</span></label>
 }
 function control(k:string,label:string,isDim=false,optional=false){
  return <label>{label}<input type="number" aria-label={label} min="0" step="any" value={(isDim?space:cfg)[k]??""}
   placeholder={optional?"指定なし":""} onChange={e=>(isDim?dim:set)(k,e.target.value===""&&optional?null:+e.target.value)}/></label>
 }
 const ready=result.convergence.converged&&!result.convergence.extinct
 const details=report?.study.space
 const info=entry?entry.loads.map((v,i)=><tr key={i}>
  <td>{i?"追加 "+i:"基準"}</td><td>{pc(v.absorption)}</td>
  <td>{pc(v.worst_absorption)}</td><td>{pc(v.coupling)}</td>
  <td>{pc(v.radial_fraction)}</td><td>{pc(entry.coarse_loads[i].absorption)}</td>
 </tr>):null
 function use(candidate:Choice){
  const c=result.project
  applyLauncher({...c,geometry:{...c.geometry,...candidate.parameters}})
  O(false)
 }
 function start(){
  O(false)
  submit("results/"+id+"/launchers"+(which==null?"":"?case="+which),{...cfg,space,additional})
 }
 return <div className={"specPane edgePanel launcherPane"+(open?" edgeFull":"")}>
  <div className="feedControls">
   {report&&<button className="border" onClick={()=>X(!edit)}><Settings2 size={12}/>{edit?"候補一覧":"条件"}</button>}
   {edit?<><b>二重同軸 · 固定負荷</b>
    <select aria-label="給電部の計算法" value={cfg.screening} onChange={e=>set("screening",e.target.value)}>
     {result.project.parameters.port_model==="modal"&&<option value="window">窓応答を再利用</option>}
     <option value="full">全体を再計算</option>
    </select>
    <button className="border" disabled={busy||!ready} onClick={start}>給電部を探索</button>
    {!ready&&<span>収束した放電が必要です</span>}
   </>:report&&entry&&<>
    <select aria-label="給電部の候補" value={look} onChange={e=>L(+e.target.value)}>{candidates?.map((c,i)=>
     <option key={i} value={i}>{i+1} 位 · 目的関数 {fmt(c.cost,4)}</option>)}</select>
    <button className="border" disabled={busy} onClick={()=>use(entry)}>候補を入力に反映</button>
    <button className="link" onClick={()=>save("launchers.json",new Blob([JSON.stringify(report,null,2)],{type:"application/json"}))}>JSON</button>
    <span>{report.unique_evaluations} 評価 · {fmt(report.elapsed_s,4)} s</span>
   </>}
   <div className="spacer"/>
   <button className="link" aria-label={open?"元のサイズ":"給電部パネルを拡大"} onClick={()=>O(!open)}>{open?<Minimize2 size={16}/>:<Maximize2 size={16}/>}</button>
  </div>
  {edit?<div className="edgeForm">
   <div>
    {control("generations","探索世代数")}{control("population","集団倍率")}{control("finalists","再計算件数")}
    {control("coarse_mm","探索格子 mm")}{control("fine_mm","最終格子 mm")}
    {cfg.screening==="window"&&control("window_mm","窓側格子 mm",false,true)}
    {control("seed","探索シード")}{control("impedance","特性抵抗 Ω",true)}{control("step_mm","製作刻み mm",true)}
    {control("robustness","最悪負荷の重み")}{control("crosstalk","結合の重み")}
    {control("target_radius_mm","集計半径 mm")}{control("target_inner_absorption","内側吸収目標 0–1",false,true)}
    <label>環状スロット数<span>
     <button className="border" aria-label="スロットを減らす" disabled={slots.length===2} onClick={()=>dim("slots_mm",slots.filter((_,i)=>i!==slots.length-2))}>−</button>
     　{slots.length}　
     <button className="border" aria-label="スロットを増やす" disabled={slots.length>=12} onClick={()=>{
      const k=slots.length-1
      const d=slots[k-1].map((x,j)=>(x+slots[k][j])/2)
      dim("slots_mm",[...slots.slice(0,k),d,slots[k]])
     }}>＋</button>
    </span></label>
    {slots.map((_,i)=>ranges("slots_mm","半径 "+(i+1)+" mm",i))}
    {Object.keys(labels).map(k=>ranges(k,labels[k]+" mm"))}
    <label>追加する基準解<select value="" aria-label="追加する基準解" onChange={ev=>ev.target.value&&A([...additional,{id:ev.target.value,case:null}])}>
     <option value="">＋ 負荷を選択</option>
     {other.filter(j=>!additional.some(a=>a.id===j.id)).map(j=><option key={j.id} value={j.id}>{j.id.slice(0,6)} · {new Date(j.created*1000).toLocaleTimeString("ja-JP")}</option>)}
    </select></label>
    {additional.map((v,i)=><button className="border" key={i} onClick={()=>A(additional.filter((_,j)=>i!==j))}>負荷 {v.id.slice(0,6)} を外す ×</button>)}
   </div>
   <p>同一周波数・同一ガス領域の収束済み SWP 解を使用します。独立給電、等分配、整合器なしで比較し、候補の順位は全領域の最終格子で決定します。</p>
  </div>:entry&&report&&<div className="tableWrap">
   <table><thead><tr><th>負荷</th><th>吸収</th><th>低い側の吸収</th><th>結合 |S₂₁|²</th><th>r ≤ {report.study.target_radius_mm} mm</th><th>探索格子の吸収</th></tr></thead><tbody>{info}</tbody></table>
   <p>スロット半径 {entry.dimensions_mm.slice(0,-7).join(" / ")} mm　幅 {entry.dimensions_mm.slice(-6)[0]} mm　{details.impedance} Ω</p>
   <div className="launchDims">{Object.entries(labels).map(([k,label],i)=><span key={k}>{label}　<b>{entry.dimensions_mm.slice(-7)[i]}</b> mm</span>)}</div>
  </div>}
  <small>プラズマを固定した探索です。採用前に基準解へ候補形状を反映し、放電の連成解析を実行してください。</small>
 </div>
}
