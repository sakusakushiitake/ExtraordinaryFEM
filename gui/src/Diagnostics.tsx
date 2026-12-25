import {useState} from "react"
import {CheckCircle2,ChevronRight,Clock3,Info,RotateCw,TriangleAlert} from "lucide-react"
import {RotationDiagnostics} from "./Rotation"
import {fmt,finalStates,waferKeys,type Job,type Summary} from "./types"
import {PecvdPanel} from "./diagnostics/PecvdPanel"
import {PlasmaDiagnostics} from "./diagnostics/ElectronegativePanel"
import {SolverSections,PowerSummary,WaferUniformity,SpeciesAverages,PhysicalMetrics} from "./diagnostics/DischargeMetrics"
export {LowerPanel} from "./diagnostics/LowerPanel"
export {EffectiveParameters} from "./diagnostics/EffectiveParameters"
// Right panel: status, then each diagnostics section (./diagnostics/) in display order.
type DetailsProps={compareRotation?:()=>void,showField?:(k:string)=>void,r:Omit<Summary,"mesh">|null,job:Job|null,flux:string,setFlux:(x:string)=>void,open:(x:string)=>void}
export function Diagnostics({r,job,flux,setFlux,open,showField,compareRotation}:DetailsProps){
 const [all,setAll]=useState(false)
 const s=r?.stats,q=r?.convergence,warn=r?.warnings||[]
 const wafers=waferKeys(r)
 const running=job&&!finalStates.includes(job.state)
 const text=running?"計算中":!r?"未計算":q?.extinct?"消炎":q?.converged?"収束":"未収束"

 return <aside className="rightPanel">
  <section className="rightSection">
   <div className="row"><h3>解析結果</h3><span className={"tag "+(running?"blue":q?.converged?"green":"amber")}>{running?<RotateCw className="spin"/>:q?.converged?<CheckCircle2/>:<Info/>}{text}</span></div>
   {running&&<div className="running"><progress max={100}/><span>{job.progress?.iteration||0} 反復 · {job.elapsed.toFixed(1)} s</span></div>}
   {s&&q&&<><div className="infoRow"><span><Clock3/> {fmt(r.metadata.total_seconds)} s</span><span>{q.iterations} 反復</span><span>残差 {fmt(q.residual,2)}</span></div>
   {warn.length>0&&<button className="alert" onClick={()=>open("warnings")}><TriangleAlert/><span>適用範囲・注意事項 {warn.length} 件</span><ChevronRight/></button>}
   </>}
  </section>
  <SolverSections s={s} r={r}/>
   {r&&<RotationDiagnostics r={r} show={showField} compare={compareRotation}/>}
  <PowerSummary s={s}/>
  {r&&wafers.length>0&&<WaferUniformity r={r} flux={flux} setFlux={setFlux} all={all} setAll={setAll}/>}
  {r&&(r.metadata?.wafer_deposition||r.metadata?.ledger?.Si)&&<PecvdPanel r={r}/>}
  {s&&r&&<PlasmaDiagnostics s={s} meta={r.metadata||{}}/>}
  <SpeciesAverages s={s} r={r}/>
  <PhysicalMetrics s={s} open={open}/>
  {!s&&<div className="empty">計算後に結果を表示します</div>}
 </aside>
}
