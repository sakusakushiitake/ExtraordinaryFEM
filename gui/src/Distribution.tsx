import {useEffect,useState} from "react"
import {Download} from "lucide-react"
import {api,Result,save,fmt,errText} from "./types"
import {Chart,Trace} from "./Chart"

type Local={Tv_K?:number,cold_extension?:boolean,energy_ev:number[],eedf:number[],Te_eV:number,Tg_K:number,r_m:number,z_m:number,reduced_field_Td:number|null,rates_m3_s:Record<string,number>}
type Props={id:string,which?:number,res:Result}
export function Distribution({id,which,res}:Props){
 // Volume-averaged and electron-density-weighted EEDFs; either may be stored alone.
 const initial=res.series.eedf?"eedf":"eedf_density"
 // SiH₄/Ar (PECVD) results: a local EEDF needs the original collision manifest,
 // so only the stored averages are offered (the API refuses /eedf for them).
 const stored=!!res.project.parameters.gas&&"SiH4" in res.project.parameters.gas
 const [chosen,A]=useState(initial)
 const average=stored&&chosen==="point"?initial:chosen
 useEffect(()=>{if(stored&&chosen==="point")A(initial)},[stored,chosen,initial])
 const [at,B]=useState([0,res.project.geometry.gap*.7])
 const [data,D]=useState<Local>()
 const [error,E]=useState("")
 const [max,M]=useState(30)
 const d=res.series,local=average==="point"
 useEffect(()=>{
  if(!local)return
  let ok=true
  E("");D(undefined)
  const request=setTimeout(()=>api<Local>("results/"+id+"/eedf"+(which==null?"":"?case="+which),
     {r:at[0],z:at[1]}).then(value=>{if(ok)D(value)}).catch(e=>{if(ok)E(errText(e))}),120)
  return ()=>{ok=false;clearTimeout(request)}
 },[id,which,local,at])
 const both=average==="both"&&!!d.eedf&&!!d.eedf_density
 const x=local?data?.energy_ev:d.energy_ev
 const y=local?data?.eedf:both?d.eedf:d[average]
 const lines:Trace[]=[]
 function trace(x:number[],y:number[],label:string,color?:string){
  const end=x.findIndex(v=>v>max)
  lines.push({x:x.slice(0,end<0?undefined:end),y:y.slice(0,end<0?undefined:end),label,color})
 }
 if(both){trace(d.energy_ev,d.eedf,"体積平均");trace(d.energy_ev,d.eedf_density,"電子数加重","#0d9989")}
 else if(x&&y)trace(x,y,local?"局所再計算":average==="eedf"?"体積平均":"電子数加重")
 if(!local&&d.mc_eedf)trace(d.mc_energy_ev,d.mc_eedf,"電子 MCC","#e98a2c")
 function csv(){
  if(!x||!y)return
  const rows=x.map((u,i)=>(both?[u,d.eedf[i],d.eedf_density[i]]:[u,y[i]]).join(","))
  const head=both?"energy_eV,eedf_volume_per_eV,eedf_density_per_eV":"energy_eV,eedf_per_eV"
  save("eedf_"+(local?at.join("_"):average)+".csv",new Blob([head+"\n"+rows.join("\n")],{type:"text/csv"}))
 }
 return <div className="probePlot">
  <div className="probeControls">
   <select aria-label="EEDF の評価範囲" value={average} onChange={e=>A(e.target.value)}>
    {d.eedf&&<option value="eedf">体積平均</option>}
    {d.eedf_density&&<><option value="eedf_density">電子数加重</option>{d.eedf&&<option value="both">体積平均と電子数加重</option>}{!stored&&<option value="point">局所再計算</option>}</>}
   </select>
   {local&&<>{at.map((v,i)=><label key={i}>{i?"z":"r"}<input aria-label={"EEDF "+(i?"z":"r")} type="number" min={i?undefined:0} step=".1" value={+(v*1e3).toPrecision(8)}
     onChange={e=>B(at.map((w,j)=>i===j?Number(e.target.value)*.001:w))}/></label>)}<span>mm</span>
     {data&&<span title={"Tg "+fmt(data.Tg_K)+" K"}>Tₑ {fmt(data.Te_eV,4)} eV {data.Tv_K?" · Tᵥ "+fmt(data.Tv_K,4)+" K":""}{data.cold_extension?" · 外挿":""}</span>}</>}
   <div className="spacer"/>
   <select aria-label="エネルギー上限" value={max} onChange={e=>M(Number(e.target.value))}>
    {[15,30,60,120].map(v=><option key={v} value={v}>{v} eV</option>)}
   </select>
   <button title="EEDF を保存" disabled={!y} onClick={csv}><Download/>CSV</button>
  </div>
  {lines.length?<Chart lines={lines} unit="確率密度 [eV⁻¹]" xunit="eV" log/>:
    <div className="empty">{error||"指定点の電子エネルギー分布を計算中…"}</div>}
 </div>
}
