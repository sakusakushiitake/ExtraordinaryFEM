// Sheath-domain iteration and mesh-refinement tables of the lower panel.
import {fmt,pc,waferLabel} from "../types"
import type {Result} from "../types"
type MeshLevel={level:number,nodes:number,seconds:number,values?:Record<string,number|number[]>,changes?:Record<string,number>,convergence:{converged:boolean}}
type Front={iteration:number,height:number,predicted:number,residual:number,nodes:number,ion_flux:number,N_flux:number,dc_bias:number}
export function SheathTable({r}:{r:Result}){
 const m=r.metadata.sheath_domain as {history:Front[],target:string,tolerance:number}
 return <div className="tableWrap refinement"><table><thead><tr>
  <th>反復</th><th>領域端 mm</th><th>{m.target==="mean"?"平均厚さ":"最大厚さ"} mm</th><th>相対差</th><th>節点</th><th>DC V</th><th>イオン束</th><th>N 束</th>
 </tr></thead><tbody>{m.history.map(a=><tr key={a.iteration}><td>{a.iteration}</td>
 <td>{fmt(a.height*1e3,4)}</td><td>{fmt(a.predicted*1e3,4)}</td><td>{fmt(a.residual*100,3)}%</td><td>{a.nodes}</td><td>{fmt(a.dc_bias,4)}</td>
 <td>{fmt(a.ion_flux,4)}</td><td>{fmt(a.N_flux,4)}</td></tr>)}</tbody></table></div>
}
export function RefinementTable({r,open}:{r:Result,open:(level:number)=>void}){
 const {history,tolerance,metrics,stop}=r.metadata.refinement as {history:MeshLevel[],tolerance:number,metrics:string[],stop:string}
 const reasons:Record<string,string>={tolerance:"格子収束",level_limit:"最大段数に到達",minimum_spacing:"細分化の下限",node_limit:"節点上限",solver_failure:"計算未収束",identical_mesh:"格子に変化なし",space_time_limit:"時空間点数の上限"}
 const titles:Record<string,string>={"stats.ne_avg":"平均電子密度","stats.absorbed":"吸収電力","stats.dc_bias":"DC 自己バイアス","stats.electric_energy":"静電エネルギー","stats.current":"電流","stats.bias_voltage_fundamental":"RF 基本波電圧","stats.resonance_hz":"共振周波数","stats.surface_density":"表面波密度","stats.reflected":"反射電力","stats.transmitted":"透過電力"}
 function name(key:string){
  const [type,field,stat]=key.split(".")
  if(type.startsWith("wafer")||type.startsWith("profile"))return (type.endsWith("_full")?"全面 · ":"")+waferLabel(field)+(type.startsWith("profile")?" 分布 L²":stat==="cv"?" 変動係数":" 平均束")
  return titles[key]??key
 }
 return <div className="tableWrap refinement">
  <table>
   <thead><tr><th>{reasons[stop]||stop} · 上限 {pc(tolerance)}</th>
    {history.map(x=><th key={x.level}><button onClick={()=>open(x.level)}>第 {x.level+1} 段 · {x.nodes.toLocaleString()} 点</button></th>)}
   </tr></thead>
   <tbody><tr><td>各段の時間</td>{history.map(x=><td key={x.level}>{fmt(x.seconds)} s{x.convergence.converged?"":" · 未収束"}</td>)}</tr>
   {metrics.map(key=><tr key={key}><td title={key}>{name(key)}</td>
    {history.map(x=>{
     const change=x.changes?.[key],value=x.values?.[key]
     const label=Array.isArray(value)?value.map(v=>fmt(v,5)).join(", "):fmt(value,5)
     return <td title={key.startsWith("profile")?"分布の相対変化":label} key={x.level} className={change==null?"":change>tolerance?"unmet":"met"}>
       {change==null?key.startsWith("profile")?"基準":label:pc(change)}</td>
    })}</tr>)}</tbody>
  </table>
 </div>
}
