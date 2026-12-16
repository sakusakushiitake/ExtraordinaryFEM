import {useState} from "react"
import {Download} from "lucide-react"
import {Chart,Trace} from "./Chart"
import {fmt,pc,save} from "./types"
import "./Swarm.css"
export type Swarm={kind:"swarm",ensemble:number,settings:Record<string,any>,series:Record<string,number[]>,stats:Record<string,number>,two_term:Record<string,number>,warnings:string[],measurement_s:number}
const warnings:Record<string,string>={
 swarm_ion_statistics:"電離の標本数が少ないか標準誤差が大きい状態です。電子数と観測時間を増やしてください。",
 swarm_energy_grid:"衝突エネルギーが上限の85%を超えました。",
 swarm_drift_statistics:"移動度の推定誤差が5%を超えました。",
 swarm_nonstationary:"計測前半と後半の平均エネルギーに2.5%を超える差があります。",
 swarm_genealogy:"同一の電子から生じた子孫の影響を減らすために、群あたりの電子数を増やしてください。"
}
export function SwarmResults({result:v}:{result:Swarm}){
 const [mode,M]=useState("pdf")
 const c=v.settings,r=v.series,s=v.stats
 const cutoff=Math.max(1,r.pdf.reduce((n,y,i)=>y>0?i+1:n,1))
 const histogram=mode!=="time"
 const x=histogram?r.energy_ev.slice(0,cutoff):r.time_s.map(t=>t*1e6)
 const lines:Trace[]=histogram?[{x,y:r.pdf.slice(0,cutoff).map(y=>mode==="log"&&!y?NaN:y),label:"MCC"}]:[{x,y:r.mean_ev,label:"平均エネルギー"}]
 if(histogram&&r.two_term_pdf)lines.push({x,y:r.two_term_pdf.slice(0,cutoff),label:"二項近似",color:"#cf7632"})
 const fields=[["mean_ev","平均エネルギー eV","energy_ev"],["mobility_N","Re μN  (V m s)⁻¹"],...(c.frequency?[["mobility_imag_N","Im μN  (V m s)⁻¹"]]:[["bulk_velocity","群の移動 m/s"],["flux_velocity","平均速度 m/s"]]),["ion_m3s","電離 m³/s"]]
 return <div className="swarmReport">
  <div className="swarmLeft">
   <div><select value={mode} onChange={e=>M(e.target.value)} aria-label="電子群の表示">
    <option value="pdf">エネルギー分布</option><option value="log">分布・対数表示</option>
    <option value="time">平均値の推移</option>
   </select>
   <span>{c.field_td} Td · {c.frequency?fmt(c.frequency/1e6,6)+" MHz":"DC"} · {fmt(c.pressure)} Pa</span>
   <button className="link" onClick={()=>save("swarm.json",new Blob([JSON.stringify(v,null,2)],{type:"application/json"}))}><Download size={13}/> JSON</button>
   </div>
   <Chart lines={lines} log={mode==="log"} unit={histogram?"確率密度 [eV⁻¹]":"平均エネルギー [eV]"} xunit={histogram?"eV":"μs"}/>
  </div>
  <div className="swarmNumbers">
   <div>{v.ensemble.toLocaleString()} 電子 · {c.batches} 群 · {fmt(v.measurement_s*1e6)} μs · N₂ {pc(c.gas.N2??0)}</div>
   {c.ar_replacements?.length>0&&<p>Ar · Phelps 近似　{c.ar_replacements.map((k:string)=>({elastic:"弾性",excitation:"励起",ionization:"電離"} as Record<string,string>)[k]).join("、")}</p>}
   <table><thead><tr><th>評価量</th><th>MCC</th><th>標準誤差</th><th>二項近似</th></tr></thead>
   <tbody>{fields.map(([k,label,ref])=><tr key={k}><td title={k}>{label}</td><td>{fmt(s[k],4)}</td><td>{fmt(s["se_"+k])}</td><td>{fmt(v.two_term[ref||k],4)}</td></tr>)}</tbody></table>
   <div>電離 {s.ions.toLocaleString()} 件　エネルギー残差 {fmt(s.energy_error)}</div>
   {v.warnings.map(k=><p key={k}>{warnings[k]||k}</p>)}
   <small>均一場での検査結果。壁面、空間勾配、クーロン衝突は含みません。</small>
  </div>
 </div>
}
