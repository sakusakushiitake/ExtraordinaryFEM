import {useState} from "react"
import {Chart} from "./Chart"
import {fmt,pc,save,type Result} from "./types"

type Props={result:Result,busy:boolean,submit:(path:string,body:unknown)=>void}
type Settings={frequency:number,duty:number,power_on:number,power_off:number,cycles:number,steps_per_cycle:number,
 rise_s:number,fall_s:number,verify_timestep:boolean,compare_cw:boolean,compare_0d:boolean,stop_when_periodic:boolean,
 edge_refinements:number,max_steps:number,reuse_preconditioner:boolean}
const signals:Record<string,[string,string]>={
 ArN_plus:["ArN⁺ 密度","m⁻³"],ArN2_plus:["ArN₂⁺ 密度","m⁻³"],Ar2_plus:["Ar₂⁺ 密度","m⁻³"],
 ne:["電子密度","m⁻³"],Te_mean:["平均電子温度","eV"],power_W:["電力設定","W"],absorbed:["吸収電力","W"],
 N:["N 原子密度","m⁻³"],Ar_meta:["Ar 準安定密度","m⁻³"],N2_A:["N₂(A) 密度","m⁻³"],
 vibration_energy:["振動エネルギー","eV"],Tg:["ガス温度","K"],ion_flux_mean:["平均イオン束","m⁻² s⁻¹"],
 N_flux_mean:["平均 N 束","m⁻² s⁻¹"],electron_storage_W:["電子の蓄積電力","W"]}
export function PulsePanel({result:r,busy,submit}:Props){
 const p=r.project.parameters,report=r.metadata.pulse,s=r.series
 const [options,setOptions]=useState<Settings>({
   frequency:100000,duty:.5,power_on:p.microwave_power||500,power_off:0,cycles:2,steps_per_cycle:8,
   rise_s:0,fall_s:0,verify_timestep:false,compare_cw:false,compare_0d:false,stop_when_periodic:false,edge_refinements:0,max_steps:2048,
   reuse_preconditioner:false,...(report?.requested_settings??report?.settings??{})})
 const [metric,select]=useState("ne")
 function param(key:keyof Settings,label:string,scale=1){
  return <label>{label}<input inputMode="decimal" type="number" min={0} step="any" value={Number(options[key])*scale}
    onChange={e=>setOptions({...options,[key]:Number(e.target.value)/scale})}/></label>
 }
 function flag(key:keyof Settings,label:string){
  return <label><input type="checkbox" checked={Boolean(options[key])} onChange={e=>setOptions({...options,[key]:e.target.checked})}/>{label}</label>
 }
 const compatible=p.sheath_domain==="fixed"&&p.gas_model==="reservoir"&&p.ion_transport==="drift_diffusion"
   &&p.rate_cache==="off"&&!p.wave_refinements&&!p.ion_samples&&!p.electron_samples&&!p.hybrid_iterations&&!p.electron_wave_refinements
 const {duty,frequency,steps_per_cycle,edge_refinements,rise_s,fall_s,power_on,power_off}=options
 const ramp=(rise_s+fall_s)*frequency
 const parts=[rise_s*frequency,duty-ramp,fall_s*frequency,1-duty]
 const nominal=parts.reduce((a,f)=>f>Number.EPSILON*4?a+Math.max(1,Math.ceil(f*steps_per_cycle-1e-12))+edge_refinements:a,0)
  *options.cycles*(options.verify_timestep?3:1)
 const mean=power_off+(duty-ramp/2)*(power_on-power_off)
 const cw=power_on===power_off||(duty===1&&ramp===0)
 const preview=cw?{x:[0,1e6/frequency],y:[power_on,power_on]}:{
   x:[0,rise_s,duty/frequency-fall_s,duty/frequency,1/frequency].map(t=>t*1e6),
   y:[power_off,power_on,power_on,power_off,power_off]}
 // Reactor samples exist only on the final cycle. Keep earlier points
 // blank in the cursor readout and in exports, including adaptive grids.
 const reactorIndex=new Map(s.reactor_time_s?.map((t,i)=>[t,i]))
 function reactorValue(key:string,t:number){
  const i=reactorIndex.get(t)
  return i===undefined?undefined:s[key][i]
 }
 const valid=duty>0&&duty<=1&&frequency>=.001&&frequency<=Math.min(1e8,p.microwave_frequency/20)&&
  power_on>0&&power_on<=1e8&&power_on>=power_off&&power_off>=0&&rise_s>=0&&fall_s>=0&&ramp<=duty+4*Number.EPSILON&&
  Number.isInteger(options.cycles)&&options.cycles>=1&&options.cycles<=256&&Number.isInteger(steps_per_cycle)&&steps_per_cycle>=4&&
  steps_per_cycle<=(options.verify_timestep?256:512)&&Number.isInteger(edge_refinements)&&edge_refinements>=0&&edge_refinements<=10&&
  Number.isInteger(options.max_steps)&&options.max_steps>=4&&options.max_steps<=16384
 function download(){
  const keys=Object.keys(s).filter(k=>k.startsWith("reactor_")||(k.startsWith("pulse_")&&!k.startsWith("pulse_avg_")))
  const rows=[keys.join(","),...s.pulse_time_s.map((t,i)=>keys.map(k=>k.startsWith("reactor_")?reactorValue(k,t):s[k][i]).join(","))]
  save("pulse-history.csv",new Blob([rows.join("\r\n")],{type:"text/csv"}))
 }
 return <div className="ledger pulsePanel">
  <div className="flex waveActions">
   {param("frequency","周波数 Hz")}{param("duty","デューティ %",100)}
   {param("power_on","ON 電力 W")}{param("power_off","OFF 電力 W")}{param("cycles","周期数")}{param("steps_per_cycle","分割数 / 周期")}
   {param("rise_s","立上り µs",1e6)}{param("fall_s","立下り µs",1e6)}
   {param("edge_refinements","切替直後の二分回数")}{param("max_steps","試行上限")}
   {flag("verify_timestep","時間刻みを検証")}{flag("compare_cw","連続波と比較")}{flag("stop_when_periodic","周期定常で停止")}
   {p.rate_model==="inlet"&&p.vibration_model==="off"&&p.coulomb==="off"&&(p.cluster_ions??"off")==="off"&&
     (p.n2_plus_closure??"off")==="off"&&!r.project.mechanism.tracers?.length&&
     flag("compare_0d","0D 反応系と比較")}
   {p.transport_model==="poisson"&&p.charge_solver==="mixed"&&p.charge_stage_reuse&&
     flag("reuse_preconditioner","前処理行列を再利用")}
   <button className="border" disabled={busy||!compatible||!valid||nominal>options.max_steps||!r.assessment?.numerical_converged||!r.assessment?.conservation_passed}
    onClick={()=>submit("results/"+r.id+"/pulse"+(r.case==null?"":"?case="+r.case),options)}>パルス計算</button>
   {!!report&&<button className="border" onClick={download}>時系列 CSV</button>}
  </div>
  <p>表示中の解から開始し、マイクロ波の{p.microwave_reference==="absorbed"?"吸収":p.microwave_reference==="net"?"正味":"入射"}電力を変調します。バイアスは元の設定を維持します。</p>
  {!compatible&&<p>固定シース、固定組成、ドリフト拡散、固定係数表、追加格子と軌道追跡なしの SWP 解を選んでください。</p>}
  {!valid?<p>電力、立上りと立下りの合計時間、分割数、試行上限を確認してください。1 周期に搬送波が 20 周期以上必要です。</p>:
   <details open={!report}><summary>設定波形　平均 {fmt(mean,5)} W　最大 {nominal.toLocaleString()} 区間（再試行を除く）</summary>
    <div className="layerPlot"><Chart xunit="µs" unit="W" lines={[{...preview,label:"電力設定"}]}/></div>
   </details>}
  {valid&&nominal>options.max_steps&&<p>必要な区間数が試行上限を超えています。周期数を減らすか試行上限を増やしてください。</p>}
  {!!report&&<>
   <div className="flex waveActions">
    <select aria-label="パルスの表示量" value={metric} onChange={e=>select(e.target.value)}>
     {Object.entries(signals).filter(([key])=>s["pulse_"+key]&&
       (!key.endsWith("_plus")||r.metadata.arn_ions?.evaluated.includes(key))).map(([key,[label]])=><option key={key} value={key}>{label}</option>)}
    </select>
    <span>最終周期の平均吸収 {fmt(r.stats.pulse_mean_absorbed_W,5)} W</span>
    <span>周期定常 {report.periodic?"合格":"未確認"}</span>
    <span>時間刻み {report.timestep_verified?"合格":report.time_grid_change?"未合格":"未確認"}</span>
   </div>
   <div className="layerPlot pulseHistory"><Chart xunit="µs" unit={signals[metric][1]} lines={[{
    x:s.pulse_time_s.map(t=>t*1e6),y:s["pulse_"+metric],label:signals[metric][0]},
    ...(s["reactor_"+metric]?[{x:s.pulse_time_s.map(t=>t*1e6),
      y:s.pulse_time_s.map(t=>reactorValue("reactor_"+metric,t)??NaN),label:"0D 最終周期",color:"#137962"}]:[])]}/></div>
   {report.reactor&&<p>{report.reactor.error?"0D 計算を完了できませんでした。"+report.reactor.error:
    "温度とイオン壁損失頻度を指定した閉じた 0D 反応系の平均電子密度 "+fmt(report.reactor.mean_ne_m3,5)+" m⁻³　元素・電荷収支 "+(report.reactor.balances_passed?"合格":"未合格")}</p>}
   <p>空間分布は最終時刻。周期末の電子密度 {fmt(report.residual_ne_m3,5)} m⁻³　
    最終周期の変化 {pc(r.stats.pulse_cycle_error)}　吸収エネルギー {fmt(r.stats.pulse_absorbed_J,5)} J</p>
   {report.peak_absorbed_W!=null&&<p>ピーク吸収 {fmt(report.peak_absorbed_W,5)} W　
    10% 回復 {report.restart_delay_s==null?"未検出":fmt(report.restart_delay_s*1e6)+" µs"}　
    消灯後の密度が 1/e に達する時間 {report.afterglow_efold_s==null?"未検出":fmt(report.afterglow_efold_s*1e6)+" µs"}</p>}
   {report.continuous&&<p>{report.continuous.usable?
    "同一平均電力の連続波での電子密度 "+fmt(report.continuous.values.ne,5)+" m⁻³":"同一平均電力での連続波は未収束です。"}</p>}
  </>}
 </div>
}
