import {useState} from "react"
import {Chart} from "./Chart"
import {fmt,pc,save,type Result} from "./types"

type Props={result:Result,busy:boolean,submit:(path:string,body:unknown)=>void}
type Settings={frequency:number,duty:number,power_on:number,power_off:number,cycles:number,steps_per_cycle:number,
 rise_s:number,fall_s:number,verify_timestep:boolean,compare_cw:boolean,compare_0d:boolean,stop_when_periodic:boolean,
 edge_refinements:number,max_steps:number,reuse_preconditioner:boolean}
// Synchronized RF bias modulation (Pulse.bias_*). These keys are sent only
// when the option is enabled so that the default request stays unchanged.
type Bias={bias_power_on:number,bias_power_off:number,bias_duty:number,bias_phase_deg:number,bias_rise_s:number,bias_fall_s:number}
const withoutBias=(o:Record<string,any>)=>Object.fromEntries(Object.entries(o).filter(([k])=>!k.startsWith("bias_")))
// Mirror Pulse.intervals(): breakpoints as fractions of one period, with
// bias edges merged into the microwave edges (tolerance 1e-12 period).
function countIntervals(o:{frequency:number,duty:number,rise_s:number,fall_s:number,steps_per_cycle:number,edge_refinements:number},bias?:Bias){
 const f=o.frequency,rise=Math.min(o.rise_s*f,o.duty)
 let plateau=o.duty-o.fall_s*f
 if(Math.abs(plateau-rise)<=4*Number.EPSILON*o.duty)plateau=rise
 const points=[0,rise,plateau,o.duty,1]
 if(bias){
  const offset=bias.bias_phase_deg/360
  for(const edge of [0,bias.bias_rise_s*f,bias.bias_duty-bias.bias_fall_s*f,bias.bias_duty]){
   const t=((offset+edge)%1+1)%1
   if(points.every(x=>Math.abs(t-x)>1e-12))points.push(t)
  }
  points.sort((a,b)=>a-b)
 }
 let n=0
 for(let i=1;i<points.length;i++){
  const span=points[i]-points[i-1]
  if(span>0)n+=Math.max(1,Math.ceil(span*o.steps_per_cycle-1e-12))+o.edge_refinements
 }
 return n
}
function biasSetpoint(b:Bias,f:number,tau:number){
 const on=b.bias_duty,rise=b.bias_rise_s*f,fall=b.bias_fall_s*f
 const t=((tau-b.bias_phase_deg/360)%1+1)%1
 if(t>=on)return b.bias_power_off
 if(t<rise)return b.bias_power_off+(b.bias_power_on-b.bias_power_off)*t/rise
 if(t>on-fall)return b.bias_power_off+(b.bias_power_on-b.bias_power_off)*(on-t)/fall
 return b.bias_power_on
}
const signals:Record<string,[string,string]>={
 ArN_plus:["ArN⁺ 密度","m⁻³"],ArN2_plus:["ArN₂⁺ 密度","m⁻³"],Ar2_plus:["Ar₂⁺ 密度","m⁻³"],
 ne:["電子密度","m⁻³"],Te_mean:["平均電子温度","eV"],power_W:["電力設定","W"],absorbed:["吸収電力","W"],
 N:["N 原子密度","m⁻³"],Ar_meta:["Ar 準安定密度","m⁻³"],N2_A:["N₂(A) 密度","m⁻³"],
 vibration_energy:["振動エネルギー","eV"],Tg:["ガス温度","K"],ion_flux_mean:["平均イオン束","m⁻² s⁻¹"],
 N_flux_mean:["平均 N 束","m⁻² s⁻¹"],electron_storage_W:["電子の蓄積電力","W"],
 bias_dc:["DC バイアス","V"],bias_power:["バイアス電力","W"],bias_setpoint_W:["バイアス設定電力","W"],
 sheath_drop_V:["シース電位差","V"],estimated_ion_energy_flux_W_m2:["推定イオンエネルギー束（解析シースモデル参考値）","W/m²"]}
export function PulsePanel({result:r,busy,submit}:Props){
 const p=r.project.parameters,report=r.metadata.pulse,s=r.series
 const prior:Record<string,any>=report?.requested_settings??report?.settings??{}
 const [options,setOptions]=useState<Settings>({
   frequency:100000,duty:.5,power_on:p.microwave_power||500,power_off:0,cycles:2,steps_per_cycle:8,
   rise_s:0,fall_s:0,verify_timestep:false,compare_cw:false,compare_0d:false,stop_when_periodic:false,edge_refinements:0,max_steps:2048,
   reuse_preconditioner:false,...withoutBias(prior)})
 const [biasEnabled,enableBias]=useState(report?.requested_settings?.bias_power_on!=null||report?.settings?.bias_power_on!=null)
 const [bias,setBias]=useState<Bias>({bias_power_on:prior.bias_power_on??(p.bias_power||50),bias_power_off:prior.bias_power_off??0,
   bias_duty:prior.bias_duty??prior.duty??.5,bias_phase_deg:prior.bias_phase_deg??0,bias_rise_s:prior.bias_rise_s??0,bias_fall_s:prior.bias_fall_s??0})
 // A solve continued from a modulated pulse may end in a phase where the
 // terminal model reports bias_mode "off"; the requested settings still
 // carry the RF bias, so keep the option available in that case.
 const biasCapable=p.bias_mode==="power"||report?.bias_mode==="power"||
  report?.requested_settings?.bias_power_on!=null||report?.settings?.bias_power_on!=null
 const biasActive=biasCapable&&biasEnabled
 const [metric,select]=useState("ne")
 function param(key:keyof Settings,label:string,scale=1){
  return <label>{label}<input inputMode="decimal" type="number" min={0} step="any" value={Number(options[key])*scale}
    onChange={e=>setOptions({...options,[key]:Number(e.target.value)/scale})}/></label>
 }
 function biasParam(key:keyof Bias,label:string,scale=1){
  return <label>{label}<input inputMode="decimal" type="number" min={0} step="any" value={bias[key]*scale}
    onChange={e=>setBias({...bias,[key]:Number(e.target.value)/scale})}/></label>
 }
 function flag(key:keyof Settings,label:string){
  return <label><input type="checkbox" checked={Boolean(options[key])} onChange={e=>setOptions({...options,[key]:e.target.checked})}/>{label}</label>
 }
 const compatible=p.sheath_domain==="fixed"&&p.gas_model==="reservoir"&&p.ion_transport==="drift_diffusion"
   &&p.rate_cache==="off"&&!p.wave_refinements&&!p.ion_samples&&!p.electron_samples&&!p.hybrid_iterations&&!p.electron_wave_refinements
 const {duty,frequency,steps_per_cycle,edge_refinements,rise_s,fall_s,power_on,power_off}=options
 const ramp=(rise_s+fall_s)*frequency
 const biasRamp=(bias.bias_rise_s+bias.bias_fall_s)*frequency
 // A time-varying bias envelope must span at least 20 RF bias carrier
 // periods per pulse period, like the microwave carrier check below.
 const biasNonConstant=bias.bias_power_off!==bias.bias_power_on&&!(bias.bias_duty===1&&bias.bias_rise_s===0&&bias.bias_fall_s===0)
 const biasCarrier=p.bias_frequency||13.56e6
 const biasTimescale=!biasActive||!biasNonConstant||frequency<=biasCarrier/20
 const biasValid=!biasActive||(Object.values(bias).every(Number.isFinite)&&bias.bias_power_on>=0&&bias.bias_power_on<=1e8&&
  bias.bias_power_off>=0&&bias.bias_power_off<=bias.bias_power_on&&bias.bias_duty>0&&bias.bias_duty<=1&&
  bias.bias_phase_deg>=0&&bias.bias_phase_deg<360&&bias.bias_rise_s>=0&&bias.bias_fall_s>=0&&
  biasRamp<=bias.bias_duty+4*Number.EPSILON&&biasTimescale)
 const nominal=countIntervals(options,biasActive&&biasValid?bias:undefined)*options.cycles*(options.verify_timestep?3:1)
 const mean=power_off+(duty-ramp/2)*(power_on-power_off)
 const cw=power_on===power_off||(duty===1&&ramp===0)
 const preview=cw?{x:[0,1e6/frequency],y:[power_on,power_on]}:{
   x:[0,rise_s,duty/frequency-fall_s,duty/frequency,1/frequency].map(t=>t*1e6),
   y:[power_off,power_on,power_on,power_off,power_off]}
 // Bias setpoint over one period, with both one-sided limits at each edge
 // so that instantaneous switching is drawn as a vertical step.
 const biasPreview=(()=>{
  if(!biasActive||!biasValid)return null
  const f=frequency,o=bias.bias_phase_deg/360
  const edges=[0,1,...[0,bias.bias_rise_s*f,bias.bias_duty-bias.bias_fall_s*f,bias.bias_duty].map(e=>((o+e)%1+1)%1)]
  const xs=[...new Set(edges)].sort((a,b)=>a-b),x:number[]=[],y:number[]=[],d=1e-9
  for(const t of xs){
   const left=t>0?biasSetpoint(bias,f,t-d):null,right=t<1?biasSetpoint(bias,f,t+d):null
   for(const v of left!=null&&right!=null&&Math.abs(left-right)<=1e-9*Math.max(1,Math.abs(left))?[right]:[left,right])
    if(v!=null){x.push(t*1e6/f);y.push(v)}
  }
  return {x,y,label:"バイアス設定電力",color:"#b3541e"}
 })()
 const body={...withoutBias(options),...(biasActive?bias:{})}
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
  Number.isInteger(options.max_steps)&&options.max_steps>=4&&options.max_steps<=16384&&biasValid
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
   {biasCapable&&<label><input type="checkbox" checked={biasEnabled} onChange={e=>enableBias(e.target.checked)}/>RF バイアス同期変調</label>}
   <button className="border" disabled={busy||!compatible||!valid||nominal>options.max_steps||!r.assessment?.numerical_converged||!r.assessment?.conservation_passed}
    onClick={()=>submit("results/"+r.id+"/pulse"+(r.case==null?"":"?case="+r.case),body)}>パルス計算</button>
   {!!report&&<button className="border" onClick={download}>時系列 CSV</button>}
  </div>
  {biasActive&&<div className="flex waveActions biasModulation">
   {biasParam("bias_power_on","バイアス ON 電力 W")}{biasParam("bias_power_off","バイアス OFF 電力 W")}
   {biasParam("bias_duty","バイアス デューティ %",100)}{biasParam("bias_phase_deg","バイアス位相 deg")}
   {biasParam("bias_rise_s","バイアス立上り µs",1e6)}{biasParam("bias_fall_s","バイアス立下り µs",1e6)}
  </div>}
  {biasActive&&!biasTimescale&&<p role="alert">バイアスを変調する場合、パルス周期に RF バイアスの 20 搬送波周期以上が必要です。パルス周波数を {fmt(biasCarrier/20,5)} Hz 以下にしてください。</p>}
  {biasActive&&biasTimescale&&!biasValid&&<p>バイアス電力は 0 ≤ OFF ≤ ON、デューティは 0〜100%、位相は 0 以上 360 未満、立上りと立下りの合計はバイアスの ON 区間以内にしてください。</p>}
  <p>表示中の解から開始し、マイクロ波の{p.microwave_reference==="absorbed"?"吸収":p.microwave_reference==="net"?"正味":"入射"}電力を変調します。{biasActive?"RF バイアス電力も同じ周期で変調します（位相はマイクロ波パルス周期の開始点基準）。":"バイアスは元の設定を維持します。"}</p>
  {!compatible&&<p>固定シース、固定組成、ドリフト拡散、固定係数表、追加格子と軌道追跡なしの SWP 解を選んでください。</p>}
  {!valid?<p>電力、立上りと立下りの合計時間、分割数、試行上限を確認してください。1 周期に搬送波が 20 周期以上必要です。</p>:
   <details open={!report}><summary>設定波形　平均 {fmt(mean,5)} W　最大 {nominal.toLocaleString()} 区間（再試行を除く）</summary>
    <div className="layerPlot"><Chart xunit="µs" unit="W" lines={[{...preview,label:"電力設定"},...(biasPreview?[biasPreview]:[])]}/></div>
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
   {(report.cycle_ion_dose_m2!=null||report.mean_bias_dc_V!=null||report.estimated_ion_energy_flux_W_m2!=null)&&<p>
    最終周期のイオン照射量 {fmt(report.cycle_ion_dose_m2,5)} m⁻²　平均 DC バイアス {fmt(report.mean_bias_dc_V,5)} V　
    推定イオンエネルギー束 {fmt(report.estimated_ion_energy_flux_W_m2,5)} W/m²（推定値 / 解析シースモデル参考値）</p>}
   {report.continuous&&<p>{report.continuous.usable?
    "同一平均電力の連続波での電子密度 "+fmt(report.continuous.values.ne,5)+" m⁻³":"同一平均電力での連続波は未収束です。"}</p>}
  </>}
 </div>
}
