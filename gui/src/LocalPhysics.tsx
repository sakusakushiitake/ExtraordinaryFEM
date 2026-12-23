import {useState} from "react"
import {fmt,pc,save,type Result} from "./types"
import {IonBalances,ionRateLabels,rateUnit,validRate} from "./ArNIons"
import {Chart} from "./Chart"

type Harmonic={order:number,field_peak_v_m:number,density_peak_fraction:number,drag_w_m2?:number}
type Solution={converged:boolean,reason?:string,absorbed_w_m2?:number,input_w_m2?:number,bath_w_m2?:number,power_error?:number,
 warnings:string[],harmonics?:Harmonic[],profile?:{x_m:number[],field_1_peak_v_m:number[]}}
type LayerReport={numerically_verified:boolean,solutions:Record<string,Solution>,location:{segment:number,r:number,z:number},
 checks:Record<string,boolean>,kinetic?:Solution,configuration:{field_scale:number,harmonics:number,time_reference:boolean,kinetic_reference:boolean}}
type ArNReport={volume_mean_m3:Record<string,number|null>,wafer_rate_s:Record<string,number|null>,
 wafer_ion_ratio:Record<string,number|null>,feedback_required:boolean,transport_verified:boolean,
 electron_dr_ratio:number,critical_arn2_association_m6_s:number|null,rates:Record<string,number|null>,
 charge_inventory_ratio:number,neutral_wafer_ratio:number|null,N2_plus_B_inventory_ratio:number|null}
type AxisReport={linear:AxisSolution,nonlinear:AxisSolution,relative_absorption?:number,
 configuration:{field_scale:number,harmonics:number,solver?:"electrostatic"|"maxwell"}}
type AxisSolution={converged:boolean,reason?:string,absorbed_W?:number,power_error?:number,
 incident_W?:number,harmonic_outgoing_W?:number,passive_loss_W?:number,outgoing_W?:number,em_balance_error?:number,
 unresolved_drag_fraction?:number,
 spectrum?:{order:number,induced_field_peak_v_m:number,density_peak_fraction:number,drag_W?:number,outgoing_W?:number,coarse_fraction?:number}[],
 peak_dc_fraction?:number,discarded_harmonics?:number,warnings:string[]}
type TailReport={node:number,v4:number[],conditional:number[],v4_diss_m3_s:number,conditional_diss_m3_s:number}
export type LocalStudy={source:string,case:number|null}&(
 {kind:"nonlinear_layer",report:LayerReport}|{kind:"arn_screen",report:ArNReport}|
 {kind:"vibration_tail",report:TailReport}|{kind:"axis_harmonics",report:AxisReport})
type Props={result:Result,study:LocalStudy|null,busy:boolean,submit:(path:string,body:unknown)=>void}
const names:Record<string,string>={ArN:"ArN",ArN_star:"ArN*",ArN_plus:"ArN⁺",ArN2_plus:"ArN₂⁺",
 Ar2_plus:"Ar₂⁺",Ar2_star:"Ar₂*",N2_plus_B:"N₂⁺(B)"}
const rateLabels:Record<string,string>={
 arn_assoc_m6_s:"ArN 会合",arn_exc_assoc_m6_s:"ArN* 会合",arn_radiation_s:"ArN* 放射",
 arn_quench_m3_s:"ArN* 消光",arn_break_m3_s:"ArN 解離",arn_ionize_m3_s:"ArN 電離",
 ...ionRateLabels,ar2_assoc_scale:"Ar₂⁺ 会合の倍率",
 n2_b_exc_m3_s:"N₂⁺(B) 励起",n2_b_quench_m3_s:"N₂⁺(B) 消光",ar2_exc_quench_m3_s:"Ar₂* 消光",
 momentum_m2:"運動量移行断面積",neutral_sticking:"中性種の付着確率"}
const models:Record<string,string>={linear:"微小信号",balance:"調和バランス",time:"時間積分",higher:"高次数",fine:"細分格子",kinetic:"運動論"}
const messages:Record<string,string>={harmonic_truncation:"高調波打切り誤差",strong_compression:"強圧縮",line_search:"Newton 補正で残差を低減できません",
 density_limit:"密度の正値限界",iteration_limit:"反復上限",large_modulation:"大振幅",charge_balance:"電荷収支",
 velocity_boundary:"速度上限",kinetic_energy_balance:"エネルギー収支",cycle_limit:"周期未収束",
 continuation_incomplete:"目標振幅未到達",sheet_compression:"電子層の圧縮限界",power_balance:"電力収支"}
function LayerTable({report:r}:{report:LayerReport}){
 const s=r.solutions.balance
 const curves=Object.entries(r.solutions).filter(([key,v])=>["linear","time","balance"].includes(key)&&v.profile)
  .map(([key,v],i)=>({label:models[key],x:v.profile!.x_m.map(z=>z*1000),y:v.profile!.field_1_peak_v_m,color:["#62778d","#2463d0","#148361"][i]}))
 const solutionRows:Record<string,Solution>=r.kinetic?{...r.solutions,kinetic:r.kinetic}:r.solutions
 return <>
  <p>区間 {r.location.segment}　r = {fmt(r.location.r*1000)} mm　z = {fmt(r.location.z*1000)} mm　
   電場倍率 {r.configuration.field_scale}　{r.numerically_verified?"流体モデルの数値検査に合格":"流体モデルの判定保留"}</p>
  <table><thead><tr><th>方法</th><th>入力 W/m²</th><th>吸収 W/m²</th><th>収支差</th><th>状態</th></tr></thead>
   <tbody>{Object.entries(solutionRows).map(([k,v])=><tr key={k}>
    <td>{models[k]}</td><td>{fmt(v.input_w_m2)}</td><td>{fmt(v.absorbed_w_m2??v.bath_w_m2)}</td>
    <td>{v.power_error==null?"—":pc(v.power_error)}</td>
    <td>{!v.converged?(messages[v.reason||""]||v.reason||"未収束"):
      v.warnings.map(w=>messages[w]||w).join("、")||"収束"}</td>
   </tr>)}</tbody></table>
  {r.kinetic&&<p>運動論の吸収欄は熱浴への正味エネルギー移行です。</p>}
  {s.harmonics&&<table><thead><tr><th>次数</th><th>誘起電場 V/m</th><th>密度変動</th><th>衝突損失 W/m²</th></tr></thead>
   <tbody>{s.harmonics.map(h=><tr key={h.order}><td>{h.order===0?"直流":h.order+"次"}</td>
    <td>{fmt(h.field_peak_v_m)}</td><td>{pc(h.density_peak_fraction)}</td><td>{fmt(h.drag_w_m2)}</td></tr>)}</tbody></table>}
  {!!curves.length&&<div className="layerPlot"><Chart lines={curves} xunit="mm" unit="V/m"/></div>}
 </>
}
function Tracers({report:r}:{report:ArNReport}){
 const value=(n:number|null)=>n==null?"未評価":fmt(n)
 return <>
  <p>輸送残差 {r.transport_verified?"合格":"未合格"}　既存電子損失に対する追加再結合 {pc(r.electron_dr_ratio)}　
   {r.feedback_required?"5% 以上の寄与候補あり。母体へのフィードバックを要検証。":"指定した反応内では5%未満。"}</p>
  <p>ArN₂⁺ 会合係数の設定 {value(r.rates.arn2_assoc_m6_s)}　ウェハイオン束の5%に達する係数 {value(r.critical_arn2_association_m6_s)} m⁶/s</p>
  <p>既存の電子数に対する追加正電荷 {pc(r.charge_inventory_ratio)}
   {r.neutral_wafer_ratio!=null&&"　既存の N 束に対する中性 ArN 系の到達数 "+pc(r.neutral_wafer_ratio)}
   {r.N2_plus_B_inventory_ratio!=null&&"　N₂⁺ に対する B 状態の割合 "+pc(r.N2_plus_B_inventory_ratio)}</p>
  <table><thead><tr><th>候補種</th><th>体積平均 m⁻³</th><th>ウェハ到達数 s⁻¹</th><th>既存イオン束比</th></tr></thead>
   <tbody>{Object.entries(r.volume_mean_m3).map(([k,v])=><tr key={k}>
    <td>{names[k]||k}</td><td>{value(v)}</td><td>{value(r.wafer_rate_s[k])}</td>
    <td>{r.wafer_ion_ratio[k]==null?"—":pc(r.wafer_ion_ratio[k]!)}</td></tr>)}</tbody></table>
 </>
}
function TailTable({report:r}:{report:TailReport}){
 const x=r.v4.map((_,i)=>i)
 return <>
  <p>節点 {r.node} の解離率　V4 {fmt(r.v4_diss_m3_s)} → 高準位再計算 {fmt(r.conditional_diss_m3_s)} m⁻³ s⁻¹</p>
  <div className="layerPlot"><Chart lines={[{label:"V4",x,y:r.v4},{label:"高準位再計算",x,y:r.conditional,color:"#117d78"}]} xunit="v" unit="占有率" log/></div>
 </>
}
function AxisTable({report:r}:{report:AxisReport}){
 const n=r.nonlinear
  const ports=r.configuration.solver==="maxwell"
 return <>
  <p>線形 {fmt(r.linear.absorbed_W,5)} W　{n.converged?"非線形 "+fmt(n.absorbed_W,5)+" W":messages[n.reason||""]||"未収束"}
    {n.converged&&"　収支差 "+pc(n.power_error!)+"　高調波残差 "+pc(n.discarded_harmonics!)+"　最大直流変調 "+pc(n.peak_dc_fraction!)}</p>
  <p>{n.warnings.map(x=>messages[x]||x).join("、")}</p>
   {ports&&n.converged&&<p>入射 {fmt(n.incident_W,5)} W　両ポートの流出 {fmt(n.outgoing_W,5)} W　
    うち高調波 {fmt(n.harmonic_outgoing_W,5)} W　誘電体・導体損失 {fmt(n.passive_loss_W,5)} W　
    電磁場収支差 {pc(n.em_balance_error!)}</p>}
   {n.spectrum&&<><table><thead><tr><th>次数</th><th>{ports?"電場":"誘起電場"} V/m</th><th>密度変動</th><th>衝突損失への寄与 W</th>{ports&&<th>ポート流出 W</th>}</tr></thead>
    <tbody>{n.spectrum.map(h=><tr key={h.order}><td>{h.order||"直流"}</td>
     <td>{fmt(h.induced_field_peak_v_m)}</td><td>{pc(h.density_peak_fraction)}</td><td>{fmt(h.drag_W,5)}</td>
     {ports&&<td>{fmt(h.outgoing_W,5)}</td>}</tr>)}</tbody></table>
    <p>衝突損失は各次数の粒子束と速度から求めた符号付きの値です。{ports?"ポート流出は各給電口の全伝搬モードの合計です。":"放射電力は含みません。"}</p>
    {ports&&n.unresolved_drag_fraction!=null&&<p>縦波を 1 波長あたり 10 分割できない領域の割合は {pc(n.unresolved_drag_fraction)} です。
      各次数の衝突損失の絶対値で重み付けしています。{n.unresolved_drag_fraction>.01&&" 格子の合格基準を超えています。"}</p>}</>}
 </>
}
export function LocalPhysics({result:r,study,busy,submit}:Props){
 const p=r.project.parameters
 const hasWave=!!r.series.resonance_r&&["swp","microwave"].includes(r.mode)
 // Pure Ar with Ar2+ shows the coupled balance only: arn.screen rejects it.
 const isDimer=p.cluster_ions==="ar2"||r.metadata.arn_ions?.model==="argon-dimer-v1"
 const hasGas=["icp","swp","ccp"].includes(r.mode)&&(!!r.series.N_flux||isDimer)&&!("He" in p.gas)
 const [kind,setKind]=useState(study?.kind||(p.arn_ions||isDimer?"arn_screen":hasWave?"nonlinear_layer":"arn_screen"))
 const setup=study?.kind==="nonlinear_layer"?study.report.configuration:null
 const axisSetup=study?.kind==="axis_harmonics"?study.report.configuration:null
  const [ports,setPorts]=useState(axisSetup?.solver==="maxwell")
  const modal=p.port_model==="modal"&&p.matching==="off"&&(!p.wave_pressure||p.tm_basis!=="tem")
 const [scale,setScale]=useState(setup?.field_scale??axisSetup?.field_scale??1)
 const [order,setOrder]=useState(setup?.harmonics??axisSetup?.harmonics??3)
 const [time,setTime]=useState(setup?.time_reference??true),[kinetic,setKinetic]=useState(setup?.kinetic_reference??false)
 const [rate,setRate]=useState(study?.kind==="arn_screen"?String(study.report.rates.arn2_assoc_m6_s??""):"")
 const [rates,changeRates]=useState<Record<string,string>>(()=>Object.fromEntries(
  Object.keys(rateLabels).map(k=>[k,study?.kind==="arn_screen"?String(study.report.rates[k]??""):""])))
 const entered=Object.entries(rates).filter(([,v])=>v.trim())
 const invalid=entered.some(([k,x])=>!validRate(k,x))
 const coherent=p.coherent||p.inner_power_fraction===0||p.inner_power_fraction===1
 const layer=kind==="nonlinear_layer",axis=kind==="axis_harmonics",drive=layer||axis,tail=kind==="vibration_tail"
 const feedback=kind==="arn_screen"&&(!!r.metadata.arn_ions||isDimer)
 const resultOK=r.assessment?.numerical_converged&&r.assessment?.conservation_passed&&!r.convergence.extinct
  const enabled=resultOK&&(!drive||coherent&&!r.series.wave_marks)&&(!axis||!p.pressure_poles&&(!ports||modal))&&
  (kind!=="arn_screen"||!invalid)
 function start(){
   const options=layer?{field_scale:scale,harmonics:order,phases:order>13?128:64,time_reference:time,kinetic_reference:kinetic,max_cycles:400}:
     axis?{field_scale:scale,harmonics:Math.min(order,7),solver:ports?"maxwell":"electrostatic"}:
     tail?{}:{...Object.fromEntries(entered.map(([k,v])=>[k,Number(v)])),...(rate?{arn2_assoc_m6_s:Number(rate)}:{})}
   submit("results/"+r.id+"/"+kind.replace("_","-")+(r.case==null?"":"?case="+r.case),options)
 }
 return <div className="ledger localResults">
  <div className="flex waveActions">
   <select aria-label="局所診断の対象" value={kind} onChange={e=>setKind(e.target.value as typeof kind)}>
    {hasWave&&<option value="nonlinear_layer">非線形縦波</option>}{hasGas&&<option value="arn_screen">{isDimer?"Ar₂⁺ の収支":p.arn_ions?"Ar–N イオンの収支":"Ar–N 候補種"}</option>}
    {hasWave&&<option value="axis_harmonics">2D 高調波</option>}
    {r.fields.nodes.vibration_diss_rate&&<option value="vibration_tail">N₂ 高振動準位</option>}
   </select>
   {drive?<><label>電場倍率<select value={scale} onChange={e=>setScale(+e.target.value)}>{[.01,.1,.25,.5,1].map(n=><option key={n}>{n}</option>)}</select></label>
     <label>高調波上限<select value={axis?Math.min(order,7):order} onChange={e=>setOrder(+e.target.value)}>{(axis?[3,5,7]:[3,5,7,9,11,13,17,21,25,29]).map(n=><option key={n}>{n}</option>)}</select></label>
      {axis&&<label><input type="checkbox" checked={ports} onChange={e=>setPorts(e.target.checked)}/>ポートと高調波放射を再計算</label>}
     {layer&&<><label><input type="checkbox" checked={time} onChange={e=>setTime(e.target.checked)}/>時間積分</label>
     <label><input type="checkbox" checked={kinetic} onChange={e=>setKinetic(e.target.checked)}/>運動論</label></>}</>:tail||feedback?null:
    <label>仮定する会合係数 m⁶/s<select value={rate} onChange={e=>setRate(e.target.value)}>
     <option value="">指定なし</option>{[...new Set(["1e-45","1e-43","1e-41",rate].filter(Boolean))].map(x=><option key={x}>{x}</option>)}</select></label>}
   {!feedback&&<button className="border" disabled={busy||!enabled} onClick={start}>局所診断を実行</button>}
   {study?.kind===kind&&<button className="border" onClick={()=>save(kind+".json",new Blob([JSON.stringify(study.report,null,2)],{type:"application/json"}))}>JSON 保存</button>}
  </div>
  {feedback&&resultOK&&!!r.metadata.arn_ions&&<IonBalances r={r}/>}
  {kind==="arn_screen"&&!feedback&&<details className="tracerSettings">
   <summary>追加の反応係数と輸送条件</summary>
   <p>空欄では未知の生成過程は未評価のままです。消失・輸送には既定値がある項目があります。断面積を仮定する反応窓は 8.2〜41.2 eV です。</p>
   <div>{Object.entries(rateLabels).map(([k,label])=>
    <label key={k} title={k}>{label} {rateUnit(k)}
     <input value={rates[k]} aria-label={label} aria-invalid={!validRate(k,rates[k])} spellCheck={false}
      placeholder={k==="momentum_m2"?"1e-18":k==="neutral_sticking"||k==="ar2_assoc_scale"?"1":k==="n2_b_quench_m3_s"?"2.1e-16":"未指定"}
      onChange={e=>changeRates({...rates,[k]:e.target.value})}/></label>)}</div>
   {invalid&&<p>赤枠の入力を確認してください。指数表記を使用できます。</p>}
  </details>}
  {!resultOK&&<p>収束と保存則の両方を確認できる放電結果が必要です。</p>}
  {drive&&!coherent&&<p>単一給電または位相を固定した給電で計算してください。</p>}
  {drive&&r.series.wave_marks&&<p>電磁場格子で固定負荷の解を開いてください。</p>}
  {axis&&!!p.pressure_poles&&<p>2D 高調波には流体の電子応答を選んでください。</p>}
  {axis&&ports&&!modal&&<p>整合なし、断面固有モードと半径二乗の補正を使用してください。</p>}
  {!feedback&&<p>{layer?"法線電流が最大の共鳴層を1次元で調べます。電場倍率は局所の駆動振幅に掛けます。":
   axis?ports?"放電の平均状態を固定し、各次数の Maxwell 方程式を解きます。倍率の二乗を元の入射電力に掛けます。":
     "基本波の駆動分布を固定した2次元の応答です。ポートの反射や高調波放射は再計算しません。":
   tail?"上限解離率が最大の節点で2つのエネルギーを保ち、v=8〜45 の分布を再計算します。":
   "母体の電場・組成を固定した感度計算です。係数未指定の種は未評価です。"} 装置の吸収電力や輸送解は更新しません。</p>}
  {study?.kind===kind&&(study.kind==="nonlinear_layer"?<LayerTable report={study.report}/>:
    study.kind==="axis_harmonics"?<AxisTable report={study.report}/>:
    study.kind==="vibration_tail"?<TailTable report={study.report}/>:<Tracers report={study.report}/>)}
 </div>
}
