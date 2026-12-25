// Lower tab panel: wafer and slab profiles, waveforms, derived studies, jobs and design studies.
import {SheathTable,RefinementTable} from "./tables"
import {WavePanel} from "./WavePanel"
import {useState,useEffect,useRef} from "react"
import {StudyTable} from "../StudyTable"
import {Power} from "../Power"
import {Distribution} from "../Distribution"
import {LauncherPanel} from "../LauncherPanel"
import type {LauncherUI} from "../LauncherPanel"
import {EdgePanel} from "../EdgePanel"
import type {Edge} from "../EdgePanel"
import {SpectrumPanel} from "../SpectrumPanel"
import type {SweepUI} from "../SpectrumPanel"
import type {WaveComparisonResult} from "../WaveComparison"
import {LocalPhysics} from "../LocalPhysics"
import type {LocalStudy} from "../LocalPhysics"
import {PulsePanel} from "../PulsePanel"
import {MixturePanel} from "../MixturePanel"
import type {MixtureResult} from "../MixturePanel"
import {FeedMap} from "../FeedMap"
import {TwoPort} from "../TwoPort"
import {SwarmResults} from "../Swarm"
import type {Swarm} from "../Swarm"
import {Resonance} from "../Resonance"
import {PhaseMap} from "../PhaseMap"
import {Probe} from "../Probe"
import type {ProbeProps} from "../Probe"
import {Chart} from "../Chart"
import type {Trace} from "../Chart"
import {RATE_SERIES,species,stateNames,finalStates,hasNode,formula,waferKeys,waferLabel,waferUnit,fieldMeta} from "../types"
import type {Result,Job,Study} from "../types"
type TabsProps=SweepUI&LauncherUI&{gasStudy:MixtureResult|null,localStudy:LocalStudy|null,waveStudy:WaveComparisonResult|null,swarm:Swarm|null,edge:Edge|null,applyFeed:(settings:Record<string,any>)=>void,probe:ProbeProps,res:Result|null,other:Result|null,flux:string,setFlux:(k:string)=>void,tab:string,change:(k:string)=>void,
 jobs:Job[],choose:(id:string,compare?:boolean,which?:number)=>void,resume:(id:string)=>void,
 study:Study|null,studyKey:string,busy:boolean,clearCompare:()=>void}
// Deposition rates are stored in m/s and plotted in Å/min (60 s × 10¹⁰ Å/m).
const ANGSTROM_PER_MIN=60e10
function profile(r:Result,key:string){
 const data=r.series
 const ids=data.r?.map((_,i)=>i).sort((a,b)=>data.r[a]-data.r[b])||[]
 const scale=RATE_SERIES.includes(key)?ANGSTROM_PER_MIN:1
 return {x:ids.map(i=>data.r[i]*1000),y:ids.map(i=>data[key][i]*scale),label:waferLabel(key,r)}
}
export function LowerPanel({gasStudy,localStudy,waveStudy,swarm,launchers,applyLauncher,edge,spectrum:waveSpectrum,submit,applyFeed,probe,res,other,flux,setFlux,tab,change,jobs,choose,resume,study,studyKey,busy,clearCompare}:TabsProps){
 const d=res?.series||{}
 const [historyKey,H]=useState("residual")
 const [spectrum,U]=useState("iedf"),[rfType,Y]=useState("drop")
 const [levels,L]=useState(0)
 const [closure,CW]=useState("keep")
 const [priority,setPriority]=useState(0)
 const focusEnabled=levels>0&&(closure==="keep"?res?.project.parameters.wave_pressure>0:closure!=="cold")
 const levelsData:Record<string,number[]>=res?.metadata.frozen_wave?.history?.wave_level_nodes?
  res.metadata.frozen_wave.history:d
 const [picField,PF]=useState("ni")
 const tabs=[["swarm","電子群",!!swarm],["slab","電極間分布",!!(d.pic_ni||d.rf_ni)],["phase","位相分布",!!(d.pic_ni||d.rf_ni)],["wafer","ウェハ分布",!!d.r],["power","電力収支",!!res?.power_ledger?.modeled_total],["ports","給電",res?.stats.device_s11_re!=null],["feed","給電探索",!!d.mw_form_absorbed&&!!res?.stats.port_impedance_outer&&!!res?.stats.port_impedance_inner],["launchers","給電形状",res?.mode==="swp"&&res.project.geometry.template==="swp_300mm"&&!res.project.geometry.regions.length&&!res.project.geometry.boundaries.length&&res.project.mesh.generator!=="gmsh"],["spectrum","周波数応答",!!d.mw_form_absorbed],["rf","RF 波形",!!d.phase_deg],["edge","端部軌道",!!d.sheath_wafer_ni&&!!d.sheath_ground_ni],["front","シース端",!!res?.metadata.sheath_domain],["convergence","収束履歴",!!d.history_residual],["eedf","EEDF",!!(d.eedf||d.eedf_density)],["impact","入射イオン",!!d.iedf],["resonance","共鳴層",!!d.resonance_r],["mixture","混合ガス",!!res&&["swp","microwave"].includes(res.mode)&&!("SiH4" in res.project.parameters.gas)],["pulse","パルス",res?.mode==="swp"&&!["O2","He","H2","SiH4"].some(g=>g in res.project.parameters.gas)],["localPhysics","局所診断",!!res&&((!!d.resonance_r&&["swp","microwave"].includes(res.mode))||(["swp","icp","ccp"].includes(res.mode)&&!!d.N_flux&&!("He" in res.project.parameters.gas)))],["waves","電磁場格子",hasNode(res,"Hphi_inner_re")],["grid","格子収束",!!res?.metadata.refinement],["probe","測定線",!!res],["study","設計探索",!!study],["jobs","ジョブ履歴",true]] as const
 const active=tabs.find(t=>t[0]===tab&&t[2])?.[0]||tabs.find(t=>t[2])?.[0]||"jobs"
 const tabList=useRef<HTMLDivElement>(null)
 useEffect(()=>{
  const el=tabList.current,chosen=el?.querySelector<HTMLElement>("button.selected")
  if(el&&chosen){
   if(chosen.offsetLeft<el.scrollLeft)el.scrollLeft=chosen.offsetLeft-10
   else if(chosen.offsetLeft+chosen.offsetWidth>el.clientWidth+el.scrollLeft)el.scrollLeft=chosen.offsetLeft+chosen.offsetWidth-el.clientWidth+20
  }
 },[active])
 const lines:Trace[]=[]
 let unit="",xunit="",log=false
 if(active==="wafer"&&res&&d[flux]){
  const q=fieldMeta(res,flux)?.quantity
  lines.push(profile(res,flux));unit=flux==="ion_heat_flux"||q==="heat_flux"?"熱流束 [W/m²]":RATE_SERIES.includes(flux)?waferLabel(flux,res)+" [Å/min]":flux.endsWith("_flux")||q==="particle_flux"?"粒子束 [m⁻² s⁻¹]":waferLabel(flux,res)+" ["+(waferUnit(flux,res)||"—")+"]";xunit="mm"
  if(d.ring_r&&d["ring_"+flux])lines.push({label:"周辺リング",x:d.ring_r.map(x=>x*1000),y:d["ring_"+flux],color:"#8753cf"})
  if(other?.series[flux])lines.push({...profile(other,flux),label:"比較 · "+other.name,color:"#e98a2c"})
 }else if(active==="slab"&&d.rf_z&&res){
  const x=d.rf_z.map(v=>v*1000)
  unit="周期平均密度 [m⁻³]";xunit="mm"
  const ne=res.nodes.ne,ar=res.nodes.Ar_plus
  if(ne&&ar)lines.push({x,y:Array.from(ne.slice(0,x.length)),label:"電子"},{x,y:Array.from(ar.slice(0,x.length)),label:"Ar⁺",color:"#d78231"})
 }else if(active==="slab"){
  const x=d.pic_z.map(v=>v*1000)
  unit="粒子密度 [m⁻³]";xunit="mm"
  lines.push({x,y:d.pic_ne,label:"電子"},{x,y:d.pic_ni,label:"Ar⁺",color:"#d78231"})
 }else if(active==="rf"&&d.rf_J_left){
  const a=rfType==="current"
  xunit="°";unit=a?"電流密度 [A/m²]":"電圧 [V]"
  lines.push({x:d.phase_deg,y:a?d.rf_J_left:d.rf_voltage,label:"駆動側"},{x:d.phase_deg,y:a?d.rf_J_right:d.rf_drive,label:a?"接地側":"電源",color:"#d78231"})
 }else if(active==="rf"&&d.pic_current){
  const a=rfType==="current"
  xunit="°";unit=a?"電流密度 [A/m²]":"電極電圧 [V]"
  lines.push({x:d.phase_deg,y:a?d.pic_current:d.pic_voltage,label:a?"電流密度":"電極電圧"})
 }else if(active==="rf"){
  unit="電圧 [V]";xunit="°"
  if(d.sheath_wafer_x&&["ion_v","ion_n"].includes(rfType)){
    const v=rfType==="ion_v"
    unit=v?"速度 [m/s]":"密度 [m⁻³]";xunit="mm"
    lines.push({x:d.sheath_wafer_x.map(x=>x*1e3),y:v?d.sheath_wafer_speed:d.sheath_wafer_ni,label:"ウェハ面からの距離"})
  }else if(d.rf_order&&["iv","vv","pv"].includes(rfType)){
   const i=rfType==="iv",v=rfType==="vv"
   unit=i?"電流 [A]":v?"電圧 [V]":"電力 [W]";xunit="次"
   lines.push({x:d.rf_order,y:i?d.rf_current_amplitude:v?d.rf_voltage_amplitude:d.rf_harmonic_power,label:i?"電流振幅":v?"電圧振幅":"有効電力"})
  }else if(rfType==="current"){
   unit="電流 [A]";lines.push({x:d.phase_deg,y:d.current,label:"全電流"},{x:d.phase_deg,y:d.displacement_current,label:"変位電流",color:"#0b9a8b"},{x:d.phase_deg,y:d.electron_current,label:"電子電流",color:"#d78231"})
  }else if(rfType==="bias"){
   lines.push({x:d.phase_deg,y:d.wafer_voltage,label:"電極"},{x:d.phase_deg,y:d.capacitor_voltage,label:"コンデンサ",color:"#d78231"})
  }else if(rfType==="width"){
   unit="シース幅 [mm]";lines.push({x:d.phase_deg,y:d.sheath_width.map(x=>x*1000),label:"シース幅"})
  }else lines.push({x:d.phase_deg,y:d.wafer_drop,label:"ウェハシース"},{x:d.phase_deg,y:d.ground_drop,label:"接地側",color:"#11a68c"},{x:d.phase_deg,y:d.generator_voltage,label:"電源",color:"#d78231"})
 }else if(active==="impact"){
  if(spectrum==="phase"){
    unit="到着エネルギー [eV]";xunit="°"
    lines.push({x:d.ion_impact_phase,y:d.ion_phase_energy.map((x,i)=>d.ion_phase_probability[i]?x:NaN),label:"位相別平均"})
  }else{
    const energy=spectrum==="iedf",x=energy?d.iedf_energy:d.iadf_angle
    unit=energy?"IEDF [eV⁻¹]":"IADF [°⁻¹]";xunit=energy?"eV":"°"
    lines.push({x,y:d[spectrum],label:"混合"})
    // Every ion species with its own distribution (Ar⁺, N₂⁺, O₂⁺, O⁺, ...).
    const palette=["#dd7a2d","#0d9989","#a375d4","#c4475b","#3d8f3a","#8a6d1f"]
    Object.keys(d).filter(k=>k.endsWith("_"+spectrum)&&!!formula(k.slice(0,-spectrum.length-1))).sort().forEach((k,i)=>{
     const ion=k.slice(0,-spectrum.length-1)
     lines.push({x,y:d[k],label:species[ion+"_flux"]??formula(ion)??ion,color:palette[i%palette.length]})})
  }
 }else if(active==="convergence"){
  const y=d["history_"+historyKey]||d.history_residual
  log=historyKey==="residual";unit=log?"相対残差 (log)":historyKey;xunit="反復"
  lines.push({x:y.map((_,i)=>i+1),y,label:unit})
 }
 return <section className="lower">
  <div className="tabRow" ref={tabList} onWheel={e=>{
    if(Math.abs(e.deltaY)>Math.abs(e.deltaX)&&e.currentTarget.scrollWidth>e.currentTarget.clientWidth)e.currentTarget.scrollLeft+=e.deltaY
  }}>
   {tabs.map(([id,t,on])=>on&&<button key={id} className={active===id?"selected":""} onClick={()=>change(id)}>{t}</button>)}
   <div className="spacer"/>
   {active==="wafer"&&res&&<> {other?<button className="link" onClick={clearCompare}>比較を解除</button>:<select value={flux} aria-label="径方向の分布" onChange={e=>setFlux(e.target.value)}>{waferKeys(res).map(k=><option value={k} key={k}>{waferLabel(k,res)}</option>)}</select>}</>}
   {active==="phase"&&<select aria-label="位相分布の物理量" value={picField} onChange={e=>PF(e.target.value)}><option value="ni">Ar⁺ 密度</option><option value="ne">電子密度</option><option value="field">電場 Ez</option>{d.rf_z&&<><option value="Te">電子温度</option><option value="phi">電位</option><option value="heating">電子への仕事率</option><option value="iz">電離生成率</option></>}</select>}
   {active==="rf"&&(d.pic_current||d.rf_J_left)&&<select aria-label="駆動波形" value={rfType==="current"?"current":"drop"} onChange={e=>Y(e.target.value)}><option value="drop">電極電圧</option><option value="current">電流密度</option></select>}
   {active==="rf"&&d.wafer_drop&&<select aria-label="RF 評価量" value={rfType} onChange={e=>Y(e.target.value)}><option value="drop">シース電圧</option><option value="bias">電極・容量</option><option value="current">電流</option><option value="width">シース幅</option>{d.sheath_wafer_x&&<><option value="ion_n">シース内イオン密度</option><option value="ion_v">シース内速度</option></>}{d.rf_order&&<><option value="iv">電流の高調波</option><option value="vv">電圧の高調波</option><option value="pv">次数別電力</option></>}</select>}
   {active==="impact"&&<select aria-label="入射分布" value={spectrum} onChange={e=>U(e.target.value)}><option value="iedf">エネルギー</option><option value="iadf">角度</option><option value="phase">RF 位相別</option></select>}
   {active==="convergence"&&<select aria-label="収束指標" value={historyKey} onChange={e=>H(e.target.value)}>{Object.keys(d).filter(k=>k.startsWith("history_")).map(k=><option key={k} value={k.slice(8)}>{k.slice(8)}</option>)}</select>}
  </div>
  {active==="swarm"&&swarm&&<SwarmResults result={swarm}/>}
  {active==="phase"&&res&&<PhaseMap res={res} kind={picField}/>}
  {active==="eedf"&&res&&<Distribution id={probe.id} which={probe.which} res={res} key={probe.id+"-"+probe.which}/>}
  {active==="power"&&res&&<Power res={res}/>}
  {active==="launchers"&&res&&<LauncherPanel launchers={launchers} applyLauncher={applyLauncher} submit={submit} jobs={jobs} id={probe.id} which={probe.which} result={res} busy={busy} key={probe.id+"-"+probe.which+"-"+launchers?.id}/>}
  {active==="edge"&&res&&<EdgePanel edge={edge} submit={submit} id={probe.id} which={probe.which} result={res} busy={busy} key={probe.id+"-"+probe.which+"-"+edge?.id}/>}
  {active==="spectrum"&&res&&<SpectrumPanel spectrum={waveSpectrum} submit={submit} id={probe.id} which={probe.which} result={res} busy={busy} key={probe.id+"-"+probe.which+"-"+waveSpectrum?.frequency_Hz.length}/>}
  {active==="feed"&&res&&<FeedMap res={res} id={probe.id} which={probe.which} key={probe.id+"-"+probe.which} busy={busy} apply={applyFeed}/>}
  {active==="ports"&&res&&<TwoPort s={res.stats} d={res.series}/>}
  {active==="front"&&res&&<SheathTable r={res}/>}
  {active==="resonance"&&res&&<Resonance r={res}/>}
  {active==="mixture"&&res&&<MixturePanel result={res} study={gasStudy} busy={busy} submit={submit} key={probe.id+"-"+probe.which+JSON.stringify(gasStudy?.settings)}/>}
  {active==="pulse"&&res&&<PulsePanel result={res} busy={busy} submit={submit} key={probe.id+"-"+probe.which}/>}
  {active==="localPhysics"&&res&&<LocalPhysics result={res} study={localStudy} busy={busy} submit={submit} key={probe.id+"-"+probe.which+"-"+localStudy?.kind}/>}
  {active==="waves"&&res&&<WavePanel res={res} probe={probe} busy={busy} submit={submit} waveStudy={waveStudy} levels={levels} L={L} closure={closure} CW={CW} priority={priority} setPriority={setPriority} focusEnabled={focusEnabled} levelsData={levelsData}/>}
  {active==="grid"&&res&&<RefinementTable r={res} open={level=>choose(probe.id,false,level)}/>}
  {active==="probe"&&res&&<Probe {...probe} res={res} key={probe.id+"-"+probe.which}/>}
  {lines.length>0&&<Chart lines={lines} unit={unit} xunit={xunit} log={log}/>}
  {active==="jobs"&&<div className="tableWrap"><table><thead><tr><th>開始時刻</th><th>ジョブ</th><th>状態</th><th>時間</th><th>操作</th></tr></thead><tbody>
   {jobs.map(j=><tr key={j.id}><td>{new Date(j.created*1000).toLocaleTimeString("ja-JP")}</td><td>{j.kind} · {j.id.slice(0,6)}</td><td title={j.error?.message}>{stateNames[j.state]}</td>
    <td>{j.elapsed.toFixed(2)} s</td><td><div className="flex">
     {j.state==="completed"&&<button disabled={busy} onClick={()=>choose(j.id)}>開く</button>}
     {j.state==="completed"&&["refinement","solve"].includes(j.kind)&&!!res?.series.r&&<button disabled={busy} onClick={()=>choose(j.id,true)}>比較</button>}
     {j.checkpoint&&finalStates.includes(j.state)&&<button disabled={busy} onClick={()=>resume(j.id)}>再開</button>}
    </div></td></tr>)}
  </tbody></table></div>}
  {active==="study"&&study&&<StudyTable key={studyKey} study={study} canCompare={!!res?.series.r} show={(i,c)=>choose(studyKey,c,i)}/>}
 </section>
}
