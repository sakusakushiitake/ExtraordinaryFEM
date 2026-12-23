import {useEffect,useState} from "react"
import {fmt,pc,save,type Result} from "./types"
import {Chart} from "./Chart"

type Nums=Record<string,number>
type Exposure={duration_s:number,steps:number,dissociation_yield:number,ion_wall_s:number,
 area_per_volume:number,sites_m2?:number,initial_coverage?:Nums,verify_timestep:boolean}
type Report={schema:string,input:{gas:Nums,temperature:number,pressure:number,frequency:number},solution?:
 {temperature:number,ionization_N:number,attachment_N:number,flags:string[],field_td:number,mobility_N:number,diffusion_N:number},power?:Nums,load?:Nums,
 carrier?:Nums,ne_m3?:number,Te_eV?:number,chemistry?:Nums,converged?:boolean,charge_error?:number,power_error?:number,
 history?:{time_s:number,density_m3:Nums,coverage:Nums}[],ion_fraction?:Nums,inventory_errors?:Nums,
 density_m3?:Nums,surface_NH3_m3?:number,NH3_change_m3?:number,timestep_verified?:boolean,
 timestep_change?:Nums,warnings?:string[],temperature_eV?:number,exposure?:Exposure,coverage?:Nums}
type Request={mode:string,gas:Nums,temperature:number,pressure:number,field_td:number,ne:number,bins:number,
 frequency?:number,energy_grid?:string,max_ev?:number,effective_policy?:string,exposure?:Exposure}
export type MixtureResult={kind:"mixture",source:string,case:number|null,report:Report,settings?:Request}
type Props={result:Result,study:MixtureResult|null,busy:boolean,submit:(path:string,body:unknown)=>void}
const gases={He:"He",Ar:"Ar",N2:"N₂",O2:"O₂",H2:"H₂",NH3:"NH₃"}
const label=(k:string)=>gases[k as keyof typeof gases]||k
const labels:Record<string,string>={NH3:"NH₃",NH2:"NH₂",NH:"NH",H:"H",N:"N",NH4_plus:"NH₄⁺",NH3_plus:"NH₃⁺",
 NH2_plus:"NH₂⁺",NH_plus:"NH⁺",N2H_plus:"N₂H⁺",H_minus:"H⁻",NH2_minus:"NH₂⁻",e:"電子"}
function DensityInput({value,change}:{value:number,change:(v:number)=>void}){
 return <input type="number" step="any" defaultValue={value.toExponential()}
   onChange={e=>change(+e.target.value)}
   onBlur={e=>{if(value>0)e.target.value=value.toExponential()}}/>
}
function AmmoniaHistory({report:d}:{report:Report}){
 const [name,select]=useState("NH4_plus")
 const series=d.history||[]
 const change=Object.values(d.timestep_change||{})
 return <>
  <div className="flex waveActions">
   <label>密度履歴<select aria-label="アンモニアの履歴" value={name} onChange={e=>select(e.target.value)}>
    {Object.entries(labels).map(([key,title])=><option key={key} value={key}>{title}</option>)}
   </select></label>
   <span>NH₃ の変化 {fmt(d.NH3_change_m3)} m⁻³</span>
   <span>壁面からの生成 {fmt(d.surface_NH3_m3)} m⁻³</span>
   <span>正イオン中の NH₄⁺　{d.ion_fraction?.NH4_plus==null?"—":pc(d.ion_fraction.NH4_plus)}</span>
  </div>
  <div className="layerPlot"><Chart xunit="µs" unit="m⁻³" lines={[{
    x:series.map(q=>q.time_s*1e6),y:series.map(q=>q.density_m3[name]),label:labels[name]}]}/></div>
   <p>固定電子温度 {fmt(d.temperature_eV)} eV　
    {d.exposure?.area_per_volume?<>最終被覆率 {["H","N","NH","NH2"].map(k=>labels[k]+" "+pc(d.coverage?.[k+"_ads"]??0)).join("、")}　</>:null}
    元素・電荷・サイト収支の最大誤差 {fmt(Math.max(...Object.values(d.inventory_errors||{})),4)}　
   時間刻み {d.timestep_verified?"合格":change.length?"未合格":"未実施"} {change.length?pc(Math.max(...change)):""}</p>
 </>
}
export function MixturePanel({result:r,study,busy,submit}:Props){
 const p=r.project.parameters
 const settings=study?.settings,initial=settings?.gas||study?.report.input.gas||p.gas
 const carrier="He" in initial?"He":"Ar"
 const partner=Object.keys(initial).find(k=>k!==carrier&&k!=="Ar")||("Ar" in initial&&carrier==="He"?"Ar":"N2")
 const [base,setBase]=useState(carrier),[add,setAdd]=useState(partner)
 const [amount,setAmount]=useState(+(100*(initial[partner]||0)).toFixed(8))
 const [argon,setArgon]=useState(+(100*(initial.Ar||0)).toFixed(8))
 const [mode,setMode]=useState(settings?.mode||"swarm"),[td,setTd]=useState(settings?.field_td??500)
 const [ne,setNe]=useState(settings?.ne??5e16),[bins,setBins]=useState(settings?.bins??3200)
  const [dc,setDC]=useState(settings?.frequency===0)
  const [grid,setGrid]=useState(settings?.energy_grid??"uniform")
  const [limit,setLimit]=useState(settings?.max_ev??120)
  const [adjust,setAdjust]=useState(settings?.effective_policy==="raise_total")
 const [pressure,setPressure]=useState(settings?.pressure??p.pressure),[t,setT]=useState(settings?.temperature??p.gas_temperature)
 const d=study?.report,global=mode==="helium_balance",ammonia=mode==="ammonia",wave=global||mode==="microwave"
  const [editing,setEditing]=useState(!d)
  useEffect(()=>setEditing(!d),[d])
 const [input,edit]=useState<Nums>(()=>Object.fromEntries(["N2","H2","NH3"].map(key=>[key,
  settings?.mode==="ammonia"?100*(initial[key]||0):key==="NH3"?3:0])))
 const [exposure,setExposure]=useState<Exposure>(settings?.exposure||{duration_s:1e-7,steps:128,
  dissociation_yield:1,ion_wall_s:0,area_per_volume:0,verify_timestep:true})
 const balance=100-input.N2-input.H2-input.NH3
  const occupied=Object.values(exposure.initial_coverage||{})
 const compositionOK=balance>=-1.e-10&&Object.values(input).every(x=>x>=0)&&
  (input.NH3>0||(input.N2>0&&input.H2>0))
 const reactorOK=compositionOK&&exposure.duration_s>0&&exposure.duration_s<=1&&
  Number.isInteger(exposure.steps)&&exposure.steps>=2&&exposure.steps<=2048&&exposure.ion_wall_s>=0&&exposure.ion_wall_s<=1.e10&&
  exposure.dissociation_yield>=0&&exposure.dissociation_yield<=1&&exposure.area_per_volume>=0&&
   exposure.area_per_volume<=1.e6&&(!exposure.area_per_volume||!!exposure.sites_m2&&exposure.sites_m2>0&&exposure.sites_m2<=1.e22&&
   occupied.every(x=>x>=0)&&occupied.reduce((s,x)=>s+x,0)<=1)
 const three=!global&&base==="He"&&add==="N2",third=three?argon:0
 const valid=(ammonia?reactorOK:amount>=0&&third>=0&&amount+third<=100&&base!==add)&&td>0&&td<=1e5&&ne>=1e11&&ne<=1e20&&
    pressure>0&&pressure<=1e6&&t>=100&&t<=5000&&Number.isInteger(bins)&&bins>=600&&bins<=12000&&limit>=40&&limit<=500&&
   (!global||(base==="He"&&add==="N2"&&amount<100&&p.bias_mode==="off"))&&
   (!wave||(p.sheath_domain==="fixed"&&(!p.wave_response||p.wave_response==="linear")))
 function run(){
  const gas:Nums=ammonia?Object.fromEntries(Object.entries({...input,Ar:balance}).filter(([,x])=>x>0).map(([k,x])=>[k,x/100])):
    {[base]:(100-amount-third)/100,[add]:amount/100}
  if(!ammonia){
    if(third)gas.Ar=third/100
    if(amount===0)delete gas[add]
    if(amount+third===100)delete gas[base]
  }
  submit("results/"+r.id+"/mixture"+(r.case==null?"":"?case="+r.case),{mode,gas,temperature:t,pressure,
      frequency:!wave&&dc?0:p.microwave_frequency,field_td:td,ne,bins,max_ev:limit,energy_grid:grid,
      ...(ammonia?{exposure}:{}),
      effective_policy:adjust?"raise_total":"reject"})
 }
 return <div className="ledger pulsePanel">
   <details open={editing} onToggle={e=>setEditing(e.currentTarget.open)}>
   <summary>{d?"入力条件を確認・変更":"混合ガスの入力条件"}</summary>
   <div className="flex waveActions">
    <select aria-label="混合ガスの評価方法" value={mode} onChange={e=>{
     setMode(e.target.value)
     if(e.target.value==="helium_balance"){setBase("He");setAdd("N2");setArgon(0)}
    }}>
     <option value="swarm">電子スウォーム</option><option value="microwave">密度指定の電磁場</option>
     <option value="helium_balance">He/N₂ 体積平均連成</option>
      <option value="ammonia">NH₃・窒素水素 0D</option>
    </select>
     {ammonia?<>{Object.entries(input).map(([k,x])=><label key={k}>{label(k)} %
      <input type="number" aria-label={"0D "+label(k)+" %"} value={x} min={0} max={100} onChange={e=>edit({...input,[k]:+e.target.value})}/></label>)}
      <span>残り Ar {fmt(balance)}%</span>
      <label>反応時間 µs<input type="number" value={+(exposure.duration_s*1e6).toPrecision(12)} onChange={e=>setExposure({...exposure,duration_s:+e.target.value/1e6})}/></label>
      <label>時間分割<input type="number" value={exposure.steps} onChange={e=>setExposure({...exposure,steps:+e.target.value})}/></label>
      <label>励起後の解離率 %<input type="number" value={exposure.dissociation_yield*100} onChange={e=>setExposure({...exposure,dissociation_yield:+e.target.value/100})}/></label>
      <label>イオン壁損失 s⁻¹<input type="number" value={exposure.ion_wall_s} onChange={e=>setExposure({...exposure,ion_wall_s:+e.target.value})}/></label>
      <label>活性壁面積 / 体積 m⁻¹<input type="number" value={exposure.area_per_volume} onChange={e=>setExposure({...exposure,area_per_volume:+e.target.value,
       sites_m2:+e.target.value?(exposure.sites_m2||1e19):undefined,initial_coverage:+e.target.value?exposure.initial_coverage:undefined})}/></label>
      {!!exposure.area_per_volume&&<>
       <label>サイト密度 m⁻²<DensityInput value={exposure.sites_m2??1e19} change={v=>setExposure({...exposure,sites_m2:v})}/></label>
       {["H","N","NH","NH2"].map(k=><label key={k}>{labels[k]} 初期被覆 %
         <input type="number" min={0} max={100} value={+((exposure.initial_coverage?.[k]||0)*100).toFixed(9)}
          onChange={e=>setExposure({...exposure,initial_coverage:{...exposure.initial_coverage,[k]:+e.target.value/100}})}/></label>)}
      </>}
      <label><input type="checkbox" checked={exposure.verify_timestep} onChange={e=>setExposure({...exposure,verify_timestep:e.target.checked})}/>刻み半減を検証</label>
      </>:<>
    <label>希釈ガス<select aria-label="希釈ガス" disabled={global} value={base} onChange={e=>{setBase(e.target.value);setArgon(0)}}><option>He</option><option>Ar</option></select></label>
    <label>添加ガス<select aria-label="添加ガス" disabled={global} value={add} onChange={e=>setAdd(e.target.value)}>
     {Object.keys(gases).map(k=><option value={k} key={k}>{label(k)}</option>)}</select></label>
    <label>添加率 %<input type="number" value={amount} min={0} max={100} onChange={e=>setAmount(+e.target.value)}/></label>
    {three&&<label>Ar 添加率 %<input type="number" value={argon} min={0} max={100-amount} onChange={e=>setArgon(+e.target.value)}/></label>}
     </>}
    <label>エネルギー分割<input type="number" value={bins} min={600} max={12000} onChange={e=>setBins(+e.target.value)}/></label>
     <label>エネルギー格子<select aria-label="混合ガスのエネルギー格子" value={grid} onChange={e=>setGrid(e.target.value)}>
       <option value="uniform">等間隔</option><option value="refined">低エネルギーを細分化</option>
     </select></label>
     <label>上限 eV<input type="number" value={limit} min={40} max={500} onChange={e=>setLimit(+e.target.value)}/></label>
     {!wave&&<label><input type="checkbox" checked={dc} onChange={e=>setDC(e.target.checked)}/>直流で比較</label>}
     <label><input type="checkbox" checked={adjust} onChange={e=>setAdjust(e.target.checked)}/>実効断面積の補正感度</label>
    <label>圧力 Pa<input type="number" value={pressure} onChange={e=>setPressure(+e.target.value)}/></label>
    <label>ガス温度 K<input type="number" value={t} onChange={e=>setT(+e.target.value)}/></label>
    <label>{global?"初期 ":""}E/N Td<input type="number" value={td} onChange={e=>setTd(+e.target.value)}/></label>
     {(wave||ammonia)&&<label>{global||ammonia?"初期":""}電子密度 m⁻³<DensityInput value={ne} change={setNe}/></label>}
    <button className="border" disabled={busy||!valid} onClick={run}>混合ガスを評価</button>
   </div>
   <p>{ammonia?"初期組成で電子分布を求め、一定温度の閉じた容器で積分します。NH₃ または N₂ と H₂ を含めます。面積比 0 で吸着と表面合成を無効にします。":
     global?"He または He/N₂、バイアスなしの条件専用です。初期値を変えて分岐を確認してください。":
    "換算電場 E/N を指定します。気相反応・輸送の空間分布は求めません。"}
    {wave&&"　固定シース・線形基本波で、元の給電と形状を使用します。"}　He・H₂・NH₃ は外部断面積表が必要です。{ammonia&&"0D では H₂ と NH₃ の両方を用意します。"}</p>
   {ammonia&&!reactorOK&&<p>ガスの合計、時間、分割数、解離率、壁面の入力を確認してください。</p>}
   {adjust&&<p>非弾性断面積の和が実効断面積を超える区間では、その和まで実効値を引き上げます。変更範囲は JSON の audit に記録します。</p>}
   </details>
   {d&&<>
    <div className="flex waveActions">
     <strong>{Object.entries(d.input.gas).map(([k,x])=>label(k)+" "+pc(x)).join(" / ")}　{fmt(d.input.pressure)} Pa　{fmt(d.input.temperature)} K</strong>
     <span>{d.input.frequency?fmt(d.input.frequency/1e6)+" MHz":"直流"}</span>
     {settings&&<span>{d.chemistry?"初期 ":""}E/N {fmt(settings.field_td,5)} Td</span>}
     <button className="border" onClick={()=>save("mixture.json",new Blob([JSON.stringify(d,null,2)],{type:"application/json"}))}>JSON 保存</button>
    </div>
    {d.history&&<AmmoniaHistory report={d}/>}
    {d.solution&&<p>電子温度 {fmt(d.solution.temperature)} eV　電離係数 {fmt(d.solution.ionization_N)} m³/s　付着係数 {fmt(d.solution.attachment_N)} m³/s　{d.solution.flags.join("、")}</p>}
    {d.solution&&d.input.frequency===0&&<p>直流の換算移動度 {fmt(d.solution.mobility_N)} m⁻¹V⁻¹s⁻¹　
     ドリフト速度 {fmt(d.solution.mobility_N*d.solution.field_td*1.e-21)} m/s　
     特性エネルギー {fmt(d.solution.diffusion_N/d.solution.mobility_N)} eV</p>}
    {d.power&&d.load&&<p>実効緩和周波数 {fmt(d.load.nu)} s⁻¹　吸収 {fmt(d.power.absorbed)} W　反射 {fmt(d.power.reflected)} W</p>}
    {d.chemistry&&(d.converged?<p>体積平均連成　電子密度 {fmt(d.ne_m3)} m⁻³　電子温度 {fmt(d.Te_eV)} eV　Penning 電離の割合 {pc(d.chemistry.penning_fraction)}　吸収 {fmt(d.carrier?.absorbed)} W</p>:
     <p>未収束　電荷のずれ {pc(d.charge_error!)}　電力のずれ {pc(d.power_error!)}</p>)}
    <p>研究用の近似です。実験との照合は未完了です。</p>
    {!!d.warnings?.length&&<p>注意事項　{d.warnings.join("、")}</p>}
   </>}
 </div>
}
