// Right-panel metric sections of a solved discharge or field.
import {Activity,ArrowRight,Atom,Clock3,Target,Zap} from "lucide-react"
import {fmt,pc,formula,waferKeys,waferLabel,waferUnit,fieldMeta} from "../types"
import type {Summary} from "../types"
export const metrics:Record<string,string>={phase_mixing_W:"位相混合による加熱",collisional_mw_W:"マイクロ波の衝突加熱",pressure_iterations:"圧力補正の反復回数",wave_nodes:"電磁場節点",wave_transfer_error:"格子間の電力誤差",wave_modulation_max:"最大電子密度変調率",pressure_coarse_fraction:"縦波の解像不足の吸収割合",pressure_redistribution_W:"圧力による再分配",rf_amplitude:"電源振幅",ion_arrival_m2s:"駆動側 Ar⁺ 束",rf_impedance_re:"負荷抵抗",rf_impedance_im:"リアクタンス",rf_current_error:"両電極の電流誤差",rf_ion_balance:"イオン収支誤差",rf_electron_balance:"電子収支誤差",vibration_T_avg:"平均振動温度",vibration_T_max:"最高振動温度",vibration_input_W:"振動励起への電力",superelastic_W:"超弾性衝突で回収",vibration_wall_W:"壁への振動損失",vibration_error:"振動収支の相対誤差",ion_momentum_residual:"イオン運動量残差",ion_advection_fraction:"慣性項の相対寄与",ion_kinetic_out_W:"イオン運動エネルギー流出",element_error:"元素収支の相対誤差",element_local_error:"元素の局所残差",rate_grid_outside:"係数範囲外の電子割合",pic_ni_max:"最大イオン密度",pic_current_density_peak:"基本波電流密度",pic_ion_energy_ev:"イオン到着エネルギー",pic_ion_flux:"イオン入射束",pic_population_drift:"平均期間の密度変化",pic_omega_dt:"ωₚ Δt",pic_dz_over_debye:"Δz / λᴅ",mc_Te:"軌道平均電子温度",mc_rf_work_W:"軌道の電磁仕事",mc_power_se:"電力標準誤差",hybrid_error:"粒子・流体残差",ion_mean_ev:"到着エネルギー",ion_se_ev:"標準誤差",ion_mean_angle_deg:"平均入射角",ion_impact_power:"衝撃熱入力",terminal_power:"電極への供給",ballast_power:"直列抵抗損失",surface_density:"表面波固有密度",resonance_hz:"共振周波数",current_divergence:"電流連続残差",poisson_error:"Poisson 残差",dc_bias:"DC 自己バイアス",bias_power:"RF 電力",bias_voltage_fundamental:"RF 電圧振幅",bias_current_rms:"RF 電流実効値",bias_external_loss:"外部回路損失",bias_voltage_thd:"電圧ひずみ率",bias_current_thd:"電流ひずみ率",sheath_width:"推定シース幅",ne_avg:"平均電子密度",Te_volume_average:"平均電子温度",Tg_max:"最高ガス温度",electric_energy:"静電エネルギー",magnetic_energy:"磁気エネルギー",current:"端子電流",bulk_loss:"バルク損失",float_voltage:"浮遊電位",s11_re:"Re(S₁₁)",s11_im:"Im(S₁₁)"}
export const labels:Record<string,string>={phase_mixing_W:"W",collisional_mw_W:"W",pressure_redistribution_W:"W",rf_amplitude:"V",ion_arrival_m2s:"m⁻² s⁻¹",rf_impedance_re:"Ω",rf_impedance_im:"Ω",vibration_T_avg:"K",vibration_T_max:"K",vibration_input_W:"W",superelastic_W:"W",vibration_wall_W:"W",ion_kinetic_out_W:"W",pic_ni_max:"m⁻³",pic_current_density_peak:"A/m²",pic_ion_energy_ev:"eV",pic_ion_flux:"m⁻² s⁻¹",mc_Te:"eV",mc_rf_work_W:"W",mc_power_se:"W",ion_mean_ev:"eV",ion_se_ev:"eV",ion_mean_angle_deg:"°",ion_impact_power:"W",terminal_power:"W",ballast_power:"W",surface_density:"m⁻³",resonance_hz:"Hz",dc_bias:"V",bias_power:"W",bias_voltage_fundamental:"V",bias_current_rms:"A",bias_external_loss:"W",ne_avg:"m⁻³",Te_volume_average:"eV",Tg_max:"K",electric_energy:"J",magnetic_energy:"J",current:"A",bulk_loss:"W",float_voltage:"V",sheath_width:"mm"}
// Species volume averages (<key>_avg statistics) of any mechanism, charged first.
export function speciesAverages(s:Record<string,number>){
 const rank=(k:string)=>k.endsWith("_minus")?1:k.endsWith("_plus")||k.endsWith("_2plus")?0:2
 return Object.keys(s).filter(k=>k.endsWith("_avg")&&k!=="ne_avg"&&!!formula(k.slice(0,-4))).map(k=>k.slice(0,-4))
  .sort((a,b)=>rank(a)-rank(b)||a.localeCompare(b))
}
type Stats=Record<string,number>
// Solver-specific summaries: pure Ar global Newton, nonlinear heating and the final pulse period.
export function SolverSections({s,r}:{s:Stats|undefined,r:Omit<Summary,"mesh">|null}){
 return <>
    {s?.argon_evaluations!=null&&<section className="rightSection">
      <h4>純 Ar 大域 Newton</h4>
      <div className="values">
       <div className="row">受理した Newton ステップ<b>{s.argon_newton_steps}</b></div>
       <div className="row">数値微分と試行を含む評価数<b>{s.argon_map_calls}</b></div>
       <div className="row">初期化・最終反復を含む総評価数<b>{s.argon_evaluations}</b></div>
      </div>
    </section>}
    {s?.nonlinear_heat_shift!=null&&<section className="rightSection">
      <h4>非線形加熱</h4>
      <div className="values">
       <div className="row">同一負荷での再配分率<b>{pc(s.nonlinear_heat_shift)}</b></div>
       <div className="row">解像不足・基本波<b>{pc(s.pressure_coarse_fraction)}</b></div>
       <div className="row">解像不足・再配分後<b>{pc(s.nonlinear_coarse_fraction)}</b></div>
       <div className="row">最大密度変調<b>{pc(s.nonlinear_peak_modulation)}</b></div>
       <div className="row">熱源の連成残差<b>{pc(s.nonlinear_heat_residual)}</b></div>
        {s.nonlinear_harmonic_outgoing_W!=null&&<>
          <div className="row">基本波のポート流出<b>{fmt(s.fundamental_outgoing_W,5)} W</b></div>
          <div className="row">高調波のポート流出<b>{fmt(s.nonlinear_harmonic_outgoing_W,5)} W</b></div>
          <div className="row">吸収電力の連成残差<b>{pc(s.nonlinear_absorbed_residual)}</b></div>
          <div className="row">各次数の損失で見た解像不足<b>{pc(s.harmonic_coarse_fraction)}</b></div>
        </>}
      </div>
       <p className="note">解像不足は基本波の縦波を 1 波長に 10 分割できない領域での吸収割合です。
        {s.harmonic_coarse_fraction==null?"高調波の空間解像度は未確認です。":"各次数の評価は衝突損失の絶対値で重み付けしています。"}</p>
    </section>}
    {r?.metadata.pulse&&s&&<section className="rightSection">
    <h4><Clock3/>パルス最終周期</h4>
    <div className="values">
     <div className="row">周期平均吸収<b>{fmt(s.pulse_mean_absorbed_W,5)} W</b></div>
     <div className="row">周期平均密度<b>{fmt(s.pulse_mean_ne,5)} m⁻³</b></div>
     <div className="row">周期定常<b>{r.metadata.pulse.periodic?"合格":"未確認"}</b></div>
     <div className="row">時間刻み<b>{r.metadata.pulse.timestep_verified?"合格":r.metadata.pulse.time_grid_change?"未合格":"未確認"}</b></div>
    </div>
    <p className="note">空間分布と電源設定は最終時刻の値です。最終区間の電力設定は {fmt(s.power_setpoint??s.incident)} W です。</p>
   </section>}
 </>
}
// Main power source balance.
export function PowerSummary({s}:{s:Stats|undefined}){
 const power=[["absorbed","プラズマ吸収","#1c74e6"],["reflected","電源への戻り","#74bad8"],["transmitted","透過","#22a98c"],["conductor_loss","導体損失","#f4b556"],["dielectric_loss","誘電体損失","#9986d7"]]
 return <>
  {s&&s.incident>0&&<section className="rightSection">
   <h4><Zap/>主電源の電力収支</h4>
   <div className="metrics">
    <div><small>吸収電力</small><b>{fmt(s.absorbed,4)} <em>W</em></b></div>
    <div><small>吸収効率</small><b>{(s.efficiency*100).toFixed(1)} <em>%</em></b></div>
   </div>
   <div className="powerBar">{power.map(([k,t,color])=><span title={t+" "+fmt(s[k])+" W"} key={k} style={{backgroundColor:color,width:Math.max(0,(s[k]||0)/s.incident*100)+"%"}}/>)}</div>
   <div className="values">
    <div className="row"><span>入射 / 供給</span><b>{fmt(s.incident,5)} W</b></div>
    {power.map(([k,t,color])=>s[k]!=null&&<div className="row" key={k}><span><i style={{background:color}}/>{t}</span><b>{fmt(s[k],4)} W</b></div>)}
   </div>
  </section>}
 </>
}
// Wafer uniformity of the selected series (edge-excluded or full wafer).
export function WaferUniformity({r,flux,setFlux,all,setAll}:{r:Omit<Summary,"mesh">|null,flux:string,setFlux:(x:string)=>void,all:boolean,setAll:(x:boolean)=>void}){
 const u=all&&r?.wafer_full?r.wafer_full[flux]:r?.wafer[flux]
 const wafers=waferKeys(r)
 return <>
  {r&&wafers.length>0&&<section className="rightSection">
   <div className="row"><h4><Target/>ウェハ上の均一性</h4>
    {r.wafer_full&&r.wafer[flux]?.edge_exclusion_m>0&&<label className="fullWafer"><input type="checkbox" checked={all} onChange={e=>setAll(e.target.checked)}/>全面</label>}
   </div>
   <select className="full" value={wafers.includes(flux)?flux:""} aria-label="評価する粒子種" onChange={e=>setFlux(e.target.value)}>
    {!wafers.includes(flux)&&<option value="" disabled>—</option>}
    {wafers.map(k=><option key={k} value={k}>{waferLabel(k,r)}{k.endsWith("_flux")?"フラックス":""}</option>)}
   </select>
   <div className="metrics">
    <div title="面積加重標準偏差 / 平均"><small>変動係数 CV</small><b>{u?pc(u.cv):"—"}</b></div>
    <div title="(最大 − 最小) / (最大 + 最小)"><small>不均一度</small><b>{u?pc(u.nonuniformity):"—"}</b></div>
   </div>
   <div className="values"><div className="row">{flux.endsWith("_flux")?"平均束":"平均値"}<b>{u?fmt(u.mean,4)+" "+waferUnit(flux,r):"—"}</b></div>
    {u&&<div className="row">端部除外<b>{fmt(u.edge_exclusion_m*1000)} mm</b></div>}
    {!u&&<small className="note">この量の均一性指標は保存されていません。下段のウェハ分布で径方向分布を確認できます。</small>}
    {r.ring?.[flux]&&<div className="row">リング平均束<b>{fmt(r.ring[flux].mean,4)} m⁻² s⁻¹</b></div>}
    {r.stats.ring_ion_fraction!=null&&<div className="row">リングのイオン捕集率<b>{pc(r.stats.ring_ion_fraction)}</b></div>}</div>
  </section>}
 </>
}
// Volume averages of every species with a <key>_avg statistic.
export function SpeciesAverages({s,r}:{s:Stats|undefined,r:Omit<Summary,"mesh">|null}){
 const ions=s?speciesAverages(s):[]
 return <>
  {s&&ions.length>0&&<section className="rightSection" aria-label="粒子種の体積平均">
   <h4><Atom/>粒子種の体積平均</h4>
   <div className="values">{ions.map(k=><div key={k} className="row" title={k+"_avg"}>{fieldMeta(r,k)?.label??formula(k)}<b>{fmt(s[k+"_avg"],4)} m⁻³</b></div>)}</div>
  </section>}
 </>
}
// Labelled physical quantities and the link to the full metrics dialog.
export function PhysicalMetrics({s,open}:{s:Stats|undefined,open:(x:string)=>void}){
 return <>
  {s&&<section className="rightSection">
   <h4><Activity/>物理量</h4>
   <div className="values">{Object.entries(metrics).map(([k,title])=>s[k]!=null&&<div key={k} className="row">{title}<b>{fmt(s[k]*(k==="sheath_width"?1000:1),4)} {labels[k]}</b></div>)}</div>
   <button className="link" onClick={()=>open("metrics")}>全指標・モデル情報<ArrowRight/></button>
  </section>}
 </>
}
