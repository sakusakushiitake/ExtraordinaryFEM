import {useState,useEffect,useRef} from "react"
import {Activity,ArrowRight,Atom,CheckCircle2,ChevronRight,Clock3,Info,Layers,RotateCw,ShieldAlert,Target,TriangleAlert,Zap} from "lucide-react"
import {StudyTable} from "./StudyTable"
import {Power} from "./Power"
import {RotationDiagnostics} from "./Rotation"
import {Distribution} from "./Distribution"
import {LauncherPanel,type LauncherUI} from "./LauncherPanel"
import {EdgePanel,type Edge} from "./EdgePanel"
import {SpectrumPanel,type SweepUI} from "./SpectrumPanel"
import {WaveComparison,type WaveComparisonResult} from "./WaveComparison"
import {LocalPhysics,type LocalStudy} from "./LocalPhysics"
import {PulsePanel} from "./PulsePanel"
import {MixturePanel,type MixtureResult} from "./MixturePanel"
import {FeedMap} from "./FeedMap"
import {TwoPort} from "./TwoPort"
import {SwarmResults,type Swarm} from "./Swarm"
import {Resonance} from "./Resonance"
import {PhaseMap} from "./PhaseMap"
import {Probe,ProbeProps} from "./Probe"
import {Chart,Trace} from "./Chart"
import {Result,Job,Study,fmt,pc,precise,ratioPc,R1_OPTIONS,BLOCKING_NAMES,RATE_SERIES,decisionStages,species,stateNames,finalStates,hasNode,formula,waferKeys,waferLabel,waferUnit,fieldMeta,type Summary} from "./types"
type DetailsProps={compareRotation?:()=>void,showField?:(k:string)=>void,r:Omit<Summary,"mesh">|null,job:Job|null,flux:string,setFlux:(x:string)=>void,open:(x:string)=>void}
const metrics:Record<string,string>={phase_mixing_W:"位相混合による加熱",collisional_mw_W:"マイクロ波の衝突加熱",pressure_iterations:"圧力補正の反復回数",wave_nodes:"電磁場節点",wave_transfer_error:"格子間の電力誤差",wave_modulation_max:"最大電子密度変調率",pressure_coarse_fraction:"縦波の解像不足の吸収割合",pressure_redistribution_W:"圧力による再分配",rf_amplitude:"電源振幅",ion_arrival_m2s:"駆動側 Ar⁺ 束",rf_impedance_re:"負荷抵抗",rf_impedance_im:"リアクタンス",rf_current_error:"両電極の電流誤差",rf_ion_balance:"イオン収支誤差",rf_electron_balance:"電子収支誤差",vibration_T_avg:"平均振動温度",vibration_T_max:"最高振動温度",vibration_input_W:"振動励起への電力",superelastic_W:"超弾性衝突で回収",vibration_wall_W:"壁への振動損失",vibration_error:"振動収支の相対誤差",ion_momentum_residual:"イオン運動量残差",ion_advection_fraction:"慣性項の相対寄与",ion_kinetic_out_W:"イオン運動エネルギー流出",element_error:"元素収支の相対誤差",element_local_error:"元素の局所残差",rate_grid_outside:"係数範囲外の電子割合",pic_ni_max:"最大イオン密度",pic_current_density_peak:"基本波電流密度",pic_ion_energy_ev:"イオン到着エネルギー",pic_ion_flux:"イオン入射束",pic_population_drift:"平均期間の密度変化",pic_omega_dt:"ωₚ Δt",pic_dz_over_debye:"Δz / λᴅ",mc_Te:"軌道平均電子温度",mc_rf_work_W:"軌道の電磁仕事",mc_power_se:"電力標準誤差",hybrid_error:"粒子・流体残差",ion_mean_ev:"到着エネルギー",ion_se_ev:"標準誤差",ion_mean_angle_deg:"平均入射角",ion_impact_power:"衝撃熱入力",terminal_power:"電極への供給",ballast_power:"直列抵抗損失",surface_density:"表面波固有密度",resonance_hz:"共振周波数",current_divergence:"電流連続残差",poisson_error:"Poisson 残差",dc_bias:"DC 自己バイアス",bias_power:"RF 電力",bias_voltage_fundamental:"RF 電圧振幅",bias_current_rms:"RF 電流実効値",bias_external_loss:"外部回路損失",bias_voltage_thd:"電圧ひずみ率",bias_current_thd:"電流ひずみ率",sheath_width:"推定シース幅",ne_avg:"平均電子密度",Te_volume_average:"平均電子温度",Tg_max:"最高ガス温度",electric_energy:"静電エネルギー",magnetic_energy:"磁気エネルギー",current:"端子電流",bulk_loss:"バルク損失",float_voltage:"浮遊電位",s11_re:"Re(S₁₁)",s11_im:"Im(S₁₁)"}
const labels:Record<string,string>={phase_mixing_W:"W",collisional_mw_W:"W",pressure_redistribution_W:"W",rf_amplitude:"V",ion_arrival_m2s:"m⁻² s⁻¹",rf_impedance_re:"Ω",rf_impedance_im:"Ω",vibration_T_avg:"K",vibration_T_max:"K",vibration_input_W:"W",superelastic_W:"W",vibration_wall_W:"W",ion_kinetic_out_W:"W",pic_ni_max:"m⁻³",pic_current_density_peak:"A/m²",pic_ion_energy_ev:"eV",pic_ion_flux:"m⁻² s⁻¹",mc_Te:"eV",mc_rf_work_W:"W",mc_power_se:"W",ion_mean_ev:"eV",ion_se_ev:"eV",ion_mean_angle_deg:"°",ion_impact_power:"W",terminal_power:"W",ballast_power:"W",surface_density:"m⁻³",resonance_hz:"Hz",dc_bias:"V",bias_power:"W",bias_voltage_fundamental:"V",bias_current_rms:"A",bias_external_loss:"W",ne_avg:"m⁻³",Te_volume_average:"eV",Tg_max:"K",electric_energy:"J",magnetic_energy:"J",current:"A",bulk_loss:"W",float_voltage:"V",sheath_width:"mm"}
// Species volume averages (<key>_avg statistics) of any mechanism, charged first.
function speciesAverages(s:Record<string,number>){
 const rank=(k:string)=>k.endsWith("_minus")?1:k.endsWith("_plus")||k.endsWith("_2plus")?0:2
 return Object.keys(s).filter(k=>k.endsWith("_avg")&&k!=="ne_avg"&&!!formula(k.slice(0,-4))).map(k=>k.slice(0,-4))
  .sort((a,b)=>rank(a)-rank(b)||a.localeCompare(b))
}
const dischargeNames:Record<string,string>={sustained:"放電維持",extinct:"消炎",not_converged:"未収束",closure_invalid:"閉包条件が不成立"}
type Stage={Tminus_K?:number,iterations?:number,converged?:boolean}
// Electronegative plasma (GeneralPlasma) and C2 EEDF moment-cache statistics.
// Only the solver's own numbers are shown; no independent judgement is made here.
function PlasmaDiagnostics({s,meta}:{s:Record<string,number>,meta:Record<string,any>}){
 const negative=s.alpha_0!=null||s.alpha_inventory!=null
 const c2=s.witness_error!=null||s.moment_reconstruction_error!=null||s.c2_peak_bytes!=null
 const currents=["ground_current_A","dielectric_current_A","positive_current_A","wall_O2_recombined_s"].some(k=>s[k]!=null)
 const stages:Stage[]=Array.isArray(meta.continuation_stages)?meta.continuation_stages:[]
 if(!negative&&!c2&&!currents&&!meta.discharge_state)return null
 const ladder=new Set(stages.map(x=>x.Tminus_K)).size>1
 const row=(k:string,title:string,value:string,hint?:string)=>s[k]!=null&&<div className="row" key={k} title={hint||k}>{title}<b>{value}</b></div>
 return <section className="rightSection plasmaDiagnostics" aria-label="電気陰性プラズマの診断">
  <h4><Atom/>{negative?"電気陰性度・放電状態":"放電状態・反応"}</h4>
  <div className="values">
   {meta.discharge_state&&<div className="row" title="discharge_state">放電状態<b>{dischargeNames[meta.discharge_state]??meta.discharge_state}</b></div>}
    {row("penning_electron_source_fraction","電子生成のうち Penning 電離",pc(s.penning_electron_source_fraction))}
    {row("He2_plus_avg","He₂⁺ 平均密度",fmt(s.He2_plus_avg,4)+" m⁻³")}
    {row("He_meta_avg","He 準安定種の平均密度",fmt(s.He_meta_avg,4)+" m⁻³")}
    {row("H2_excited_fraction","H₂(v=1,2) の割合",pc(s.H2_excited_fraction))}
    {row("H_minus_avg","H⁻ 平均密度",fmt(s.H_minus_avg,4)+" m⁻³")}
    {row("negative_balance_error","負イオン収支差",pc(s.negative_balance_error))}
   {stages.length>0&&<div className="row" title={"continuation_stages: "+stages.map(x=>"T₋ "+fmt(x.Tminus_K)+" K · "+x.iterations+" 反復"+(x.converged?"":" (未収束)")).join(" / ")}>継続段数<b>{stages.length} 段{ladder?" · 温度ラダー使用":""}</b></div>}
   {negative&&<>
    {row("alpha_0","α 中心",fmt(s.alpha_0,4),"alpha_0 · 中心軸の n₋/nₑ")}
    {row("alpha_inventory","α 在庫比",fmt(s.alpha_inventory,4),"alpha_inventory · 体積積分した n₋ / nₑ")}
    {row("alpha_local_avg","α 局所平均",fmt(s.alpha_local_avg,4),"alpha_local_avg · 局所 α の体積平均")}
    {row("alpha_s","αₛ 壁面平均",fmt(s.alpha_s,4),"alpha_s · シース端（境界節点）の平均")}
    {row("alpha_s_max","αₛ 壁面最大",fmt(s.alpha_s_max,4),"alpha_s_max · 1 以上では electronegative_edge の注意が付きます")}
    {row("front_position","前線位置",s.front_detected===0?"未検出":fmt(s.front_position*1000,4)+" mm","front_position · 負イオン前線")}
    <small className="note">αₛ・シース電圧降下は境界節点のみの量のため、断面のカラーマップには表示しません。</small>
   </>}
  </div>
  {c2&&<><h4>C2 EEDF キャッシュ精度</h4><div className="values">
   {row("witness_error","検証点の誤差",pc(s.witness_error),"witness_error · 直接計算との最大相対差")}
   {row("moment_reconstruction_error","モーメント再構成誤差",fmt(s.moment_reconstruction_error,3),"moment_reconstruction_error")}
   {row("eedf_norm_error","EEDF 規格化誤差",fmt(s.eedf_norm_error,3),"eedf_norm_error")}
   {row("c2_peak_bytes","キャッシュ最大メモリ",fmt(s.c2_peak_bytes/1048576,4)+" MiB","c2_peak_bytes")}
  </div></>}
  {currents&&<><h4>電流・壁面収支</h4><div className="values">
   {row("positive_current_A","正イオン電流",fmt(s.positive_current_A,4)+" A","positive_current_A")}
   {row("ground_current_A","接地壁の正味電流",fmt(s.ground_current_A,3)+" A","ground_current_A")}
   {row("dielectric_current_A","誘電体の正味電流",fmt(s.dielectric_current_A,3)+" A","dielectric_current_A")}
   {row("wall_O2_recombined_s","壁面 O 再結合 → O₂",fmt(s.wall_O2_recombined_s,4)+" s⁻¹","wall_O2_recombined_s")}
  </div></>}
 </section>
}
type Deposition={mean_A_min?:number,mean_m_s?:number,cv?:number,area_m2?:number,integral_atoms_s?:number,underflow?:boolean,edge_exclusion?:number}
type SiLedger={nominal_limit_A_min?:number,actual_limit_A_min?:number,nominal?:number,actual?:number,inlet?:number,wafer?:number,
 gross_inlet?:number,backflow?:number,diffusion_excess?:number,eta_nominal?:number|null,eta_actual?:number|null,residual?:number,fractions?:Record<string,number>|null}
const fidelityNames:Record<string,string>={synthetic:"合成データ（設計適用外）",unvalidated:"未検証データ（設計適用外）",
 user_local_unvalidated:"利用者データ・未検証",literature_with_synthetic_remainders:"文献値＋合成の残り",
 measured_s_beta_with_model_branches:"測定 s・β＋モデル分岐",user_override_with_model_branches:"利用者指定 s・β＋モデル分岐",
 literature_with_explicit_proxies:"文献値＋明示した代理値",mapped_axisymmetric_surrogate:"軸対称の写像近似"}
// Fidelity axes reported separately by the solver (never merged into one grade).
const fidelityAxes:[string,string][]=[["electron_collision_fidelity","電子衝突"],["heavy_chemistry_fidelity","重粒子反応"],
 ["surface_kinetics_fidelity","表面反応"],["transport_fidelity","中性輸送"],["geometry_fidelity","形状"],["validation_level","検証水準"]]
// Split certification of a CoupledDriver result (silane.decisions): each flag is shown on its own.
const certification:[string,string,string][]=[
 ["stationary_residual_passed","定常残差","非線形残差・運動量・連続の式と電力収支が基準内"],
 ["element_balance_passed","元素収支","Ar・Si・H の局所・全体収支と入口流束の照合"],
 ["strict_utilization_passed","Si 利用率の厳密上限","0 ≤ ウェハ Si ≤ 実 Si 流入 を残差の補正なしで満たす"],
 ["utilization_bound_resolved","上限の分解能","上限までの距離が局所元素残差より大きい"]]
// Si atoms leaving the gas: deposited film, chamber walls, pump, surface storage.
const siSinks:[string,string,string][]=[["wafer","ウェハ","#2f6fdc"],["chamber","チャンバー壁・窓","#e0a03a"],["exhaust","排気","#8f7bd6"],["storage","表面吸着の蓄積","#4fb3c8"]]
const num=(x:unknown)=>typeof x==="number"&&Number.isFinite(x)?x:undefined
const yesNo=(x:unknown,yes="あり",no="なし")=>x==null?"—":x?yes:no
const CERT_STATES:[string,string][]=[["passed","合格"],["failed","不合格"],["not_evaluated","未評価"],["error","評価エラー"]]
// Independent certification checks (metadata.certification_status): counts per state and
// every check that did not pass. not_evaluated (missing evidence) is neither pass nor fail.
function CertificationSummary({meta,codes}:{meta:Record<string,any>,codes:Set<string>}){
 const status=meta.certification_status
 if(!status||typeof status!=="object")return null
 const entries=Object.entries(status as Record<string,string>)
 const count=(k:string)=>entries.filter(([,v])=>v===k).length
 const open=entries.filter(([,v])=>v!=="passed").sort(([a],[b])=>a.localeCompare(b))
 return <div className="values pecvdCertification" aria-label="独立認証チェックの集計">
  <div className="row" title={"certification_status · "+entries.length+" 件の独立チェック"}>認証チェック<b>{CERT_STATES.map(([k,t])=>t+" "+count(k)).join(" · ")}</b></div>
  {open.map(([k,v])=><div className="row pecvdAlertRow" key={k} title={"certification_status."+k+" = "+v}>{BLOCKING_NAMES[k]??k}<b>{CERT_STATES.find(([x])=>x===v)?.[1]??v}</b></div>)}
  {codes.has("witness_unavailable")&&<div className="row pecvdAlertRow" data-witness="unavailable" title="witness_unavailable · 最終段の直接照合がない（未評価）。照合精度の不合格 rate_cache_accuracy とは別です">電子衝突モーメントの直接照合<b>未実施（witness_unavailable）</b></div>}
  {codes.has("rate_cache_accuracy")&&<div className="row pecvdAlertRow" data-witness="failed" title="rate_cache_accuracy · 直接照合または再構築精度が基準外（不合格）">電子衝突モーメントの照合精度<b>基準外（rate_cache_accuracy）</b></div>}
 </div>
}
// PECVD deposition, Si element ledger and the C4b-2/2.1 R1 operating contract.
// Every number comes from the solver (metadata, stats, assessment); nothing is
// recomputed from nodal values here. Invalid operating points (fixed mole
// fraction inlet, backflow, utilization above the actual Si supply) are shown at
// the top and never rounded away: ratios near or above 100 % keep 8 decimals.
function PecvdPanel({r}:{r:Omit<Summary,"mesh">}){
 const meta=r.metadata||{},s=r.stats||{},a=(r.assessment||{}) as Record<string,any>
 const dep=(meta.wafer_deposition||{}) as {full?:Deposition,edge_excluded?:Deposition}
 const si=(meta.ledger?.Si||{}) as SiLedger
 const full=dep.full,cut=dep.edge_excluded,frac=si.fractions||{}
 const partners:string[]=Array.isArray(meta.active_collision_partners)?meta.active_collision_partners:[]
 // Neutral species solved in the gas (denominator of the active partners).
 const neutrals=Object.keys(r.fields.nodes).filter(k=>k!=="ne"&&!!formula(k)&&!/_(plus|minus|2plus)$/.test(k))
 const fidelity=meta.data_fidelity as string|undefined
 const total=siSinks.reduce((a,[k])=>a+Math.max(0,frac[k]||0),0)
 const A=(x?:number|null)=>x==null?"—":fmt(x,4)+" Å/min"
 const flag=(k:string)=>(k in a?a[k]:meta[k]) as boolean|undefined
 const decided="operating_point_valid" in a||"operating_point_valid" in meta
 // research_only: a sensitivity / research setting is never a normal operating point.
 const research=flag("research_only")===true
 const valid=!research&&flag("operating_point_valid")===true
 const reasons:string[]=(a.blocking_reasons??meta.blocking_reasons??[]) as string[]
 const limits:string[]=(a.model_limitations??meta.model_limitations??[]) as string[]
 const eff=(meta.effective_parameters||{}) as Record<string,any>
 const audit=(meta.r1_audit||{}) as Record<string,any>
 const qssa=audit.h2_plus_qssa as Record<string,any>|undefined
 const higher=audit.higher_silane as Record<string,any>|undefined
 const formation=(meta.formation_audit||{}) as Record<string,any>
 const grouped=Object.entries((formation.grouped_W||{}) as Record<string,number|null>).filter(([,v])=>v!=null)
 const stages=decisionStages(a,meta)
 const codes=new Set((r.warnings||[]).map(w=>w.code))
 const film=(meta.film||{}) as Record<string,any>
 const hydrogenated=((dep as Record<string,any>).a_Si_H?.full||{}) as Deposition
 const filmH=num(film.hydrogen_atomic_fraction)
 const library=(meta.collision_library||{}) as Record<string,any>
 // H₂⁺: explicit transport (a transported charged species) or local QSSA.
 const explicit=eff.h2_plus_model==="explicit"||qssa?.intermediate_transported===true
 const production=num(qssa?.production_s),wallLoss=num(qssa?.wall_s)
 const thermalized=num(formation.thermalized_W),remaining=num(formation.remaining_unassigned_W)
 const heatFraction=num(eff.electron_heat_fraction)??num(formation.transfer_fraction)
 const heated=(thermalized!=null&&thermalized>0)||(heatFraction!=null&&heatFraction>0)
 const etaN=num(si.eta_nominal),etaA=num(si.eta_actual)
 const utilization=num(frac.wafer)??etaA
 const over=(x?:number)=>x!=null&&x>1
 const inlet=num(s.inlet_kg_s),back=num(s.backflow_kg_s)
 const ratio=inlet&&back!=null?back/inlet:undefined
 const mismatch=!!(s.feed_flux_mismatch||meta.feed_flux_mismatch)
 const excess=(x:number|undefined,basis:string,key:string)=>x!=null&&x>1?<div className="row pecvdAlertRow" data-overdraw={key} title={key+" − 1 · ウェハ Si が"+basis+"を超えた割合"}>{basis}の超過（overdraw）<b>+{((x-1)*100).toExponential(3)} %</b></div>:null
 return <section className="rightSection pecvdPanel" aria-label="PECVD 成膜・Si 元素収支">
  <h4><Layers/>PECVD 成膜・Si 元素収支</h4>
   {meta.deposition_prediction===false&&<p className="pecvdResearchText">SiH₄ の SWP 数値試験です。以下の堆積速度と表面量を実機の膜厚予測には使えません。</p>}
  <div className={"pecvdDecision "+(valid?"pecvdValid":research?"pecvdResearch":"pecvdInvalid")} role="status" aria-label="運転点の判定"
   title="operating_point_valid · ソルバーの判定（silane.decisions）。数値収束とは独立です">
   <div className="row"><span>運転点</span><b data-operating={valid?"valid":research?"research":"invalid"}>{!decided?"判定情報なし（通常運転対象外）":research?"研究・感度設定（通常運転対象外）":valid?"通常運転有効":"通常運転対象外"}</b></div>
   {reasons.length>0&&<ul className="pecvdReasons" aria-label="通常運転の阻害要因">{reasons.map(k=><li key={k} title={k}>{BLOCKING_NAMES[k]??k}<code>{k}</code></li>)}</ul>}
   {limits.length>0&&<small className="pecvdLimits" title={limits.join("\n")}>モデルの限界: {limits.join(", ")}</small>}
  </div>
  {stages.length>0&&<div className="values pecvdStages" aria-label="5 段階の判定">
   {stages.map(x=><div className="row" key={x.key} data-stage={x.key} title={x.hint}>{x.label}<b className={x.value==null?"":x.value===x.good?"pecvdPass":x.key==="research_only"?"pecvdResearchText":"pecvdFail"}>{x.value==null?"—":x.value===x.good?x.pass:x.miss}</b></div>)}
  </div>}
  <CertificationSummary meta={meta} codes={codes}/>
  <div className="values pecvdFlags" aria-label="分割した認証">
   {certification.map(([k,t,hint])=><div className="row" key={k} title={k+" · "+hint}>{t}<b className={flag(k)===true?"pecvdPass":"pecvdFail"}>{flag(k)==null?"—":flag(k)?"合格":"不合格"}</b></div>)}
  </div>
  <div className="pecvdNotice" role="note" aria-label="データの適用範囲">
   <ShieldAlert/>
   <div>
    <div className="row" title={"data_fidelity: "+(fidelity??"—")}>データ品質<b>{fidelity?fidelityNames[fidelity]??fidelity:"—"}</b></div>
    {fidelityAxes.map(([k,t])=>meta[k]!=null&&<div className="row" key={k} title={k+": "+meta[k]}>{t}<b>{fidelityNames[meta[k]]??String(meta[k])}</b></div>)}
    {meta.thermochemistry_complete!=null&&<div className="row" title="thermochemistry_complete">熱化学データ<b>{meta.thermochemistry_complete?"完全":"不完全"}</b></div>}
    {library.dataset_id&&<div className="row" data-collision={String(library.dataset_id)} title={"collision_library · sha256 "+(typeof library.sha256==="string"?library.sha256.slice(0,12):"—")+(library.hybrid?" · hybrid（代理値を含む）":"")}>電子衝突データ<b>{String(library.dataset_id)}@{String(library.version??"—")}{eff.collision_dataset_id?" · 登録済み":""}{library.hybrid?" · hybrid":""}</b></div>}
    {partners.length>0&&<div className="row" title={"active_collision_partners: "+partners.map(k=>formula(k)??k).join(", ")}>電子衝突の相手種<b>{partners.length}{neutrals.length?" / "+neutrals.length:""} 種</b></div>}
    {Array.isArray(meta.excluded_reactions)&&meta.excluded_reactions.length>0&&<div className="row" title={meta.excluded_reactions.join("\n")}>対象外の反応群<b>{meta.excluded_reactions.length} 件</b></div>}
   </div>
  </div>
  <div className="metrics">
   <div title="wafer_deposition.full.mean_A_min · 面積平均"><small>平均堆積速度（全面）</small><b>{full?.mean_A_min!=null?fmt(full.mean_A_min,4):"—"} <em>Å/min</em></b></div>
   <div title="ledger.Si.fractions.wafer · ウェハに堆積した Si / 実 Si 流入"><small>Si 利用率</small><b className={over(utilization)?"pecvdOver":""}>{utilization!=null?(utilization*100).toFixed(precise(utilization)?8:2):"—"} <em>%</em></b></div>
  </div>
  <div className="values">
   {full&&<div className="row" title="wafer_deposition.full.cv">全面 CV<b>{full.cv!=null?pc(full.cv):"—"}</b></div>}
   {cut&&<div className="row" title="wafer_deposition.edge_excluded.mean_A_min">端部除外 平均{cut.edge_exclusion!=null?" ("+fmt(cut.edge_exclusion*1000)+" mm)":""}<b>{A(cut.mean_A_min)}</b></div>}
   {cut&&<div className="row" title="wafer_deposition.edge_excluded.cv">端部除外 CV<b>{cut.cv!=null?pc(cut.cv):"—"}</b></div>}
   {(full?.underflow||cut?.underflow)&&<small className="note">堆積速度が表示精度を下回る領域があります（underflow）。</small>}
  </div>
  {filmH!=null&&filmH>0&&<><h4>膜厚の換算（仮定した膜組成）</h4><div className="values pecvdFilm" aria-label="膜厚の換算">
   <div className="row" title={"wafer_deposition.full.mean_A_min · 純 Si 換算（film_density "+fmt(num(film.pure_density),4)+" kg/m³）"}>純 Si 換算 平均堆積速度<b>{A(full?.mean_A_min)}</b></div>
   <div className="row" data-film="a_Si_H" title="wafer_deposition.a_Si_H.full.mean_A_min · 指定した膜中 H 比率と a-Si:H 密度による換算">a-Si:H 換算 平均成膜速度<b>{A(hydrogenated.mean_A_min??num(s.a_Si_H_A_min))}</b></div>
   <div className="row" title="film.hydrogen_atomic_fraction · film.hydrogenated_density（入力した仮定値）">仮定した膜中 H・密度<b>H {fmt(filmH*100,3)} at.% · {fmt(num(film.hydrogenated_density),4)} kg/m³</b></div>
   <small className="note">膜中 H 比率と a-Si:H 密度は入力した仮定値で、予測した膜組成（化学量論）ではありません。{meta.thickness_basis?" "+String(meta.thickness_basis):""}</small>
  </div></>}
  <h4>Si 供給と利用率</h4>
  <div className="values pecvdSupply">
   {si.nominal_limit_A_min!=null&&<div className="row" title="ledger.Si.nominal_limit_A_min · 公称 SiH₄ 供給が全てウェハに堆積した場合">公称 Si 供給上限<b>{A(si.nominal_limit_A_min)}</b></div>}
   {si.actual_limit_A_min!=null&&<div className="row" title="ledger.Si.actual_limit_A_min · 入口の実 Si 流入（拡散・逆流を含む）が全てウェハに堆積した場合">実 Si 流入換算上限<b>{A(si.actual_limit_A_min)}</b></div>}
   {"eta_nominal" in si&&<div className="row" title="ledger.Si.eta_nominal · ウェハ Si / 公称 Si 供給">公称利用率<b className={over(etaN)?"pecvdOver":""}>{ratioPc(etaN)}</b></div>}
   {"eta_actual" in si&&<div className="row" title="ledger.Si.eta_actual · ウェハ Si / 実 Si 流入">実利用率<b className={over(etaA)?"pecvdOver":""}>{ratioPc(etaA)}</b></div>}
   {excess(etaA,"実 Si 流入","eta_actual")}{excess(etaN,"公称供給","eta_nominal")}
   <div className={"row"+(mismatch?" pecvdAlertRow":"")} title="feed_flux_mismatch · Si_nominal_deviation = |実 − 公称| / 公称">入口流束の不一致<b>{mismatch?"あり":"なし"}{s.Si_nominal_deviation!=null?" · 偏差 "+fmt(s.Si_nominal_deviation,4):""}</b></div>
   {si.diffusion_excess!=null&&si.diffusion_excess!==0&&<div className="row" title="ledger.Si.diffusion_excess · 実 − 公称 Si 流入 [atoms/s]">実 − 公称 Si 流入<b>{fmt(si.diffusion_excess,4)} s⁻¹</b></div>}
  </div>
  {total>0&&<><h4>Si の行き先</h4>
   <div className="powerBar siBar" aria-label="Si の行き先の内訳">{siSinks.map(([k,t,color])=><span title={t+" "+pc(frac[k]||0)} key={k} style={{backgroundColor:color,width:Math.max(0,frac[k]||0)/total*100+"%"}}/>)}</div>
   <div className="values">{siSinks.map(([k,t,color])=>frac[k]!=null&&<div className="row" key={k} title={"ledger.Si.fractions."+k}><span><i style={{background:color}}/>{t}</span><b>{pc(frac[k])}</b></div>)}
    {si.residual!=null&&<div className="row" title="ledger.Si.residual">Si 収支残差<b>{fmt(si.residual,2)}</b></div>}</div></>}
  <h4>入口・排気と境界条件</h4>
  <div className="values pecvdFlow">
   {meta.chemistry_profile&&<div className="row" title="chemistry_profile">反応系<b>{R1_OPTIONS.chemistry_profile[meta.chemistry_profile]??meta.chemistry_profile}</b></div>}
   {meta.inlet_bc&&<div className={"row"+(meta.inlet_bc==="fixed_mole_fraction"?" pecvdAlertRow":"")} title="inlet_bc">入口条件<b>{R1_OPTIONS.inlet_bc[meta.inlet_bc]??meta.inlet_bc}</b></div>}
   {meta.deposition_wall&&<div className="row" title="deposition_wall">成膜する境界<b>{R1_OPTIONS.deposition_wall[meta.deposition_wall]??meta.deposition_wall}</b></div>}
   {eff.outlet_backflow_policy&&<div className="row" title="outlet_backflow_policy">出口逆流の扱い<b>{R1_OPTIONS.outlet_backflow_policy[eff.outlet_backflow_policy]??eff.outlet_backflow_policy}</b></div>}
   {ratio!=null&&<div className={"row"+(back?" pecvdAlertRow":"")} title="backflow_kg_s / inlet_kg_s">排気逆流比<b>{ratio===0?"0":fmt(ratio,4)}</b></div>}
   {s.inlet_backflow!=null&&<div className={"row"+(s.inlet_backflow?" pecvdAlertRow":"")} title={"inlet_backflow · 逆流 "+fmt(s.inlet_reverse,3)+" kg/s"}>入口の逆流<b>{yesNo(s.inlet_backflow)}</b></div>}
   {s.outlet_backflow!=null&&<div className={"row"+(s.outlet_backflow?" pecvdAlertRow":"")} title={"outlet_backflow · 逆流 "+fmt(s.exhaust_reverse,3)+" kg/s"}>出口の逆流<b>{yesNo(s.outlet_backflow)}</b></div>}
   {s.gas_re!=null&&<div className="row" title="gas_re · max ρ|u| gap / μ">最大 Re（ギャップ基準）<b>{fmt(s.gas_re,3)}</b></div>}
   {s.Kn_inlet_max!=null&&<div className="row" title="Kn_inlet_max">最大 Kn（入口高さ基準）<b>{fmt(s.Kn_inlet_max,3)}</b></div>}
   {s.element_local_error!=null&&<div className="row" title="element_local_error · 局所元素残差 / 入口交換量">局所元素残差<b>{fmt(s.element_local_error,3)}</b></div>}
  </div>
  {qssa&&explicit&&<><h4>H₂⁺ 明示輸送</h4><div className="values pecvdQssa pecvdH2Explicit">
   <div className="row" data-h2-model="explicit" title="h2_plus_model=explicit · H₂⁺ を荷電種として輸送（壁面損失を含む）">使用モデル<b>H₂⁺ 明示輸送</b></div>
   <div className="row" title="r1_audit.h2_plus_qssa.wall_s / production_s · 生成した H₂⁺ のうち壁で失われる割合">壁面損失割合<b>{production&&wallLoss!=null?pc(wallLoss/production):"—"}</b></div>
   <div className="row" title="r1_audit.h2_plus_qssa.relative_balance · 生成 − (H₃⁺ + SiH₃⁺ + 相互 + 壁) の相対誤差">H₂⁺ 収支誤差<b>{fmt(num(qssa.relative_balance),3)}</b></div>
   <div className="row" title="r1_audit.h2_plus_qssa.valid · 参考: 局所 QSSA で近似した場合の妥当性（反応長 / 分解長 < 0.1）。明示輸送の結果には影響しません">QSSA 近似の適用性（参考）<b>{qssa.valid==null?"未評価":qssa.valid?"適用可":"不適用"}</b></div>
   {qssa.ratio_max!=null&&<div className="row" title="r1_audit.h2_plus_qssa.ratio_max · 参考指標">反応長比の最大値（参考）<b>{fmt(qssa.ratio_max,3)}</b></div>}
  </div></>}
  {qssa&&!explicit&&<><h4>H₂⁺ 局所 QSSA</h4><div className="values pecvdQssa">
   <div className={"row"+(qssa.valid===false?" pecvdAlertRow":"")} title="r1_audit.h2_plus_qssa.valid · 反応長 / 分解長 < 0.1">QSSA の妥当性<b>{qssa.valid==null?"未評価":qssa.valid?"有効":"無効（明示輸送が必要）"}</b></div>
   {qssa.ratio_max!=null&&<div className="row" title="r1_audit.h2_plus_qssa.ratio_max">反応長比の最大値<b>{fmt(qssa.ratio_max,3)}</b></div>}
   {qssa.source_weighted_violation!=null&&<div className="row" title="r1_audit.h2_plus_qssa.source_weighted_violation · 基準外の生成率の割合">基準外の生成率割合<b>{pc(qssa.source_weighted_violation)}</b></div>}
  </div></>}
  {higher&&<><h4>高次シラン（個別の指標）</h4><div className="values pecvdHigher">
   <div className="row" title="r1_audit.higher_silane.Si2H6_exhaust_Si_fraction · 2 × Si₂H₆ 排気 / 実 Si 流入">Si₂H₆ 排気の Si 割合<b>{higher.Si2H6_exhaust_Si_fraction==null?"—":pc(higher.Si2H6_exhaust_Si_fraction)}</b></div>
   <div className="row" title="r1_audit.higher_silane.omitted_insertion_propensity_ratio · 3 × 未解像挿入 / 実 Si 流入">未解像挿入の傾向比<b>{fmt(higher.omitted_insertion_propensity_ratio,3)}</b></div>
   <div className="row" title="r1_audit.higher_silane.omitted_insertion_to_SiH2_loss_ratio">未解像挿入 / SiH₂ 消失<b>{fmt(higher.omitted_insertion_to_SiH2_loss_ratio,3)}</b></div>
   <div className="row" title="r1_audit.higher_silane.pair_wall_fraction · Si₂H₆ 生成のうち壁面 SiH₃ 対再結合の割合">壁面対再結合の割合<b>{higher.pair_wall_fraction==null?"—":pc(higher.pair_wall_fraction)}</b></div>
   {higher.higher_silane_model_incomplete&&<small className="note">しきい値 {pc(higher.threshold_fraction)} を超える指標があります（higher_silane_outflow）。</small>}
  </div>
  <div className="values pecvdHigherFormation" aria-label="未解像の高次シラン生成">
   {higher.omitted_Si2H5_s!==undefined&&<div className="row" title="r1_audit.higher_silane.omitted_Si2H5_s · H + Si₂H₆ → Si₂H₅ の総反応率（PDE には加えない）">未解像 Si₂H₅ 生成率<b>{fmt(num(higher.omitted_Si2H5_s),4)} s⁻¹</b></div>}
   {higher.omitted_Si3H8_s!==undefined&&<div className="row" title="r1_audit.higher_silane.omitted_Si3H8_s · SiH₂ + Si₂H₆ → Si₃H₈ の総反応率（PDE には加えない）">未解像 Si₃H₈ 生成率<b>{fmt(num(higher.omitted_Si3H8_s),4)} s⁻¹</b></div>}
   {higher.propensity_to_formation!==undefined&&<div className="row" title="r1_audit.higher_silane.propensity_to_formation · (Si₂H₅ + Si₃H₈ 生成) / Si₂H₆ 生成">未解像生成 / Si₂H₆ 生成<b>{higher.propensity_to_formation==null?"—":fmt(higher.propensity_to_formation,3)}</b></div>}
   {higher.disilane_balance_relative!==undefined&&<div className="row" title="r1_audit.higher_silane.disilane_balance_relative · Si₂H₆ の入口 + 生成 − 消費 − 排気 の相対誤差">Si₂H₆ 収支の相対誤差<b>{fmt(num(higher.disilane_balance_relative),3)}</b></div>}
  </div></>}
  {(s.unassigned_energy_W!=null||formation.chemical_storage_W!=null)&&<><h4>電子エネルギー損失の内訳</h4><div className="values pecvdEnergy">
   {formation.gross_electronic_loss_W!=null&&<div className="row" title="formation_audit.gross_electronic_loss_W">電子の総非弾性損失<b>{fmt(formation.gross_electronic_loss_W,4)} W</b></div>}
   {formation.chemical_storage_W!=null&&<div className="row" title="formation_audit.chemical_storage_W · 298 K 生成エンタルピーで化学種に蓄えた分">化学エネルギーとして蓄積<b>{fmt(formation.chemical_storage_W,4)} W</b></div>}
   {s.unassigned_energy_W!=null&&!heated&&<div className="row" title="unassigned_energy_W · 励起・放射・壁・熱化への配分が未確定の損失（electron_heat_fraction = 0: 気体加熱には加えない）">行き先未確定の損失<b>{fmt(s.unassigned_energy_W,4)} W</b></div>}
   {s.unassigned_energy_W!=null&&heated&&<>
    <div className="row" title={"unassigned_energy_W · 配分が未確定の損失の総量。このうち electron_heat_fraction = "+fmt(heatFraction,3)+" を気体加熱へ移行"}>行き先未確定の損失（移行前の総量）<b>{fmt(s.unassigned_energy_W,4)} W</b></div>
    <div className="row" data-energy="thermalized" title={"formation_audit.thermalized_W · electron_heat_fraction = "+fmt(heatFraction,3)+" の分をガスのエネルギー式に加えた（感度設定）"}>気体加熱へ移行 (thermalized_W)<b>{fmt(thermalized,4)} W</b></div>
    <div className="row" data-energy="remaining" title="formation_audit.remaining_unassigned_W · 気体加熱へ移行した分を除いた、配分が未確定の残り">残余未確定損失 (remaining_unassigned_W)<b>{fmt(remaining,4)} W</b></div>
   </>}
   {grouped.map(([k,v])=><div className="row" key={k} title={"formation_audit.grouped_W."+k+" · 加算しない内訳の表示"}>{k.replace("_"," · ")}<b>{fmt(v as number,4)} W</b></div>)}
   {formation.audit_version&&<small className="note">監査版 {String(formation.audit_version)}{Array.isArray(formation.unmodeled)&&formation.unmodeled.length?" · 未モデル化: "+formation.unmodeled.join(", "):""}</small>}
  </div></>}
 </section>
}
// Solver-recorded execution contract (metadata.effective_parameters): every R1
// control as the backend actually used it, with null for inactive settings.
export function EffectiveParameters({meta}:{meta:Record<string,any>}){
 const eff=meta?.effective_parameters
 if(!eff||typeof eff!=="object")return null
 const scalar=Object.entries(eff as Record<string,any>).filter(([,v])=>v===null||typeof v!=="object")
 const nested=Object.entries(eff as Record<string,any>).filter(([,v])=>v!==null&&typeof v==="object")
 return <section className="effectiveParameters" aria-label="実効パラメータ">
  <h4>実効パラメータ（ソルバー記録 · effective_parameters）</h4>
  <p className="note">ソルバーが実際に使用した値です。null は無効な設定（例: r1_physical 以外の silyl_*、Chapman–Enskog 時の binary_diffusion）を表します。</p>
  <div className="values">{scalar.map(([k,v])=><div className="row" key={k}><span>{k}</span><b>{v===null?"null（無効）":typeof v==="number"?fmt(v,7):String(v)}</b></div>)}</div>
  {nested.map(([k,v])=><details key={k}><summary>{k}</summary><pre>{JSON.stringify(v,null,1)}</pre></details>)}
 </section>
}
export function Diagnostics({r,job,flux,setFlux,open,showField,compareRotation}:DetailsProps){
 const [all,setAll]=useState(false)
 const s=r?.stats,q=r?.convergence,u=all&&r?.wafer_full?r.wafer_full[flux]:r?.wafer[flux],warn=r?.warnings||[]
 const wafers=waferKeys(r),ions=s?speciesAverages(s):[]
 const running=job&&!finalStates.includes(job.state)
 const text=running?"計算中":!r?"未計算":q?.extinct?"消炎":q?.converged?"収束":"未収束"
 const power=[["absorbed","プラズマ吸収","#1c74e6"],["reflected","電源への戻り","#74bad8"],["transmitted","透過","#22a98c"],["conductor_loss","導体損失","#f4b556"],["dielectric_loss","誘電体損失","#9986d7"]]
 return <aside className="rightPanel">
  <section className="rightSection">
   <div className="row"><h3>解析結果</h3><span className={"tag "+(running?"blue":q?.converged?"green":"amber")}>{running?<RotateCw className="spin"/>:q?.converged?<CheckCircle2/>:<Info/>}{text}</span></div>
   {running&&<div className="running"><progress max={100}/><span>{job.progress?.iteration||0} 反復 · {job.elapsed.toFixed(1)} s</span></div>}
   {s&&q&&<><div className="infoRow"><span><Clock3/> {fmt(r.metadata.total_seconds)} s</span><span>{q.iterations} 反復</span><span>残差 {fmt(q.residual,2)}</span></div>
   {warn.length>0&&<button className="alert" onClick={()=>open("warnings")}><TriangleAlert/><span>適用範囲・注意事項 {warn.length} 件</span><ChevronRight/></button>}
   </>}
  </section>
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
   {r&&<RotationDiagnostics r={r} show={showField} compare={compareRotation}/>}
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
  {r&&(r.metadata?.wafer_deposition||r.metadata?.ledger?.Si)&&<PecvdPanel r={r}/>}
  {s&&r&&<PlasmaDiagnostics s={s} meta={r.metadata||{}}/>}
  {s&&ions.length>0&&<section className="rightSection" aria-label="粒子種の体積平均">
   <h4><Atom/>粒子種の体積平均</h4>
   <div className="values">{ions.map(k=><div key={k} className="row" title={k+"_avg"}>{fieldMeta(r,k)?.label??formula(k)}<b>{fmt(s[k+"_avg"],4)} m⁻³</b></div>)}</div>
  </section>}
  {s&&<section className="rightSection">
   <h4><Activity/>物理量</h4>
   <div className="values">{Object.entries(metrics).map(([k,title])=>s[k]!=null&&<div key={k} className="row">{title}<b>{fmt(s[k]*(k==="sheath_width"?1000:1),4)} {labels[k]}</b></div>)}</div>
   <button className="link" onClick={()=>open("metrics")}>全指標・モデル情報<ArrowRight/></button>
  </section>}
  {!s&&<div className="empty">計算後に結果を表示します</div>}
 </aside>
}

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
type MeshLevel={level:number,nodes:number,seconds:number,values?:Record<string,number|number[]>,changes?:Record<string,number>,convergence:{converged:boolean}}
type Front={iteration:number,height:number,predicted:number,residual:number,nodes:number,ion_flux:number,N_flux:number,dc_bias:number}
function SheathTable({r}:{r:Result}){
 const m=r.metadata.sheath_domain as {history:Front[],target:string,tolerance:number}
 return <div className="tableWrap refinement"><table><thead><tr>
  <th>反復</th><th>領域端 mm</th><th>{m.target==="mean"?"平均厚さ":"最大厚さ"} mm</th><th>相対差</th><th>節点</th><th>DC V</th><th>イオン束</th><th>N 束</th>
 </tr></thead><tbody>{m.history.map(a=><tr key={a.iteration}><td>{a.iteration}</td>
 <td>{fmt(a.height*1e3,4)}</td><td>{fmt(a.predicted*1e3,4)}</td><td>{fmt(a.residual*100,3)}%</td><td>{a.nodes}</td><td>{fmt(a.dc_bias,4)}</td>
 <td>{fmt(a.ion_flux,4)}</td><td>{fmt(a.N_flux,4)}</td></tr>)}</tbody></table></div>
}
function RefinementTable({r,open}:{r:Result,open:(level:number)=>void}){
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
  {active==="waves"&&res&&<div className="ledger waveLevels">
    {res.mode==="swp"&&<WaveComparison study={waveStudy} id={probe.id} which={probe.which} result={res} busy={busy} submit={submit} key={probe.id+"-"+probe.which}/>}
    <div className="flex waveActions">
    <label>追加の分割段数 <select aria-label="追加の分割段数" value={levels} onChange={e=>{L(+e.target.value);setPriority(Math.min(priority,+e.target.value))}}>{Array.from({length:9},(_,j)=><option key={j}>{j}</option>)}</select></label>
    <label>電子応答 <select aria-label="固定負荷の応答" value={closure} onChange={e=>CW(e.target.value)}>{Object.entries({keep:"元の設定",cold:"局所",thermal:"圧力 γ = 3",p4:"運動論 4 極",p8:"運動論 8 極",p10:"運動論 10 極"}).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
    {focusEnabled&&<label>終盤の縦波優先 <select aria-label="固定負荷で縦波を優先する段数" value={priority} onChange={e=>setPriority(+e.target.value)}>
     {Array.from({length:levels+1},(_,j)=><option value={j} key={j}>{j===0?"なし":j+" 段"}</option>)}</select></label>}
    <button disabled={busy} className="border" onClick={()=>submit("results/"+probe.id+"/wave"+(probe.which==null?"":"?case="+probe.which),{
      wave_pressure_levels:focusEnabled?priority:0,
      additional_levels:levels,...(closure==="keep"?{}:{wave_pressure:closure==="cold"?0:3,pressure_poles:closure.startsWith("p")?+closure.slice(1):0})
    })}>固定負荷で電磁場を開く</button>
    </div>
    <p>プラズマ分布を固定し、指定した電磁場格子で解きます。分割段数が 0 の場合も、元の電磁場の細分化履歴を再現します。</p>
    {res.metadata.frozen_wave&&<p>固定負荷の計算です。電子輸送、シース、反応系は元の状態を使用しています。</p>}
    {levelsData.wave_level_nodes&&<>
    <p>電磁場の格子だけを分割しました。{res.mode==="swp"?"電子・イオン輸送は各段階で再計算しています。":"プラズマ負荷は固定です。"}
     {res.metadata.frozen_wave?"最終段の電磁場格子上で表示します。":"節点場は輸送格子上で表示し、吸収電力は体積積分を保って戻します。"}</p>
    <table><thead><tr><th>段</th>{levelsData.wave_level_pressure_focus&&<th>分割方法</th>}<th>節点</th><th>吸収 W</th><th>変化</th><th>反射 W</th>{levelsData.wave_level_phase_mixing_W&&<th>位相混合 W</th>}
     {levelsData.wave_level_pressure_coarse_fraction&&<><th title="縦波の1波長あたり10要素未満の吸収割合">解像不足</th><th>最大変調</th></>}
     <th>線形残差</th></tr></thead>
    <tbody>{levelsData.wave_level_nodes.map((n,i)=>{
     const d=levelsData,a=d.wave_level_absorbed[i],b=d.wave_level_absorbed[i-1]
     return <tr key={i}><td>{i}</td>{d.wave_level_pressure_focus&&<td>{!i?"初期":d.wave_level_pressure_focus[i-1]?"縦波優先":"通常"}</td>}<td>{n.toLocaleString()}</td><td>{fmt(a,6)}</td>
      <td>{i&&a?pc(Math.abs(1-b/a)):"—"}</td><td>{fmt(d.wave_level_reflected[i],6)}</td>{d.wave_level_phase_mixing_W&&<td>{fmt(d.wave_level_phase_mixing_W[i],5)}</td>}
      {d.wave_level_pressure_coarse_fraction&&<><td>{pc(d.wave_level_pressure_coarse_fraction[i])}</td>
        <td>{pc(d.wave_level_wave_modulation_max[i])}</td></>}
      <td>{fmt(d.wave_level_linear_residual[i])}</td></tr>
    })}</tbody></table>
    <p>吸収の変化は直前の格子との差を現在の吸収で割った値です。局所分布やプラズマ輸送の格子収束も別途確認してください。</p>
    </>}
  </div>}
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
