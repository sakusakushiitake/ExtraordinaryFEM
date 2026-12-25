// PECVD deposition, Si element ledger and the R1 diagnostics (explicit H₂⁺, higher silanes, energy losses).
import {Layers,ShieldAlert} from "lucide-react"
import {fmt,pc,precise,ratioPc,R1_OPTIONS,formula} from "../types"
import type {Summary} from "../types"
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
// Si atoms leaving the gas: deposited film, chamber walls, pump, surface storage.
const siSinks:[string,string,string][]=[["wafer","ウェハ","#2f6fdc"],["chamber","チャンバー壁・窓","#e0a03a"],["exhaust","排気","#8f7bd6"],["storage","表面吸着の蓄積","#4fb3c8"]]
const num=(x:unknown)=>typeof x==="number"&&Number.isFinite(x)?x:undefined
const yesNo=(x:unknown,yes="あり",no="なし")=>x==null?"—":x?yes:no
// PECVD deposition, Si element ledger and the C4b-2/2.1 R1 diagnostics.
// Every number comes from the solver (metadata, stats); nothing is recomputed
// from nodal values here. Non-nominal boundary conditions (fixed mole fraction
// inlet, backflow, utilization above the actual Si supply) are highlighted and
// never rounded away: ratios near or above 100 % keep 8 decimals.
export function PecvdPanel({r}:{r:Omit<Summary,"mesh">}){
 const meta=r.metadata||{},s=r.stats||{}
 const dep=(meta.wafer_deposition||{}) as {full?:Deposition,edge_excluded?:Deposition}
 const si=(meta.ledger?.Si||{}) as SiLedger
 const full=dep.full,cut=dep.edge_excluded,frac=si.fractions||{}
 const partners:string[]=Array.isArray(meta.active_collision_partners)?meta.active_collision_partners:[]
 // Neutral species solved in the gas (denominator of the active partners).
 const neutrals=Object.keys(r.fields.nodes).filter(k=>k!=="ne"&&!!formula(k)&&!/_(plus|minus|2plus)$/.test(k))
 const fidelity=meta.data_fidelity as string|undefined
 const total=siSinks.reduce((a,[k])=>a+Math.max(0,frac[k]||0),0)
 const A=(x?:number|null)=>x==null?"—":fmt(x,4)+" Å/min"
 const eff=(meta.effective_parameters||{}) as Record<string,any>
 const audit=(meta.r1_audit||{}) as Record<string,any>
 const h2=audit.h2_plus_balance as Record<string,any>|undefined
 const higher=audit.higher_silane as Record<string,any>|undefined
 const formation=(meta.formation_audit||{}) as Record<string,any>
 const grouped=Object.entries((formation.grouped_W||{}) as Record<string,number|null>).filter(([,v])=>v!=null)
 const film=(meta.film||{}) as Record<string,any>
 const hydrogenated=((dep as Record<string,any>).a_Si_H?.full||{}) as Deposition
 const filmH=num(film.hydrogen_atomic_fraction)
 const library=(meta.collision_library||{}) as Record<string,any>
 // H₂⁺ is a transported charged species: production, wall loss and the balance closure.
 const production=num(h2?.production_s),wallLoss=num(h2?.wall_s)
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
  {h2&&<><h4>H₂⁺ 明示輸送</h4><div className="values pecvdH2">
   {production!=null&&<div className="row" title="r1_audit.h2_plus_balance.production_s · H₂⁺ の総生成率">H₂⁺ 生成率<b>{fmt(production,4)} s⁻¹</b></div>}
   <div className="row" title="r1_audit.h2_plus_balance.wall_s / production_s · 生成した H₂⁺ のうち壁で失われる割合">壁面損失割合<b>{production&&wallLoss!=null?pc(wallLoss/production):"—"}</b></div>
   <div className="row" title="r1_audit.h2_plus_balance.relative_balance · 生成 − (H₃⁺ + SiH₃⁺ + 相互 + 壁) の相対誤差">H₂⁺ 収支誤差<b>{fmt(num(h2.relative_balance),3)}</b></div>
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
