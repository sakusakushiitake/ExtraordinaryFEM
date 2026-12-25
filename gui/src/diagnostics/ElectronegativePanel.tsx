// Electronegative plasma (GeneralPlasma) state, C2 EEDF cache accuracy and wall currents.
import {Atom} from "lucide-react"
import {fmt,pc} from "../types"
const dischargeNames:Record<string,string>={sustained:"放電維持",extinct:"消炎",not_converged:"未収束",closure_invalid:"閉包条件が不成立"}
type Stage={Tminus_K?:number,iterations?:number,converged?:boolean}
// Electronegative plasma (GeneralPlasma) and C2 EEDF moment-cache statistics.
// Only the solver's own numbers are shown; no independent judgement is made here.
export function PlasmaDiagnostics({s,meta}:{s:Record<string,number>,meta:Record<string,any>}){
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
