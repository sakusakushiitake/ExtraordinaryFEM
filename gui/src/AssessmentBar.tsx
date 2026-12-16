// Orthogonal reliability indicators of the loaded result (Result.assessment).
// Uses its own assess* classes only. The convergence tag in Diagnostics keeps
// sole ownership of the "green" class.
import {TriangleAlert,ShieldCheck} from "lucide-react"
import type {Summary} from "./types"

type Props={r:Pick<Summary,"assessment"|"warnings"|"metadata">,open:(modal:string)=>void}
type Tone="assessPass"|"assessWarn"|"assessFail"|"assessMuted"
type Item={label:string,state:string,tone:Tone,hint:string}

const yes=(ok:boolean,pass:string,miss:string,missTone:Tone,hint:string):[string,Tone,string]=>[ok?pass:miss,ok?"assessPass":missTone,hint]
export function assessmentItems(r:Props["r"]):Item[]{
 const a=r.assessment
 if(!a)return []
 const conserved:[string,Tone,string]=a.conservation_passed==null?["未評価","assessMuted","この解析では保存則の判定値がありません"]:
  a.conservation_passed?["合格","assessPass","電力・電荷・粒子などの収支が判定基準内"]:
  ["不合格","assessFail","基準外の収支: "+(a.failed_balances.join(", ")||"収支に関する警告")]
 const rows:[string,[string,Tone,string]][]=[
  ["数値収束",yes(a.numerical_converged,"合格","未達","assessFail","離散方程式の数値判定。実測との一致を示すものではありません")],
  ["保存則",conserved],
  ["格子検証",yes(a.mesh_verified,"検証済","未検証","assessMuted","細分化による格子収束の確認")],
  ["モデル適用性",yes(a.within_model_applicability,"範囲内","要注意","assessWarn",a.applicability_warnings.length?"注意: "+a.applicability_warnings.join(", "):"モデルの適用範囲内")],
  ["分岐確認",yes(a.branch_checked,"確認済","未確認","assessMuted","複数の初期条件による解の分岐の確認")],
  ["実験検証",yes(a.experimentally_validated,"検証済","未検証","assessMuted","実測データとの比較による検証")],
  ["設計適格",yes(a.design_eligible,"適格","不適格","assessFail",a.excluded_warnings.length?"除外理由: "+a.excluded_warnings.join(", "):"設計比較に使用できるか")],
 ]
 return rows.map(([label,[state,tone,hint]])=>({label,state,tone,hint}))
}

export function AssessmentBar({r,open}:Props){
 const items=assessmentItems(r)
 const profile=r.metadata?.execution_profile
 const fp32=profile?.factor_precision===32
 const counts={numerical_invalid:0,model_applicability:0,advisory:0} as Record<string,number>
 for(const w of r.warnings)counts[w.category||"advisory"]=(counts[w.category||"advisory"]||0)+1
 const severe=counts.numerical_invalid>0
 return <div className="assessBar" role="status" aria-label="解析結果の信頼性">
  <span className="assessTitle"><ShieldCheck/>信頼性</span>
  {items.length?items.map(x=><span key={x.label} className={"assessPill "+x.tone} title={x.label+": "+x.state+" · "+x.hint}><i/>{x.label}<b>{x.state}</b></span>):
   <span className="assessPill assessMuted" title="この結果には信頼性評価が含まれていません"><i/>評価情報なし</span>}
  <span className="assessSpacer"/>
  <span className={"assessPill "+(fp32?"assessWarn":"assessMuted")} title={fp32?"電荷輸送の前処理因子を単精度で計算 · 反復は倍精度で収束判定":"倍精度で計算"}>{fp32?"FP32因子":"FP64"}</span>
  {r.warnings.length>0?<button className={"assessWarnings "+(severe?"assessFail":"assessWarn")} onClick={()=>open("warnings")}
   title={"数値上の除外 "+counts.numerical_invalid+" 件 · 適用範囲 "+counts.model_applicability+" 件 · 参考 "+counts.advisory+" 件"}>
   <TriangleAlert/>注意 {r.warnings.length} 件</button>:<span className="assessPill assessPass">注意なし</span>}
 </div>
}
