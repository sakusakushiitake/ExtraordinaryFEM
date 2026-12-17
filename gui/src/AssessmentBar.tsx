// Orthogonal reliability indicators of the loaded result (Result.assessment).
// Uses its own assess* classes only. The convergence tag in Diagnostics keeps
// sole ownership of the "green" class.
import {TriangleAlert,ShieldCheck} from "lucide-react"
import {decisionStages,type Summary} from "./types"

type Props={r:Pick<Summary,"assessment"|"warnings"|"metadata">,open:(modal:string)=>void}
type Tone="assessPass"|"assessWarn"|"assessFail"|"assessMuted"
type Item={id:string,label:string,state:string,tone:Tone,hint:string}

// Readable names of model-applicability codes. The judgement itself always comes
// from the server assessment; the GUI never adds its own physics criteria.
const applicabilityNames:Record<string,string>={oxygen_transport:"酸素輸送・縮約反応系の適用性",electronegative_edge:"シース端の負イオン比 αₛ ≥ 1"}
const codes=(list:string[])=>list.map(c=>applicabilityNames[c]?c+"（"+applicabilityNames[c]+"）":c).join(", ")
const yes=(ok:boolean,pass:string,miss:string,missTone:Tone,hint:string):[string,Tone,string]=>[ok?pass:miss,ok?"assessPass":missTone,hint]
// Four branch states: multiple solutions found, checked and unique, unchecked
// (no independent start was compared) and, implicitly, not applicable = unchecked.
export function branchState(x:{branch_checked?:boolean,multiple_solutions?:boolean}|undefined):[string,Tone,string]{
 if(x?.multiple_solutions===true)return ["複数解検出","assessWarn","異なる初期条件から別の解に収束しました。どの解が実機に対応するかは未確定です"]
 if(x?.branch_checked===true)return ["分岐確認済","assessPass","独立した初期条件で同じ解に収束しました"]
 return ["分岐未確認","assessMuted","複数の初期条件による解の分岐を確認していません"]
}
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
  ["モデル適用性",yes(a.within_model_applicability,"範囲内","要注意","assessWarn",a.applicability_warnings.length?"注意: "+codes(a.applicability_warnings):"モデルの適用範囲内")],
  ["",branchState(a)],
  ["実験検証",yes(a.experimentally_validated,"検証済","未検証","assessMuted","実測データとの比較による検証")],
  ["設計適格",yes(a.design_eligible,"適格","不適格","assessFail",a.excluded_warnings.length?"除外理由: "+a.excluded_warnings.join(", "):"設計比較に使用できるか")],
  ["設計推奨適格",recommendation(a)],
 ]
 // PECVD (CoupledDriver): the server's operating-point contract and the Stage 0
 // five-stage decision (数値認証 / 境界成立 / 研究・感度設定 / モデル適用性 / 設計推奨適格),
 // independent of numerical convergence. 数値認証 includes the convergence check and
 // 設計推奨適格 the design check, so those two generic pills are folded into them here.
 if("operating_point_valid" in a||"numerical_certified" in a){
  const reasons=(a.blocking_reasons??[]).join(", ")
  const meta=r.metadata||{}
  const stage=Object.fromEntries(decisionStages(a,meta).map(x=>[x.key,x]))
  const state=(k:string,missTone:Tone):[string,Tone,string]=>{
   const x=stage[k]
   if(x.value==null)return ["判定情報なし","assessMuted",x.hint]
   return x.value===x.good?[x.pass,"assessPass",x.hint]:[x.miss,missTone,x.hint]
  }
  const research=a.research_only===true||meta.research_only===true
  const operating:[string,Tone,string]=research?["研究・感度設定（通常運転対象外）","assessWarn","research_only=true · 感度・研究用の設定を含むため通常運転点として扱いません · 阻害要因: "+(reasons||"research_only")]:
   a.operating_point_valid===true?["通常運転有効","assessPass","operating_point_valid · 阻害要因なし"]:
   ["通常運転対象外","assessFail","operating_point_valid=false · 阻害要因: "+(reasons||"判定情報なし")]
  const converged=a.numerical_converged?"数値収束: 合格":"数値収束: 未達"
  const certified=state("numerical_certified","assessFail")
  const design=a.design_eligible?"設計適格: 適格":"設計適格: 不適格"
  const recommended=state("recommendation_eligible","assessMuted")
  const pecvd:[string,[string,Tone,string]][]=[
   ["数値認証",[certified[0],certified[1],certified[2]+" · "+converged]],
   rows[1],
   ["運転点",operating],
   ["境界成立",state("boundary_valid","assessFail")],
   ["研究・感度設定",state("research_only","assessWarn")],
   rows[3],rows[2],rows[4],rows[5],
   ["設計推奨適格",[recommended[0],recommended[1],recommendation(a)[2]+" · "+design]]]
  return pecvd.map(([label,[state,tone,hint]],i)=>({id:label||"branch"+i,label,state,tone,hint}))
 }
 return rows.map(([label,[state,tone,hint]],i)=>({id:label||"branch"+i,label,state,tone,hint}))
}
// recommendation_eligible requires every independent check, including the
// experimental validation. Older results without the field count as not eligible.
function recommendation(a:NonNullable<Props["r"]["assessment"]>):[string,Tone,string]{
 if(a.recommendation_eligible===true)return ["可","assessPass","設計適格・適用範囲内・格子検証・分岐確認（唯一解）・実験検証をすべて満たします"]
 const missing=[!a.design_eligible&&"設計適格",!a.within_model_applicability&&"適用範囲",!a.mesh_verified&&"格子検証",
  a.multiple_solutions===true?"複数解":!a.branch_checked&&"分岐確認",!a.experimentally_validated&&"実験検証"].filter(Boolean)
 return ["不可","assessMuted","設計推奨には未達: "+(missing.join("・")||"判定情報なし")]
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
  {items.length?items.map(x=><span key={x.id} className={"assessPill "+x.tone} data-assess={x.id} title={(x.label?x.label+": ":"")+x.state+" · "+x.hint}><i/>{x.label}<b>{x.state}</b></span>):
   <span className="assessPill assessMuted" title="この結果には信頼性評価が含まれていません"><i/>評価情報なし</span>}
  <span className="assessSpacer"/>
  <span className={"assessPill "+(fp32?"assessWarn":"assessMuted")} title={fp32?"電荷輸送の前処理因子を単精度で計算 · 反復は倍精度で収束判定":"倍精度で計算"}>{fp32?"FP32因子":"FP64"}</span>
  {r.warnings.length>0?<button className={"assessWarnings "+(severe?"assessFail":"assessWarn")} onClick={()=>open("warnings")}
   title={"数値上の除外 "+counts.numerical_invalid+" 件 · 適用範囲 "+counts.model_applicability+" 件 · 参考 "+counts.advisory+" 件"}>
   <TriangleAlert/>注意 {r.warnings.length} 件</button>:<span className="assessPill assessPass">注意なし</span>}
 </div>
}
