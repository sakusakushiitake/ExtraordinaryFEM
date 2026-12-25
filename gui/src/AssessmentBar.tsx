// Independent reliability indicators of the loaded result (Result.assessment).
// Uses its own assess* classes only. The convergence tag in Diagnostics keeps
// sole ownership of the "green" class.
import {TriangleAlert,ShieldCheck} from "lucide-react"
import type {Assessment,BranchState,Summary,VerificationState} from "./types"

type Props={r:Pick<Summary,"assessment"|"warnings"|"metadata">,open:(modal:string)=>void}
type Tone="assessPass"|"assessWarn"|"assessFail"|"assessMuted"
type State=[string,Tone,string]
type Item={id:string,label:string,state:string,tone:Tone,hint:string}

// Readable names of model-applicability codes. The judgement itself always comes
// from the server assessment; the GUI never adds its own physics criteria.
const applicabilityNames:Record<string,string>={oxygen_transport:"酸素輸送・縮約反応系の適用性",electronegative_edge:"シース端の負イオン比 αₛ ≥ 1"}
const codes=(list:string[])=>list.map(c=>applicabilityNames[c]?c+"（"+applicabilityNames[c]+"）":c).join(", ")
export const dataSourceNames:Record<string,string>={verified_literature:"文献データ",user_supplied:"利用者データ",
 external_pinned:"外部固定データ",synthetic_demo:"合成データ",not_applicable:"対象外",unknown:"不明"}

// Branch state of a result or a study design: multiple solutions found, checked and
// unique, or unchecked (no independent start was compared).
export function branchState(x:{branch?:BranchState}|undefined):State{
 if(x?.branch==="multiple")return ["複数解検出","assessWarn","異なる初期条件から別の解に収束しました。どの解が実機に対応するかは未確定です"]
 if(x?.branch==="unique")return ["分岐確認済","assessPass","独立した初期条件で同じ解に収束しました"]
 return ["分岐未確認","assessMuted","複数の初期条件による解の分岐を確認していません"]
}
function verified(x:VerificationState,what:string):State{
 if(x==="passed")return ["検証済","assessPass",what+"の収束を確認しました"]
 if(x==="failed")return ["不合格","assessFail",what+"の収束が基準外です"]
 return ["未検証","assessMuted",what+"の収束は確認していません"]
}
function balances(b:Assessment["balances"]):State{
 if(b.passed==null)return ["未評価","assessMuted","この解析では保存則の判定がありません"]
 if(b.passed)return ["合格","assessPass","電力・電荷・粒子などの収支が判定基準内"]
 return ["不合格","assessFail","基準外の収支: "+(b.failed.join(", ")||"収支に関する警告")]
}
export function assessmentItems(r:Props["r"]):Item[]{
 const a=r.assessment
 if(!a)return []
 const applicability=a.warnings.model_applicability
 const source=a.provenance.data_source
 const rows:[string,string,State][]=[
  ["converged","数値収束",a.converged?["合格","assessPass","離散方程式の数値判定。実測との一致を示すものではありません"]:
   ["未達","assessFail","離散方程式の数値判定が基準に達していません"]],
  ["balances","保存則",balances(a.balances)],
  ["applicability","適用性",applicability.length?["要注意","assessWarn","注意: "+codes(applicability)]:["範囲内","assessPass","モデルの適用範囲内"]],
  ["mesh","格子",verified(a.verification.mesh,"格子細分化")],
  ...(a.verification.timestep!=="unchecked"?[["timestep","時間刻み",verified(a.verification.timestep,"時間刻みの半減")] as [string,string,State]]:[]),
  ["branch","",branchState(a.verification)],
  ["source","データ出典",[dataSourceNames[source]??source,source==="synthetic_demo"||source==="unknown"?"assessWarn":"assessMuted","data_source: "+source]],
  ["experiment","実験検証",a.provenance.experimentally_validated?["実験検証済","assessPass","実測データとの比較で検証しました"]:
   ["未検証","assessMuted","実測データとの比較による検証はありません"]],
 ]
 return rows.map(([id,label,[state,tone,hint]])=>({id,label,state,tone,hint}))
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
