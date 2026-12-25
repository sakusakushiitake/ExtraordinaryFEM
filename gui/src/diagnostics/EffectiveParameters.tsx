// Solver-recorded execution contract of a result (metadata.effective_parameters).
import {fmt} from "../types"
// Solver-recorded execution contract (metadata.effective_parameters): every R1
// control as the backend actually used it, with null for inactive settings.
export function EffectiveParameters({meta}:{meta:Record<string,any>}){
 const eff=meta?.effective_parameters
 if(!eff||typeof eff!=="object")return null
 const scalar=Object.entries(eff as Record<string,any>).filter(([,v])=>v===null||typeof v!=="object")
 const nested=Object.entries(eff as Record<string,any>).filter(([,v])=>v!==null&&typeof v==="object")
 return <section className="effectiveParameters" aria-label="実効パラメータ">
  <h4>実効パラメータ（ソルバー記録 · effective_parameters）</h4>
  <p className="note">ソルバーが実際に使用した値です。null は無効な設定（例: 化学種別の中性輸送での binary_diffusion）を表します。</p>
  <div className="values">{scalar.map(([k,v])=><div className="row" key={k}><span>{k}</span><b>{v===null?"null（無効）":typeof v==="number"?fmt(v,7):String(v)}</b></div>)}</div>
  {nested.map(([k,v])=><details key={k}><summary>{k}</summary><pre>{JSON.stringify(v,null,1)}</pre></details>)}
 </section>
}
