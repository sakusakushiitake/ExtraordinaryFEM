import {useState} from "react"
import {fmt,pc,save,type Result} from "./types"

type Effect={relative:number,uncertainty:number|null,band:"small"|"medium"|"large"|"unresolved"}
type Row={mode:string,reference:string,levels:number,closure:string,issues:string[],values?:Record<string,number>,
 effect?:Record<string,Effect>,error?:string}
export type WaveComparisonResult={kind:"wave_sensitivity",source:string,case:number|null,
 report:{rows:Row[],config:{levels:number,verify_grid:boolean},error?:string}}
type Props={study:WaveComparisonResult|null,id:string,which?:number,result:Result,busy:boolean,
 submit:(path:string,body:unknown)=>void}
const captions:Record<string,string>={local:"局所",isothermal:"等温",adiabatic:"断熱",
 kinetic4:"4 極",kinetic8:"8 極",kinetic10:"10 極"}
const bands={small:"小",medium:"中",large:"大",unresolved:"保留"}
const issues:Record<string,string>={wave_nonlinear:"大振幅",longitudinal_resolution:"縦波の解像不足",
 resonance_thin:"共鳴層の解像不足",transport_sensitivity:"輸送格子依存",seed_sensitivity:"初期値依存",
 grid_profile:"分布の格子依存",grid_integral:"積分量の格子依存",no_sustained_solution:"未収束・消滅",
 no_refinement:"分割なし",wave_budget:"節点上限",conservation:"収支未確認",invalid_pair:"比較不成立"}
function change(value?:Effect){
 if(!value)return "—"
 return <span title={value.uncertainty==null?"格子差未確認":"格子差の目安 "+pc(value.uncertainty)}>
  {pc(value.relative)} ({bands[value.band]})</span>
}
export function WaveComparison({study,id,which,result,busy,submit}:Props){
 const [depth,setDepth]=useState(0)
 const [coupled,setCoupled]=useState(false)
 const [all,setAll]=useState(false)
 const [reference,setReference]=useState("incident")
 const p=result.project.parameters
 const report=study?.report
 const variable=reference==="incident"?"absorbed":"incident"
 const particleColumns=report?.rows.some(row=>row.mode==="coupled")
 const ready=p.microwave_reference==="incident"&&p.matching!=="automatic"&&!p.electron_wave_refinements
 const rows=report?.rows.filter(r=>r.reference===reference&&r.levels===report.config.levels+Number(report.config.verify_grid))
 return <section className="waveCompare">
  <strong>縦波の影響度</strong>
  {!report&&<p>元の設定から局所応答を再計算し、入射電力一定と吸収電力一定で比較します。各条件で2段階の格子を使います。</p>}
  {ready?<div className="flex waveActions">
   <label>分割段数 <select value={depth} onChange={e=>setDepth(+e.target.value)}>
    {[0,1,2,3,4,5,6,7].map(i=><option key={i} value={i}>{i} と {i+1}</option>)}</select></label>
   <label><input type="checkbox" checked={coupled} onChange={e=>setCoupled(e.target.checked)}/>連成も再計算</label>
   <label><input type="checkbox" checked={all} onChange={e=>setAll(e.target.checked)}/>全6モデル</label>
   <button className="border" disabled={busy} onClick={()=>submit("results/"+id+"/wave-sensitivity"+(which==null?"":"?case="+which),
      {levels:depth,coupled,closures:all?Object.keys(captions):["local","kinetic4"]})}>
     {all?"全モデル":"局所と4極"}を比較</button>
  </div>:<p>比較には入射電力指定、整合なしまたは固定整合、電子軌道の追加細分化なしで計算したSWP解を選んでください。</p>}
  {report&&<>
   <div className="flex waveActions">
    <label>表示 <select aria-label="比較の電力基準" value={reference} onChange={e=>setReference(e.target.value)}>
     <option value="incident">入射電力一定</option><option value="absorbed">吸収電力一定</option>
    </select></label>
    <button className="border" onClick={()=>save("wave-sensitivity.json",new Blob([JSON.stringify(report,null,2)],{type:"application/json"}))}>JSON 保存</button>
   </div>
   {report.error&&<p role="alert">{report.error}</p>}
   {!!rows?.length&&<><table><thead><tr><th>負荷</th><th>応答</th><th>入射 W</th><th>吸収 W</th><th>{variable==="absorbed"?"吸収差":"必要入射差"}</th>
    {particleColumns&&<><th>電子密度差</th><th>N 束差</th><th>イオン束差</th></>}<th>判定理由</th></tr></thead><tbody>
    {rows.map(r=><tr key={r.mode+r.closure}><td>{r.mode==="coupled"?"連成":"固定"}</td><td>{captions[r.closure]}</td>
     <td>{fmt(r.values?.incident,5)}</td><td>{fmt(r.values?.absorbed,5)}</td><td>{change(r.effect?.[variable])}</td>
     {particleColumns&&<><td>{change(r.effect?.ne_avg)}</td>
     <td>{change(r.effect?.N_flux)}</td><td>{change(r.effect?.ion_flux)}</td></>}
     <td>{r.error||r.issues.map(k=>issues[k]||k).join("、")||"—"}</td></tr>)}
   </tbody></table>
   <p>差は同じ負荷条件の局所応答比です。絶対値が5%未満は小、15%未満は中、15%以上は大。解像度や線形近似などに問題がある場合は判定を保留します。固定負荷では粒子輸送を再計算しません。</p></>}
  </>}
 </section>
}
