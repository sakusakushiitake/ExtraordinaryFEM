import {Design, Study, fmt, pc} from "./types"
import {branchState} from "./AssessmentBar"
import "./DesignResults.css"

type Props={study:Study,show:(index:number,compare:boolean)=>void}
const labels:Record<string,string>={
 "wafer_full.ion_flux.cv":"全面イオン CV","wafer_full.N_flux.cv":"全面 N 原子 CV",
 "wafer.ion_flux.cv":"イオン CV","wafer.N_flux.cv":"N 原子 CV",
 "stats.absorbed":"吸収電力 [W]","stats.efficiency":"吸収効率"
}
const names:Record<string,string>={
 inner_power_fraction:"内側比率",microwave_power:"主電力 [W]",pressure:"圧力 [Pa]",bias_power:"RF 電力 [W]",
 "gas.N2":"N₂ 比率",gap:"ギャップ [m]",microwave_frequency:"周波数 [Hz]",powered_ring_width:"外周幅 [m]",
 phase_deg:"位相差 [°]",window:"窓厚 [m]",slot_width:"スロット幅 [m]",size:"格子 [m]"
}
const pretty=(k:string,q:number|undefined)=>q==null?"—":k.endsWith(".cv")||k.endsWith(".efficiency")?pc(q):fmt(q,5)
function Frontier({study,show}:Props) {
 const [xkey,ykey]=study.goals!.map(g=>g.metric)
 const data=study.designs!.filter(d=>d.eligible&&d.objectives)
 if(!ykey||!data.length)return null
 function range(key:string){
  const z=data.map(o=>o.objectives![key])
  const a=Math.min(...z),b=Math.max(...z),h=.08*(b-a||Math.abs(a)||1)
  return [a-h,b+h]
 }
 const [l,r]=range(xkey),[a,b]=range(ykey)
 const X=(d:Design)=>65+242*(d.objectives![xkey]-l)/(r-l)
 const Y=(d:Design)=>151-116*(d.objectives![ykey]-a)/(b-a)
 const edge=data.filter(o=>study.pareto?.includes(o.design)).sort((u,v)=>X(u)-X(v))
 const text=(k:string)=>labels[k]??k
 return <div className="designPlot">
   <svg viewBox="0 0 330 205" role="group" aria-label="目的量の関係">
    <text x="4" y="15">{text(ykey)}</text>
    {[0,.5,1].map(t=><g key={t}>
      <path stroke="#dbe4ef" fill="none" d={`M65,${151-t*116}h242M${65+242*t},35v116`}/>
      <text textAnchor="end" x="59" y={155-t*116}>{pretty(ykey,a+(b-a)*t)}</text>
      <text textAnchor="middle" x={65+242*t} y="168">{pretty(xkey,l+(r-l)*t)}</text>
    </g>)}
    <text textAnchor="middle" x="186" y="191">{text(xkey)}</text>
    {study.goals!.length===2&&<polyline fill="none" stroke="#009984" strokeDasharray="4 3" points={edge.map(d=>X(d)+","+Y(d)).join(" ")}/>}
    {data.map(d=>{
      const best=d.design===study.best_design
      const color=best?"#175bd4":edge.includes(d)?"#008976":!d.feasible?"#b4becb":"#8196b7"
      const caption="案 "+(d.design+1)+" ・ "+text(xkey)+" "+pretty(xkey,d.objectives![xkey])+" / "+text(ykey)+" "+pretty(ykey,d.objectives![ykey])
      return <g key={d.design} role="button" tabIndex={0} aria-label={caption}
        onClick={()=>show(d.indices[0],false)}
        onKeyDown={e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();show(d.indices[0],false)}}}>
        <title>{caption}</title>
        <circle cx={X(d)} cy={Y(d)} r={best?6:4.5} stroke="#fff" fill={color}/>
        {(best||edge.includes(d)&&edge.length<12)&&<text x={X(d)+6} y={Y(d)-4}>{d.design+1}</text>}
      </g>
    })}
   </svg>
   <div><span>● 最良</span><span>● パレート</span><span>● その他</span></div>
 </div>
}
// Branch status of a candidate. An unchecked or multi-branch "最良" is not a
// verified unique optimum. Uses the assess* tones only (never .green).
// Study designs report branch, or the older branch_checked / multiple_solutions pair.
function Status({d}:{d:Design}){
 const branch=d.branch??(d.multiple_solutions?"multiple":d.branch_checked?"unique":"unchecked")
 const [text,tone,hint]=branchState({branch})
 return <span className={"designBadge "+tone} title={hint}>{text}</span>
}
export function DesignResults({study,show}:Props){
 const goals=study.goals??[]
 const rows=[...(study.designs??[])].sort((a,b)=>Number(b.feasible)-Number(a.feasible)||(a.score??Infinity)-(b.score??Infinity))
 const title=(index:number)=>{const x=study.cases[index];return x.scenario==="nominal"?"標準":x.scenario??"標準"}
 if(!rows.length)return <p>評価できる候補がありません。寸法・入力範囲を確認してください。</p>
 return <>
  <div className="designResults">
  <Frontier study={study} show={show}/>
  <table><thead><tr><th>案</th><th>判定</th><th>入力</th>{goals.map(g=><th key={g.metric}>{labels[g.metric]??g.metric} {g.direction==="min"?"↓":"↑"}</th>)}<th>評価</th></tr></thead>
   <tbody>{rows.map(d=><tr key={d.design}>
    <td>{d.design+1}</td><td>{d.eligible?<><button className={study.best_design===d.design?"best":""} onClick={()=>show(d.indices[0],false)}>
    {study.best_design===d.design?"最良":study.pareto?.includes(d.design)?"パレート":d.feasible?"適合":"制約外"} ↗</button><Status d={d}/></>:"対象外"}</td>
    <td>{Object.entries(d.parameters).map(([k,v])=><div key={k} title={k}>{names[k]??k} {fmt(v,5)}</div>)}</td>
    {goals.map(({metric:k})=><td key={k}>{d.objectives&&d.limiting_case?
     <button onClick={()=>show(d.limiting_case![k],false)} title="この目的量が最も厳しい条件を開く">{pretty(k,d.objectives[k])}<small>{title(d.limiting_case[k])} ↗</small></button>:"—"}</td>)}
    <td>{fmt(d.score,5)}</td>
   </tr>)}</tbody>
  </table>
  </div>
  <p>各目的量は指定した全条件のうち最も厳しい値です。評価は重み付きで小さいほど良好です。判定欄で標準条件、数値で対応する条件を開きます。パレート候補はある目的量を改善するには別の目的量を悪化させる必要がある適合案です。「分岐未確認」「複数解」の候補は唯一の最適解として検証されていません。</p></>
}
