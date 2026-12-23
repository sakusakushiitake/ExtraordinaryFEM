import {useState} from "react"
import {Play} from "lucide-react"
import {fmt, type Config} from "./types"

type Props={config:Config, busy:boolean, study:(path:string,p:any)=>void}
const mixtures=[{label:"Ar",n2:0},{label:"N₂",n2:1},{label:"Ar / N₂ 等量",n2:.5}]
const references:Record<string,string>={incident:"入射",net:"正味",absorbed:"吸収"}
const values=(s:string)=>s.split(/[,，、\s]+/).filter(Boolean).map(Number)
const valid=(v:number[])=>v.length>0&&v.every(x=>Number.isFinite(x)&&x>0)&&new Set(v).size===v.length

export function RotationSweep({config,busy,study}:Props){
 const p=config.parameters
 const noAr=p.vibration_model==="transport"||(p.cluster_ions??"off")!=="off"
 const [selected,set]=useState([true,true,true])
 const [pressure,pressures]=useState("10, 20, 50, 100, 200")
 const [power,powers]=useState("50, 100, 200, 500, 1000")
 const fractions=mixtures.filter((g,i)=>selected[i]&&!(g.n2===0&&noAr)).map(g=>g.n2)
 const pa=values(pressure),watts=values(power)
 const total=fractions.length*pa.length*watts.length
 const invalid=!fractions.length?"ガスを選択してください。":!valid(pa)||!valid(watts)?
  "圧力と電力には、重複のない正の数値を入力してください。":total>128?"一度の計算は128条件までです。":""
 function start(){
  if(invalid||busy)return
  const model={...config,parameters:{...p,n2_rotation:"reversible"}}
  study("sweeps",{model,continuation:false,axes:{"gas.N2":fractions,pressure:pa,microwave_power:watts}})
 }
 return <div className="rotationSweep">
  <p>全条件で最初から可逆回転を指定します。各点を独立に解き、元のプロジェクトは変更しません。</p>
  <fieldset className="rotationGases"><legend>ガス組成</legend>
   {mixtures.map(({label,n2},i)=><label key={label} className="check">
    <input type="checkbox" disabled={!n2&&noAr} checked={selected[i]&&!(n2===0&&noAr)}
     onChange={ev=>set(selected.map((x,k)=>k===i?ev.target.checked:x))}/>{label}
   </label>)}
  </fieldset>
  {noAr&&<small>現在の振動輸送またはクラスタイオン設定には窒素が必要です。</small>}
  <label className="miniTitle">圧力 [Pa]<input aria-label="一括計算の圧力" value={pressure} onChange={e=>pressures(e.target.value)}/></label>
  <label className="miniTitle">主電力 [W]（{references[p.microwave_reference]??p.microwave_reference}）
   <input aria-label="一括計算の主電力" value={power} onChange={e=>powers(e.target.value)}/></label>
  <small>数値はカンマで区切ります。上位2点の500 Wと1000 Wは例です。実際の電力に合わせてください。</small>
  <div className="rotationSummary">
   <div className="row"><span>周波数</span><b>{fmt(p.microwave_frequency/1e6)} MHz</b></div>
   <div className="row"><span>RF バイアス</span><b>{p.bias_mode==="off"?"なし":p.bias_mode==="power"?fmt(p.bias_power)+" W":p.bias_mode}</b></div>
   <div className="row"><span>エネルギー格子</span><b>{p.kinetic_grid==="refined"?"細分化":"一様"}</b></div>
   <div className="row"><span>各条件の反復上限</span><b>{p.max_iterations} 回</b></div>
  </div>
  <small>格子と数値設定は元の入力を引き継ぎます。純Arでは回転交換はゼロです。低温の交換量は格子幅に敏感です。</small>
  {invalid?<p role="alert" className="auditAlert">{invalid}</p>:
   <p className="rotationCount">{fractions.length} 組成 × {pa.length} 圧力 × {watts.length} 電力</p>}
  <button className="primary" disabled={busy||!!invalid} onClick={start}>
   <Play/>{invalid?"一括計算":total+" 条件を可逆回転で計算"}
  </button>
 </div>
}
