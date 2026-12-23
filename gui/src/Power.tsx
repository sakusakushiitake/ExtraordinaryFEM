import {useState} from "react"
import {Download} from "lucide-react"
import {Result,fmt,save,pc} from "./types"
import "./Power.css"

const titles:Record<string,string>={modeled_total:"全体",microwave_or_coil:"主電源",bias:"RF 回路",electrons:"電子",vibration:"N₂ 振動",gas:"ガス"}
const terms:Record<string,string>={
 incident:"供給電力",reflected:"反射",transmitted:"透過",absorbed:"プラズマ吸収",dielectric_loss:"誘電体損失",conductor_loss:"導体損失",
 bias_power:"RF 電源",bias_bulk:"バルク加熱",bias_external_loss:"外部直列抵抗",bias_stochastic:"確率加熱",bias_to_electrons:"RF 電子加熱",
 sheath_wafer_work_W:"ウェハシース仕事",sheath_ground_work_W:"接地シース仕事",electron_wall_loss:"電子の境界損失",electron_pressure_work:"電子の電場仕事",
 ion_pressure_work:"イオンの電場仕事",secondary_recovery_W:"二次電子への戻り",chemical_to_gas_W:"反応発熱として移行",
 cost_elastic_W:"弾性衝突",cost_Ar_exc_W:"Ar 励起",cost_Ar_meta_W:"Ar 準安定状態",cost_Ar_ion_W:"Ar 電離",cost_Ar_step_W:"Ar 段階電離",
 cost_N2_vibration_W:"N₂ 振動励起",cost_N2_superelastic_W:"N₂ 超弾性衝突",cost_N2_rotation_W:"N₂ 回転の正味損失",
 gas_rotation_W:"N₂ 回転からガスへ",rotation_mismatch_W:"N₂ 回転の移送差",
 cost_N2_ion_W:"N₂ 電離",cost_N2_di_W:"N₂ 解離性電離",cost_N2_diss_W:"N₂ 解離",
 cost_N2_A_W:"N₂(A) 励起",cost_N2_B_W:"N₂(B) 励起",cost_N2_C_W:"N₂(C) 励起",cost_N2_exc_W:"N₂ その他励起",
 cost_N_ion_W:"N 電離",cost_N_exc_W:"N 励起",cost_network_W:"反応系の電子損失",cost_recombination_W:"再結合",
 cost_mc_threshold_W:"MCC 反応閾値の補正",ion_kinetic_out_W:"イオンの運動エネルギー",
 vibration_inlet_W:"振動エネルギー流入",vibration_input_W:"電子による振動励起",superelastic_W:"電子に戻る電力",
 vibration_diss_W:"振動準位上限からの解離",
 electron_storage_W:"電子エネルギーの蓄積・放出",vibration_storage_W:"振動エネルギーの蓄積・放出",
 gas_storage_W:"ガス熱の蓄積・放出",electric_storage_W:"静電場の蓄積・放出",
 vibration_wall_W:"壁面で緩和",vibration_chemical_W:"分子反応で消失",vibration_vt_W:"振動から並進へ",vibration_exhaust_W:"排気に伴う振動損失",
 gas_exhaust_W:"排気の顕熱",gas_walls_W:"壁への熱伝達",reaction_heat_W:"反応発熱"
}
export function Power({res}:{res:Result}){
 const ledger=res.power_ledger!
 const [volume,set]=useState("modeled_total")
 const key=volume in ledger?volume:"modeled_total"
 const row=ledger[key]
 const values=(data:Record<string,number>)=>Object.entries(data).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]))
 const entries=[...values(row.input_W),...values(row.output_W)]
 const peak=Math.max(...entries.map(x=>Math.abs(x[1])),1.e-15)
 function list(data:Record<string,number>,label:string,total:number){
  return <div className="flowSide">
   <header>{label}<b>{fmt(total,6)} W</b></header>
   {values(data).map(([k,value])=><div className="powerTerm" key={k} title={k+" · "+value+" W"}>
     <span>{terms[k]||k}</span>
     <i><em style={{width:(Math.abs(value)/peak*100)+"%",background:value<0?"#e3873a":label==="入力"?"#1a79dc":"#18a098"}}/></i>
     <b>{fmt(value,5)} W</b>
   </div>)}
  </div>
 }
 function download(){
  const rows=["volume,side,term,power_W"]
  for(const [v,r] of Object.entries(ledger)){
   for(const [k,p] of Object.entries(r.input_W))rows.push([v,"input",k,p].join(","))
   for(const [k,p] of Object.entries(r.output_W))rows.push([v,"output",k,p].join(","))
   rows.push([v,"residual","in_minus_out",r.residual_W].join(","))
  }
  save("power_balance.csv",new Blob([rows.join("\n")],{type:"text/csv"}))
 }
 return <div className="ledger">
  <div className="auditTools">
   <select value={key} aria-label="収支の対象" onChange={e=>set(e.target.value)}>
   {Object.entries(titles).filter(([k])=>k in ledger).map(([k,t])=><option key={k} value={k}>{t}</option>)}
   </select>
   <span className={Math.abs(row.relative_error)>.01?"auditAlert":""}>差 {fmt(row.residual_W,4)} W　{pc(Math.abs(row.relative_error))}</span>
   {key==="vibration"&&<small>緩和確率（ウェハ・壁・窓） {["wafer","wall","window"].map(x=>pc(res.project.parameters["vibration_"+x])).join(" · ")}</small>}
   {key==="vibration"&&res.stats.vibration_escape_s!=null&&<small>
    解離 {fmt(res.stats.vibration_escape_s)} s⁻¹　{res.stats.vibration_N_source_s==null?"生成物は未連成":
    "N 原子生成 "+fmt(res.stats.vibration_N_source_s)+" s⁻¹"}
    {res.stats.vibration_N_share!=null&&"　体積生成の "+pc(res.stats.vibration_N_share)}
    {res.stats.vibration_pump_hi_W!=null&&"　高準位への正味励起 "+fmt(res.stats.vibration_pump_hi_W)+" W"}
   </small>}
   <div className="spacer"/>
   <button onClick={download} title="全収支を保存"><Download/>CSV</button>
  </div>
  <div className="auditColumns">
   {list(row.input_W,"入力",row.incoming_W)}
   {list(row.output_W,"出力・損失",row.outgoing_W)}
  </div>
  <p>負の項は逆向きの移行です。全体はモデルで扱う終端までの収支です。励起後の放射や固体への熱分配には未追跡の経路があります。</p>
 </div>
}
