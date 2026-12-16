import {fmt,Result} from "./types"

type Stats=Result["stats"]
function complex(s:Stats,key:string,mode:"z"|"s"){
 const a=s[key+"_re"],b=s[key+"_im"]
 if(a==null||b==null)return "—"
 if(mode==="z")return fmt(a,4)+(b<0?" − j":" + j")+fmt(Math.abs(b),4)
 const abs=Math.hypot(a,b)
 if(abs<1e-14)return "−∞"
 return (20*Math.log10(abs)).toFixed(2)+" / "+(Math.atan2(b,a)*180/Math.PI).toFixed(1)+"°"
}
// Port powers include the waves from both excitations. A single S-parameter
// is always evaluated at zero incident excitation on the opposite port.
export function TwoPort({s,d}:{s:Stats,d:Result["series"]}){
 const ports=["inner","outer"].filter(t=>s["port_impedance_"+t]>0)
 const number=(key:string)=>fmt(s[key],5)
 return <div className="tableWrap portTable">
 <table><thead><tr><th>給電端</th><th>電源 W</th><th>電源へ W</th><th>進行波 W</th><th>戻り波 W</th><th>正味 W</th><th>Z₀ Ω</th><th>負荷 Z Ω <span title="反対側を特性インピーダンスで終端">ⓘ</span></th></tr></thead>
 <tbody>{ports.map(t=><tr key={t}>
 <td>{t==="inner"?"1 · 内側":"2 · 外側"}</td><td>{number("incident_"+t)}</td><td>{number("generator_return_"+t)}</td>
 <td>{number("forward_"+t)}</td><td>{number("out_"+t)}</td><td>{fmt(s["forward_"+t]-s["out_"+t],5)}</td>
 <td>{number("port_impedance_"+t)}</td><td>{complex(s,"device_z_"+t,"z")}</td>
 </tr>)}</tbody></table>
 <table><thead><tr><th>振幅 dB / 位相</th>{ports.flatMap((_,i)=>ports.map((_,j)=><th key={i*2+j}>S{i+1}{j+1}</th>))}</tr></thead>
 <tbody>{[["device_s","装置単体"],["s","整合器を含む"]].map(([key,title])=><tr key={key}><td>{title}</td>
 {ports.flatMap((_,i)=>ports.map((_,j)=><td key={i*2+j}>{complex(s,key+(i+1)+(j+1),"s")}</td>))}</tr>)}</tbody></table>
 <p>{s.mode_conversion!=null?"他モード出力":"非 TEM 戻り電力"} {number("port_non_tem")} W　·　相反性の差 |S₁₂ − S₂₁| {number("s_reciprocity")}　·　負荷 Z は対向ポートを終端した値</p>
 {s.mode_conversion!=null&&<table>
 <thead><tr><th>ポート</th><th>次数</th><th>状態</th><th>遮断 MHz</th><th>β rad/m</th><th>減衰 /m</th><th>出力 W</th></tr></thead>
 <tbody>{ports.flatMap((t,i)=>(d[t+"_cutoff_hz"]||[]).slice(0,Math.max(3,s["propagating_"+t]+1)).map((fc,j)=>
 <tr key={t+j}><td>{i+1}</td><td>{j} {s["port_mode_"+t]===j?"· 選択":""}</td>
 <td>{d[t+"_beta_re"][j]>0?"伝搬":"減衰"}</td><td>{fmt(fc*1e-6,5)}</td>
 <td>{fmt(d[t+"_beta_re"][j],4)}</td><td>{fmt(-d[t+"_beta_im"][j],4)}</td><td>{fmt(d[t+"_mode_power"][j],5)}</td></tr>))}</tbody>
 </table>}
 </div>
}
