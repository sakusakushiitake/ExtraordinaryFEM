import {useState} from "react"
import {Chart,type Trace} from "./Chart"
import {fmt,save,type Result} from "./types"

export type Spectrum={kind:"spectrum",source:string,case:number|null,retuned:boolean,frequency_Hz:number[],
 values:Record<string,number[]>,peak_absorption_at_Hz:number,peak_absorption_W:number,max_power_error:number,
 source_converged:boolean}
export type SweepUI={spectrum:Spectrum|null,submit:(path:string,body:unknown)=>void}
type Args=SweepUI&{id:string,which?:number,result:Result,busy:boolean}
export function SpectrumPanel({spectrum:s,submit,id,which,result,busy}:Args){
 const f=result.project.parameters.microwave_frequency/1e6
 const [lo,L]=useState(s?s.frequency_Hz[0]*1e-6:+(f*.95).toFixed(3))
 const [hi,H]=useState(s?s.frequency_Hz[s.frequency_Hz.length-1]*1e-6:+(f*1.05).toFixed(3))
 const [n,N]=useState(s?.frequency_Hz.length??41)
 const [retune,R]=useState(!!s?.retuned),[mode,M]=useState("power")
 const valid=n>=2&&n<=4096&&Number.isInteger(n)&&lo>0&&hi>lo&&hi<=1e5
 function scan(){
  submit("results/"+id+"/spectrum"+(which==null?"":"?case="+which),
    {frequencies:Array.from({length:n},(_,i)=>(lo+(hi-lo)*i/(n-1))*1e6),retune})
 }
 function download(){
  if(!s)return
  const keys=Object.keys(s.values)
  const rows=[["frequency_Hz",...keys].join(","),...s.frequency_Hz.map((x,i)=>[x,...keys.map(k=>s.values[k][i])].join(","))]
  save("spectrum.csv",new Blob([rows.join("\r\n")],{type:"text/csv"}))
 }
 const lines:Trace[]=[]
 if(s){
  const x=s.frequency_Hz.map(f=>f/1.e6),v=s.values
  if(mode==="power"){
   lines.push({label:"吸収",x,y:v.absorbed},{label:"反射",x,y:v.reflected,color:"#db8732"})
   if(v.transmitted.some(i=>i>1.e-6))lines.push({label:"透過",x,y:v.transmitted,color:"#24a08e"})
  }else if(mode==="loss"){
   lines.push({label:"誘電体",x,y:v.dielectric_loss},{label:"導体",x,y:v.conductor_loss,color:"#db8732"})
  }else if(mode==="s"||mode==="device_s"){
   const two=result.stats.port_impedance_outer>0
   for(const [i,key] of (two?["11","22","21"]:["11"]).entries()){
    const a=v[mode+key+"_re"],b=v[mode+key+"_im"]
    lines.push({x,y:a.map((r,j)=>20*Math.log10(Math.max(1.e-12,Math.hypot(r,b[j])))),label:"S"+key,color:["#176dda","#db8732","#24a08e"][i]})
   }
  }else{
   lines.push({label:"進行",x,y:v.feed_forward},{label:"戻り",x,y:v.feed_backward,color:"#db8732"})
  }
 }
 return <div className="specPane">
  <div className="feedControls">
   <b>負荷固定</b>
   <input type="number" aria-label="開始 MHz" value={lo||""} onChange={e=>L(+e.target.value)}/>–
   <input type="number" aria-label="終了 MHz" value={hi||""} onChange={e=>H(+e.target.value)}/> MHz
   <input type="number" aria-label="周波数の点数" min={2} max={4096} value={n||""} onChange={e=>N(+e.target.value)}/> 点
   {result.project.parameters.matching==="automatic"&&<label><input type="checkbox" checked={retune} onChange={e=>R(e.target.checked)}/>再整合</label>}
   <button className="border" disabled={busy||!valid} onClick={scan}>周波数掃引</button>
   {s&&<><select aria-label="周波数応答の表示" value={mode} onChange={e=>M(e.target.value)}>
    <option value="power">電力</option><option value="s">電源 S</option><option value="device_s">給電端 S</option>
    <option value="loss">損失</option><option value="guide">給電部電力</option></select>
    <button className="link" title="周波数応答を保存" onClick={download}>CSV</button></>}
  </div>
  {s?<><Chart lines={lines} unit={mode==="s"||mode==="device_s"?"dB":"W"} xunit="MHz"/>
   <small>{s.source_converged?"":"基準解は未収束 · "}{s.retuned?"各点で整合":"整合器固定"} · 掃引点内の最大吸収 {fmt(s.peak_absorption_W,5)} W @ {fmt(s.peak_absorption_at_Hz/1e6,6)} MHz · 収支誤差 {fmt(s.max_power_error)}</small></>:
   <div className="empty">基準解の電子密度と衝突周波数を固定して電磁場を解きます。<br/>放電状態の追従も含める場合は設計探索で周波数を変更してください。</div>}
 </div>
}
