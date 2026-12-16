import {useEffect,useRef,useState} from "react"
import {ArrowUpRight, Download, LoaderCircle} from "lucide-react"
import {api,errText,fmt,save,type Result} from "./types"
import "./FeedMap.css"

type Args={id:string,which?:number,res:Result,busy:boolean,apply:(settings:Record<string,any>)=>void}
type Scan={source_converged:boolean,power_form_error:number,coherent:boolean,values:Record<string,number[][]>,
 best:{inner_power_fraction:number,phase_deg:number,efficiency:number}}
type Proposal={matching_inner:number[],matching_outer:number[],status:string,values_per_W:Record<string,number>}
const fractions=Array.from({length:81},(_,i)=>i/80)
const phaseAxis=Array.from({length:73},(_,i)=>(i-36)*5)
const colors=[[26,43,108],[31,94,158],[17,154,178],[71,199,159],[249,212,90],[248,117,75]]
const outputs:Record<string,string>={efficiency:"吸収率",reflected:"反射＋透過",feed_forward:"進行波",dielectric_loss:"誘電体損失",conductor_loss:"導体損失"}
export function FeedMap({id,which,res,busy,apply}:Args){
 const p=res.project.parameters
 const url="results/"+id+"/"
 const suffix=which==null?"":"?case="+which
 const [sync,setSync]=useState(!!p.coherent)
 const [scan,setScan]=useState<Scan>()
 const [metric,setMetric]=useState("efficiency")
 const [picked,select]=useState([Math.round(80*p.inner_power_fraction),Math.round(((((p.phase_deg+180)%360)+360)%360)/5)])
 const [error,fail]=useState(""),[pending,wait]=useState(false)
 const [limit,setLimit]=useState(2)
 const [proposal,propose]=useState<Proposal>()
 const canvas=useRef<HTMLCanvasElement>(null)
 const phases=sync?phaseAxis:[0]
 const [i,j]=[picked[0],sync?picked[1]:0]
 const selected={fraction:fractions[i],phase_deg:phases[j],coherent:sync}
 const repeat=(i:number,j:number)=>{select([Math.max(0,Math.min(80,i)),Math.max(0,Math.min(72,j))]);propose(undefined)}
 useEffect(()=>{
   let accept=true
   fail("");setScan(undefined);propose(undefined)
   api<Scan>(url+"feed-scan"+suffix,{fractions,phases,coherent:sync,reference:"incident",power:res.stats.incident})
    .then(s=>{if(accept)setScan(s)}).catch(e=>{if(accept)fail(errText(e))})
   return ()=>{accept=false}
 },[id,which,sync])
 const v=scan?.coherent===sync?scan.values:undefined
 const val=(a:number,b:number)=>!v?0:metric==="reflected"?v.reflected[b][a]+v.transmitted[b][a]:v[metric][b][a]
 const values=phases.flatMap((_,b)=>fractions.map((_,a)=>val(a,b)))
 const min=Math.min(...values),max=Math.max(...values)
 const label=(x:number)=>metric==="efficiency"?fmt(x*100,4)+"%":fmt(x,4)+" W"
 useEffect(()=>{
  const ctx=canvas.current?.getContext("2d")
  if(!ctx||!v)return
  const data=ctx.createImageData(fractions.length,phases.length)
  values.forEach((value,k)=>{
   const q=(colors.length-1)*Math.max(0,Math.min(1,(value-min)/(max-min||1)))
   const l=Math.min(Math.floor(q),colors.length-2)
   const offset=4*((phases.length-1-Math.floor(k/fractions.length))*fractions.length+k%fractions.length)
   for(let m=0;m<3;m++)data.data[offset+m]=colors[l][m]*(1-(q-l))+colors[l+1][m]*(q-l)
   data.data[offset+3]=255
  })
  ctx.putImageData(data,0,0)
 },[metric,scan,sync])
 function exportCSV(){
  if(!v)return
  const keys=["inner_power_fraction","phase_deg","efficiency","absorbed","reflected","transmitted","dielectric_loss","conductor_loss","feed_forward"]
  const rows=[keys.join(","),...phases.flatMap((_,b)=>fractions.map((_,a)=>keys.map(k=>v[k][b][a]).join(",")))]
  save("fixed-load-"+(sync?"sync":"async")+".csv",new Blob([rows.join("\r\n")],{type:"text/csv"}))
 }
 async function match(){
  fail("");wait(true)
  try{propose(await api<Proposal>(url+"match"+suffix,{...selected,forward_limit:limit}))}
  catch(e){fail(errText(e))}finally{wait(false)}
 }
 function copy(useTuner:boolean){
  apply({inner_power_fraction:fractions[i],coherent:sync,phase_deg:phases[j],microwave_reference:"incident",
   microwave_power:res.stats.incident,...(useTuner&&proposal?{matching:"fixed",matching_inner:proposal.matching_inner,matching_outer:proposal.matching_outer}:{})})
 }
 return <div className="feedScroll"><div className="feed">
  <div className="feedLeft">
   <div className="feedControls">
    <b>負荷固定</b>
    <select disabled={pending} aria-label="給電探索の同期" value={sync?"sync":"async"} onChange={e=>setSync(e.target.value==="sync")}>
     <option value="async">非同期</option><option value="sync">位相同期</option>
    </select>
    <select aria-label="給電探索の表示" value={metric} onChange={e=>setMetric(e.target.value)}>{Object.entries(outputs).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select>
    <button className="icon" disabled={!v} title="探索結果 CSV" aria-label="探索結果 CSV" onClick={exportCSV}><Download/></button>
   </div>
   <div className="feedPlot">
    <div className="feedAxis">{sync?<><span>180°</span><span>0°</span><span>−180°</span></>:<span>平均</span>}</div>
    <div className="feedCanvas">
     <canvas ref={canvas} width={81} height={phases.length} tabIndex={0}
      aria-label="給電応答図。左右で内側電力比、上下で位相を選択"
      onKeyDown={e=>{
       if(!pending&&e.key.startsWith("Arrow")){
        e.preventDefault()
        repeat(i+(e.key==="ArrowLeft"?-1:e.key==="ArrowRight"?1:0),j+(e.key==="ArrowDown"?-1:e.key==="ArrowUp"?1:0))
       }
      }}
      onPointerDown={e=>{if(pending)return
       const rect=e.currentTarget.getBoundingClientRect()
       repeat(Math.floor((e.clientX-rect.left)/rect.width*81),sync?72-Math.floor((e.clientY-rect.top)/rect.height*73):36)
      }}/>
     {v&&<i style={{left:((i+.5)/81*100)+"%",bottom:((j+.5)/phases.length*100)+"%"}}/>}
     <div className="feedTicks"><span>0%</span><span>内側電力比</span><span>100%</span></div>
    </div>
    <div className="feedKey"><span>{label(max)}</span><div/><span>{label(min)}</span></div>
   </div>
  </div>
  <div className="feedRight">
   {error&&<p role="alert">{error}</p>}
   {!v&&!error&&<LoaderCircle className="spin"/>}
   {v&&scan&&<>
    <div className="feedRead"><b>内側 {fmt(fractions[i]*100,4)}% {sync?" / "+phases[j]+"°":""}</b><strong>{label(val(i,j))}</strong></div>
    <div>入射 {fmt(res.stats.incident,5)} W · 吸収 {fmt(v.absorbed[j][i],5)} W · 戻り {fmt(v.reflected[j][i]+v.transmitted[j][i],4)} W</div>
    <div className="feedControls">
     <button className="link" disabled={pending} onClick={()=>{
       const d=v.absorbed.flat(),h=d.indexOf(Math.max(...d))
       repeat(h%81,sync?Math.floor(h/81):36)
     }}>吸収最大点</button>
     <button className="border" disabled={pending||busy} onClick={()=>copy(false)}>入力に反映 <ArrowUpRight/></button>
    </div>
    <div className="feedControls">
     <label>進行波上限 <input aria-label="進行波上限" disabled={pending} type="number" value={limit||""} min={1} max={100000} step={.25} onChange={e=>{setLimit(+e.target.value);propose(undefined)}}/> 倍</label>
     <button className="border" disabled={pending||busy||limit<1||limit>1e5} onClick={match}>{pending?<LoaderCircle className="spin"/>:"整合を探索"}</button>
    </div>
    {proposal&&<div className="feedControls"><b>候補 {fmt(proposal.values_per_W.absorbed*100,4)}% · {fmt(proposal.values_per_W.feed_forward,4)} 倍</b>
     <button className="link" disabled={busy||pending} onClick={()=>copy(true)}>整合も反映</button></div>}
    <small>{!scan.source_converged&&"基準解は未収束です。"}材料・電子分布を固定し、入射電力を一定にした予測です。反映後に再計算してください。</small>
   </>}
  </div>
 </div></div>
}
