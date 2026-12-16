import {useEffect,useState} from "react"
import {Download} from "lucide-react"
import {api,Point,Result,label,range,errText,save,hasNode} from "./types"
import {Chart} from "./Chart"
export type ProbeProps={id:string,which?:number,field:string,endpoints:Point[],setPoints:(points:Point[])=>void}
type Profile=Record<string,(number|null)[]>
export function Probe({id,which,field,endpoints,setPoints,res}:ProbeProps&{res:Result}){
 const [data,D]=useState<Profile>()
 const [error,E]=useState("")
 const [gas,G]=useState(hasNode(res,"ne"))
 const {unit,cell}=range(res,field,false)
 const key=(cell?"cells.":"nodes.")+field
 useEffect(()=>{
   let ok=true
   D(undefined);E("")
   const timer=setTimeout(()=>{
    api<Profile>("results/"+id+"/line"+(which===undefined?"":"?case="+which),
     {fields:[key],start:endpoints[0],end:endpoints[1],count:301,material:gas?0:null})
     .then(v=>{if(ok)D(v)}).catch(e=>{if(ok)E(errText(e))})
   },110)
   return()=>{ok=false;clearTimeout(timer)}
 },[id,which,key,endpoints,gas])
 const trace=data?.[key]
 function csv(){
  if(!data||!trace)return
  const rows=trace.map((value,i)=>[data.r[i],data.z[i],data.distance[i],value].join(","))
  save("line_"+field+".csv",new Blob(["\ufeffr_m,z_m,distance_m,"+key+" ["+unit+"]\n"+rows.join("\n")],{type:"text/csv"}))
 }
 return <div className="probePlot">
  <div className="probeControls">
   {endpoints.map((pt,i)=><label key={i}>{i?"終点":"始点"}{pt.map((x,j)=>
    <input key={j+"-"+x} type="number" aria-label={(i?"終点":"始点")+(j?" z":" r")} step=".1" defaultValue={+(x*1000).toPrecision(8)} onKeyDown={e=>{if(e.key==="Enter")e.currentTarget.blur()}} onBlur={e=>{
     const v=Number(e.target.value)
     if(!Number.isFinite(v)||(!j&&v<0)){e.target.value=String(x*1000);return}
     const next=endpoints.map(p=>[...p] as Point);next[i][j]=v*.001;setPoints(next)
    }} />)}</label>)}
   <span>r, z [mm]</span><label><input type="checkbox" checked={gas} onChange={e=>G(e.target.checked)}/>気相のみ</label>
   <div className="spacer"/><button disabled={!trace} onClick={csv} title="測定線を保存"><Download/>CSV</button>
  </div>
  {data&&trace?<Chart lines={[{x:data.distance.map(x=>1000*Number(x)),y:trace.map(x=>x??NaN),label:label(field,res)}]} unit={label(field,res)+" ["+unit+"]"} xunit="mm"/>:<div className="empty">{error||"測定中…"}</div>}
 </div>
}
