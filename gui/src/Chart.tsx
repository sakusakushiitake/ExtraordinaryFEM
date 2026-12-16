import {useState,useId} from "react"
import {fmt} from "./types"
export type Trace={label:string,x:number[],y:number[],color?:string}
type Props={lines:Trace[],unit?:string,xunit?:string,log?:boolean,zero?:boolean}
export function Chart({lines,xunit="",unit="",log=false,zero=false}:Props){
 const [hover,setHover]=useState<number|null>(null)
 const gradient=useId()
 if(!lines[0]?.x.length)return <div className="empty">データがありません</div>
 const tx=lines.flatMap(l=>l.x),ty=lines.flatMap(l=>l.y).filter(Number.isFinite)
 if(!ty.length)return <div className="empty">測定範囲にデータがありません</div>
 const logs=log&&ty.some(y=>y>0)
 const trans=(y:number)=>logs?Math.log10(Math.max(1e-25,Math.abs(y))):y
 let x0=Math.min(...tx),x1=Math.max(...tx),y0=Math.min(...ty.map(trans)),y1=Math.max(...ty.map(trans))
 if(x1===x0)x1++
 if(zero&&!logs)y0=Math.min(0,y0)
 if(y0===y1){y0-=.05*Math.abs(y0)||1;y1+=.05*Math.abs(y1)||1}
 const margin=(y1-y0)*.08;y0-=margin;y1+=margin
 const project=(x:number,y:number)=>[(x-x0)/(x1-x0)*1000,(y1-trans(y))/(y1-y0)*100]
 const path=lines.map(l=>l.x.map((x,i)=>!Number.isFinite(l.y[i])?"":(i&&Number.isFinite(l.y[i-1])?"L":"M")+project(x,l.y[i]).map(q=>q.toFixed(2)).join(",")).join(" "))
 const primary=lines[0],at=hover==null?0:primary.x.reduce((best,x,i)=>Math.abs(x-(x0+hover*(x1-x0)))<Math.abs(primary.x[best]-(x0+hover*(x1-x0)))?i:best,0)
 const base=project(primary.x[at],Number.isFinite(primary.y[at])?primary.y[at]:0)
 const ticks=[0,.25,.5,.75,1]
 return <div className="chart">
  <div className="chartUnit">{unit}</div>
  <div className="chartPlot" onMouseLeave={()=>setHover(null)} onMouseMove={e=>{
   const r=e.currentTarget.getBoundingClientRect();setHover((e.clientX-r.left)/r.width)
  }}>
   {ticks.map(t=><div key={t} className="chartLine" style={{top:100*t+"%"}}><span>{fmt(logs?10**(y1-t*(y1-y0)):y1-t*(y1-y0),3)}</span></div>)}
   {ticks.map(t=><span key={t} className="chartX" style={{left:100*t+"%"}}>{fmt((1-t)*x0+t*x1,4)}</span>)}
   <span className="chartEnd">{xunit}</span>
   <svg viewBox="0 0 1000 100" width="100%" height="100%" preserveAspectRatio="none">
    <defs><linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1"><stop stopColor="#1874e8" stopOpacity=".16"/><stop offset="1" stopColor="#1874e8" stopOpacity=".01"/></linearGradient></defs>
    {primary.y.every(Number.isFinite)&&<path d={path[0]+" L1000,100 L0,100 Z"} fill={"url(#"+gradient+")"}/>}
    {lines.map((line,i)=><path key={i} vectorEffect="non-scaling-stroke" d={path[i]} fill="none" stroke={line.color||"#176dda"} strokeWidth="2.1" strokeLinejoin="round"/>)}
   </svg>
   {hover!=null&&<><div className="cursorLine" style={{left:base[0]/10+"%"}}>{Number.isFinite(primary.y[at])&&<i style={{top:base[1]+"%"}}/>}</div>
    <div className="chartHint" style={{left:Math.min(72,base[0]/10+2)+"%"}}>{fmt(primary.x[at],4)} {xunit}<br/>{lines.map((l,i)=><div key={i}>{l.label} {fmt(l.y[l.x.reduce((best,x,i)=>Math.abs(x-primary.x[at])<Math.abs(l.x[best]-primary.x[at])?i:best,0)],5)}</div>)}</div></>}
  </div>
  {lines.length>1&&<div className="chartKey">{lines.map(l=><span key={l.label} style={{color:l.color||"#176dda"}}>━ {l.label}</span>)}</div>}
 </div>
}
