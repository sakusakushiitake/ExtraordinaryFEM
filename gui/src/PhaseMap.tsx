import {useEffect,useMemo,useRef,useState} from "react"
import {Result,fmt,rgb} from "./types"
type MapType={label:string,unit:string,fluid:string,cell?:boolean}
const kinds:Record<string,MapType>={
 ne:{label:"電子密度",unit:"m⁻³",fluid:"ne"},
 ni:{label:"Ar⁺ 密度",unit:"m⁻³",fluid:"ni"},
 field:{label:"電場 Ez",unit:"V/m",fluid:"E",cell:true},
 Te:{label:"電子温度",unit:"eV",fluid:"Te"},
 phi:{label:"電位",unit:"V",fluid:"phi"},
 heating:{label:"電子への仕事率",unit:"W/m³",fluid:"heating",cell:true},
 iz:{label:"電離生成率",unit:"m⁻³ s⁻¹",fluid:"iz",cell:true},
}
export function PhaseMap({res,kind}:{res:Result,kind:string}){
 const canvas=useRef<HTMLCanvasElement>(null)
 const [hover,H]=useState<number[]>()
 const series=res.series,fluid=!!series.rf_z
 const z=fluid?series.rf_z:series.pic_z,height=z.at(-1)!*1000
 const selected=fluid||series["pic_xt_"+kind]?kind:"ne"
 const {label:title,unit,fluid:variable,cell}=kinds[selected]
 const perCell=fluid&&cell
 const cols=z.length-(perCell?1:0)
 const field=useMemo(()=>fluid?variable==="Te"?series.rf_energy.map((e,i)=>2/3*e/series.rf_ne[i]):series["rf_"+variable]:series["pic_xt_"+selected],[series,selected,variable,fluid])
 const bins=field.length/cols
 const n=Math.max(240,Math.min(z.length*3,1500))
 const values=useMemo(()=>{
   const v=new Float64Array(n*bins)
   let p=0
   for(let j=0;j<n;++j){
     const h=j*height*.001/(n-1)
     while(p<z.length-2&&z[p+1]<h)++p
     const a=(h-z[p])/(z[p+1]-z[p])
     for(let k=0;k<bins;++k){
       const index=k*cols+p
       v[k*n+j]=perCell?field[index]:field[index]*(1-a)+field[index+1]*a
     }
   }
   return v
 },[z,n,bins,height,field,perCell,cols])
 let lo=Infinity,hi=-Infinity
 for(const v of field){lo=Math.min(v,lo);hi=Math.max(v,hi)}
 useEffect(()=>{
    const c=canvas.current
    if(!c)return
    const ctx=c.getContext("2d")!
    const d=ctx.createImageData(bins,n)
    for(let k=0;k<bins;k++)for(let j=0;j<n;j++){
       const t=(values[k*n+j]-lo)/Math.max(hi-lo,1e-30)
       const a=((n-1-j)*bins+k)*4
       const col=rgb(t)
       for(let i=0;i<3;i++)d.data[a+i]=col[i]
       d.data[a+3]=255
    }
    ctx.putImageData(d,0,0)
    H(undefined)
 },[values,n,bins,lo,hi])
 return <div className="phaseGrid">
   <div className="row"><b>{title} [{unit}]</b>
    {hover&&hover[0]<bins&&hover[1]<n&&<span>{fmt((hover[0]+(fluid?1:.5))*360/bins)}° · {fmt(hover[1]*height/(n-1))} mm · {fmt(values[hover[0]*n+hover[1]],5)}</span>}
    <div className="phaseLegend"><span>{fmt(lo)}</span><i/><span>{fmt(hi)}</span></div>
   </div>
   <div className="phaseBody">
    <canvas width={bins} height={n} aria-label="RF位相と電極間距離" ref={canvas} onMouseLeave={()=>H(undefined)}
      onMouseMove={e=>{const a=e.currentTarget.getBoundingClientRect()
       H([Math.max(0,Math.min(bins-1,Math.floor((e.clientX-a.left)/a.width*bins))),Math.round((1-(e.clientY-a.top)/a.height)*(n-1))])}}/>
    {[0,.25,.5,.75,1].map(x=><span key={x} style={{left:x*100+"%"}}>{x*360}°</span>)}
    {[0,.5,1].map(x=><small key={x} style={{bottom:x*100+"%"}}>{fmt(x*height)} mm</small>)}
   </div>
 </div>
}
