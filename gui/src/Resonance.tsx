import { useEffect, useMemo, useRef, useState } from "react"
import { Download } from "lucide-react"
import { Result, fmt, pc, rgb, save } from "./types"
import "./Resonance.css"

type Metric=[string,string,number]
const metrics:Record<string, Metric>={
 width:["共鳴層幅 Δ","mm",1e3], collision_width:["衝突のみの幅","mm",1e3],
 kick_fraction:["速度変化 / 熱速度","%",100], transit_ratio:["通過時間 ωτ","",1],
 cold_field_rms:["法線電場の推定値","V/m",1], normal_current_rms:["法線電流密度","A/m²",1],
 density_scale:["密度勾配長","mm",1e3], resolution:["層幅あたりの要素数","",1],
 Te:["電子温度","eV",1], nu:["衝突周波数","10⁶ s⁻¹",1e-6],nu_conv:["熱対流周波数","10⁶ s⁻¹",1e-6],
}
function csv(r:Result){
 const keys=Object.keys(r.series).filter(k=>k.startsWith("resonance_"))
 const rows=[keys.map(k=>k.slice(10)).join(",")]
 for(let j=0;j<r.series.resonance_r.length;j++)rows.push(keys.map(k=>r.series[k][j]).join(","))
 save("critical-surface-si.csv",new Blob([rows.join("\r\n")],{type:"text/csv"}))
}
export function Resonance({r}:{r:Result}){
 const canvas=useRef<HTMLCanvasElement>(null)
 const [which,select]=useState("width"),[focus,hover]=useState<number>()
 const d=r.series,s=r.stats
 const [label,unit,factor]=metrics[which]
 const {values,low,high,transform,extent}=useMemo(()=>{
   const source=which==="resolution"?d.resonance_width.map((v,j)=>v/d.resonance_h[j]):d["resonance_"+which]
   const values=source.map(x=>x*factor)
   let low=Infinity,high=-Infinity
   for(const x of values){low=Math.min(low,x);high=Math.max(high,x)}
   const transform=(x:number)=>high>low?(x-low)/(high-low):.5
   let right=0,top=-Infinity,bottom=Infinity
   const {boundary,bcols,xy}=r.mesh
   for(let k=0;k+1<boundary.length;k+=bcols)for(const j of [boundary[k],boundary[k+1]]){
      const x=xy[2*j],y=xy[2*j+1]
      right=Math.max(right,x);top=Math.max(top,y);bottom=Math.min(bottom,y)
   }
   return {values,low,high,transform,extent:[right,bottom,top]}
 },[r,which,d,factor])
 useEffect(()=>{
   const c=canvas.current!,ctx=c.getContext("2d")!
   const [right,bottom,top]=extent
   const size=()=>[c.clientWidth,c.clientHeight]
   const x=(v:number,w:number)=>44+(w-65)*v/right
   const y=(v:number,h:number)=>h-22-(h-33)*(v-bottom)/(top-bottom)
   function draw(){
     const dpi=window.devicePixelRatio||1
     const [w,h]=size()
     c.width=w*dpi;c.height=h*dpi;ctx.scale(dpi,dpi)
     ctx.font='11px "Segoe UI", sans-serif'
     ctx.fillStyle="#657a93";ctx.strokeStyle="#e8eef4";ctx.lineWidth=1
     ctx.textBaseline="middle";ctx.textAlign="right"
     for(let i=0;i<=2;i++){
       const z=bottom+(top-bottom)*i/2,b=y(z,h)
       ctx.fillText(fmt(z*1000,4),39,b)
       ctx.beginPath();ctx.moveTo(44,b);ctx.lineTo(w-21,b);ctx.stroke()
     }
     ctx.textAlign="center"
     for(let i=0;i<=4;i++){
       const radius=right*i/4,a=x(radius,w)
       ctx.fillText(fmt(radius*1000,4),a,h-9)
       ctx.beginPath();ctx.moveTo(a,11);ctx.lineTo(a,h-22);ctx.stroke()
     }
     ctx.strokeStyle="#9eb1c8";ctx.lineWidth=1.1
     ctx.beginPath()
     const {boundary,bcols,xy}=r.mesh
     for(let k=0;k+1<boundary.length;k+=bcols){
       const a=boundary[k],b=boundary[k+1]
       ctx.moveTo(x(xy[2*a],w),y(xy[2*a+1],h))
       ctx.lineTo(x(xy[2*b],w),y(xy[2*b+1],h))
     }
     ctx.stroke();ctx.lineCap="round";ctx.lineWidth=3.4
     values.forEach((value,i)=>{
       ctx.strokeStyle="rgb("+rgb(transform(value)).join(",")+")"
       ctx.beginPath();ctx.moveTo(x(d.resonance_r1[i],w),y(d.resonance_z1[i],h))
       ctx.lineTo(x(d.resonance_r2[i],w),y(d.resonance_z2[i],h));ctx.stroke()
     })
   }
   function onMove(e:PointerEvent){
     const [w,h]=size()
     let k=0,best=Infinity
     for(let j=0;j<values.length;j++){
       const dist=(x(d.resonance_r[j],w)-e.offsetX)**2+(y(d.resonance_z[j],h)-e.offsetY)**2
       if(dist<best){best=dist;k=j}
     }
     hover(k)
   }
   const ro=new ResizeObserver(draw)
   ro.observe(c)
   c.addEventListener("pointermove",onMove)
   return ()=>{ro.disconnect();c.removeEventListener("pointermove",onMove)}
 },[d,extent,values,transform,r])
 return <div className="resonanceView">
   <div className="criticalPlot">
     <div>
      <select aria-label="共鳴層の指標" value={which} onChange={e=>select(e.target.value)}>
       {Object.entries(metrics).map(([k,[l,u]])=><option key={k} value={k}>{l}{u?" ["+u+"]":""}</option>)}
      </select>
      <span>{fmt(low)}</span><i style={{background:"linear-gradient(90deg,"+Array.from({length:16},(_,j)=>"rgb("+rgb(j/15).join(",")+")").join(",")+")"}}/>
      <span>{fmt(high)}</span>
     </div>
     <canvas ref={canvas} aria-label={"臨界密度面の"+label} onPointerLeave={()=>hover(undefined)}/>
     <span>{focus!=null&&focus<values.length?
       <>r {fmt(d.resonance_r[focus]*1000,5)} · z {fmt(d.resonance_z[focus]*1000,5)} mm　<b>{fmt(values[focus],5)} {unit}</b></>:
       "横軸 r · 縦軸 z  [mm]　ポインターで位置と値を確認"}</span>
   </div>
   <div className="criticalDetails">
     <header>臨界密度面 <button className="link" onClick={()=>csv(r)} title="座標と推定値を SI 単位で保存。電子温度は eV"><Download size={13}/> CSV</button></header>
     <dl>
       <dt>実効臨界密度</dt><dd>{fmt(s.resonance_density,4)} m⁻³</dd>
       <dt>面積平均の層幅</dt><dd>{fmt(s.resonance_width*1e3)} mm</dd>
       <dt title="法線方向の要素幅が層幅の1/3を上回る面積の割合">解像不足</dt><dd>{pc(s.resonance_unresolved_fraction)}</dd>
       <dt>熱対流が支配的</dt><dd>{pc(s.resonance_convective_fraction)}</dd>
       <dt>速度変化が20%超</dt><dd>{pc(s.resonance_kick_fraction)}</dd>
     </dl>
     <p>希薄側へ熱速度で通過する電子の線形近似。各割合は面積で加重。加熱への加算はありません。</p>
     {r.metadata.resonance_mesh==="transport"&&<p>輸送格子での推定です。SDK の wave_solution() で細分化した格子も調べられます。</p>}
     {s.resonance_wide_fraction>.01&&<p>薄層近似の適用に注意してください。実効周波数が角周波数の25%を超える面積が {pc(s.resonance_wide_fraction)} あります。</p>}
   </div>
 </div>
}
