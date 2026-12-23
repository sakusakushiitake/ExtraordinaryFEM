import {useState,useRef,useEffect,useMemo,lazy,Suspense} from 'react'
import {Box,Camera,Focus,Grid2x2,Maximize,Minus,Plus,Waypoints,ArrowUpRight,ScanLine} from "lucide-react"
import {Mesh,Result,Point,fmt,range,normalize,gasOnly,colors,rgb,label,save,Region,Edge,fieldLocation,volumeKeys,preferLog,isVolumeField,isSigned,fieldMeta} from './types'
import {VectorLayer,vectorChoices,vectorData} from "./VectorLayer"
import {createRenderer,type FieldRenderer,type View} from "./WebGLRenderer"
import {spatialIndex} from "./SpatialIndex"
import {useFields} from "./resultStore"
const Solid=lazy(()=>import('./Solid'))
const palette=Array.from({length:1024},(_,i)=>rgb(i/1023))
type Props={ringEdge?:number,probe?:Point[],mesh:Mesh|null,res:Result|null,field:string,setField:(s:string)=>void,
 stale:boolean,tool:string,draft:Point[],regions:Region[],edges:Edge[],pick:(p:Point)=>void,
 fitKey:number,busy:boolean}
type Scale=ReturnType<typeof range>
type Mapper={x:(r:number)=>number,y:(z:number)=>number,r:(x:number)=>number,z:(y:number)=>number}
const walls=["","#718dae","#f6c871","#b1c7dd","#37d9ad","#8f9cfa","#86ceee","#50f5de","#72b9ff","#99a9c3","#ff9561","#ea96d5","#54ded4","#8293ab"]
// Set once WebGL2 fails or its context is lost; later canvases use the CPU raster.
let gpuBroken=false

function layout(width:number,height:number,m:Mesh,legend:boolean,mirror:boolean,zoom:number,offset:Point){
 const {xmax,zmin,zmax}=m.bounds
 const gap=legend?89:28,R=mirror?2*xmax:xmax
 const k=Math.min((width-54-gap)/R,(height-88)/(zmax-zmin))*zoom
 const x0=(width+48-gap)/2+offset[0]-(mirror?0:R*k/2),y0=(height-4)/2+(zmax+zmin)/2*k+offset[1]
 const map:Mapper={x:(x:number)=>x0+x*k,y:(z:number)=>y0-z*k,r:(x:number)=>(x-x0)/k,z:(y:number)=>(y0-y)/k}
 return {gap,k,x0,y0,map}
}
type Overlay={m:Mesh,width:number,height:number,dpr:number,gap:number,k:number,map:Mapper,mirror:boolean,layer:VectorLayer|null,stream:boolean,
 draft:Point[],regions:Region[],edges:Edge[],showSketch:boolean,probe?:Point[],ringEdge?:number}
// Axes, grid, wireframe, boundaries, vectors, probe and sketch: everything crisp
// and sparse goes on a transparent 2D canvas above the field raster.
function overlay(canvas:HTMLCanvasElement,o:Overlay){
 const {m,width,height,dpr,gap,k,map,mirror,layer,draft,regions,edges,showSketch,probe,ringEdge}=o
 canvas.width=Math.floor(width*dpr);canvas.height=Math.floor(height*dpr)
 const c=canvas.getContext("2d")
 if(!c||k<=0||!Number.isFinite(k))return
 const signs=mirror?[1,-1]:[1],{xy,tri,boundary,bcols}=m
 if(layer){
  const sx=new Float32Array(m.nodes),sy=new Float32Array(m.nodes)
  for(const sign of signs){
   for(let i=0;i<m.nodes;i++){sx[i]=map.x(sign*xy[2*i])*dpr;sy[i]=map.y(xy[2*i+1])*dpr}
   for(let e=0;e<m.elements;e++)layer.triangle(sx,sy,tri[3*e],tri[3*e+1],tri[3*e+2],e,m.material[e],sign)
  }
 }
 c.scale(dpr,dpr)
 const line=(x:number,y:number,x2:number,y2:number,color:string,lw=1)=>{
  c.strokeStyle=color;c.lineWidth=lw;c.beginPath();c.moveTo(x,y);c.lineTo(x2,y2);c.stroke()
 }
 c.font="11px 'Segoe UI',sans-serif"
 c.fillStyle="#aabbd1"
 const ticks=[.0001,.0002,.0005,.001,.002,.005,.01,.02,.025,.05,.1,.2,.5,1,2,5].find(x=>x*k>40)||10
 for(let i=Math.floor(map.r(38)/ticks);i<=Math.ceil(map.r(width-gap)/ticks);i++){
  const r=i*ticks,x=map.x(r)
  if(x<38||x>width-gap)continue
  line(x,26,x,height-36,"#8ca6c113")
  c.textAlign="center";c.fillText(String(+(r*1000).toFixed(2)),x,height-17)
 }
 for(let i=Math.floor(map.z(height-33)/ticks);i<=Math.ceil(map.z(20)/ticks);i++){
  const z=i*ticks,y=map.y(z)
  if(y<25||y>height-37)continue
  line(38,y,width-gap,y,"#8ca6c113")
  c.textAlign="right";c.fillText(String(+(z*1000).toFixed(2)),32,y+3)
 }
 c.fillStyle="#b6c9df";c.textAlign="left";c.fillText("z  mm",13,16);c.fillText("r  mm",width-gap+1,height-17)
 for(const sign of signs){
  const px=(i:number)=>map.x(sign*xy[2*i]),py=(i:number)=>map.y(xy[2*i+1])
  for(let j=0;bcols>=3&&j+bcols<=boundary.length;j+=bcols){
   const a=boundary[j],b=boundary[j+1],tag=boundary[j+2]
   if(tag===1)continue
   const ax=px(a),ay=py(a),bx=px(b),by=py(b)
   const ring=(tag===12||tag===2)&&ringEdge!=null&&(xy[2*a]+xy[2*b])*.5>ringEdge
   line(ax,ay,bx,by,ring?"#c7a5ff":walls[tag],tag===12?2.5:tag===2?4:tag===7||tag===8?3:tag===3?1.6:1.2)
   if(tag===2){line(ax,ay+4,bx,by+4,ring?"#8b64b9":"#8c642d",2)}
  }
 }
 layer?.paint(c,o.stream)
 c.setLineDash([5,4]);line(map.x(0),22,map.x(0),height-36,"#d2e2fa7f");c.setLineDash([])
 if(probe&&!showSketch){
  const [[a,b],[d,e]]=probe
  line(map.x(a),map.y(b),map.x(d),map.y(e),"#12284c",3)
  c.setLineDash([6,3]);line(map.x(a),map.y(b),map.x(d),map.y(e),"#ffffff",1.5);c.setLineDash([])
  for(const [x,y] of probe){c.fillStyle="#ffd269";c.beginPath();c.arc(map.x(x),map.y(y),4.5,0,2*Math.PI);c.fill();c.strokeStyle="#142546";c.stroke()}
 }
 if(showSketch){
  for(const r of [...regions,{points:draft,operation:"draw"}]){
   c.beginPath()
   r.points.forEach(([x,y],i)=>i?c.lineTo(map.x(x),map.y(y)):c.moveTo(map.x(x),map.y(y)))
   if(r.operation!=="draw"){c.closePath();c.fillStyle="#6bdef82a";c.fill()}
   c.strokeStyle="#63e4fc";c.lineWidth=1.8;c.stroke()
   c.fillStyle="#fff"
   for(const [x,y] of r.points)c.fillRect(map.x(x)-2.5,map.y(y)-2.5,5,5)
  }
  for(const e of edges)line(map.x(e.start[0]),map.y(e.start[1]),map.x(e.end[0]),map.y(e.end[1]),"#ff8b4a",4)
 }
}
// Grid-bucket point location instead of a scan over all triangles.
function sample(m:Mesh,r:number,z:number,f:Scale){
 const v=f.values
 if(!v||!m.elements)return undefined
 const hit=spatialIndex(m).locate(r,z,f.gas?e=>m.material[e]===0:undefined)
 if(!hit)return undefined
 return f.cell?v[hit.tri]:hit.wa*v[hit.a]+hit.wb*v[hit.b]+hit.wc*v[hit.c]
}
export function Viewport({ringEdge,probe,mesh,res,field,setField,stale,tool,draft,regions,edges,pick,fitKey,busy}:Props){
 const base=useRef<HTMLCanvasElement>(null),ref=useRef<HTMLCanvasElement>(null),frame=useRef<HTMLDivElement>(null),mapping=useRef<Mapper|null>(null)
 const renderer=useRef<FieldRenderer|null>(null),uploaded=useRef<{mesh?:Mesh,values?:ArrayLike<number>}>({})
 const readPos=useRef<HTMLSpanElement>(null),readValue=useRef<HTMLSpanElement>(null),pointer=useRef<Point|null>(null),hoverFrame=useRef(0)
 const [wire,setWire]=useState(false),[log,setLog]=useState(false),[vec,setVec]=useState(false)
 const [scaleOpen,setScaleOpen]=useState(false),[manualMin,setManualMin]=useState(""),[manualMax,setManualMax]=useState("")
 // Signed C4b-2.1 residuals (element_residual_*, mass_residual) are always linear.
 const signed=isSigned(res,field)
 const [zoom,Z]=useState(1),[offset,P]=useState<Point>([0,0])
 const [mirror,M]=useState(true),[solid,S]=useState(false)
 const [vectorId,V]=useState(""),[stream,T]=useState(false)
 const [generation,regenerate]=useState(0)
 const [renderTag,setRenderTag]=useState<{kind:"webgl2"|"canvas2d",adapter?:string}|null>(null)
 const choices=useMemo(()=>vectorChoices(res),[res])
 const selected=choices.find(v=>v.id===vectorId)??choices[0]
 const drag=useRef<Point|null>(null)
 // Boundary-only, surface quadrature and internal (Y6..Y14) fields are never
 // drawn as a volume colour map.
 const drawable=isVolumeField(res,field)
 const where=drawable?fieldLocation(res,field):undefined
 const wanted:[ "nodes"|"cells",string][]=[]
 if(res&&where)wanted.push([where,field])
 if(res&&vec&&selected)wanted.push([selected.location,selected.r],[selected.location,selected.z])
 const {version,error:loadError}=useFields(res,wanted)
 const autoRange=useMemo(()=>range(res,drawable?field:"",log&&!signed),[res,field,log,version,drawable,signed])
 const parsedMin=manualMin.trim()===""?undefined:Number(manualMin)
 const parsedMax=manualMax.trim()===""?undefined:Number(manualMax)
 const hasCustom=manualMin.trim()!==""||manualMax.trim()!==""
 const scaleInvalid=(parsedMin!==undefined&&!Number.isFinite(parsedMin))||(parsedMax!==undefined&&!Number.isFinite(parsedMax))
  ||(hasCustom&&!((parsedMax??autoRange.max)>(parsedMin??autoRange.min)))
  ||(log&&!signed&&parsedMin!==undefined&&parsedMin<=0)
 const f=useMemo(()=>{
  if(!hasCustom||scaleInvalid)return autoRange
  const min=parsedMin??autoRange.min,max=parsedMax??autoRange.max
  const useLog=log&&!signed&&min>0&&max>min
  return {...autoRange,min,max,log:useLog,constant:false,scale:(v:number)=>normalize(v,min,max,useLog,false)}
 },[autoRange,hasCustom,scaleInvalid,parsedMin,parsedMax,log,signed])
 const vectors=useMemo(()=>res&&vec&&selected?vectorData(res,selected):undefined,[res,vec,selected,version])
 const showSketch=tool!==""
 const fit=()=>{Z(1);P([0,0])}
 const latest=useRef({mesh,f})
 latest.current={mesh,f}
 useEffect(()=>{fit();S(false)},[fitKey])
 // Build the hit-test index off the critical path once a mesh is shown.
 useEffect(()=>{if(!mesh?.elements)return;const t=setTimeout(()=>spatialIndex(mesh),250);return()=>clearTimeout(t)},[mesh])
 // Start in the scale the API recommends (log for densities), linear otherwise, and reset manual bounds on field switch.
 useEffect(()=>{setLog(preferLog(res,field));setManualMin("");setManualMax("")},[field,res?.mode])
 // One renderer per canvas element; a lost/broken GPU context remounts the
 // canvas (new key) so the CPU raster can take over without exceptions.
 useEffect(()=>{
  const canvas=base.current
  if(!canvas||solid)return
  const r=createRenderer(canvas,palette,!gpuBroken)
  if(!r){gpuBroken=true;regenerate(g=>g+1);return}
  setRenderTag({kind:r.kind,adapter:r.adapter})
  renderer.current=r;uploaded.current={};canvas.dataset.renderer=r.kind
  const lost=(e:Event)=>{e.preventDefault();gpuBroken=true;regenerate(g=>g+1)}
  canvas.addEventListener("webglcontextlost",lost)
  return()=>{canvas.removeEventListener("webglcontextlost",lost);r.dispose();renderer.current=null;uploaded.current={}}
 },[solid,generation])
 // Readout only: never re-renders React or touches the GPU buffers.
 function hover(){
  hoverFrame.current=0
  const map=mapping.current,at=pointer.current,{mesh:m,f:scale}=latest.current
  if(!readPos.current||!readValue.current)return
  if(!map||!at||!m){readPos.current.textContent="";readValue.current.textContent="";return}
  const r=map.r(at[0]),z=map.z(at[1])
  readPos.current.textContent="r "+(Math.abs(r)*1000).toFixed(2)+"   z "+(z*1000).toFixed(2)+" mm"
  const value=sample(m,Math.abs(r),z,scale)
  readValue.current.textContent=value!=null?fmt(value,5)+" "+scale.unit:""
 }
 const scheduleHover=()=>{if(!hoverFrame.current)hoverFrame.current=requestAnimationFrame(hover)}
 useEffect(()=>()=>cancelAnimationFrame(hoverFrame.current),[])
 function paint(){
  const canvas=ref.current,r=renderer.current
  if(!canvas||!mesh)return
  const width=canvas.clientWidth,height=canvas.clientHeight,dpr=Math.min(2,window.devicePixelRatio)
  const {gap,k,x0,y0,map}=layout(width,height,mesh,f.available,mirror&&!showSketch,zoom,offset)
  mapping.current=map
  if(r){
   if(uploaded.current.mesh!==mesh){r.setMesh(mesh);uploaded.current={mesh}}
   const values=f.values&&f.values.length===(f.cell?mesh.elements:mesh.nodes)?f.values:undefined
   if(uploaded.current.values!==values){r.setField(values);uploaded.current.values=values}
   const view:View={width,height,dpr,k,x0,y0,mirror:mirror&&!showSketch}
   r.render(view,{values,cell:f.cell,gasOnly:gasOnly(field,res),plain:showSketch,min:f.min,max:f.max,log:f.log,constant:f.constant,wire})
  }
  const layer=vectors&&!showSketch?new VectorLayer(vectors,width,height,dpr):null
  overlay(canvas,{m:mesh,width,height,dpr,gap,k,map,mirror:mirror&&!showSketch,layer,stream,draft,regions,edges,showSketch,probe,ringEdge})
  scheduleHover()
 }
 useEffect(()=>{
  if(!ref.current||!mesh||solid)return
  const observer=new ResizeObserver(()=>paint())
  observer.observe(ref.current);paint()
  return ()=>observer.disconnect()
 },[mesh,res,field,f,wire,mirror,vectors,stream,zoom,offset,draft,regions,edges,showSketch,solid,probe,ringEdge,generation])
 useEffect(()=>{if(solid){pointer.current=null;hover()}},[solid])
 function snapshot(){
  const top=ref.current
  if(!top)return
  paint()
  // Composite the field raster and the overlay into one PNG.
  const out=document.createElement("canvas");out.width=top.width;out.height=top.height
  const c=out.getContext("2d")!
  if(base.current&&base.current.width)c.drawImage(base.current,0,0,out.width,out.height)
  c.drawImage(top,0,0)
  out.toBlob(b=>b&&save(field+".png",b))
 }
 const keys=useMemo(()=>volumeKeys(res),[res])
 const zoomBy=(by:number)=>Z(Math.max(.4,Math.min(12,zoom*by)))
 return <div className="viewport" ref={frame}>
  <div className="bar viewBar">
   <div className="fieldName"><span className="rampIcon"/>{res&&keys.length?<select aria-label="表示する物理量" value={field} onChange={e=>setField(e.target.value)}>{keys.map(k=><option key={k} value={k}>{label(k,res)}</option>)}</select>:<b>断面形状</b>}</div>
   {res&&<button className={"logButton "+(f.log?"active":"")} onClick={()=>setLog(!log)} disabled={signed} title={signed?"符号付きの量（"+(fieldMeta(res,field)?.label??field)+"）は線形表示のみ":"対数表示"}>Log</button>}
   {res&&!showSketch&&<button className={"scaleButton "+(scaleOpen||hasCustom?"active":"")} onClick={()=>setScaleOpen(v=>!v)} title="カラープロットの最小・最大スケールを手動設定">範囲{hasCustom?" *":""}</button>}
   <div className="spacer"/>
   <div className="segmented">
    <button className={!solid&&!wire?"active":""} title="断面表示" onClick={()=>{S(false);setWire(false)}}><ScanLine/>断面</button>
    <button className={wire&&!solid?"active":""} title="メッシュ表示" onClick={()=>{S(false);setWire(!wire)}}><Waypoints/>メッシュ</button>
    <button className={solid?"active":""} disabled={showSketch||!mesh} title="回転表示" onClick={()=>S(true)}><Box/>3D</button>
   </div>
   <button className="icon" aria-label="拡大表示" title="全画面表示" onClick={()=>document.fullscreenElement?document.exitFullscreen():frame.current?.requestFullscreen()}><Maximize/></button>
  </div>
  <div className="plot">
   {solid&&mesh?<Suspense fallback={<div className="empty">3D 読み込み中</div>}><Solid mesh={mesh} field={f} gasOnly={gasOnly(field,res)} /></Suspense>:<>
    <canvas key={generation} ref={base} className="fieldLayer" aria-hidden="true"/>
    <canvas ref={ref} aria-label="軸対称チャンバー断面" className={"overlay "+(tool?"drawing":"")} onWheel={e=>zoomBy(e.deltaY<0?1.16:1/1.16)}
    onPointerDown={e=>{const r=mapping.current;if(!r)return
     if(showSketch&&e.button===0){pick([Math.max(0,r.r(e.nativeEvent.offsetX)),r.z(e.nativeEvent.offsetY)]);return}
     drag.current=[e.clientX-offset[0],e.clientY-offset[1]];e.currentTarget.setPointerCapture(e.pointerId)}}
    onPointerMove={e=>{
     if(drag.current){P([e.clientX-drag.current[0],e.clientY-drag.current[1]]);return}
     pointer.current=[e.nativeEvent.offsetX,e.nativeEvent.offsetY];scheduleHover()}}
    onPointerUp={()=>drag.current=null} onPointerCancel={()=>drag.current=null} onPointerLeave={()=>{pointer.current=null;scheduleHover()}} onDoubleClick={fit}/></>}
   {stale&&<div className="stale">条件変更あり · 前回の結果</div>}
   {!solid&&<div className="floatTools">
    <button className="icon" title="拡大" onClick={()=>zoomBy(1.3)}><Plus/></button>
    <button className="icon" title="縮小" onClick={()=>zoomBy(1/1.3)}><Minus/></button>
    <button className="icon" title="全体を表示" onClick={fit}><Focus/></button>
    <button className={"icon "+(mirror?"chosen":"")} title="左右反転展開" onClick={()=>{fit();M(!mirror)}}><Grid2x2/></button>
    {selected&&!showSketch&&<button className={"icon "+(vec?"chosen":"")} title="ベクトルと流線" aria-pressed={vec} onClick={()=>setVec(!vec)}><ArrowUpRight/></button>}
    <button className="icon" title="断面を PNG で保存" onClick={snapshot}><Camera/></button>
   </div>}
   {vec&&selected&&!showSketch&&!solid&&<div className="vectorTools">
    <select aria-label="ベクトル場" value={selected.id} onChange={e=>V(e.target.value)}>{choices.map(v=><option key={v.id} value={v.id}>{v.title}</option>)}</select>
    <button className={!stream?"active":""} onClick={()=>T(false)}>矢印</button>
    <button className={stream?"active":""} onClick={()=>T(true)}>流線</button>
   </div>}
   {res&&!showSketch&&scaleOpen&&<div className={"scaleTools"+(stale?" belowStale":"")}>
    <label>最小<input aria-label="スケール最小値" type="text" inputMode="decimal" className={scaleInvalid?"invalid":""} value={manualMin} placeholder={fmt(autoRange.min,3)} onChange={e=>setManualMin(e.target.value)}/></label>
    <label>最大<input aria-label="スケール最大値" type="text" inputMode="decimal" className={scaleInvalid?"invalid":""} value={manualMax} placeholder={fmt(autoRange.max,3)} onChange={e=>setManualMax(e.target.value)}/></label>
    <button type="button" disabled={!hasCustom} onClick={()=>{setManualMin("");setManualMax("")}} title="自動スケールに戻す">自動</button>
   </div>}
   {res&&!showSketch&&<div className="legend"><b>{f.unit||field}</b><div style={{background:"linear-gradient(to top,"+colors.map(c=>"rgb("+c.join(",")+")").join(",")+")"}}>
    {[0,.25,.5,.75,1].map(t=><span key={t} style={{bottom:t*100+"%"}}>{fmt(f.log?f.min*(f.max/f.min)**t:f.min+t*(f.max-f.min),3)}</span>)}</div></div>}
   {res&&f.available&&!f.values&&!showSketch&&!solid&&<div className="fieldLoading" role="status">{loadError?"読み込み失敗 · "+loadError:"分布を読み込み中…"}</div>}
   {!mesh&&<div className="empty">{busy?"メッシュを生成中…":"メッシュを生成してください"}</div>}
  </div>
  <div className="coord"><span>{solid?"回転展開 · ドラッグで回転":showSketch?"断面編集 · 1 mm スナップ":mirror?"軸対称 · 左右展開":"軸対称 · r ≥ 0"}</span>
   <span ref={readPos}/>
   <span ref={readValue}/><div className="spacer"/>
   {renderTag&&<span title={renderTag.adapter?`描画エンジン: ${renderTag.kind.toUpperCase()} (${renderTag.adapter})`:`描画エンジン: ${renderTag.kind.toUpperCase()}`}>{solid?"GPU · 3D":renderTag.kind==="webgl2"?"GPU · WebGL2":"CPU · 2D"}</span>}
   <span>{solid?"3D":Math.round(zoom*100)+" %"}</span>
  </div>
 </div>
}
