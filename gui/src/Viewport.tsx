import {useState,useRef,useEffect,useMemo,lazy,Suspense} from 'react'
import {Box,Camera,Focus,Grid2x2,Maximize,Minus,Plus,Waypoints,ArrowUpRight,ScanLine} from "lucide-react"
import {Mesh,Result,Point,fmt,range,gasOnly,colors,rgb,label,bounds,fields,save,Region,Edge} from './types'
import {VectorLayer,vectorChoices} from "./VectorLayer"
const Solid=lazy(()=>import('./Solid'))
const palette=Array.from({length:1024},(_,i)=>rgb(i/1023))
type Props={ringEdge?:number,probe?:Point[],mesh:Mesh|null,res:Result|null,field:string,setField:(s:string)=>void,
 stale:boolean,tool:string,draft:Point[],regions:Region[],edges:Edge[],pick:(p:Point)=>void,
 fitKey:number,busy:boolean}
type Scale=ReturnType<typeof range>
type Mapper={x:(r:number)=>number,y:(z:number)=>number,r:(x:number)=>number,z:(y:number)=>number}
const mats=[[36,66,97],[81,119,156],[50,78,112],[204,129,64],[134,106,180]]
const walls=["","#718dae","#f6c871","#b1c7dd","#37d9ad","#8f9cfa","#86ceee","#50f5de","#72b9ff","#99a9c3","#ff9561","#ea96d5","#54ded4","#8293ab"]
function draw(canvas:HTMLCanvasElement,m:Mesh,res:Result|null,key:string,f:Scale,wire:boolean,mirror:boolean,vector:ReturnType<typeof vectorChoices>[number]|undefined,stream:boolean,zoom:number,offset:Point,draft:Point[],regions:Region[],edges:Edge[],showSketch:boolean,probe?:Point[],ringEdge?:number){
 const dpr=Math.min(2,window.devicePixelRatio),width=canvas.clientWidth,height=canvas.clientHeight
 const w=canvas.width=Math.floor(width*dpr),h=canvas.height=Math.floor(height*dpr)
 const c=canvas.getContext("2d")!
 const {xmax,zmin,zmax}=bounds(m)
 const gap=f.values?89:28,R=mirror?2*xmax:xmax
 const k=Math.min((width-54-gap)/R,(height-88)/(zmax-zmin))*zoom
 const x0=(width+48-gap)/2+offset[0]-(mirror?0:R*k/2),y0=(height-4)/2+(zmax+zmin)/2*k+offset[1]
 const map={x:(x:number)=>x0+x*k,y:(z:number)=>y0-z*k,r:(x:number)=>(x-x0)/k,z:(y:number)=>(y0-y)/k}
 if(k<=0||!Number.isFinite(k))return map
 const signs=mirror?[1,-1]:[1]
 const layer=vector&&!showSketch?new VectorLayer(vector,width,height,dpr):null
 const image=c.createImageData(w,h),pix=image.data
 const only=gasOnly(key,res)
 for(const sign of signs){
  const screen=m.points.map(([r,z])=>[map.x(sign*r)*dpr,map.y(z)*dpr])
  m.triangles.forEach(([a,b,d],e)=>{
   const [ax,ay]=screen[a],[bx,by]=screen[b],[cx,cy]=screen[d]
   const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
   const x1=Math.max(0,Math.floor(Math.min(ax,bx,cx))),x2=Math.min(w-1,Math.ceil(Math.max(ax,bx,cx)))
   const y1=Math.max(0,Math.floor(Math.min(ay,by,cy))),y2=Math.min(h-1,Math.ceil(Math.max(ay,by,cy)))
   layer?.triangle(screen,m.triangles[e],e,m.material[e],sign)
   const material=m.material[e],v=(only&&material!==0)||showSketch?undefined:f.values
   let color=v&&f.cell?palette[Math.round(1023*Math.max(0,Math.min(1,f.scale(v[e]))))]:mats[material%mats.length]
   for(let y=y1;y<=y2;y++)for(let x=x1;x<=x2;x++){
    const s=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/det
    const t=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/det
    if(s<-.0001||t<-.0001||s+t>1.0001)continue
    if(v&&!f.cell){
     const q=s*v[a]+t*v[b]+(1-s-t)*v[d]
     color=palette[Math.round(1023*Math.max(0,Math.min(1,f.scale(q))))]
    }
    const p=(w*y+x)*4
    pix[p]=color[0];pix[p+1]=color[1];pix[p+2]=color[2];pix[p+3]=255
   }
  })
 }
 c.putImageData(image,0,0)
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
  const pt=(i:number)=>[map.x(sign*m.points[i][0]),map.y(m.points[i][1])] as Point
  if(wire){
   c.strokeStyle="#bfdef582";c.lineWidth=.55;c.beginPath()
   for(const [a,b,d] of m.triangles){c.moveTo(...pt(a));c.lineTo(...pt(b));c.lineTo(...pt(d));c.closePath()}
   c.stroke()
  }
  for(const [a,b,tag] of m.boundary){
   if(tag===1)continue
   const [ax,ay]=pt(a),[bx,by]=pt(b)
   const ring=(tag===12||tag===2)&&ringEdge!=null&&(m.points[a][0]+m.points[b][0])*.5>ringEdge
   line(ax,ay,bx,by,ring?"#c7a5ff":walls[tag],tag===12?2.5:tag===2?4:tag===7||tag===8?3:tag===3?1.6:1.2)
   if(tag===2){line(ax,ay+4,bx,by+4,ring?"#8b64b9":"#8c642d",2)}
  }
 }
 layer?.paint(c,stream)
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
 return map
}
function sample(m:Mesh,r:number,z:number,f:Scale){
 if(!f.values)return undefined
 for(let i=0;i<m.triangles.length;i++){
  const [a,b,d]=m.triangles[i],[ax,ay]=m.points[a],[bx,by]=m.points[b],[cx,cy]=m.points[d]
  const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
  const s=((by-cy)*(r-cx)+(cx-bx)*(z-cy))/det,t=((cy-ay)*(r-cx)+(ax-cx)*(z-cy))/det
  if(s<0||t<0||s+t>1||(f.gas&&m.material[i]!==0))continue
  return f.cell?f.values[i]:s*f.values[a]+t*f.values[b]+(1-s-t)*f.values[d]
 }
}
export function Viewport({ringEdge,probe,mesh,res,field,setField,stale,tool,draft,regions,edges,pick,fitKey,busy}:Props){
 const ref=useRef<HTMLCanvasElement>(null),frame=useRef<HTMLDivElement>(null),mapping=useRef<Mapper|null>(null)
 const [wire,setWire]=useState(false),[log,setLog]=useState(false),[vec,setVec]=useState(false)
 const [zoom,Z]=useState(1),[offset,P]=useState<Point>([0,0]),[pos,C]=useState<Point|null>(null)
 const [mirror,M]=useState(true),[solid,S]=useState(false)
 const [vectorId,V]=useState(""),[stream,T]=useState(false)
 const choices=useMemo(()=>vectorChoices(res),[res])
 const selected=choices.find(v=>v.id===vectorId)??choices[0]
 const drag=useRef<Point|null>(null)
 const f=useMemo(()=>range(res,field,log),[res,field,log])
 const showSketch=tool!==""
 const fit=()=>{Z(1);P([0,0])}
 useEffect(()=>{fit();S(false)},[fitKey])
 useEffect(()=>{setLog(false)},[field,res?.mode])
 useEffect(()=>{
  if(!ref.current||!mesh||solid)return
  const paint=()=>{if(ref.current)mapping.current=draw(ref.current,mesh,res,field,f,wire,mirror&&!showSketch,vec?selected:undefined,stream,zoom,offset,draft,regions,edges,showSketch,probe,ringEdge)}
  const observer=new ResizeObserver(paint)
  observer.observe(ref.current);paint()
  return ()=>observer.disconnect()
 },[mesh,res,field,f,wire,mirror,vec,selected,stream,zoom,offset,draft,regions,edges,showSketch,solid,probe,ringEdge])
 const keys=[...new Set([...Object.keys(fields),...Object.keys(res?.nodes||{}),...Object.keys(res?.cells||{})])].filter(k=>res?.nodes[k]||res?.cells[k])
 const zoomBy=(by:number)=>Z(Math.max(.4,Math.min(12,zoom*by)))
 const value=pos&&mesh?sample(mesh,Math.abs(pos[0]),pos[1],f):null
 return <div className="viewport" ref={frame}>
  <div className="bar viewBar">
   <div className="fieldName"><span className="rampIcon"/>{res&&keys.length?<select aria-label="表示する物理量" value={field} onChange={e=>setField(e.target.value)}>{keys.map(k=><option key={k} value={k}>{label(k)}</option>)}</select>:<b>断面形状</b>}</div>
   {res&&<button className={"logButton "+(f.log?"active":"")} onClick={()=>setLog(!log)} title="対数表示">Log</button>}
   <div className="spacer"/>
   <div className="segmented">
    <button className={!solid&&!wire?"active":""} title="断面表示" onClick={()=>{S(false);setWire(false)}}><ScanLine/>断面</button>
    <button className={wire&&!solid?"active":""} title="メッシュ表示" onClick={()=>{S(false);setWire(!wire)}}><Waypoints/>メッシュ</button>
    <button className={solid?"active":""} disabled={showSketch||!mesh} title="回転表示" onClick={()=>S(true)}><Box/>3D</button>
   </div>
   <button className="icon" aria-label="拡大表示" title="全画面表示" onClick={()=>document.fullscreenElement?document.exitFullscreen():frame.current?.requestFullscreen()}><Maximize/></button>
  </div>
  <div className="plot">
   {solid&&mesh?<Suspense fallback={<div className="empty">3D 読み込み中</div>}><Solid mesh={mesh} field={f} gasOnly={gasOnly(field,res)} /></Suspense>:
    <canvas ref={ref} aria-label="軸対称チャンバー断面" className={tool?"drawing":""} onWheel={e=>zoomBy(e.deltaY<0?1.16:1/1.16)}
    onPointerDown={e=>{const r=mapping.current;if(!r)return
     if(showSketch&&e.button===0){pick([Math.max(0,r.r(e.nativeEvent.offsetX)),r.z(e.nativeEvent.offsetY)]);return}
     drag.current=[e.clientX-offset[0],e.clientY-offset[1]];e.currentTarget.setPointerCapture(e.pointerId)}}
    onPointerMove={e=>{const r=mapping.current;if(!r)return
     if(drag.current){P([e.clientX-drag.current[0],e.clientY-drag.current[1]]);return}
     C([r.r(e.nativeEvent.offsetX),r.z(e.nativeEvent.offsetY)])}}
    onPointerUp={()=>drag.current=null} onPointerCancel={()=>drag.current=null} onPointerLeave={()=>C(null)} onDoubleClick={fit}/>}
   {stale&&<div className="stale">条件変更あり · 前回の結果</div>}
   {!solid&&<div className="floatTools">
    <button className="icon" title="拡大" onClick={()=>zoomBy(1.3)}><Plus/></button>
    <button className="icon" title="縮小" onClick={()=>zoomBy(1/1.3)}><Minus/></button>
    <button className="icon" title="全体を表示" onClick={fit}><Focus/></button>
    <button className={"icon "+(mirror?"chosen":"")} title="左右反転展開" onClick={()=>{fit();M(!mirror)}}><Grid2x2/></button>
    {selected&&!showSketch&&<button className={"icon "+(vec?"chosen":"")} title="ベクトルと流線" aria-pressed={vec} onClick={()=>setVec(!vec)}><ArrowUpRight/></button>}
    <button className="icon" title="断面を PNG で保存" onClick={()=>ref.current?.toBlob(b=>b&&save(field+".png",b))}><Camera/></button>
   </div>}
   {vec&&selected&&!showSketch&&!solid&&<div className="vectorTools">
    <select aria-label="ベクトル場" value={selected.id} onChange={e=>V(e.target.value)}>{choices.map(v=><option key={v.id} value={v.id}>{v.title}</option>)}</select>
    <button className={!stream?"active":""} onClick={()=>T(false)}>矢印</button>
    <button className={stream?"active":""} onClick={()=>T(true)}>流線</button>
   </div>}
   {res&&!showSketch&&<div className="legend"><b>{f.unit||field}</b><div style={{background:"linear-gradient(to top,"+colors.map(c=>"rgb("+c.join(",")+")").join(",")+")"}}>
    {[0,.25,.5,.75,1].map(t=><span key={t} style={{bottom:t*100+"%"}}>{fmt(f.log?f.min*(f.max/f.min)**t:f.min+t*(f.max-f.min),3)}</span>)}</div></div>}
   {!mesh&&<div className="empty">{busy?"メッシュを生成中…":"メッシュを生成してください"}</div>}
  </div>
  <div className="coord"><span>{solid?"回転展開 · ドラッグで回転":showSketch?"断面編集 · 1 mm スナップ":mirror?"軸対称 · 左右展開":"軸対称 · r ≥ 0"}</span>
   <span>{pos&&!solid?"r "+(Math.abs(pos[0])*1000).toFixed(2)+"   z "+(pos[1]*1000).toFixed(2)+" mm":""}</span>
   <span>{value!=null?fmt(value,5)+" "+f.unit:""}</span><div className="spacer"/><span>{solid?"3D":Math.round(zoom*100)+" %"}</span>
  </div>
 </div>
}
