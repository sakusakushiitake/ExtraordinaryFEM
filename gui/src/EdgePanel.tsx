import {useEffect,useRef,useState} from "react"
import {Maximize2,Minimize2,Settings2} from "lucide-react"
import {Chart,type Trace} from "./Chart"
import {api,download,errText,fmt,pc,species,type Result} from "./types"
import "./EdgePanel.css"

type Fields=Record<string,number[]>
type Settings=Record<string,any>
type Map2D=number[][]
type Preview={r:number[],z:number[],phase:number[],mean:Map2D,drop:Map2D[],guard_r:number[],
 charge:Map2D,current:Map2D,tracks:Record<string,Map2D[]>}
export type Edge={kind:"edge",id:string,source:string,case:number|null,study:Settings,
 stats:Record<string,number>,warnings:string[],metadata:{wafer_m:number,powered_m:number,guard_m:number,Te_eV:number},
 collection:Record<string,Record<string,number>>,profiles:Record<string,Fields>,preview:Preview}
type Props={edge:Edge|null,id:string,which?:number,result:Result,busy:boolean,submit:(path:string,body:unknown)=>void}
const BASE_IONS=["Ar_plus","N2_plus","N_plus"]
const EDGE_IONS=[...BASE_IONS,"N4_plus","N3_plus","ArN_plus","ArN2_plus","Ar2_plus"]
// Base ions always; N₄⁺/N₃⁺ only when the parent result has their wafer flux
// (cluster ions on) or a stored study already selected them.
function edgeIons(result:Result,chosen:string[]=[]){
 const has=(k:string)=>k+"_flux" in (result.wafer||{})||k+"_flux" in (result.series||{})
 return EDGE_IONS.filter(k=>BASE_IONS.includes(k)||has(k)||chosen.includes(k))
}
const viewLabels:Record<string,string>={map:"電位降下と軌道",radial_angle:"径方向角度",angle:"全入射角",
 energy:"エネルギー",impact_flux:"着地束",heat_flux:"着地熱流束",iead:"エネルギー・角度分布",
 effective_hits:"有効標本数",charge:"ガード帯電量",current:"ガード電流",status:"粒子の行き先"}
const unit:Record<string,string>={radial_angle:"° · 外向きが正",angle:"°",energy:"eV",impact_flux:"m⁻² s⁻¹",heat_flux:"W/m²",effective_hits:"個"}
const ticks=[0,.25,.5,.75,1]
const colors=["#03162e","#16417c","#1b76a7","#1eacb6","#71d1b1","#f6e087","#fc9e51","#e26748","#f7ded6"]
function color(value:number){
 const x=Math.max(0,Math.min(.99999,value))*(colors.length-1)
 const k=Math.floor(x)
 const channels=(i:number)=>[1,3,5].map(d=>parseInt(colors[i].slice(d,d+2),16))
 const next=channels(k+1)
 return "rgb("+channels(k).map((v,i)=>Math.round(v+(next[i]-v)*(x-k))).join(",")+")"
}
function EdgeMap({e,phase,ion,zoom}:{e:Edge,phase:number,ion:string,zoom:boolean}){
 const p=e.preview,m=e.metadata
 const ref=useRef<HTMLCanvasElement>(null)
 const [hover,H]=useState<number[]|null>(null)
 const r0=zoom?Math.max(0,m.wafer_m-.035):0,r1=zoom?Math.min(p.r[p.r.length-1],m.guard_m+.018):p.r[p.r.length-1]
 const height=p.z[p.z.length-1],field=phase<0?p.mean:p.drop[phase]
 const max=Math.max(1,...field.map(row=>Math.max(...row)))
 const project=(x:number)=>(x-r0)/(r1-r0)
 useEffect(()=>{
  const c=ref.current!,g=c.getContext("2d")!
  const W=c.width,B=c.height
  g.setLineDash([]);g.clearRect(0,0,W,B)
  for(let i=0;i<p.r.length-1;i++){
   const a=project(p.r[i])*W,b=project(p.r[i+1])*W
   if(a>W||b<0)continue
   for(let j=0;j<p.z.length-1;j++){
    const y=B*(1-p.z[j+1]/height)
    const v=.25*(field[j][i]+field[j+1][i]+field[j][i+1]+field[j+1][i+1])
    g.fillStyle=color(Math.sqrt(Math.max(0,v/max)))
    g.fillRect(Math.floor(a),Math.floor(y),Math.ceil(b)-Math.floor(a)+1,Math.ceil(B*(1-p.z[j]/height))-Math.floor(y)+1)
   }
  }
  const paths=Object.entries(p.tracks).filter(([k])=>ion==="all"||ion===k)
  g.lineWidth=1.8
  for(const [name,lines] of paths){
   g.strokeStyle=({Ar_plus:"#fff3d8b8",N2_plus:"#c3fbfcbf",N_plus:"#ffb6dca8",N4_plus:"#ffd166b8",N3_plus:"#b8f2a6b8",
    ArN_plus:"#c6bfffbd",ArN2_plus:"#ffa990cc",Ar2_plus:"#92d6ffbc"} as Record<string,string>)[name]
   for(const line of lines){
    g.beginPath()
    for(const [x,z] of line)g.lineTo(project(x)*W,(1-z/height)*B)
    g.stroke()
   }
  }
  g.setLineDash([7,6]);g.strokeStyle="#fffc"
  for(const x of new Set([m.wafer_m,m.powered_m,m.guard_m])){
   g.beginPath();g.moveTo(project(x)*W,0);g.lineTo(project(x)*W,B);g.stroke()
  }
 },[p,field,ion,zoom])
 function pointer(event:React.MouseEvent<HTMLCanvasElement>){
  const box=event.currentTarget.getBoundingClientRect()
  const x=r0+(r1-r0)*(event.clientX-box.left)/box.width,y=height*(1-(event.clientY-box.top)/box.height)
  const close=(a:number[],v:number)=>a.reduce((best,b,i)=>Math.abs(b-v)<Math.abs(a[best]-v)?i:best,0)
  const i=close(p.r,x),j=close(p.z,y)
  H([p.r[i]*1000,p.z[j]*1000,field[j][i]])
 }
 const bars=[{v:r0,w:m.wafer_m,c:"#3a75c8",t:"ウェハ"},{v:m.wafer_m,w:m.powered_m,c:"#8156bf",t:"延長電極"},
  {v:m.powered_m,w:m.guard_m,c:"#d7912b",t:"ガード"},{v:m.guard_m,w:r1,c:"#52647c",t:"接地"}]
 return <div className="edgeMap">
  <div>
   <canvas width={1800} height={450} ref={ref} onMouseMove={pointer} onMouseLeave={()=>H(null)} aria-label="ウェハ端の電位と軌道"/>
   {ticks.map(t=><span key={t} style={{left:t*100+"%"}}>{fmt(1e3*(r0+t*(r1-r0)),4)}</span>)}
   {ticks.map(t=><i key={t} style={{bottom:t*100+"%"}}>{fmt(1e3*t*height,3)}</i>)}
   <div className="edgeBars">{bars.filter(b=>b.v!==b.w).map(b=>
     <b key={b.t} title={b.t} style={{width:100*(b.w-b.v)/(r1-r0)+"%",background:b.c}}/>)}</div>
   {hover&&<strong>r {fmt(hover[0],5)} · z {fmt(hover[1],4)} mm　{fmt(hover[2],4)} V</strong>}
  </div>
  <aside><b>{fmt(max)} V</b><div style={{background:"linear-gradient(0deg,"+colors.join(",")+")"}}/><b>0 V</b><i>r, z [mm]</i></aside>
 </div>
}
type IEAD={probability:Map2D,energy_edges:number[],angle_edges:number[],hits:number,effective_hits:number,flux:number}
function Angular({e,ion}:{e:Edge,ion:string}){
 const ref=useRef<HTMLCanvasElement>(null)
 const w=+(e.metadata.wafer_m*1000).toFixed(6)
 const [bounds,U]=useState([Math.max(0,w-5),w])
 const [data,S]=useState<IEAD>()
 const [err,E]=useState("")
 function fetchHist(){
  E("");S(undefined)
  api<IEAD>("results/"+e.id+"/iead?ion="+ion+"&r_min="+bounds[0]*.001+"&r_max="+bounds[1]*.001).then(S).catch(t=>E(errText(t)))
 }
 useEffect(fetchHist,[ion,e])
 useEffect(()=>{
  if(!data||!ref.current)return
  const f=data.probability,max=Math.max(...f.flat()),g=ref.current.getContext("2d")!
  f.forEach((row,i)=>row.forEach((v,j)=>{
   g.fillStyle=color(Math.log1p(1000*v/max)/Math.log(1001))
   g.fillRect(j,f.length-1-i,1,1)
  }))
 },[data])
 return <div className="edgeAngular">
  <div>{data&&<><canvas width={data.angle_edges.length-1} height={data.energy_edges.length-1} ref={ref} aria-label="エネルギーと径方向角度の分布"/>
   <span>{fmt(data.energy_edges[data.energy_edges.length-1])} eV</span><i>0 eV</i>
   <b><em>−90°　内向き</em><em>0°</em><em>外向き　＋90°</em></b></>}</div>
  <aside><b>集計する半径 [mm]</b>
    <div><input aria-label="最小半径" type="number" value={bounds[0]} onChange={e=>U([+e.target.value,bounds[1]])}/> –
    <input aria-label="最大半径" type="number" value={bounds[1]} onChange={e=>U([bounds[0],+e.target.value])}/></div>
    <button className="border" onClick={fetchHist}>再集計</button>
    {data&&<div>有効標本数 {fmt(data.effective_hits,4)}{data.effective_hits<100&&<b className="few">　標本不足</b>}<br/>{fmt(data.flux)} m⁻² s⁻¹<br/>相対確率 · 対数色</div>}{err}</aside>
 </div>
}

export function EdgePanel({edge:e,id,which,result,busy,submit}:Props){
 const phases=Array.from({length:Math.max(0,Math.min(512,result.series.wafer_drop.length)-7)},(_,i)=>i+8).filter(n=>result.series.wafer_drop.length%n===0)
 const [edit,X]=useState(!e),[open,O]=useState(false),[ion,I]=useState("all"),[mode,M]=useState("map")
 const [phase,P]=useState(-1),[zoom,Z]=useState(true),[error,E]=useState("")
 const available=edgeIons(result,e?.study?.ions)
 const [cfg,S]=useState<Settings>(e?.study||{boundary:"dielectric",density:"average",permittivity:3.8,thickness:.002,backing_fraction:0,phases:phases.find(n=>n>=32)??phases[phases.length-1],
  samples:10000,launch_extension:0,guard_cells:8,radial_cells:64,axial_cells:64,phase_steps:48,seed:237,
  bins:60,collisions:"phelps",tracks:36,ions:available,thermal:true,max_steps:100000,cell_step:.6})
 const set=(k:string,v:unknown)=>S({...cfg,[k]:v,...(k==="boundary"&&v==="planar"?{density:"average"}:{})})
 function num(k:string,title:string,scale=1){
  return <label>{title}<input aria-label={title} type="number" min="0" step="any" value={+(cfg[k]*scale).toPrecision(9)} onChange={ev=>set(k,+ev.target.value/scale)}/></label>
 }
 function select(k:string,title:string,labels:Record<string,string>){
  return <label>{title}<select aria-label={title} value={cfg[k]} onChange={ev=>set(k,ev.target.value)}>
   {Object.entries(labels).map(([v,label])=><option value={v} key={v}>{label}</option>)}</select></label>
 }
 const lines:Trace[]=[]
 const sampled=!!e?.profiles.all
 const guard=!!e?.preview.guard_r.length
 const ring=!!result.project.geometry.powered_ring_width
 const selected=Object.keys(e?.profiles||{})
 if(e&&!edit){
  const data=e.profiles[ion]
  if(unit[mode]&&data){
   const x=data.r.map(v=>v*1000),y=data[mode]
   const valid=(i:number)=>mode==="effective_hits"||data.effective_hits[i]>=10
   const use=x.map((_,i)=>i).filter(i=>!zoom||(x[i]>=1000*e.metadata.wafer_m-35&&x[i]<=1000*e.metadata.guard_m+10))
   const values=use.map(i=>valid(i)?y[i]:NaN),r=use.map(i=>x[i])
   lines.push({x:r,y:values,label:viewLabels[mode]})
   const se=data[mode+"_se"]
   if(se)for(const sign of [1,-1])lines.push({x:r,y:values.map((v,j)=>v+sign*se[use[j]]),label:sign===1?"+ SE":"− SE",color:"#94afca"})
  }
  if(guard&&(mode==="charge"||mode==="current")){
   const r=e.preview.guard_r,y=e.preview[mode]
   for(const [i,j] of [...new Set([0,Math.floor(r.length/2),r.length-1])].entries())
    lines.push({label:fmt(r[j]*1e3,5)+" mm",x:y.map((_,k)=>360*k/y.length),
      y:y.map(row=>row[j]*(mode==="charge"?1.e6:1)),color:["#176dda","#ce7233","#16867f"][i]})
  }
 }
 const saved=(format:string)=>e&&download(e.id,format).catch(e=>E(errText(e)))
 useEffect(()=>{
  if(!open)return
  const close=(ev:KeyboardEvent)=>{if(ev.key==="Escape")O(false)}
  window.addEventListener("keydown",close)
  return ()=>window.removeEventListener("keydown",close)
 },[open])
 const desc="上面から入射 · イオン密度と電圧波形を固定 · 外周を同一平面に近似 · 設計値への適用は要検証"
 return <div className={"edgePanel specPane"+(open?" edgeFull":"")}>
  <div className="feedControls">
    {e&&<button className="border" onClick={()=>X(!edit)}><Settings2 size={13}/>{edit?"結果":"条件"}</button>}
    {edit?<><b>端部電場と粒子軌道</b>
      <button className="border" disabled={busy||!result.convergence.converged||!phases.length||!cfg.ions.length}
       onClick={()=>submit("results/"+id+"/edge"+(which==null?"":"?case="+which),cfg)}>端部を計算</button>
      {!result.convergence.converged&&<span>収束した基準解が必要です</span>}</>:e&&<>
     <select aria-label="端部の表示" value={mode} onChange={ev=>M(ev.target.value)}>
       {Object.entries(viewLabels).filter(([k])=>k==="map"||(k==="charge"||k==="current"?guard:sampled)).map(([k,v])=><option key={k} value={k}>{v}</option>)}
     </select>
     {sampled&&mode!=="status"&&mode!=="charge"&&mode!=="current"&&<select aria-label="軌道のイオン種" value={ion} onChange={ev=>I(ev.target.value)}>
      {selected.map(k=><option key={k} value={k}>{k==="all"?"全種":species[k+"_flux"]}</option>)}</select>}
     {mode==="map"&&<select aria-label="端部の位相" value={phase} onChange={ev=>P(+ev.target.value)}>
       <option value={-1}>周期平均</option>{e.preview.phase.map((v,i)=><option value={i} key={i}>{fmt(v,4)}°</option>)}</select>}
     {(mode==="map"||unit[mode])&&<label><input type="checkbox" checked={zoom} onChange={ev=>Z(ev.target.checked)}/>端部拡大</label>}
     <button className="link" onClick={()=>saved("h5")}>HDF5</button>
     {sampled&&<button className="link" onClick={()=>saved("csv")}>CSV</button>}
    </>}
    <div className="spacer"/>
    <button aria-label={open?"元のサイズ":"端部パネルを拡大"} className="link" onClick={()=>O(!open)}>{open?<Minimize2 size={16}/>:<Maximize2 size={16}/>}</button>
  </div>
  {edit?<div className="edgeForm">
    <div>
     {select("boundary","ガード",{dielectric:"誘電体・局所容量",linear:"線形電位",planar:"平行平板"})}
     {select("density","イオン密度",cfg.boundary==="planar"?{average:"面平均"}:{average:"面平均",flux:"入射束で補正"})}
     <label>RF 位相数<select aria-label="端部 RF 位相数" value={cfg.phases} onChange={ev=>set("phases",+ev.target.value)}>{phases.map(n=><option key={n}>{n}</option>)}</select></label>
     {num("samples","軌道数 / 種")}
     {num("launch_extension","入射域延長 mm",1000)}
     {num("bins","ウェハ区間数")}
     {cfg.boundary==="dielectric"&&<>{num("permittivity","比誘電率")}{num("thickness","厚さ mm",1000)}{num("backing_fraction","裏面の駆動率 %",100)}</>}
     {select("collisions","イオン衝突",{phelps:"Ar⁺ 模型＋定数",constant:"定数",off:"無衝突"})}
     {num("radial_cells","半径分割")}{num("axial_cells","高さ分割")}{num("guard_cells","ガード分割")}
     {num("seed","乱数シード")}{num("max_steps","軌道ステップ上限")}{num("phase_steps","最小時間分割")}{num("cell_step","移動上限 / 格子")}{num("tracks","表示軌道数")}
     <label>横熱速度<input type="checkbox" checked={cfg.thermal} onChange={ev=>set("thermal",ev.target.checked)}/></label>
     {available.map(k=><label key={k}>{species[k+"_flux"]}<input type="checkbox" checked={cfg.ions.includes(k)}
         onChange={ev=>set("ions",ev.target.checked?[...cfg.ions,k]:cfg.ions.filter((v:string)=>v!==k))}/></label>)}
    </div>
    <p>裏面の駆動率 0% で接地、100% で電極と同電位。入射域の外側への延長には端点のイオン束を仮定します。軌道数 0 で電位のみ計算できます。</p>
   </div>:e&&<>
    {mode==="map"&&<EdgeMap e={e} ion={ion} phase={phase} zoom={zoom}/>}
    {mode==="iead"&&<Angular ion={ion} e={e} key={ion}/>}
    {lines.length>0&&<Chart lines={lines} unit={unit[mode]||(mode==="charge"?"μC/m²":"A/m²")} xunit={guard&&(mode==="charge"||mode==="current")?"°":"mm"}/>}
    {mode==="status"&&<div className="tableWrap"><table><thead><tr><th>種</th><th>ウェハ</th>{ring&&<th>延長電極</th>}<th>ガード</th><th>外周</th><th>帰還</th><th>側方</th><th>未到達</th><th>ウェハ W</th></tr></thead>
     <tbody>{Object.entries(e.collection).map(([k,v])=><tr key={k}><td>{species[k+"_flux"]}</td><td>{pc(v.wafer)}</td>{ring&&<td>{pc(v.ring)}</td>}
       <td>{pc(v.guard)}</td><td>{pc(v.ground)}</td><td>{pc(v.returned)}</td><td>{pc(v.escaped)}</td><td>{pc(v.unresolved)}</td><td>{fmt(v.wafer_power_w,4)}</td></tr>)}</tbody></table>
       <p>入射束で重み付け · 電荷収支 {fmt(e.stats.periodic_charge_defect)} · Poisson 残差 {fmt(e.stats.poisson_defect_v)} V · {fmt(e.stats.seconds)} s</p></div>}
   </>}
  <small title={desc}>{error||(!edit&&e?("入射域 ＋"+fmt(e.study.launch_extension*1000)+" mm　"+(unit[mode]?"有効標本 10 未満は非表示 · SE は標準誤差":"密度固定・平坦面近似")+
   (e.warnings.includes("edge_debye")?" · デバイ長未解像":"")+(e.warnings.includes("ion_sampling")?" · 未到達あり":"")+(e.warnings.includes("edge_reverse")?" · 電場反転に注意":"")):desc)}</small>
 </div>
}
