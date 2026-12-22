import {useEffect,useRef,useState} from "react"
import * as T from "three"
import {OrbitControls} from "three/addons/controls/OrbitControls.js"
import {bounds,Mesh,rgb,range} from "./types"
export default function Solid({mesh:m,field:f,gasOnly}:{mesh:Mesh,field:ReturnType<typeof range>,gasOnly:boolean}){
 const host=useRef<HTMLDivElement>(null),[error,setError]=useState(false)
 useEffect(()=>{
  if(!host.current)return
  const container=host.current
  let renderer:T.WebGLRenderer
  try{renderer=new T.WebGLRenderer({alpha:true,antialias:true,powerPreference:"high-performance"})}catch{setError(true);return}
  container.appendChild(renderer.domElement)
  const scene=new T.Scene(),camera=new T.PerspectiveCamera(28,1,.001,200)
  const {xmax,zmax,zmin}=bounds(m)
  const positions:number[]=[],colors:number[]=[]
  const center=(zmax+zmin)/2
  const point=(i:number,e:number,angle:number)=>{
   const r=m.xy[2*i],z=m.xy[2*i+1]
   positions.push(Math.cos(angle)*r,z-center,Math.sin(angle)*r)
   const base=(!f.values||gasOnly&&m.material[e])?[87,118,148]:rgb(f.scale(f.values[f.cell?e:i]))
   colors.push(...base.map(v=>Math.pow(v/255,2.2)))
  }
  const cell=new Map<string,number>()
  const id=(a:number,b:number)=>Math.min(a,b)+"_"+Math.max(a,b)
  const start=2.12,end=2*Math.PI-.02
  for(let e=0;e<m.elements;e++){
   const t=[m.tri[3*e],m.tri[3*e+1],m.tri[3*e+2]]
   for(let j=0;j<3;j++){
    point(t[j],e,start);cell.set(id(t[j],t[(j+1)%3]),e)
   }
   for(const i of t)point(i,e,end)
  }
  const steps=64
  for(let k=0;k+2<m.boundary.length;k+=m.bcols){
   const a=m.boundary[k],b=m.boundary[k+1],tag=m.boundary[k+2]
   if(tag===1||tag===6)continue
   const e=cell.get(id(a,b))??0
   for(let j=0;j<steps;j++){
    const t=start+j*(end-start)/steps,u=t+(end-start)/steps
    point(a,e,t);point(b,e,t);point(b,e,u)
    point(a,e,t);point(b,e,u);point(a,e,u)
   }
  }
  const geometry=new T.BufferGeometry()
  geometry.setAttribute("position",new T.Float32BufferAttribute(positions,3));geometry.setAttribute("color",new T.Float32BufferAttribute(colors,3))
  const material=new T.MeshBasicMaterial({vertexColors:true,side:T.DoubleSide})
  const volume=new T.Mesh(geometry,material)
  scene.add(volume)
  const contour=new T.EdgesGeometry(geometry,22)
  const line=new T.LineBasicMaterial({color:0xb0c6e2,transparent:true,opacity:.36})
  scene.add(new T.LineSegments(contour,line))
  const size=Math.max(xmax,(zmax-zmin)*.7)
  camera.position.set(size*2.4,size*2.5,size*4.45)
  const controls=new OrbitControls(camera,renderer.domElement)
  controls.update()
  const render=()=>renderer.render(scene,camera)
  controls.addEventListener("change",render)
  const observer=new ResizeObserver(()=>{
   camera.aspect=container.clientWidth/Math.max(1,container.clientHeight);camera.updateProjectionMatrix()
   renderer.setPixelRatio(Math.min(2,devicePixelRatio))
   renderer.setSize(container.clientWidth,container.clientHeight);render()
  })
  observer.observe(container)
  return ()=>{observer.disconnect();controls.dispose();geometry.dispose();material.dispose();contour.dispose();line.dispose();renderer.dispose();renderer.domElement.remove()}
 },[m,f,gasOnly])
 return <div className="solid" ref={host}>{error&&<div className="empty">WebGL 2 が利用できません。断面表示をお使いください。</div>}</div>
}
