import {Layers,Plus} from "lucide-react"
import type {Material} from "../types"
import {NumberBox,Group} from "../controlWidgets"
import type {Kit} from "./kit"

// Material table of the regions.
export function MaterialControls({k}:{k:Kit}){
 const {c,p,set}=k
 return <>
    {c.materials.map((a,i)=>{
     const put=(val:Partial<Material>)=>set({...c,materials:c.materials.map((r,j)=>i===j?{...r,...val}:r)})
     return <Group key={i} name={i+" · "+a.name} icon={<Layers/>} closed={i>1}>
      <input value={a.name} onChange={e=>put({name:e.target.value})}/>
      {([["epsilon_r","比誘電率",""],["loss_tangent","誘電正接",""],["mu_r","比透磁率",""],["conductivity","導電率","S/m"],["source",p.mode==="electrostatic"?"空間電荷":"電流密度",p.mode==="electrostatic"?"C/m³":"A/m²"]] as const).map(([k,l,u])=><NumberBox key={k} label={l} value={a[k]} unit={u} onChange={x=>put({[k]:x})}/>)}
     </Group>})}
    <div className="sectionPad"><button className="border" onClick={()=>set({...c,materials:[...c.materials,{name:"材料 "+c.materials.length,epsilon_r:1,mu_r:1,loss_tangent:0,conductivity:0,source:0}]})}><Plus/>材料を追加</button></div>
 </>
}
