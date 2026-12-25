import {CirclePlus,Trash2,Triangle,Waypoints} from "lucide-react"
import {fmt} from "../types"
import {Select,NumberBox,Group} from "../controlWidgets"
import {RefinementForm} from "../StudyAndChemistryForms"
import type {Kit} from "./kit"

// Mesh generation, local refinement, the refinement study and mesh quality.
export function MeshControls({k}:{k:Kit}){
 const {m,set,mesh,rebuild,busy,c}=k
 return <>
    <Group name="メッシュ生成" icon={<Waypoints/>}>
     <NumberBox label="基準要素寸法" value={m.size} unit="mm" factor={.001} onChange={size=>set({...c,mesh:{...m,size}})}/>
     <Select label="メッシュ方式" value={m.generator||"auto"} options={{auto:"自動",mapped:"整列・三角形",gmsh:"Gmsh"}} onChange={generator=>set({...c,mesh:{...m,generator}})}/>
     <NumberBox label="ウェハ面" unit="mm" factor={.001} value={m.wafer_spacing||0} onChange={wafer_spacing=>set({...c,mesh:{...m,wafer_spacing}})}/>
     <NumberBox label="誘電体界面" unit="mm" factor={.001} value={m.interface_spacing||0} onChange={interface_spacing=>set({...c,mesh:{...m,interface_spacing}})}/>
     <small>0 は境界の寸法倍率を使用</small>
     <NumberBox label="境界の寸法倍率" value={m.wall_factor} min={.03} max={1} onChange={wall_factor=>set({...c,mesh:{...m,wall_factor}})}/>
     <NumberBox label="最大節点数" value={m.max_nodes} onChange={max_nodes=>set({...c,mesh:{...m,max_nodes}})}/>
     {!!(m.radial_bands?.length||m.axial_bands?.length)&&<button className="border" onClick={()=>set({...c,mesh:{...m,radial_bands:[],axial_bands:[]}})}><Trash2/>方向別細分化を解除（{m.radial_bands?.length??0} + {m.axial_bands?.length??0} 帯）</button>}
     <button className="border" onClick={()=>set({...c,mesh:{...m,refine:[...m.refine,[.1,.13,.01,.001]]}})}><CirclePlus/>局所細分化</button>
     {m.refine.map((r,i)=><div className="controls" key={i}>{r.map((t,j)=><NumberBox key={j} label={["半径座標","高さ","領域半径","要素寸法"][j]} value={t} unit="mm" factor={.001} onChange={x=>set({...c,mesh:{...m,refine:m.refine.map((rr,k)=>i!==k?rr:rr.map((a,l)=>l===j?x:a))}})}/>)}
      <button onClick={()=>set({...c,mesh:{...m,refine:m.refine.filter((_,k)=>k!==i)}})}><Trash2/>削除</button></div>)}
     <button className="primary" onClick={rebuild} disabled={busy}>メッシュ生成</button>
    </Group>
    <RefinementForm {...k}/>
    {mesh&&<Group name="メッシュ品質" icon={<Triangle/>}>{Object.entries(mesh.quality).map(([k,v])=><div className="row" key={k}>{k}<b>{fmt(v,5)}</b></div>)}</Group>}
 </>
}
