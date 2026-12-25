import {useState} from "react"
import {Antenna,PencilRuler,Plus,Trash2,Triangle,Undo2,Upload} from "lucide-react"
import {api,errText,boundaryNames} from "../types"
import type {Point,Region} from "../types"
import {Select,NumberBox,Group} from "../controlWidgets"
import type {Kit} from "./kit"

// Chamber dimensions, feed / coil geometry and the cross-section sketch editor.
export function GeometryControls({k}:{k:Kit}){
 const {c,g,geo,dim,end,draft,tool,setDraft,setTool,rebuild,report,busy}=k

 const [material,setMat]=useState(1),[boundary,changeBoundary]=useState("ground"),[radius,R]=useState(.002)
 const [operation,op]=useState("paint")
 const layers=Object.fromEntries(c.materials.map((x,i)=>[i,x.name]))
 const edit=(i:number,v:Partial<Region>)=>geo({regions:g.regions.map((r,j)=>i===j?{...r,...v}:r)})
 async function dxf(file:File){
  try{const regions=await api<Region[]>("geometry/dxf?material="+material+"&scale=0.001",await file.arrayBuffer())
   geo({regions:[...g.regions,...regions]});setTool("edit")
  }catch(e){report(errText(e))}
 }
 return <>
    <Group name="チャンバー寸法" icon={<PencilRuler/>}>
     {g.template!=="coax"&&dim("radius","内半径")}{dim("gap","ギャップ")}{dim("wafer_radius","ウェハ半径")}
     {["swp_300mm","icp_300mm","ccp_300mm"].includes(g.template)&&<>
      {dim("powered_ring_width","同電位リング幅")}
      {!!g.powered_ring_width&&<small>平坦な導電リングをウェハ電位に接続。絶縁部はその外側です。</small>}
     </>}
     {dim("window","石英窓厚")}{dim("guard","絶縁幅")}{dim("outlet_width","排気口幅")}{dim("inlet_height","入口高さ")}
    </Group>
    {g.template==="coax"&&<Group name="同軸線路" icon={<Antenna/>}>
     {dim("feed_radii","内部導体半径",0)}{dim("feed_width","線路の幅")}
    </Group>}
    {g.template==="icp_300mm"&&<Group name="誘導コイル" icon={<Antenna/>}>
     {dim("coil_width","巻線の幅")}{dim("coil_height","巻線の高さ")}
     {dim("coil_standoff","窓からの距離")}{dim("shield_height","シールド内高さ")}
     <label className="miniTitle">各ターンの中心半径 [mm]<input key={"coil"+g.rings?.join(",")} defaultValue={(g.rings?.length?g.rings:g.slot_radii).map((x:number)=>+(1e3*x).toFixed(6)).join(", ")} onBlur={e=>{const v=e.target.value.trim();const rings=v?v.split(/[,、\s]+/).map(x=>+x/1000):[];if(!rings.every(Number.isFinite))return report("中心半径は数値で入力してください");geo({rings})}}/></label>
    </Group>}
    {g.template==="swp_300mm"&&<Group name="給電部" icon={<Antenna/>} closed>
     {dim("stage_height","ステージ高さ")}{dim("window_standoff","窓上空隙")}
     <Select label="給電位置" options={{split:"内外独立",coaxial:"中心二重同軸"}} value={g.feed_layout} onChange={v=>geo({feed_layout:v,feed_radii:v==="coaxial"?[.01,.026]:[.015,.126]})}/>
     {g.feed_layout==="coaxial"&&dim("inner_cavity_height","内側空洞高さ")}
     {dim("separator","隔壁厚")}
     {!g.rings?.length&&<>{dim("slot_radii","内スロット半径",0)}{dim("slot_radii","外スロット半径",1)}</>}
     <label className="miniTitle">複数スロットの半径一覧 [mm]<input key={g.rings?.join(",")} defaultValue={g.rings?.map((x:number)=>+(1e3*x).toFixed(6)).join(", ")} placeholder="空欄で標準の2本" onBlur={e=>{const v=e.target.value.trim();const rings=v?v.split(/[,、\s]+/).map(x=>+x/1000):[];if(!rings.every(Number.isFinite))return report("スロット半径は数値で入力してください");geo({rings})}}/></label>
     {dim("slot_width","スロット幅")}
     {dim("plate","板厚")}{dim("cavity_height","空洞高さ")}{dim("divider","分割半径")}
     {dim("feed_radii","内給電半径",0)}{dim("feed_radii","外給電半径",1)}{dim("feed_length","給電路長")}{dim("feed_width","内給電路幅")}{dim("outer_feed_width","外幅 (0 で内と同じ)")}
    </Group>}
    <Group name="断面スケッチ" icon={<Triangle/>}>
     <Select label="ベース" value={g.template} options={{swp_300mm:"SWP",icp_300mm:"ICP",ccp_300mm:"CCP",coax:"同軸線路",circular:"円形導波管",parallel_plate:"平行平板",custom:"手描き・DXF のみ"}} onChange={t=>geo({template:t})}/>
     <Select label="領域材料" value={String(material)} options={layers} onChange={x=>setMat(+x)}/>
     <Select label="演算" value={operation} options={{paint:"上書き",union:"和",subtract:"差",intersect:"積"}} onChange={op}/>
     <div className="flex"><button className="border" onClick={()=>{setTool("poly");setDraft([])}}><Plus/>多角形</button>
     <label className="border file"><Upload/>DXF (mm)<input hidden type="file" accept=".dxf" onChange={e=>{if(e.target.files?.[0])dxf(e.target.files[0]);e.target.value=""}}/></label></div>
     <Select label="境界種別" options={boundaryNames} value={boundary} onChange={changeBoundary}/>
     <button className="border" onClick={()=>{setTool("line");setDraft([])}}>境界を2点で指定</button>
     {tool&&tool!=="edit"&&<>
      <p className="note">断面上で{tool==="line"?"既存の外周上の両端":"頂点"}を選択します。座標は mm 表示です。</p>
      {draft.map(([r,z],i)=><div className="flex" key={i}>{[r,z].map((v,j)=><input key={j} type="number" aria-label={"点"+i+(j?"z":"r")} value={+(v*1000).toFixed(5)} onChange={e=>setDraft(draft.map((a,k)=>i!==k?a:j?[a[0],+e.target.value/1000]:[+e.target.value/1000,a[1]]))}/>)}</div>)}
      <div className="flex"><button className="border" onClick={()=>setDraft([...draft,[0,0]])}>点を追加</button><button className="icon" title="1点戻す" onClick={()=>setDraft(draft.slice(0,-1))}><Undo2/></button></div>
      <button className="primary" disabled={tool==="line"?draft.length!==2:draft.length<3} onClick={()=>{
       if(tool==="line")geo({boundaries:[...g.boundaries,{kind:boundary,start:draft[0],end:draft[1]}]})
       else geo({regions:[...g.regions,{name:"領域 "+(g.regions.length+1),material,points:draft,operation}]})
       setDraft([]);setTool("edit")
      }}>確定</button>
     </>}
     {tool&&<button className="border" onClick={end}>編集を終了</button>}
     {g.regions.map((r,i)=><details key={i}><summary>{r.name} · {r.points.length} 点</summary>
      <Select label="材料" value={String(r.material)} onChange={v=>edit(i,{material:+v})} options={layers}/>
      <NumberBox label="フィレット半径" value={radius} factor={.001} unit="mm" onChange={R}/>
      <div className="points">{r.points.map(([a,b],j)=><div key={j} className="flex">{[a,b].map((u,l)=><input key={l} defaultValue={+(u*1000).toFixed(5)} type="number" onBlur={e=>edit(i,{points:r.points.map((x,k)=>j!==k?x:l?[x[0],+e.target.value/1000]:[+e.target.value/1000,x[1]])})}/>)}
       <button title="角を丸める" onClick={()=>api<Point[]>("geometry/fillet",{points:r.points,index:j,radius}).then(points=>edit(i,{points})).catch(e=>report(errText(e)))}>R</button></div>)}</div>
      <button onClick={()=>geo({regions:g.regions.filter((_,j)=>i!==j)})}><Trash2/>削除</button></details>)}
     {g.boundaries.map((b,i)=><button key={i} onClick={()=>geo({boundaries:g.boundaries.filter((_,j)=>i!==j)})}>{boundaryNames[b.kind]} {i+1}<Trash2/></button>)}
    </Group>
    <div className="sectionPad"><button className="primary full" onClick={rebuild} disabled={busy}>形状を反映・再メッシュ</button></div>
 </>
}
