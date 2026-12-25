import {FlaskConical,GitBranch,Layers,PencilRuler,SlidersHorizontal,Waypoints} from "lucide-react"
import {modes} from "./types"
import {Networks,StudyForm} from "./StudyAndChemistryForms"
import {modeChangeUpdate} from "./controlTransitions"
import {makeKit,type ControlsProps} from "./controls/kit"
import {RfFluidControls} from "./controls/RfFluidControls"
import {PicControls} from "./controls/PicControls"
import {SourceControls} from "./controls/SourceControls"
import {GasControls} from "./controls/GasControls"
import {SilaneControls} from "./controls/SilaneControls"
import {DischargeControls} from "./controls/DischargeControls"
import {SolverControls} from "./controls/SolverControls"
import {PlanarSetup} from "./controls/PlanarSetup"
import {GeometryControls} from "./controls/GeometryControls"
import {MeshControls} from "./controls/MeshControls"
import {MaterialControls} from "./controls/MaterialControls"

const panels=[["physics","物理条件",SlidersHorizontal],["geometry","形状",PencilRuler],["material","材料",Layers],["chemistry","反応",FlaskConical],["mesh","メッシュ",Waypoints],["study","探索",GitBranch]] as const
// Left panel. Each physics family renders its own groups (./controls/), in this order.
export function Controls(props:ControlsProps){
 const k=makeKit(props)
 const {p,panel,setPanel,update,end,planar,fluid,pic}=k
 return <aside className="leftPanel">
  <nav>{panels.map(([id,title,Icon])=><button key={id} aria-label={title} title={title} className={id===panel?"active":""} onClick={()=>{setPanel(id);end()}}><Icon/><span>{title}</span></button>)}</nav>
  <div className="optionPanel" key={panel}>
   {panel==="physics"&&<>
   <div className="sectionPad mode">
    <h3>解析条件</h3>
    <select aria-label="解析モード" value={p.mode} onChange={e=>update(modeChangeUpdate(p,e.target.value))}>
     {Object.entries(modes).filter(([k])=>!["pic","rf_fluid"].includes(k)||planar).map(([k,v])=><option key={k} value={k}>{v}</option>)}
    </select>
   </div>
   {fluid&&<RfFluidControls k={k}/>}
   {pic&&<PicControls k={k}/>}
   <SourceControls k={k}/>
   <GasControls k={k}/>
   <SilaneControls k={k}/>
   <DischargeControls k={k}/>
   <SolverControls k={k}/></>}
   <PlanarSetup k={k}/>
   {!planar&&panel==="geometry"&&<GeometryControls k={k}/>}
   {!planar&&panel==="mesh"&&<MeshControls k={k}/>}
   {!planar&&panel==="material"&&<MaterialControls k={k}/>}
   {!planar&&panel==="chemistry"&&<Networks {...props}/>}
   {panel==="study"&&<StudyForm {...props}/>}
  </div>
 </aside>
}
