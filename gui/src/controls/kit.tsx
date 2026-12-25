// Shared control helpers: the parameter update rule, the field widgets and the
// physics-family flags of the current project. Built once per render by Controls.
import {NumberBox,Select,partnerGas,R1_DEFAULTS} from "../controlWidgets"
import {applyParameterUpdate,r1Value} from "../controlTransitions"
import type {Config,Mesh,Point} from "../types"

export type ControlsProps={config:Config,set:(x:Config)=>void,panel:string,setPanel:(x:string)=>void,mesh:Mesh|null,draft:Point[],tool:string,
 setDraft:(x:Point[])=>void,setTool:(x:string)=>void,rebuild:()=>void,report:(e:string)=>void,busy:boolean,study:(path:string,p:any)=>void}
export type Kit=ReturnType<typeof makeKit>

export function makeKit(props:ControlsProps){
 const {config:c,set}=props
 const p=c.parameters,g=c.geometry,m=c.mesh
 const update=(v:Record<string,any>)=>set({...c,parameters:applyParameterUpdate(p,v)})
 const geo=(v:Record<string,any>)=>set({...c,geometry:{...g,...v}})
 const number=(k:string,l:string,u="",s=1,low?:number,high?:number)=><NumberBox label={l} value={p[k]} unit={u} factor={s} onChange={v=>update({[k]:v})} min={low} max={high}/>
 const dim=(k:string,l:string,i=-1)=><NumberBox label={l} unit="mm" value={i<0?g[k]:g[k][i]} factor={.001} onChange={v=>geo({[k]:i<0?v:g[k].map((x:number,j:number)=>j===i?v:x)})}/>
 const options=(k:string,l:string,o:Record<string,string>)=><Select label={l} value={String(p[k])} onChange={x=>update({[k]:x==="true"?true:x==="false"?false:x})} options={o}/>
 const split=(title:string,left:string,right:string,t:number,change:(v:number)=>void)=><div className="split">
  <div>{title}<span className="spacer"/><b>{left} {Math.round(100*t)}%</b><span>/</span><b>{right} {Math.round(100*(1-t))}%</b></div>
  <input aria-label={title} type="range" min="0" max="100" value={Math.round(t*100)} onChange={e=>change(Number(e.target.value)/100)} style={{background:"linear-gradient(to right,#1869da "+t*100+"%,#9dd4eb "+t*100+"%)"}}/>
 </div>
 const end=()=>{props.setTool("");props.setDraft([])}
 const pic=p.mode==="pic",fluid=p.mode==="rf_fluid",planar=pic||fluid
 const gas=["swp","icp","ccp","dc_glow"].includes(p.mode),wave=["swp","microwave","edge"].includes(p.mode)
 const partner=partnerGas(p.gas),oxygen="O2" in p.gas,silane="SiH4" in p.gas
 const diluent="He" in p.gas?"He":"Ar"
 const hydrogen="H2" in p.gas,general=oxygen||hydrogen||diluent==="He"
 // R1 controls with their schema defaults (omitted from the JSON while unchanged).
 const r1=(k:string)=>r1Value(p,R1_DEFAULTS,k)
 // Every SiH4 project is the explicit-H₂⁺ R1 physical model.
 const silylBad=silane&&Number(r1("silyl_sticking"))>Number(r1("silyl_loss"))
 const filmH=Number(r1("film_hydrogen_fraction"))||0
 const research=silane&&(r1("silyl_non_growth_branch")!=="coverage_split"||filmH>0||Number(r1("electron_heat_fraction"))>0||
  Number(r1("slip_length_mfp"))>0||Number(r1("temperature_jump_mfp"))>0||r1("r1_signed_potential")===true||Number(p.h2_plus_rate_scale??1)!==1)
 return {...props,c,p,g,m,update,geo,number,dim,options,split,end,pic,fluid,planar,gas,wave,partner,oxygen,silane,diluent,hydrogen,general,
  r1,silylBad,filmH,research}
}
