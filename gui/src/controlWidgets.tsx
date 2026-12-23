import {useEffect,useState,ReactNode} from "react"
import {ChevronDown,ChevronRight} from "lucide-react"
import {api,errText} from "./types"

type SelectProps={label:string,options:Record<string,string>,value:string,onChange:(x:string)=>void,disabled?:boolean,title?:string}

// Gas mixture helpers. The model allows a noble gas with one molecular partner (N2, O2
// or SiH4; "O2" selects the electronegative GeneralPlasma solver, "SiH4" the
// self-consistent PECVD CoupledDriver). Editing the mixture must keep the
// partner that is present, even at a zero fraction.
export const gasNames:Record<string,string>={Ar:"Ar",He:"He",N2:"N₂",O2:"O₂",H2:"H₂",SiH4:"SiH₄"}
export function partnerGas(gas:Record<string,number>){
 return "SiH4" in gas?"SiH4":"O2" in gas?"O2":"H2" in gas?"H2":"N2" in gas?"N2":Object.keys(gas).find(k=>k!=="Ar")??"N2"
}
export function mixGas(gas:Record<string,number>,fraction:number){
 const partner=partnerGas(gas)
 return {["He" in gas?"He":"Ar"]:fraction,[partner]:+(1-fraction).toFixed(8)}
}

export function Select({label,options,value,onChange,disabled,title}:SelectProps){
 return <label className="control" title={title}><span>{label}</span><select aria-label={label} value={value} disabled={disabled} onChange={e=>onChange(e.target.value)}>{Object.entries(options).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
}

// A setting the R1 (SiH₄/Ar CoupledDriver) backend fixes or rejects: shown with its
// enforced value and the reason, never as an editable control that would be ignored.
export function Fixed({label,value,why}:{label:string,value:string,why:string}){
 return <div className="control fixedSetting" title={why} aria-label={label+"（R1 固定）"} data-r1-fixed={label}><span>{label}</span><b>{value}</b></div>
}

// Schema defaults of the R1 controls (config.py Controls): the API omits them from
// the project JSON while they hold their default value.
export const R1_DEFAULTS:Record<string,string|number|boolean|null>={chemistry_profile:"reference",h2_plus_model:"qssa",abstraction_rate:"arthur_miles",silyl_sticking:.09,
 silyl_loss:.26,inlet_bc:"total_species_flux",deposition_wall:"wafer_and_chamber",outlet_backflow_policy:"reject",
 neutral_transport:"common",collision_profile:"reference",r1_linear_tolerance:1e-5,negative_ion_temperature:0,film_density:2329,
 silyl_non_growth_branch:"coverage_split",film_hydrogen_fraction:0,hydrogenated_density:null,electron_heat_fraction:0,
 slip_length_mfp:0,temperature_jump_mfp:0,r1_signed_potential:false}

// C4c-2 settings that only r1_physical accepts (config.py): reset whenever the profile
// leaves r1_physical, so the saved project always passes the backend validation.
// r1_min_field_td and h2_plus_rate_scale are research knobs kept out of the GUI (Advisor #5 §9.3).
export const R1_PHYSICAL_ONLY={silyl_non_growth_branch:"coverage_split",film_hydrogen_fraction:0,hydrogenated_density:null,
 electron_heat_fraction:0,slip_length_mfp:0,temperature_jump_mfp:0,r1_signed_potential:false,energy_cells:480,
 collision_dataset_id:null,collision_dataset_version:null,collision_raw_sha256:null,collision_normalized_sha256:null}

// Default a-Si:H density paired with a nonzero film H fraction (the backend requires both or neither).
export const DEFAULT_HYDROGENATED_DENSITY=2200

// GET /v1/collisions/registered: verified pins of the user's registry (never local paths).
type Pin={dataset_id:string,version:string,raw_sha256:string,normalized_sha256:string,source?:string|null,license?:string|null,hybrid?:boolean,synthetic?:boolean,parameters:Record<string,string>}
type Registry={configured:boolean,available?:boolean,message?:string|null,datasets:Pin[],invalid_entries?:number}
let registryRequest:Promise<Registry>|null=null
function useRegistry(){
 const [data,set]=useState<Registry|null>(null)
 useEffect(()=>{
  let live=true
  registryRequest??=api<Registry>("collisions/registered").catch(e=>{registryRequest=null;return {configured:false,datasets:[],message:errText(e)}})
  registryRequest.then(v=>{if(live)set(v)})
  return ()=>{live=false}
 },[])
 return data
}

// Read-only selection of a registered, verified collision catalogue. Registration
// needs a local file and is done with the Python API, never from the browser.
export function RegisteredCollisions({p,update}:{p:Record<string,any>,update:(v:Record<string,any>)=>void}){
 const registry=useRegistry()
 const pins=registry?.datasets??[]
 const current=p.collision_dataset_id?p.collision_dataset_id+"@"+p.collision_dataset_version:""
 const options:Record<string,string>={"":"組み込み（合成 R1 データ）"}
 for(const x of pins)options[x.dataset_id+"@"+x.version]=x.dataset_id+" @ "+x.version+(x.hybrid?" · hybrid":"")+" · "+x.raw_sha256.slice(0,8)
 if(current&&!(current in options))options[current]=current+"（この環境の登録に見つかりません）"
 const choose=(key:string)=>{
  const pin=pins.find(x=>x.dataset_id+"@"+x.version===key)
  update(pin?{...pin.parameters}:{collision_dataset_id:null,collision_dataset_version:null,collision_raw_sha256:null,collision_normalized_sha256:null})
 }
 return <>
  <Select label="登録済み衝突データ" value={current} options={options} onChange={choose} disabled={!registry}
   title="collision_dataset_id / version / raw・normalized SHA-256 · 登録済みで検証できた固定ピンのみ（読み取り専用）"/>
  <small className="note" data-registry={registry?.configured?"configured":"unset"}>{!registry?"登録済み衝突データを確認しています…":!registry.configured?
   "EFEM_COLLISION_REGISTRY が未設定のため、組み込みの合成データのみ使用できます。":registry.available===false?"衝突データ登録を利用できません: "+(registry.message??""):
   pins.length?"内容ハッシュで固定した登録データです。登録はローカルの Python API（CollisionRegistry）で行います。"+(registry.invalid_entries?" 検証できない登録 "+registry.invalid_entries+" 件は表示しません。":""):
   "検証済みの登録データがありません。"}</small>
 </>
}

export function NumberBox({label,value,onChange,unit="",factor=1,min,max}:{label:string,value:number,onChange:(x:number)=>void,unit?:string,factor?:number,min?:number,max?:number}){
 const scaled=value/factor
 const str=Math.abs(scaled)>1e7||Math.abs(scaled)>0&&Math.abs(scaled)<1e-4?
  Number(scaled.toPrecision(10)).toExponential():String(+scaled.toPrecision(10))
 const [text,set]=useState(str)
 useEffect(()=>set(str),[str])
 function apply(){
  const num=Number(text)
  if(text.trim()!==""&&Number.isFinite(num)&&!(min!=null&&num<min)&&!(max!=null&&num>max)){
   if(str!==text)onChange(num*factor)
  }else set(str)
 }
 return <label className="control"><span>{label}</span><span className="number"><input aria-label={label} type="number" min={min} max={max} value={text} step="any" onChange={e=>set(e.target.value)} onBlur={apply} onKeyDown={e=>{if(e.key==="Enter")e.currentTarget.blur()}}/>{unit&&<span>{unit}</span>}</span></label>
}

export function Group({name,icon,children,closed=false}:{name:string,icon:ReactNode,children:ReactNode,closed?:boolean}){
 const [open,set]=useState(!closed)
 return <section className="group"><button className="groupTitle" onClick={()=>set(!open)} aria-expanded={open}>{icon}{name}<span className="spacer"/>{open?<ChevronDown/>:<ChevronRight/>}</button>{open&&<div className="controls">{children}</div>}</section>
}

// GET /v1/capabilities: detected CPU thread budget and OpenCL GPU devices.
type Capabilities={cpu_cores?:number,omp_threads?:number,backend?:string,gpu?:{available?:boolean,selected_device?:string,devices?:{name:string,vendor:string,compute_units:number,memory_mb:number,fp64:boolean}[]}}
let capRequest:Promise<Capabilities>|null=null
function useCapabilities(){
 const [data,set]=useState<Capabilities|null>(null)
 useEffect(()=>{
  let live=true
  capRequest??=api<Capabilities>("capabilities").catch(()=>{capRequest=null;return {}})
  capRequest.then(v=>{if(live)set(v)})
  return ()=>{live=false}
 },[])
 return data
}

export function ComputeDeviceControl({value,onChange}:{value?:string,onChange:(v:string)=>void}){
 const cap=useCapabilities()
 const gpu=cap?.gpu
 const dev=value||"auto"
 const hwNote=!cap?"計算環境を確認しています…":
  gpu?.available
   ?`CPU ${cap.omp_threads??cap.cpu_cores??1} スレッド · GPU: ${gpu.selected_device??"OpenCL"}`
   :`CPU ${cap.omp_threads??cap.cpu_cores??1} スレッド · OpenCL GPU 未検出（CPU 実行）`
 return <>
  <Select label="計算デバイス" value={dev} options={{auto:"自動（GPU 優先）",gpu:"GPU 優先（OpenCL）",cpu:"CPU のみ"}}
   onChange={onChange} title="compute_device · auto / gpu は OpenCL 対応 GPU を自動使用（イオン軌道追跡など）。描画は WebGL2 GPU。"/>
  <small className="note">{hwNote}</small>
 </>
}
