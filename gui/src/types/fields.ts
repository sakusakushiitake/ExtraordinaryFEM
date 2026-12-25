// Field metadata, display selection and colour scaling.
import type {Data,Labels,Numbers} from "./common"
import {type FieldMeta,RATE_SERIES,type Result,type Summary,fields,species} from "./result"
// Signed solver quantities (C4b-2.1 element/mass residuals): never drawn on a log scale.
export const isSigned=(res:HasMeta,key:string)=>key==="q_energy_defect"||key==="q_N2_rotation"||
 (fieldMeta(res,key)?.nonnegative===false&&/residual/.test(fieldMeta(res,key)?.quantity??""))
// Chemical species keys (O2_plus, SiH3_minus, Ar_meta, O_D, ...) → readable formula.
const SPECIES=/^(?:(?:He|Ne|Ar|Kr|Xe|Si|Cl|Ge|Br|H|C|N|O|F|B|P|S|I)\d*)+(?:_(?:plus|minus|2plus|meta|[A-Za-z]))?$/
const STATES:Labels={plus:"⁺",minus:"⁻","2plus":"²⁺",meta:"*",D:"(¹D)",a:"(a¹Δg)",b:"(b¹Σg⁺)"}
export function formula(key:string){
 if(key==="ne")return "e⁻"
 if(!SPECIES.test(key))return undefined
 const [base,state]=[key.split("_")[0],key.split("_").slice(1).join("_")]
 return base.replace(/\d/g,d=>"₀₁₂₃₄₅₆₇₈₉"[+d])+(state?STATES[state]??"("+state+")":"")
}
type HasMeta={field_metadata?:Record<string,FieldMeta>}|null|undefined
export const fieldMeta=(res:HasMeta,key:string):FieldMeta|undefined=>res?.field_metadata&&Object.hasOwn(res.field_metadata,key)?res.field_metadata[key]:undefined
// Built-in label first (curated), then the API label, then a species formula.
export const label=(key:string,res?:HasMeta)=>fields[key]??fieldMeta(res,key)?.label??(formula(key)&&key!=="ne"?formula(key)+" 密度":key)
// Boundary-only nodal fields (alpha_s, sheath_drop): zero in the interior, so a
// triangle colour map would show fake gradients. They are reported as numbers.
const BOUNDARY=["alpha_s","sheath_drop","window_drop","ground_drop"]
export const isBoundaryField=(res:HasMeta,key:string)=>{const m=fieldMeta(res,key);return m?m.is_boundary||m.location==="boundary_node"||m.location==="surface_quadrature":BOUNDARY.includes(key)}
// Internal continuation state of the PECVD driver (mass fractions Y6..Y14,
// diffusivities D6..D14): stored for restarts/internal use only, never offered as a display quantity.
export const isInternalField=(res:HasMeta,key:string)=>/^[YD]\d+$/.test(key)||fieldMeta(res,key)?.quantity==="mass_fraction"
// A quantity that may be drawn as a volume (triangle) colour map.
export const isVolumeField=(res:Result|null,key:string)=>hasField(res,key)&&!isBoundaryField(res,key)&&!isInternalField(res,key)
// Wafer series of a result: the uniformity summary plus every wafer series the
// API reports (non-flux surface series such as deposition_rate included).
// C4b-2.1 transport-graph and port series (link_flux_*, port_*, inlet_flow, exhaust_flow)
// are never wafer profiles, whatever their name ends with.
export const NOT_WAFER=/^(link_|port_|inlet_|exhaust_|ring_|history_)/
export function waferKeys(res:{wafer:Record<string,Numbers>,field_metadata?:Record<string,FieldMeta>,series?:Data}|null|undefined){
 if(!res)return []
 const meta=Object.entries(res.field_metadata||{}).filter(([,m])=>m.location==="wafer"||m.locations?.includes("wafer")).map(([k])=>k)
 return [...new Set([...Object.keys(res.wafer||{}),...meta])].filter(k=>!NOT_WAFER.test(k)&&(!res.series||Object.hasOwn(res.series,k)))
}
export const waferLabel=(key:string,res?:HasMeta)=>species[key]??fieldMeta(res,key)?.label??(key.endsWith("_flux")&&formula(key.slice(0,-5))?formula(key.slice(0,-5)):key)
export const waferUnit=(key:string,res?:HasMeta)=>fieldMeta(res,key)?.unit||(key==="ion_heat_flux"?"W/m²":key.endsWith("_flux")||key==="N_recombined"||key.endsWith("_atoms_m2_s")?"m⁻² s⁻¹":RATE_SERIES.includes(key)?"m/s":key.startsWith("theta_")?"1":"")
export const hasNode=(res:{fields:Summary["fields"]}|null|undefined,key:string)=>!!res&&Object.hasOwn(res.fields.nodes,key)
export const hasCell=(res:{fields:Summary["fields"]}|null|undefined,key:string)=>!!res&&Object.hasOwn(res.fields.cells,key)
export const hasField=(res:{fields:Summary["fields"]}|null|undefined,key:string)=>hasNode(res,key)||hasCell(res,key)
// Cell values win only when no nodal field has the same name (q_mw is always the cell average).
export const fieldLocation=(res:{fields:Summary["fields"]}|null|undefined,key:string):"nodes"|"cells"|undefined=>
 hasCell(res,key)&&(!hasNode(res,key)||key==="q_mw")?"cells":hasNode(res,key)?"nodes":undefined
// Quantities offered in the cross-section colour map: boundary-only fields,
// surface quadrature data and internal mass fractions (Y6..Y14) are excluded.
export function volumeKeys(res:Result|null){
 if(!res)return []
 return [...new Set([...Object.keys(fields),...Object.keys(res.fields.nodes),...Object.keys(res.fields.cells)])].filter(k=>isVolumeField(res,k))
}
export const preferLog=(res:HasMeta,key:string)=>fieldMeta(res,key)?.preferred_scale==="log"
export const colors=[[17,26,73],[29,53,149],[33,96,204],[18,155,218],[25,197,195],[93,221,148],[198,234,84],[255,215,74],[255,123,50],[232,58,48]]
export function rgb(t:number){
 const a=Math.max(0,Math.min(1,t))*(colors.length-1),i=Math.min(colors.length-2,Math.floor(a))
 return colors[i].map((v,k)=>Math.round(v+(colors[i+1][k]-v)*(a-i)))
}
// Plasma-gas-only quantity: masked to the gas region in the colour range. The API
// field metadata decides; a result without it falls back to species densities.
export function gasOnly(field:string,res:Result|null){
 const meta=fieldMeta(res,field)
 if(meta)return meta.domain==="plasma_gas"
 return (hasNode(res,field)&&res?.fields.nodes[field]==="m⁻³"&&!!formula(field))||field==="Te"
}
// Normalized colour coordinate in [0, 1]. A constant field, or a span that has
// no width at this precision (|min| ~ 1e17 in float32), maps to 0.5, never NaN.
export function normalize(v:number,min:number,max:number,log:boolean,constant=false){
 if(constant)return .5
 const a=log?Math.log(min):min,b=log?Math.log(max):max,span=b-a
 if(!(span>0)||!Number.isFinite(span))return .5
 const t=((log?Math.log(Math.max(min,v)):v)-a)/span
 return Number.isFinite(t)?t:.5
}
export function range(res:Result|null,key:string,log:boolean){
 const location=fieldLocation(res,key),cell=location==="cells"
 const values=res&&location?res[location][key]:undefined
 let min=Infinity,max=-Infinity,minPositive=Infinity
 const gas=gasOnly(key,res)
 let mask:Uint8Array|undefined
 const mesh=res?.mesh
 if(values&&mesh&&gas&&!cell){
  mask=new Uint8Array(values.length)
  for(let i=0;i<mesh.elements;i++){
   if(!mesh.material[i]){mask[mesh.tri[3*i]]=1;mask[mesh.tri[3*i+1]]=1;mask[mesh.tri[3*i+2]]=1}
  }
 }
 if(values&&mesh)for(let i=0;i<values.length;i++){
  if(gas&&(cell?mesh.material[i]!==0:!mask?.[i]))continue
  const v=values[i]
  if(!Number.isFinite(v))continue
  if(v<min)min=v
  if(v>max)max=v
  if(v>0&&v<minPositive)minPositive=v
 }
 if(log&&min>=0&&minPositive<max)min=minPositive
 if(!Number.isFinite(min))min=0
 if(!Number.isFinite(max))max=1
 // Constant field: "max = min + 1" is lost to rounding for |min| >~ 1e16. Keep the
 // constant flag (colour 0.5) and a scale-relative display span that is nonzero
 // in float32 as well (relative 1e-6 is ~8 float32 ulps).
 const constant=!(max>min)
 if(constant)max=min+Math.max(Math.abs(min)*1e-6,1e-30)
 const useLog=log&&min>0&&!constant
 if(useLog)min=Math.max(min,max*1e-6)
 return {cell,gas,values,available:!!location,min,max,log:useLog,constant,unit:location&&res?res.fields[location][key]||fieldMeta(res,key)?.unit||"":"",scale:(v:number)=>normalize(v,min,max,useLog,constant)}
}
