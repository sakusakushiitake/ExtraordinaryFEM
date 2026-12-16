// Summary-first result loading over the binary streaming API.
//  1. GET results/{id}?summary=true          → diagnostics, assessment, warnings (small JSON)
//  2. GET results/{id}/series + mesh.bin     → project, 1D series and the mesh as TypedArrays
//  3. GET results/{id}/field/{loc}/{name}.bin → only the fields that are actually displayed
// Completed results are immutable, so fetched arrays are cached per result ID and case.
import {useEffect,useReducer} from "react"
import {request,api,meshFromBinary,fieldLocation,emptyMesh,type Config,type Mesh,type Result,type Summary} from "./types"

type Location="nodes"|"cells"
type Entry={mesh?:Promise<Mesh>,meta?:Promise<{project:Config,series:Result["series"]}>,fields:Map<string,Promise<Float32Array>>}
const entries=new Map<string,Entry>()
const LIMIT=4

const query=(caseNo?:number)=>caseNo==null?"":"?case="+caseNo
const slot=(id:string,caseNo?:number)=>id+":"+(caseNo??"")
function entry(id:string,caseNo?:number){
 const k=slot(id,caseNo)
 let e=entries.get(k)
 if(e)entries.delete(k)
 else e={fields:new Map()}
 entries.set(k,e)
 // Keep the most recent results only; arrays of older ones are released.
 while(entries.size>LIMIT)entries.delete(entries.keys().next().value!)
 return e
}
function remember<T>(promise:Promise<T>,forget:()=>void){
 promise.catch(forget)
 return promise
}

export function fetchMesh(id:string,caseNo:number|undefined,quality:Summary["mesh"]){
 const e=entry(id,caseNo)
 e.mesh??=remember((async()=>{
  const response=await request("results/"+id+"/mesh.bin"+query(caseNo))
  return meshFromBinary(await response.arrayBuffer(),quality,response.headers.get("X-EFEM-Mesh-Hash")||"")
 })(),()=>{e.mesh=undefined})
 return e.mesh
}

export function fetchMeta(id:string,caseNo?:number){
 const e=entry(id,caseNo)
 e.meta??=remember(api<{project:Config,series:Result["series"]}>("results/"+id+"/series"+query(caseNo)),()=>{e.meta=undefined})
 return e.meta
}

export function loaded(res:Result|null|undefined,location:Location,name:string){
 return !!res&&!!res[location][name]
}

// Fetch one field as float32 once; later calls resolve from the cache instantly.
export function ensureField(res:Result,location:Location,name:string):Promise<Float32Array>{
 const have=res[location][name]
 if(have instanceof Float32Array)return Promise.resolve(have)
 const e=entry(res.id,res.case),k=location+"/"+name
 let job=e.fields.get(k)
 if(!job){
  job=remember((async()=>{
   const response=await request("results/"+res.id+"/field/"+location+"/"+encodeURIComponent(name)+".bin"+query(res.case))
   const buffer=await response.arrayBuffer()
   if(buffer.byteLength%4)throw new Error("フィールドのデータ長が不正です: "+name)
   const data=new Float32Array(buffer)
   const count=Number(response.headers.get("X-EFEM-Count"))
   if(Number.isFinite(count)&&count!==data.length)throw new Error("フィールドのデータ長が一致しません: "+name)
   // A nodal field needs one value per node, a cell field one per element.
   // Reject a mismatch here so the viewport reports it instead of drawing nothing.
   if(res.mesh!==emptyMesh){
    const need=location==="cells"?res.mesh.elements:res.mesh.nodes
    if(data.length!==need)throw new Error(`フィールド ${name} の値の数 ${data.length} がメッシュの${location==="cells"?"要素":"節点"}数 ${need} と一致しません`)
   }
   return data
  })(),()=>e.fields.delete(k))
  e.fields.set(k,job)
 }
 return job.then(data=>{res[location][name]=data;return data})
}

export function ensureNamed(res:Result,name:string){
 const location=fieldLocation(res,name)
 return location?ensureField(res,location,name):Promise.resolve(undefined)
}

// Re-render once the requested arrays are available. Returns a version counter
// for memo dependencies and the last loading error, if any.
export function useFields(res:Result|null,wanted:[Location,string][]){
 const [version,bump]=useReducer((x:number)=>x+1,0)
 const [error,fail]=useReducer((_:string,e:string)=>e,"")
 const key=wanted.map(w=>w.join("/")).join(",")
 useEffect(()=>{
  if(!res)return
  let live=true
  const missing=wanted.filter(([l,n])=>!loaded(res,l,n))
  if(!missing.length)return
  Promise.all(missing.map(([l,n])=>ensureField(res,l,n)))
   .then(()=>{if(live){fail("");bump()}})
   .catch(e=>{if(live)fail(e instanceof Error?e.message:String(e))})
  return()=>{live=false}
 },[res,key])
 return {version,error}
}

// Assemble a displayable result. The fields in `preload` are fetched in parallel
// with the mesh so that the first frame already shows the chosen quantity.
export async function loadResult(id:string,caseNo:number|undefined,summary:Summary,preload:(r:Result)=>string[]):Promise<Result>{
 const [meta,mesh]=await Promise.all([fetchMeta(id,caseNo),fetchMesh(id,caseNo,summary.mesh)])
 const res:Result={...summary,id,case:caseNo,mesh,project:meta.project,series:meta.series,nodes:{},cells:{}}
 await Promise.all(preload(res).map(name=>ensureNamed(res,name)))
 return res
}

// Wafer comparison only needs the summary and the series.
export async function loadComparison(id:string,caseNo:number|undefined,summary:Summary):Promise<Result>{
 const meta=await fetchMeta(id,caseNo)
 return {...summary,id,case:caseNo,mesh:emptyMesh,project:meta.project,series:meta.series,nodes:{},cells:{}}
}
