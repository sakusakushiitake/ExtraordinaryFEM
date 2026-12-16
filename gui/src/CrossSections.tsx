import { useState, useEffect } from "react"
import { Upload, Copy, Check, AlertTriangle } from "lucide-react"
import { api, errText, fmt } from "./types"
import { Chart } from "./Chart"
import "./CrossSections.css"

type Meta={author?:string,source:string,sha256:string,license:string,version:string,retrieved:string}
type Entry={key:string, metadata:Meta}
type Channel={process:string,kind:string,threshold_ev:number,low_ev:number,high_ev:number,points:number}
type Catalog={metadata:Meta,channels:Channel[],duplicate_groups:number[][]}
type Data=Channel & {energy:number[],sigma:number[]}

function asBase64(file:File){
 return new Promise<string>((resolve,reject)=>{
   const reader=new FileReader()
   reader.onload=()=>resolve(String(reader.result).split(",")[1])
   reader.onerror=()=>reject(reader.error)
   reader.readAsDataURL(file)
 })
}

export function CrossSections({active,onChange,report}:{active:string,onChange:(id:string)=>void,report:(msg:string)=>void}){
 const [library,L]=useState<Entry[]>([])
 const [base,drop]=active.split("~")
 const omitted=drop?drop.split(",").map(Number):[]
 const applyOmit=async(omit:number[])=>{
    B(true)
    try{onChange((await api<Entry>("chemistry/selection",{key:base,omit})).key)}
    catch(e){E(errText(e))}finally{B(false)}
 }
 const [filter,F]=useState("")
 const [catalog,C]=useState<Catalog>()
 const [selected,S]=useState(0)
 const [channel,D]=useState<Data>()
 const [copy,K]=useState(false)
 const [file,U]=useState<File>()
 const [busy,B]=useState(false)
 const [problem,E]=useState("")
 const [source,O]=useState(""),[version,V]=useState(""),[license,A]=useState("")
 useEffect(()=>{
   let alive=true
   C(undefined);S(0);D(undefined);F("");K(false);E("")
   api<Entry[]>("chemistry/library").then(entries=>{if(alive)L(entries)}).catch(e=>alive&&report(errText(e)))
   api<Catalog>("chemistry?key="+encodeURIComponent(base))
     .then(c=>{if(alive)C(c)})
     .catch(e=>{if(alive)E("断面積を読み込めません。同じファイルを登録するか、別のデータを選んでください。 "+errText(e))})
   return ()=>{alive=false}
 },[base])
 useEffect(()=>{
   if(!catalog||!catalog.channels[selected])return
   let alive=true
   D(undefined)
   api<Data>("chemistry?key="+encodeURIComponent(base)+"&index="+selected)
     .then(c=>{if(alive)D(c)}).catch(e=>alive&&report(errText(e)))
   return ()=>{alive=false}
 },[selected,catalog])
 async function upload(){
   if(!file||busy)return
   if(file.size>7_300_000){E("7.3 MB を超える場合は CLI で登録してください。");return}
   B(true);E("")
   try{
     const next=await api<Entry>("chemistry",{source,license_name:license,version,content_base64:await asBase64(file)})
     if(active===next.key)E("このファイルは既に選択されています。初回登録時の出典を使用します。")
     else onChange(next.key)
   }catch(e){E("登録できませんでした。 "+errText(e))}finally{B(false)}
 }
 const md=catalog?.metadata
 const duplicates=catalog?.duplicate_groups.flat()||[]
 return <div className="sectionPad crossSections">
  <h3>電子衝突断面積</h3>
  <label className="miniTitle">ローカルデータ
   <select aria-label="ローカルデータ" value={base} disabled={busy} onChange={e=>onChange(e.target.value)}>
    {!library.some(e=>e.key===base)&&<option value={base}>{base}</option>}
    {library.map(e=><option key={e.key} value={e.key} title={e.metadata.source}>{e.key==="iaa-2023"?"IAA 2023 · 同梱":e.metadata.version+" · "+e.key.slice(0,10)}</option>)}
   </select>
  </label>
  {md&&catalog&&<>
   <p className="note">{md.author&&md.author+" · "}{md.version} / {md.license} · {catalog.channels.length-omitted.length} 過程</p>
   {!!omitted.length&&<div className="collisionAlert">比較用に {omitted.map(i=>"#"+(i+1)).join(", ")} を除外中。下の一覧には原データを表示します。<br/><button className="link" onClick={()=>applyOmit([])} disabled={busy}>すべての過程を復元</button></div>}
   <details><summary>出典・ファイル情報</summary>
    <p className="note">{md.source}</p><p className="note">取得日 {md.retrieved}</p>
    <p className="note">SHA-256<br/>{md.sha256}</p>
    <button className="border" onClick={async()=>{try{await navigator.clipboard.writeText(active);K(true)}catch(e){report(errText(e))}}}>{copy?<Check/>:<Copy/>}{copy?"コピー済み":"データ ID をコピー"}</button>
   </details>
  </>}
  <details><summary><Upload/> ファイルから登録</summary>
   <div className="collisionUpload">
    <p className="note">BOLSIG 形式の UTF-8 テキストをこの PC に保存します。Ar、N₂、N が対象です。同一ファイルには初回の出典を使います。</p>
    <input type="file" aria-label="断面積ファイル" accept=".txt,.dat,.bolsig" onChange={e=>U(e.target.files?.[0])}/>
    <label>出典<input value={source} maxLength={2048} onChange={e=>O(e.target.value)} placeholder="データ名・配布元 URL など"/></label>
    <label>版<input value={version} maxLength={96} onChange={e=>V(e.target.value)} placeholder="版番号・改訂日など"/></label>
    <label>利用条件<input value={license} maxLength={256} onChange={e=>A(e.target.value)} placeholder="ライセンス名など"/></label>
    <button className="primary" disabled={busy||!file||!source.trim()||!version.trim()||!license.trim()} onClick={upload}>{busy?"読込中…":"登録して選択"}</button>
   </div>
  </details>
  {problem&&<p className="collisionAlert" role="status">{problem}</p>}
  {catalog&&<>
   <input type="search" placeholder="過程を検索" aria-label="過程を検索" value={filter} onChange={e=>F(e.target.value)}/>
   <div className="channelList">{catalog.channels.map((c,i)=>(c.process+" "+c.kind).toLowerCase().includes(filter.toLowerCase())&&<button key={i} className={selected===i?"active":""} onClick={()=>S(i)}>
    <b>{duplicates.includes(i)&&<AlertTriangle size={12}/>}{omitted.includes(i)&&"［除外］"}{c.process}</b>
    <small>#{i+1} · {c.kind}　{fmt(c.threshold_ev,5)} eV</small>
   </button>)}</div>
   {channel&&<><h4>{channel.process}</h4>
   <div className="smallChart"><Chart lines={[{label:"σ",x:channel.energy.map(e=>Math.log10(Math.max(.001,e))),y:channel.sigma}]} log unit="σ [m²]" xunit="log₁₀(E / eV)"/></div>
   <p className="note">{channel.points} 点 · {fmt(channel.low_ev)} – {fmt(channel.high_ev)} eV</p></>}
   {!!duplicates.length&&<div className="collisionAlert"><AlertTriangle size={14}/> 同じ過程名・閾値のデータがあります。選択中の過程は合算されます。<div>
   {catalog.duplicate_groups.map(g=><div key={g[0]}>{g.map(i=><div key={i} className="channelChoice">
     <button className="link" onClick={()=>{F(catalog.channels[i].process);S(i)}}>#{i+1}</button>
     <button className="link" aria-label={"#"+(i+1)+(omitted.includes(i)?" を復元":" を除外")}
       disabled={busy||(!omitted.includes(i)&&g.filter(j=>!omitted.includes(j)).length===1)}
       onClick={()=>applyOmit(omitted.includes(i)?omitted.filter(k=>k!==i):[...omitted,i])}>
        {omitted.includes(i)?"復元":"比較用に除外"}</button>
    </div>)}</div>)}
   </div></div>}
  </>}
 </div>
}
