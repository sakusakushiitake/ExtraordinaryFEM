import {useEffect,useState} from "react"
import {Check,Copy,Download,RefreshCw,Trash2,Upload} from "lucide-react"
import {api,errText,fmt,save,type Config,type PhysicsOverride,type PhysicsSelection} from "./types"
import {gasNames,NumberBox,Select} from "./controlWidgets"

// GET /v1/physics-db rows (physics_tools.summary) and POST /v1/physics-db/inspect drafts.
type Source={id:string,title:string,doi?:string,url?:string,license?:string,origin?:string,year?:number}
type Row={key:string,dataset_id:string,version:string,category:string,targets:string[],storage:string,readonly:boolean,
 archived:boolean,incomplete:boolean,effective_policy:string,raw_sha256:string,normalized_sha256:string,blocks:number,
 bindings:string[],sources:Source[],notes?:string|null}
type Block={index:number,kind:string,process:string,label:string,threshold_ev:number,points:number,energy_range_ev:number[],products:string[]}
type Entry=Row&{files:{filename:string,sha256:string,role:string,size_bytes:number}[],blocks:Block[],semantic_bindings:Record<string,number[]>}
type Draft={target:string,files:Entry["files"],blocks:Block[],semantic_bindings:Record<string,number[]>,ambiguities:{code:string,block_index:number|null}[]}
type Provenance={driver:string,effective_datasets:{key:string,category:string,normalized_sha256:string}[],datasets:Record<string,string>,
 sources:Source[],assumptions_and_omissions:string[],data_fidelity:string,physics_digest:string,bibliographic_digest:string,
 reconstructed_from_legacy_metadata:boolean}
type Citations={format:string,content:string,provenance:Provenance}
type Props={config:Config,set:(x:Config)=>void,report:(e:string)=>void}

const TARGETS=["Ar","N2","N","O2","O","NO","He","H2","H","NH3","SiH4"]
const CATEGORIES:Record<string,string>={"":"すべての分類",electron_collisions:"電子衝突断面積",heavy_reactions:"重粒子反応",
 surface_reactions:"表面反応",transport_thermo:"輸送・熱物性",swarms_tables:"電子群・表",experimental_reference:"実験参照"}
const ISSUES:Record<string,string>={EFFECTIVE_inclusion:"EFFECTIVE 断面積に含まれる過程の確認",
 attachment_products_threshold_energy_removal:"付着の生成物・閾値・エネルギー除去の確認",
 excitation_dissociation_metastable_resonance:"励起・解離・準安定・共鳴の割り当て確認",duplicate_label_or_threshold:"同名または同じ閾値の過程",
 ionization_overlap_or_products:"電離の重複・生成物の確認",rotation_levels:"回転準位の扱い",rotation_J_ortho_para_weights:"回転 J・オルソ／パラ重みの確認",
 NH3_DISSOCIATIVE_attachment_or_ionization:"NH₃ DISSOCIATIVE 過程の付着／電離の区別"}
const FORMATS:Record<string,[string,string,string]>={json:["JSON","citations.json","application/json"],
 markdown:["Markdown","citations.md","text/markdown"],bibtex:["BibTeX","citations.bib","application/x-bibtex"]}
const gas=(g:string)=>gasNames[g]??g
const short=(h:string)=>h?h.slice(0,12)+"…":"—"
const usesDedicatedPhysics=(config:Config)=>"SiH4" in (config.parameters.gas??{})||config.parameters.mode==="pic"

function asBase64(file:File){
 return new Promise<string>((resolve,reject)=>{
  const reader=new FileReader()
  reader.onload=()=>resolve(String(reader.result).split(",")[1]??"")
  reader.onerror=()=>reject(reader.error)
  reader.readAsDataURL(file)
 })
}

// Match the serialized model when the last pin or override is removed.
export function withPhysics(config:Config,physics:PhysicsSelection):Config{
 const datasets=Object.fromEntries(Object.entries(physics.datasets??{}).filter(([,v])=>!!v))
 const channel=physics.channel_overrides??[],reaction=physics.reaction_overrides??[]
 const active=Object.keys(datasets).length||channel.length||reaction.length
 return {...config,physics:active?{datasets,channel_overrides:channel,reaction_overrides:reaction}:null}
}

export function PhysicsDatabase(props:Props){
 const [view,V]=useState("library")
 return <div className="sectionPad physicsDb">
  <h3>物理データベース</h3>
  <div className="dbTabs" role="group" aria-label="物理データベース">
   {[["library","ライブラリ"],["overrides","上書き"],["references","出典・引用"]].map(([id,title])=>
    <button key={id} className={view===id?"active":""} onClick={()=>V(id)}>{title}</button>)}
  </div>
  {view==="library"?<Library {...props}/>:view==="overrides"?<Overrides {...props}/>:<References {...props}/>}
 </div>
}

function Library({config,set}:Props){
 const gases=Object.keys(config.parameters.gas||{}).filter(g=>TARGETS.includes(g))
 const dedicated=usesDedicatedPhysics(config)
 const pins=config.physics?.datasets??{}
 const [target,T]=useState(""),[category,C]=useState("electron_collisions"),[archived,A]=useState(false)
 const [rows,R]=useState<Row[]>(),[selected,S]=useState(""),[entry,E]=useState<Entry>()
 const [busy,B]=useState(false),[problem,P]=useState(""),[tick,K]=useState(0)
 useEffect(()=>{
  let alive=true
  const q=new URLSearchParams({include_archived:String(archived)})
  if(target)q.set("target",target)
  if(category)q.set("category",category)
  api<Row[]>("physics-db?"+q).then(v=>{if(alive)R(v)}).catch(e=>alive&&P(errText(e)))
  return ()=>{alive=false}
 },[target,category,archived,tick])
 useEffect(()=>{
  if(!selected){E(undefined);return}
  let alive=true
  api<Entry>("physics-db/entry?key="+encodeURIComponent(selected)).then(v=>{if(alive)E(v)}).catch(e=>alive&&P(errText(e)))
  return ()=>{alive=false}
 },[selected,tick])
 const run=async(f:()=>Promise<unknown>)=>{
  B(true);P("")
  try{await f();K(t=>t+1)}catch(e){P(errText(e))}finally{B(false)}
 }
 const pin=(g:string,key:string|null)=>{
  const datasets={...pins}
  if(key)datasets[g]=key;else delete datasets[g]
  set(withPhysics(config,{...(config.physics??{}),datasets}))
 }
 const usable=entry&&entry.category==="electron_collisions"&&!entry.archived&&!entry.incomplete
 return <div className="controls">
  {!!Object.keys(pins).length&&<div className="reactionNote">
   <b>このプロジェクトの固定データ</b>
   {Object.entries(pins).map(([g,k])=><div className="row" key={g}><span>{gas(g)}　{k}</span>
    <button className="link" onClick={()=>pin(g,null)}>既定に戻す</button></div>)}
  </div>}
  <Select label="対象ガス" value={target} onChange={T} options={{"":"すべてのガス",...Object.fromEntries(TARGETS.map(g=>[g,gas(g)]))}}/>
  <Select label="データ分類" value={category} onChange={C} options={CATEGORIES}/>
  <label className="check"><input type="checkbox" checked={archived} onChange={e=>A(e.target.checked)}/>アーカイブ済みも表示</label>
  {problem&&<p className="dbAlert" role="status">{problem}</p>}
  {!rows?<p className="note">読込中…</p>:!rows.length?<p className="note">該当するデータはありません。</p>:
   <div className="channelList dbList">{rows.map(r=><button key={r.key} className={selected===r.key?"active":""} onClick={()=>S(r.key)}>
    <b>{r.key}</b>
    <small>{CATEGORIES[r.category]??r.category} · {r.targets.map(gas).join(", ")}{r.blocks?" · "+r.blocks+" 過程":""}</small>
    <span className="dbBadges">
     <i className={r.readonly?"":"user"}>{r.readonly?"同梱":r.storage==="external_ref"?"外部参照":"ユーザー"}</i>
     {r.archived&&<i className="warn">アーカイブ</i>}{r.incomplete&&<i className="warn">不完全</i>}
     {Object.values(pins).includes(r.key)&&<i className="ok">適用中</i>}
    </span>
   </button>)}</div>}
  {entry&&entry.key===selected&&<div className="reactionNote dbDetail">
   <b>{entry.key}</b>
   <p>{CATEGORIES[entry.category]??entry.category} · {entry.targets.map(gas).join(", ")} · {entry.storage}{entry.effective_policy!=="reject"&&" · "+entry.effective_policy}</p>
   {entry.sources.map(s=><p key={s.id}>{s.title}{s.year?" ("+s.year+")":""}{s.doi?" · doi:"+s.doi:""}{s.license?" · "+s.license:""}</p>)}
   {!!entry.files?.length&&<p>ファイル　{entry.files.map(f=>f.filename+" ("+fmt(f.size_bytes/1024)+" kB)").join(", ")}</p>}
   {!!Object.keys(entry.semantic_bindings||{}).length&&<p>割り当て　{Object.entries(entry.semantic_bindings).map(([k,v])=>k+" #"+v.join(",#")).join("　")}</p>}
   <small>raw {short(entry.raw_sha256)} · normalized {short(entry.normalized_sha256)}</small>
   {entry.incomplete&&<p className="dbAlert">不完全なデータです。解析には使用できません。</p>}
   {entry.category==="electron_collisions"&&<div className="dbActions">
    {dedicated?<small>R1（SiH₄）/ PIC では汎用 PhysicsDB からの直接適用は無効です。設定パネルの専用衝突データ選択を使用してください。</small>:
     <>
      {entry.targets.filter(g=>gases.includes(g)).map(g=>pins[g]===entry.key?
       <button key={g} className="border" onClick={()=>pin(g,null)}>{gas(g)} を既定に戻す</button>:
       <button key={g} className="primary" disabled={!usable} onClick={()=>pin(g,entry.key)}>{gas(g)} に適用</button>)}
      {!entry.targets.some(g=>gases.includes(g))&&<small>このプロジェクトのガスには適用できません。</small>}
     </>}
   </div>}
   {!entry.readonly&&<div className="dbActions">
    {entry.archived?<button className="border" disabled={busy} onClick={()=>run(()=>api("physics-db/restore",{key:entry.key}))}>復元</button>:
     <button className="border" disabled={busy} onClick={()=>run(()=>api("physics-db/archive",{key:entry.key}))}>アーカイブ</button>}
    <button className="border danger" disabled={busy} onClick={()=>{
     if(confirm(entry.key+" を完全に削除します。このデータを固定した既存のプロジェクトは再現できなくなります。"))
      run(async()=>{await api("physics-db/entry?purge=true&force=true&key="+encodeURIComponent(entry.key),undefined,"DELETE");S("")})
    }}><Trash2/>完全削除</button>
   </div>}
  </div>}
  <Register rows={rows??[]} done={key=>{K(t=>t+1);T("");A(false);S(key)}}/>
 </div>
}

function Register({rows,done}:{rows:Row[],done:(key:string)=>void}){
 const [file,F]=useState<File>(),[rotation,Rot]=useState<File>(),[target,T]=useState("")
 const [draft,D]=useState<Draft>(),[busy,B]=useState(false),[problem,P]=useState("")
 const [mode,M]=useState("new"),[oldKey,O]=useState(""),[id,I]=useState(""),[version,V]=useState("1")
 const [source,S]=useState(""),[license,L]=useState(""),[doi,Doi]=useState(""),[policy,Y]=useState("reject"),[incomplete,N]=useState(false)
 const user=rows.filter(r=>!r.readonly&&r.category==="electron_collisions"&&(!draft||r.targets.includes(draft.target)))
 const files=async()=>{
  if(!file)throw new Error("ファイルを選んでください。")
  if(file.size+(rotation?.size??0)>7_000_000)throw new Error("7 MB を超えるファイルは CLI（efem physics add）で登録してください。")
  return {content_base64:await asBase64(file),filename:file.name,...(rotation?{rotation_base64:await asBase64(rotation),rotation_filename:rotation.name}:{}),
   ...(target?{target}:{})}
 }
 const inspect=async()=>{
  B(true);P("");D(undefined)
  try{
   const d=await api<Draft>("physics-db/inspect",await files())
   D(d);if(!id)I(file!.name.replace(/\.[^.]+$/,"").replace(/[^\w-]/g,"-").slice(0,48)||"dataset")
  }catch(e){P(errText(e))}finally{B(false)}
 }
 const register=async()=>{
  if(!draft)return
  B(true);P("")
  try{
   const common={...(await files()),target:draft.target,version,source,license_name:license,...(doi.trim()?{doi:doi.trim()}:{}),
    bindings:draft.semantic_bindings,effective_policy:policy,allow_incomplete:incomplete}
   const out=mode==="new"?await api<Row>("physics-db",{...common,dataset_id:id}):
    (await api<{revision:Row}>("physics-db/replace",{...common,old_key:oldKey})).revision
   D(undefined);done(out.key)
  }catch(e){P(errText(e))}finally{B(false)}
 }
 const ready=!!draft&&!!version.trim()&&!!source.trim()&&!!license.trim()&&(mode==="new"?!!id.trim():!!oldKey)
 return <details className="dbRegister"><summary><Upload/> LXCat ファイルを検査して登録</summary>
  <div className="controls">
   <p className="note">LXCat 形式の UTF-8 テキストを検査し、過程の割り当てと要確認事項を表示します。登録した版は変更できません。</p>
   <label className="miniTitle">LXCat ファイル<input type="file" aria-label="LXCat ファイル" accept=".txt,.dat" onChange={e=>{F(e.target.files?.[0]);D(undefined)}}/></label>
   <label className="miniTitle">回転準位ファイル（任意）<input type="file" aria-label="回転準位ファイル" accept=".txt,.dat" onChange={e=>{Rot(e.target.files?.[0]);D(undefined)}}/></label>
   <Select label="登録対象ガス" value={target} onChange={x=>{T(x);D(undefined)}} options={{"":"ファイルから判定",...Object.fromEntries(TARGETS.map(g=>[g,gas(g)]))}}/>
   <button className="border" disabled={busy||!file} onClick={inspect}>{busy&&!draft?"検査中…":"検査"}</button>
   {problem&&<p className="dbAlert" role="status">{problem}</p>}
   {draft&&<>
    <h4>{gas(draft.target)} · {draft.blocks.length} 過程</h4>
    <table className="dbTable"><thead><tr><th>#</th><th>種類</th><th>割り当て</th><th>閾値 eV</th><th>点数</th></tr></thead>
     <tbody>{draft.blocks.map(b=><tr key={b.index} title={b.label}><td>{b.index}</td><td>{b.kind}</td><td>{b.process}</td><td>{fmt(b.threshold_ev,4)}</td><td>{b.points}</td></tr>)}</tbody>
    </table>
    {!!draft.ambiguities.length&&<div className="dbAlert"><b>要確認 {draft.ambiguities.length} 件</b>
     {draft.ambiguities.map((a,i)=><div key={i}>{a.block_index!=null?"#"+a.block_index+" ":""}{ISSUES[a.code]??(a.code.startsWith("missing_binding_")?"必須の割り当てがありません: "+a.code.slice(16):a.code)}</div>)}
     <small>登録すると、表示中の割り当てを確認済みとして保存します。</small>
    </div>}
    <Select label="登録方法" value={mode} onChange={M} options={{new:"新しいデータ",...(user.length?{replace:"既存データの新しい版"}:{})}}/>
    {mode==="new"?<label className="miniTitle">データ ID<input value={id} maxLength={64} onChange={e=>I(e.target.value)} placeholder="英数字・-・_"/></label>:
     <Select label="改訂する版" value={oldKey} onChange={O} options={{"":"選択してください",...Object.fromEntries(user.map(r=>[r.key,r.key]))}}/>}
    <label className="miniTitle">版<input value={version} maxLength={64} onChange={e=>V(e.target.value)}/></label>
    <label className="miniTitle">出典<input value={source} maxLength={2048} onChange={e=>S(e.target.value)} placeholder="データベース名・文献名など"/></label>
    <label className="miniTitle">利用条件<input value={license} maxLength={256} onChange={e=>L(e.target.value)} placeholder="ライセンス名など"/></label>
    <label className="miniTitle">DOI（任意）<input value={doi} maxLength={256} onChange={e=>Doi(e.target.value)}/></label>
    <Select label="EFFECTIVE の扱い" value={policy} onChange={Y} options={{reject:"負の弾性断面積を拒否",raise_total:"全断面積を引き上げ"}}/>
    <label className="check"><input type="checkbox" checked={incomplete} onChange={e=>N(e.target.checked)}/>不完全なデータとして登録（解析には使用不可）</label>
    <button className="primary" disabled={busy||!ready} onClick={register}>{busy?"登録中…":"確認して登録"}</button>
   </>}
  </div>
 </details>
}

function Overrides({config,set,report}:Props){
 const physics=config.physics??{}
 const dedicated=usesDedicatedPhysics(config)
 const channel=physics.channel_overrides??[],reaction=physics.reaction_overrides??[]
 const gases=Object.keys(config.parameters.gas||{}).filter(g=>TARGETS.includes(g))
 const [kind,K]=useState("channel"),[op,O]=useState("scale"),[scale,S]=useState(.9)
 const [target,T]=useState(gases[0]??"Ar"),[binding,Bd]=useState("ionization"),[reactionId,R]=useState("")
 const [source,Src]=useState(""),[rationale,Ra]=useState(""),[busy,B]=useState(false)
 const apply=async(next:PhysicsSelection)=>{
  B(true)
  try{set(await api<Config>("normalize",withPhysics(config,next)))}
  catch(e){report(errText(e))}finally{B(false)}
 }
 const add=()=>{
  const common={op,...(op==="scale"?{scale}:{}),source:source.trim(),rationale:rationale.trim()} as PhysicsOverride
  if(kind==="channel")apply({...physics,channel_overrides:[...channel,{...common,target:gases.includes(target)?target:gases[0],binding:binding.trim()}]})
  else apply({...physics,reaction_overrides:[...reaction,{...common,reaction_id:reactionId.trim()}]})
 }
 const remove=(group:"channel_overrides"|"reaction_overrides",i:number)=>
  set(withPhysics(config,{...physics,[group]:(physics[group]??[]).filter((_,j)=>j!==i)}))
 const text=(o:PhysicsOverride)=>(o.op==="scale"?"× "+fmt(o.scale??1):o.op==="disable"?"無効化":o.op)
 const ready=!!source.trim()&&!!rationale.trim()&&(kind==="channel"?!!binding.trim()&&gases.length>0:!!reactionId.trim())
 return <div className="controls">
  <p className="note">断面積と反応速度の感度解析用の上書きです。出典と理由は引用・来歴に記録されます。上書きした結果は感度評価用で、設計の判断には使えません。</p>
  {dedicated&&<p className="dbAlert">R1（SiH₄）/ PIC では汎用 PhysicsDB の上書きは使用できません。</p>}
  <h4>断面積の上書き {channel.length} 件</h4>
  {channel.map((o,i)=><div className="row dbOverride" key={i}><span><b>{gas(o.target)} {o.binding??"#"+o.block_index}</b>　{text(o)}<small>{o.source} · {o.rationale}</small></span>
   <button className="link" aria-label={"断面積の上書き "+(i+1)+" を削除"} onClick={()=>remove("channel_overrides",i)}>削除</button></div>)}
  <h4>反応の上書き {reaction.length} 件</h4>
  {reaction.map((o,i)=><div className="row dbOverride" key={i}><span><b>{o.reaction_id}</b>　{text(o)}<small>{o.source} · {o.rationale}</small></span>
   <button className="link" aria-label={"反応の上書き "+(i+1)+" を削除"} onClick={()=>remove("reaction_overrides",i)}>削除</button></div>)}
  {!!(channel.length+reaction.length)&&<button className="border" onClick={()=>set(withPhysics(config,{datasets:physics.datasets}))}>すべての上書きを解除</button>}
  <h4>上書きを追加</h4>
  <Select label="上書きの対象" value={kind} onChange={K} options={{channel:"電子衝突断面積",reaction:"反応速度"}}/>
  {kind==="channel"?<>
   <Select label="上書きするガス" value={gases.includes(target)?target:gases[0]??""} onChange={T} options={Object.fromEntries(gases.map(g=>[g,gas(g)]))}/>
   <label className="miniTitle">過程の割り当て<input list="physicsBindings" value={binding} onChange={e=>Bd(e.target.value)} placeholder="ionization, momentum, metastable など"/></label>
   <datalist id="physicsBindings">{["momentum","ionization","metastable","dissociation","attachment","A","B","C","v1","v2"].map(k=><option key={k} value={k}/>)}</datalist>
  </>:<label className="miniTitle">反応 ID<input value={reactionId} onChange={e=>R(e.target.value)} placeholder="例: Ar_pool"/></label>}
  <Select label="操作" value={op} onChange={O} options={{scale:"倍率",disable:"無効化"}}/>
  {op==="scale"&&<NumberBox label="上書き倍率" value={scale} min={0} max={1e6} onChange={S}/>}
  <label className="miniTitle">上書きの出典<input value={source} maxLength={512} onChange={e=>Src(e.target.value)} placeholder="文献・測定・感度解析など"/></label>
  <label className="miniTitle">理由<input value={rationale} maxLength={512} onChange={e=>Ra(e.target.value)}/></label>
  <button className="primary" disabled={busy||!ready||dedicated} onClick={add}>{busy?"検査中…":"検査して追加"}</button>
 </div>
}

function References({config,report}:Props){
 const [data,D]=useState<Citations>(),[problem,P]=useState(""),[copied,C]=useState(""),[tick,K]=useState(0)
 useEffect(()=>{
  let alive=true
  P("")
  const timer=setTimeout(()=>api<Citations>("physics-db/citations",{model:config,format:"json"})
   .then(v=>{if(alive)D(v)}).catch(e=>{if(alive){D(undefined);P(errText(e))}}),300)
  return ()=>{alive=false;clearTimeout(timer)}
 },[config,tick])
 const content=async(format:string)=>format==="json"&&data?data.content:
  (await api<Citations>("physics-db/citations",{model:config,format})).content
 const copy=async(format:string)=>{
  try{await navigator.clipboard.writeText(await content(format));C(format);setTimeout(()=>C(""),1500)}catch(e){report(errText(e))}
 }
 const download=async(format:string)=>{
  try{const [,name,type]=FORMATS[format];save(name,new Blob([await content(format)],{type}))}catch(e){report(errText(e))}
 }
 const p=data?.provenance
 return <div className="controls">
  <div className="row"><span>現在のモデルで使う物理データの出典</span>
   <button className="border" aria-label="出典を再取得" onClick={()=>K(t=>t+1)}><RefreshCw/></button></div>
  {problem&&<p className="dbAlert" role="status">{problem}</p>}
  {!p?!problem&&<p className="note">出典を集計中…</p>:<>
   <div className="reactionNote dbDetail">
    <b>{p.driver} · 出典 {p.sources.length} 件 · データ {p.effective_datasets.length} 件</b>
    <p>physics_digest　<code>{short(p.physics_digest)}</code></p>
    <p>bibliographic_digest　<code>{short(p.bibliographic_digest)}</code></p>
    <p>データ品質　{p.data_fidelity}</p>
   </div>
   <div className="dbActions">{Object.entries(FORMATS).map(([f,[label]])=><span className="flex" key={f}>
    <button className="border" aria-label={label+" をコピー"} onClick={()=>copy(f)}>{copied===f?<Check/>:<Copy/>}{label}</button>
    <button className="border" aria-label={label+" を保存"} onClick={()=>download(f)}><Download/></button>
   </span>)}</div>
   {!!p.assumptions_and_omissions.length&&<div className="dbAlert"><b>前提・省略</b>
    {p.assumptions_and_omissions.map((a,i)=><div key={i}>{a}</div>)}</div>}
   <details><summary>使用データ {p.effective_datasets.length} 件</summary>
    {p.effective_datasets.map(d=><p className="note" key={d.key}>{d.key}<br/><small>{CATEGORIES[d.category]??d.category} · {short(d.normalized_sha256)}</small></p>)}
   </details>
   <details open><summary>出典 {p.sources.length} 件</summary>
    {p.sources.map(s=><p className="note" key={s.id}>{s.title}{s.year?" ("+s.year+")":""}{s.doi?<><br/><small>doi:{s.doi}</small></>:null}</p>)}
   </details>
   <p className="note">実験検証は未確立です。出典は解析の再現と引用のための情報で、結果の妥当性を保証しません。</p>
  </>}
 </div>
}
