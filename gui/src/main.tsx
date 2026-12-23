import {useEffect,useState,useRef} from "react"
import {createRoot} from "react-dom/client"
import {ArrowDownToLine,BookOpen,CheckCircle2,ChevronDown,CircleAlert,CircleHelp,Download,FilePlus2,FolderOpen,History,Layers3,LoaderCircle,Play,Save,Square,TriangleAlert,Waypoints,X} from "lucide-react"
import {api,Config,download,errText,finalStates,fmt,hasCell,hasNode,isVolumeField,Job,JsonMesh,Mesh,meshFromJson,Point,Result,save,stateNames,Study,Summary,templates,volumeKeys} from "./types"
import type {Launchers} from "./LauncherPanel"
import type {Edge} from "./EdgePanel"
import type {Spectrum} from "./SpectrumPanel"
import type {WaveComparisonResult} from "./WaveComparison"
import type {LocalStudy} from "./LocalPhysics"
import type {MixtureResult} from "./MixturePanel"
import {Controls} from "./Controls"
import {Diagnostics,LowerPanel,EffectiveParameters} from "./Diagnostics"
import {Viewport} from "./Viewport"
import {AssessmentBar} from "./AssessmentBar"
import {loadComparison,loadResult} from "./resultStore"
import "./style.css"

// Default display quantity for a newly loaded result. Boundary-only fields
// (alpha_s), surface quadrature data and internal mass fractions (Y6..Y14) are
// never chosen for the cross-section colour map.
function pickField(r:Result,current:string){
 return isVolumeField(r,current)?current:hasNode(r,"ne")?"ne":hasCell(r,"E_rms")&&r.mode!=="magnetic"?"E_rms":hasCell(r,"B")?"B":hasNode(r,"potential")?"potential":Object.keys(r.fields.cells)[0]??volumeKeys(r)[0]
}
function App(){
 const [config,set]=useState<Config>(),[mesh,M]=useState<Mesh|null>(null),[res,R]=useState<Result|null>(null)
 const [key,K]=useState(""),[which,W]=useState<number>(),[other,compare]=useState<Result|null>(null)
 // Summary of a result whose arrays are still streaming in (shown immediately).
 const [head,Hd]=useState<Summary|null>(null)
 const [panel,P]=useState("physics"),[tab,T]=useState("wafer"),[field,F]=useState("ne"),[flux,V]=useState("ion_flux")
 const [job,J]=useState<Job|null>(null),[jobs,List]=useState<Job[]>([]),[error,E]=useState(""),[notice,N]=useState("")
 const [pending,B]=useState(true),[modal,O]=useState(""),[fit,H]=useState(0)
 const [tool,A]=useState(""),[draft,D]=useState<Point[]>([])
 const [launchers,Launch]=useState<Launchers|null>(null)
 const [edge,EdgeView]=useState<Edge|null>(null)
 const [swarm,SwarmView]=useState<import("./Swarm").Swarm|null>(null)
 const [spectrum,Spec]=useState<Spectrum|null>(null)
 const [waveStudy,setWaveStudy]=useState<WaveComparisonResult|null>(null)
 const [localStudy,setLocalStudy]=useState<LocalStudy|null>(null)
 const [gasStudy,setGasStudy]=useState<MixtureResult|null>(null)
 const [study,S]=useState<Study|null>(null),[studyKey,sk]=useState("")
 const [probe,Q]=useState<Point[]>([[0,.075],[.15,.075]])
 const [ready,up]=useState(false)
 const file=useRef<HTMLInputElement>(null),stamp=useRef(0),loading=useRef(0),fieldNow=useRef(field)
 fieldNow.current=field
 const busy=pending||!!job&&!finalStates.includes(job.state)
 const stale=!!res&&JSON.stringify(config)!==JSON.stringify(res.project)
 const report=(error:unknown)=>{E(errText(error));B(false)}
 const alert=(message:string)=>{N(message);window.setTimeout(()=>N(""),3200)}
 function setConfig(c:Config){set(c);E("")}
 async function refresh(){
  const list=await api<Job[]>("jobs")
  List(list);return list
 }
 async function preview(c:Config){
  const i=++stamp.current
  B(true);E("")
  try{
   const m=meshFromJson(await api<JsonMesh>("mesh",c))
   if(i!==stamp.current)return
   loading.current++
   M(m);R(null);Hd(null);K("");W(undefined);H(x=>x+1);A("");D([])
  }catch(e){report(e)}finally{if(i===stamp.current)B(false)}
 }
 async function template(template:string){
  O("");B(true);E("")
  try{
   const c=await api<Config>("projects",{template})
   set(c);compare(null);S(null);P("physics");T("wafer")
   await preview(c)
  }catch(e){report(e)}
 }
 // The newest choose() owns the view: every await below is followed by a ticket
 // check, so a superseded request never touches state, clears `busy` or reports
 // an error. A newer preview() (loading.current++) supersedes it as well, and
 // stamp.current++ here retires a preview that started earlier.
 async function choose(id:string,isComparison=false,caseNo?:number){
  const ticket=++loading.current
  stamp.current++
  B(true);E("")
  try{await open(id,isComparison,caseNo,ticket)}
  catch(e){if(ticket===loading.current){Hd(null);report(e)}}
  finally{if(ticket===loading.current)B(false)}
 }
 // Returns false as soon as a newer request has taken over.
 async function open(id:string,isComparison:boolean,caseNo:number|undefined,ticket:number):Promise<boolean>{
  const live=()=>ticket===loading.current
  // Summary first: diagnostics, warnings and the assessment bar appear before any array arrives.
  const s=await api<Summary|Study|Spectrum|WaveComparisonResult|LocalStudy|MixtureResult|Edge|Launchers|import("./Swarm").Swarm>("results/"+id+"?summary=true"+(caseNo==null?"":"&case="+caseNo))
  if(!live())return false
  if("kind" in s){
   const r=s.kind==="edge"?await api<Edge>("results/"+id):s
   if(!live())return false
   if(r.kind==="swarm"){SwarmView(r);T("swarm");return true}
   // Derived results open their source result first, under the same ticket.
   if(r.source!==key||(r.case??undefined)!==which){if(!await open(r.source,false,r.case??undefined,ticket))return false}
   if(!live())return false
   if(r.kind==="launchers"){Launch(r);T("launchers");return true}
   if(r.kind==="edge"){EdgeView(r);T("edge");return true}
    if(r.kind==="nonlinear_layer"||r.kind==="arn_screen"||r.kind==="vibration_tail"||r.kind==="axis_harmonics"){
     setLocalStudy(r);T("localPhysics");return true
    }
   if(r.kind==="mixture"){setGasStudy(r);T("mixture");return true}
   if(r.kind==="wave_sensitivity"){setWaveStudy(r);T("waves");return true}
   Spec(r);T("spectrum");return true
  }
  if("cases" in s){S(s);sk(id);T("study");return true}
  if(isComparison){
   if(!s.wafer[flux])throw new Error("比較するウェハ分布がありません。")
   const c=await loadComparison(id,caseNo,s)
   if(!live())return false
   compare(c);T("wafer");return true
  }
  // Show the new summary at once and retire the previous result's views, so no
  // tab or control of the old result stays interactive while arrays stream in.
  Hd(s);R(null)
  // Mesh (binary), series and only the displayed field(s) in parallel.
  const r=await loadResult(id,caseNo,s,res=>[pickField(res,fieldNow.current),...(res.series.rf_z?["ne","Ar_plus"]:[])].filter(Boolean))
  if(!live())return false
  stamp.current++;Spec(null);setWaveStudy(null);setLocalStudy(null);setGasStudy(null);EdgeView(null);Launch(null);set(r.project);M(r.mesh);R(r);Hd(null);K(id);W(caseNo);A("");D([]);compare(null)
  F(current=>pickField(r,current))
  V(current=>r.wafer[current]||r.series[current]?current:r.wafer.ion_flux?"ion_flux":Object.keys(r.wafer)[0]??"ion_flux")
  const shape=r.project.geometry
  const z=shape.gap>.055?shape.gap-.055:shape.gap*.5
  Q([[0,z],[Math.min(shape.wafer_radius,shape.radius),z]])
  T(r.metadata.pulse?"pulse":r.metadata.frozen_wave?"waves":r.metadata.refinement?"grid":r.series.r?"wafer":(r.series.pic_ni||r.series.rf_ni)?"slab":"jobs");H(x=>x+1)
  return true
 }
 async function watch(id:string){
  for(;;){
   const status=await api<Job>("jobs/"+id);J(status)
   if(finalStates.includes(status.state)){
    await refresh()
    if(status.state==="completed")await choose(id)
    else if(status.state==="cancelled")alert("ジョブを停止しました")
    else report(status.error?.message||stateNames[status.state])
    return
   }
   await new Promise(resolve=>setTimeout(resolve,280))
  }
 }
 async function submit(path:string,spec:any){
  E("");B(true);O("");stamp.current++
  try{
   const start=await api<Job>(path,spec)
   J(start);await refresh();await watch(start.id)
  }catch(e){J(null);report(e)}finally{B(false)}
 }
 async function solve(c:Config,resume?:string,initial?:{id:string,case?:number}){
  B(true);E("")
  try{await api("validate",c);await submit("jobs",{model:c,resume,initial})}catch(e){report(e)}
 }
 async function compareRotation(){
  if(!res||busy||stale)return
  const k=res.metadata.ar_n2_kinetics
  if(!k)return
  B(true)
  try{
   // Use the original input, not the deformed final sheath geometry.
   const {model}=await api<{model:Config}>("jobs/"+key+"/request")
   const next={...model,parameters:{...model.parameters,cold_rates:k.cold_rates,triplet_solver:k.triplet_solver,
    kinetic_grid:k.kinetic_grid,n2_rotation:"reversible"}}
   set(next)
   await solve(next)
  }catch(e){report(e)}
 }
 async function resume(id:string){
  try{
   const orig=await api<{model:Config}>("jobs/"+id+"/request")
   set(orig.model);await solve(orig.model,id)
  }catch(e){report(e)}
 }
 async function init(){
  try{
   const c=await api<Config>("projects",{template:"swp_300mm"})
   set(c);up(true)
   const list=await refresh()
   const latest=list.find(j=>["refinement","solve"].includes(j.kind)&&j.state==="completed")
   if(latest){await choose(latest.id);return}
   await preview(c)
   await solve(c)
  }catch(e){report(e)}
 }
 useEffect(()=>{init()},[])
 useEffect(()=>{const key=(e:KeyboardEvent)=>{if(e.key==="Escape"){O("");A("");D([]);E("")}}
  window.addEventListener("keydown",key);return()=>window.removeEventListener("keydown",key)},[])
 async function openFile(f:File){
  try{
   const data=JSON.parse(await f.text())
   if(data.schema_version!==1)throw new Error("プロジェクト JSON を選択してください。")
   const defaults=await api<Config>("projects",{template:"swp_300mm"})
   const loaded={...defaults,...data,geometry:{...defaults.geometry,...data.geometry},parameters:{...defaults.parameters,...data.parameters},mesh:{...defaults.mesh,...data.mesh}}
   await api("validate",loaded)
   const normalized=await api<Config>("normalize",loaded)
   set(normalized);A("");D([]);S(null);await preview(normalized)
  }catch(e){report(e)}
 }
 if(!config)return <div className="startup"><img src="/mark.svg"/>{error||"計算環境を準備しています…"}</div>
 const frozen=res?.metadata.frozen_wave
 const q=mesh?.quality
 const status=job&&jobs.find(j=>j.id===key)
 const shown=head||res
 return <div className={"app"+(shown?" withAssess":"")}>
  <header className="mainHeader">
   <div className="brand"><img src="/mark.svg" alt=""/>Extraordinary<span>FEM</span></div>
   <span className="delimiter"/>
   <button title="新規モデル" aria-label="新規モデル" className="icon" disabled={busy} onClick={()=>O("new")}><FilePlus2/></button>
   <button title="開く" aria-label="開く" className="icon" disabled={busy} onClick={()=>file.current?.click()}><FolderOpen/></button>
   <input hidden type="file" accept=".json" ref={file} onChange={e=>{if(e.target.files?.[0])openFile(e.target.files[0]);e.target.value=""}}/>
   <button disabled={!!frozen} title="プロジェクトを保存" aria-label="保存" className="icon" onClick={()=>save(config.name+".json",new Blob([JSON.stringify(config,null,2)],{type:"application/json"}))}><Save/></button>
   <span className="delimiter"/>
   <input className="titleName" aria-label="モデル名" title="クリックでモデル名を編集" value={config.name} onChange={e=>setConfig({...config,name:e.target.value})}/>
   {stale&&<span className="dot" title="条件を変更しました"/>}
   <div className="spacer"/>
   <button className="icon" aria-label="ガイド" title="ガイド" onClick={()=>O("guide")}><CircleHelp/></button>
   <button className="icon" aria-label="ジョブ履歴" title="ジョブ履歴" onClick={()=>{T("jobs");refresh().catch(report)}}><History/></button>
   <button className="border export" disabled={!res} onClick={()=>O("export")}><Download/>エクスポート<ChevronDown/></button>
   {!busy&&res?.convergence.converged&&["swp","icp","ccp","rf_fluid"].includes(res.mode)&&res.mode===config.parameters.mode&&
    <button className="border continueJob" disabled={JSON.stringify(config.geometry)!==JSON.stringify(res.project.geometry)}
     title="現在の結果を初期値に使う · 形状は固定" onClick={()=>solve(config,undefined,{id:key,case:which})}>継続計算</button>}
   {busy?<button className="primary" disabled={!job||finalStates.includes(job.state)} onClick={()=>job&&api("jobs/"+job.id+"/cancel",{}).catch(report)}><LoaderCircle className="spin"/>計算中<Square size={12}/></button>:
    frozen?<button className="primary" title="固定した分布を含む結果は HDF5 で保存できます" onClick={()=>choose(frozen.job_id,false,frozen.case??undefined)}>元の計算に戻る</button>:
    <button className="primary run" onClick={()=>solve(config)}><Play fill="currentColor"/>解析実行</button>}
  </header>
  {shown&&<AssessmentBar r={shown} open={O}/>}
  <main>
   <fieldset disabled={busy||!!frozen} className="panelWrap"><Controls config={config} set={setConfig} panel={panel} setPanel={P} mesh={mesh} draft={draft} tool={tool}
      setDraft={D} setTool={A} rebuild={()=>preview(config)} report={report} busy={busy} study={submit}/></fieldset>
   <div className="center">
    <Viewport ringEdge={(res?.project||config).geometry.powered_ring_width>0?(res?.project||config).geometry.wafer_radius:undefined} probe={tab==="probe"&&res?probe:undefined} mesh={mesh} res={res} field={field} setField={F} stale={stale} tool={tool} draft={draft} regions={config.geometry.regions} edges={config.geometry.boundaries}
     pick={p=>D(a=>tool==="edit"||tool==="line"&&a.length===2?a:[...a,p.map(v=>Math.round(v*1000)/1000) as Point])} fitKey={fit} busy={busy}/>
    <LowerPanel gasStudy={gasStudy} localStudy={localStudy} waveStudy={waveStudy} swarm={swarm} launchers={launchers} applyLauncher={c=>{setConfig(c);P("geometry");alert("選んだ寸法を基準解の入力に反映しました。解析実行で連成状態を再計算します。")}} edge={edge} spectrum={spectrum} submit={submit} applyFeed={params=>{setConfig({...config,parameters:{...config.parameters,...params}});P("physics");alert("給電条件を入力に反映しました。解析実行で再計算します。")}} probe={{id:key,which,field,endpoints:probe,setPoints:Q}} res={res} other={other} flux={flux} setFlux={V} tab={tab} change={T} jobs={jobs} choose={choose} resume={resume} busy={busy} study={study} studyKey={studyKey} clearCompare={()=>compare(null)}/>
   </div>
   <Diagnostics r={shown} job={job} flux={flux} setFlux={V} open={O} showField={res&&!busy?F:undefined}
     compareRotation={res&&!busy&&!frozen&&!stale&&which==null&&config.parameters.gas.N2>0&&!("He" in config.parameters.gas)&&
     !config.parameters.hybrid_iterations&&jobs.some(j=>j.id===key&&j.kind==="solve")?compareRotation:undefined}/>
  </main>
  <footer>
   <span><i className={"connection "+(ready?"on":"")}/>ローカル接続</span>
   <span><Layers3/>{config.parameters.mode==="pic"?"1D3V 平行平板":config.parameters.mode==="rf_fluid"?"1D 周期分解":"2D 軸対称"}</span>
   {q&&<><span><Waypoints/>{q.nodes.toLocaleString()} 節点</span><span>{q.elements.toLocaleString()} 要素</span></>}
   <div className="spacer"/>
   {status&&<span>ピーク {(status.peak_rss_bytes/1048576).toFixed(1)} MiB</span>}
   {busy&&job&&<span>{job.progress?.cases&&job.progress.cases>1?"条件 "+(job.progress.case+1)+" / "+job.progress.cases:""}　{fmt(job.elapsed)} s</span>}
   <span>CPU · FP64</span><span>v0.1.0</span>
  </footer>
  {(error||notice)&&<div className={"toast "+(error?"error":"")}>{error?<CircleAlert/>:<CheckCircle2/>}<div>{error||notice}</div><button className="icon" onClick={()=>{E("");N("")}}><X/></button></div>}
  {modal&&<div className="backdrop" onMouseDown={()=>O("")}>
   <div className="dialog" role="dialog" onMouseDown={e=>e.stopPropagation()}>
    <div className="dialogTitle"><h3>{{new:"モデルを作成",warnings:"適用範囲と注意事項",guide:"操作とモデルの範囲",export:"解析結果をエクスポート",metrics:"解析の詳細"}[modal]}</h3>
     <button className="icon" title="閉じる" onClick={()=>O("")}><X/></button></div>
    <div className="dialogBody">
     {modal==="new"&&<>{Object.entries(templates).map(([k,v])=><button className="dialogItem" key={k} onClick={()=>template(k)}><FilePlus2/>{v}<span className="spacer"/><small>{k}</small></button>)}<p className="note">現在の未保存の入力はテンプレートで置き換えられます。</p></>}
     {modal==="warnings"&&shown&&<>{shown.warnings.map(x=><div key={x.code} className="warningBox"><TriangleAlert/><div><b>{x.code}</b><p>{x.message}</p></div></div>)}<p>「収束」は離散化された方程式の数値判定です。実測との一致を示すものではありません。</p></>}
     {modal==="export"&&<>{stale&&<p className="note">変更前の解析結果が対象です。</p>}
       {Object.entries({h5:"HDF5 · 全データ",xdmf:"XDMF · HDF5 と同じフォルダーに保存",vtu:"VTU · ParaView",vtk:"VTK",csv:"CSV · ウェハ分布 / 節点値",json:"JSON · 全データ"}).map(([k,v])=><button className="dialogItem" key={k} onClick={()=>download(key,k,which).then(()=>O("")).catch(report)}><ArrowDownToLine/>{v}</button>)}</>}
     {modal==="metrics"&&shown&&<><p>ソルバー {shown.metadata.backend}　{shown.metadata.version}</p>
      <p className="note">{shown.metadata.plasma_model} {shown.metadata.eedf}　実機検証・同等精度での高速化率は未確定です。</p>
      <EffectiveParameters meta={shown.metadata}/>
      <h4>全指標</h4>
      <div className="values">{Object.entries(shown.stats).map(([k,v])=><div className="row" key={k}><span>{k}</span><b>{fmt(v,7)}</b></div>)}</div>
      <pre>{JSON.stringify(shown.metadata,null,2)}</pre></>}
     {modal==="guide"&&<>
      <h4>モデルと解析</h4><p>新規モデルから放電方式を選び、左側で物理条件・形状・材料を設定します。寸法変更後はメッシュ生成で形状を確認できます。解析実行時は自動で再生成します。</p>
      <h4>表示と比較</h4><p>断面上でホイール拡大、ドラッグ移動、ダブルクリックで全体表示。履歴で別の結果を選んでウェハ分布を比較できます。面積重みは 2πr です。</p>
      <h4>モデルの限界</h4><p>研究用。軸対称の等価環状スロット、バルクのPoisson輸送または両極性拡散、近似シース回路、希薄反応種を仮定します。低圧・厚いシース・強い整合時の適用性には注意してください。3D は周方向の回転表示です。</p>
      <p>停止時は直近のチェックポイントから再開できます。設定 JSON と計算結果は別々に保存します。</p>
      <h4>技術資料</h4><p>実装・数値手法・検証状況の詳細は技術レポートにまとめています。</p>
      <a className="reportLink" href="/report" target="_blank" rel="noopener noreferrer"><BookOpen/>技術レポートを開く</a>
     </>}
    </div>
   </div>
  </div>}
 </div>
}
createRoot(document.getElementById("root")!).render(<App/>)
