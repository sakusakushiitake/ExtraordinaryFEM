import {useEffect,useState,ReactNode} from "react"
import {Antenna,Atom,ChevronDown,ChevronRight,CirclePlus,FlaskConical,GitBranch,Layers,Orbit,PencilRuler,Play,Plus,Settings2,SlidersHorizontal,Trash2,Triangle,Undo2,Upload,Waypoints,Zap} from "lucide-react"
import {api,Config,Point,Region,Material,fmt,modes,errText,boundaryNames,Mesh,R1_OPTIONS} from "./types"
import {Chart} from "./Chart"
import {CrossSections} from "./CrossSections"
type SelectProps={label:string,options:Record<string,string>,value:string,onChange:(x:string)=>void,disabled?:boolean,title?:string}
// Gas mixture helpers. The model allows Ar with one molecular partner (N2, O2
// or SiH4; "O2" selects the electronegative GeneralPlasma solver, "SiH4" the
// self-consistent PECVD CoupledDriver). Editing the mixture must keep the
// partner that is present, even at a zero fraction.
export const gasNames:Record<string,string>={Ar:"Ar",N2:"N₂",O2:"O₂",SiH4:"SiH₄"}
export function partnerGas(gas:Record<string,number>){
 return "SiH4" in gas?"SiH4":"O2" in gas?"O2":"N2" in gas?"N2":Object.keys(gas).find(k=>k!=="Ar")??"N2"
}
export function mixGas(gas:Record<string,number>,ar:number){
 const partner=partnerGas(gas)
 return {Ar:ar,[partner]:+(1-ar).toFixed(8)}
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
const R1_PHYSICAL_ONLY={silyl_non_growth_branch:"coverage_split",film_hydrogen_fraction:0,hydrogenated_density:null,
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
function RegisteredCollisions({p,update}:{p:Record<string,any>,update:(v:Record<string,any>)=>void}){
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
function Group({name,icon,children,closed=false}:{name:string,icon:ReactNode,children:ReactNode,closed?:boolean}){
 const [open,set]=useState(!closed)
 return <section className="group"><button className="groupTitle" onClick={()=>set(!open)} aria-expanded={open}>{icon}{name}<span className="spacer"/>{open?<ChevronDown/>:<ChevronRight/>}</button>{open&&<div className="controls">{children}</div>}</section>
}
type Props={config:Config,set:(x:Config)=>void,panel:string,setPanel:(x:string)=>void,mesh:Mesh|null,draft:Point[],tool:string,
 setDraft:(x:Point[])=>void,setTool:(x:string)=>void,rebuild:()=>void,report:(e:string)=>void,busy:boolean,study:(path:string,p:any)=>void}
const panels=[["physics","物理条件",SlidersHorizontal],["geometry","形状",PencilRuler],["material","材料",Layers],["chemistry","反応",FlaskConical],["mesh","メッシュ",Waypoints],["study","探索",GitBranch]] as const
function Reactions({config,report,set}:Pick<Props,"config"|"report"|"set">){
 return <CrossSections active={config.chemistry} report={report} onChange={chemistry=>set({...config,chemistry})}/>
}
function SwarmForm({config,study}:Pick<Props,"config"|"study">){
 const p=config.parameters
 const [td,Td]=useState(100)
 const [freq,F]=useState(0)
 const [m,M]=useState(1024),[n,N]=useState(8),[seed,S]=useState(p.random_seed)
 const [bins,G]=useState(4800),[cut,E]=useState(240)
 const [sub,R]=useState<string[]>([])
 return <div className="sectionPad">
  <h3>均一場の電子輸送</h3>
  <div className="controls">
   <p className="note">独立な粒子群を追跡し、二項近似の移動度と分布を検査します。ここでの設定は放電解析に反映されません。</p>
   <div className="reactionNote">
    <b>{Object.entries(p.gas as Record<string,number>).map(([k,v])=>(gasNames[k]??k)+" "+fmt(100*v||0)+"%").join(" · ")}</b>
    <p>{fmt(p.pressure)} Pa / {fmt(p.gas_temperature)} K</p>
    <small>ガス条件は「物理条件」で指定</small>
   </div>
   <NumberBox label="実効換算電界" unit="Td" value={td} onChange={Td} min={.01} max={100000}/>
   <NumberBox label="周波数 (0 で DC)" unit="MHz" factor={1e6} value={freq} min={0} onChange={F}/>
   <div className="flex">
    {[0,p.bias_frequency,p.microwave_frequency].map((x,i)=><button className="border" key={i} onClick={()=>F(x)}>{["DC","バイアス","主周波数"][i]}</button>)}
   </div>
   <NumberBox label="電子数 / 群" value={m} min={16} onChange={M}/>
   <NumberBox label="独立した群の数" value={n} min={2} max={128} onChange={N}/>
   <NumberBox label="乱数の種" value={seed} min={0} onChange={S}/>
   <NumberBox label="エネルギー上限" value={cut} unit="eV" min={30} max={4000} onChange={E}/>
   <NumberBox label="衝突断面積の分割数" value={bins} min={200} max={12000} onChange={G}/>
   {p.gas.Ar>0&&<details><summary>Ar の断面積感度</summary><p className="note">選んだ過程を Becker の比較例で用いた Phelps 近似に置換します。励起は 11.55 eV の一過程にまとめます。</p>
    {[["elastic","弾性"],["excitation","励起"],["ionization","電離"]].map(([id,name])=><label className="control" key={id}>{name}<input type="checkbox" checked={sub.includes(id)} onChange={e=>R(e.target.checked?[...sub,id]:sub.filter(k=>k!==id))}/></label>)}
   </details>}
   <button className="primary full" onClick={()=>study("swarms",{field_td:td,frequency:freq,
    gas:p.gas,pressure:p.pressure,temperature:p.gas_temperature,batches:n,per_batch:m,
    max_ev:cut,energy_bins:bins,seed,chemistry_id:config.chemistry,ar_replacements:p.gas.Ar>0?sub:[]})}>電子群を追跡</button>
  </div>
 </div>
}
function Networks({config,report,set,study}:Pick<Props,"config"|"report"|"set"|"study">){
 const [panel,P]=useState("cross")
 const enabled=["swp","icp","ccp"].includes(config.parameters.mode)
 const props={config,report,set}
 return <>
  {enabled&&<div className="subnav" role="group" aria-label="反応設定">
   {[["cross","断面積"],["gas","気相反応"],["surface","表面反応"],["swarm","電子群"]].map(([id,title])=>
    <button className={panel===id?"active":""} onClick={()=>P(id)} key={id}>{title}</button>)}
  </div>}
  {!enabled||panel==="cross"?<Reactions {...props}/>:panel==="swarm"?<SwarmForm config={config} study={study}/>:panel==="gas"?<ReactionEditor {...props}/>:<SurfaceEditor {...props}/>}
 </>
}
function SurfaceEditor({config,set}:Pick<Props,"config"|"set">){
 const [side,S]=useState("wafer")
 const m=config.mechanism,all=m.surfaces,wall=all[side]
 const name=({wafer:"ウェハ",wall:"チャンバー壁",window:"誘電体・絶縁境界"} as Record<string,string>)
 const change=(v:Record<string,any>)=>set({...config,mechanism:{...m,surfaces:{...all,...v}}})
 const patch=(v:Record<string,any>)=>change({[side]:{...wall,...v}})
 const probabilities:Record<string,[string,number]>={N:["N 再結合",config.parameters.wall_n_recombination],Ar_meta:["Ar* 失活",1],N2_A:["N₂(A) 失活",1],N2_B:["N₂(B) 失活",1],N2_C:["N₂(C) 失活",1]}
 for(const v of m.tracers)probabilities[v.name]=[v.name+" 失活",v.quench]
 return <div className="sectionPad">
   <h3>表面反応</h3>
   <div className="controls">
    <Select label="対象境界" value={side} onChange={S} options={name}/>
    <NumberBox label="壁温" unit="K" min={100} max={5000} value={wall.temperature??config.parameters.wall_temperature} onChange={temperature=>patch({temperature})}/>
    <NumberBox label="熱適応係数" min={0} max={1} value={wall.accommodation} onChange={accommodation=>patch({accommodation})}/>
    <h4>表面での反応確率</h4>
    {Object.entries(probabilities).map(([id,[label,v]])=><NumberBox key={side+id} label={label} min={0} max={1} value={wall.loss_probability[id]??v}
      onChange={x=>patch({loss_probability:{...wall.loss_probability,[id]:x}})}/>)}
    <NumberBox label="N⁺ → N" value={wall.n_ion_return} min={0} max={1} onChange={n_ion_return=>patch({n_ion_return})}/>
    <NumberBox label="N₂⁺ → 2N" value={wall.n2_ion_dissociation} min={0} max={1} onChange={n2_ion_dissociation=>patch({n2_ion_dissociation})}/>
    <button className="border" onClick={()=>patch({temperature:null,accommodation:.8,n_ion_return:1,n2_ion_dissociation:0,loss_probability:{}})}><Undo2/>この境界を標準値に戻す</button>
    <h4>全表面の入射則</h4>
    <Select label="中性種" value={all.neutral_law} options={{thermal:"熱運動",two_stream:"反射補正あり"}} onChange={neutral_law=>change({neutral_law})}/>
    <p className="note">確率は 0 ～ 1 で入力します。各境界の設定が共通の壁温と N 再結合確率に優先します。N 原子入射束と再結合量は別々に出力されます。</p>
   </div>
 </div>
}
function ReactionEditor({config,report,set}:Pick<Props,"config"|"report"|"set">){
 const [catalog,C]=useState<any>(),[selected,S]=useState(0)
 const m=config.mechanism
 const [raw,R]=useState(()=>JSON.stringify({tracers:m.tracers,reactions:m.reactions},null,2))
 useEffect(()=>{
  let ok=true
  api("reactions",m).then(v=>{if(ok)C(v)}).catch(e=>report(errText(e)))
  return ()=>{ok=false}
 },[m])
 const change=(v:Record<string,any>)=>set({...config,mechanism:{...m,...v}})
 const row=catalog?.reactions?.[selected]
 const side=(s:Record<string,number>)=>Object.entries(s).map(([k,v])=>(v===1?"":v)+" "+k).join(" + ")
 const apply=async()=>{
  try{
   const data=JSON.parse(raw)
   if(!Array.isArray(data.tracers)||!Array.isArray(data.reactions))throw new Error("tracers と reactions の配列が必要です。")
   const patch={tracers:data.tracers,reactions:data.reactions}
   const normalized=await api<Config>("normalize",{...config,mechanism:{...m,...patch}})
   set(normalized);S(0)
   R(JSON.stringify(patch,null,2))
  }catch(e){report(errText(e))}
 }
 return <div className="sectionPad">
  <h3>気相反応</h3>
  <div className="controls">
   <label className="check"><input type="checkbox" checked={m.include_rate_fields} onChange={e=>change({include_rate_fields:e.target.checked})}/>反応速度の分布を保存</label>
   {row&&<>
    <div className="channelList">{catalog.reactions.map((r:any,i:number)=>
       <button className={selected===i?"active":""} key={r.name} onClick={()=>S(i)}><b>{r.name}</b><small>{side(r.reactants)} → {side(r.products)}</small></button>)}</div>
    <div className="reactionNote"><b>{side(row.reactants)} → {side(row.products)}</b>
    <p>速度定数の前因子　{fmt(row.prefactor)} {["","s⁻¹","m³/s","m⁶/s"][row.order]}</p><small>{row.source}</small></div>
    <NumberBox key={row.name} label="反応速度倍率" value={m.multipliers[row.name]??1} onChange={x=>change({multipliers:{...m.multipliers,[row.name]:x}})} min={0} max={1e6}/>
   </>}
   <p className="note">倍率を 0 にすると、この反応を無効にできます。速度定数は粒子数密度と SI 単位を使います。</p>
   <h4>イオン・準安定種の反応係数</h4>
   {Object.entries({ar_charge_transfer:"Ar⁺ 電荷移行",n_charge_transfer:"N⁺ 電荷移行",n2_dissociative_recombination:"N₂⁺ 再結合",ar_stepwise:"Ar* 段階電離"}).map(([k,t])=><NumberBox key={k} label={t} value={m[k]} min={0} unit="m³/s" onChange={x=>change({[k]:x})}/>)}
   <h4>追加反応と中性種</h4>
   <textarea className="mechanismJSON" aria-label="追加反応 JSON" spellCheck={false} value={raw} onChange={e=>R(e.target.value)}/>
   <button className="border" onClick={apply}>検査して反映</button>
   <p className="note">Ar・N の原子数、電荷、反応次数を検査します。係数の物理的な妥当性は別途確認してください。</p>
  </div>
 </div>
}
function RefinementForm({config,busy,study,report}:Pick<Props,"config"|"busy"|"study"|"report">){
 const [strategy,method]=useState("local"),[levels,L]=useState(4),[ratio,R]=useState(1.45)
 const [tol,T]=useState(.02),[passes,P]=useState(1),[spacing,H]=useState(.00004)
 const [warm,C]=useState(true)
 const run=()=>{
  if(!Number.isInteger(levels)||!Number.isInteger(passes)||passes>=levels){report("段数は整数で指定し、連続合格回数より多くしてください。");return}
  study("refinements",{model:config,levels,ratio,strategy,continuation:warm,tolerance:tol,min_spacing:spacing,required_passes:passes})
 }
 return <Group name="格子収束の確認" icon={<Waypoints/>}>
  <Select label="細分化" options={{local:"局所 ＋ 全体",global:"全体のみ"}} value={strategy} onChange={method}/>
  <NumberBox label="最大段数" value={levels} min={2} max={9} onChange={L}/>
  <NumberBox label="寸法の縮小比" value={ratio} min={1.1} max={3} onChange={R}/>
  <NumberBox label="相対変化の上限" value={tol} factor={.01} unit="%" min={.0001} max={50} onChange={T}/>
  <NumberBox label="連続合格回数" value={passes} min={1} max={4} onChange={P}/>
  <NumberBox label="細分化の下限" value={spacing} unit="µm" factor={1e-6} min={1} onChange={H}/>
  {["swp","icp","ccp"].includes(config.parameters.mode)&&<label className="check"><input type="checkbox" checked={warm} onChange={e=>C(e.target.checked)}/>前段の解を補間</label>}
  <button className="border" disabled={busy} onClick={run}><Play/>細分化して解析</button>
  <small>各段の結果を保存します。密度・電力・ウェハ面分布などの変化量で判定します。</small>
 </Group>
}
function StudyForm({study,busy,report,config}:Pick<Props,"study"|"busy"|"report"|"config">){
 const [axis,A]=useState("inner_power_fraction"),[values,V]=useState("0.3, 0.5, 0.7"),[method,M]=useState("sweeps")
 const [objective,O]=useState("wafer.ion_flux.cv"),[budget,B]=useState(9),[limit,L]=useState(0)
 const oxygen="O2" in config.parameters.gas,silane="SiH4" in config.parameters.gas
 const axes:Record<string,[string,string]>={powered_ring_width:["外周電極幅 [m]","0.004, 0.008, 0.016"],...(silane?{"gas.SiH4":["SiH₄ モル分率","0.8, 0.9, 0.95"]}:oxygen?{"gas.O2":["O₂ モル分率","0.8, 0.9, 0.95"]}:{"gas.N2":["N₂ モル分率","0.05, 0.1, 0.15"]}),slot_width:["スロット幅 [m]","0.015, 0.018, 0.021"],"slot_radii.0":["内側スロット半径 [m]","0.05, 0.06, 0.07"],"slot_radii.1":["外側スロット半径 [m]","0.15, 0.16, 0.17"],wall_n_recombination:["窒素再結合確率","0.01, 0.02, 0.05"],inner_power_fraction:["内側比率","0.3, 0.5, 0.7"],pressure:["圧力 [Pa]","5, 10, 20"],microwave_power:["主電力 [W]","250, 500, 750"],microwave_frequency:["主周波数 [Hz]","915e6, 2e9"],bias_power:["RF 電力 [W]","10, 30, 50"],gap:["ギャップ [m]","0.10, 0.13, 0.16"],window:["窓厚 [m]","0.01, 0.02, 0.03"],phase_deg:["位相差 [°]","0, 90, 180"],size:["要素寸法 [m]","0.006, 0.004, 0.003"]}
 const [axis2,A2]=useState(""),[values2,V2]=useState("400, 650"),[search,Search]=useState("coordinate")
 const [nWeight,NW]=useState(1),[minIon,MI]=useState(0),[minN,MN]=useState(0)
 const [variation,W]=useState("single"),[band,BW]=useState(10),[pathPoints,PP]=useState("0.5, 0.425, 0.35")
 const cost=variation==="pressure"?3:variation==="path"?2+pathPoints.split(/[,、\s]+/).filter(Boolean).length:1
 const [continuation,C]=useState(false)
 const [pathMode,S]=useState("single"),[starts,D]=useState("1e16, 1e17, 3e17"),[gap,G]=useState(3)
 const sweep=method==="sweeps"
 const rf=["swp","icp","ccp"].includes(config.parameters.mode)
 const multiple=sweep&&rf&&pathMode!=="single"
 function start(){
  const v=values.split(/[,、\s]+/).filter(Boolean).map(Number)
  const minimum=multiple?1:2
  if(v.length<minimum||!v.every(Number.isFinite)){report(minimum+" 個以上の数値を入力してください。");return}
  if(!sweep){
   if(v.length<2||Math.max(...v)===Math.min(...v)){report("変数の範囲を指定してください。");return}
   const bounds:Record<string,number[]>={[axis]:[Math.min(...v),Math.max(...v)]}
   if(axis2) {
    const u=values2.split(/[,、\s]+/).filter(Boolean).map(Number)
    if(u.length<2||!u.every(Number.isFinite)||Math.max(...u)===Math.min(...u)||axis2===axis){
      report("別の変数を選び、範囲を入力してください。");return
    }
    bounds[axis2]=[Math.min(...u),Math.max(...u)]
   }
   const scenarios:object[]=[]
   const constraints:object[]=limit>0?[{metric:"stats.absorbed",operator:">=",value:limit}]:[]
   if(minIon>0)constraints.push({metric:"wafer_full.ion_flux.mean",operator:">=",value:minIon})
   if(minN>0)constraints.push({metric:"wafer_full.N_flux.mean",operator:">=",value:minN})
   if(variation==="pressure"){
    const change=config.parameters.pressure*band/100
    for(const sign of [-1,1]){
     const delta=change*sign
     scenarios.push({name:(sign===1?"+":"−")+band+"% Pa",...(bounds.pressure?
        {offsets:{pressure:delta}}:{settings:{pressure:config.parameters.pressure+delta}})})
    }
   }
   if(variation==="path"){
    const waypoints=pathPoints.split(/[,、\s]+/).filter(Boolean).map(Number)
    if(!waypoints.length||waypoints.length>12||waypoints.some(q=>!(q>=0&&q<=1))){
     report("始動経路には 0～1 の内側比率を 1～12 個入力してください。");return
    }
    scenarios.push({name:"比率を変更して始動",via:waypoints.map(q=>({inner_power_fraction:q}))})
   }
   if(budget<3*cost){report("3 案以上の比較には、計算回数の上限を "+3*cost+" 以上にしてください。");return}
   const both=objective==="mix"
   study(method,{model:config,continuation:variation!=="path"&&continuation,bounds,method:search,
    objective:both?"wafer_full.ion_flux.cv":objective,
    direction:both||objective.endsWith("cv")?"min":"max",budget,scenarios,constraints,
    ...(both?{objective_scale:.1,additional:[{metric:"wafer_full.N_flux.cv",weight:nWeight,scale:.1}]}:{})})
   return
  }
  const nums=starts.split(/[,、\s]+/).filter(Boolean).map(Number)
  const both=multiple&&pathMode==="both"
  if(multiple&&!both&&(nums.length<2||nums.some(x=>!Number.isFinite(x)||x<=0))){report("2 個以上の正の初期値を指定してください。");return}
  const paths=!multiple?[]:both?[{}, {reverse:true}]:nums.map(x=>pathMode==="seed_mesh"?{seed_mesh:x*.001}:{ne_initial:x})
  if(Math.max(1,paths.length)*v.length>128||paths.length>16){report("最大 16 経路、合計 128 条件までです。");return}
  study(method,{model:config,paths,branch_tolerance:gap*.01,continuation:both||continuation,axes:{[axis]:v}})
 }
 return <div className="sectionPad">
  <h3>設計探索</h3>
  <div className="controls">
  <Select label="方式" value={method} onChange={M} options={{sweeps:"条件掃引",optimizations:"制約付き最適化"}}/>
  <Select label="変数" value={axis} onChange={k=>{A(k);V(axes[k][1]);if(k===axis2)A2("")}} options={Object.fromEntries(Object.entries(axes).map(([k,v])=>[k,v[0]]))}/>
  <label className="miniTitle">{sweep?"評価点（カンマ区切り）":"範囲（最小値・最大値を使用）"}<input value={values} onChange={e=>V(e.target.value)}/></label>
  {!sweep&&<>
   <Select label="第2変数" value={axis2} onChange={k=>{A2(k);if(k)V2(axes[k][1])}} options={{"":"なし",...Object.fromEntries(Object.entries(axes).filter(([k])=>k!==axis).map(([k,v])=>[k,v[0]]))}}/>
   {axis2&&<label className="miniTitle">第2変数の範囲<input value={values2} onChange={e=>V2(e.target.value)}/></label>}
   <Select label="探索法" value={search} onChange={Search} options={{coordinate:"座標探索",hybrid:"空間充填 ＋ 座標探索"}}/>
   <Select label="目的量" value={objective} onChange={O} options={{"wafer.ion_flux.cv":"イオン CV 最小","wafer.N_flux.cv":"N 原子 CV 最小","wafer_full.ion_flux.cv":"全面イオン CV 最小","wafer_full.N_flux.cv":"全面 N 原子 CV 最小","mix":"全面イオン ＋ N 原子 CV","stats.absorbed":"吸収電力最大","stats.efficiency":"効率最大"}}/>
   {objective==="mix"&&<><NumberBox label="N の相対重み" value={nWeight} min={.01} max={100} onChange={NW}/>
    <small>各 CV を 10% で規格化し、イオンの重みを 1 として合算します。パレート候補も保存します。</small></>}
   <NumberBox label="最小吸収電力" value={limit} unit="W" onChange={L} min={0}/>
   {rf&&<>
    <NumberBox label="最小イオン束" value={minIon} unit="m⁻² s⁻¹" onChange={MI} min={0}/>
    <NumberBox label="最小 N 原子束" value={minN} unit="m⁻² s⁻¹" onChange={MN} min={0}/>
    <small>束の制約はウェハ全面の平均値。0 で解除します。</small>
    <Select label="追加の評価条件" value={variation} onChange={W} options={{single:"標準条件のみ",pressure:"圧力を上下に変動",...(config.parameters.mode==="swp"?{path:"別の給電比から始動"}:{})}}/>
    {variation==="pressure"&&<NumberBox label="圧力の変動幅" value={band} unit="%" onChange={BW} min={.01} max={99}/>}
    {variation==="path"&&<label className="miniTitle">内側比率の始動経路<input value={pathPoints} onChange={e=>PP(e.target.value)}/></label>}
   </>}
   <NumberBox label="計算回数上限" value={budget} min={3} max={128} onChange={v=>B(Math.floor(v))}/>
   <small>1 案につき {cost} 回、最大 {Math.floor(budget/cost)} 案。全条件で制約を確認し、各目的量の最も厳しい値で比較します。</small>
  </>}
  {rf&&sweep&&<>
   <Select label="探索経路" value={pathMode} onChange={x=>{S(x);D(x==="seed_mesh"?"6, 3":"1e16, 1e17, 3e17")}} options={{single:"単一",ne_initial:"複数の初期密度",seed_mesh:"複数の初期格子",both:"往復掃引"}}/>
   {multiple&&<>
    {pathMode!=="both"&&<label className="miniTitle">{pathMode==="seed_mesh"?"初期格子の寸法 [mm]":"初期電子密度 [m⁻³]"}<input value={starts} onChange={e=>D(e.target.value)}/></label>}
    <NumberBox label="解の区別" value={gap} unit="%" min={.01} max={99} onChange={G}/>
    <small>同一条件で密度・吸収電力・バイアス・束の差を比較します。動的安定性は判定しません。</small>
   </>}
  </>}
  {rf&&(sweep||variation!=="path")&&(!multiple||pathMode!=="both")&&<Select label="初期値" value={String(continuation)} onChange={x=>C(x==="true")} options={{"false":"各点独立","true":"前の解を使用"}}/>}
  <p className="note">収束と収支を確認し、モデル適用範囲に注意してください。結果は履歴に保存されます。</p>
  <button className="primary" disabled={busy} onClick={start}><Play/>{sweep?"掃引を開始":"最適化を開始"}</button></div></div>
}
export function Controls(props:Props){
 const {config:c,set,panel,setPanel,draft,tool,setTool,setDraft,mesh,rebuild,report,busy}=props
 const p=c.parameters,g=c.geometry,m=c.mesh
 const update=(v:Record<string,any>)=>set({...c,parameters:{...p,...v,...(v.gas_heat===false?{electron_heat_fraction:0,temperature_jump_mfp:0}:{}),...(v.mode&&!["swp","icp","ccp"].includes(v.mode)?{rate_model:"inlet",gas_model:"reservoir"}:{}),...(v.vibration_model==="transport"?{hybrid_iterations:0}:{}),...(v.gas&&!(v.gas.N2>0)||v.mode&&!["swp","icp","ccp"].includes(v.mode)?{vibration_model:"off"}:{}),...(v.transport_model==="ambipolar"||v.mode&&!["swp","icp","ccp"].includes(v.mode)?{ion_transport:"drift_diffusion"}:{}),...(v.eedf==="maxwellian"||(v.mode&&!["swp","icp","ccp"].includes(v.mode))?{coulomb:"off"}:{})}})
 const geo=(v:Record<string,any>)=>set({...c,geometry:{...g,...v}})
 const number=(k:string,l:string,u="",s=1,low?:number,high?:number)=><NumberBox label={l} value={p[k]} unit={u} factor={s} onChange={v=>update({[k]:v})} min={low} max={high}/>
 const dim=(k:string,l:string,i=-1)=><NumberBox label={l} unit="mm" value={i<0?g[k]:g[k][i]} factor={.001} onChange={v=>geo({[k]:i<0?v:g[k].map((x:number,j:number)=>j===i?v:x)})}/>
 const options=(k:string,l:string,o:Record<string,string>)=><Select label={l} value={String(p[k])} onChange={x=>update({[k]:x==="true"?true:x==="false"?false:x})} options={o}/>
 const split=(title:string,left:string,right:string,t:number,change:(v:number)=>void)=><div className="split">
  <div>{title}<span className="spacer"/><b>{left} {Math.round(100*t)}%</b><span>/</span><b>{right} {Math.round(100*(1-t))}%</b></div>
  <input aria-label={title} type="range" min="0" max="100" value={Math.round(t*100)} onChange={e=>change(Number(e.target.value)/100)} style={{background:"linear-gradient(to right,#1869da "+t*100+"%,#9dd4eb "+t*100+"%)"}}/>
 </div>
 const [material,setMat]=useState(1),[boundary,changeBoundary]=useState("ground"),[radius,R]=useState(.002)
 const [operation,op]=useState("paint")
 const layers=Object.fromEntries(c.materials.map((x,i)=>[i,x.name]))
 const edit=(i:number,v:Partial<Region>)=>geo({regions:g.regions.map((r,j)=>i===j?{...r,...v}:r)})
 const end=()=>{setTool("");setDraft([])}
 async function dxf(file:File){
  try{const regions=await api<Region[]>("geometry/dxf?material="+material+"&scale=0.001",await file.arrayBuffer())
   geo({regions:[...g.regions,...regions]});setTool("edit")
  }catch(e){report(errText(e))}
 }
 const pic=p.mode==="pic",fluid=p.mode==="rf_fluid",planar=pic||fluid
 const gas=["swp","icp","ccp","dc_glow"].includes(p.mode),wave=["swp","microwave","edge"].includes(p.mode)
 const partner=partnerGas(p.gas),oxygen="O2" in p.gas,silane="SiH4" in p.gas
 // R1 controls with their schema defaults (omitted from the JSON while unchanged).
 const r1=(k:string)=>p[k]??R1_DEFAULTS[k]
 const physical=silane&&r1("chemistry_profile")==="r1_physical"
 const silylBad=physical&&Number(r1("silyl_sticking"))>Number(r1("silyl_loss"))
 // r1_physical forces Chapman–Enskog and distinct cross sections (config.py);
 // the reference profile rejects non-default silyl / abstraction parameters.
 const chemistry=(x:string)=>update(x==="r1_physical"?{chemistry_profile:x,neutral_transport:"chapman_enskog",collision_profile:"distinct",binary_diffusion:2e-5}:
  {chemistry_profile:x,abstraction_rate:"arthur_miles",silyl_sticking:.09,silyl_loss:.26,h2_plus_model:"qssa",...R1_PHYSICAL_ONLY,
   ...(r1("neutral_transport")==="maxwell_stefan"?{neutral_transport:"chapman_enskog"}:{})})
 const explicitH2=physical&&r1("h2_plus_model")==="explicit"
 const filmH=Number(r1("film_hydrogen_fraction"))||0
 const research=physical&&(r1("silyl_non_growth_branch")!=="coverage_split"||filmH>0||Number(r1("electron_heat_fraction"))>0||
  Number(r1("slip_length_mfp"))>0||Number(r1("temperature_jump_mfp"))>0||r1("r1_signed_potential")===true||Number(p.h2_plus_rate_scale??1)!==1)
 return <aside className="leftPanel">
  <nav>{panels.map(([id,title,Icon])=><button key={id} aria-label={title} title={title} className={id===panel?"active":""} onClick={()=>{setPanel(id);end()}}><Icon/><span>{title}</span></button>)}</nav>
  <div className="optionPanel" key={panel}>
   {panel==="physics"&&<>
   <div className="sectionPad mode">
    <h3>解析条件</h3>
    <select aria-label="解析モード" value={p.mode} onChange={e=>{const mode=e.target.value;update({mode,...(!["swp","microwave"].includes(mode)?{microwave_reference:"incident",wave_pressure:0,pressure_poles:0,wave_refinements:0}:{}),...(mode==="edge"?{matching:"off",wall_conductivity:0,ne_initial:0,inner_power_fraction:1}:["swp","icp","ccp"].includes(mode)&&!p.ne_initial?{ne_initial:1e17}:{})})}}>
     {Object.entries(modes).filter(([k])=>!["pic","rf_fluid"].includes(k)||planar).map(([k,v])=><option key={k} value={k}>{v}</option>)}
    </select>
   </div>
   {fluid&&<>
    <Group name="Ar 周期分解・平行平板" icon={<Zap/>}>
     <small>電極間1次元の流体計算です。シースも位相ごとに解きます。電力は指定した半径で換算します。</small>
     {dim("gap","電極間距離")}{dim("wafer_radius","電極半径")}
     {number("pressure","Ar 圧力","Pa")}{number("gas_temperature","ガス温度","K")}
     {number("bias_frequency","周波数","MHz",1e6)}
     {options("bias_mode","駆動指定",{voltage:"電圧",power:"電極電力",current:"電流密度"})}
     {p.bias_mode==="power"&&number("bias_power","有効電力","W")}
     {p.bias_mode==="current"&&number("rf_current_density","基本波振幅","A/m²")}
     {number("bias_voltage",p.bias_mode!=="voltage"?"初期電圧振幅":"電源振幅","V")}
     {number("voltage","直流成分","V")}
     {options("rf_blocking","直列容量",{"true":"あり","false":"なし"})}
     {p.rf_blocking&&number("blocking_capacitance","容量","nF",1e-9)}
    </Group>
    <Group name="壁と輸送" icon={<Layers/>}>
     {number("secondary_emission","駆動側の放出率","",1,0,.8)}
     <NumberBox label="接地側の放出率" value={p.rf_ground_emission??p.secondary_emission} unit="" factor={1} onChange={v=>update({rf_ground_emission:v})} min={0} max={.8}/>
     <button className="link" onClick={()=>update({rf_ground_emission:null})}>駆動側と連動</button>
     {number("rf_secondary_energy","二次電子エネルギー","eV")}
     {options("rf_wall","吸収境界",{thermal:"熱流束",drift_thermal:"ドリフト＋熱流束"})}
     {options("rf_electron_model","電子の輸送式",{project:"断面積から計算",dda53:"Becker · DDA 5/3",ddan:"Becker · DDAn（試験）"})}
     {p.rf_electron_model!=="project"?<small>300 K の純 Ar を対象とする係数表です。空間離散化は有限体積を使用します。</small>:<>
     {options("electron_transport","電子拡散係数",{einstein:"Einstein 関係",eedf:"EEDF の積分"})}
     {options("eedf","電子分布",{two_term:"二項近似",maxwellian:"Maxwell 分布"})}
     </>}
     {options("ion_transport","イオン輸送",{drift_diffusion:"ドリフト拡散",momentum:"運動量保存"})}
     {options("rf_drag","衝突周波数",{constant:"一定",frost:"修正 Frost 式"})}
     {p.rf_drag!=="frost"&&number("rf_ion_mobility","イオン移動度","m²/Vs")}
     {p.ion_transport!=="momentum"&&number("rf_ion_diffusion","イオン拡散係数","m²/s")}
     <small>イオンは 1 Torr・300 K 換算値を使用し、中性粒子密度に反比例させます。</small>
    </Group>
    <Group name="周期定常" icon={<Settings2/>}>
     {options("rf_discretization","空間離散化",{sg:"Scharfetter–Gummel",fem:"対数有限要素"})}
     <Select label="時間離散化" value={String(p.rf_order)} onChange={x=>update({rf_order:Number(x)})} options={{1:"後退 Euler",2:"BDF2"}}/>
     {options("rf_seed","密度の初期分布",{peaked:"中央ピーク",uniform:"一様"})}
     {number("rf_cells","電極間分割")}{number("rf_stretch","壁際の集中度","",1,0,.98)}
     {number("rf_samples","1周期の刻み数")}{number("max_iterations","上限周期数")}
     {number("tolerance","周期残差の許容値")}{number("anderson","加速履歴","",1,0,16)}
     {number("ne_initial","初期電子密度","m⁻³")}{number("te_initial","初期温度","eV")}
     <details><summary>希薄部の扱いと時間刻み</summary>
      {number("rf_step_refinement","時間刻みの最大二分回数","",1,0,12)}
      {number("rf_max_newton","Newton 反復上限","",1,2,300)}
      {number("rf_background_pairs","背景対生成","m⁻³ s⁻¹")}
      {p.rf_background_pairs>0&&number("rf_background_energy","背景の電子エネルギー","eV")}
      {p.rf_electron_model!=="project"&&number("rf_closure_density","輸送係数の補間密度","m⁻³")}
      {p.rf_closure_density>0&&number("rf_closure_energy","補間エネルギー","eV")}
      {p.rf_discretization==="sg"&&number("rf_energy_floor","追加の熱輸送係数","m⁻¹ s⁻¹")}
      {number("rf_absolute_tolerance","電子の絶対許容差","A/m²")}
      {p.rf_electron_model==="ddan"&&<button className="link" onClick={()=>update({rf_closure_density:1e11,rf_energy_floor:3e13,rf_step_refinement:5,rf_samples:144,rf_cells:120,rf_stretch:.75})}>DDAn 比較用の補間と分割を適用</button>}
      <small>希薄なシース内の計算に影響します。0 で各補正を無効にできます。</small>
     </details>
    </Group>
   </>}
   {pic&&<>
    <Group name="Ar 平行平板" icon={<Zap/>}>
     <small>1次元・速度3成分。径方向は一様です。</small>
     {dim("gap","電極間距離")}{dim("wafer_radius","換算電極半径")}
     {number("pressure","Ar 圧力","Pa")}{number("gas_temperature","ガス温度","K")}
     {number("bias_frequency","周波数","MHz",1e6)}{number("bias_voltage","振幅","V")}
     {number("voltage","直流成分","V")}{number("secondary_emission","二次電子放出率")}
     {options("pic_blocking","ブロッキング容量",{"true":"あり","false":"なし"})}
     {p.pic_blocking&&number("blocking_capacitance","容量","nF",1e-9)}
    </Group>
    <Group name="粒子・時間積分" icon={<Atom/>}>
     {options("pic_splitting","衝突位置",{centered:"移動の中間",end:"移動の終端"})}
     {options("pic_cross_sections","衝突データ",{becker:"Becker 比較",project:"詳細セット"})}
     {p.pic_cross_sections==="becker"&&options("pic_ion_fit","Ar⁺ 散乱",{becker_figure:"Becker 図3",phelps_1994:"Phelps 1994"})}
     {number("pic_cells","電極間分割")}{number("pic_particles","初期粒子数 / 種")}{number("pic_limit","粒子数上限")}
     {number("pic_steps","1周期の刻み数")}{number("pic_ion_stride","イオン更新間隔")}
     {number("pic_cycles","総周期数")}{number("pic_average","末尾の平均周期")}
     {number("pic_phases","位相分割")}{number("random_seed","乱数シード")}
     {number("ne_initial","初期電子密度","m⁻³")}{number("te_initial","初期温度","eV")}
     <details><summary>希薄部の扱いと時間刻み</summary>
      {number("rf_step_refinement","時間刻みの最大二分回数","",1,0,12)}
      {number("rf_max_newton","Newton 反復上限","",1,2,300)}
      {number("rf_background_pairs","背景対生成","m⁻³ s⁻¹")}
      {p.rf_background_pairs>0&&number("rf_background_energy","背景の電子エネルギー","eV")}
      {p.rf_electron_model!=="project"&&number("rf_closure_density","輸送係数の補間密度","m⁻³")}
      {p.rf_closure_density>0&&number("rf_closure_energy","補間エネルギー","eV")}
      {p.rf_discretization==="sg"&&number("rf_energy_floor","追加の熱輸送係数","m⁻¹ s⁻¹")}
      {number("rf_absolute_tolerance","電子の絶対許容差","A/m²")}
      {p.rf_electron_model==="ddan"&&<button className="link" onClick={()=>update({rf_closure_density:1e11,rf_energy_floor:3e13,rf_step_refinement:5,rf_samples:144,rf_cells:120,rf_stretch:.75})}>DDAn 比較用の補間と分割を適用</button>}
      <small>希薄なシース内の計算に影響します。0 で各補正を無効にできます。</small>
     </details>
     <small>1周期の刻み数はイオン更新間隔・位相分割の倍数を指定します。</small>
    </Group>
   </>}
   {(wave||p.mode==="icp")&&<Group name={wave?"マイクロ波源":"ICP コイル"} icon={<Antenna/>}>
    {number("microwave_frequency","周波数","MHz",1e6)}
    {wave&&p.mode!=="edge"&&options("microwave_reference","電力の基準",{incident:"入射",net:"正味（反射・透過を除く）",absorbed:"プラズマ吸収"})}
    {number("microwave_power",wave?(p.microwave_reference==="net"?"正味電力":p.microwave_reference==="absorbed"?"吸収電力":"入射電力"):"供給電力","W")}
    {wave&&p.microwave_reference&&p.microwave_reference!=="incident"&&<small>両電源の入射電力比を保ち、合計を各反復で調整します。実際の入射電力は収支で確認できます。</small>}
    {wave&&p.mode!=="edge"&&<>
     {split("電力配分","内","外",p.inner_power_fraction,t=>update({inner_power_fraction:t}))}
     {options("coherent","位相制御",{"false":"非同期","true":"同期"})}
     {p.coherent&&number("phase_deg","位相差","°")}
     {p.mode!=="edge"&&options("port_model","ポート条件",{modal:"断面固有モード",tem:"局所 TEM"})}
     {p.port_model==="modal"&&p.mode!=="edge"&&<details className="portSettings"><summary>励振モードの番号</summary>
       {number("inner_mode","ポート 1","",1,0,511)}
       {number("outer_mode","ポート 2","",1,0,511)}
       <p>0 が基本モードです。同軸では TEM、円形導波管では TM₀₁ に対応します。</p>
     </details>}
     {options("matching","整合器",{automatic:"自動整合",fixed:"固定",off:"なし"})}
     {p.matching==="fixed"&&["matching_inner","matching_outer"].map((k,i)=><div key={k}>{[0,1].map(j=><NumberBox key={j} value={p[k][j]} label={(i?"外":"内")+" ρ "+(j?"虚部":"実部")} onChange={x=>update({[k]:j?[p[k][0],x]:[x,p[k][1]]})}/>)}</div>)}
    </>}
   </Group>}
   {p.mode==="surface_mode"&&<Group name="表面波モード" icon={<Orbit/>}>{number("microwave_frequency","固定周波数","MHz",1e6)}{number("ne_initial","探索密度","m⁻³")}<p className="note">一様な無衝突プラズマで TM モードが生じる密度を求めます。外周は完全導体です。</p></Group>}
   {p.mode.startsWith("cavity_")&&<Group name="共振モード" icon={<Orbit/>}>{number("microwave_frequency","探索周波数","MHz",1e6)}<p className="note">指定周波数に最も近い無損失 PEC 固有モードを計算します。</p></Group>}
   {p.mode==="magnetic"&&<Group name="磁気解析" icon={<Orbit/>}>{number("magnetic_frequency","周波数","Hz")}<p className="note">静磁場は 0 Hz。材料タブで電流密度を指定します。</p></Group>}
   {["electrostatic","dc_glow","conduction"].includes(p.mode)&&<Group name="電極" icon={<Zap/>}>{number("voltage","印加電圧","V")}{p.mode==="conduction"?number("contact_resistivity","接触抵抗率","Ω m²"):p.mode==="dc_glow"?<>
     {options("dc_model","輸送モデル",{local_field:"局所電界",bulk:"バルク近似"})}
     {p.dc_model==="local_field"&&<>{options("dc_ionization","電離係数",{swarm:"二項近似",townsend:"Townsend 式"})}{number("ballast_resistance","直列抵抗","Ω")}{number("dc_transport_floor_td","輸送表の下限","Td")}{options("dielectric_charging","絶縁面帯電",{"true":"有効","false":"反射"})}<small>電極付近はシースを含めて分割してください。</small></>}
    </>:number("float_charge","浮遊電荷","C")}</Group>}
   {gas&&<Group name="ガス条件" icon={<FlaskConical/>}>
    {number("pressure","圧力","Pa")}
    {number("flow_sccm","流量","sccm")}
    {split("混合比","Ar",gasNames[partner]??partner,p.gas.Ar||0,t=>update({gas:mixGas(p.gas,t)}))}
    {number("gas_temperature","入口温度","K")}
    {["swp","icp","ccp"].includes(p.mode)&&!silane&&<>
      {options("gas_model","元素輸送",{reservoir:"入口比率を保持",mixture:"混合・拡散"})}
      {p.gas_model==="mixture"&&number("binary_diffusion","Ar・"+(gasNames[partner]??partner)+" 拡散係数","cm²/s",1e-4)}
      {options("rate_model","電子衝突係数",{inlet:"入口条件",local:"局所温度・組成"})}
    </>}
    {silane&&<>
      <Fixed label="元素輸送" value="混合・拡散" why="R1 は gas_model=mixture を要求します（変更すると検証で拒否されます）"/>
      {r1("neutral_transport")==="common"?number("binary_diffusion","Ar・SiH₄ 拡散係数","cm²/s",1e-4):
       <Fixed label="Ar・SiH₄ 拡散係数" value="化学種別 (CE)" why="Chapman–Enskog 輸送では binary_diffusion を使用しません（バックエンドは 2e-5 m²/s 固定を要求し、実効値は null）"/>}
      <Fixed label="電子衝突係数" value="局所温度・組成" why="R1 は rate_model=local・適応 EEDF キャッシュを強制します"/>
    </>}
   </Group>}
   {oxygen&&<Group name="酸素・負イオン" icon={<Atom/>}>
    <NumberBox label="O 原子の壁面再結合確率 γ_O" value={p.gamma_O??.2} min={0} max={1} onChange={v=>update({gamma_O:v})}/>
    <NumberBox label="負イオン温度" unit="K" value={p.negative_ion_temperature??0} min={0} onChange={v=>update({negative_ion_temperature:v})}/>
    <small>γ_O は 0〜1。負イオン温度 0 K は局所ガス温度に追従します。どちらも校正変数で、設計最適化の対象外です。</small>
   </Group>}
   {silane&&<Group name="PECVD 成膜" icon={<Layers/>}>
    <NumberBox label="膜密度 (Si 基準)" unit="kg/m³" value={p.film_density??2329} min={1} max={30000} onChange={v=>update({film_density:v})}/>
    <small>堆積速度 [Å/min] と Si 供給上限の換算に使う膜の質量密度です（結晶 Si は 2329 kg/m³）。校正変数で、設計最適化の対象外です。SiH₄/Ar の反応系と断面積は合成データで、結果は設計に使用できません。</small>
   </Group>}
   {silane&&<Group name="R1 反応系・境界条件" icon={<FlaskConical/>}>
    <Select label="反応系" value={String(r1("chemistry_profile"))} options={R1_OPTIONS.chemistry_profile} onChange={chemistry}
     title="chemistry_profile · r1_physical では Chapman–Enskog 輸送と化学種別の断面積が自動で有効になります"/>
    {physical&&<>
     <Select label="H₂⁺ 輸送モデル" value={String(r1("h2_plus_model"))} options={R1_OPTIONS.h2_plus_model} onChange={x=>update(x==="explicit"?{h2_plus_model:x}:{h2_plus_model:x,energy_cells:480})} title="h2_plus_model · 明示輸送では EEDF のエネルギー分割 960・1920 も選べます（数値設定）"/>
     <Select label="H 引き抜き反応の速度式" value={String(r1("abstraction_rate"))} options={R1_OPTIONS.abstraction_rate} onChange={x=>update({abstraction_rate:x})} title="abstraction_rate · H + SiH₄ → SiH₃ + H₂"/>
     <NumberBox label="SiH₃ 実効付着確率 s" value={Number(r1("silyl_sticking"))} min={0} max={1} onChange={v=>update({silyl_sticking:v})}/>
     <NumberBox label="SiH₃ 損失確率 β" value={Number(r1("silyl_loss"))} min={0} max={1} onChange={v=>update({silyl_loss:v})}/>
     <small className={silylBad?"r1Hint":""} role={silylBad?"alert":undefined}>{silylBad?"0 ≤ s ≤ β ≤ 1 を満たしていません（s > β）。このままでは検証で拒否されます。":"0 ≤ s ≤ β ≤ 1。s は成膜する実効付着確率、β は全損失確率（測定値 s = 0.09、β = 0.26）。不確かさ変数で、設計最適化の対象外です。"}</small>
    </>}
    {!physical&&<small>参照反応系では H 引き抜き速度と SiH₃ の s・β は使用しません（r1_physical のみ）。</small>}
    <Select label="入口条件" value={String(r1("inlet_bc"))} options={R1_OPTIONS.inlet_bc} onChange={x=>update({inlet_bc:x})} title="inlet_bc"/>
    {r1("inlet_bc")==="fixed_mole_fraction"&&<small className="r1Hint">固定モル分率は比較用の境界条件です。実 Si 流入が公称供給と一致しないため、結果は常に通常運転対象外（comparison_inlet）になります。</small>}
    <Select label="成膜する境界" value={String(r1("deposition_wall"))} options={R1_OPTIONS.deposition_wall} onChange={x=>update({deposition_wall:x})} title="deposition_wall"/>
    <Select label="出口逆流の扱い" value={String(r1("outlet_backflow_policy"))} options={R1_OPTIONS.outlet_backflow_policy} onChange={x=>update({outlet_backflow_policy:x})} title="outlet_backflow_policy"/>
    {r1("outlet_backflow_policy")==="inert_reservoir"&&<small className="r1Hint">不活性リザーバは比較用の出口条件です。結果は通常運転対象外（comparison_reservoir）になります。</small>}
    <Select label="中性輸送" value={physical?"species":String(r1("neutral_transport"))} disabled={physical}
     options={physical?{species:"化学種別（r1_physical で必須）"}:{common:R1_OPTIONS.neutral_transport.common,chapman_enskog:R1_OPTIONS.neutral_transport.chapman_enskog}}
     onChange={x=>update(x==="chapman_enskog"?{neutral_transport:x,binary_diffusion:2e-5}:{neutral_transport:x})}
     title={physical?"r1_physical では共通拡散係数は使えず、化学種別の中性輸送が必須です（輸送式は下で選択）":"neutral_transport"}/>
    {physical&&<Select label="化学種別の輸送式" value={String(r1("neutral_transport"))}
     options={{chapman_enskog:R1_OPTIONS.neutral_transport.chapman_enskog,maxwell_stefan:R1_OPTIONS.neutral_transport.maxwell_stefan}}
     onChange={x=>update({neutral_transport:x,binary_diffusion:2e-5})}
     title="neutral_transport · Chapman–Enskog（補正速度）または Maxwell–Stefan（多成分の自己無撞着な拡散）"/>}
    <Select label="電子衝突断面積" value={String(r1("collision_profile"))} options={R1_OPTIONS.collision_profile} disabled={physical}
     onChange={x=>update({collision_profile:x})} title={physical?"r1_physical ではバックエンドが化学種別（distinct）に固定します":"collision_profile"}/>
    <NumberBox label="負イオン温度" unit="K" value={Number(r1("negative_ion_temperature"))} min={0} onChange={v=>update({negative_ion_temperature:v})}/>
    <small>負イオン温度 0 K は局所ガス温度に追従します。R1 は無バイアスの二項近似 ICP で、RF バイアス・電子 MCC・入射イオン MCC・二次電子放出は使用しないため、それらの設定は表示しません。</small>
   </Group>}
   {physical&&<Group name="感度・膜厚仮定・研究設定" icon={<SlidersHorizontal/>} closed>
    {research&&<small className="r1Hint researchNote" role="note">研究・感度設定が有効です。結果は research_only（通常運転対象外）として扱われ、設計推奨には使えません。</small>}
    <Select label="SiH₃ 非成長損失の分岐" value={String(r1("silyl_non_growth_branch"))} options={R1_OPTIONS.silyl_non_growth_branch}
     onChange={x=>update({silyl_non_growth_branch:x})} title="silyl_non_growth_branch · 不確かさ変数（β − s の非成長損失を H 引き抜きと対再結合へ分ける仮定）"/>
    <small>不確かさ変数です。標準（被覆率で分配）以外は感度評価用で、結果は research_only になります。</small>
    <h4 className="miniTitle">膜厚の換算（膜中 H の仮定）</h4>
    <NumberBox label="膜中 H 比率（仮定）" unit="at.%" factor={.01} min={0} max={50} value={filmH}
     onChange={v=>update(v>0?{film_hydrogen_fraction:v,hydrogenated_density:p.hydrogenated_density??DEFAULT_HYDROGENATED_DENSITY}:{film_hydrogen_fraction:0,hydrogenated_density:null})}/>
    {filmH>0&&<NumberBox label="a-Si:H 膜密度（仮定）" unit="kg/m³" min={1} max={30000} value={Number(p.hydrogenated_density??DEFAULT_HYDROGENATED_DENSITY)}
     onChange={v=>update({hydrogenated_density:v})}/>}
    <small>{filmH>0?"a-Si:H 換算の成膜速度を追加で出力します。H 比率と密度は入力した仮定値で、予測した膜組成ではありません。":"0 で無効（純 Si 換算のみ）。正の値では a-Si:H 膜密度（既定 2200 kg/m³）と組で使用します。"}</small>
    <RegisteredCollisions p={p} update={update}/>
    <details className="r1Research">
     <summary><span className="researchBadge">研究用</span>熱・壁面・電位の研究設定</summary>
     <Select label="電子損失の気体加熱移行" value={String(Number(r1("electron_heat_fraction")))} options={{"0":"0（移行しない・標準）","0.5":"0.5","1":"1（全量を移行）"}}
      disabled={!p.gas_heat} onChange={x=>update({electron_heat_fraction:Number(x)})}
      title="electron_heat_fraction · 行き先未確定の電子損失のうちガスのエネルギー式に加える割合（研究用の上下限評価）"/>
     <NumberBox label="すべり長（平均自由行程比）" value={Number(r1("slip_length_mfp"))} min={0} max={10} onChange={v=>update({slip_length_mfp:v})}/>
     {p.gas_heat?<NumberBox label="温度跳躍長（平均自由行程比）" value={Number(r1("temperature_jump_mfp"))} min={0} max={10} onChange={v=>update({temperature_jump_mfp:v})}/>:
      <small className="r1Hint">気体加熱移行と温度跳躍はガス熱連成（熱・壁面反応）が有効なときのみ使用できます。</small>}
     <Select label="符号付き電位（浮遊窓）" value={String(r1("r1_signed_potential")===true)} options={{"false":"無効（標準）","true":"有効（研究用）"}}
      onChange={x=>update({r1_signed_potential:x==="true"})} title="r1_signed_potential · 誘電体窓を浮遊電位として符号付きの電位を解く研究用設定"/>
     <small>すべり・温度跳躍は一次の感度評価で、遷移流・自由分子流での妥当性は未検証です。符号付き電位は浮遊窓のシース領域を追加で認証する研究用の設定です（既定は無効）。いずれも結果は research_only になります。</small>
    </details>
   </Group>}
   {["swp","icp","ccp"].includes(p.mode)&&p.gas.N2>0&&<Group name="N₂ 振動励起" icon={<Orbit/>}>
    {options("vibration_model","振動エネルギー",{off:"基底準位からの励起",transport:"輸送・超弾性衝突"})}
    {p.vibration_model==="transport"&&<>
     {options("vibration_charge_transfer","Ar⁺ → N₂⁺",{level:"振動準位別",constant:"一定の速度係数"})}
     <small>振動緩和確率</small>
     {number("vibration_wafer","ウェハ","%",.01,0,100)}
     {number("vibration_wall","チャンバー壁","%",.01,0,100)}
     {number("vibration_window","誘電体窓","%",.01,0,100)}
     {number("vt_atoms","N 衝突の緩和倍率","倍")}
     {number("vt_molecules","Ar・N₂ の緩和倍率","倍")}
     <small>N₂(X) の振動準位を局所振動温度で近似します。高準位と壁面反応には仮定を含みます。電子 MCC は診断専用です。</small>
    </>}
   </Group>}
   {gas&&p.mode!=="dc_glow"&&!silane&&<Group name="RF バイアス" icon={<Zap/>}>
    {options("bias_mode","駆動方式",{power:"電力指定",voltage:"電圧指定",off:"オフ"})}
    {p.bias_mode!=="off"&&<>{number("bias_frequency","周波数","MHz",1e6)}
     {p.bias_mode==="power"?number("bias_power","バイアス電力","W"):number("bias_voltage","基本波振幅","V")}
     {options("rf_bulk_model","RF 電流分布",{distributed:"分布定数",lumped:"一様近似"})}
     {p.rf_bulk_model==="distributed"&&<>{number("rf_field_tolerance","反復中の場の再利用","%",.01,0,10)}
      <small>0 で毎回再計算。2 は損失重み付き電場の誤差上限 2% に相当します。収束判定と出力時は全次数を解き直します。</small></>}
     {number("blocking_capacitance","直列容量","nF",1e-9)}
     {number("rf_harmonics","高調波の上限","次",1,1,32)}
     {number("rf_series_inductance","直列インダクタンス","nH",1e-9)}
     {number("rf_series_resistance","直列抵抗","Ω")}
     <small>{p.rf_harmonics>1?"正弦波電源を仮定し、各次数の電流と自己バイアスを同時に求めます。":"正弦波電流を仮定します。正弦波電圧で駆動する場合は高調波次数を増やしてください。"}</small></>}
   </Group>}
   {gas&&p.mode!=="dc_glow"&&!silane&&<Group name="非局所電子・MCC" icon={<Waypoints/>} closed>
    {number("electron_samples","初期電子数","",1,0,2000000)}
    {p.electron_samples>0&&<>
     {number("electron_time","追跡期間","ns",1.e-9)}
     {number("electron_steps_per_cycle","1周期分割")}
     {number("electron_max_dt","最大刻み","ps",1.e-12)}
     {number("electron_burn_fraction","過渡除外比率")}
     {number("electron_smoothing","平滑化長","mm",.001)}
     {p.mode==="swp"&&number("electron_wave_refinements","追跡用の追加細分化","段",1,0,8-p.wave_refinements)}
     {options("electron_field","電場補間",{cell:"要素ごと",continuous:"節点で連続",...(p.mode==="swp"?{edge:"接線連続・辺要素"}:{})})}
     {p.vibration_model!=="transport"&&number("hybrid_iterations","係数反復上限")}
     {p.hybrid_iterations>0&&<>
      {number("hybrid_weight","粒子係数の比率")}{number("hybrid_damping","緩和係数")}
      {number("hybrid_limit","係数補正上限")}{number("hybrid_tolerance","判定閾値")}
     </>}
     {number("random_seed","乱数シード")}
    </>}
    <small>初期電子数 0 で無効。係数反復 0 は軌道診断のみ。有効時は電子反応を流体に戻します。</small>
   </Group>}
   {gas&&p.mode!=="dc_glow"&&!silane&&<Group name="入射イオン・MCC" icon={<Orbit/>} closed>
    {number("ion_samples","粒子数 / 種","",1,0,500000)}
    {p.ion_samples>0&&<>
     {options("ion_collisions","散乱モデル",{phelps:"Ar⁺ Phelps",constant:"一定断面積",off:"無衝突"})}
     {number("ion_phase_steps","RF 分割数","",1,8,1024)}
     {number("ion_max_steps","追跡上限","",1,80,1000000)}
     {number("random_seed","乱数シード","",1,0,4294967295)}
     {number("ion_elastic_cross_section","等方散乱","10⁻¹⁹ m²",1e-19,0)}
    </>}
    <small>0 で無効。周期シースで種別のエネルギー・角度分布を求めます。窒素関連の衝突は近似です。</small>
   </Group>}
   {gas&&<Group name="熱・壁面反応" icon={<Atom/>} closed>
    {options("gas_heat","ガス熱連成",{"true":"有効","false":"等温"})}
    {number("wall_temperature","壁温度","K")}{!oxygen&&!silane&&number("wall_n_recombination","N 再結合確率")}
    {silane?<Fixed label="二次電子放出率" value="0" why="R1 は二次電子放出のない遮蔽ポートを仮定します（0 以外は検証で拒否）"/>:number("secondary_emission","二次電子放出率")}
    {silane?<Fixed label="シース" value="局所 Bohm 整合" why="R1 のシースは局所 Bohm/障壁整合で、sheath_model・sheath_domain は既定値に固定されます"/>:<>
    {options("sheath_model","シース",{composite:"衝突補正あり",collisionless:"無衝突",periodic_ions:"周期平均イオン運動"})}
   {p.sheath_model==="periodic_ions"&&number("sheath_cells","シース電荷分割","",1,32,1024)}</>}
   {!silane&&["swp","icp","ccp"].includes(p.mode)&&["swp_300mm","icp_300mm","ccp_300mm"].includes(g.template)&&<>
    {options("sheath_domain","シース端",{fixed:"指定位置",mean:"平均幅と一致",maximum:"最大幅と一致"})}
    {dim("sheath_height",p.sheath_domain==="fixed"?"端の位置":"端の初期位置")}
    {p.sheath_domain!=="fixed"&&<>{number("sheath_iterations","位置更新の上限","",1,2,40)}{number("sheath_tolerance","幅の相対許容値")}</>}
    <small>指定位置 0 mm ではシースを境界条件として扱います。自動更新時はウェハの上に電子欠乏層を設け、メッシュを作り直します。</small>
   </>}
    {!silane&&<>{number("ion_cx_cross_section","イオン断面積","m²")}{number("stochastic_factor","確率加熱係数")}</>}
   </Group>}
   {!planar&&<Group name="数値設定" icon={<Settings2/>} closed>
    {silane&&<>
      <Fixed label="EEDF" value="二項近似" why="R1 は eedf=two_term を要求します"/>
      {explicitH2?<Select label="エネルギー分割" value={String(p.energy_cells)} options={{480:"480",960:"960",1920:"1920"}}
        onChange={x=>update({energy_cells:Number(x)})} title="energy_cells · H₂⁺ 明示輸送の R1 では 480・960・1920 を選択できます"/>:
       <Fixed label="エネルギー分割" value="480（固定）" why="R1 の EEDF キャッシュは energy_cells=480 に固定されます（960・1920 は H₂⁺ 明示輸送の r1_physical のみ。他の値は検証で拒否）"/>}
      <Fixed label="クーロン衝突" value="無効" why="R1 は coulomb=off を要求します"/>
      <Fixed label="荷電粒子輸送" value="Poisson 連成" why="R1 は transport_model=poisson を要求します"/>
      <Fixed label="イオン輸送" value="ドリフト拡散" why="R1 は ion_transport=drift_diffusion を要求します（運動量式は拒否）"/>
      <Select label="連立方程式" value={p.charge_solver==="krylov"?"krylov":"mixed"} options={{mixed:"混合精度 ＋ 倍精度残差検査",krylov:"Krylov ＋ 分解再利用"}} onChange={x=>update({charge_solver:x})} title="R1 は mixed または krylov のみ使用できます"/>
      <Fixed label="Newton 上限" value="5（固定）" why="R1 は charge_iterations=5 を要求します"/>
      <Fixed label="電子輸送" value="EEDF 積分" why="R1 は electron_transport=eedf を強制します"/>
      <Fixed label="高周波導電率" value="EEDF 積分" why="R1 は conductivity_model=eedf を要求します（Drude は拒否）"/>
      <Fixed label="多重格子初期化 (FMG)" value="無効" why="R1 は fmg=false を要求します"/>
      <Fixed label="電磁場の細分化" value="0（無効）" why="R1 は wave_refinements=0 を要求します"/>
      {number("ne_initial","初期電子密度","m⁻³")}
      {number("te_initial","電子温度","eV")}
      {number("max_iterations","反復上限")}
      <NumberBox label="収束許容値" value={p.tolerance} min={1e-10} max={4e-7} onChange={v=>update({tolerance:v})}/>
      <small>R1 の収束許容値は 4e-7 以下です。</small>
      {number("relaxation","緩和係数","",1,.005,1)}
      <NumberBox label="Anderson 履歴" value={p.anderson} min={0} max={8} onChange={v=>update({anderson:v})}/>
      <small>R1 の Anderson 加速は最大 8 列です（実効値 min(8, 設定値) を結果の effective_parameters に記録）。</small>
      <NumberBox label="R1 線形許容値" value={Number(r1("r1_linear_tolerance"))} min={1e-10} max={1e-5} onChange={v=>update({r1_linear_tolerance:v})}/>
      {number("edge_exclusion","端部除外","mm",.001)}
    </>}
    {(gas||p.mode==="microwave")&&!silane&&<>
      {options("eedf","EEDF",{two_term:"二項近似",maxwellian:"Maxwell 分布"})}
      {p.eedf==="two_term"&&number("energy_cells","エネルギー分割")}
    {p.eedf==="two_term"&&["swp","icp","ccp"].includes(p.mode)&&options("coulomb","クーロン衝突",{off:"無効",ee:"電子間",ee_ei:"電子間 ＋ イオン"})}
      {gas&&<>
       {options("transport_model","荷電粒子輸送",{poisson:"Poisson 連成",ambipolar:"準中性近似"})}
       {p.transport_model==="poisson"&&<>{options("ion_transport","イオン輸送",{drift_diffusion:"ドリフト拡散",momentum:"慣性項を含む運動量式"})}
        {p.ion_transport==="momentum"&&number("momentum_relaxation","運動量の緩和係数")}
        {options("charge_solver","連立方程式",{krylov:"Krylov ＋ 分解再利用",mixed:"混合精度 ＋ 倍精度残差検査",direct:"直接法"})}{number("charge_iterations","Newton 上限")}<small>バルクの空間電荷を解き、壁はシース接続</small></>}
       {options("electron_transport","電子輸送",{einstein:"Einstein",eedf:"EEDF 積分"})}
       {options("conductivity_model","高周波導電率",{eedf:"EEDF 積分",drude:"Drude"})}
      </>}
      {number("ne_initial",gas?"初期電子密度":"電子密度","m⁻³")}
      {number("te_initial","電子温度","eV")}
      {number("collision_frequency","固定衝突周波数","Hz")}
      <small>0 で断面積から計算</small>
    </>}
    {wave&&p.mode!=="edge"&&<>{number("wall_conductivity","壁の導電率","S/m")}{number("matching_limit","整合上限")}{options("tm_basis","軸対称 TM 補間",{auto:"自動",tem:"rHφ 一次",radial:"半径二乗の補正"})}<Select label="電子の縦応答" value={p.pressure_poles?String(p.pressure_poles):"fluid"}
      options={{fluid:"流体の圧力係数",4:"運動論近似 · 4 極",6:"運動論近似 · 6 極",8:"運動論近似 · 8 極",10:"運動論近似 · 10 極"}}
      onChange={v=>update(v==="fluid"?{pressure_poles:0}:{pressure_poles:Number(v),wave_pressure:3})}/>
      {!p.pressure_poles?<>{number("wave_pressure","縦波の圧力係数","",1,0,3)}<small>0 局所応答　1 等温　3 一次元断熱。正の値では法線電流ゼロの近似を使います。</small></>:
       <>{options("pressure_solver","圧力の解法",{schur:"補助場を消去",direct:"一括直接法"})}
       <small>Maxwell 分布の縦応答の近似です。極数・格子に対する吸収電力と位相混合の変化、電子密度の最大変調率を確認してください。</small></>}{number("wave_refinements","電磁場の細分化回数","",1,0,8)}
     {Number(p.wave_refinements)>0&&<>{number("wave_fraction","分割対象の重み","%",.01,.001,1)}
      <small>輸送格子は固定し、吸収・電場・共鳴層から分割範囲を自動選択します。各段で収束を確認するため、反復上限にも余裕を持たせてください。</small></>}
     {options("subcell","共鳴層積分",{"true":"解析積分","false":"セル平均"})}</>}
    {gas&&!silane&&<>{number("max_iterations","反復上限")}{number("tolerance","収束許容値")}{number("relaxation","緩和係数")}{number("anderson","Anderson 履歴")}{number("rf_samples","RF 位相分割")}{number("edge_exclusion","端部除外","mm",.001)}{number("nonlocal_broadening","追加衝突 / ω")}</>}
    {["electrostatic","conduction"].includes(p.mode)&&options("linear_solver","線形解法",{direct:"直接法",amg:"AMG + CG"})}
   </Group>}</>}
   {fluid&&["mesh","geometry","material","chemistry"].includes(panel)&&<div className="sectionPad"><h3>平行平板・Ar 流体</h3><p className="note">二次電子放出、放電条件と輸送モデルは物理条件で変更できます。径方向は一様と仮定します。</p>{dim("gap","電極間距離")}{number("rf_cells","電極間分割")}{number("rf_stretch","壁際の集中度","",1,0,.98)}<button className="primary full" onClick={rebuild} disabled={busy}>分割を反映</button></div>}
   {pic&&["mesh","geometry","material","chemistry"].includes(panel)&&<div className="sectionPad">
    <h3>平行平板・PIC/MCC</h3>
    <p className="note">この解析では電極間を等間隔に分割し、平行平板内で Ar 放電を計算します。形状と衝突モデルは物理条件で指定します。</p>
    {dim("gap","電極間距離")}{number("pic_cells","電極間分割")}
    <button className="primary full" onClick={rebuild} disabled={busy}>分割を反映</button>
   </div>}
   {!planar&&panel==="geometry"&&<>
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
    <div className="sectionPad"><button className="primary full" onClick={rebuild} disabled={busy}>形状を反映・再メッシュ</button></div></>}
   {!planar&&panel==="mesh"&&<>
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
    <RefinementForm {...props}/>
    {mesh&&<Group name="メッシュ品質" icon={<Triangle/>}>{Object.entries(mesh.quality).map(([k,v])=><div className="row" key={k}>{k}<b>{fmt(v,5)}</b></div>)}</Group>}
   </>}
   {!planar&&panel==="material"&&<>
    {c.materials.map((a,i)=>{
     const put=(val:Partial<Material>)=>set({...c,materials:c.materials.map((r,j)=>i===j?{...r,...val}:r)})
     return <Group key={i} name={i+" · "+a.name} icon={<Layers/>} closed={i>1}>
      <input value={a.name} onChange={e=>put({name:e.target.value})}/>
      {([["epsilon_r","比誘電率",""],["loss_tangent","誘電正接",""],["mu_r","比透磁率",""],["conductivity","導電率","S/m"],["source",p.mode==="electrostatic"?"空間電荷":"電流密度",p.mode==="electrostatic"?"C/m³":"A/m²"]] as const).map(([k,l,u])=><NumberBox key={k} label={l} value={a[k]} unit={u} onChange={x=>put({[k]:x})}/>)}
     </Group>})}
    <div className="sectionPad"><button className="border" onClick={()=>set({...c,materials:[...c.materials,{name:"材料 "+c.materials.length,epsilon_r:1,mu_r:1,loss_tangent:0,conductivity:0,source:0}]})}><Plus/>材料を追加</button></div></>}
   {!planar&&panel==="chemistry"&&<Networks {...props}/>}
   {panel==="study"&&<StudyForm {...props}/>}
  </div>
 </aside>
}
