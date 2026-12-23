import {useEffect,useState} from "react"
import {Play,Undo2,Waypoints} from "lucide-react"
import {api,Config,fmt,errText} from "./types"
import {CrossSections} from "./CrossSections"
import {RotationSweep} from "./RotationSweep"
import {SpeciesInventory} from "./SpeciesInventory"
import {PhysicsDatabase} from "./PhysicsDatabase"
import {gasNames,Group,NumberBox,Select} from "./controlWidgets"

type FormProps={config:Config,set:(x:Config)=>void,report:(e:string)=>void,busy:boolean,study:(path:string,p:any)=>void}

function Reactions({config,report,set}:Pick<FormProps,"config"|"report"|"set">){
 return <CrossSections active={config.chemistry} report={report} onChange={chemistry=>set({...config,chemistry})}/>
}

function SwarmForm({config,study}:Pick<FormProps,"config"|"study">){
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

export function Networks({config,report,set,study}:Pick<FormProps,"config"|"report"|"set"|"study">){
 const [panel,P]=useState("cross")
 const enabled=["swp","icp","ccp"].includes(config.parameters.mode)
 const props={config,report,set}
 // O₂/He/H₂ (GeneralPlasma) compile their own mechanism: species inventory and the physics database only.
 const general=enabled&&["O2","He","H2"].some(g=>g in config.parameters.gas)
 const tabs=general?[["species","反応種"],["db","データベース"]]:
  [["cross","断面積"],["species","反応種"],["gas","気相反応"],["surface","表面反応"],["swarm","電子群"],["db","データベース"]]
 const view=tabs.some(([id])=>id===panel)?panel:tabs[0][0]
 return <>
  {enabled&&<div className="subnav" role="group" aria-label="反応設定">
   {tabs.map(([id,title])=>
    <button className={view===id?"active":""} onClick={()=>P(id)} key={id}>{title}</button>)}
  </div>}
  {!enabled||view==="cross"?<Reactions {...props}/>:view==="species"?<SpeciesInventory config={config}/>:view==="db"?<PhysicsDatabase {...props}/>:view==="swarm"?<SwarmForm config={config} study={study}/>:view==="gas"?<ReactionEditor {...props}/>:<SurfaceEditor {...props}/>}
 </>
}

function SurfaceEditor({config,set}:Pick<FormProps,"config"|"set">){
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

function ReactionEditor({config,report,set}:Pick<FormProps,"config"|"report"|"set">){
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

export function RefinementForm({config,busy,study,report}:Pick<FormProps,"config"|"busy"|"study"|"report">){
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

export function StudyForm({study,busy,report,config}:Pick<FormProps,"study"|"busy"|"report"|"config">){
 const [axis,A]=useState("inner_power_fraction"),[values,V]=useState("0.3, 0.5, 0.7"),[method,M]=useState("sweeps")
 const [objective,O]=useState("wafer.ion_flux.cv"),[budget,B]=useState(9),[limit,L]=useState(0)
 const oxygen="O2" in config.parameters.gas,silane="SiH4" in config.parameters.gas
 const axes:Record<string,[string,string]>={powered_ring_width:["外周電極幅 [m]","0.004, 0.008, 0.016"],...(silane?{"gas.SiH4":["SiH₄ モル分率","0.8, 0.9, 0.95"]}:"H2" in config.parameters.gas?{"gas.H2":["H₂ モル分率","0.05, 0.1, 0.15"]}:oxygen?{"gas.O2":["O₂ モル分率","0.8, 0.9, 0.95"]}:{"gas.N2":["N₂ モル分率","0.05, 0.1, 0.15"]}),slot_width:["スロット幅 [m]","0.015, 0.018, 0.021"],"slot_radii.0":["内側スロット半径 [m]","0.05, 0.06, 0.07"],"slot_radii.1":["外側スロット半径 [m]","0.15, 0.16, 0.17"],wall_n_recombination:["窒素再結合確率","0.01, 0.02, 0.05"],inner_power_fraction:["内側比率","0.3, 0.5, 0.7"],pressure:["圧力 [Pa]","5, 10, 20"],microwave_power:["主電力 [W]","250, 500, 750"],microwave_frequency:["主周波数 [Hz]","915e6, 2e9"],bias_power:["RF 電力 [W]","10, 30, 50"],gap:["ギャップ [m]","0.10, 0.13, 0.16"],window:["窓厚 [m]","0.01, 0.02, 0.03"],phase_deg:["位相差 [°]","0, 90, 180"],size:["要素寸法 [m]","0.006, 0.004, 0.003"]}
 const [axis2,A2]=useState(""),[values2,V2]=useState("400, 650"),[search,Search]=useState("coordinate")
 const [nWeight,NW]=useState(1),[minIon,MI]=useState(0),[minN,MN]=useState(0)
 const [variation,W]=useState("single"),[band,BW]=useState(10),[pathPoints,PP]=useState("0.5, 0.425, 0.35")
 const cost=variation==="pressure"?3:variation==="path"?2+pathPoints.split(/[,、\s]+/).filter(Boolean).length:1
 const [continuation,C]=useState(false)
 const [pathMode,S]=useState("single"),[starts,D]=useState("1e16, 1e17, 3e17"),[gap,G]=useState(3)
 const canRotate=config.parameters.mode==="swp"&&!oxygen&&!silane&&!["He","H2"].some(g=>g in config.parameters.gas)&&!config.parameters.hybrid_iterations
 const mode=method==="rotation"&&!canRotate?"sweeps":method
 const sweep=mode==="sweeps"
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
   study(mode,{model:config,continuation:variation!=="path"&&continuation,bounds,method:search,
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
  study(mode,{model:config,paths,branch_tolerance:gap*.01,continuation:both||continuation,axes:{[axis]:v}})
 }
 return <div className="sectionPad">
  <h3>設計探索</h3>
  <div className="controls">
  <Select label="方式" value={mode} onChange={M} options={{sweeps:"条件掃引",...(canRotate?{rotation:"Ar/N₂ 一括（可逆回転）"}:{}),optimizations:"制約付き最適化"}}/>
  {mode==="rotation"?<RotationSweep config={config} study={study} busy={busy}/>:<>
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
  <button className="primary" disabled={busy} onClick={start}><Play/>{sweep?"掃引を開始":"最適化を開始"}</button></>}
  </div></div>
}
