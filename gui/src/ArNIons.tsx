import {useEffect,useState} from "react"
import {Orbit} from "lucide-react"
import {Group,NumberBox,Select} from "./controlWidgets"
import {fmt,pc,type Result} from "./types"

export const ionRateLabels:Record<string,string>={
 arn_plus_cross_section_m2:"Ar⁺ と N₂ の反応断面積",arn_plus_ct_m3_s:"N₂⁺ と Ar の電荷移行",
 arn_plus_dr_m3_s:"ArN⁺ 解離性再結合",arn2_plus_dr_m3_s:"ArN₂⁺ 解離性再結合",
 arn2_break_m3_s:"ArN₂⁺ 解離",arn2_to_arn_s:"ArN₂⁺ → ArN⁺",arn_to_arn2_m6_s:"ArN⁺ → ArN₂⁺"}
export const rateUnit=(k:string)=>k.endsWith("_m6_s")?"m⁶/s":k.endsWith("_m3_s")?"m³/s":
 k.endsWith("_m2")?"m²":k.endsWith("_s")?"s⁻¹":""
export function validRate(k:string,text:string){
 if(!text.trim())return true
 if(!/^(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?$/i.test(text.trim()))return false
 const n=Number(text)
 if(k==="ar2_assoc_scale")return n>=0&&n<=1.e4
 if(k==="momentum_m2"||k==="neutral_sticking")return n>0&&n<=(k==="momentum_m2"?1e-15:1.)
 return n>=0&&n<=(k.endsWith("_m6_s")?1e-32:k.endsWith("_m3_s")?1e-8:k.endsWith("_m2")?1e-16:1.e30)
}

type Params=Record<string,any>
function OptionalRate({name,label,value,apply}:{name:string,label:string,value?:number,apply:(x:number|null)=>void}){
 const old=String(value??"")
 const [draft,edit]=useState(old)
 useEffect(()=>edit(old),[old])
 const ok=validRate(name,draft)
 return <label className="control" title={name}>
  <span>{label}</span><span className="number">
   <input aria-label={label+"（連成）"} value={draft} placeholder="未指定" aria-invalid={!ok} spellCheck={false}
     onKeyDown={e=>{if(e.key==="Enter")e.currentTarget.blur()}} onChange={e=>edit(e.target.value)}
     onBlur={()=>{if(ok)apply(draft.trim()?Number(draft):null);else edit(old)}}/>
   <span>{rateUnit(name)}</span>
  </span>
 </label>
}
export function IonOptions({p,update}:{p:Params,update:(v:Params)=>void}){
 const rates=p.arn_ions
 function set(key:string,value:number|null){update({arn_ions:{...rates,[key]:value}})}
 const pureAr=p.gas?.Ar===1&&!(p.gas?.N2>0)
 if(pureAr)return <Group name="Ar₂⁺ イオン" icon={<Orbit/>} closed={(p.cluster_ions??"off")==="off"}>
  <Select label="正イオン反応系" value={p.cluster_ions==="ar2"?"ar2":"off"} disabled={!!p.hybrid_iterations}
   options={{off:"Ar⁺ のみ",ar2:"Ar₂⁺ を追加（純 Ar）"}} onChange={cluster_ions=>update({cluster_ions})}/>
  {!!p.hybrid_iterations&&<small>追加イオンを解くには電子軌道の係数反復を 0 にします。</small>}
  <small>Ar⁺ + 2Ar → Ar₂⁺ + Ar と Ar₂⁺ の解離性再結合（Ar* + Ar）を連成します。移動度と準安定種への分岐は仮定値で、
   三体電子再結合・反応熱・シース内解離は含みません。純 Ar 大域 Newton とは併用できません。</small>
 </Group>
 return <Group name="クラスタと Ar–N イオン" icon={<Orbit/>} closed={!rates}>
  <Select label="正イオン反応系" value={p.cluster_ions??"off"} disabled={!!p.hybrid_iterations}
   options={{off:"Ar⁺・N₂⁺・N⁺",n4:"N₄⁺ を追加",n3_n4:"N₃⁺ と N₄⁺ を追加"}}
   onChange={cluster_ions=>update({cluster_ions})}/>
  {!!p.hybrid_iterations&&<small>追加イオンを解くには電子軌道の係数反復を 0 にします。</small>}
  {p.cluster_ions==="n3_n4"&&p.gas.Ar>0&&<>
    <Select label="Ar–N イオン連成" value={String(!!rates)} options={{false:"無効",true:"3 種を追加（感度計算）"}}
     onChange={x=>update({arn_ions:x==="true"?{}:null})}/>
    {rates&&<>
     <small>ArN⁺・ArN₂⁺・Ar₂⁺ を含む 8 イオンを解きます。空欄の経路は除外します。入力値は仮定で、指数表記を使えます。</small>
     {Object.entries({arn2_assoc_m6_s:"ArN₂⁺ 三体会合",...ionRateLabels}).map(([k,label])=>
      <OptionalRate key={k} name={k} label={label} value={rates[k]} apply={x=>set(k,x)}/>)}
     <NumberBox label="Ar₂⁺ 会合の倍率" value={rates.ar2_assoc_scale??1} min={0} max={1.e4} onChange={x=>set("ar2_assoc_scale",x)}/>
     <NumberBox label="追加イオンの運動量移行" value={rates.momentum_m2??1.e-18} unit="m²"
      min={Number.MIN_VALUE} max={1.e-15} onChange={x=>set("momentum_m2",x)}/>
     <small>Ar⁺ と N₂ の反応断面積は 8.2〜41.2 eV の区間で一定と仮定します。追加反応の発熱やシース内解離は含みません。</small>
    </>}
  </>}
 </Group>
}

const names:Record<string,string>={ArN_plus:"ArN⁺",ArN2_plus:"ArN₂⁺",Ar2_plus:"Ar₂⁺"}
export function IonBalances({r}:{r:Result}){
 const values=r.stats,meta=r.metadata.arn_ions
 const dimer=meta?.model==="argon-dimer-v1",evaluated:string[]=meta?.evaluated??[],inputs=meta?.rates??{}
 const rows=Object.entries(names).filter(([k])=>!dimer||k==="Ar2_plus")
 return <div className="ionBalances">
  <h4>{dimer?"純 Ar・Ar₂⁺ 連成":"8 イオン連成の感度計算"}</h4>
  <p>分母はこの計算での全イオンのウェハ到達数と、放電内の電子数です。{dimer?"":"生成係数がない種は未評価です。"}</p>
  <table><thead><tr><th>追加種</th><th>到達数比</th><th>在庫比</th><th>生成 s⁻¹</th><th>再結合 s⁻¹</th><th>収支差</th></tr></thead>
   <tbody>{rows.map(([k,name])=><tr key={k}><td>{name}</td>
    {evaluated.includes(k)&&values[k+"_source_s"]!=null?<><td>{pc(values[k+"_wafer_flux_fraction"])}</td>
     <td>{pc(values[k+"_fraction_avg"])}</td><td>{fmt(values[k+"_source_s"])}</td>
     <td>{fmt(values[k+"_recomb_s"])}</td><td>{pc(values[k+"_balance_error"])}</td></>:<td colSpan={5}>未評価</td>}
   </tr>)}</tbody></table>
  {dimer?<p>Ar₂⁺ 会合の倍率　{fmt(inputs.ar2_assoc_scale??1)}　運動量移行断面積　{fmt(inputs.momentum_m2??1e-18)} m²
   三体電子再結合・反応熱・シース内解離は未考慮です。</p>:
  <p>仮定した ArN₂⁺ 会合係数　{inputs.arn2_assoc_m6_s==null?"未指定":fmt(inputs.arn2_assoc_m6_s)+" m⁶/s"}
   反応熱とシース内解離は未考慮です。</p>}
 </div>
}
