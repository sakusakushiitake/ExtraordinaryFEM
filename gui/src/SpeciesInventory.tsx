import {useEffect,useState} from "react"
import {api,fmt,errText,save,type Config} from "./types"

type Population=Record<string,number>
type Entry={id:string,phase:string,mass_amu:number,charge:number,formation_ev?:number,composition:Population}
type Event={id:string,location:string,reactants:Population,products:Population,source:string,
 moment?:string,coefficient?:number,units?:string,electrode:number,third_body?:Population,rate_law?:string}
type Catalogue={driver:string,scope:string,species:Entry[],reactions:Event[],external:Record<string,{status:string,database:string}>}
const sub=(s:string)=>s.replace(/[0-9]/g,c=>"₀₁₂₃₄₅₆₇₈₉"[Number(c)])
const formula=(s:string)=>s==="e"?"e⁻":sub(s).replace("_plus","⁺").replace("_minus","⁻")
 .replace("_meta","*").replace(/_(.+)/,"($1)")
const side=(s:Population)=>Object.entries(s).map(([k,n])=>(n===1?"":n)+formula(k)).join(" + ")||"壁"
export function SpeciesInventory({config}:{config:Config}){
 const [table,show]=useState<Catalogue>(),[error,fail]=useState(""),[selected,select]=useState("")
 useEffect(()=>{
   let alive=true
   show(undefined);fail("")
   api<Catalogue>("species",config).then(v=>{if(alive)show(v)}).catch(e=>{if(alive)fail(errText(e))})
   return ()=>{alive=false}
 },[config])
 if(!table)return <p className="note">{error||"反応種を確認中…"}</p>
 const {species,reactions}=table,focus=species.some(s=>s.id===selected)?selected:""
 const rows=focus?reactions.filter(r=>focus in r.reactants||focus in r.products):reactions
 return <div className="speciesCatalog">
  <h4>反応種一覧</h4>
  <div className="row"><span>{table.driver}　{species.length} 種</span>
   <button className="border" onClick={()=>save("species.json",new Blob([JSON.stringify(table,null,2)],{type:"application/json"}))}>JSON 保存</button></div>
  {table.scope==="mass_action_subset"&&<p className="note">追加の質量作用反応と有効なクラスタ反応を表示します。放電の全過程は含みません。</p>}
  {table.scope==="reference_topology"&&<p className="note">R1 の合成データを使う基準構成です。登録した反応の実効値は解析結果で確認できます。</p>}
  {Object.entries(table.external).map(([name,source])=><p key={name} className="note">
    <span className="row">{name}<b>{source.status==="verified"?"版を照合済み":"ファイル要確認"}</b></span>
    {source.database}
  </p>)}
  <table><thead><tr><th>種名</th><th>質量 u</th><th>電荷 e</th><th>生成 eV</th></tr></thead>
   <tbody>{species.map(s=><tr key={s.id} title={s.id}>
    <td>{formula(s.id)}</td><td>{fmt(s.mass_amu,5)}</td><td>{s.charge}</td><td>{fmt(s.formation_ev)}</td>
   </tr>)}</tbody>
  </table>
  <p className="note">生成エネルギーが未登録の種は「—」です。</p>
  <div className="row"><select aria-label="反応に含む種" value={focus} onChange={e=>select(e.target.value)}>
   <option value="">全ての反応</option>{species.map(s=><option key={s.id} value={s.id}>{formula(s.id)}</option>)}
  </select><span>{rows.length} 件</span></div>
  {rows.map(r=><details key={r.id}>
    <summary>{r.location==="surface"?"壁　":""}{side(r.reactants)} → {side(r.products)}</summary>
    <p>{r.id}　{r.rate_law||r.moment||("前因子 "+fmt(r.coefficient,5))}　{r.units}</p>
    {!!r.third_body&&Object.keys(r.third_body).length>0&&<p>第三体と効率　{Object.entries(r.third_body).map(([k,v])=>formula(k)+" "+fmt(v)).join("、")}</p>}
    {r.electrode!==0&&<p>電極への電荷移行 {r.electrode} e</p>}
    <p className="note">{r.source}</p>
  </details>)}
 </div>
}
