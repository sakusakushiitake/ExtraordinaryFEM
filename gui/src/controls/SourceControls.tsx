import {Antenna,Orbit,Zap} from "lucide-react"
import {NumberBox,Group} from "../controlWidgets"
import type {Kit} from "./kit"

// Power source of each mode: microwave / ICP coil, eigenmode searches, magnetics and electrodes.
export function SourceControls({k}:{k:Kit}){
 const {p,update,number,options,split,wave}=k
 return <>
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
 </>
}
