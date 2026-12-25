import {Atom,FlaskConical} from "lucide-react"
import {gasNames,mixGas,Fixed,NumberBox,Group} from "../controlWidgets"
import type {Kit} from "./kit"

// Gas conditions and the oxygen / hydrogen / helium chemistry families.
export function GasControls({k}:{k:Kit}){
 const {p,update,number,options,split,gas,partner,oxygen,silane,diluent,hydrogen,general}=k
 return <>
   {gas&&<Group name="ガス条件" icon={<FlaskConical/>}>
    {number("pressure","圧力","Pa")}
    {number("flow_sccm","流量","sccm")}
    {split("混合比",diluent,gasNames[partner]??partner,p.gas[diluent]||0,t=>update({gas:mixGas(p.gas,t)}))}
    {number("gas_temperature","入口温度","K")}
    {["swp","icp","ccp"].includes(p.mode)&&!silane&&!general&&<>
      {options("gas_model","元素輸送",{reservoir:"入口比率を保持",mixture:"混合・拡散"})}
      {p.gas_model==="mixture"&&number("binary_diffusion",diluent+"・"+(gasNames[partner]??partner)+" 拡散係数","cm²/s",1e-4)}
      {options("rate_model","電子衝突係数",{inlet:"入口条件",local:"局所温度・組成"})}
    </>}
    {diluent==="He"&&!oxygen&&!hydrogen&&<>
     <Fixed label="元素輸送" value="混合・拡散" why="窒素とヘリウムの原子数を保存します"/>
     {number("binary_diffusion","He・N₂ 拡散係数","cm²/s",1e-4)}
     <NumberBox label="He* と N₂ の Penning 電離係数" unit="10⁻¹⁷ m³/s" value={(p.he_penning??6.8e-17)*1e17} min={0} onChange={v=>update({he_penning:v*1e-17})}/>
     <small>He の断面積データが必要です。He⁺、He₂⁺、He 準安定三重項を輸送します。</small>
    </>}
    {silane&&<>
      <Fixed label="元素輸送" value="混合・拡散" why="R1 は gas_model=mixture を要求します（変更すると検証で拒否されます）"/>
      <Fixed label="Ar・SiH₄ 拡散係数" value="化学種別" why="化学種別の中性輸送では binary_diffusion を使用しません（バックエンドは 2e-5 m²/s 固定を要求し、実効値は null）"/>
      <Fixed label="電子衝突係数" value="局所温度・組成" why="R1 は rate_model=local・適応 EEDF キャッシュを強制します"/>
    </>}
   </Group>}
   {hydrogen&&<Group name="水素・負イオン" icon={<Atom/>}>
     <NumberBox label="電子エネルギー上限" unit="eV" min={120} max={240} value={p.h2_energy_max_ev??120}
      onChange={v=>update({h2_energy_max_ev:v})}/>
     <small>上限の拡張時は分割数も増やし、電離や負イオン密度の変化を確認します。原子 H の弾性断面積は 100 eV 以上で端点値を使います。</small>
     {number("binary_diffusion",diluent+"・H₂ 拡散係数","cm²/s",1e-4)}
     <NumberBox label="H 原子の壁面再結合確率" value={p.wall_h_recombination??.1} min={0} max={1} onChange={v=>update({wall_h_recombination:v})}/>
     {diluent==="He"&&<NumberBox label="He* 消光のうち電離する割合" value={p.he_h2_penning_fraction??0} min={0} max={1} onChange={v=>update({he_h2_penning_fraction:v})}/>}
     <small>H₂(v=1,2) と H⁻ を含む研究用の計算です。H₂ と希釈ガスに応じた衝突データが必要です。</small>
   </Group>}
   {oxygen&&<Group name="酸素・負イオン" icon={<Atom/>}>
     {diluent==="He"&&<p className="note">He の断面積データが必要です。He 準安定三重項の Penning 電離を含みます。</p>}
     <Fixed label="元素輸送" value="混合・拡散" why="酸素の原子数と希釈ガスの粒子数を保存します"/>
     {number("binary_diffusion",diluent+"・O₂ 拡散係数","cm²/s",1e-4)}
     <Fixed label="電子衝突係数" value="局所温度・組成" why="適応係数表で二項近似の結果を検証します"/>
    <NumberBox label="O 原子の壁面再結合確率 γ_O" value={p.gamma_O??.2} min={0} max={1} onChange={v=>update({gamma_O:v})}/>
    <NumberBox label="負イオン温度" unit="K" value={p.negative_ion_temperature??0} min={0} onChange={v=>update({negative_ion_temperature:v})}/>
    <small>γ_O は 0〜1。負イオン温度 0 K は局所ガス温度に追従します。どちらも校正変数で、設計最適化の対象外です。</small>
   </Group>}
 </>
}
