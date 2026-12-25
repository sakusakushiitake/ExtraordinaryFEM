import {FlaskConical,Layers,SlidersHorizontal} from "lucide-react"
import {R1_OPTIONS} from "../types"
import {Select,Fixed,DEFAULT_HYDROGENATED_DENSITY,RegisteredCollisions,NumberBox,Group} from "../controlWidgets"
import type {Kit} from "./kit"

// SiH₄/Ar R1 (explicit H₂⁺ CoupledDriver): deposition, boundary conditions and sensitivity settings.
export function SilaneControls({k}:{k:Kit}){
 const {p,update,silane,r1,silylBad,filmH,research}=k
 return <>
   {silane&&<Group name="PECVD 成膜" icon={<Layers/>}>
    <NumberBox label="膜密度 (Si 基準)" unit="kg/m³" value={p.film_density??2329} min={1} max={30000} onChange={v=>update({film_density:v})}/>
    <small>堆積速度 [Å/min] と Si 供給上限の換算に使う膜の質量密度です（結晶 Si は 2329 kg/m³）。校正変数で、設計最適化の対象外です。SiH₄/Ar の反応系と断面積は合成データで、結果は設計に使用できません。</small>
   </Group>}
   {silane&&<Group name="R1 反応系・境界条件" icon={<FlaskConical/>}>
    <Fixed label="H₂⁺" value="明示荷電輸送" why="H₂⁺ は荷電種として輸送します（壁面損失を含む）"/>
     <Select label="H 引き抜き反応の速度式" value={String(r1("abstraction_rate"))} options={R1_OPTIONS.abstraction_rate} onChange={x=>update({abstraction_rate:x})} title="abstraction_rate · H + SiH₄ → SiH₃ + H₂"/>
     <NumberBox label="SiH₃ 実効付着確率 s" value={Number(r1("silyl_sticking"))} min={0} max={1} onChange={v=>update({silyl_sticking:v})}/>
     <NumberBox label="SiH₃ 損失確率 β" value={Number(r1("silyl_loss"))} min={0} max={1} onChange={v=>update({silyl_loss:v})}/>
     <small className={silylBad?"r1Hint":""} role={silylBad?"alert":undefined}>{silylBad?"0 ≤ s ≤ β ≤ 1 を満たしていません（s > β）。このままでは検証で拒否されます。":"0 ≤ s ≤ β ≤ 1。s は成膜する実効付着確率、β は全損失確率（測定値 s = 0.09、β = 0.26）。不確かさ変数で、設計最適化の対象外です。"}</small>
    <Select label="入口条件" value={String(r1("inlet_bc"))} options={R1_OPTIONS.inlet_bc} onChange={x=>update({inlet_bc:x})} title="inlet_bc"/>
    {r1("inlet_bc")==="fixed_mole_fraction"&&<small className="r1Hint">固定モル分率は比較用の境界条件です。実 Si 流入は公称供給と一致しません（feed_flux_mismatch）。</small>}
    <Select label="成膜する境界" value={String(r1("deposition_wall"))} options={R1_OPTIONS.deposition_wall} onChange={x=>update({deposition_wall:x})} title="deposition_wall"/>
    <Select label="出口逆流の扱い" value={String(r1("outlet_backflow_policy"))} options={R1_OPTIONS.outlet_backflow_policy} onChange={x=>update({outlet_backflow_policy:x})} title="outlet_backflow_policy"/>
    {r1("outlet_backflow_policy")==="inert_reservoir"&&<small className="r1Hint">不活性リザーバは比較用の出口条件です。</small>}
    <Select label="中性輸送" value={String(r1("neutral_transport"))} options={R1_OPTIONS.neutral_transport}
     onChange={x=>update({neutral_transport:x,binary_diffusion:2e-5})}
     title="neutral_transport · Chapman–Enskog（補正速度）または Maxwell–Stefan（多成分の自己無撞着な拡散）"/>
    <Fixed label="電子衝突断面積" value="化学種別" why="R1 は化学種別の電子衝突断面積を使用します"/>
    <NumberBox label="負イオン温度" unit="K" value={Number(r1("negative_ion_temperature"))} min={0} onChange={v=>update({negative_ion_temperature:v})}/>
    <small>負イオン温度 0 K は局所ガス温度に追従します。R1 は無バイアスの二項近似 ICP で、RF バイアス・電子 MCC・入射イオン MCC・二次電子放出は使用しないため、それらの設定は表示しません。</small>
   </Group>}
   {silane&&<Group name="感度・膜厚仮定・研究設定" icon={<SlidersHorizontal/>} closed>
    {research&&<small className="r1Hint researchNote" role="note">研究・感度設定が有効です。結果は感度評価用で、通常の運転点や設計の判断には使えません。</small>}
    <Select label="SiH₃ 非成長損失の分岐" value={String(r1("silyl_non_growth_branch"))} options={R1_OPTIONS.silyl_non_growth_branch}
     onChange={x=>update({silyl_non_growth_branch:x})} title="silyl_non_growth_branch · 不確かさ変数（β − s の非成長損失を H 引き抜きと対再結合へ分ける仮定）"/>
    <small>不確かさ変数です。標準（被覆率で分配）以外は感度評価用の設定です。</small>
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
     <small>すべり・温度跳躍は一次の感度評価で、遷移流・自由分子流での妥当性は未検証です。符号付き電位は浮遊窓のシース領域を追加で認証する研究用の設定です（既定は無効）。いずれも感度評価用の設定です。</small>
    </details>
   </Group>}
 </>
}
