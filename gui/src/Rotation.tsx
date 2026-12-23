import {Activity, Orbit} from "lucide-react"
import {Group, Select} from "./controlWidgets"
import {fmt, pc, type Summary} from "./types"
import type {Params} from "./controlTransitions"

export function RotationOptions({p,update}:{p:Params,update:(v:Params)=>void}){
 const reversible=p.n2_rotation==="reversible"
 const uniform=(p.kinetic_grid??"uniform")==="uniform"
 const hybrid=p.hybrid_iterations>0
 return <Group name="N₂ 回転と電子冷却" icon={<Orbit/>}>
  <Select label="回転エネルギー交換" value={p.n2_rotation??"forward_only"} disabled={hybrid}
   options={{forward_only:"順方向のみ（標準）",reversible:"可逆・超弾性を含む"}}
   onChange={x=>update({n2_rotation:x})}/>
  {hybrid?<small>回転交換の切替には電子 MCC の係数反復をオフにしてください。</small>:<>
   {reversible&&<small className="r1Hint">検証用。電子へ戻るエネルギーを含めます。
    {p.gas_heat?"ガス加熱も変わります。":"ガス温度は固定です。"}
    {uniform&&"低温域では細分化格子とも比較してください。"}</small>}
   <details className="rotationOptions">
    <summary>エネルギー格子・比較条件</summary>
    <Select label="エネルギー格子" value={p.kinetic_grid??"uniform"}
     options={{uniform:"一様",refined:"低エネルギーを細分化"}}
     onChange={x=>update({kinetic_grid:x})}/>
    {!uniform&&p.rate_cache!=="adaptive"&&<small>細分化格子の自動設定は従来の低温係数表と個別解法です。一様格子の拡張・連成と比べる場合は両方を明示してください。</small>}
    {p.rate_cache!=="adaptive"&&<Select label="低温係数表" value={p.cold_rates??"auto"}
     options={{auto:"自動",legacy:"従来",extended:"低温域を追加"}}
     onChange={x=>update({cold_rates:x})}/>}
    <Select label="N₂ 三重項の解法" value={p.triplet_solver??"auto"}
     options={{auto:"自動",scalar:"個別",coupled:"連成"}}
     onChange={x=>update({triplet_solver:x})}/>
    {p.rate_cache!=="adaptive"&&<small>数値設定を固定して比べる場合は低温係数表と三重項の両方を指定し、回転交換だけを変えて「解析実行」で初期状態から解きます。</small>}
    {uniform&&p.mode==="swp"&&p.bias_mode!=="off"&&p.rate_cache!=="adaptive"&&p.cold_rates!=="legacy"&&p.triplet_solver!=="scalar"&&<Select label="停滞時の再試行" value={String(p.n2_rotation_restart??true)}
     options={{true:"反復上限内",false:"なし"}} onChange={x=>update({n2_rotation_restart:x==="true"})}
     title="一様格子・拡張係数表・三重項連成の独立計算が停滞した場合、物理設定を維持して Anderson 履歴や緩和係数を変え、総反復上限内で再試行します。"/>}
   </details>
  </>}
 </Group>
}

export function RotationDiagnostics({r,show,compare}:{r:Omit<Summary,"mesh">,show?:(key:string)=>void,compare?:()=>void}){
 const s=r.stats,k=r.metadata?.ar_n2_kinetics,e=r.electron_energy
 if(!k||e?.limit_W==null)return null
 const nitrogen=!!(s.cost_N2_rotation_W||k.triplet_active)
 if(!nitrogen&&!s.floor_nodes&&!s.energy_knot_slopes&&!s.coupling_relaxation_iteration)return null
 const floor=s.floor_nodes>0
 const outsideRates=r.warnings.some(x=>x.code==="rate_range"||x.code==="cold_eedf")
 const floorDominates=e.floor_alone_exceeds||(!e.outside_alone_exceeds&&e.floor_fraction>=.5)
 return <section className="rightSection rotationBalance" aria-label="電子エネルギー収支">
  <div className="row"><h4><Activity/>電子エネルギー収支</h4>
   <span className={"tag "+(e.local_passed?"energyWithin":"energyAbove")}>{e.local_passed?"基準内":"基準超過"}</span>
  </div>
  <div className="values">
   <div className="row"><span>局所残差 / 基準</span><b>{fmt(s.energy_local_residual,4)} / {fmt(e.threshold)}</b></div>
   <div className="row"><span>最低電子温度</span><b>{fmt(s.Te_min,4)} eV</b></div>
   {floor&&<>
    <div className="row"><span>下限 {fmt(e.floor_eV)} eV</span><b>{s.floor_nodes} 節点</b></div>
    <div className="row"><span>下限の不均衡 / 許容値</span><b>{fmt(s.floor_absolute_W*1e6,4)} / {fmt(e.limit_W*1e6,4)} µW</b></div>
    <div className="row"><span>全不均衡に占める割合</span><b>{pc(e.floor_fraction)}</b></div>
   </>}
  </div>
  {floor&&!e.local_passed&&<p className="rotationNote">{e.floor_alone_exceeds?"下限節点だけで許容値に達しています。":"下限節点だけでは許容値に達しません。"}
   {e.outside_alone_exceeds&&"下限以外の不均衡も許容値以上です。"}
   {s.floor_signed_W>0&&"下限では損失が加熱を上回ります。"}</p>}
  {floor&&outsideRates&&<p className="rotationNote">係数表の範囲外または分布の外挿を含みます。低温表とエネルギー分割を確認してください。</p>}
  {compare&&!outsideRates&&floorDominates&&k.n2_rotation==="forward_only"&&floor&&!e.local_passed&&s.floor_signed_W>0&&s.floor_rotation_W>0&&
   <div className="rotationContrast">
    <p>回転による電子加熱を含めて比較できます。元の結果は履歴に残ります。</p>
    <button className="border" onClick={compare} title="同じ格子と数値設定で別の計算を開始します。回転交換とガスへの熱移送が変わります。">可逆回転で初期状態から再計算</button>
   </div>}
  {s.rotation_restart_iteration>0&&<p className="rotationNote">{s.rotation_restart_iteration} 反復後、履歴を {s.rotation_restart_depth} 段にして再試行しました。</p>}
  {s.coupling_restart_iteration>0&&<p className="rotationNote">通算 {s.coupling_restart_iteration} 反復後、緩和係数を {fmt(s.coupling_restart_relaxation)} にして再試行しました。</p>}
  {s.coupling_relaxation_iteration>0&&<p className="rotationNote">{s.coupling_relaxation_iteration} 反復目から緩和係数を {fmt(s.coupling_relaxation)} に変更しました。</p>}
  {s.energy_knot_slopes>0&&<p className="rotationNote">係数表の狭い温度区間を分けて温度の更新量を計算しました。</p>}
  {nitrogen&&<details open={floor&&!e.local_passed}>
   <summary>N₂ 回転 · {k.n2_rotation==="reversible"?"可逆":"順方向"}</summary>
   <div className="values">
    <div className="row"><span>格子 / 低温表</span><b>{k.kinetic_grid==="refined"?"細分化":"一様"} / {r.metadata.rate_cache==="adaptive"?"適応":k.cold_rates==="extended"?"拡張":"従来"}</b></div>
    <div className="row"><span>三重項の解法</span><b>{k.triplet_active?"連成":k.triplet_solver==="coupled"?"連成対象外":"個別"}</b></div>
    {r.metadata.rate_cache!=="adaptive"&&r.metadata.temperature_interval?.length===2&&
     <div className="row"><span>係数表の温度範囲</span><b>{fmt(r.metadata.temperature_interval[0],4)} – {fmt(r.metadata.temperature_interval[1],4)} eV</b></div>}
    <div className="row"><span>電子の回転損失</span><b>{fmt(s.cost_N2_rotation_W,4)} W</b></div>
    {s.gas_rotation_W!=null&&<div className="row"><span>ガスへの回転熱</span><b>{fmt(s.gas_rotation_W,4)} W</b></div>}
    {floor&&<>
     <div className="row"><span>下限の正味損失超過</span><b>{fmt(s.floor_signed_W*1e6,4)} µW</b></div>
     <div className="row"><span>下限の回転損失</span><b>{fmt(s.floor_rotation_W*1e6,4)} µW</b></div>
     <div className="row"><span>下限以外の不均衡</span><b>{fmt(e.outside_floor_W*1e6,4)} µW</b></div>
    </>}
   </div>
   {show&&r.fields.nodes.q_energy_defect&&<button className="link" onClick={()=>show("q_energy_defect")}>局所不均衡の分布を表示</button>}
   {show&&r.fields.nodes.q_N2_rotation&&<button className="link" onClick={()=>show("q_N2_rotation")}>回転損失の分布を表示</button>}
  </details>}
 </section>
}
