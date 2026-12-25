import {Settings2} from "lucide-react"
import {Select,Fixed,NumberBox,Group,ComputeDeviceControl} from "../controlWidgets"
import {nonlinearAvailable,argonNewtonAvailable} from "../controlTransitions"
import type {Kit} from "./kit"

// Numerical settings of each solver family (R1, GeneralPlasma, Ar/N₂ fluid, waves).
export function SolverControls({k}:{k:Kit}){
 const {p,update,number,options,planar,gas,wave,silane,general,r1}=k
 return <>
   {!planar&&<Group name="数値設定" icon={<Settings2/>} closed>
    <ComputeDeviceControl value={String(p.compute_device??"auto")} onChange={v=>update({compute_device:v})}/>
    {silane&&<>
      <Fixed label="EEDF" value="二項近似" why="R1 は eedf=two_term を要求します"/>
      <Select label="エネルギー分割" value={String(p.energy_cells)} options={{480:"480",960:"960",1920:"1920"}}
        onChange={x=>update({energy_cells:Number(x)})} title="energy_cells · R1 では 480・960・1920 を選択できます"/>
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
    {general&&gas&&<>
      <Fixed label="EEDF" value="二項近似・局所組成" why="電子輸送と高周波導電率を同じ電子エネルギー分布から計算します"/>
      {p.mode==="swp"&&number("energy_cells","エネルギー分割","",1,600,6000)}
      <Fixed label="荷電粒子輸送" value="Poisson 連成" why="全粒子の流束と空間電荷を連成します"/>
      {options("charge_solver","連立方程式",{krylov:"Krylov ＋ 分解再利用",mixed:"混合精度 ＋ 倍精度残差検査"})}
      {number("ne_initial","初期電子密度","m⁻³")}{number("te_initial","電子温度","eV")}
      {number("max_iterations","反復上限")}{p.mode==="swp"&&number("relaxation","緩和係数")}
      {number("edge_exclusion","端部除外","mm",.001)}
    </>}
    {(gas||p.mode==="microwave")&&!silane&&!general&&<>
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
       {p.ar_resonance_model==="two_state"&&p.mode==="icp"&&<>
        <Select label="純 Ar 大域 Newton" value={String(!!p.ar_newton)}
          options={{false:"通常反復",true:"Newton–GMRES"}} disabled={!argonNewtonAvailable(p)}
          onChange={x=>update({ar_newton:x==="true"})}/>
        <small>バイアスなしの等温・純 Ar、固定シース、Poisson ドリフト拡散で使用できます。反復上限は試行を含めて 42 以上です。</small>
       </>}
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
       <small>Maxwell 分布の縦応答の近似です。極数・格子に対する吸収電力と位相混合の変化、電子密度の最大変調率を確認してください。</small></>}{!general&&!silane&&number("wave_refinements","電磁場の細分化回数","",1,0,8)}
     {Number(p.wave_refinements)>0&&<>{number("wave_fraction","分割対象の重み","%",.01,.001,1)}
      {p.wave_pressure>0&&<><Select label="縦波を優先する終盤の段数" value={String(p.wave_pressure_levels??0)}
       options={Object.fromEntries(Array.from({length:p.wave_refinements+1},(_,i)=>[i,i===0?"なし":i+" 段"]))}
       onChange={x=>update({wave_pressure_levels:Number(x)})}/>
       <small>解像不足の吸収割合が 1% を超えている間、追加節点あたりの吸収が大きい領域を優先します。</small></>}
      <small>輸送格子は固定し、吸収・電場・共鳴層から分割範囲を自動選択します。各段で収束を確認するため、反復上限にも余裕を持たせてください。</small></>}
     {options("subcell","共鳴層積分",{"true":"解析積分","false":"セル平均"})}</>}
      {p.mode==="swp"&&!general&&!silane&&<>
      <Select label="縦波の非線形応答" value={p.wave_response??"linear"}
        options={p.microwave_reference==="incident"?{linear:"線形",maxwell:"高調波とポートを連成"}:
          {linear:"線形",nonlinear:"加熱分布を連成（研究用）"}}
        disabled={!nonlinearAvailable(p)&&!nonlinearAvailable(p,"maxwell")} onChange={x=>update({wave_response:x})}/>
      {["maxwell","nonlinear"].includes(p.wave_response)?<>
       <Select label="加熱計算の高調波上限" value={String(p.wave_harmonics??3)}
        options={{1:"基本波",2:"2 次",3:"3 次",4:"4 次",5:"5 次",6:"6 次",7:"7 次"}}
        onChange={x=>update({wave_harmonics:Number(x)})}/>
       {p.wave_response==="maxwell"?<small>入射電力を保ち、各次数の放射と衝突損失を計算します。打切り残差が 1% を超えた場合は次数を上げて確認してください。</small>:
        <small>吸収電力を一定に保ち、加熱分布を輸送へ戻します。反射と給電特性は基本波の線形解です。</small>}
      </>:<small>単一または同期給電、固定シース、圧力係数1または3、追加分割と電子軌道なしで使えます。入射指定は整合なし・断面固有モード・半径二乗の補正、吸収指定は整合なしまたは固定整合に対応します。</small>}
     </>}
    {gas&&!silane&&!general&&<>{number("max_iterations","反復上限")}{number("tolerance","収束許容値")}{number("relaxation","緩和係数")}{number("anderson","Anderson 履歴")}{number("rf_samples","RF 位相分割")}{number("edge_exclusion","端部除外","mm",.001)}{number("nonlocal_broadening","追加衝突 / ω")}</>}
    {["electrostatic","conduction"].includes(p.mode)&&options("linear_solver","線形解法",{direct:"直接法",amg:"AMG + CG"})}
   </Group>}
 </>
}
