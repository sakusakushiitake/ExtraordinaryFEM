import {Layers,Settings2,Zap} from "lucide-react"
import {Select,NumberBox,Group} from "../controlWidgets"
import type {Kit} from "./kit"

// 1D periodic RF fluid (rf_fluid): discharge, walls, transport and periodic steady state.
export function RfFluidControls({k}:{k:Kit}){
 const {p,update,number,dim,options}=k
 return <>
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
 </>
}
