import {Atom,Orbit,Waypoints,Zap} from "lucide-react"
import {Select,Fixed,Group} from "../controlWidgets"
import {RotationOptions} from "../Rotation"
import {IonOptions} from "../ArNIons"
import type {Kit} from "./kit"

// Ar/N₂ discharge options: rotation, cluster ions, N₂ vibration, RF bias, particle MCC and walls.
export function DischargeControls({k}:{k:Kit}){
 const {p,g,update,number,dim,options,gas,oxygen,silane,hydrogen,general}=k
 return <>
   {["swp","icp","ccp"].includes(p.mode)&&p.gas.N2>0&&!general&&!silane&&<RotationOptions p={p} update={update}/>}
    {["swp","icp","ccp"].includes(p.mode)&&!general&&!silane&&(p.gas.N2>0||p.gas.Ar===1)&&<IonOptions p={p} update={update}/>}
   {["swp","icp","ccp"].includes(p.mode)&&p.gas.N2>0&&!general&&<Group name="N₂ 振動励起" icon={<Orbit/>}>
    {options("vibration_model","振動エネルギー",{off:"基底準位からの励起",transport:"輸送・超弾性衝突"})}
    {p.vibration_model==="transport"&&<>
     <Select label="振動準位分布" value={p.vibration_vdf??"boltzmann"}
       options={{boltzmann:"単一振動温度",two_moment:"V4・低準位と高準位"}}
       onChange={x=>update({vibration_vdf:x})}/>
     {p.vibration_vdf==="two_moment"&&<>
      <Select label="上限解離の生成物" value={String(!!p.vibration_products)}
       options={{"false":"エネルギーのみ","true":"N₂ 消費と 2 N 生成"}}
       onChange={x=>update({vibration_products:x==="true"})}/>
      <Select label="電子励起の配分" value={p.vibration_pumping??"low"}
       options={{low:"低準位のみ",state_resolved:"46 準位の重みで配分"}}
       onChange={x=>update({vibration_pumping:x})}/>
      <small>励起電力の配分には Maxwell 分布と推定断面積を使います。実験との照合は未完了です。</small>
     </>}
     {options("vibration_charge_transfer","Ar⁺ → N₂⁺",{level:"振動準位別",constant:"一定の速度係数"})}
     <small>振動緩和確率</small>
     {number("vibration_wafer","ウェハ","%",.01,0,100)}
     {number("vibration_wall","チャンバー壁","%",.01,0,100)}
     {number("vibration_window","誘電体窓","%",.01,0,100)}
     {number("vt_atoms","N 衝突の緩和倍率","倍")}
     {number("vt_molecules","Ar・N₂ の緩和倍率","倍")}
     <small>高準位と壁面反応には仮定を含みます。電子 MCC は診断専用です。</small>
    </>}
   </Group>}
   {gas&&p.mode!=="dc_glow"&&!silane&&!general&&<Group name="RF バイアス" icon={<Zap/>}>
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
   {gas&&p.mode!=="dc_glow"&&!silane&&!general&&<Group name="非局所電子・MCC" icon={<Waypoints/>} closed>
    {number("electron_samples","初期電子数","",1,0,2000000)}
    {p.electron_samples>0&&<>
     {number("electron_time","追跡期間","ns",1.e-9)}
     {number("electron_steps_per_cycle","1周期分割")}
     {number("electron_max_dt","最大刻み","ps",1.e-12)}
     {number("electron_burn_fraction","過渡除外比率")}
     {number("electron_smoothing","平滑化長","mm",.001)}
     {p.mode==="swp"&&number("electron_wave_refinements","追跡用の追加細分化","段",1,0,8-p.wave_refinements)}
     {options("electron_field","電場補間",{cell:"要素ごと",continuous:"節点で連続",...(p.mode==="swp"?{edge:"接線連続・辺要素"}:{})})}
     {p.vibration_model!=="transport"&&(p.cluster_ions??"off")==="off"&&number("hybrid_iterations","係数反復上限")}
     {p.hybrid_iterations>0&&<>
      {number("hybrid_weight","粒子係数の比率")}{number("hybrid_damping","緩和係数")}
      {number("hybrid_limit","係数補正上限")}{number("hybrid_tolerance","判定閾値")}
     </>}
     {number("random_seed","乱数シード")}
    </>}
    <small>初期電子数 0 で無効。係数反復 0 は軌道診断のみ。有効時は電子反応を流体に戻します。</small>
   </Group>}
   {gas&&p.mode!=="dc_glow"&&!silane&&!general&&<Group name="入射イオン・MCC" icon={<Orbit/>} closed>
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
    {number("wall_temperature","壁温度","K")}{!oxygen&&!silane&&!hydrogen&&number("wall_n_recombination","N 再結合確率")}
    {silane?<Fixed label="二次電子放出率" value="0" why="R1 は二次電子放出のない遮蔽ポートを仮定します（0 以外は検証で拒否）"/>:number("secondary_emission","二次電子放出率")}
    {silane||general?<Fixed label="シース" value="局所 Bohm 整合" why="シースは局所 Bohm 条件と壁面電位で接続します"/>:<>
    {options("sheath_model","シース",{composite:"衝突補正あり",collisionless:"無衝突",periodic_ions:"周期平均イオン運動"})}
   {p.sheath_model==="periodic_ions"&&number("sheath_cells","シース電荷分割","",1,32,1024)}</>}
   {!silane&&!general&&["swp","icp","ccp"].includes(p.mode)&&["swp_300mm","icp_300mm","ccp_300mm"].includes(g.template)&&<>
    {options("sheath_domain","シース端",{fixed:"指定位置",mean:"平均幅と一致",maximum:"最大幅と一致"})}
    {dim("sheath_height",p.sheath_domain==="fixed"?"端の位置":"端の初期位置")}
    {p.sheath_domain!=="fixed"&&<>{number("sheath_iterations","位置更新の上限","",1,2,40)}{number("sheath_tolerance","幅の相対許容値")}</>}
    <small>指定位置 0 mm ではシースを境界条件として扱います。自動更新時はウェハの上に電子欠乏層を設け、メッシュを作り直します。</small>
   </>}
    {!silane&&!general&&<>{number("ion_cx_cross_section","イオン断面積","m²")}{number("stochastic_factor","確率加熱係数")}</>}
   </Group>}
 </>
}
