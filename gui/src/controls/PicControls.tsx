import {Atom,Zap} from "lucide-react"
import {Group} from "../controlWidgets"
import type {Kit} from "./kit"

// 1D3V PIC/MCC parallel plate (pic): discharge and particle integration.
export function PicControls({k}:{k:Kit}){
 const {p,number,dim,options}=k
 return <>
    <Group name="Ar 平行平板" icon={<Zap/>}>
     <small>1次元・速度3成分。径方向は一様です。</small>
     {dim("gap","電極間距離")}{dim("wafer_radius","換算電極半径")}
     {number("pressure","Ar 圧力","Pa")}{number("gas_temperature","ガス温度","K")}
     {number("bias_frequency","周波数","MHz",1e6)}{number("bias_voltage","振幅","V")}
     {number("voltage","直流成分","V")}{number("secondary_emission","二次電子放出率")}
     {options("pic_blocking","ブロッキング容量",{"true":"あり","false":"なし"})}
     {p.pic_blocking&&number("blocking_capacitance","容量","nF",1e-9)}
    </Group>
    <Group name="粒子・時間積分" icon={<Atom/>}>
     {options("pic_splitting","衝突位置",{centered:"移動の中間",end:"移動の終端"})}
     {options("pic_cross_sections","衝突データ",{becker:"Becker 比較",project:"詳細セット"})}
     {p.pic_cross_sections==="becker"&&options("pic_ion_fit","Ar⁺ 散乱",{becker_figure:"Becker 図3",phelps_1994:"Phelps 1994"})}
     {number("pic_cells","電極間分割")}{number("pic_particles","初期粒子数 / 種")}{number("pic_limit","粒子数上限")}
     {number("pic_steps","1周期の刻み数")}{number("pic_ion_stride","イオン更新間隔")}
     {number("pic_cycles","総周期数")}{number("pic_average","末尾の平均周期")}
     {number("pic_phases","位相分割")}{number("random_seed","乱数シード")}
     {number("ne_initial","初期電子密度","m⁻³")}{number("te_initial","初期温度","eV")}
     <small>1周期の刻み数はイオン更新間隔・位相分割の倍数を指定します。</small>
    </Group>
 </>
}
