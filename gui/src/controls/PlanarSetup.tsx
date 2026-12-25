import type {Kit} from "./kit"

// Grid of the 1D parallel-plate models on the geometry, mesh, material and chemistry panels.
export function PlanarSetup({k}:{k:Kit}){
 const {number,dim,pic,fluid,rebuild,busy,panel}=k
 return <>
   {fluid&&["mesh","geometry","material","chemistry"].includes(panel)&&<div className="sectionPad"><h3>平行平板・Ar 流体</h3><p className="note">二次電子放出、放電条件と輸送モデルは物理条件で変更できます。径方向は一様と仮定します。</p>{dim("gap","電極間距離")}{number("rf_cells","電極間分割")}{number("rf_stretch","壁際の集中度","",1,0,.98)}<button className="primary full" onClick={rebuild} disabled={busy}>分割を反映</button></div>}
   {pic&&["mesh","geometry","material","chemistry"].includes(panel)&&<div className="sectionPad">
    <h3>平行平板・PIC/MCC</h3>
    <p className="note">この解析では電極間を等間隔に分割し、平行平板内で Ar 放電を計算します。形状と衝突モデルは物理条件で指定します。</p>
    {dim("gap","電極間距離")}{number("pic_cells","電極間分割")}
    <button className="primary full" onClick={rebuild} disabled={busy}>分割を反映</button>
   </div>}
 </>
}
