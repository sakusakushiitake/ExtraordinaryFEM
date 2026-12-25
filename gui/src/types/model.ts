// Project model, geometry, mesh and the option tables used by the controls.
import type {Labels,Numbers} from "./common"
export type Point=[number,number]
export type Region={name:string,material:number,points:Point[],operation:string}
export type Edge={kind:string,start:Point,end:Point}
export type Material={name:string,epsilon_r:number,loss_tangent:number,conductivity:number,mu_r:number,source:number}
// Portable physics pins and overrides (extraordinaryfem/physics_db.py PhysicsSelection).
// Omitted from a model when every list and map is empty.
export type PhysicsOverride=Record<string,any>&{op:"disable"|"scale"|"replace"|"add",scale?:number|null,source:string,rationale:string}
export type PhysicsSelection={datasets?:Record<string,string>,channel_overrides?:PhysicsOverride[],reaction_overrides?:PhysicsOverride[]}
export type Config={schema_version:1,name:string,parameters:Record<string,any>,geometry:Record<string,any>&{regions:Region[],boundaries:Edge[]},mesh:{generator:string,wafer_spacing:number,interface_spacing:number,size:number,wall_factor:number,max_nodes:number,refine:number[][],radial_bands?:number[][],axial_bands?:number[][]},materials:Material[],chemistry:string,mechanism:Record<string,any>,physics?:PhysicsSelection|null}
// Compact mesh shared by the binary result stream (mesh.bin) and the JSON mesh preview.
// xy holds interleaved (r, z) node coordinates; tri, material and boundary are flat.
export type Bounds={xmin:number,xmax:number,zmin:number,zmax:number}
export type Mesh={xy:Float32Array,tri:Uint32Array,material:Int32Array,boundary:Int32Array,bcols:number,nodes:number,elements:number,quality:Numbers,hash:string,bounds:Bounds}
export type JsonMesh={points:Point[],triangles:number[][],boundary:number[][],material:number[],quality:Numbers,hash:string}
export const templates:Labels={swp_300mm:"表面波 · SWP 300 mm",swp_nested:"二重同軸 · 300 mm",swp_50ohm:"二重同軸 · 50 Ω · 915 MHz",swp_he:"純 He SWP · 915 MHz",swp_he_n2:"He/N₂ SWP · 915 MHz",swp_ar_o2:"Ar/O₂ SWP · 915 MHz",swp_he_o2:"He/O₂ SWP · 915 MHz",swp_he_h2:"He/H₂ SWP · 915 MHz",swp_ar_h2:"Ar/H₂ SWP · 915 MHz",swp_sih4_ar:"Ar/SiH₄ SWP · 研究用 915 MHz",swp_915_ring:"915 MHz · 8 mm リング",swp_2ghz:"2 GHz · 3 スロット＋リング",nagatsu_1999:"Ar · Nagatsu 1999 条件",yasaka_2013:"二重同軸 · Yasaka 2013",icp_300mm:"誘導結合 · ICP 300 mm",icp_ar_o2:"Ar/O₂ ICP · 電気陰性プラズマ",icp_sih4_ar:"SiH₄/Ar ICP · PECVD 成膜",kang_2011_ar:"純 Ar ICP · Kang 2011 · 大域 Newton",kang_2011:"Ar・N₂ ICP · Kang 2011",shin_2022:"N₂ ICP · Shin 2022",ccp_300mm:"容量結合 · CCP 300 mm",dc_glow:"DC グロー放電",magnetic:"磁場・渦電流",parallel_plate:"平行平板",coax:"短絡同軸線路",circular:"円形導波管 · TM₀₁",cavity:"円筒共振器",rf_argon_1torr:"Ar · 周期分解流体 · 1 Torr",rf_becker_20pa:"Ar · 流体比較 · 20 Pa",rf_becker_40pa:"Ar · 流体比較 · 40 Pa",rf_becker_80pa:"Ar · 流体比較 · 80 Pa",pic_ar_20pa:"平行平板 · Ar 20 Pa",pic_ar_40pa:"平行平板 · Ar 40 Pa",pic_ar_80pa:"平行平板 · Ar 80 Pa"}
export const modes:Labels={rf_fluid:"1D · RF 流体",pic:"1D3V · PIC/MCC",surface_mode:"表面波・固有密度",cavity_tm:"共振器・TM 固有値",cavity_te:"共振器・TE 固有値",swp:"マイクロ波プラズマ",microwave:"マイクロ波電磁場",edge:"辺要素・電磁場",icp:"誘導結合プラズマ",ccp:"容量結合プラズマ",dc_glow:"DC グロー放電",electrostatic:"静電場",conduction:"DC 導電",magnetic:"静磁場・渦電流"}
// C4b-2 / C4b-2.1 R1 controls (extraordinaryfem/config.py Controls). Shared by the
// physics controls and the PECVD panel so both name every option identically.
export const R1_OPTIONS:Record<string,Labels>={
 inlet_bc:{total_species_flux:"全化学種流束（公称供給）",fixed_mole_fraction:"固定モル分率（比較用）"},
 deposition_wall:{wafer_and_chamber:"ウェハ＋チャンバー壁",wafer_only:"ウェハのみ"},
 outlet_backflow_policy:{reject:"逆流を拒否",inert_reservoir:"不活性リザーバ（比較用）"},
 neutral_transport:{chapman_enskog:"Chapman–Enskog（化学種別）",maxwell_stefan:"Maxwell–Stefan（化学種別・自己無撞着）"},
 // C4c-2 uncertainty / research controls (config.py Controls).
 silyl_non_growth_branch:{coverage_split:"被覆率で分配（標準）",all_abstraction:"すべて H 引き抜き",all_recombination:"すべて対再結合"},
 abstraction_rate:{arthur_miles:"Arthur–Miles（測定）",de_bleecker:"De Bleecker（モデル）"}}
export const boundaryNames:Labels={wafer:"ウェハ / 駆動電極",ground:"接地壁",inlet:"ガス入口",exhaust:"排気口",insulator:"絶縁境界",terminal:"端子",floating:"浮遊電極",inner:"内側ポート",outer:"外側ポート"}
export function bounds(mesh:Mesh){return mesh.bounds}
function extent(xy:ArrayLike<number>):Bounds{
 let xmin=0,xmax=0,zmin=0,zmax=0
 for(let i=0;i<xy.length;i+=2){const x=xy[i],y=xy[i+1];if(x<xmin)xmin=x;if(x>xmax)xmax=x;if(y<zmin)zmin=y;if(y>zmax)zmax=y}
 return {xmin,xmax,zmin,zmax}
}
export function meshFromJson(m:JsonMesh):Mesh{
 const xy=new Float32Array(m.points.length*2),tri=new Uint32Array(m.triangles.length*3)
 m.points.forEach(([r,z],i)=>{xy[2*i]=r;xy[2*i+1]=z})
 m.triangles.forEach(([a,b,c],i)=>{tri[3*i]=a;tri[3*i+1]=b;tri[3*i+2]=c})
 const bcols=m.boundary[0]?.length||3,boundary=new Int32Array(m.boundary.length*bcols)
 m.boundary.forEach((row,i)=>row.forEach((v,k)=>boundary[i*bcols+k]=v))
 return {xy,tri,material:Int32Array.from(m.material),boundary,bcols,nodes:m.points.length,elements:m.triangles.length,quality:m.quality,hash:m.hash,bounds:extent(xy)}
}
// EFEMMSH1 layout, see extraordinaryfem/api.py: 32 byte header, then f32 points,
// i32 triangles, i32 material, i32 boundary. All sections are 4-byte aligned.
// Same limits as the server (api.py MAX_MESH_*). Every size is checked before a
// TypedArray view is created, so a corrupt header cannot allocate or overrun.
export const MESH_LIMITS={nodes:4_000_000,elements:8_000_000,boundary:2_000_000}
export function meshFromBinary(buffer:ArrayBuffer,quality:Numbers,hash:string):Mesh{
 if(!(buffer instanceof ArrayBuffer)||buffer.byteLength<32)throw new Error("メッシュデータが短すぎます")
 const head=new DataView(buffer,0,32)
 const magic=String.fromCharCode(...new Uint8Array(buffer,0,8))
 if(magic!=="EFEMMSH1")throw new Error("メッシュ形式が不正です")
 if(head.getUint32(8,true)!==1||head.getUint32(28,true)!==0)throw new Error("メッシュ形式の版が不正です")
 const n=head.getUint32(12,true),m=head.getUint32(16,true),b=head.getUint32(20,true),bcols=head.getUint32(24,true)
 if(bcols!==3)throw new Error("メッシュ境界の列数が不正です")
 if(n>MESH_LIMITS.nodes||m>MESH_LIMITS.elements||b>MESH_LIMITS.boundary)throw new Error("メッシュが大きすぎます")
 // All terms are below 2^31 after the bounds above: no overflow in the sum.
 const expected=32+8*n+12*m+4*m+12*b
 if(expected!==buffer.byteLength)throw new Error("メッシュのデータ長が一致しません")
 let at=32
 const xy=new Float32Array(buffer,at,2*n);at+=8*n
 const triSigned=new Int32Array(buffer,at,3*m)
 const tri=new Uint32Array(buffer,at,3*m);at+=12*m
 const material=new Int32Array(buffer,at,m);at+=4*m
 const boundary=new Int32Array(buffer,at,3*b)
 for(let i=0;i<xy.length;i++)if(!Number.isFinite(xy[i]))throw new Error("メッシュ座標に有限でない値があります")
 for(let i=0;i<triSigned.length;i++){const v=triSigned[i];if(v<0||v>=n)throw new Error("要素の節点番号が範囲外です")}
 for(let i=0;i<m;i++)if(material[i]<0)throw new Error("材料番号が不正です")
 for(let i=0;i<b;i++){const p=boundary[3*i],q=boundary[3*i+1];if(p<0||p>=n||q<0||q>=n)throw new Error("境界の節点番号が範囲外です")}
 return {xy,tri,material,boundary,bcols,nodes:n,elements:m,quality,hash,bounds:extent(xy)}
}
export const emptyMesh:Mesh={xy:new Float32Array(0),tri:new Uint32Array(0),material:new Int32Array(0),boundary:new Int32Array(0),bcols:3,nodes:0,elements:0,quality:{},hash:"",bounds:{xmin:0,xmax:0,zmin:0,zmax:0}}
