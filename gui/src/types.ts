export type Point=[number,number]
export type Region={name:string,material:number,points:Point[],operation:string}
export type Edge={kind:string,start:Point,end:Point}
export type Material={name:string,epsilon_r:number,loss_tangent:number,conductivity:number,mu_r:number,source:number}
// Portable physics pins and overrides (extraordinaryfem/physics_db.py PhysicsSelection).
// Omitted from a model when every list and map is empty.
export type PhysicsOverride=Record<string,any>&{op:"disable"|"scale"|"replace"|"add",scale?:number|null,source:string,rationale:string}
export type PhysicsSelection={datasets?:Record<string,string>,channel_overrides?:PhysicsOverride[],reaction_overrides?:PhysicsOverride[]}
export type Config={schema_version:1,name:string,parameters:Record<string,any>,geometry:Record<string,any>&{regions:Region[],boundaries:Edge[]},mesh:{generator:string,wafer_spacing:number,interface_spacing:number,size:number,wall_factor:number,max_nodes:number,refine:number[][],radial_bands?:number[][],axial_bands?:number[][]},materials:Material[],chemistry:string,mechanism:Record<string,any>,physics?:PhysicsSelection|null}
type Numbers=Record<string,number>
type Data=Record<string,number[]>
type Labels=Record<string,string>
// Compact mesh shared by the binary result stream (mesh.bin) and the JSON mesh preview.
// xy holds interleaved (r, z) node coordinates; tri, material and boundary are flat.
export type Bounds={xmin:number,xmax:number,zmin:number,zmax:number}
export type Mesh={xy:Float32Array,tri:Uint32Array,material:Int32Array,boundary:Int32Array,bcols:number,nodes:number,elements:number,quality:Numbers,hash:string,bounds:Bounds}
export type JsonMesh={points:Point[],triangles:number[][],boundary:number[][],material:number[],quality:Numbers,hash:string}
export type Warning={code:string,message:string,category?:string}
export type Assessment={numerical_certified?:boolean|null,boundary_valid?:boolean|null,research_only?:boolean|null,operating_point_valid?:boolean|null,blocking_reasons?:string[],model_limitations?:string[],stationary_residual_passed?:boolean|null,element_balance_passed?:boolean|null,strict_utilization_passed?:boolean|null,utilization_bound_resolved?:boolean|null,numerical_converged:boolean,conservation_passed:boolean|null,failed_balances:string[],mesh_verified:boolean,within_model_applicability:boolean,branch_checked:boolean,multiple_solutions?:boolean,experimentally_validated:boolean,design_eligible:boolean,recommendation_eligible?:boolean,excluded_warnings:string[],applicability_warnings:string[],advisory_warnings:string[]}
export type ExecutionProfile={charge_solver:string|null,factor_precision:number|null,charge_double_fallbacks:number,schur_fallbacks:number,ordering:string,ordering_used:Labels,parallel_front:boolean,front_workers:Numbers,fmg_requested:boolean,fmg:boolean,avx2:boolean,transport_relaxed_iters:number}
export type Metadata=Record<string,any>&{execution_profile?:ExecutionProfile,backend?:string}
type Ledger=Record<string,{input_W:Numbers,output_W:Numbers,incoming_W:number,outgoing_W:number,residual_W:number,relative_error:number}>
// Field descriptor from the API (api.py field_metadata). Older summaries lack it;
// every helper below falls back to the built-in tables then.
// location "surface_quadrature": boundary Gauss points of a PECVD result (GET results/{id}/surface).
// Their domain is "boundary": the points cover the wafer, chamber wall, window, inlet and exhaust patches.
export type FieldMeta={label:string,quantity:string,species:string|null,phase:string,location:"node"|"cell"|"boundary_node"|"wafer"|"surface_quadrature",domain:"plasma_gas"|"all"|"wafer"|"boundary",unit:string,nonnegative:boolean,preferred_scale:"log"|"linear",is_boundary:boolean,locations?:string[]}
// GET /v1/results/{id}?summary=true · small and available before any array is fetched.
type ElectronEnergy={threshold:number,limit_W:number,absolute_W:number,outside_floor_W:number,
 floor_fraction:number,floor_limit_ratio:number,floor_alone_exceeds:boolean,outside_alone_exceeds:boolean,local_passed:boolean,floor_eV:number}
export type Summary={electron_energy?:ElectronEnergy,field_metadata?:Record<string,FieldMeta>,assessment?:Assessment,power_ledger?:Ledger,power_balance?:Numbers,name:string,mode:string,convergence:{converged:boolean,iterations:number,extinct:boolean,residual:number},mesh:Numbers,stats:Numbers,warnings:Warning[],metadata:Metadata,wafer:Record<string,Numbers>,wafer_full?:Record<string,Numbers>,ring?:Record<string,Numbers>,fields:{nodes:Labels,cells:Labels,surface?:Labels}}
// nodes / cells hold only the arrays fetched so far (see fields for what exists).
export type FieldData=Record<string,Float32Array|number[]>
export type Result=Omit<Summary,"mesh">&{id:string,case?:number,mesh:Mesh,project:Config,series:Data,nodes:FieldData,cells:FieldData}
export type Job={id:string,state:string,kind:string,elapsed:number,created:number,checkpoint:boolean,peak_rss_bytes:number,error?:{message:string},progress?:{case:number,cases:number,iteration:number,metrics:Numbers}}
export type StudyCase={rotation_passed?:boolean,ar_n2_kinetics?:Metadata["ar_n2_kinetics"],scenario?:string,design?:number,wafer_full?:Record<string,Numbers>,excluded?:string[],path?:number,seed_nodes?:number,start?:{ne_initial?:number,seed_mesh?:number,reverse?:boolean},solution?:number,solutions?:number,continued_from?:number,cold_retry?:string,convergence?:Result['convergence'],index:number,parameters:Numbers,stats?:Numbers,error?:string,wafer?:Record<string,Numbers>,eligible:boolean,feasible?:boolean,value?:number}
export type Design={design:number,parameters:Numbers,indices:number[],objectives?:Numbers,limiting_case?:Numbers,score?:number,eligible:boolean,feasible:boolean,branch_checked?:boolean,multiple_solutions?:boolean,diagnostics?:string[],recommendation_eligible?:boolean}
export type Study={designs?:Design[],goals?:{metric:string,direction:string}[],pareto?:number[],best_design?:number|null,feasible_design_count?:number,solves?:number,multiple_solutions?:boolean,secants?:{axis:string,path:number,start:number,end:number,first:number,last:number,derivative:Numbers,elasticity:Numbers}[],cases:StudyCase[],best_index:number|null,eligible_count:number}
export const templates:Labels={swp_300mm:"表面波 · SWP 300 mm",swp_nested:"二重同軸 · 300 mm",swp_50ohm:"二重同軸 · 50 Ω · 915 MHz",swp_he:"純 He SWP · 915 MHz",swp_he_n2:"He/N₂ SWP · 915 MHz",swp_ar_o2:"Ar/O₂ SWP · 915 MHz",swp_he_o2:"He/O₂ SWP · 915 MHz",swp_he_h2:"He/H₂ SWP · 915 MHz",swp_ar_h2:"Ar/H₂ SWP · 915 MHz",swp_sih4_ar:"Ar/SiH₄ SWP · 研究用 915 MHz",swp_915_ring:"915 MHz · 8 mm リング",swp_2ghz:"2 GHz · 3 スロット＋リング",nagatsu_1999:"Ar · Nagatsu 1999 条件",yasaka_2013:"二重同軸 · Yasaka 2013",icp_300mm:"誘導結合 · ICP 300 mm",icp_ar_o2:"Ar/O₂ ICP · 電気陰性プラズマ",icp_sih4_ar:"SiH₄/Ar ICP · PECVD 成膜",kang_2011_ar:"純 Ar ICP · Kang 2011 · 大域 Newton",kang_2011:"Ar・N₂ ICP · Kang 2011",shin_2022:"N₂ ICP · Shin 2022",ccp_300mm:"容量結合 · CCP 300 mm",dc_glow:"DC グロー放電",magnetic:"磁場・渦電流",parallel_plate:"平行平板",coax:"短絡同軸線路",circular:"円形導波管 · TM₀₁",cavity:"円筒共振器",rf_argon_1torr:"Ar · 周期分解流体 · 1 Torr",rf_becker_20pa:"Ar · 流体比較 · 20 Pa",rf_becker_40pa:"Ar · 流体比較 · 40 Pa",rf_becker_80pa:"Ar · 流体比較 · 80 Pa",pic_ar_20pa:"平行平板 · Ar 20 Pa",pic_ar_40pa:"平行平板 · Ar 40 Pa",pic_ar_80pa:"平行平板 · Ar 80 Pa"}
export const modes:Labels={rf_fluid:"1D · RF 流体",pic:"1D3V · PIC/MCC",surface_mode:"表面波・固有密度",cavity_tm:"共振器・TM 固有値",cavity_te:"共振器・TE 固有値",swp:"マイクロ波プラズマ",microwave:"マイクロ波電磁場",edge:"辺要素・電磁場",icp:"誘導結合プラズマ",ccp:"容量結合プラズマ",dc_glow:"DC グロー放電",electrostatic:"静電場",conduction:"DC 導電",magnetic:"静磁場・渦電流"}
export const fields:Labels={
 ArN_plus:"ArN⁺ 密度",ArN2_plus:"ArN₂⁺ 密度",Ar2_plus:"Ar₂⁺ 密度",ArN_plus_ur:"ArN⁺ 速度 r",
 ArN_plus_uz:"ArN⁺ 速度 z",ArN2_plus_ur:"ArN₂⁺ 速度 r",ArN2_plus_uz:"ArN₂⁺ 速度 z",
 Ar2_plus_ur:"Ar₂⁺ 速度 r",Ar2_plus_uz:"Ar₂⁺ 速度 z",
 q_tm_carrier:"基本波の吸収電力密度",wave_density_dc:"電子密度の直流変調",wave_density_h1:"電子密度の基本波変調",
 wave_density_h2:"電子密度の第 2 高調波変調",wave_density_h3:"電子密度の第 3 高調波変調",
 density_potential_rms:"温度 × 密度変調率",q_phase_mixing:"位相混合による加熱",chi_rms:"電子圧力電位 (RMS)",J_mw_rms:"マイクロ波電流密度",q_em_work:"電磁場の局所仕事",pressure_flux_r:"圧力エネルギー流 r",pressure_flux_z:"圧力エネルギー流 z",wave_modulation:"電子密度の変調率",longitudinal_step:"縦波の要素内位相差",
 ne:"電子密度",Te:"電子温度",potential:"電位",q_mw:"吸収電力密度",Poynting:"電力流の大きさ",Poynting_r:"半径方向の電力流",Poynting_z:"軸方向の電力流",reactive_r:"半径方向の無効電力流",reactive_z:"軸方向の無効電力流",phase_k_r:"局所波数 r",phase_k_z:"局所波数 z",E_rms:"電場強度 (RMS)",H_rms:"磁場強度 (RMS)",
 mc_ne:"軌道平均 電子密度",mc_Te:"軌道平均 電子温度",mc_q_mw:"電子軌道の電磁仕事",mc_q_bias:"軌道 RF 加熱",mc_q_dc:"軌道 静電仕事",mc_dwell:"電子滞在時間",
 bias_potential_re:"RF 電位・実部",bias_potential_im:"RF 電位・虚部",q_bias_bulk:"RF バルク吸収",
 Tv:"N₂ 振動温度",vibration_energy:"N₂ 振動エネルギー",N2_vibrational:"振動励起 N₂ 密度",q_vt:"振動から並進への移行",q_ev:"振動への電子正味電力",k_Ar_charge:"Ar⁺ 電荷移行係数",eedf_extrapolation:"EEDF の外挿割合",
 Ar_plus_ur:"Ar⁺ 速度 r",Ar_plus_uz:"Ar⁺ 速度 z",N2_plus_ur:"N₂⁺ 速度 r",N2_plus_uz:"N₂⁺ 速度 z",N_plus_ur:"N⁺ 速度 r",N_plus_uz:"N⁺ 速度 z",
  N4_plus:"N₄⁺ 密度",N3_plus:"N₃⁺ 密度",N4_plus_ur:"N₄⁺ 速度 r",N4_plus_uz:"N₄⁺ 速度 z",N3_plus_ur:"N₃⁺ 速度 r",N3_plus_uz:"N₃⁺ 速度 z",
 alpha:"電気陰性度 α = n₋/nₑ",alpha_s:"壁面電気陰性度 αₛ（境界節点のみ）",sheath_drop:"シース電圧降下（境界節点のみ）",window_drop:"誘電体窓シース電圧降下（境界節点のみ）",ground_drop:"接地壁シース電圧降下（境界節点のみ）",ion_z2_density:"イオン ΣZ²n",O2_equivalent:"酸素の供給換算比",
 O2:"O₂ 密度",O:"O 原子密度",O2_plus:"O₂⁺ 密度",O_plus:"O⁺ 密度",O_minus:"O⁻ 負イオン密度",O2_a:"O₂(a¹Δg) 密度",O_D:"O(¹D) 密度",
 N2_equivalent:"窒素の供給換算比",ground_N2_fraction:"基底状態の N₂ 比率",element_divergence:"窒素元素の収支残差",N:"N 原子密度",Ar:"Ar 密度",N2:"N₂ 密度",Ar_plus:"Ar⁺ 密度",N2_plus:"N₂⁺ 密度",N_plus:"N⁺ 密度",
 H2_v1:"H₂(v=1) 密度",H2_v2:"H₂(v=2) 密度",H_minus:"H⁻ 密度",H2_equivalent:"水素の供給換算比",
 He:"He 密度",He_plus:"He⁺ 密度",He2_plus:"He₂⁺ 密度",He_meta:"He 準安定三重項密度",Ar_meta:"Ar 準安定密度",N2_A:"N₂(A) 密度",N2_B:"N₂(B) 密度",N2_C:"N₂(C) 密度",q_radiation:"放射電力密度",Tg:"ガス温度",velocity_r:"ガス流速 r",velocity_z:"ガス流速 z",
 pressure_delta:"圧力変動",mfp:"平均自由行程",lambda_D:"デバイ長",energy_relaxation:"エネルギー緩和長",dissociation:"窒素解離率",
 surface_charge:"表面電荷密度",ions:"陽イオン密度",reduced_field:"換算電界",q_electron:"電子への電力密度",q_ion:"イオンへの電力密度",ionization:"体積電離率",
 mode_Hphi:"固有モード Hφ",mode_Ephi:"固有モード Eφ",q_pressure:"電子・電位勾配の仕事",nu_ac:"高周波実効衝突周波数",ac_inertia:"実効慣性係数",
 space_charge:"空間電荷密度",electron_divergence:"電子束の発散",ion_divergence:"イオン束の発散",nu_m:"衝突周波数",ionization_fraction:"電離度",nu_ei:"電子・イオン衝突周波数",eedf_field_td:"EEDF 等価換算電界",q_rf:"RF 加熱密度",q_gas:"ガス加熱密度",q_loss:"電子エネルギー損失",
 E:"電場強度",B:"磁束密度",joule:"ジュール発熱",reaction:"節点反力",eps_r_re:"比誘電率・実部",eps_r_im:"比誘電率・虚部",
 // SiH₄/Ar PECVD (CoupledDriver)
 SiH4:"SiH₄ 密度",SiH3:"SiH₃ ラジカル密度",SiH2:"SiH₂ ラジカル密度",SiH:"SiH ラジカル密度",Si2H6:"Si₂H₆（ジシラン）密度",H2:"H₂ 密度",H:"H 原子密度",
 SiH3_plus:"SiH₃⁺ イオン密度",SiH2_plus:"SiH₂⁺ イオン密度",H3_plus:"H₃⁺ イオン密度",H2_plus:"H₂⁺ イオン密度",SiH3_minus:"SiH₃⁻ 負イオン密度",
 Kn_gap:"クヌーセン数 Kn（ギャップ基準）",rho:"ガス質量密度",mixture_conductivity:"混合ガス熱伝導率",mixture_viscosity:"混合ガス粘性係数"}
export const species:Labels={ion_heat_flux:"イオン熱",N2_A_flux:"N₂(A)",N2_B_flux:"N₂(B)",N2_C_flux:"N₂(C)",ion_flux:"総イオン",Ar_plus_flux:"Ar⁺",N2_plus_flux:"N₂⁺",N_plus_flux:"N⁺",N4_plus_flux:"N₄⁺",N3_plus_flux:"N₃⁺",ArN_plus_flux:"ArN⁺",ArN2_plus_flux:"ArN₂⁺",Ar2_plus_flux:"Ar₂⁺",N_flux:"N 原子",Ar_meta_flux:"Ar 準安定種",N_recombined:"N 壁面再結合",ne_flux:"電子",O2_plus_flux:"O₂⁺",O_plus_flux:"O⁺",O_minus_flux:"O⁻",O_flux:"O 原子",
 SiH3_flux:"SiH₃",SiH2_flux:"SiH₂",H_flux:"H 原子",H2_plus_flux:"H₂⁺",SiH3_minus_flux:"SiH₃⁻",deposition_rate:"堆積速度",Si_atoms_m2_s:"Si 原子堆積束",theta_H_ads:"吸着 H 被覆率 θ_H",theta_vacant:"空きサイト被覆率 θᵥ",
 SiH_flux:"SiH ラジカル到達束",a_Si_H_rate:"a-Si:H 換算成膜速度",H_film_atoms_m2_s:"膜中 H 取り込み束"}
// Thickness-rate wafer series stored in m/s and shown in Å/min (60 s × 10¹⁰ Å/m).
export const RATE_SERIES=["deposition_rate","a_Si_H_rate"]
// C4b-2 / C4b-2.1 R1 controls (extraordinaryfem/config.py Controls). Shared by the
// physics controls and the PECVD panel so both name every option identically.
export const R1_OPTIONS:Record<string,Labels>={
 chemistry_profile:{reference:"参照（合成 R1 検証）",r1_physical:"R1 物理（文献係数・H₂⁺ QSSA/明示輸送）"},
 h2_plus_model:{qssa:"局所 QSSA（近似）",explicit:"明示荷電輸送（7 荷電種）"},
 inlet_bc:{total_species_flux:"全化学種流束（公称供給）",fixed_mole_fraction:"固定モル分率（比較用）"},
 deposition_wall:{wafer_and_chamber:"ウェハ＋チャンバー壁",wafer_only:"ウェハのみ"},
 outlet_backflow_policy:{reject:"逆流を拒否",inert_reservoir:"不活性リザーバ（比較用）"},
 neutral_transport:{common:"共通拡散係数",chapman_enskog:"Chapman–Enskog（化学種別）",maxwell_stefan:"Maxwell–Stefan（化学種別・自己無撞着）"},
 // C4c-2 uncertainty / research controls (config.py Controls).
 silyl_non_growth_branch:{coverage_split:"被覆率で分配（標準）",all_abstraction:"すべて H 引き抜き",all_recombination:"すべて対再結合"},
 collision_profile:{reference:"参照（共通弾性）",distinct:"化学種別（distinct）"},
 abstraction_rate:{arthur_miles:"Arthur–Miles（測定）",de_bleecker:"De Bleecker（モデル）"}}
// Server blocking_reasons (silane.decisions) and failed certification checks.
export const BLOCKING_NAMES:Labels={research_only:"研究・感度設定（通常運転対象外）",boundary_invalid:"境界条件の契約が不成立",
 witness_unavailable:"電子衝突モーメントの直接照合が未実施（未評価・不合格ではない）",rate_cache_accuracy:"電子衝突モーメントの直接照合が基準外",
 witness:"検証点の照合",witness_pairs:"検証点ペアの照合",witness_extrema:"検証点の極値配置",h2_balance:"H₂⁺ 明示輸送の収支",
 qssa:"H₂⁺ QSSA の収支",H2_wall:"H₂⁺ 壁面損失の照合",formation_audit:"生成エンタルピー監査",thermal_transfer:"電子損失の気体加熱移行",
 electron_heat:"気体加熱移行の照合",channel_ledger:"電子損失チャネルの収支",pinned_collision:"登録衝突データの照合",
 manifest:"衝突データの識別",solution_id:"保存解の内容ハッシュ",sheath_domain:"符号付き電位のシース領域",
 film_atoms:"膜中 H 原子数",film_volume:"a-Si:H 膜体積",film_mean:"a-Si:H 平均成膜速度",film_series:"a-Si:H 分布",film_mass:"膜中 H の元素収支",
 non_growth:"SiH₃ 非成長損失",non_growth_branch:"SiH₃ 非成長分岐",effective_sticking:"SiH₃ 実効付着",ports:"ポート流量",
 port_directions:"ポートの流れ方向",real_flow:"流れの指標",flow_mass_error:"流れの質量収支",
 feed_flux_mismatch:"入口の実 Si 流束が公称供給と不一致",outlet_backflow:"圧力出口で逆流",
 inlet_backflow:"入口で逆流",comparison_inlet:"固定モル分率入口（比較用の境界条件）",comparison_reservoir:"不活性リザーバ出口（比較用の境界条件）",
 utilization_bound_unresolved:"Si 利用率の上限を残差の範囲内で分解できない",stationary_residual:"定常残差が基準外",
 element_balance:"元素収支が基準外",strict_utilization:"Si 利用率が実 Si 流入を超過",feed:"入口 Si 流束の照合",
 raw_feed:"公称・実 Si 流入の照合",utilization:"Si 利用率と全 Si 収支",total_si_balance:"全 Si 収支",
 reverse_policy:"出口逆流の扱い（reject）",solver:"ソルバーの収束",power:"電力収支",complete:"検証データの欠落"}
export const boundaryNames:Labels={wafer:"ウェハ / 駆動電極",ground:"接地壁",inlet:"ガス入口",exhaust:"排気口",insulator:"絶縁境界",terminal:"端子",floating:"浮遊電極",inner:"内側ポート",outer:"外側ポート"}
export function fmt(x:number|undefined,digits=3){
 if(x==null||!Number.isFinite(x))return "—"
 if(x===0)return "0"
 if(Math.abs(x)<.001||Math.abs(x)>=1e5)return x.toExponential(digits-1).replace("e+","e")
 return Number(x.toPrecision(digits)).toLocaleString("en-US",{maximumFractionDigits:8})
}
export const pc=(x:number)=>x==null?"—":(x*100).toFixed(2)+"%"
// Utilization-type ratios: near 1 (|x − 1| < 1 %) or above 1 the value is shown
// with 8 decimals of percent, so 100.00000409 % is never rounded to 100.00 %.
export const precise=(x:number)=>Math.abs(x-1)<.01||x>1
export const ratioPc=(x:number|null|undefined)=>x==null||!Number.isFinite(x)?"—":(x*100).toFixed(precise(x)?8:2)+"%"
// Signed solver quantities (C4b-2.1 element/mass residuals): never drawn on a log scale.
export const isSigned=(res:HasMeta,key:string)=>key==="q_energy_defect"||key==="q_N2_rotation"||
 (fieldMeta(res,key)?.nonnegative===false&&/residual/.test(fieldMeta(res,key)?.quantity??""))
// Chemical species keys (O2_plus, SiH3_minus, Ar_meta, O_D, ...) → readable formula.
const SPECIES=/^(?:(?:He|Ne|Ar|Kr|Xe|Si|Cl|Ge|Br|H|C|N|O|F|B|P|S|I)\d*)+(?:_(?:plus|minus|2plus|meta|[A-Za-z]))?$/
const STATES:Labels={plus:"⁺",minus:"⁻","2plus":"²⁺",meta:"*",D:"(¹D)",a:"(a¹Δg)",b:"(b¹Σg⁺)"}
export function formula(key:string){
 if(key==="ne")return "e⁻"
 if(!SPECIES.test(key))return undefined
 const [base,state]=[key.split("_")[0],key.split("_").slice(1).join("_")]
 return base.replace(/\d/g,d=>"₀₁₂₃₄₅₆₇₈₉"[+d])+(state?STATES[state]??"("+state+")":"")
}
type HasMeta={field_metadata?:Record<string,FieldMeta>}|null|undefined
export const fieldMeta=(res:HasMeta,key:string):FieldMeta|undefined=>res?.field_metadata&&Object.hasOwn(res.field_metadata,key)?res.field_metadata[key]:undefined
// Built-in label first (curated), then the API label, then a species formula.
export const label=(key:string,res?:HasMeta)=>fields[key]??fieldMeta(res,key)?.label??(formula(key)&&key!=="ne"?formula(key)+" 密度":key)
// Boundary-only nodal fields (alpha_s, sheath_drop): zero in the interior, so a
// triangle colour map would show fake gradients. They are reported as numbers.
const BOUNDARY=["alpha_s","sheath_drop","window_drop","ground_drop"]
export const isBoundaryField=(res:HasMeta,key:string)=>{const m=fieldMeta(res,key);return m?m.is_boundary||m.location==="boundary_node"||m.location==="surface_quadrature":BOUNDARY.includes(key)}
// Internal continuation state of the PECVD driver (mass fractions Y6..Y14,
// diffusivities D6..D14): stored for restarts/internal use only, never offered as a display quantity.
export const isInternalField=(res:HasMeta,key:string)=>/^[YD]\d+$/.test(key)||fieldMeta(res,key)?.quantity==="mass_fraction"
// A quantity that may be drawn as a volume (triangle) colour map.
export const isVolumeField=(res:Result|null,key:string)=>hasField(res,key)&&!isBoundaryField(res,key)&&!isInternalField(res,key)
// Wafer series of a result: the uniformity summary plus every wafer series the
// API reports (non-flux surface series such as deposition_rate included).
// C4b-2.1 transport-graph and port series (link_flux_*, port_*, inlet_flow, exhaust_flow)
// are never wafer profiles, whatever their name ends with.
export const NOT_WAFER=/^(link_|port_|inlet_|exhaust_|ring_|history_)/
export function waferKeys(res:{wafer:Record<string,Numbers>,field_metadata?:Record<string,FieldMeta>,series?:Data}|null|undefined){
 if(!res)return []
 const meta=Object.entries(res.field_metadata||{}).filter(([,m])=>m.location==="wafer"||m.locations?.includes("wafer")).map(([k])=>k)
 return [...new Set([...Object.keys(res.wafer||{}),...meta])].filter(k=>!NOT_WAFER.test(k)&&(!res.series||Object.hasOwn(res.series,k)))
}
export const waferLabel=(key:string,res?:HasMeta)=>species[key]??fieldMeta(res,key)?.label??(key.endsWith("_flux")&&formula(key.slice(0,-5))?formula(key.slice(0,-5)):key)
export const waferUnit=(key:string,res?:HasMeta)=>fieldMeta(res,key)?.unit||(key==="ion_heat_flux"?"W/m²":key.endsWith("_flux")||key==="N_recombined"||key.endsWith("_atoms_m2_s")?"m⁻² s⁻¹":RATE_SERIES.includes(key)?"m/s":key.startsWith("theta_")?"1":"")
// Stage 0 five-stage decision of a PECVD (CoupledDriver) result, each stage on its own
// (silane.decisions). value: the server flag; good: the value that passes the stage.
// research_only=true is a research / sensitivity setting, never a normal operating point.
export type DecisionStage={key:string,label:string,value:boolean|null,good:boolean,pass:string,miss:string,hint:string}
export function decisionStages(a:Record<string,any>|undefined,meta:Record<string,any>|undefined):DecisionStage[]{
 if(!a&&!meta)return []
 const v=(k:string)=>{const x=a&&k in a?a[k]:meta?.[k];return typeof x==="boolean"?x:null}
 return [
  {key:"numerical_certified",label:"数値認証",value:v("numerical_certified"),good:true,pass:"認証",miss:"未認証",hint:"numerical_certified · 独立した全認証チェック・収束・定常残差・元素収支"},
  {key:"boundary_valid",label:"境界成立",value:v("boundary_valid"),good:true,pass:"成立",miss:"不成立",hint:"boundary_valid · 全化学種流束入口・逆流拒否出口・ポート照合"},
  {key:"research_only",label:"研究・感度設定",value:v("research_only"),good:false,pass:"通常設定",miss:"研究用（通常運転対象外）",hint:"research_only · 感度・研究用の設定（膜中 H、気体加熱移行、すべり、符号付き電位、非成長分岐など）を含むか"},
  {key:"within_model_applicability",label:"モデル適用性",value:v("within_model_applicability"),good:true,pass:"範囲内",miss:"要注意",hint:"within_model_applicability · モデルの適用範囲（model_limitations）"},
  {key:"recommendation_eligible",label:"設計推奨適格",value:v("recommendation_eligible"),good:true,pass:"適格",miss:"不適格",hint:"recommendation_eligible · 設計適格・適用範囲・格子検証・分岐確認・実験検証をすべて満たすか"}]
}
export const errText=(e:unknown)=>e instanceof Error?e.message:String(e)
export const finalStates=["completed","cancelled","failed","memory_limit","timeout","interrupted"]
export const stateNames:Labels={completed:"完了",queued:"待機中",running:"計算中",cancelled:"停止",failed:"失敗",timeout:"時間超過",memory_limit:"メモリ超過",interrupted:"中断"}
const token=new URLSearchParams(location.hash.slice(1)).get("token")||sessionStorage.getItem("efem-local")||""
if(token){sessionStorage.setItem("efem-local",token);history.replaceState({},document.title,location.pathname)}
export async function request(path:string,body?:unknown,method?:"DELETE"){
 const binary=body instanceof ArrayBuffer
 const response=await fetch("/v1/"+path,{method:method??(body===undefined?"GET":"POST"),headers:{Authorization:"Bearer "+token,"Content-Type":binary?"application/octet-stream":"application/json"},body:body===undefined?undefined:binary?body:JSON.stringify(body)})
 if(!response.ok){
  const d=await response.json().catch(()=>({detail:response.statusText}));const why=d.detail
  throw new Error(response.status===401?"ローカル認証が必要です。アプリの起動用リンクを使ってください。":Array.isArray(why)?why.map((x:any)=>x.loc.join(".")+" "+x.msg).join(" / "):String(why??"API error"))
 }
 return response
}
export async function api<T>(path:string,body?:unknown,method?:"DELETE"):Promise<T>{return (await request(path,body,method)).json()}
export function save(name:string,blob:Blob){
 const url=URL.createObjectURL(blob);const a=document.createElement("a")
 a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000)
}
export async function download(key:string,format:string,which?:number){
 const resp=await request("results/"+key+"/download?fmt="+format+(which==null?"":"&case="+which))
 save((which==null?"result":"case-"+which)+"."+format,await resp.blob())
}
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
export const hasNode=(res:{fields:Summary["fields"]}|null|undefined,key:string)=>!!res&&Object.hasOwn(res.fields.nodes,key)
export const hasCell=(res:{fields:Summary["fields"]}|null|undefined,key:string)=>!!res&&Object.hasOwn(res.fields.cells,key)
export const hasField=(res:{fields:Summary["fields"]}|null|undefined,key:string)=>hasNode(res,key)||hasCell(res,key)
// Cell values win only when no nodal field has the same name (q_mw is always the cell average).
export const fieldLocation=(res:{fields:Summary["fields"]}|null|undefined,key:string):"nodes"|"cells"|undefined=>
 hasCell(res,key)&&(!hasNode(res,key)||key==="q_mw")?"cells":hasNode(res,key)?"nodes":undefined
// Quantities offered in the cross-section colour map: boundary-only fields,
// surface quadrature data and internal mass fractions (Y6..Y14) are excluded.
export function volumeKeys(res:Result|null){
 if(!res)return []
 return [...new Set([...Object.keys(fields),...Object.keys(res.fields.nodes),...Object.keys(res.fields.cells)])].filter(k=>isVolumeField(res,k))
}
export const preferLog=(res:HasMeta,key:string)=>fieldMeta(res,key)?.preferred_scale==="log"
export const colors=[[17,26,73],[29,53,149],[33,96,204],[18,155,218],[25,197,195],[93,221,148],[198,234,84],[255,215,74],[255,123,50],[232,58,48]]
export function rgb(t:number){
 const a=Math.max(0,Math.min(1,t))*(colors.length-1),i=Math.min(colors.length-2,Math.floor(a))
 return colors[i].map((v,k)=>Math.round(v+(colors[i+1][k]-v)*(a-i)))
}
export function gasOnly(field:string,res:Result|null){
 const meta=fieldMeta(res,field)
 if(meta)return meta.domain==="plasma_gas"
 return legacyGas(field,res)||(hasNode(res,field)&&res?.fields.nodes[field]==="m⁻³"&&!!formula(field))||["alpha","alpha_s","ion_z2_density","O2_equivalent","sheath_drop"].includes(field)
}
function legacyGas(field:string,res:Result|null){return (field==='potential'&&hasNode(res,'ne'))||field.endsWith('_ur')||field.endsWith('_uz')||field.startsWith('rate_')|| field.startsWith("mc_")||field.startsWith("kin_")||field.startsWith("bias_")||["Tv","vibration_energy","N2_vibrational","q_vt","q_ev","k_Ar_charge","eedf_extrapolation","nu_ac","ac_inertia","space_charge","electron_divergence","ion_divergence","q_pressure","ne","Te","Tg","q_mw","N","N2","Ar","N_plus","Ar_plus","N2_plus","N4_plus","N3_plus","ArN_plus","ArN2_plus","Ar2_plus","Ar_meta","N2_A","N2_B","N2_C","q_bias_bulk","q_radiation","N2_equivalent","ground_N2_fraction","element_divergence","ionization_fraction","nu_ei","eedf_field_td","nu_m","mfp","lambda_D","q_rf","q_loss","q_gas","dissociation","energy_relaxation","pressure_delta","velocity_r","velocity_z"].includes(field)}
// Normalized colour coordinate in [0, 1]. A constant field, or a span that has
// no width at this precision (|min| ~ 1e17 in float32), maps to 0.5, never NaN.
export function normalize(v:number,min:number,max:number,log:boolean,constant=false){
 if(constant)return .5
 const a=log?Math.log(min):min,b=log?Math.log(max):max,span=b-a
 if(!(span>0)||!Number.isFinite(span))return .5
 const t=((log?Math.log(Math.max(min,v)):v)-a)/span
 return Number.isFinite(t)?t:.5
}
export function range(res:Result|null,key:string,log:boolean){
 const location=fieldLocation(res,key),cell=location==="cells"
 const values=res&&location?res[location][key]:undefined
 let min=Infinity,max=-Infinity,minPositive=Infinity
 const gas=gasOnly(key,res)
 let mask:Uint8Array|undefined
 const mesh=res?.mesh
 if(values&&mesh&&gas&&!cell){
  mask=new Uint8Array(values.length)
  for(let i=0;i<mesh.elements;i++){
   if(!mesh.material[i]){mask[mesh.tri[3*i]]=1;mask[mesh.tri[3*i+1]]=1;mask[mesh.tri[3*i+2]]=1}
  }
 }
 if(values&&mesh)for(let i=0;i<values.length;i++){
  if(gas&&(cell?mesh.material[i]!==0:!mask?.[i]))continue
  const v=values[i]
  if(!Number.isFinite(v))continue
  if(v<min)min=v
  if(v>max)max=v
  if(v>0&&v<minPositive)minPositive=v
 }
 if(log&&min>=0&&minPositive<max)min=minPositive
 if(!Number.isFinite(min))min=0
 if(!Number.isFinite(max))max=1
 // Constant field: "max = min + 1" is lost to rounding for |min| >~ 1e16. Keep the
 // constant flag (colour 0.5) and a scale-relative display span that is nonzero
 // in float32 as well (relative 1e-6 is ~8 float32 ulps).
 const constant=!(max>min)
 if(constant)max=min+Math.max(Math.abs(min)*1e-6,1e-30)
 const useLog=log&&min>0&&!constant
 if(useLog)min=Math.max(min,max*1e-6)
 return {cell,gas,values,available:!!location,min,max,log:useLog,constant,unit:location&&res?res.fields[location][key]||fieldMeta(res,key)?.unit||"":"",scale:(v:number)=>normalize(v,min,max,useLog,constant)}
}
