// Result summaries, assessment and display tables of solved fields.
import type {Data,Labels,Numbers} from "./common"
import type {Config,Mesh} from "./model"
export type Warning={code:string,message:string,category?:string}
// Canonical result assessment (Result.assessment). Five independent groups; the
// GUI shows each one as reported and never merges them into a single verdict.
export type VerificationState="passed"|"failed"|"unchecked"
export type BranchState="unique"|"multiple"|"unchecked"
export type Assessment={
 converged:boolean
 // passed is null when no balance check applies (e.g. electrostatics).
 balances:{passed:boolean|null,failed:string[],residuals:Record<string,number>}
 warnings:{numerical_invalid:string[],model_applicability:string[],advisory:string[]}
 verification:{mesh:VerificationState,timestep:VerificationState,branch:BranchState}
 // data_source: verified_literature | user_supplied | external_pinned | synthetic_demo | not_applicable | unknown
 provenance:{data_source:string,experimentally_validated:boolean,datasets:unknown[]|Record<string,unknown>}
}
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
