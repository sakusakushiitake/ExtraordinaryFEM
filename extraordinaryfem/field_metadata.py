"""SI units and presentation metadata for native result fields."""
import re

UNITS = {
    "Poynting_r":"W/m²","Poynting_z":"W/m²","Poynting":"W/m²","reactive_r":"var/m²","reactive_z":"var/m²",
    "phase_k_r":"rad/m","phase_k_z":"rad/m","Ephi":"V/m","Hphi":"A/m",
    "bias_Er":"V/m","bias_Ez":"V/m","bias_potential":"V","q_bias_bulk":"W/m³",
    "surface_charge":"C/m²","ions":"m⁻³","reduced_field":"Td","q_electron":"W/m³","q_ion":"W/m³","ionization":"m⁻³ s⁻¹",
    "mode_Hphi":"1","mode_Ephi":"1","q_pressure":"W/m³","nu_ac":"s⁻¹","ac_inertia":"1","space_charge":"C/m³","electron_divergence":"m⁻³ s⁻¹","ion_divergence":"m⁻³ s⁻¹",
    "ne":"m⁻³","Te":"eV","Tg":"K","N":"m⁻³","Ar":"m⁻³","N2":"m⁻³",
    "N2_equivalent":"1","ground_N2_fraction":"1","element_divergence":"m⁻³ s⁻¹","Ar_plus":"m⁻³","N2_plus":"m⁻³","N_plus":"m⁻³","N4_plus":"m⁻³","N3_plus":"m⁻³","N2_A":"m⁻³","Ar_meta":"m⁻³",
    "velocity_r":"m/s","velocity_z":"m/s","pressure_delta":"Pa","nu_m":"s⁻¹","ionization_fraction":"1","nu_ei":"s⁻¹","eedf_field_td":"Td","mfp":"m","energy_relaxation":"m","lambda_D":"m",
    "density_potential_rms":"V","q_phase_mixing":"W/m³","chi_rms":"V","chi_inner_re":"V","chi_inner_im":"V","chi_outer_re":"V","chi_outer_im":"V",
    "pressure_flux_r":"W/m²","pressure_flux_z":"W/m²","J_mw_rms":"A/m²","q_em_work":"W/m³","drude_Te":"eV",
    "potential":"V","q_mw":"W/m³","q_rf":"W/m³","q_loss":"W/m³","q_gas":"W/m³",
    "q_energy_defect":"W/m³","q_N2_rotation":"W/m³",
    "E_rms":"V/m","H_rms":"A/m","B":"T","Br":"T","Bz":"T","E":"V/m","Er":"V/m","Ez":"V/m",
    "joule":"W/m³","Aphi":"T m","current":"A","phase_deg":"°","wafer_drop":"V","ground_drop":"V",
    "wafer_voltage":"V","capacitor_voltage":"V","wafer_charge":"C","electron_current":"A",
    "displacement_current":"A","sheath_width":"m","generator_voltage":"V","r":"m","area":"m²","N_recombined":"m⁻² s⁻¹","dissociation":"1",
    "ion_flux":"m⁻² s⁻¹","N_flux":"m⁻² s⁻¹","Ar_meta_flux":"m⁻² s⁻¹"
}
UNITS.update({k:"m⁻³" for k in ("SiH4","SiH3","SiH2","SiH","Si2H6","H","H2","SiH3_plus","SiH2_plus","SiH3_minus","H3_plus")})
UNITS.update(ion_energy_eV="eV",stefan_velocity="m/s",drop="V",mass_flux="kg m⁻² s⁻¹")
UNITS.update(deposition_rate="m/s",Si_atoms_m2_s="m⁻² s⁻¹")
UNITS.update(Tv="K",vibration_energy="eV",N2_vibrational="m⁻³",q_vt="W/m³",q_ev="W/m³",
             Tv_high="K",vibration_energy_hi="eV",ev_hi="eV",ev_lo="eV",q_vv="W/m³",p14_24="1",
             q_ev_hi="W/m³",q_vibration_diss="W/m³",vibration_diss_rate="m⁻³ s⁻¹",
             k_Ar_charge="m³/s",eedf_extrapolation="1")
UNITS.update({name:"m⁻³" for name in ("O2_plus","O_plus","O_minus","O2","O","O_D","O2_a","He","He_plus","He_meta")})
UNITS["He2_plus"]="m⁻³"
UNITS.update({name:"m⁻³" for name in ("H","H2","H_plus","H_minus","H3_plus","H2_v1","H2_v2","ArH_plus","HeH_plus")})
UNITS["H2_equivalent"]="1"
UNITS.update(window_drop="V",ground_drop="V",alpha="1",alpha_s="1",ion_z2_density="m⁻³",O2_equivalent="1",sheath_drop="V")
UNITS.update(drude_physical_Te="eV",drude_effective_Te="eV",wave_power_W="W")
UNITS.update(q_tm_carrier="W/m³",wave_density_dc="1",wave_density_h1="1",wave_density_h2="1",wave_density_h3="1")
UNITS.update(nonlinear_density_peak="1",nonlinear_drag_W="W",nonlinear_outgoing_W="W",
             nonlinear_field_work_W="W",wave_potential_dc="V")
UNITS.update(ArN_plus="m⁻³",ArN2_plus="m⁻³",Ar2_plus="m⁻³")

def units(name):
    if name.startswith("reactor_"):
        return "s" if name=="reactor_time_s" else "m⁻³"
    if name.startswith("pulse_"):
        key=name[6:]
        if key.endswith("_flux_mean") or key.endswith("_flux"):return "m⁻² s⁻¹"
        if key in ("reference_ne","ne"):return "m⁻³"
        if key in ("time_s","dt_s"):return "s"
        if key.endswith("_s"):return "s⁻¹"
        if key.endswith("_W") or key in ("incident","absorbed","reflected","bias_power"):return "W"
        if key=="electron_energy_J":return "J"
        if key=="Te_mean":return "eV"
        if key in ("cycle","electron_count") or key.endswith("_error"):return "1"
        return units(key)
    if name=="a_Si_H_rate":return "m/s"
    if name=="H_film_atoms_m2_s":return "m⁻² s⁻¹"
    if name.startswith("element_residual_"):return "atoms/s"
    if name.startswith("Kn_") or name in ("Re_gap","flow_inertia_ratio"):return "1"
    if name=="mean_free_path":return "m"
    if name=="mixture_total_density":return "kg/m³"
    if name in ("exhaust_flow","mass_residual","link_mass","link_charged") or name.startswith("link_flux_"):return "kg/s"
    if name=="H2_plus":return "m⁻³"
    if name=="H2_plus_energy_eV":return "eV"
    if name=="H2_plus_source":return "m⁻³ s⁻¹"
    if name=="H2_plus_equilibrium":return "m⁻³"
    if name.startswith("growth_"):return "m⁻² s⁻¹"
    if name.startswith("port_") and name[5:].isdigit() or name=="inlet_flow":return "kg/s"
    if name=="mixture_conductivity":return "W/(m K)"
    if name=="mixture_viscosity":return "Pa s"
    if name.startswith("D") and name[1:].isdigit():return "m²/s"
    if name.startswith("resonance_"):
        key=name[10:]
        if key in ("r1","z1","r2","z2","r","z","density_scale","collision_width","width","h","min_width"):return "m"
        return {"area":"m²","ne_critical":"m⁻³","density":"m⁻³","Te":"eV","nu":"s⁻¹","nu_conv":"s⁻¹",
                "normal_current_rms":"A/m²","cold_field_rms":"V/m","transit_speed":"m/s"}.get(key,"1")
    if name.startswith("ring_"):return units(name[5:])
    if name in ("electrode_r","mw_radial_edges","mw_axial_edges"):return "m"
    if name=="electrode_area":return "m²"
    if name.startswith("mw_"):return "1"
    if name=="drude_ne":return "m⁻³"
    if name=="drude_nu":return "s⁻¹"
    if name.endswith(("_ur","_uz")):return "m/s"
    if name.startswith('rate_'):return 'm⁻³ s⁻¹'
    if name=='q_radiation':return 'W/m³'
    if name.startswith("pic_"):
        return {"pic_z":"m","pic_ne":"m⁻³","pic_ni":"m⁻³","pic_Te":"eV","pic_potential":"V","pic_field":"V/m",
                "pic_xt_ne":"m⁻³","pic_xt_ni":"m⁻³","pic_xt_field":"V/m","pic_ionization":"m⁻³ s⁻¹",
                "pic_drive":"V","pic_current":"A/m²","pic_voltage":"V","pic_eedf":"eV⁻¹",
                "pic_ion_energy":"eV","pic_iedf":"eV⁻¹"}.get(name,"")
    if name.startswith("kin_"):return "1"
    if name.startswith("mc_"):
        return {"mc_ne":"m⁻³","mc_Te":"eV","mc_q_mw":"W/m³","mc_q_dc":"W/m³","mc_q_bias":"W/m³","mc_energy_ev":"eV",
                "mc_dwell":"s","mc_eedf":"eV⁻¹","mc_loss":"eV/s"}.get(name,"m³/s")
    if name=="ion_heat_flux":return "W/m²"
    if name.endswith("iedf"):return "eV⁻¹"
    if name.endswith("iadf"):return "deg⁻¹"
    if name in ("iedf_energy","iedf_width","ion_phase_energy"):return "eV"
    if name in ("iadf_angle","ion_impact_phase"):return "°"
    if name=="mass_flux":return "kg m⁻² s⁻¹"
    if name.endswith("_flux"):return "m⁻² s⁻¹"
    base=name.removesuffix("_re").removesuffix("_im")
    if base.startswith("Hphi_h"):return "A/m"
    if base.startswith(("Er_h","Ez_h")):return "V/m"
    if base.startswith("wave_density_h"):return "1"
    if base.endswith("_mode_power"):return "W"
    if base in ("chi_inner","chi_outer"):return "V/√W"
    if name=="longitudinal_step":return "rad"
    if name=="wave_modulation":return "1"
    if name.startswith("wave_level_") and name[11:] in ("absorbed","reflected","pressure_redistribution_W","phase_mixing_W"):return "W"
    if base.startswith("turn_"):return "V/m²/√W"
    if base.startswith(("Er_","Ez_")):return "V/m/√W"
    if base.startswith("Hphi_"):return "A/m/√W"
    if name in UNITS:return UNITS[name]
    if name.startswith(('Ar_','N2_','N_')) and name!='N_recombined':return 'm⁻³'
    return UNITS.get(base,"")

_SUB=str.maketrans("0123456789","₀₁₂₃₄₅₆₇₈₉")
_ELEMENT=r"(?:He|Ne|Ar|Kr|Xe|Si|Cl|Ge|Br|H|C|N|O|F|B|P|S|I)\d*"
_SPECIES=re.compile(rf"(?:{_ELEMENT})+(?:_(?:plus|minus|2plus|meta|[A-Za-z]))?")
_STATES={"plus":"⁺","minus":"⁻","2plus":"²⁺","meta":"*","D":"(¹D)","a":"(a¹Δg)","b":"(b¹Σg⁺)"}
# Internal continuation state of the C4a driver (species mass fractions Y7..Y15
# by solver index). Stored for restarts, never a display quantity.
INTERNAL_FIELD=re.compile(r"Y\d+")
INTERNAL_DIFFUSIVITY=re.compile(r"D\d+")
# Stored on nodes, but defined only on boundary nodes (interior values are 0).
# Interpolating them over triangles would draw fake interior gradients.
BOUNDARY_NODE_FIELDS=frozenset({"alpha_s","sheath_drop","window_drop","ground_drop"})
# Quantities solved only in the plasma gas (material 0), besides species densities.
GAS_FIELDS=frozenset("""Tv vibration_energy N2_vibrational q_vt q_ev q_ev_hi q_vibration_diss vibration_diss_rate drude_effective_Te k_Ar_charge eedf_extrapolation nu_ac ac_inertia
 wave_density_dc wave_density_h1 wave_density_h2 wave_density_h3 q_tm_carrier
 Tv_high vibration_energy_hi ev_hi ev_lo q_vv p14_24
 space_charge electron_divergence ion_divergence q_pressure ne Te Tg q_mw q_bias_bulk q_radiation N2_equivalent
 O2_equivalent H2_equivalent H2_v1 H2_v2 ground_N2_fraction element_divergence ionization_fraction nu_ei eedf_field_td nu_m mfp lambda_D q_rf
 q_loss q_gas q_energy_defect q_N2_rotation dissociation energy_relaxation pressure_delta velocity_r velocity_z alpha alpha_s ion_z2_density
 sheath_drop window_drop ground_drop Kn_gap rho mean_free_path mixture_conductivity mixture_viscosity
 Kn_inlet Kn_rho Kn_T Kn_SiH4 Kn_SiH3 Re_gap flow_inertia_ratio mass_residual mixture_total_density
 element_residual_Ar element_residual_Si element_residual_H H2_plus_equilibrium H2_plus_source""".split())
# C4b-2.1 signed nodal element residuals (atoms/s per control volume): never log, never clipped at zero.
SIGNED_FIELDS=frozenset({"element_residual_Ar","element_residual_Si","element_residual_H","mass_residual",
                         "wave_density_dc",
                         "q_ev_hi","q_ev","q_vv","q_vt","q_energy_defect","q_N2_rotation","Tv_high"})
_LABELS={
    "wave_density_dc":"電子密度の平均変化率","wave_density_h1":"電子密度変調・基本波",
    "wave_density_h2":"電子密度変調・第2高調波","wave_density_h3":"電子密度変調・第3高調波",
    "q_tm_carrier":"線形基本波での吸収電力密度",
    "q_energy_defect":"電子エネルギーの局所不均衡（正は損失超過）",
    "q_N2_rotation":"N₂ 回転の正味電子損失（負は電子加熱）",
    "Tv_high":"高準位の振動温度","ev_lo":"低準位の振動エネルギー","ev_hi":"高準位の振動エネルギー",
    "vibration_energy_hi":"高準位の振動エネルギー（再開用）","p14_24":"N₂(X) の v=14〜24 占有率",
    "vibration_diss_rate":"振動準位上限からの解離率","q_vibration_diss":"振動解離のエネルギー損失",
    "q_ev":"電子による正味振動励起","q_ev_hi":"電子による高準位の正味振動励起",
    "q_vv":"振動間交換による加熱","drude_effective_Te":"固定負荷の実効電子温度",
    "ne":"電子密度","Te":"電子温度","Tg":"ガス温度","potential":"電位","q_mw":"吸収電力密度","alpha":"電気陰性度 α = n₋/nₑ",
    "alpha_s":"壁面電気陰性度 αₛ（境界節点のみ）","sheath_drop":"シース電圧降下（境界節点のみ）",
    "window_drop":"誘電体窓シース電圧降下（境界節点のみ）","ground_drop":"接地壁シース電圧降下（境界節点のみ）",
    "ion_z2_density":"イオン ΣZ²n","O2_equivalent":"酸素の供給換算比","N2_equivalent":"窒素の供給換算比",
    "space_charge":"空間電荷密度","velocity_r":"ガス流速 r","velocity_z":"ガス流速 z","pressure_delta":"圧力変動",
    "E_rms":"電場強度 (RMS)","H_rms":"磁場強度 (RMS)","B":"磁束密度","Poynting":"電力流の大きさ",
    "Poynting_r":"半径方向の電力流","Poynting_z":"軸方向の電力流","ions":"陽イオン密度",
    "ion_flux":"総イオン束","ne_flux":"電子束","ion_heat_flux":"イオン熱流束","N_recombined":"N 壁面再結合",
    "deposition_rate":"堆積速度","etch_rate":"エッチング速度","growth_rate":"成長速度",
    # C4a SiH4/Ar PECVD (CoupledDriver): gas, wafer series and boundary quadrature.
    "Kn_gap":"クヌーセン数 Kn（ギャップ基準）","rho":"ガス質量密度","mean_free_path":"中性粒子の平均自由行程",
    "mixture_conductivity":"混合ガス熱伝導率","mixture_viscosity":"混合ガス粘性係数",
    "H":"H 原子密度","SiH3":"SiH₃ ラジカル密度","SiH2":"SiH₂ ラジカル密度","SiH":"SiH ラジカル密度",
    "Si2H6":"Si₂H₆（ジシラン）密度","H2":"H₂ 密度",
    "Si_atoms_m2_s":"Si 原子堆積束","theta_vacant":"空きサイト被覆率 θᵥ","theta_H_ads":"吸着 H 被覆率 θ_H",
    "stefan_velocity":"Stefan 流速（壁面法線）","ion_energy_eV":"イオン入射エネルギー","mass_flux":"壁面質量流束",
    "site_residual":"サイト収支残差","drop":"シース電圧降下","Tw":"壁温度","area":"求積点の面積",
    "patch":"境界パッチ番号","material":"材料番号","edge":"境界辺番号","electrode":"電極電荷移行束",
    "r":"半径位置 r","z":"軸位置 z",
    # C4b-2 / C4b-2.1 R1 gas diagnostics (CoupledDriver).
    "H2_plus":"H₂⁺ イオン密度","H2_plus_energy_eV":"H₂⁺ 入射エネルギー","H2_plus_equilibrium":"H₂⁺ 密度（局所反応平衡・参考値）","H2_plus_source":"H₂⁺ 生成率",
    "Kn_inlet":"クヌーセン数 Kn（入口高さ基準）","Kn_rho":"クヌーセン数 Kn（密度勾配）",
    "Kn_T":"クヌーセン数 Kn（温度勾配）","Kn_SiH4":"クヌーセン数 Kn（SiH₄ モル分率勾配）",
    "Kn_SiH3":"クヌーセン数 Kn（SiH₃ モル分率勾配）","Re_gap":"レイノルズ数 Re（ギャップ基準）",
    "flow_inertia_ratio":"流れの慣性比（慣性 / 粘性）","mass_residual":"質量保存の局所残差（符号付き）",
    "mixture_total_density":"混合ガス全質量密度","element_residual_Ar":"Ar 元素の局所残差（符号付き）",
    "element_residual_Si":"Si 元素の局所残差（符号付き）","element_residual_H":"H 元素の局所残差（符号付き）",
    # C4c-2 film and passive-wall quantities: a-Si:H thickness rate of the PRESCRIBED film
    # H fraction (not a predicted stoichiometry), retained H atoms, SiH arrivals.
    "a_Si_H_rate":"a-Si:H 換算成膜速度","H_film_atoms_m2_s":"膜中 H 取り込み束","SiH_flux":"SiH ラジカル到達束"}
_QUANTITY={"m⁻³":"number_density","eV":"energy","K":"temperature","V":"potential","W/m³":"power_density",
           "m/s":"velocity","Pa":"pressure","C/m³":"charge_density","1":"ratio","V/m":"electric_field",
           "A/m":"magnetic_field","T":"magnetic_flux_density","T m":"vector_potential","W/m²":"energy_flux",
           "var/m²":"reactive_power_flux","m⁻² s⁻¹":"particle_flux","m⁻³ s⁻¹":"volumetric_rate","s⁻¹":"frequency",
           "m":"length","Td":"reduced_field","A/m²":"current_density","C/m²":"surface_charge_density",
           "rad/m":"wavenumber","m³/s":"rate_coefficient","m²":"area","kg/m³":"mass_density",
           "kg m⁻² s⁻¹":"mass_flux","W/(m K)":"thermal_conductivity","Pa s":"viscosity","m²/s":"diffusivity"}
_SPECIAL_QUANTITY={"Te":"electron_temperature","alpha":"electronegativity","alpha_s":"electronegativity",
                   "sheath_drop":"sheath_voltage","window_drop":"sheath_voltage","ground_drop":"sheath_voltage",
                   "ne":"number_density","Kn_gap":"knudsen_number","rho":"mass_density",
                   "theta_vacant":"surface_coverage","theta_H_ads":"surface_coverage","deposition_rate":"deposition_rate",
                   "site_residual":"residual","patch":"index","material":"index","edge":"index",
                   "electrode":"charge_transfer_flux","mass_flux":"mass_flux",
                   "drop":"sheath_voltage","ion_energy_eV":"energy","H2_plus_energy_eV":"energy",
                   "H2_plus_equilibrium":"number_density","H2_plus_source":"volumetric_rate",
                   "Kn_inlet":"knudsen_number","Kn_rho":"knudsen_number","Kn_T":"knudsen_number",
                   "Kn_SiH4":"knudsen_number","Kn_SiH3":"knudsen_number","Re_gap":"reynolds_number",
                   "flow_inertia_ratio":"ratio","mass_residual":"mass_residual","mixture_total_density":"mass_density",
                   "element_residual_Ar":"element_residual","element_residual_Si":"element_residual",
                   "element_residual_H":"element_residual","a_Si_H_rate":"deposition_rate",
                   "H_film_atoms_m2_s":"particle_flux","SiH_flux":"particle_flux"}
# Units for datasets stored without one (dimensionless ratios, coordinates).
_UNIT_FALLBACK={"z":"m","Tw":"K","theta_vacant":"1","theta_H_ads":"1","site_residual":"1","Kn_gap":"1",
                "rho":"kg/m³","electrode":"m⁻² s⁻¹","H2_plus_equilibrium":"m⁻³","H2_plus_source":"m⁻³ s⁻¹",
                "Re_gap":"1","flow_inertia_ratio":"1","mass_residual":"kg/s","mixture_total_density":"kg/m³",
                "element_residual_Ar":"atoms/s","element_residual_Si":"atoms/s","element_residual_H":"atoms/s",
                "a_Si_H_rate":"m/s","H_film_atoms_m2_s":"m⁻² s⁻¹"}
# Fixed (unit-independent) species of derived C4b-2 fields whose key is not a plain species name.
_FIELD_SPECIES={"H2_plus_equilibrium":"H2_plus","H2_plus_source":"H2_plus","H_film_atoms_m2_s":"H"}
# Boundary quantities whose primary description is the boundary Gauss quadrature
# (domain "boundary") even when a wafer subset is also stored as a radial series:
# film H uptake is defined on every depositing patch, SiH arrives at every wall.
SURFACE_PRIMARY=frozenset({"H_film_atoms_m2_s","SiH_flux"})
_NONNEGATIVE_QUANTITY=("number_density","electron_temperature","temperature","electronegativity","surface_coverage",
                       "knudsen_number","reynolds_number","mass_density","mass_fraction","area","thermal_conductivity",
                       "viscosity","diffusivity")
_NONNEGATIVE_NAMES=("E_rms","H_rms","B","Poynting","mfp","lambda_D","nu_m","nu_ei","ionization_fraction",
                    "flow_inertia_ratio","H2_plus_source")


def _fallback_unit(name):
    return _UNIT_FALLBACK.get(name) or ("1" if INTERNAL_FIELD.fullmatch(name) else "m²/s" if INTERNAL_DIFFUSIVITY.fullmatch(name) else "")
# Wafer series that are not particle fluxes (C4 deposition, etch, coverage ...).
_WAFER_SUFFIX=("_flux","_rate","_recombined","_thickness","_yield","_m2_s")
_WAFER_PREFIX=("theta_",)
# C4b-2.1 flow/port diagnostics (link_flux_*, link_mass, port_*, inlet_flow,
# exhaust_flow, ...) are transport-graph series, never wafer profiles.
_WAFER_SKIP=("ring_","electrode_","history_","wave_level_","rf_","pic_","mc_","sheath_","iedf","iadf",
             "link_","port_","inlet_","exhaust_")


def is_wafer_name(name):
    """Radial wafer series by name (fluxes, deposition_rate, Si_atoms_m2_s,
    theta_* coverages); never r/area, ring_ copies, histories or the C4b-2.1
    link_* / port_* / inlet_* / exhaust_* flow diagnostics."""
    return name not in ("r","area") and not name.startswith(_WAFER_SKIP) and \
        (name.endswith(_WAFER_SUFFIX) or name.startswith(_WAFER_PREFIX))


def species_label(name):
    """Readable formula of a species key (O2_plus -> O₂⁺), None if not a species."""
    if name=="ne":return "e⁻"
    if not _SPECIES.fullmatch(name):return None
    base,_,state=name.partition("_")
    return base.translate(_SUB)+(_STATES.get(state,f"({state})") if state else "")


def _density_label(name,formula):
    state=name.partition("_")[2]
    return formula+(" イオン密度" if state in ("plus","2plus") else " 負イオン密度" if state=="minus" else
                    " 準安定密度" if state=="meta" else " 密度")


def _describe(name,unit,location,nodes):
    formula=species_label(name)
    is_species=formula is not None and name!="ne" and location=="node" and unit in ("m⁻³","")
    if is_species and not unit:unit="m⁻³"
    internal=INTERNAL_FIELD.fullmatch(name) is not None
    internal_d=INTERNAL_DIFFUSIVITY.fullmatch(name) is not None
    unit=unit or _fallback_unit(name)
    # Kn_<x>_undefined: 0/1 mask of gas nodes where a C4b-2.1 Knudsen gradient is undefined.
    mask=name.startswith("Kn_") and name.endswith("_undefined")
    if mask:unit=unit or "1"
    quantity=_SPECIAL_QUANTITY.get(name) or ("indicator" if mask else "number_density" if is_species else
              "mass_fraction" if internal else "diffusivity" if internal_d else
              "velocity" if name.endswith(("_ur","_uz")) else _QUANTITY.get(unit,"scalar"))
    species=name if is_species or name=="ne" else _FIELD_SPECIES.get(name)
    if name.endswith(("_ur","_uz")) and species_label(name[:-3]):species=name[:-3]
    gas=(name=="potential" and "ne" in nodes) or name in GAS_FIELDS or name.endswith(("_ur","_uz")) or \
        name.startswith(("rate_","mc_","kin_","bias_","Kn_")) or is_species or internal or internal_d
    boundary=location=="node" and name in BOUNDARY_NODE_FIELDS
    label=_LABELS.get(name) or (_density_label(name,formula) if is_species else f"内部質量分率 {name}" if internal else
          f"内部拡散係数 {name}" if internal_d else
          f"{name[:-10]} 未定義フラグ（勾配評価不能な節点）" if mask else
          f"{species_label(name[:-3])} 速度 {name[-1]}" if species and quantity=="velocity" else name)
    nonnegative=name not in SIGNED_FIELDS and (quantity in _NONNEGATIVE_QUANTITY or name in _NONNEGATIVE_NAMES or mask)
    return dict(label=label,quantity=quantity,species=species,phase="gas" if gas else "all",
                location="boundary_node" if boundary else location,domain="plasma_gas" if gas else "all",
                unit=unit,nonnegative=nonnegative,
                preferred_scale="log" if quantity in ("number_density","volumetric_rate") and nonnegative else "linear",
                is_boundary=boundary)


def _wafer_entry(name,unit,location="wafer",growth=None):
    stem=name.removesuffix("_flux")
    formula=None if stem==name else species_label(stem)
    heat=name=="ion_heat_flux"
    special=_SPECIAL_QUANTITY.get(name)
    if not unit:unit="W/m²" if heat else _fallback_unit(name) or ("m⁻² s⁻¹" if name.endswith(("_flux","_recombined")) else "")
    # Explicit quantities first: mass_flux (kg m⁻² s⁻¹) is never a particle flux.
    quantity="heat_flux" if heat else special or ("particle_flux" if name.endswith(("_flux","_recombined")) else
             _QUANTITY.get(unit,"surface_rate" if name.endswith("_rate") else "scalar"))
    species=stem if formula else _FIELD_SPECIES.get(name)
    label=_LABELS.get(name) or (f"{formula} 束" if formula else name)
    # Solid growth channel growth_<k> of a CoupledDriver result: species from metadata.surface_growth_species.
    if growth and species_label(growth):
        label=f"{species_label(growth)} 固相成長束 ({name})";species=growth
    nonnegative=quantity in ("particle_flux","heat_flux",*_NONNEGATIVE_QUANTITY) and name not in ("electrode",)
    # The boundary Gauss points cover every patch (wafer, side wall, window, inlet,
    # exhaust): their domain is the whole boundary, not the wafer.
    return dict(label=label,quantity=quantity,species=species,phase="surface",location=location,
                domain="boundary" if location=="surface_quadrature" else "wafer",unit=unit,nonnegative=nonnegative,
                preferred_scale="linear",is_boundary=location!="wafer")


def _surface_entry(name,unit,growth=None):
    """Boundary Gauss-quadrature quantity (wafer, side wall, window, inlet and exhaust points)."""
    return _wafer_entry(name,unit,"surface_quadrature",growth)


def wafer_series_names(file):
    """Names of the radial wafer series stored in a result file (shape only)."""
    import h5py
    try:
        with h5py.File(file,"r") as h:
            group=h.get("series")
            if not isinstance(group,h5py.Group) or not isinstance(group.get("r"),h5py.Dataset):return []
            shape=group["r"].shape
            return sorted(name for name in group if is_wafer_name(name)
                          and isinstance(group.get(name,getlink=True),h5py.HardLink)
                          and isinstance(group.get(name),h5py.Dataset) and group[name].shape==shape)
    except (OSError,KeyError,ValueError):
        return []


def field_metadata(summary,wafer_names=()):
    """{name: metadata} for every node, cell, wafer and surface quantity of a summary.

    A name stored in several places is listed once with every location in
    "locations"; "location" is the one the GUI draws (the nodal field, except
    q_mw which is the exact cell average; the wafer series before the boundary
    quadrature). Surface quadrature fields (location "surface_quadrature") and
    internal mass fractions Y<n> (quantity "mass_fraction") are never volume maps."""
    fields=summary.get("fields")
    if not isinstance(fields,dict):return {}
    nodes=fields.get("nodes") or {}
    cells=fields.get("cells") or {}
    out={}
    for location,block in (("node",nodes),("cell",cells)):
        for name in sorted(block):
            unit=block[name] if isinstance(block[name],str) else units(name)
            entry=_describe(name,unit,location,nodes)
            if name in out:
                out[name]["locations"].append(entry["location"])
                if location=="cell" and name=="q_mw":out[name]=entry|{"locations":out[name]["locations"]}
            else:
                out[name]=entry|{"locations":[entry["location"]]}
    meta=summary.get("metadata") if isinstance(summary.get("metadata"),dict) else {}
    wafer=sorted(set(summary.get("wafer") or {})|set(wafer_names))
    for name in wafer:
        entry=_wafer_entry(name,units(name))
        entry["discretization"]=meta.get("wafer_discretization","nodal_p1")
        if name in out:out[name]["locations"].append("wafer")
        else:out[name]=entry|{"locations":["wafer"]}
    surface=fields.get("surface") or {}
    growth=meta.get("surface_growth_species") if isinstance(meta.get("surface_growth_species"),dict) else {}
    for name in sorted(surface if isinstance(surface,dict) else ()):
        species=growth.get(name) if isinstance(growth.get(name),str) else None
        entry=_surface_entry(name,surface[name] if isinstance(surface[name],str) else units(name),species)
        if name in out:
            out[name]["locations"].append("surface_quadrature")
            if name in SURFACE_PRIMARY:out[name]=entry|{"locations":out[name]["locations"]}
        else:out[name]=entry|{"locations":["surface_quadrature"]}
    return {k:out[k] for k in sorted(out)}
