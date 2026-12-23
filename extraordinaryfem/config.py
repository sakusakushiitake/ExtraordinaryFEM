"""Strict, versioned project schema. Bare values use SI, apart from explicitly named units."""
from __future__ import annotations
from typing import Annotated, Literal
from .network import Mechanism
from .physics_db import PhysicsSelection
from .chemistry import KEY_PATTERN, cold_limit
import math
import re
from pydantic import BaseModel, ConfigDict, Field, model_validator

Positive = Annotated[float, Field(gt=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]
Nonnegative = Annotated[float, Field(ge=0)]
Pair = tuple[float, float]
BoundaryName = Literal["axis", "wafer", "ground", "inlet", "exhaust", "interface", "inner", "outer", "insulator", "terminal", "floating"]
BOUNDARIES = ("", "axis", "wafer", "ground", "inlet", "exhaust", "interface", "inner", "outer", "insulator", "terminal", "floating")

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, validate_default=True)

class Material(Strict):
    name: str = Field(min_length=1, max_length=60)
    epsilon_r: Positive = 1.
    loss_tangent: Nonnegative = 0.
    conductivity: Nonnegative = 0.
    mu_r: Positive = 1.
    source: float = 0.   # azimuthal current density or electrostatic space charge

    def numeric(self):
        return [self.epsilon_r, self.loss_tangent, self.conductivity, self.mu_r, self.source]

class Region(Strict):
    name: str = Field(min_length=1, max_length=60)
    material: int = Field(ge=-1, le=255, description="-1 subtracts a PEC obstacle, 0 is gas")
    points: list[Pair] = Field(min_length=3, max_length=4096)
    operation: Literal["paint","subtract","intersect","union"]="paint"

class Boundary(Strict):
    kind: BoundaryName
    start: Pair
    end: Pair

class Shape(Strict):
    template: Literal["swp_300mm","icp_300mm","ccp_300mm","parallel_plate","coax","circular","custom"]="swp_300mm"
    radius: Positive = .235
    wafer_radius: Positive = .15
    powered_ring_width: Nonnegative=0.
    gap: Positive = .13
    window: Positive = .02
    slot_radii: Pair = (.062,.163)
    slot_width: Positive = .012
    coil_width: Positive = .008
    coil_height: Positive = .008
    coil_standoff: Positive = .005
    shield_height: Positive = .085
    rings: list[Positive] = Field(default_factory=list,max_length=64)
    feed_layout: Literal["split","coaxial"] = "split"
    inner_cavity_height: Positive = .010
    separator: Positive = .002
    window_standoff: Nonnegative = 0.
    stage_height: Nonnegative = 0.
    sheath_height: Nonnegative = 0.
    sheath_material: int = Field(default=2,ge=1,le=255)
    plate: Positive = .003
    cavity_height: Positive = .019
    feed_length: Positive = .04
    feed_width: Positive = .01
    outer_feed_width: float = Field(default=0.,ge=0.,description='Outer TEM aperture width in metres, zero follows feed_width')
    feed_radii: Pair = (.015,.126)
    divider: Positive = .11
    guard: Positive = .006
    outlet_width: Positive = .032
    inlet_height: Positive = .009
    regions: list[Region] = Field(default_factory=list,max_length=128)
    boundaries: list[Boundary] = Field(default_factory=list,max_length=512)

    @property
    def powered_radius(self):return self.wafer_radius+self.powered_ring_width

    @model_validator(mode="after")
    def consistent(self):
        if self.powered_ring_width and self.template not in ("swp_300mm","icp_300mm","ccp_300mm"):
            raise ValueError("The powered ring requires a plasma chamber template")
        if self.template in ("swp_300mm","icp_300mm","ccp_300mm"):
            if self.powered_radius+self.guard+self.outlet_width >= self.radius or self.inlet_height>=self.gap:
                raise ValueError("Leave room for the guard ring, inlet and exhaust")
        if self.template=="swp_300mm":
            rings=self.rings or list(self.slot_radii)
            w=self.slot_width
            if not (w/2 < min(rings) < self.divider < max(rings) < self.radius-w/2):
                raise ValueError("Place at least one slot in each cavity")
            if any(b-a<=w for a,b in zip(rings,rings[1:])) or any(abs(x-self.divider)<=(w+self.separator)/2 for x in rings):
                raise ValueError("Slots must be ordered, distinct and clear of the separator")
            lo,hi=self.feed_radii
            w=self.feed_width
            wo=self.outer_feed_width or w
            if not (0<lo-w/2<lo+w/2<self.divider-self.separator/2 and lo+w/2<hi-wo/2<hi+wo/2<self.radius):
                raise ValueError("Annular feed apertures must fit inside the enclosure")
            if self.feed_layout=="coaxial":
                if hi+wo/2>=self.divider-self.separator/2 or self.inner_cavity_height+self.separator>=self.cavity_height:
                    raise ValueError("Invalid nested coaxial feeds or vertical divider")
            elif hi-wo/2<=self.divider+self.separator/2:
                raise ValueError("Separate feeds must lie above their respective cavities")
        if self.template=="icp_300mm":
            turns=self.rings or self.slot_radii
            if (self.coil_width>=2*min(turns) or max(turns)+self.coil_width/2>=self.radius or
                any(b-a<=self.coil_width for a,b in zip(turns,turns[1:])) or
                self.coil_standoff+self.coil_height>=self.shield_height):
                raise ValueError("Nonoverlapping coil turns must fit between the window and shield")
        if self.template=="coax" and self.feed_radii[0]<=0:
            raise ValueError("Inner conductor radius must be positive")
        if self.template=="custom" and not self.regions:
            raise ValueError("Custom geometry requires a closed region")
        return self

class MeshControl(Strict):
    generator: Literal["auto","gmsh","mapped"] = "auto"
    size: float = Field(default=.006, ge=1e-6, le=.5)
    wafer_spacing: float = Field(default=0.,ge=0.,le=.1)
    interface_spacing: float = Field(default=0.,ge=0.,le=.1)
    wall_factor: float = Field(default=.45,ge=.03,le=1.)
    max_nodes: int = Field(default=120000,ge=100,le=500000)
    refine: list[tuple[float,float,Positive,Positive]] = Field(default_factory=list,max_length=500)
    radial_bands: list[tuple[Nonnegative,Nonnegative,Positive]] = Field(default_factory=list,max_length=128)
    axial_bands: list[tuple[float,Nonnegative,Positive]] = Field(default_factory=list,max_length=128)
    @model_validator(mode="after")
    def size_limits(self):
        for spacing in [self.wafer_spacing,self.interface_spacing,*[p[-1] for p in self.refine+self.radial_bands+self.axial_bands]]:
            if 0<spacing<1e-6:raise ValueError("Requested mesh spacing below 1 µm")
        if self.generator=="gmsh" and (self.radial_bands or self.axial_bands):
            raise ValueError("Directional refinement bands require the mapped generator")
        return self

# Shared by validation and the recorded R1 execution contract. Values
# belonging to other drivers may be present at schema defaults only.
R1_CONTROLS=frozenset("""
    mode microwave_frequency microwave_power icp_power_plane coil_resistance matching_resistance
    wall_conductivity gas pressure gas_temperature wall_temperature flow_sccm gas_heat edge_exclusion
    silyl_non_growth_branch film_hydrogen_fraction hydrogenated_density
    electron_heat_fraction slip_length_mfp temperature_jump_mfp r1_min_field_td r1_signed_potential
    film_density chemistry_profile neutral_transport collision_profile charge_solver ordering parallel_front compute_device
    gas_model ion_transport negative_ion_temperature transport_model rate_cache rate_model eedf
    electron_transport conductivity_model energy_cells tolerance relaxation r1_linear_tolerance
    max_iterations ne_initial te_initial inlet_bc deposition_wall outlet_backflow_policy
    anderson secondary_emission bias_mode fmg coulomb sheath_domain binary_diffusion
    abstraction_rate silyl_sticking silyl_loss h2_plus_model h2_plus_rate_scale
    collision_dataset_id collision_dataset_version collision_raw_sha256 collision_normalized_sha256
""".split())
R1_TM_CONTROLS=frozenset("""
    microwave_reference inner_power_fraction coherent phase_deg port_model inner_mode outer_mode
    matching matching_limit matching_inner matching_outer tm_basis subcell wave_pressure
    pressure_poles pressure_solver
""".split())
# Phase 2A/2B excited-state controls. Deliberately absent from R1_CONTROLS.
PHASE2_DEFAULTS={"ar_resonance_model":"off","ar_trapping_mode":"continuous","n_excited_model":"off"}
PHASE2_TRACERS={"ar_resonance_model":("Ar_res4","Ar_res2"),"n_excited_model":("N_2D","N_2P","N2_ap")}
# Phase 4 native cluster ions (N4+, N3+). Hidden at defaults; legacy digests unchanged.
CLUSTER_DEFAULTS={"cluster_ions":"off","n4_ar_efficiency":.3,"n4_breakup_law":"guerra_c51","n4_b4":.5,"arn_ions":None}
CLUSTER_NATIVE={"off":0,"n4":1,"n3_n4":2,"ar2":2}


class ArNIonRates(Strict):
    """Sensitivity assumptions shared by frozen and coupled Ar-N ion transport.

    Missing channels are omitted. None means no supplied datum, not a
    measurement of zero. The optional scale isolates the argon dimer.
    """
    arn_plus_cross_section_m2: float | None = Field(default=None,ge=0,le=1.e-16)
    arn_plus_ct_m3_s: float | None = Field(default=None,ge=0,le=1.e-8)
    arn2_assoc_m6_s: float | None = Field(default=None,ge=0,le=1.e-32)
    arn2_break_m3_s: float | None = Field(default=None,ge=0,le=1.e-8)
    arn2_to_arn_s: float | None = Field(default=None,ge=0,le=1.e30)
    arn_to_arn2_m6_s: float | None = Field(default=None,ge=0,le=1.e-32)
    arn_plus_dr_m3_s: float | None = Field(default=None,ge=0,le=1.e-8)
    arn2_plus_dr_m3_s: float | None = Field(default=None,ge=0,le=1.e-8)
    ar2_assoc_scale: float = Field(default=1.,ge=0.,le=1.e4)
    momentum_m2: float = Field(default=1.e-18,gt=0.,le=1.e-15)


class Controls(Strict):
    mode: Literal["swp","microwave","edge","icp","ccp","dc_glow","pic","rf_fluid","magnetic","electrostatic","conduction","cavity_tm","cavity_te","surface_mode"]="swp"
    microwave_frequency: float = Field(default=915e6,gt=0,le=1e11)
    microwave_power: Nonnegative = 500
    microwave_reference: Literal["incident","net","absorbed"]="incident"
    inner_power_fraction: Fraction = .5
    coherent: bool = False
    port_model: Literal["tem","modal"]="modal"
    inner_mode: int = Field(default=0,ge=0,le=511)
    outer_mode: int = Field(default=0,ge=0,le=511)
    matching: Literal["off","automatic","fixed"]="automatic"
    matching_limit: float = Field(default=.995,ge=0,lt=1)
    matching_inner: Pair=(0.,0.)
    matching_outer: Pair=(0.,0.)
    rf_bulk_model: Literal["distributed","lumped"]="distributed"
    rf_field_mode: Literal["exact","fixed","adaptive"]="adaptive"
    rf_field_tolerance: float=Field(default=.03,ge=0.,le=.1)
    energy_adaptive: bool=True
    transport_adaptive: bool | None = Field(default=None,
        description="Auto for local-rate SWP without vibrational transport. False forces strict BiCGStab.")
    sheath_inexact: bool=True
    fmg: bool=True
    charge_stage_reuse: bool=True
    ordering: Literal["amd","nd","auto"]="auto"
    parallel_front: bool=True
    compute_device: Literal["auto","cpu","gpu"]=Field(default="auto",exclude_if=lambda x:x=="auto")
    fast_rates: bool=True
    rate_cache: Literal["off","adaptive"]="off"
    anderson_qr: bool=True
    ar_newton: bool=Field(default=False,exclude_if=lambda x:not x,
        description="Global Newton–GMRES correction for the isothermal two-state pure Ar ICP")
    sheath_model: Literal["collisionless","composite","periodic_ions"]="composite"
    sheath_domain: Literal["fixed","mean","maximum"]="fixed"
    sheath_iterations:int=Field(default=10,ge=2,le=40)
    sheath_tolerance:float=Field(default=.01,gt=0,le=.2)
    sheath_cells:int=Field(default=128,ge=32,le=1024)
    ion_transport: Literal["drift_diffusion","momentum"]="drift_diffusion"
    momentum_relaxation: float=Field(default=.45,gt=0,le=1)
    ion_cx_cross_section: Positive=5e-19
    rf_cells: int = Field(default=90,ge=16,le=2048)
    rf_electron_model: Literal["project","ddan","dda53"]="project"
    rf_wall: Literal["thermal","drift_thermal"]="thermal"
    rf_drag: Literal["constant","frost"]="constant"
    rf_current_density: Positive=10.1
    rf_background_pairs: Nonnegative=0.
    rf_background_energy: Positive=3.88
    rf_closure_density: Nonnegative=0.
    rf_closure_energy: Positive=3.88
    rf_energy_floor: Nonnegative=0.
    rf_absolute_tolerance: Nonnegative=0.
    rf_step_refinement: int = Field(default=0,ge=0,le=12)
    rf_max_newton: int = Field(default=35,ge=2,le=300)
    rf_seed: Literal["peaked","uniform"]="peaked"
    rf_stretch: float = Field(default=.75,ge=0,le=.98)
    rf_discretization: Literal["sg","fem"]="sg"
    rf_order: Literal[1,2]=2
    rf_blocking: bool=True
    rf_ground_emission: float|None=Field(default=None,ge=0,le=.8)
    rf_secondary_energy: Nonnegative=1.
    rf_ion_mobility: Positive=.144409938
    rf_ion_diffusion: Positive=.006428571
    pic_splitting: Literal["centered","end"]="centered"
    pic_ion_fit: Literal["becker_figure","phelps_1994"]="becker_figure"
    pic_cross_sections: Literal["becker","project"]="becker"
    pic_particles: int = Field(default=20000,ge=100,le=10000000)
    pic_limit: int = Field(default=500000,ge=1000,le=10000000)
    pic_steps: int = Field(default=1024,ge=64,le=65536)
    pic_cells: int = Field(default=128,ge=16,le=4096)
    pic_cycles: int = Field(default=1000,ge=2,le=50000)
    pic_average: int = Field(default=100,ge=2,le=50000)
    pic_ion_stride: int = Field(default=16,ge=1,le=128)
    pic_phases: int = Field(default=64,ge=4,le=512)
    pic_blocking: bool = False
    pic_secondary_energy: Nonnegative=2.
    pic_tolerance: float=Field(default=.03,gt=0,le=.2)
    hybrid_iterations: int = Field(default=0,ge=0,le=40)
    hybrid_weight: float = Field(default=.35,gt=0,le=1)
    hybrid_damping: float = Field(default=.55,gt=0,le=1)
    hybrid_limit: float = Field(default=3.,ge=1.,le=20)
    hybrid_tolerance: float = Field(default=.03,gt=0,le=.5)
    electron_field: Literal["continuous","cell","edge"]="cell"
    electron_samples: int = Field(default=0,ge=0,le=2000000)
    electron_wave_refinements: int=Field(default=0,ge=0,le=8)
    electron_time: float = Field(default=2.e-7,gt=0,le=.001)
    electron_max_dt: float = Field(default=2.e-10,gt=0,le=1.e-7)
    electron_steps_per_cycle: int = Field(default=24,ge=8,le=512)
    electron_energy_bins: int = Field(default=4800,ge=100,le=50000)
    electron_max_ev: float = Field(default=240.,ge=30,le=4000)
    electron_burn_fraction: float = Field(default=.2,ge=0,le=.9)
    electron_smoothing: float = Field(default=.008,ge=0,le=.3)
    electron_branch_limit: int = Field(default=32,ge=1,le=512)
    ion_samples: int = Field(default=0,ge=0,le=500000)
    random_seed: int = Field(default=237,ge=0,le=4294967295)
    ion_phase_steps: int = Field(default=48,ge=8,le=1024)
    ion_max_steps: int = Field(default=50000,ge=80,le=1000000)
    ion_elastic_cross_section: Nonnegative = 1.e-19
    ion_collisions: Literal["phelps","constant","off"]="phelps"
    stochastic_factor: float = Field(default=.5,ge=0,le=2.)
    anderson: int = Field(default=6,ge=0,le=16)
    rf_harmonics: int = Field(default=1,ge=1,le=32)
    rf_series_resistance: Nonnegative = 0.
    rf_series_inductance: Nonnegative = 0.
    rf_samples: int = Field(default=128,ge=32,le=8192)
    phase_deg: float = 0.
    wall_conductivity: Nonnegative = 3.5e7
    icp_power_plane: Literal["generator","coil","absorbed"]="generator"
    coil_resistance: Nonnegative=0.
    matching_resistance: Nonnegative=0.  # input network loss referred to coil RMS current
    bias_frequency: Positive = 13.56e6
    bias_mode: Literal["power","voltage","off","current"]="power"
    bias_power: Nonnegative = 50.
    bias_voltage: Nonnegative = 100.
    blocking_capacitance: Positive = 1e-8
    voltage: float = 100.
    dc_model: Literal["local_field","bulk"] = "local_field"
    dc_transport_floor_td: float = Field(default=0.,ge=0.,le=500.)
    dc_ionization: Literal["swarm","townsend"] = "swarm"
    ballast_resistance: Nonnegative = 1000.
    dielectric_charging: bool = True
    contact_resistivity: Nonnegative = 0.
    float_charge: float = 0.
    magnetic_frequency: Nonnegative = 0.
    pressure: Positive = 10.
    flow_sccm: Nonnegative = 100.
    h2_plus_model: Literal["qssa","explicit"]=Field(default="qssa",exclude_if=lambda x:x=="qssa")
    h2_plus_rate_scale: float=Field(default=1.,ge=1.,le=1000.,exclude_if=lambda x:x==1.)
    collision_dataset_id: str | None=Field(default=None,pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$",exclude_if=lambda x:x is None)
    collision_dataset_version: str | None=Field(default=None,pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$",exclude_if=lambda x:x is None)
    collision_raw_sha256: str | None=Field(default=None,pattern="^[0-9a-f]{64}$",exclude_if=lambda x:x is None)
    collision_normalized_sha256: str | None=Field(default=None,pattern="^[0-9a-f]{64}$",exclude_if=lambda x:x is None)
    chemistry_profile: Literal["reference","r1_physical"]=Field(default="reference",exclude_if=lambda x:x=="reference")
    abstraction_rate: Literal["arthur_miles","de_bleecker"]=Field(default="arthur_miles",exclude_if=lambda x:x=="arthur_miles")
    silyl_non_growth_branch: Literal["coverage_split","all_abstraction","all_recombination"]=Field(
        default="coverage_split",exclude_if=lambda x:x=="coverage_split")
    film_hydrogen_fraction: float=Field(default=0.,ge=0.,le=.5,exclude_if=lambda x:x==0.)
    hydrogenated_density: Positive | None=Field(default=None,exclude_if=lambda x:x is None)
    r1_signed_potential: bool=Field(default=False,exclude_if=lambda x:not x)
    r1_min_field_td: float=Field(default=.85,ge=.01,le=.85,exclude_if=lambda x:x==.85)
    electron_heat_fraction: Fraction=Field(default=0.,exclude_if=lambda x:x==0.)
    slip_length_mfp: float=Field(default=0.,ge=0.,le=10.,exclude_if=lambda x:x==0.)
    temperature_jump_mfp: float=Field(default=0.,ge=0.,le=10.,exclude_if=lambda x:x==0.)
    silyl_sticking: Fraction=Field(default=.09,exclude_if=lambda x:x==.09)
    silyl_loss: Fraction=Field(default=.26,exclude_if=lambda x:x==.26)
    outlet_backflow_policy: Literal["reject","inert_reservoir"]=Field(default="reject",exclude_if=lambda x:x=="reject")
    r1_linear_tolerance: float=Field(default=1.e-5,ge=1.e-10,le=1.e-5,exclude_if=lambda x:x==1.e-5)
    inlet_bc: Literal["total_species_flux","fixed_mole_fraction"]=Field(default="total_species_flux",exclude_if=lambda x:x=="total_species_flux")
    deposition_wall: Literal["wafer_and_chamber","wafer_only"]=Field(default="wafer_and_chamber",exclude_if=lambda x:x=="wafer_and_chamber")
    collision_profile: Literal["reference","distinct"]=Field(default="reference",exclude_if=lambda x:x=="reference")
    neutral_transport: Literal["common","chapman_enskog","maxwell_stefan"]=Field(default="common",exclude_if=lambda x:x=="common")
    film_density: Positive=Field(default=2329.,exclude_if=lambda v:v==2329.)
    n2_predissociation: Literal["legacy", "core4", "iaa_full"] = Field(default="legacy", exclude_if=lambda x: x == "legacy")
    n2_plus_closure: Literal["off", "two_group"] = Field(default="off", exclude_if=lambda x: x == "off")
    # Phase 2A/2B (design 2026-12-22 §6, §8). Hidden at defaults; legacy digests unchanged.
    ar_resonance_model: Literal["off", "two_state"] = Field(default="off", exclude_if=lambda x: x == "off")
    ar_trapping_mode: Literal["continuous", "thin", "asymptotic"] = Field(default="continuous", exclude_if=lambda x: x == "continuous")
    n_excited_model: Literal["off", "state_resolved"] = Field(default="off", exclude_if=lambda x: x == "off")
    vib_ct_v4_rate: float = Field(default=1.2e-17, ge=0., le=1.e-14, exclude_if=lambda x: x == 1.2e-17)
    n2_plus_k_rc: float = Field(default=9.2e-18, ge=0., le=1.e-14, exclude_if=lambda x: x == 9.2e-18)
    n2_plus_k_rh: float = Field(default=3.83e-16, ge=0., le=1.e-14, exclude_if=lambda x: x == 3.83e-16)
    n2_plus_k_hc: float = Field(default=5.2e-16, ge=0., le=1.e-14, exclude_if=lambda x: x == 5.2e-16)
    n2_plus_k_ch_eff: float = Field(default=4.15e-16, ge=0., le=1.e-14, exclude_if=lambda x: x == 4.15e-16)
    n2_plus_k_hc_ar: float = Field(default=0., ge=0., le=1.e-14, exclude_if=lambda x: x == 0.)
    n2_plus_beta_f: float = Field(default=0.95, ge=0., le=1., exclude_if=lambda x: x == 0.95)
    n2_plus_beta_e_offset: float = Field(default=0., ge=-0.5, le=0.5, exclude_if=lambda x: x == 0.)
    # Phase 4 (design 2026-12-22 Sec. 7): native positive cluster ions. "n4" adds N4+
    # (N2+ + N2 + M <-> N4+ + M, M = N2 + n4_ar_efficiency*Ar; N2(A)/N2(a') associative
    # ionization with N4+ branching n4_b4); "n3_n4" also adds N3+ (R23, R24, R52).
    cluster_ions: Literal["off", "n4", "n3_n4", "ar2"] = Field(default="off", exclude_if=lambda x: x == "off")
    arn_ions: ArNIonRates | None = Field(default=None,exclude_if=lambda v:v is None,
        description="Couple ArN+, ArN2+ and Ar2+ to the five-ion Ar/N2 background for sensitivity studies")
    n4_ar_efficiency: Fraction = Field(default=0.3, exclude_if=lambda x: x == 0.3)
    n4_breakup_law: Literal["guerra_c51", "thorsteinsson_r29"] = Field(default="guerra_c51", exclude_if=lambda x: x == "guerra_c51")
    n4_b4: Fraction = Field(default=0.5, exclude_if=lambda x: x == 0.5)
    sr_dissociation: Literal["off","O2/44","O2/45"] = Field(default="off",exclude_if=lambda v:v=="off")
    gamma_O: Fraction = Field(default=.2,exclude_if=lambda v:v==.2)
    negative_ion_temperature: Nonnegative = Field(default=0.,exclude_if=lambda v:v==0.,description="K, zero follows local gas temperature")
    gas: dict[Literal["Ar","He","N2","O2","H2","SiH4"],Fraction] = Field(default_factory=lambda:{"Ar":.9,"N2":.1})
    he_penning: float = Field(default=6.8e-17,ge=0.,le=1.e-10,exclude_if=lambda v:v==6.8e-17,
                              description="He(2³S) + N2 Penning coefficient in m3/s")
    wall_h_recombination: Fraction = Field(default=.1,exclude_if=lambda v:v==.1)
    h2_energy_max_ev: float = Field(default=120.,ge=120.,le=240.,exclude_if=lambda v:v==120.,
        description="Upper EEDF energy in eV for coupled H2 discharges. Check resolution and hot-tail coverage independently.")
    he_h2_penning_fraction: Fraction = Field(default=0.,exclude_if=lambda v:v==0.,
        description="Assumed ionizing fraction of total He(2³S) removal by H2")
    cold_rates: Literal["auto","legacy","extended"]=Field(default="auto",exclude_if=lambda x:x=="auto")
    kinetic_grid: Literal["uniform","refined"]=Field(default="uniform",exclude_if=lambda x:x=="uniform")
    n2_rotation: Literal["forward_only","reversible"]=Field(default="forward_only",exclude_if=lambda x:x=="forward_only")
    n2_rotation_restart: bool = Field(default=True, exclude_if=lambda x: x,
        description="Allow numerical restarts of stalled uniform-grid RF coupling within max_iterations")
    swp_recovery: bool = Field(default=True, exclude_if=lambda x: x,
        description="Resolve steep rate intervals and stalled SWP iterations without changing the physical model")
    triplet_solver: Literal["auto","scalar","coupled"]=Field(default="auto",exclude_if=lambda x:x=="auto")
    rate_model: Literal["inlet","local"]="inlet"
    rate_tg_grid: list[Annotated[float,Field(ge=100,le=6000)]]=Field(default_factory=list,max_length=10)
    rate_fraction_grid: list[Fraction]=Field(default_factory=list,max_length=10)
    rate_dissociation_grid: list[Fraction]=Field(default_factory=list,max_length=10)
    vibration_model: Literal["off","transport"]="off"
    vibration_vdf: Literal["boltzmann","two_moment"] = Field(default="boltzmann",exclude_if=lambda x:x=="boltzmann")
    vibration_pumping: Literal["low","state_resolved"] = Field(default="low",exclude_if=lambda x:x=="low",
        description="V4 e-V band partition. State-resolved Maxwellian weights retain gross EEDF powers.")
    vibration_products: bool = Field(default=False,exclude_if=lambda x:not x,
        description="Couple open V4 ladder escape to N2(X) consumption and two N(4S) products.")
    vv_rate_model: Literal["ssh_suppressed","ssh_resonant","legacy_surrogate"] = Field(
        default="ssh_suppressed",exclude_if=lambda x:x=="ssh_suppressed")
    vv_heating: bool = Field(default=False,exclude_if=lambda x:not x)
    vibration_grid: list[Annotated[float,Field(ge=40,le=100000)]]=Field(default_factory=list,max_length=24)
    vibration_wafer: Fraction=.01
    vibration_wall: Fraction=.01
    vibration_window: Fraction=.0011
    vibration_charge_transfer: Literal["constant","level"]="level"
    # Multiplies the legacy attenuated (0.2x) V2 or full (1.0x) V4 atomic V-T law.
    vt_atoms: float=Field(default=1.,ge=0,le=1e6)
    vt_molecules: float=Field(default=1.,ge=0,le=1e6)
    gas_model: Literal["reservoir","mixture"]="reservoir"
    binary_diffusion: float = Field(default=2.e-5,gt=0,le=.1,description="Ar/N2 interdiffusion in m2/s at 300 K and 101325 Pa")
    gas_temperature: float = Field(default=300,ge=100,le=5000)
    wall_temperature: float = Field(default=350,ge=100,le=5000)
    wall_n_recombination: Fraction = .05
    secondary_emission: float = Field(default=.03,ge=0,le=.8)
    edge_exclusion: Nonnegative = .003
    ne_initial: Nonnegative = 1e17
    te_initial: float = Field(default=3.,ge=.1,le=50)
    collision_frequency: Nonnegative = 0.
    transport_model: Literal["ambipolar","poisson"] = "poisson"
    electron_transport: Literal["einstein","eedf"] = "einstein"
    charge_solver: Literal["krylov","direct","mixed","schur_amg"]="krylov"
    charge_iterations: int = Field(default=5,ge=1,le=30)
    conductivity_model: Literal["eedf","drude"] = "eedf"
    subcell: bool = True
    tm_basis: Literal["auto","tem","radial"]="auto"
    wave_refinements: int = Field(default=0,ge=0,le=8,description="Nested electromagnetic meshes per stationary plasma solve")
    wave_pressure_levels: int = Field(default=0,ge=0,le=8,exclude_if=lambda v:v==0,
        description="Final EM refinement levels prioritizing under-resolved pressure waves until their absorption is <=1%")
    wave_fraction: float = Field(default=.7,gt=0,le=1.,description="Fraction of the wave marking indicator to refine at each level")
    pressure_solver: Literal["direct","schur"]="schur"
    pressure_poles: Literal[0,4,6,8,10] = Field(default=0,description="Passive approximation to the Maxwellian longitudinal response. Requires wave_pressure=3.")
    wave_pressure: float = Field(default=0.,ge=0.,le=3.,description="Longitudinal electron pressure factor. 0 local, 1 isothermal, 3 one-dimensional adiabatic")
    wave_response: Literal["linear","nonlinear","maxwell"] = Field(default="linear",exclude_if=lambda v:v=="linear")
    wave_harmonics: int = Field(default=3,ge=1,le=7,exclude_if=lambda v:v==3)
    nonlocal_broadening: float = Field(default=0.,ge=0,le=1.)
    energy_cells: int = Field(default=1200,ge=480,le=6000)
    coulomb: Literal["off","ee","ee_ei"]="off"
    eedf: Literal["maxwellian","two_term"]="two_term"
    gas_heat: bool = True
    max_iterations: int = Field(default=360,ge=1,le=3000)
    tolerance: float = Field(default=1e-3, ge=1e-10, le=.1)
    relaxation: float = Field(default=.16,ge=.005,le=1)
    linear_solver: Literal["direct","amg"]="direct"

    @model_validator(mode="after")
    def composition(self):
        if "H2" in self.gas:
            if (set(self.gas)-{"H2","He","Ar"} or {"Ar","He"}<=self.gas.keys()
                    or self.mode not in ("swp","microwave")):
                raise ValueError("Hydrogen transport requires pure H2, Ar/H2 or He/H2 in SWP")
        elif "He" in self.gas:
            if set(self.gas)=={"He"}:self.gas={"He":self.gas["He"],"N2":0.}
            if set(self.gas) not in ({"He","O2"},{"He","N2"}) or self.mode not in ("swp","microwave"):
                raise ValueError("Helium transport requires a binary He/O2 or He/N2 SWP model")
        if self.he_penning!=6.8e-17 and not ("He" in self.gas and "N2" in self.gas and self.mode=="swp"):
            raise ValueError("he_penning requires a helium/nitrogen SWP discharge")
        if self.wall_h_recombination!=.1 and not ("H2" in self.gas and self.mode=="swp"):
            raise ValueError("wall_h_recombination requires a hydrogen SWP discharge")
        if self.h2_energy_max_ev!=120. and not ("H2" in self.gas and self.mode=="swp"):
            raise ValueError("h2_energy_max_ev requires a hydrogen SWP discharge")
        if self.he_h2_penning_fraction and not ({"He","H2"}==set(self.gas) and self.mode=="swp"):
            raise ValueError("he_h2_penning_fraction requires He/H2 SWP")
        if self.wave_response=="maxwell":
            if (self.mode!="swp" or self.wave_pressure not in (1.,3.) or self.pressure_poles or
                    self.wave_refinements or self.electron_samples or self.hybrid_iterations or
                    self.sheath_domain!="fixed" or self.microwave_reference!="incident" or
                    self.microwave_power<=0. or self.matching!="off" or self.port_model!="modal" or
                    self.tm_basis=="tem" or set(self.gas)-{"Ar","N2"} or
                    (0.<self.inner_power_fraction<1. and not self.coherent)):
                raise ValueError("Maxwell harmonics require a fixed incident-power Ar/N2 SWP, fixed sheath and mesh, "
                                 "single or coherent modal drive, no tuner, radial fluid pressure 1 or 3 and no MCC")
        elif self.wave_response=="nonlinear":
            if (self.mode!="swp" or self.wave_pressure not in (1.,3.) or self.pressure_poles or
                    self.wave_refinements or self.electron_samples or self.hybrid_iterations or
                    self.sheath_domain!="fixed" or self.microwave_reference!="absorbed" or
                    self.microwave_power<=0. or self.matching=="automatic" or
                    (0.<self.inner_power_fraction<1. and not self.coherent)):
                raise ValueError("Nonlinear SWP requires fixed absorbed power, fixed sheath and mesh, "
                                 "single or coherent drive, off or fixed matching, fluid pressure 1 or 3, no MCC")
        elif self.wave_harmonics!=3:
            raise ValueError("wave_harmonics requires wave_response='nonlinear' or 'maxwell'")
        if (self.cold_rates=="extended" or self.kinetic_grid!="uniform" or
                self.n2_rotation!="forward_only" or self.triplet_solver=="coupled"):
            if {"SiH4","O2","He","H2"} & self.gas.keys() or self.hybrid_iterations:
                raise ValueError("Ar/N2 convergence options require Ar/N2 fluid kinetics without hybrid MCC")
            if self.mode not in ("swp","icp","ccp","dc_glow","microwave"):
                raise ValueError("Ar/N2 convergence options require a supported plasma mode")
        if self.vibration_pumping!="low" and self.vibration_vdf!="two_moment":
            raise ValueError("state_resolved pumping requires a two_moment VDF")
        if self.vibration_products and self.vibration_vdf!="two_moment":
            raise ValueError("vibration_products requires a two_moment VDF")
        if self.vibration_vdf=="two_moment":
            if self.vibration_model!="transport" or {"O2","SiH4"} & self.gas.keys() or not self.gas.get("N2"):
                raise ValueError("two_moment requires N2, vibration_model='transport' and no O2 or SiH4")
        if "SiH4" not in self.gas:
            if self.energy_cells<600:raise ValueError("At least 600 energy cells required outside R1")
            if self.outlet_backflow_policy!="reject" or self.r1_linear_tolerance!=1.e-5:
                raise ValueError("R1-specific boundary and solver controls require silane")
        ref=(self.collision_dataset_id,self.collision_dataset_version,
             self.collision_raw_sha256,self.collision_normalized_sha256)
        if any(ref) and not all(ref):raise ValueError("Pin the dataset ID, version and both digests")
        if (any(ref) or self.h2_plus_model=="explicit" or self.h2_plus_rate_scale!=1.) and self.chemistry_profile!="r1_physical":
            raise ValueError("H2+ and registered collision controls require r1_physical")
        if self.silyl_sticking>self.silyl_loss:raise ValueError("Require 0 <= s <= beta <= 1")
        if self.chemistry_profile=="reference" and (self.abstraction_rate!="arthur_miles" or self.silyl_sticking!=.09 or self.silyl_loss!=.26):
            raise ValueError("Silyl and abstraction parameters require r1_physical")
        if "SiH4" not in self.gas and (self.chemistry_profile!="reference" or self.inlet_bc!="total_species_flux" or self.deposition_wall!="wafer_and_chamber"):
            raise ValueError("R1 parameters require a silane project")
        if bool(self.film_hydrogen_fraction)!=(self.hydrogenated_density is not None):
            raise ValueError("Supply hydrogenated_density (kg/m3) with a nonzero atomic film H fraction")
        if (self.temperature_jump_mfp or self.electron_heat_fraction) and not self.gas_heat:
            raise ValueError("Thermal sensitivities require gas_heat")
        if self.chemistry_profile!="r1_physical" and (self.r1_signed_potential or self.r1_min_field_td!=.85 or self.neutral_transport=="maxwell_stefan" or
                self.silyl_non_growth_branch!="coverage_split" or self.film_hydrogen_fraction or
                self.electron_heat_fraction or self.temperature_jump_mfp or self.slip_length_mfp):
            raise ValueError("C4c sensitivities require r1_physical")
        if self.chemistry_profile=="r1_physical":
            if "neutral_transport" in self.model_fields_set and self.neutral_transport=="common":
                raise ValueError("r1_physical requires species-dependent neutral_transport")
            if "collision_profile" in self.model_fields_set and self.collision_profile!="distinct":
                raise ValueError("r1_physical requires collision_profile=distinct")
            if self.neutral_transport=="common":self.neutral_transport="chapman_enskog"
            self.collision_profile="distinct"
        if (self.neutral_transport!="common" or self.collision_profile!="reference") and "SiH4" not in self.gas:raise ValueError("CE transport requires R1")
        if self.sr_dissociation!="off" and "O2" not in self.gas:
            raise ValueError("SR sensitivity requires an oxygen plasma")
        if "SiH4" in self.gas and self.mode=="microwave":
            if (set(self.gas)-{"Ar","SiH4"} or self.ne_initial or self.bias_mode!="off" or self.rate_cache!="off"):
                raise ValueError("R1 requires a prescribed TM load with ne_initial=0 and no discharge")
        elif "SiH4" in self.gas:
            if self.energy_cells!=480 and not (self.energy_cells in (960,1920) and
                    self.h2_plus_model=="explicit"):
                raise ValueError("R1 uses 480 bins; explicit R1 also supports 960 or 1920")
            required=dict(ion_transport="drift_diffusion",conductivity_model="eedf",
                rate_cache="adaptive",electron_transport="eedf",gas_model="mixture",rate_model="local",
                vibration_model="off",linear_solver="direct",wave_refinements=0,fmg=False,nonlocal_broadening=0.,
                collision_frequency=0.,charge_iterations=5,wave_pressure=0.,rate_tg_grid=[],
                rate_fraction_grid=[],rate_dissociation_grid=[])
            if self.neutral_transport!="common":required["binary_diffusion"]=2.e-5
            if self.mode=="swp":required.pop("wave_pressure")
            controls=R1_CONTROLS|R1_TM_CONTROLS if self.mode=="swp" else R1_CONTROLS
            for key,value in required.items():
                if getattr(self,key)!=value:raise ValueError(f"R1 requires {key}={value!r}")
            for key,field in type(self).model_fields.items():
                if key not in controls and getattr(self,key)!=field.get_default(call_default_factory=True):
                    raise ValueError(f"R1 does not support changing {key}")
            if self.anderson>8:raise ValueError("R1 supports at most eight Anderson columns")
            if self.tolerance>4.e-7:raise ValueError("R1 tolerance must be <= 4e-7")
            if (set(self.gas)-{"Ar","SiH4"} or self.mode not in ("icp","swp") or self.bias_mode!="off" or
                    self.sheath_domain!="fixed" or self.eedf!="two_term" or self.secondary_emission or
                    self.coulomb!="off" or self.transport_model!="poisson" or self.charge_solver not in ("mixed","krylov")
                    or not self.flow_sccm or self.electron_samples or self.hybrid_iterations or self.microwave_power<=0):
                raise ValueError("R1 requires unbiased two-term ICP or SWP with screened ports and no secondary emission")
            self.electron_transport="eedf"
            self.rate_cache="adaptive"
            self.gas_model="mixture"
            self.rate_model="local"
        if self.n2_plus_closure=="two_group" and self.mode not in ("swp","icp","ccp"):
            raise ValueError("Two-group N2+ closure requires swp, icp or ccp")
        if self.arn_ions is not None and type(self.arn_ions) is not ArNIonRates:
            raise ValueError("The coupled reaction model accepts ArNIonRates only. Use screen_arn for neutral tracers")
        if self.arn_ions is not None and (self.cluster_ions!="n3_n4" or set(self.gas)!={"Ar","N2"}
                                         or min(self.gas.values())<=0):
            raise ValueError("arn_ions requires an Ar/N2 mixture with cluster_ions='n3_n4'")
        if self.cluster_ions=="off":
            for key,default in CLUSTER_DEFAULTS.items():
                if getattr(self,key)!=default:raise ValueError(f"{key} requires cluster_ions='n4' or 'n3_n4'")
        else:
            if self.cluster_ions=="ar2":
                if self.gas.get("Ar")!=1. or set(self.gas)-{"Ar","N2"} or any(
                    getattr(self,k)!=v for k,v in CLUSTER_DEFAULTS.items() if k!="cluster_ions"):
                    raise ValueError("cluster_ions='ar2' requires pure Ar without nitrogen reaction settings")
            elif "O2" in self.gas or "SiH4" in self.gas or self.gas.get("N2",0.)<=0:
                raise ValueError("cluster_ions requires an Ar/N2 or N2 plasma")
            if self.mode not in ("swp","icp","ccp"):
                raise ValueError("cluster_ions requires a swp, icp or ccp discharge")
            if self.hybrid_iterations:
                raise ValueError("Hybrid MCC feedback does not resolve cluster ions. Disable feedback for cluster_ions.")
        general=bool({"O2","He","H2"} & self.gas.keys())
        system="O2" if "O2" in self.gas else "H2" if "H2" in self.gas else "He/N2"
        if general and self.mode=="microwave":
            if (self.ne_initial or ("O2" in self.gas and "N2" in self.gas) or self.bias_mode!="off" or self.rate_cache!="off"):
                raise ValueError(f"{system} requires a prescribed TM load with ne_initial=0 for microwave mode")
        elif general:
            if "He" in self.gas and "N2" in self.gas and (
                    self.vibration_model!="off" or self.cluster_ions!="off" or self.negative_ion_temperature):
                raise ValueError("He/N2 uses reduced positive-ion chemistry without vibrational transport")
            if self.vv_heating:raise ValueError(f"{system} does not support changing vv_heating")
            for key,field in type(self).model_fields.items():
                if (key.startswith("n2_plus_") or key=="vib_ct_v4_rate") and getattr(self,key)!=field.default:
                    raise ValueError(f"{system} does not support changing {key}")
            if self.n2_predissociation!="legacy":
                raise ValueError(f"{system} does not support changing n2_predissociation")
            for key,default in PHASE2_DEFAULTS.items():
                if getattr(self,key)!=default:raise ValueError(f"{system} does not support changing {key}")
            self.electron_transport="eedf"
            if (self.mode not in ("icp","swp") or ("N2" in self.gas and "He" not in self.gas) or self.bias_mode!="off" or self.sheath_domain!="fixed"
                    or self.eedf!="two_term" or self.electron_samples or self.hybrid_iterations
                    or self.transport_model!="poisson" or self.charge_solver not in ("mixed","krylov")
                    or self.ion_transport=="momentum" or self.microwave_power<=0):
                raise ValueError(f"{system} requires unbiased two-term ICP or SWP with Poisson SG, mixed or krylov")
            if self.mode=="swp" and (self.wave_response!="linear" or self.wave_refinements
                    or self.ion_samples or self.electron_wave_refinements or self.conductivity_model!="eedf"
                    or self.nonlocal_broadening or self.collision_frequency or self.ne_initial<=0.):
                raise ValueError(f"{system} requires linear single-mesh SWP with EEDF conductivity, positive seed and no trajectories")
            self.rate_cache="adaptive"
            self.rate_model="local"
            self.gas_model="mixture"
        if self.rate_cache=="adaptive":
            if self.mode not in ("swp","icp","ccp") or self.eedf!="two_term" or self.electron_samples or self.hybrid_iterations:
                raise ValueError("Adaptive cache requires a two-term 2D discharge without electron MCC")
            if self.rate_tg_grid or self.rate_fraction_grid or self.rate_dissociation_grid or self.vibration_grid:
                raise ValueError("Fixed grid overrides are not used by the adaptive cache")
        if self.pressure_poles and self.wave_pressure!=3.:
            raise ValueError("Use wave_pressure=3 for the kinetic pressure closure")
        if self.wave_refinements and self.mode not in ("swp","microwave"):
            raise ValueError("Separate electromagnetic meshes require SWP or microwave mode")
        if self.wave_pressure_levels and (not self.wave_pressure or self.wave_pressure_levels>self.wave_refinements):
            raise ValueError("wave_pressure_levels requires positive wave_pressure and may not exceed wave_refinements")
        if self.wave_pressure and self.mode not in ("swp","microwave"):
            raise ValueError("Longitudinal pressure is defined only for SWP and TM waves")
        if self.microwave_reference!="incident" and self.mode not in ("microwave","swp"):
            raise ValueError("Net or plasma microwave power requires the axisymmetric TM solver")
        if self.rf_samples<4*self.rf_harmonics:
            raise ValueError("At least four phase samples per highest RF harmonic required")
        if self.ion_transport=="momentum" and (self.transport_model!="poisson" or self.mode not in ("swp","icp","ccp","rf_fluid")):
            raise ValueError("Ion momentum requires coupled Poisson transport")
        if self.n2_predissociation!="legacy" and self.hybrid_iterations:
            raise ValueError("Hybrid MCC feedback uses residual dissociation only. Disable feedback for non-legacy n2_predissociation.")
        if self.ar_newton and not (
                self.mode=="icp" and self.gas.get("Ar")==1. and self.bias_mode=="off" and
                self.ar_resonance_model=="two_state" and self.n_excited_model=="off" and
                self.transport_model=="poisson" and self.ion_transport=="drift_diffusion" and
                self.rate_cache=="off" and not self.gas_heat and self.gas_model=="reservoir" and
                self.vibration_model=="off" and self.cluster_ions=="off" and
                self.sheath_domain=="fixed" and not self.hybrid_iterations and self.max_iterations>=42):
            raise ValueError("ar_newton requires an unbiased isothermal pure Ar ICP with two_state Ar, "
                "fixed sheath, reservoir, tabulated rates, no vibration or clusters, Poisson drift-diffusion "
                "and max_iterations >= 42")
        active=[k for k,d in PHASE2_DEFAULTS.items() if getattr(self,k)!=d]
        if active:
            if self.hybrid_iterations:
                raise ValueError(f"Hybrid MCC feedback does not resolve excited states. Disable feedback for {active[0]}.")
            if self.mode not in ("swp","icp","ccp"):
                raise ValueError(f"{active[0]} requires a swp, icp or ccp discharge")
            if self.ar_trapping_mode!="continuous" and self.ar_resonance_model!="two_state":
                raise ValueError("ar_trapping_mode requires ar_resonance_model='two_state'")
        if self.vv_heating and self.vibration_model!="transport":
            raise ValueError("vv_heating requires vibration_model='transport'")
        if self.vibration_model=="transport":
            if self.mode not in ("swp","icp","ccp") or self.gas.get("N2",0.)<=0:
                raise ValueError("N2 vibration transport requires N2 in a SWP, ICP or CCP discharge")
            if self.hybrid_iterations:
                raise ValueError("Electron MCC feedback currently uses v=0 targets. Disable feedback for vibrational transport.")
            if len(self.vibration_grid)==1:raise ValueError("Need at least two vibrational temperatures")
        if (self.rate_model=="local" or self.gas_model=="mixture") and self.mode not in ("swp","icp","ccp"):
            raise ValueError("Local gas tables and element transport require a SWP, ICP or CCP discharge")
        for grid in (self.vibration_grid,self.rate_tg_grid,self.rate_fraction_grid,self.rate_dissociation_grid):
            if any(a>=b for a,b in zip(grid,grid[1:])):raise ValueError("Rate grids must be strictly increasing")
        if self.coulomb!="off" and (self.eedf!="two_term" or self.mode not in ("swp","icp","ccp")):
            raise ValueError("Coulomb collisions require a two-term SWP, ICP or CCP model")
        if max(math.hypot(*self.matching_inner),math.hypot(*self.matching_outer))>=1:
            raise ValueError("Matching network must be passive")
        if abs(sum(self.gas.values())-1)>1e-9:
            raise ValueError("Gas mole fractions must sum to 1")
        if self.mode in ("swp","icp","ccp","dc_glow") and self.ne_initial==0:
            raise ValueError("A positive electron seed is required for a discharge")
        if self.bias_mode=="current" and self.mode!="rf_fluid":
            raise ValueError("Current density control requires rf_fluid")
        if self.mode=="rf_fluid":
            if self.rf_electron_model=="project" and self.rf_closure_density:
                raise ValueError("Tail continuation requires a pressure-moment transport model")
            if self.rf_discretization!="sg" and self.rf_energy_floor:
                raise ValueError("Mean energy regularization requires finite volumes")
            if self.rf_electron_model!="project" and self.gas_temperature!=300.:
                raise ValueError("Becker electron tables require 300 K Ar")
            if self.rf_discretization!="sg" and (self.rf_electron_model!="project" or self.ion_transport=="momentum"):
                raise ValueError("Becker coefficients and ion inertia require finite volumes")
            if self.gas.get("Ar",0)!=1 or self.ne_initial<=0:
                raise ValueError("Planar RF fluid requires pure argon and a positive seed")
            if self.bias_mode=="off" or self.bias_voltage<=0 or (self.bias_mode=="power" and self.bias_power<=0):
                raise ValueError("RF fluid needs a positive RF voltage or power with a voltage estimate")
            if self.rf_samples*(self.rf_cells+1)>2200000:
                raise ValueError("Too many space-time samples")
            if self.rf_series_inductance or self.rf_series_resistance:
                raise ValueError("The planar RF solver supports a series capacitor only")
        if self.mode=="pic":
            if self.gas.get("Ar",0)!=1 or self.ne_initial<=0:
                raise ValueError("Planar PIC requires pure argon and a positive seed")
            if self.bias_mode!="voltage":
                raise ValueError("PIC requires voltage drive")
            if self.pic_particles>self.pic_limit or self.pic_average>self.pic_cycles:
                raise ValueError("Check PIC particle and sampling limits")
            if self.pic_steps%self.pic_ion_stride or self.pic_steps%self.pic_phases:
                raise ValueError("PIC steps must be multiples of stride and phase bins")
        if self.electron_wave_refinements and (self.mode!="swp" or self.wave_refinements+self.electron_wave_refinements>8):
            raise ValueError("Trajectory-only wave refinement requires SWP and at most eight combined levels")
        if self.electron_samples and self.electron_field=="edge" and self.mode!="swp":
            raise ValueError("Edge recovery requires a TM chamber in SWP mode")
        if self.hybrid_iterations and (self.electron_samples<256 or self.mode not in ("swp","icp","ccp")):
            raise ValueError("Hybrid feedback requires at least 256 electron samples and an RF discharge")
        if self.mode=="ccp" and self.bias_mode=="off":
            raise ValueError("CCP requires an active RF source")
        if (self.port_model=="tem" or self.mode=="edge") and (self.inner_mode or self.outer_mode):
            raise ValueError("Higher orders require a modal microwave port")
        if self.mode=="edge" and self.inner_power_fraction not in (0,1):
            raise ValueError("Use one incident TEM port in the edge-element reference solve")
        return self

def default_materials():
    return [Material(name="Plasma"),Material(name="Quartz",epsilon_r=3.78,loss_tangent=.0002),
            Material(name="Vacuum"),Material(name="Coil",source=1e6)]

class Model(Strict):
    schema_version: Literal[1] = 1
    name: str = Field(default="SWP · 300 mm",min_length=1,max_length=100)
    geometry: Shape = Field(default_factory=Shape)
    mesh: MeshControl = Field(default_factory=MeshControl)
    parameters: Controls = Field(default_factory=Controls)
    materials: list[Material] = Field(default_factory=default_materials,min_length=1,max_length=256)
    mechanism: Mechanism = Field(default_factory=Mechanism)
    chemistry: str = Field(default="iaa-2023",pattern=KEY_PATTERN)
    physics: PhysicsSelection | None = Field(default=None, exclude_if=lambda x: x is None)

    @model_validator(mode="after")
    def consistent(self):
        g,p=self.geometry,self.parameters
        if {"O2","He","H2"} & p.gas.keys() and g.template!=("icp_300mm" if p.mode=="icp" else "swp_300mm"):
            raise ValueError("O2 requires the matching built-in ICP or SWP geometry" if "O2" in p.gas else
                             "Helium and hydrogen discharges require the built-in SWP geometry")
        if "SiH4" in p.gas and g.template!=("icp_300mm" if p.mode=="icp" else "swp_300mm"):
            raise ValueError("R1 requires the corresponding built-in ICP or SWP geometry")
        if ({"O2","He","H2","SiH4"} & p.gas.keys()) and (g.regions or g.boundaries or g.powered_ring_width
                              or g.sheath_height or self.chemistry!="iaa-2023" or self.mechanism!=Mechanism()):
            raise ValueError("GeneralPlasma requires built-in geometry and the default mechanism")
        if g.template=="circular" and (p.port_model!="modal" or p.mode!="microwave"):
            raise ValueError("Circular waveguide needs the modal microwave solver")
        if p.mode in ("pic","rf_fluid") and (g.template!="parallel_plate" or g.regions or g.boundaries):
            raise ValueError("PIC and RF fluid use the unmodified plane-parallel slab geometry")
        if g.powered_ring_width and p.mode=="dc_glow":raise ValueError("The powered ring model is for RF electrodes")
        if g.sheath_height>0 or p.sheath_domain!="fixed":
            if (p.mode not in ("swp","icp","ccp") and not (p.mode=="microwave" and p.sheath_domain=="fixed" and g.template=="swp_300mm")) or g.template not in ("swp_300mm","icp_300mm","ccp_300mm"):
                raise ValueError("A displaced sheath requires a SWP, ICP or CCP chamber")
            if g.sheath_height>=g.gap or 0<g.sheath_height<1.e-7:
                raise ValueError("The displaced wafer sheath does not fit in this gap")
            if g.sheath_material>=len(self.materials):
                raise ValueError("Missing depleted sheath material")
            layer=self.materials[g.sheath_material]
            if layer.epsilon_r!=1 or layer.loss_tangent or layer.conductivity or layer.source or layer.mu_r!=1:
                raise ValueError("A charge-depleted layer requires a passive vacuum material")
        if p.coil_resistance or p.matching_resistance or p.icp_power_plane!="generator":
            if p.mode!="icp" or g.template!="icp_300mm" or g.regions:
                raise ValueError("ICP power planes and series resistances require the unmodified ICP coil geometry")
            if len(self.materials)<4 or not self.materials[3].source or any(m.source for m in self.materials[:3]):
                raise ValueError("ICP losses require one series winding with a uniform impressed current")
            if p.coil_resistance and self.materials[3].conductivity:
                raise ValueError("Do not double count winding resistance and distributed coil conductivity")
        for key,names in PHASE2_TRACERS.items():
            if getattr(p,key)==PHASE2_DEFAULTS[key]:continue
            if self.chemistry.partition("~")[0]!="iaa-2023":
                raise ValueError(f"{key} requires iaa-2023 collision data")
            missing=set(names)-{t.name for t in self.mechanism.tracers}
            if missing:
                raise ValueError(f"{key}={getattr(p,key)!r} requires tracers {sorted(missing)}; "
                                 "use network.ar_n2_mechanism(ar_resonance=True, n_excited=True)")
        if p.ar_newton and (not self.mechanism.enabled or
                {t.name for t in self.mechanism.tracers}-{"Ar_res4","Ar_res2","N2_B","N2_C"}):
            raise ValueError("ar_newton supports the active pure Ar resonance mechanism only")
        if p.edge_exclusion>=g.wafer_radius:
            raise ValueError("Edge exclusion removes the entire wafer")
        if any(x.material>=len(self.materials) for x in g.regions):
            raise ValueError("Unknown material index")
        if g.template in ("icp_300mm","swp_300mm") and len(self.materials)<(4 if g.template=="icp_300mm" else 3):
            raise ValueError("Missing template materials")
        return self

    @classmethod
    def template(cls,name="swp_300mm"):
        from .templates import build_template_dict
        return cls.model_validate(build_template_dict(cls().model_dump(),name))

    @property
    def discharge(self):
        return self.parameters.mode in ("swp","icp","ccp","dc_glow","pic","rf_fluid")

    def kinetic_options(self):
        """Resolve validated defaults by physical closure, independent of geometry."""
        p=self.parameters
        compatible=(p.mode=="swp" and p.gas.get("N2",0.)>0. and self.chemistry=="iaa-2023" and
                    p.rate_cache=="off" and p.eedf=="two_term" and not p.hybrid_iterations and
                    # Reversing the rotational exchange alone must leave
                    # the table and triplet method unchanged on either grid.
                    p.kinetic_grid=="uniform" and cold_limit(60./p.energy_cells)<.058 and
                    (p.vibration_model=="off" or (p.vibration_vdf=="two_moment" and p.coulomb=="off")))
        # An explicit choice opts out of automatic pairing. This keeps
        # one-factor ablations independent when the other option is omitted.
        pair=compatible and p.cold_rates=="auto" and p.triplet_solver=="auto"
        cold=("extended" if pair else "legacy") if p.cold_rates=="auto" else p.cold_rates
        triplet=("coupled" if pair else "scalar") if p.triplet_solver=="auto" else p.triplet_solver
        return dict(cold_rates=cold,triplet_solver=triplet,kinetic_grid=p.kinetic_grid,n2_rotation=p.n2_rotation)

    def rotation_pair(self):
        """Cold-start controls for an isolated F/R comparison on the selected grid."""
        p=self.parameters
        if (p.mode not in ("swp","icp","ccp") or not set(p.gas)<={"Ar","N2"} or
                p.hybrid_iterations):
            raise ValueError("Rotation comparison requires an Ar/N2 discharge without hybrid MCC")
        # Resolve auto exactly once. Keep explicit numeric choices, VDF,
        # heat routing inputs, grid, drive and tolerances identical.
        base=self.kinetic_options()
        return tuple(changed(self,dict(base,n2_rotation=mode)) for mode in ("forward_only","reversible"))

    def frozen_kinetics(self):
        """Pin effective settings in SWP checkpoints and saved results."""
        if self.parameters.mode!="swp" or "SiH4" in self.parameters.gas:return self
        return self.model_copy(update={"parameters":self.parameters.model_copy(update=self.kinetic_options())})

    def native(self):
        p=self.parameters
        vals={k:float(v) for k,v in p.model_dump().items() if isinstance(v,(float,int))}
        vals.update(frequency=p.magnetic_frequency if p.mode=="magnetic" else p.microwave_frequency,
                    power=0 if p.mode=="magnetic" else p.microwave_power,phase=math.radians(p.phase_deg),
                    wall_sigma=p.wall_conductivity,dc=float(p.mode=="conduction"),
                    drive=int(p.inner_power_fraction==0),amg=float(p.linear_solver=="amg"),
                    fraction_n2=p.gas.get("N2",0.),bias_type={"off":0,"power":1,"voltage":2,"current":3}[p.bias_mode],
                    discharge={"swp":1,"icp":2,"ccp":3,"dc_glow":4}.get(p.mode,0),
                    wafer_radius=self.geometry.wafer_radius,gap=self.geometry.gap,sheath_height=self.geometry.sheath_height)
        if p.mode=="icp":
            vals["icp_plane"]={"generator":0,"coil":1,"absorbed":2}[p.icp_power_plane]
            if self.geometry.template=="icp_300mm":
                vals["coil_area"]=self.geometry.coil_width*self.geometry.coil_height
        if p.rate_cache=="adaptive":
            vals.update(cache_local=float(p.rate_model=="local"),cache_coulomb=float(p.coulomb!="off"))
        vals["pressure_schur"]=float(p.pressure_solver=="schur")
        vals["wave_max_nodes"]=self.mesh.max_nodes
        vals["radial_basis"]=float(p.tm_basis=="radial" or p.tm_basis=="auto" and p.wave_pressure>0.)
        vals["power_reference"]={"incident":0,"net":1,"absorbed":2}[p.microwave_reference]
        vals["pic_symmetric"]=float(p.pic_splitting=="centered")
        vals["continuous_e"]=float(p.electron_field=="continuous")
        vals["edge_e"]=float(p.electron_field=="edge")
        vals["gas_mu"]=self.materials[0].mu_r
        vals["transport_adaptive"]=float(p.transport_adaptive if p.transport_adaptive is not None else
            p.mode=="swp" and p.rate_model=="local" and p.vibration_model!="transport")
        vals["rf_field_adaptive"]=float(p.rf_field_mode=="adaptive")
        if p.rf_field_mode=="exact":vals["rf_field_tolerance"]=0.
        vals["rf_field"]=float(p.rf_bulk_model=="distributed")
        vals["collisional_sheath"]=float(p.sheath_model!="collisionless")
        vals["periodic_ions"]=float(p.sheath_model=="periodic_ions")
        vals["glow_lfa"]=float(p.mode=="dc_glow" and p.dc_model=="local_field")
        vals["townsend_fit"]=float(p.dc_ionization=="townsend")
        vals["surface_eigen"]=float(p.mode=="surface_mode")
        vals["ordering_nd"]=float(p.ordering=="nd")
        vals["ordering_auto"]=float(p.ordering=="auto")
        vals["compute_gpu"]=1. if p.compute_device=="gpu" else (-1. if p.compute_device=="cpu" else 0.)
        vals["charge_reuse"]=float(p.charge_solver!="direct")
        vals["charge_mixed"]=float(p.charge_solver in ("mixed","schur_amg"))
        vals["schur_amg"]=float(p.charge_solver=="schur_amg")
        vals["ion_momentum"]=float(p.ion_transport=="momentum")
        vals["space_charge"]=float(p.transport_model=="poisson")
        vals["swarm_transport"]=float(p.electron_transport=="eedf" and p.collision_frequency==0)
        vals["eedf_conductivity"]=float(p.conductivity_model=="eedf" and p.collision_frequency==0)
        vals["vibration"]=float(p.vibration_model=="transport")
        if p.vibration_vdf=="two_moment":vals["two_moment_vdf"]=1.
        vals["vv_heating"]=float(p.vv_heating)
        vals["vib_charge"]=float(p.vibration_charge_transfer=="level")
        vals["n2_plus_two_group"]=float(p.n2_plus_closure=="two_group")
        # Phase 4 native cluster-ion switches only when active (legacy inputs unchanged).
        for key in CLUSTER_DEFAULTS:vals.pop(key,None)
        if p.cluster_ions!="off":
            vals.update(cluster_ions=float(CLUSTER_NATIVE[p.cluster_ions]),n4_ar_efficiency=p.n4_ar_efficiency,
                        n4_b4=p.n4_b4,n4_breakup_law=float(p.n4_breakup_law=="thorsteinsson_r29"))
        if p.arn_ions is not None or p.cluster_ions=="ar2":
            # Same charge block and Ar2+ position throughout transport,
            # restarts and trajectories. In pure Ar all N rows stay zero.
            inputs=(p.arn_ions or ArNIonRates()).model_dump(exclude_none=True)
            vals.update(arn_ions=1.,arn_momentum_m2=inputs.pop("momentum_m2"),**inputs)
        # Phase 2A/2B native switches only when active (legacy inputs unchanged).
        if p.ar_resonance_model=="two_state":
            vals.update(ar_res_two_state=1.,chamber_radius=self.geometry.radius,
                        ar_trapping={"continuous":0,"thin":1,"asymptotic":2}[p.ar_trapping_mode])
        if p.n_excited_model=="state_resolved":
            vals["n_exc_resolved"]=1.
        for key in ("n2_plus_k_rc","n2_plus_k_rh","n2_plus_k_hc","n2_plus_k_ch_eff",
                    "n2_plus_k_hc_ar","n2_plus_beta_f","n2_plus_beta_e_offset"):
            vals[key]=getattr(p,key)
        vals["reactive_mixture"]=float(p.gas_model=="mixture")
        vals["modal_port"]=float(p.port_model=="modal")
        vals.update(matching={"off":0,"automatic":1,"fixed":2}[p.matching],
                    rho1r=p.matching_inner[0],rho1i=p.matching_inner[1],
                    rho2r=p.matching_outer[0],rho2i=p.matching_outer[1])
        options=self.kinetic_options()
        if options["triplet_solver"]=="coupled":vals["triplet_coupled"]=1.
        if p.n2_rotation=="reversible":vals["rotation_reversible"]=1.
        # A refined RF trajectory can still converge after a long plateau.
        # Do not restart either rotational model on a different path there.
        vals["n2_rotation_restart"]=float(p.n2_rotation_restart and p.kinetic_grid=="uniform"
                                          and options["cold_rates"]=="extended")
        if options["cold_rates"]=="extended":vals["extended_rates"]=1.
        vals.update(self.mechanism.controls(p))
        return vals

AR_N2_LEVELS = ("validated", "full", "high_pressure")


def ar_n2_physics(level="validated", **overrides):
    """Return ``Project.set_parameters`` changes for the Ar/N2 physical preset.

    level="validated" (Waves 1-2): N2(X,v) transport, iaa_full predissociation,
    two-group N2+ closure, v>=4 charge transfer 1e-16 m^3/s and
    network.ar_n2_mechanism(fix_n_plus=True, ar_bc_split=True,
    pooling_heat="pintassilgo_2017").
    level="full" (Waves 1-3) adds two-state Ar(4s) with continuous trapping,
    state-resolved N(2D,2P)/N2(a'), V-V gas heating and the matching
    ar_resonance/n_excited tracers.
    level="high_pressure" (Phase 4, opt-in for 60 Pa-3 Torr Ar/N2) extends
    "full" with native N3+/N4+ cluster ions and the two-moment V4 VDF.

    ``overrides`` (any set_parameters key, including ``mechanism``) are applied
    last. Nothing here alters the Model()/Mechanism() defaults; incompatible
    projects (O2, SiH4, no N2 for vibrational transport) are rejected by the
    regular Model validators when the changes are applied.
    """
    from .network import ar_n2_mechanism
    if level not in AR_N2_LEVELS:
        raise ValueError(f"level must be one of {AR_N2_LEVELS}")
    mech = dict(fix_n_plus=True, ar_bc_split=True, pooling_heat="pintassilgo_2017")
    params = dict(vibration_model="transport", n2_predissociation="iaa_full",
                  n2_plus_closure="two_group", vib_ct_v4_rate=1.0e-16)
    # Explicit resets: downgrading full -> validated never leaves stale flags.
    params.update(cold_rates="auto",kinetic_grid="uniform",n2_rotation="forward_only",triplet_solver="auto",n2_rotation_restart=True)
    params.update(ar_resonance_model="off", ar_trapping_mode="continuous", n_excited_model="off",ar_newton=False,
                  vv_heating=False, vibration_vdf="boltzmann", vibration_pumping="low", vibration_products=False,
                  vv_rate_model="ssh_suppressed", **CLUSTER_DEFAULTS)
    if level in ("full", "high_pressure"):
        mech.update(ar_resonance=True, n_excited=True)
        params.update(ar_resonance_model="two_state", ar_trapping_mode="continuous",
                      n_excited_model="state_resolved", vv_heating=True)
    if level == "high_pressure":
        params.update(cluster_ions="n3_n4", vibration_vdf="two_moment")
    params["mechanism"] = ar_n2_mechanism(**mech)
    known = set(Controls.model_fields) | set(Shape.model_fields) | set(MeshControl.model_fields)
    for key in overrides:
        if key not in known and key not in ("mechanism", "chemistry", "materials") and not key.startswith(
                ("gas.", "mechanism.", "arn_ions.", "rings.", "slot_radii.", "feed_radii.")):
            raise ValueError(f"Unknown parameter: {key}")
    params.update(overrides)
    return params


UNITS = {
    "frequency":{"Hz":1,"kHz":1e3,"MHz":1e6,"GHz":1e9},
    "power":{"W":1,"kW":1e3,"mW":1e-3},
    "voltage":{"V":1,"kV":1e3},
    "length":{"m":1,"cm":1e-2,"mm":1e-3,"um":1e-6,"µm":1e-6},
    "inductance":{"H":1,"mH":1e-3,"uH":1e-6,"µH":1e-6,"nH":1e-9},
    "capacitance":{"F":1,"nF":1e-9,"pF":1e-12,"uF":1e-6,"µF":1e-6},
    "resistance":{"ohm":1,"Ω":1,"kΩ":1e3,"kohm":1e3},
    "pressure":{"Pa":1,"kPa":1e3,"Torr":133.322368421,"mTorr":.133322368421},
    "temperature":{"K":1},
    "sccm":{"sccm":1,"slm":1000},
    "deg":{"deg":1,"°":1},
    "te_initial":{"eV":1},"rf_secondary_energy":{"eV":1},"electron_max_ev":{"eV":1},"h2_energy_max_ev":{"eV":1},
    "time":{"s":1.,"ms":.001,"us":1e-6,"µs":1e-6,"ns":1e-9,"ps":1e-12},
    "rf_current_density":{"A/m^2":1,"A/m²":1,"mA/cm^2":10},
    "rf_background_energy":{"eV":1},
    "rf_closure_energy":{"eV":1},
    "rf_closure_density":{"m^-3":1,"m⁻³":1,"1/m3":1},
    "rf_absolute_tolerance":{"A/m2":1,"A/m²":1},
    "ne_initial":{"m^-3":1,"cm^-3":1e6}
}

def quantity(key,value):
    if not isinstance(value,str):return value
    m=re.fullmatch(r"\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*",value)
    if not m:return value
    num,unit=m.groups()
    if not unit:return float(num)
    dim="length" if key in Shape.model_fields or key in ("size","edge_exclusion","wafer_spacing","interface_spacing") else key
    if key=="electron_max_dt":dim="time"
    if key=="electron_smoothing":dim="length"
    if dim not in UNITS:dim=key.split("_")[-1]
    if unit not in UNITS.get(dim,{}):
        raise ValueError(f"Unexpected unit {unit!r} for {key}")
    return float(num)*UNITS[dim][unit]

def changed(model: Model, params):
    data=model.model_dump()
    if "arn_ions" in params:
        # Apply dotted CLI overrides to a local copy of a complete rate
        # record, including the None reset supplied by a physical preset.
        rates=params["arn_ions"]
        if rates is not None:
            rates=ArNIonRates.model_validate(rates).model_dump()
        data["parameters"]["arn_ions"]=rates
    if params.get("wave_response")=="linear":
        data["parameters"].pop("wave_harmonics",None)
    # The adaptive ignition seed disables vibration transport. Drop the
    # inherited closure only when no explicit VDF was requested.
    if params.get("vibration_model")=="off" and "vibration_vdf" not in params:
        data["parameters"].pop("vibration_vdf",None)
    if params.get("vibration_model")=="off" or params.get("vibration_vdf")=="boltzmann":
        data["parameters"].pop("vibration_pumping",None)
        data["parameters"].pop("vibration_products",None)
    if params.get("chemistry_profile",model.parameters.chemistry_profile)=="r1_physical":
        for key,expected in (("neutral_transport","chapman_enskog"),("collision_profile","distinct")):
            if key=="neutral_transport" and params.get(key)=="maxwell_stefan":continue
            if key in params and params[key]!=expected:raise ValueError(f"r1_physical requires {key}={expected}")
    if "SiH4" in model.parameters.gas and "binary_diffusion" in params and (
        params.get("neutral_transport",model.parameters.neutral_transport)!="common" or
        params.get("chemistry_profile",model.parameters.chemistry_profile)=="r1_physical"):
        raise ValueError("binary_diffusion is inactive under Chapman-Enskog")
    for key,value in params.items():
        if key=="arn_ions":continue
        if key.startswith("arn_ions."):
            rate=key.partition(".")[2]
            if rate not in ArNIonRates.model_fields:
                raise ValueError("Unknown Ar-N ion rate: "+rate)
            if data["parameters"].get("arn_ions") is None:data["parameters"]["arn_ions"]={}
            data["parameters"]["arn_ions"][rate]=quantity(rate,value)
            continue
        if key in ("collision_dataset_id","collision_dataset_version","collision_raw_sha256","collision_normalized_sha256","gamma_O","negative_ion_temperature","sr_dissociation"):
            data["parameters"][key]=value
            continue
        if key in ("gas.N2","gas.Ar","gas.O2","gas.He","gas.H2","gas.SiH4"):
            species=key.split(".")[1]
            x=quantity("mole_fraction",value)
            if not isinstance(x,(float,int)):raise ValueError("Invalid mole fraction")
            other=next((k for k in ("SiH4","O2","H2") if k in data["parameters"]["gas"]),"N2")
            diluent="He" if "He" in data["parameters"]["gas"] else "Ar"
            if species in ("Ar","He") and species!=diluent:
                raise ValueError("Set the complete gas composition to change diluents")
            data["parameters"]["gas"]={species:x,other if species==diluent else diluent:1.-x}
            continue
        if key.startswith("mechanism."):
            path=key.split(".")[1:]
            dest=data["mechanism"]
            for member in path[:-1]:
                if not isinstance(dest,dict) or member not in dest:raise ValueError("Unknown parameter: "+key)
                dest=dest[member]
            if not isinstance(dest,dict) or not path[-1]:raise ValueError("Unknown parameter: "+key)
            dest[path[-1]]=quantity(path[-1],value)
            continue
        if "." in key and key.split(".")[0] in ("rings","slot_radii","feed_radii"):
            name,index=key.split(".",1)
            seq=list(data["geometry"][name])
            if not index.isdecimal() or int(index)>=len(seq):raise ValueError("Unknown ring index")
            seq[int(index)]=quantity(name,value)
            data["geometry"][name]=seq
            continue
        if key in ('chemistry','mechanism','materials'):
            data[key]=value.model_dump() if isinstance(value,BaseModel) else value
            continue
        if key in Controls.model_fields: section="parameters"
        elif key in Shape.model_fields: section="geometry"
        elif key in MeshControl.model_fields: section="mesh"
        else: raise ValueError(f"Unknown parameter: {key}")
        if key in ("feed_radii","slot_radii","rings"):
            value=[quantity(key,v) for v in value]
        data[section][key]=quantity(key,value)
    return Model.model_validate(data)
