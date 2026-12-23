"""Domain diagnostics, status summaries, and certification helpers for MCP / REST."""
from __future__ import annotations

import math
import os
import re

KEY_STATS=(
    "incident","absorbed","reflected","efficiency","net_power","ne_avg","Te_volume_average","Tg_max","dc_bias",
    "bias_power","bias_voltage_fundamental","sheath_width","ion_mean_ev","ion_mean_angle_deg","surface_density",
    "resonance_hz","current","electric_energy","magnetic_energy","ring_ion_fraction","em_error","energy_error",
    "worst_power_error","rf_balance_error","particle_error","poisson_error","current_divergence","iterations",
    "residual","s11_re","s11_im","device_s11_re","device_s11_im","terminal_power","supply_power",
    "vibration_escape_s","vibration_N_source_s","vibration_N2_loss_s","vibration_N_share","vibration_diss_W",
    "vibration_pump_lo_W","vibration_pump_hi_W","vibration_lo_error","vibration_hi_error",
    "nonlinear_heat_residual","nonlinear_peak_modulation","nonlinear_passes","nonlinear_discarded",
    "nonlinear_heat_shift","nonlinear_coarse_fraction","nonlinear_absorbed_W",
    "nonlinear_harmonic_outgoing_W","fundamental_outgoing_W","harmonic_coarse_fraction",
    "nonlinear_absorbed_residual","harmonic_work_error","argon_evaluations","argon_map_calls","argon_newton_steps",
    "arn_balance_error","ArN_plus_wafer_flux_fraction","ArN2_plus_wafer_flux_fraction","Ar2_plus_wafer_flux_fraction",
    "penning_s","penning_electron_source_fraction","omitted_dimer_ratio","tm_fraction",
    "H2_excited_fraction","negative_balance_error","R_att_s","R_det_s","R_mutual_s",
    "wave_modulation_max","pressure_coarse_fraction","phase_mixing_W","pressure_redistribution_W",
)
# GeneralPlasma (electronegative Ar/O2 ICP) and C2 EEDF moment cache metrics,
# reported in 'stats' and grouped in 'diagnostics' whenever a result has them.
ELECTRONEGATIVE_STATS=("alpha_0","alpha_inventory","alpha_local_avg","alpha_s","alpha_s_max","front_position","front_detected")
C2_STATS=("witness_error","witness_mobility_error","witness_diffusion_error","witness_conductivity_error","witness_major_error","witness_loss_error","witness_growth_error","witness_trace_error","moment_reconstruction_error","eedf_norm_error","c2_peak_bytes","witness_checks","witness_regions")
CURRENT_STATS=("ground_current_A","dielectric_current_A","positive_current_A","wall_O2_recombined_s")
# Self-consistent SiH4/Ar ICP PECVD (CoupledDriver, C4a-2): deposition, Si
# element ledger and conservation metrics.
PECVD_STATS=(
    "deposition_A_min","deposition_cv","Si_utilization","Si_feed_error","Si_ledger_error","mass_error",
    "element_error","site_error","promotions","unassigned_energy_W",
    # C4b-2 / C4b-2.1 scalar ledger, port and flow statistics (every CoupledDriver result has them).
    "Si_nominal_deviation","feed_flux_mismatch","Si_gross_in_s","Si_backflow_s","inlet_kg_s","backflow_kg_s",
    "inlet_forward","inlet_reverse","exhaust_forward","exhaust_reverse","inlet_backflow","outlet_backflow",
    "gas_re","flow_mass_error","Kn_inlet_max","element_local_error",
)
KEY_STATS+=ELECTRONEGATIVE_STATS+C2_STATS+CURRENT_STATS+PECVD_STATS
# Radial wafer series: particle fluxes and general surface series such as
# deposition_rate, Si_atoms_m2_s and theta_* coverages (C4). ring_* copies
# belong to the powered ring; history_* are iteration histories; link_*,
# port_*, inlet_* and exhaust_* are C4b-2.1 transport-graph / port series.
WAFER_SUFFIX=("_flux","_rate","_recombined","_thickness","_yield","_m2_s")
WAFER_PREFIX=("theta_",)
WAFER_SKIP=("ring_","history_","link_","port_","inlet_","exhaust_")
# Mandatory per-result decision block of every PECVD (CoupledDriver) response.
DECISION_FLAGS=("stationary_residual_passed","element_balance_passed","strict_utilization_passed",
                "utilization_bound_resolved","operating_point_valid")
# Stage 0 five-stage decision of a CoupledDriver result (silane.decisions): numerical
# certificate, boundary contract, research/sensitivity settings, model applicability
# and the strict recommendation gate. Each stage is reported on its own.
STAGE_KEYS=("numerical_certified","boundary_valid","research_only","within_model_applicability","recommendation_eligible")
DECISION_KEYS=("numerical_certified",*DECISION_FLAGS,"boundary_valid","research_only","within_model_applicability",
               "physics_validated","recommendation_eligible","comparison_level","blocking_reasons","model_limitations",
               "certification_status_summary","witness_unavailable","rate_cache_accuracy")
CERTIFICATION_STATES=("passed","failed","not_evaluated","error")
# What a decision / assessment block of efem_inspect_result is based on.
VERIFICATION_SCOPES=("stored_summary","content_hash_verified","full_certificate_recomputed")
POLICY_NOTE=("strict_design_only (server flag --strict-design-only) only restricts WHICH variables efem_optimize may vary "
             "(design and operating classes; numerical, evaluation and calibration variables are refused). It is not a "
             "quality judgement of any result. recommendation_eligible is a per-result / per-design gate that requires "
             "design_eligible (numerical convergence and conservation), within_model_applicability (e.g. no "
             "oxygen_transport or electronegative_edge caution), mesh_verified, branch_checked with a unique solution and "
             "experimental validation. Neither implies the other.")
# Rough GeneralPlasma (Ar/O2 ICP) cost measured on the Phase 2B-3B host
# (AVX2, 1 worker): (nodes, seconds, peak RSS MiB).
GENERAL_PLASMA_CALIBRATION=((4100,5.4,115),(15400,30.,246),(38700,100.,542))
# Self-consistent SiH4/Ar ICP PECVD (CoupledDriver, icp_sih4_ar) measured in
# Phase 2B-4A2 (1 worker, including the two-stage witness continuation):
# (nodes, seconds, peak RSS MiB).
COUPLED_DRIVER_CALIBRATION=((3460,14.0,133),(14768,46.2,335),(39861,132.9,823))
# Bounded surface quadrature summary (efem_inspect_result include=["deposition"]).
SURFACE_QUANTITIES=("deposition_rate","theta_H_ads","ion_energy_eV","stefan_velocity")
MAX_SURFACE_POINTS=1_000_000
MAX_PATCHES=16
REGISTRY_NAME=re.compile(r"([a-zA-Z0-9][a-zA-Z0-9_-]{0,63})@([a-zA-Z0-9][a-zA-Z0-9_.-]{0,63})\.json")
MAX_REGISTERED=64


def is_wafer_series(name):
    return not name.startswith(WAFER_SKIP) and name not in ("r","area") and \
        (name.endswith(WAFER_SUFFIX) or name.startswith(WAFER_PREFIX))


def gauss_uniformity(r,area,values,edge,floor=False):
    """Annular uniformity of a wafer trace sampled at the boundary Gauss points.

    The single implementation is extraordinaryfem.result.gauss_uniformity, also
    used by Result.wafer (Wafer.uniformity) for boundary_gauss_quadrature results;
    this server never keeps its own copy of the quadrature. Imported lazily so the
    stdio server starts without numpy or the solver packages."""
    from .result import gauss_uniformity as shared
    return shared(r,area,values,edge,floor)


def _plain(value):
    """Short text without local filesystem paths (None if it looks like one)."""
    if not isinstance(value,str):return value
    if re.match(r"^(?:[A-Za-z]:[\\/]|[\\/]|~|\.{1,2}[\\/]|file:)",value) or "\\" in value:return None
    return value[:200]


def _plain_tree(value,depth=0):
    """Path-free copy of a small JSON tree (strings through _plain, bounded depth)."""
    if depth>6:return None
    if isinstance(value,str):return _plain(value)
    if isinstance(value,dict):return {str(k)[:96]:_plain_tree(v,depth+1) for k,v in list(value.items())[:256]}
    if isinstance(value,(list,tuple)):return [_plain_tree(v,depth+1) for v in list(value)[:256]]
    return value


def _number(value):
    return float(value) if isinstance(value,(int,float)) and not isinstance(value,bool) else None


def is_pecvd(summary):
    meta=summary.get("metadata") or {}
    return meta.get("plasma_model")=="CoupledDriver" or "operating_point_valid" in (summary.get("assessment") or {})


def warning_codes(summary):
    """Warning codes of a stored summary (None when the summary has no warning list)."""
    items=summary.get("warnings")
    if not isinstance(items,list):return None
    return {str(w.get("code")) if isinstance(w,dict) else str(w) for w in items}


def certification_summary(meta):
    """Counts of the independent certification checks (silane.certification):
    passed / failed / not_evaluated / error, and every check that did not pass.
    'not_evaluated' (missing evidence, e.g. no final-stage witness) is never a pass
    and never a failure. witness_unavailable (no direct moment comparison) and
    rate_cache_accuracy (a comparison that failed) are separate warnings. None
    when the result has no certification record (older or non-PECVD results)."""
    status=meta.get("certification_status")
    if not isinstance(status,dict):return None
    counts=dict.fromkeys(CERTIFICATION_STATES,0)
    pending={}
    for key,value in status.items():
        state=value if value in CERTIFICATION_STATES else "error"
        counts[state]+=1
        if state!="passed" and len(pending)<64:pending[_plain(str(key)[:96]) or "invalid_key"]=state
    witness=status.get("witness_pairs")
    return dict(total=len(status),counts=counts,not_passed=dict(sorted(pending.items())),
                witness_pairs=witness if witness in CERTIFICATION_STATES else None)


def decision(summary):
    """Mandatory decision block of a PECVD (CoupledDriver) result: the split
    certification flags, the five-stage decision (numerical_certified,
    boundary_valid, research_only, within_model_applicability,
    recommendation_eligible), the operating-point contract and its blocking
    reasons. Absent flags (older results) are reported as False, never as passed;
    an absent research_only is unknown (None)."""
    a=summary.get("assessment") or {}
    meta=summary.get("metadata") or {}
    value=lambda k:a.get(k) if k in a else meta.get(k)
    flag=lambda k:value(k) is True
    audit=meta.get("r1_audit") if isinstance(meta.get("r1_audit"),dict) else {}
    level=meta.get("validation_level")
    codes=warning_codes(summary)
    certified=bool(a.get("numerical_converged")) and flag("stationary_residual_passed") \
        and flag("element_balance_passed") and a.get("conservation_passed") is not False
    if "numerical_certified" in a or "numerical_certified" in meta:certified=certified and flag("numerical_certified")
    research=value("research_only")
    out=dict(numerical_certified=certified)
    out.update({k:flag(k) for k in DECISION_FLAGS})
    out.update(boundary_valid=flag("boundary_valid"),research_only=research if isinstance(research,bool) else None,
               within_model_applicability=flag("within_model_applicability"),
               physics_validated=bool(a.get("experimentally_validated") is True and meta.get("data_fidelity")!="synthetic"
                                      and level not in (None,"L0")),
               recommendation_eligible=a.get("recommendation_eligible") is True,
               comparison_level=_plain(str(level)) if level is not None else "L0",
               comparison=_plain(audit.get("comparison")) if audit.get("comparison") is not None else None,
               blocking_reasons=[_plain(str(x)) for x in (a.get("blocking_reasons") or meta.get("blocking_reasons") or [])][:64],
               model_limitations=[_plain(str(x)) for x in (a.get("model_limitations") or meta.get("model_limitations") or [])][:64],
               certification_status_summary=certification_summary(meta),
               witness_unavailable=None if codes is None else "witness_unavailable" in codes,
               rate_cache_accuracy=None if codes is None else "rate_cache_accuracy" in codes)
    return out


def stored_verification():
    """Verification block of a decision read from a stored summary (summary.json or
    the HDF5 'summary' attribute): the certificate was computed by the solver run
    that wrote it and is not re-run by this server."""
    return dict(scope="stored_summary",content_hash_verified=None,certificate_recomputed=False,
                note="stored summary; certification checks not re-run here (efem_inspect_result verify='full' recomputes them)")


def aggregate_decision(items):
    """Decision over the cases of a study: every flag must hold in every case
    (research_only: set when any case uses research / sensitivity settings)."""
    rows=[decision({"assessment":a,"metadata":{}}) if a else None for a in items]
    known=[x for x in rows if x is not None]
    out={k:bool(known) and len(known)==len(rows) and all(x[k] for x in known)
         for k in ("numerical_certified",*DECISION_FLAGS,"boundary_valid","within_model_applicability",
                   "physics_validated","recommendation_eligible")}
    out["research_only"]=any(x["research_only"] is True for x in known)
    out.update(comparison_level="L0" if not known else sorted({x["comparison_level"] for x in known})[0],
               blocking_reasons=sorted({r for x in known for r in x["blocking_reasons"] if r}|
                                       ({"case_failed"} if len(known)<len(rows) else set())),
               model_limitations=sorted({r for x in known for r in x["model_limitations"] if r}),
               cases=len(rows),cases_with_assessment=len(known),
               operating_point_valid_cases=sum(bool(x["operating_point_valid"]) for x in known))
    return out


def short_digest(value,length=12):
    """Leading hex digits of a SHA-256 pin (None for anything that is not a hex digest)."""
    return value[:length] if isinstance(value,str) and re.fullmatch(r"[0-9a-f]{16,128}",value) else None


def _coverage(value):
    """{target: {process: provenance}} of a collision catalogue, path-free and bounded."""
    if not isinstance(value,dict):return None
    return {_plain(str(t)[:32]) or "invalid":{_plain(str(k)[:32]) or "invalid":_plain(str(v)[:32])
                                              for k,v in list(row.items())[:8]}
            for t,row in list(value.items())[:16] if isinstance(row,dict)}


def collision_summary(meta):
    """Public identity of the electron collision catalogue of a result: dataset ID,
    version, short raw / normalized SHA-256, origin, license, per-target coverage
    and the hybrid / synthetic flags. Never the local file or registry path."""
    lib=meta.get("collision_library")
    if not isinstance(lib,dict):return None
    eff=meta.get("effective_parameters") if isinstance(meta.get("effective_parameters"),dict) else {}
    return dict(id=_plain(lib.get("dataset_id")),version=_plain(lib.get("version")),origin=_plain(lib.get("origin")),
                license=_plain(lib.get("license")),raw_sha256_short=short_digest(lib.get("sha256")),
                normalized_sha256_short=short_digest(lib.get("normalized_sha256") or meta.get("collision_normalized_sha256")),
                registered=bool(eff.get("collision_dataset_id")),hybrid=lib.get("hybrid") is True,
                synthetic=lib.get("synthetic") is True or lib.get("origin")=="synthetic_ci",
                coverage=_coverage(meta.get("collision_coverage") or lib.get("collision_coverage")))


def film_summary(meta,stats):
    """Deposition thickness basis: the pure-Si equivalent rate (film_density) next to
    the a-Si:H rate of the PRESCRIBED film H fraction and hydrogenated density.
    The H content is an input assumption, never a predicted stoichiometry."""
    film=meta.get("film") if isinstance(meta.get("film"),dict) else None
    basis=_plain(meta.get("thickness_basis"))
    if film is None and basis is None:return None
    film=film or {}
    wd=meta.get("wafer_deposition") if isinstance(meta.get("wafer_deposition"),dict) else {}
    full=wd.get("full") if isinstance(wd.get("full"),dict) else {}
    hyd=wd.get("a_Si_H") if isinstance(wd.get("a_Si_H"),dict) else {}
    hyd=hyd.get("full") if isinstance(hyd.get("full"),dict) else {}
    rate=_number(hyd.get("mean_A_min"))
    return dict(pure_Si_equivalent_A_min=_number(full.get("mean_A_min")),
                prescribed_a_Si_H_A_min=rate if rate is not None else _number(stats.get("a_Si_H_A_min")),
                film_H_atomic_fraction_assumed=_number(film.get("hydrogen_atomic_fraction")),
                film_density_assumed=_number(film.get("hydrogenated_density")),
                pure_Si_density=_number(film.get("pure_density")),thickness_basis=basis,
                closure=_plain(film.get("closure")),stoichiometry="prescribed_input_not_predicted")


def pecvd_r1(stats,meta):
    """C4b-2 / C4b-2.1 R1 diagnostics of a CoupledDriver result (metadata only,
    no recomputation): Si supply limits and utilization (nominal and actual),
    port flows and backflow, H2+ QSSA, higher-silane metrics, formation audit,
    multi-axis fidelity and the effective parameters. Empty for other models."""
    if meta.get("plasma_model")!="CoupledDriver":return {}
    ledger=meta.get("ledger") if isinstance(meta.get("ledger"),dict) else {}
    si=ledger.get("Si") if isinstance(ledger.get("Si"),dict) else {}
    effective=meta.get("effective_parameters") if isinstance(meta.get("effective_parameters"),dict) else {}
    s=lambda k:_number(stats.get(k))
    eta_n,eta_a=_number(si.get("eta_nominal")),_number(si.get("eta_actual"))
    supply=dict(nominal_limit_A_min=_number(si.get("nominal_limit_A_min")),actual_limit_A_min=_number(si.get("actual_limit_A_min")),
                eta_nominal=eta_n,eta_actual=eta_a,
                eta_nominal_excess=None if eta_n is None else eta_n-1.,eta_actual_excess=None if eta_a is None else eta_a-1.,
                overdraw=bool((eta_a is not None and eta_a>1.) or (eta_n is not None and eta_n>1.)),
                nominal_atoms_s=_number(si.get("nominal")),actual_atoms_s=_number(si.get("actual")),
                wafer_atoms_s=_number(si.get("wafer")),gross_inlet=_number(si.get("gross_inlet")),
                backflow=_number(si.get("backflow")),diffusion_excess=_number(si.get("diffusion_excess")),
                Si_nominal_deviation=s("Si_nominal_deviation"),feed_flux_mismatch=bool(stats.get("feed_flux_mismatch")),
                utilization_resolution_atoms_s=_number(meta.get("utilization_resolution_atoms_s")))
    inlet,back=s("inlet_kg_s"),s("backflow_kg_s")
    flow=dict(inlet_kg_s=inlet,backflow_kg_s=back,backflow_ratio=back/inlet if inlet and back is not None else None,
              inlet_forward=s("inlet_forward"),inlet_reverse=s("inlet_reverse"),exhaust_forward=s("exhaust_forward"),
              exhaust_reverse=s("exhaust_reverse"),inlet_backflow=bool(stats.get("inlet_backflow")),
              outlet_backflow=bool(stats.get("outlet_backflow")),gas_re=s("gas_re"),flow_inertia_max=s("flow_inertia_max"),
              pressure_variation_ratio=s("pressure_variation_ratio"),flow_mass_error=s("flow_mass_error"),
              Kn_inlet_max=s("Kn_inlet_max"),element_local_error=s("element_local_error"))
    audit=meta.get("r1_audit") if isinstance(meta.get("r1_audit"),dict) else {}
    q=audit.get("h2_plus_qssa") if isinstance(audit.get("h2_plus_qssa"),dict) else None
    h=audit.get("higher_silane") if isinstance(audit.get("higher_silane"),dict) else None
    f=meta.get("formation_audit") if isinstance(meta.get("formation_audit"),dict) else {}
    production=_number(q.get("production_s")) if q else None
    wall=_number(q.get("wall_s")) if q else None
    model=_plain(effective.get("h2_plus_model"))
    if model is None and q is not None:model="explicit" if q.get("intermediate_transported") is True else "qssa"
    heat=effective.get("electron_heat_fraction",f.get("transfer_fraction"))
    return dict(chemistry_profile=_plain(meta.get("chemistry_profile")),inlet_bc=_plain(meta.get("inlet_bc")),
                deposition_wall=_plain(meta.get("deposition_wall")),
                outlet_backflow_policy=_plain(effective.get("outlet_backflow_policy")),
                h2_plus_model=model,
                H2_plus_model=model,H2_plus_transported=q.get("intermediate_transported") is True if q else None,
                H2_plus_wall_fraction=wall/production if production and wall is not None else None,
                H2_plus_relative_balance=_number(q.get("relative_balance")) if q else None,
                thermalized_W=_number(f.get("thermalized_W")),remaining_unassigned_W=_number(f.get("remaining_unassigned_W")),
                electron_heat_fraction=_number(heat),
                silicon_supply=supply,flow=flow,
                h2_plus_qssa=None if q is None else ({k:q.get(k) for k in ("valid","ratio_max","source_weighted_violation",
                    "relative_balance","gap_ratio_max","lifetime_s_max","production_s")}|{k:q[k] for k in ("intermediate_transported","wall_s") if k in q}),
                higher_silane=None if h is None else {k:h.get(k) for k in ("Si2H6_exhaust_Si_fraction",
                    "omitted_insertion_propensity_ratio","omitted_insertion_to_SiH2_loss_ratio","pair_wall_fraction",
                    "threshold_fraction","higher_silane_model_incomplete","omitted_Si2H5_s","omitted_Si3H8_s",
                    "propensity_to_formation","disilane_balance_relative")},
                film=film_summary(meta,stats),collision_dataset=collision_summary(meta),
                formation_audit={k:_plain_tree(f[k]) for k in ("audit_version","chemical_storage_W","gross_electronic_loss_W",
                    "unassigned_energy_W","grouped_W","unmodeled","thermochemistry_complete") if k in f},
                fidelity={k:_plain(meta.get(k)) for k in ("data_fidelity","electron_collision_fidelity","heavy_chemistry_fidelity",
                    "surface_kinetics_fidelity","transport_fidelity","geometry_fidelity","validation_level") if meta.get(k) is not None},
                comparison=_plain(audit.get("comparison")) if audit.get("comparison") is not None else None,
                effective_parameters={str(k)[:96]:_plain(v) for k,v in effective.items() if v is None or isinstance(v,(str,int,float,bool))},
                effective_parameters_omitted=sorted(str(k)[:96] for k,v in effective.items() if isinstance(v,(dict,list,tuple))))


def _interpolate(nodes,table,column,log):
    """Piecewise interpolation through calibration rows (exact at every row),
    extrapolated with the end segments; log-log for times, linear for memory."""
    x=max(float(nodes),1.)
    rows=sorted(table)
    pairs=list(zip(rows,rows[1:]))
    (a,b)=next(((a,b) for a,b in pairs if x<=b[0]),pairs[-1])
    if log:
        t=(math.log(x)-math.log(a[0]))/(math.log(b[0])-math.log(a[0]))
        return math.exp(math.log(a[column])+t*(math.log(b[column])-math.log(a[column])))
    t=(x-a[0])/(b[0]-a[0])
    return max(a[column]+t*(b[column]-a[column]),.5*rows[0][column])


def result_status(summary):
    """Compact Stage 0 / C4c-2 status of a stored result summary (REST and MCP):
    wafer discretization, five-stage decision, certification counts, film and
    thickness basis and the public collision catalogue identity. Path-free."""
    meta=summary.get("metadata") if isinstance(summary.get("metadata"),dict) else {}
    stats=summary.get("stats") if isinstance(summary.get("stats"),dict) else {}
    out=dict(wafer_discretization=_plain(meta.get("wafer_discretization")) or "nodal_p1")
    if is_pecvd(summary):
        d=decision(summary)
        out["stages"]={k:d[k] for k in STAGE_KEYS}|{"operating_point_valid":d["operating_point_valid"]}
        out.update(certification=d["certification_status_summary"],witness_unavailable=d["witness_unavailable"],
                   rate_cache_accuracy=d["rate_cache_accuracy"])
    film=film_summary(meta,stats)
    if film:out["film"]=film
    library=collision_summary(meta)
    if library:out["collision_library"]=library
    return out


def registered_collisions():
    """Read-only list of the verified pins of the user's collision registry
    (EFEM_COLLISION_REGISTRY). Every entry is re-verified against its external
    source through CollisionRegistry.lookup / resolve; invalid entries are only
    counted. Returns dataset ID, version, raw and normalized SHA-256, public
    source, license, coverage and the hybrid flag; never a local path. Nothing is
    registered or written here."""
    if not os.environ.get("EFEM_COLLISION_REGISTRY"):return {"configured":False,"datasets":[]}
    from .collision_registry import CollisionRegistry
    try:registry=CollisionRegistry()
    except ValueError as ex:
        return {"configured":True,"available":False,"message":_plain(str(ex)[:200]),"datasets":[]}
    rows=[];invalid=0
    try:names=sorted(f.name for f in registry.root.iterdir()) if registry.root.is_dir() else []
    except OSError:names=[]
    for name in names:
        match=REGISTRY_NAME.fullmatch(name)
        if not match:continue
        if len(rows)>=MAX_REGISTERED:invalid+=1;continue
        try:
            pin=registry.lookup(*match.groups())
            _,meta,_=registry.resolve(pin)
        except Exception:
            invalid+=1;continue
        rows.append(dict(dataset_id=pin.dataset_id,version=pin.version,raw_sha256=pin.raw_sha256,
                         normalized_sha256=pin.normalized_sha256,source=_plain(meta.get("source")),
                         license=_plain(meta.get("license")),doi=_plain(meta.get("doi")),retrieved=_plain(meta.get("retrieved")),
                         coverage=_coverage(meta.get("collision_coverage")),hybrid=meta.get("hybrid") is True,
                         synthetic=meta.get("synthetic") is True,parameters=pin.parameters()))
    return {"configured":True,"available":True,"datasets":rows,"invalid_entries":invalid}


def plasma_diagnostics(stats,meta):
    """Grouped electronegative / C2 / current / PECVD metrics; empty for other models."""
    out={}
    for key,names in (("electronegativity",ELECTRONEGATIVE_STATS),("c2_cache",C2_STATS),("currents",CURRENT_STATS)):
        block={k:stats[k] for k in names if k in stats}
        if block:out[key]=block
    if meta.get("plasma_model")=="CoupledDriver" or any(k in stats for k in ("deposition_A_min","Si_utilization")):
        block={k:stats[k] for k in PECVD_STATS if k in stats}
        if block:out["pecvd"]=block
    if meta.get("ar_n2_kinetics") and "floor_nodes" in stats:
        from .rotation import energy_diagnostics
        energy=energy_diagnostics(stats)
        if energy:
            out["electron_energy"]=energy|{k:stats[k] for k in (
                "energy_local_residual","Te_min","floor_nodes","floor_absolute_W","floor_signed_W",
                "floor_rotation_W","floor_min_update_eV","floor_inventory_fraction","rotation_restart_iteration",
                "cost_N2_rotation_W","gas_rotation_W","rotation_transfer_error_W",
                "energy_knot_corrections","energy_knot_slopes","coupling_relaxation_iteration",
                "coupling_relaxation","coupling_restart_iteration","coupling_restart_relaxation",
                "coupling_strict_iteration") if k in stats}
            out["ar_n2_kinetics"]=_plain_tree(meta["ar_n2_kinetics"])
    r1=pecvd_r1(stats,meta)
    if r1:out["pecvd_r1"]=r1
    if meta.get("plasma_model"):out["plasma_model"]=meta["plasma_model"]
    if meta.get("data_fidelity") is not None:out["data_fidelity"]=_plain(meta["data_fidelity"])
    for key in ("electron_collision_fidelity","heavy_chemistry_fidelity","surface_kinetics_fidelity","transport_fidelity"):
        if meta.get(key) is not None:out[key]=_plain(meta[key])
    if isinstance(meta.get("thermochemistry_complete"),bool):out["thermochemistry_complete"]=meta["thermochemistry_complete"]
    partners=meta.get("active_collision_partners")
    if isinstance(partners,list):out["active_collision_partners"]=[_plain(str(x)) for x in partners[:32]]
    excluded=meta.get("excluded_reactions")
    if isinstance(excluded,list):
        out["excluded_reactions"]=dict(count=len(excluded),items=[_plain(str(x)) for x in excluded[:16]])
    if meta.get("discharge_state") is not None:out["discharge_state"]=meta["discharge_state"]
    stages=meta.get("continuation_stages")
    if isinstance(stages,list):
        temps={s.get("Tminus_K") for s in stages if isinstance(s,dict)}
        out["continuation_stages"]=len(stages)
        out["temperature_ladder_used"]=len(temps)>1
    for key in ("effective_initial","parent_discarded","branch_independent"):
        if key in meta:out[key]=meta[key]
    return out
