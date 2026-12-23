"""Independent checks of saved R1 states and admissibility decisions."""
import math

import numpy as np

from .chemistry import EV
from .chem_model import AMU
from .pecvd import Feed


def same_measure(actual,stored):
    if actual is None or stored is None:return actual is None and stored is None
    if isinstance(actual,str):return actual==stored
    return math.isclose(float(actual),float(stored),rel_tol=1.e-11,abs_tol=1.e-30)


def decisions(r,checks):
    """Separate a stationary field from the one-sided bound and operating contract."""
    from .oxygen import STRICT_LIMITS
    from .silane import SpeciesLayout,inlet_silicon,deposition
    from .result import warning_category
    p=r.model.parameters;s=r.stats
    stationary=bool(s.get("residual",math.inf)<p.tolerance and
        all(checks.get(k,False) for k in (*STRICT_LIMITS,"mass_error","continuity_residual","momentum_residual",
                                          "site_error","site","eta","pseudo_inverse_dt","inductive_fraction","power")
            if k not in ("element_error","element_local_error","eedf_norm_error")))
    element=all(checks.get(k,False) for k in ("element_error","element_local_error","element_projection","projection_gap",
                "balance_Ar","balance_H","balance_Si","total_si_balance","Si_ledger_error","feed","raw_feed","wafer","Si_surface_chamber"))
    strict=checks["strict_utilization"];resolved=False;uncertainty=None
    try:
        supply=inlet_silicon(r.series,SpeciesLayout(p))
        wafer=deposition(r.surface,p)["full"]["integral_atoms_s"]
        # Distance to the nearest bound versus the CV L1 defect. This is
        # a diagnostic resolution estimate, never an additive allowance.
        uncertainty=max(s["Si_local_L1_s"],s["Si_transport_L1_s"],s["Si_projection_gap_s"],
                        64.*np.finfo(float).eps*max(supply,1.))
        resolved=bool(supply>0. and min(abs(wafer),abs(supply-wafer))>uncertainty)
    except (KeyError,TypeError,IndexError,ValueError,ArithmeticError):pass
    if r.metadata["certification_status"]["strict_utilization"]=="failed":
        r.warnings.append("silicon_budget")
    reasons=[k for k,v in checks.items() if not v]
    for k in ("feed_flux_mismatch","outlet_backflow","inlet_backflow"):
        if s.get(k):reasons.append(k)
    if p.inlet_bc=="fixed_mole_fraction":reasons.append("comparison_inlet")
    if p.outlet_backflow_policy=="inert_reservoir":reasons.append("comparison_reservoir")
    if not resolved and p.gas["SiH4"]>0:reasons.append("utilization_bound_unresolved")
    if not stationary:reasons.append("stationary_residual")
    if not element:reasons.append("element_balance")
    research=bool(p.mode=="swp" or p.h2_plus_rate_scale!=1 or p.r1_signed_potential or p.silyl_non_growth_branch!="coverage_split"
                  or p.electron_heat_fraction or p.slip_length_mfp or p.temperature_jump_mfp or p.film_hydrogen_fraction)
    boundary=bool(p.inlet_bc=="total_species_flux" and p.outlet_backflow_policy=="reject" and
                  all(checks.get(k) for k in ("feed","raw_feed","ports","port_directions","surface","reverse_policy")) and
                  not any(s.get(k) for k in ("feed_flux_mismatch","outlet_backflow","inlet_backflow")))
    if research:reasons.append("research_only")
    if not boundary:reasons.append("boundary_invalid")
    limits={k for k in r.warnings if warning_category(k)=="model_applicability"}
    if not r.metadata.get("thermochemistry_complete"):limits.add("incomplete_thermochemistry")
    r.metadata.update(stationary_residual_passed=stationary,element_balance_passed=element,
        strict_utilization_passed=bool(strict),utilization_bound_resolved=resolved,
        utilization_resolution_atoms_s=None if uncertainty is None else float(uncertainty),
        numerical_certified=bool(all(checks.values()) and s.get("converged") and stationary and element),
        boundary_valid=boundary,research_only=research,within_model_applicability=not limits,
        recommendation_eligible=False,operating_point_valid=not reasons,blocking_reasons=sorted(set(reasons)),model_limitations=sorted(limits))


REQUIRED_DEPOSITION={"mean_A_min","mean_m_s","area_m2","minimum_m_s","maximum_m_s","integral_atoms_s",
                     "edge_exclusion","cv","underflow"}


def _sheath_domain(r):
    # Edge IDs are global boundary rows, even for a multi-region mesh.
    # The native driver excludes the axis and open ports. A corner with
    # both a dielectric and a ground facet remains grounded.
    f=r.surface
    edges=np.asarray(f["edge"])
    ids=edges.astype(np.int64)
    bd=r.mesh.boundary
    if np.any(edges!=ids) or np.any(ids<0) or np.any(ids>=len(bd)):return False
    tags=bd[ids,2]
    patch=np.where(tags==9,6,tags)  # Insulator -> Interface
    if not np.array_equal(patch,f["patch"]) or not np.isin(patch,[2,3,6]).all():return False
    gas=np.isin(bd[:,:2],r.mesh.kernel.gas_nodes).all(axis=1)
    grounded=gas & np.isin(bd[:,2],[2,3])
    if not np.array_equal(np.sort(ids[patch!=6]),np.repeat(np.flatnonzero(grounded),2)):return False
    phi=r.nodes["potential"]
    return bool(np.isfinite(phi).all() and np.all(phi[bd[grounded,:2]]>=0.) and
                np.isfinite(f["drop"]).all() and np.all(f["drop"]>=0.))


def certification(r):
    """Run independent checks; unavailable inputs never count as successful."""
    from contextlib import contextmanager
    from .silane import SpeciesLayout,inlet_silicon,deposition,hydrogenated
    from .oxygen import STRICT_LIMITS,CACHE_LIMITS,WITNESS_LIMITS
    from .silane_physics import AUDIT_VERSION
    s=r.stats
    p=r.model.parameters
    m=r.metadata
    f=r.surface
    status=m["certification_status"]={}
    ok={}
    @contextmanager
    def group(*keys):
        try:
            yield
        except (KeyError,TypeError,AttributeError,ValueError,ArithmeticError,IndexError):
            for key in keys:
                if key not in ok:status[key]="error"
        for key in keys:
            if key not in ok:
                status.setdefault(key,"not_evaluated")
                ok[key]=False
            else:
                ok[key]=bool(ok[key])
                status[key]="passed" if ok[key] else "failed"

    history=m.get("witness_comparisons")
    unavailable=not history and ("witness_comparisons" in m or p.collision_profile=="distinct")
    # A witness from an earlier continuation stage cannot certify the last one.
    stages=m.get("continuation_stages")
    if stages and "witness" not in stages[-1]:unavailable=True
    reconstructed=bool(len(r.series.get("energy_ev",[])))
    limits=STRICT_LIMITS|dict(mass_error=1.e-5,Si_feed_error=1.e-8,Si_ledger_error=1.e-8,
        momentum_residual=1.e-6,continuity_residual=1.e-6,site_error=1.e-10,worst_power_error=.01,mass_flux_closure=1.e-8)
    for k,limit in (limits|CACHE_LIMITS).items():
        with group(k):
            if unavailable and k.startswith("witness_"):continue
            if not reconstructed and k in ("moment_reconstruction_error","eedf_norm_error"):continue
            ok[k]=abs(s[k])<=limit if k in CACHE_LIMITS else abs(s[k])<limit
    for k,v in (("eta",1.),("pseudo_inverse_dt",0.),("inductive_fraction",1.)):
        with group(k):ok[k]=s[k]==v
    if s.get("solver_stage",0.)>=3:
        if s["solver_stage"]>=4:
            with group("ptc_final","anderson_guard"):
                ok["ptc_final"]=s["ptc_charge_storage_s"]==0.
                ok["anderson_guard"]=0.<=s.get("anderson_worst_ratio",0.)<=1.
        with group("linear_exact"):
            ok["linear_exact"]=(s["linear_exact_at_exit"]==1 and s["strict_linear_steps"]>0
                and s["linear_target"]==p.r1_linear_tolerance and 0<=s["linear_defect"]<=p.r1_linear_tolerance)
    layout=SpeciesLayout(p)
    for k in layout.fields:
        with group(k):
            ok[k]=len(r.nodes[k])==len(r.mesh.points) and np.isfinite(r.nodes[k]).all() and (r.nodes[k]>=0.).all()
    with group("witness"):
        if not unavailable:
            ok["witness"]=s["witness_checks"]>0 and s["witness_checks"]==s["witness_regions"] and bool(m["moment_witness_worst"])
    if "witness_comparisons" in m or p.collision_profile=="distinct":
        with group("witness_pairs"):
            if not unavailable:
                last=history[-1]["pairs"]
                ok["witness_pairs"]=all(0.<=last[pair][k]<=lim for pair in
                    ("interpolation","reduction","total") for k,lim in WITNESS_LIMITS.items())
    with group("witness_extrema"):
        if not unavailable:
            ok["witness_extrema"]={"omitted_min","omitted_max","ionization","attachment","deposition",
                                    "gradient_a","gradient_b","front"}<=m["witness_nodes"].keys()
    with group("manifest"):
        ok["manifest"]=m["collision_manifest_sha256"]==m["collision_library"]["sha256"]
    if p.collision_dataset_id:
        with group("pinned_collision"):
            lib=r.metadata["collision_library"]
            pin=r.metadata["collision_preflight"]["pin"]
            ok["pinned_collision"]=(lib["dataset_id"]==pin["dataset_id"]==p.collision_dataset_id and
                lib["version"]==pin["version"]==p.collision_dataset_version and
                lib["sha256"]==pin["raw_sha256"]==p.collision_raw_sha256 and
                lib["normalized_sha256"]==r.metadata["collision_normalized_sha256"]==pin["normalized_sha256"]==p.collision_normalized_sha256
                and r.metadata["collision_preflight"]["passed"] and m["collision_preflight"].get("energy_cells",480)==p.energy_cells and lib["collision_coverage"]==r.metadata["collision_coverage"])
    if p.chemistry_profile=="r1_physical":
        with group("h2_balance" if layout.explicit else "qssa"):
            qssa=r.metadata["r1_audit"]["h2_plus_qssa"]
            losses=qssa["H3_s"]+qssa["SiH3_plus_s"]+qssa.get("wall_s",0.)+qssa.get("mutual_s",0.)
            tol=1.e-5 if layout.explicit else 1.e-10
            ok["h2_balance" if layout.explicit else "qssa"]=(
                qssa["intermediate_transported"]==layout.explicit and qssa["relative_balance"]<tol and
                abs(qssa["production_s"]-losses)<tol*max(1.,qssa["production_s"]))
        if layout.explicit:
            with group("H2_wall"):
                ok["H2_wall"]=bool(same_measure(f["area"]@f["H2_plus_flux"],s["H2_plus_wall_s"]) and
                    same_measure(EV*(f["area"]@(f["H2_plus_flux"]*f["H2_plus_energy_eV"])),s["H2_plus_wall_kinetic_W"]) and
                    np.all(f["H2_plus_flux"]>=0.) and np.all(f["H2_plus_energy_eV"]>=f["drop"]))
        with group("formation_audit"):
            audit=r.metadata["formation_audit"]
            ok["formation_audit"]=(
                abs(audit["gross_electronic_loss_W"]-audit["chemical_storage_W"]-s["unassigned_energy_W"])
                <1.e-10*max(1.,audit["gross_electronic_loss_W"]) and
                set(audit["qssa"])==(set() if layout.explicit else {"qssa_H2","qssa_SiH4"}) and
                all(abs(x["residual_J_mol"])<1.e-9 for x in audit["qssa"].values()))
        with group("growth","scope"):
            solids=sum(f[v] for v in layout.growth.values())
            ok["growth"]=np.allclose(solids,f["Si_atoms_m2_s"],rtol=1.e-12,atol=0.)
            active=f["patch"]==2 if p.deposition_wall=="wafer_only" else np.ones(len(solids),bool)
            ok["scope"]=not np.any(solids[~active])
        with group("non_growth","non_growth_branch"):
            extent=r.metadata["extent_mol_s"]
            counted=(extent["abstract_wall"]+2.*extent["pair_wall"])*6.02214076e23
            arrived=float(f["area"]@f["SiH3_flux"])
            ok["non_growth"]=bool(abs(counted-(p.silyl_loss-p.silyl_sticking)*arrived)<=1.e-12*max(1.,arrived))
            ok["non_growth_branch"]=bool(
                (p.silyl_non_growth_branch!="all_abstraction" or extent["pair_wall"]==0.) and
                (p.silyl_non_growth_branch!="all_recombination" or extent["abstract_wall"]==0.))
        with group("effective_sticking"):
            active=f["patch"]==2 if p.deposition_wall=="wafer_only" else slice(None)
            ok["effective_sticking"]=np.allclose(f[layout.growth["SiH3"]][active],
                p.silyl_sticking*f["SiH3_flux"][active],rtol=1.e-12,atol=0.)
    if p.r1_signed_potential:
        with group("sheath_domain"):ok["sheath_domain"]=_sheath_domain(r)
    with group("coverage_bounds"):
        ok["coverage_bounds"]=all(bool(np.all((0.<=f[k])&(f[k]<=1.))) for k in ("theta_vacant","theta_H_ads"))
    with group("site"):
        ok["site"]=float(np.max(abs(f["theta_vacant"]+f["theta_H_ads"]-1)))<1.e-10
    with group("surface"):
        ok["surface"]=bool((f["area"]>0).all() and (f["Si_atoms_m2_s"]>=0.).all() and
            np.allclose(f["deposition_rate"],f["Si_atoms_m2_s"]*28.*AMU/p.film_density,rtol=1.e-12,atol=0.))
    a=si=actual=None
    with group("quadrature"):
        a=deposition(f,p)
        ok["quadrature"]=True
    with group("silicon_ledger"):
        si=m["ledger"]["Si"]
        ok["silicon_ledger"]=True
    with group("wafer"):
        if a and si:ok["wafer"]=abs(a["full"]["integral_atoms_s"]-si["wafer"])<1.e-8*max(si["wafer"],1.)
    with group("inlet_silicon"):
        actual=inlet_silicon(r.series,layout)
        ok["inlet_silicon"]=math.isfinite(actual)
    with group("feed","raw_feed"):
        nominal=Feed(composition=p.gas,sccm=p.flow_sccm).particles_s*p.gas["SiH4"]
        ok["feed"]=abs(si["inlet"]-actual)<1.e-8*max(1.,actual)
        if "inlet_flow" in r.series:
            discrepancy=abs(actual-nominal)/max(1.,nominal)
            mismatch=discrepancy>1.e-3 or si["wafer"]>nominal
            if p.inlet_bc=="total_species_flux":ok["feed"] &= discrepancy<1.e-8
            elif mismatch:ok["feed"] &= "feed_flux_mismatch" in r.warnings and bool(s.get("feed_flux_mismatch"))
            ok["raw_feed"]=si["actual"]==actual and si["nominal"]==nominal and (
                not nominal or abs(si["eta_nominal"]-si["wafer"]/nominal)<1.e-10) and (
                not actual or abs(si["eta_actual"]-si["wafer"]/actual)<1.e-10)
    with group("strict_utilization"):
        if a is not None and si is not None and actual is not None:
            ok["strict_utilization"]=bool(0<=a["full"]["integral_atoms_s"]<=actual and
                0<=si["wafer"]<=actual and (0<=si["eta_actual"]<=1 and
                0<=s["Si_utilization"]<=1 if actual>0 else si["eta_actual"] is None))
    with group("total_si_balance"):
        if si is not None and actual is not None:
            ok["total_si_balance"]=abs(sum(si[k] for k in ("wafer","chamber","exhaust","storage"))-actual)<1.e-5*max(1.,actual)
    with group("utilization"):
        if all(status[k] in ("passed","failed") for k in ("strict_utilization","total_si_balance")):
            ok["utilization"]=ok["strict_utilization"] and ok["total_si_balance"]
    for k in ("Ar","H","Si"):
        with group("balance_"+k):
            l=r.metadata["ledger"][k]
            ok["balance_"+k]=abs(l["inlet"]-l["wafer"]-l["chamber"]-l["storage"]-l["exhaust"])<1.e-5*max(1.,l.get("gross_inlet",l["inlet"]))
    with group("Si_surface_chamber"):
        ok["Si_surface_chamber"]=abs(float(f["area"][f["patch"]!=2]@f["Si_atoms_m2_s"][f["patch"]!=2])-si["chamber"])<1.e-8*max(1.,si["chamber"])
    with group("wafer_area"):
        ok["wafer_area"]=abs(a["full"]["area_m2"]/(math.pi*r.model.geometry.wafer_radius**2)-1)<1.e-12
    with group("stored_deposition"):
        stored=r.metadata["wafer_deposition"]
        ok["stored_deposition"]=all(same_measure(value,stored[part][key])
            for part,report in a.items() for key,value in report.items() if key in stored[part] or key in REQUIRED_DEPOSITION)
    if p.film_hydrogen_fraction:
        with group("film_atoms","film_volume","film_mean","film_series","film_mass"):
            stored=m["wafer_deposition"]
            ratio=p.film_hydrogen_fraction/(1.-p.film_hydrogen_fraction)
            h=f["H_film_atoms_m2_s"]
            ok["film_atoms"]=bool(np.allclose(h,f["Si_atoms_m2_s"]*ratio,rtol=1.e-12,atol=0.))
            ok["film_volume"]=bool(np.allclose(f["a_Si_H_rate"],(28.*f["Si_atoms_m2_s"]+1.008*h)*AMU/p.hydrogenated_density,rtol=1.e-12,atol=0.))
            hd=hydrogenated(f,p)
            ok["film_mean"]=same_measure(s["a_Si_H_A_min"],hd["full"]["mean_A_min"])
            ok["film_series"]=all(same_measure(v,stored["a_Si_H"][key][k]) for key,rpt in hd.items() for k,v in rpt.items() if k in stored["a_Si_H"][key] or k in REQUIRED_DEPOSITION)
            ok["film_mass"]=all(same_measure(float(f["area"][mask]@h[mask]),r.metadata["ledger"]["H"][key])
                    for key,mask in (("wafer",f["patch"]==2),("chamber",f["patch"]!=2)))
    with group("deposition_cv","deposition_rate"):
        ok["deposition_cv"]=same_measure(a["full"]["cv"],s.get("deposition_cv"))
        ok["deposition_rate"]=same_measure(a["full"]["mean_A_min"],s["deposition_A_min"])
    with group("element_projection"):
        ok["element_projection"]=all(same_measure(math.fsum(abs(r.nodes["element_residual_"+k])),s[k+"_local_L1_s"])
            and s[k+"_local_relative"]<1.e-5 for k in ("Ar","H","Si"))
    with group("projection_gap"):
        ok["projection_gap"]=all(0<=s[k+"_projection_gap_s"]<1.e-10*max(1.,s[k+"_gross_in_s"]) for k in ("Ar","H","Si"))
    with group("electron_heat"):
        energy=r.metadata["formation_audit"]
        gross=math.fsum(s[k] for k in ("cost_inelastic_W","cost_attachment_W","cost_recombination_W"))
        ok["electron_heat"]=abs(s.get("electronic_to_gas_W",0.)-p.electron_heat_fraction*energy["unassigned_energy_W"])<1.e-10*max(1.,abs(gross))
    if p.electron_heat_fraction:
        with group("thermal_transfer"):
            energy=m["formation_audit"]
            gross=math.fsum(s[k] for k in ("cost_inelastic_W","cost_attachment_W","cost_recombination_W"))
            ok["thermal_transfer"]=(same_measure(energy["thermalized_W"],s["electronic_to_gas_W"])
                and energy["transfer_fraction"]==p.electron_heat_fraction and
                abs(energy["remaining_unassigned_W"]+s["electronic_to_gas_W"]-energy["unassigned_energy_W"])<1.e-10*max(1.,abs(gross)))
    with group("channel_ledger"):
        energy=m["formation_audit"]
        gross=math.fsum(s[k] for k in ("cost_inelastic_W","cost_attachment_W","cost_recombination_W"))
        ok["channel_ledger"]=(r.metadata["audit_version"]==energy["audit_version"]==AUDIT_VERSION
            and abs(math.fsum(energy["channels_W"].values())-gross)<1.e-10*max(1.,abs(gross))
            and energy["channel_balance"]<1.e-10
            and same_measure(energy["unassigned_energy_W"],s["unassigned_energy_W"])
            and same_measure(r.metadata["unassigned_energy_W"],s["unassigned_energy_W"]))
    with group("ports"):
        ok["ports"]=all(same_measure(math.fsum(np.maximum(0.,sign*r.series[key+"_flow"])),s[key+"_"+direction])
            for key in ("inlet","exhaust") for direction,sign in (("forward",1.),("reverse",-1.)))
    with group("flow_mass_error"):
        ok["flow_mass_error"]=abs(s["flow_mass_error"])<1.e-6 and same_measure(
            math.fsum(abs(r.nodes["mass_residual"]))/s["inlet_kg_s"],s["flow_mass_error"])
    with group("real_flow"):
        ok["real_flow"]=all(same_measure(max(r.nodes[field]),s[key]) for field,key in
            (("Re_gap","gas_re"),("flow_inertia_ratio","flow_inertia_max"))) and same_measure(
            max(abs(r.nodes["pressure_delta"]))/p.pressure,s["pressure_variation_ratio"])
    with group("port_directions"):
        ok["port_directions"]=s["inlet_backflow"]==float(s["inlet_reverse"]>0)
        ok["port_directions"] &= s["outlet_backflow"]==float(s["exhaust_reverse"]>0)
    if actual is not None and actual>0:
        with group("stored_utilization"):
            ok["stored_utilization"]=abs(s["Si_utilization"]-si["wafer"]/actual)<1.e-10 and abs(sum(si["fractions"].values())-1)<1.e-5
    for k in ("eedf","eedf_density"):
        with group(k+"_energy",k):
            if not reconstructed:continue
            ids=r.mesh.kernel.gas_nodes
            weights=np.asarray(r.mesh.kernel.volumes)
            if k=="eedf_density":weights=weights*r.nodes["ne"][ids]
            u=r.series["energy_ev"]
            mean=float(weights@r.nodes["Te"][ids])/weights.sum()
            ok[k+"_energy"]=abs(float(r.series[k]@u)*(u[1]-u[0])/(1.5*mean)-1)<=.01
            ok[k]=abs(float(sum(r.series[k]))*(u[1]-u[0])-1.)<1.e-10
    with group("reverse_policy"):
        ok["reverse_policy"]=p.outlet_backflow_policy=="inert_reservoir" or s["exhaust_reverse"]==0.
    return ok


def certify(r,loading=False):
    from .power import ledger
    s=r.stats
    hybrid=r.metadata.get("collision_library",{}).get("hybrid",False)
    r.metadata.update(data_fidelity="hybrid_unvalidated" if hybrid else "synthetic",experimentally_validated=False,
                      design_eligible=False,recommendation_eligible=False)
    checks=certification(r)
    # Preserve the solver outcome separately from any post-finish downgrade.
    checks["solver"]=s.setdefault("solver_converged",s.get("converged",0.))==1.
    checks["power"]=bool(ledger(s)) and all(abs(row["residual_W"])/max(1.,abs(row["incoming_W"]),abs(row["outgoing_W"]))<.01
                                             for row in ledger(s).values())
    if loading:checks["solution_id"]=r.metadata.get("solution_id")==r.solution_id()
    status=r.metadata["certification_status"]
    for key,value in checks.items():
        status.setdefault(key,"passed" if value else "failed")
    # Recompute these derived warnings even for old archives.
    r.warnings[:]=[w for w in r.warnings if w not in ("silicon_budget","rate_cache_accuracy","witness_unavailable")]
    if status.get("witness_pairs")=="not_evaluated":r.warnings.append("witness_unavailable")
    if any(v=="failed" and (k.startswith(("witness","eedf")) or k=="moment_reconstruction_error")
           for k,v in status.items()):
        r.warnings.append("rate_cache_accuracy")
    decisions(r,checks)
    if not all(checks.values()):
        for k,v in checks.items():
            if not v:s["post_finish_failed_"+k]=1.
        if s.get("converged"):
            s.update(post_finish_check_failed=1.)
            r.warnings.append("post_finish_check_failed")
        s["converged"]=0.
        r.metadata["discharge_state"]="not_converged"
    return checks
