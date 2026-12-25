"""C4b-2.1: independent balances, physical ports and reload invariants."""
import json
import h5py
import numpy as np
import pytest

from extraordinaryfem import Project, Result, silane
from extraordinaryfem.studies import variable_class
from validation.phase2b_4b2_1 import maxwell_stefan
from tests.support.r1 import r1_checks


def project(**options):
    return Project.from_template("icp_sih4_ar").set_parameters(**(
        dict(size=.009,chemistry_profile="r1_physical")|options))


@pytest.fixture(scope="module")
def actual():
    r=project().solve()
    assert r.convergence["converged"],r.assessment
    return r


@pytest.mark.parametrize("kw",[
    dict(energy_cells=1200),dict(energy_cells=600),dict(ion_transport="momentum"),
    dict(conductivity_model="drude"),dict(binary_diffusion=.1),dict(fmg=True),
    dict(tolerance=1.e-4),dict(wave_refinements=1),dict(anderson=10)])
def test_unavailable(kw):
    with pytest.raises(ValueError):project(**kw)


@pytest.mark.slow
def test_contract(actual):
    m=actual.metadata
    p=m["effective_parameters"]
    assert p["energy_cells"]==480 and p["outlet_backflow_policy"]=="reject"
    assert variable_class("outlet_backflow_policy")=="uncertainty"
    assert variable_class("r1_linear_tolerance")=="numerical"
    assert m["surface_growth_species"]["growth_9"]=="SiH3" and m["port_species"]["port_14"]=="Si2H6"
    audit=m["r1_audit"]
    assert audit["passed"] and audit["stationary_ok"] and audit["element_ok"]
    assert audit["checks"]["strict_utilization"] and audit["bound_resolved"]
    assert not actual.assessment["provenance"]["experimentally_validated"]
    assert actual.stats["witness_net_electron_growth_error"]==actual.stats["witness_growth_error"]
    assert m["knudsen"]["maxima"]["inlet"]==pytest.approx(actual.stats["Kn_gap_max"]*.085/.009)
    assert "knudsen_transition" in actual.warnings


@pytest.mark.slow
def test_controls_applied():
    r=project(silyl_sticking=.1,negative_ion_temperature=350.,relaxation=.54,
              tolerance=2.e-7,r1_linear_tolerance=1.e-6).solve()
    assert r.convergence["converged"]
    assert r.metadata["surface_kinetics_fidelity"]=="user_override_with_model_branches"
    assert r.metadata["r1_audit"]["transport_assumptions"]["negative_temperature"]==350.
    assert r.stats["residual"]<2.e-7 and r.stats["linear_defect"]<1.e-6
    assert r.metadata["effective_parameters"]["neutral_step"]==.54


@pytest.mark.slow
def test_cell_audit(actual):
    s=actual.stats
    assert s["gas_re"]>0 and s["flow_inertia_max"]>0 and s["pressure_variation_ratio"]>0
    assert s["gas_re"]==max(actual.nodes["Re_gap"])
    assert 0<s["flow_mass_error"]<1.e-6
    assert s["flow_mass_error"]==pytest.approx(abs(actual.nodes["mass_residual"]).sum()/s["inlet_kg_s"],abs=1.e-20)
    assert s["element_local_error"]!=s["neutral_residual"]
    for element in ("Si","H","Ar"):
        residual=actual.nodes["element_residual_"+element]
        assert s[element+"_local_signed_s"]==pytest.approx(residual.sum(),abs=1.)
        assert s[element+"_local_L1_s"]==pytest.approx(abs(residual).sum())
        assert s[element+"_local_peak_s"]==max(abs(residual))
        assert s[element+"_local_relative"]<1.e-5
    assert actual.series["exhaust_flow"].sum()==pytest.approx(s["exhaust_forward"]-s["exhaust_reverse"])
    assert s["inlet_reverse"]==s["exhaust_reverse"]==0.
    assert not s["inlet_backflow"] and not s["outlet_backflow"]


@pytest.mark.slow
def test_wall_energy(actual):
    m=actual.metadata;h=m["r1_audit"]["higher_silane"]
    assert "fraction" not in h and h["pair_wall_fraction"]>.9
    assert h["omitted_insertion_to_SiH2_loss_ratio"]==pytest.approx(h["omitted_insert_s"]/h["SiH2_loss_s"])
    assert h["Si2H6_exhaust_Si_fraction"]==pytest.approx(2*h["Si2H6_exhaust_s"]/m["ledger"]["Si"]["actual"])
    a=m["formation_audit"]
    assert a["audit_version"]==m["audit_version"]
    assert abs(sum(a["channels_W"].values())-a["gross_electronic_loss_W"])<1.e-10
    assert "H2 dissociation" in a["unmodeled"]
    assert a["grouped_W"]["H2_dissociation"] is None
    assert a["grouped_W"]["H2_ionization"]==a["channels_W"]["H2/2"]
    assert a["grouped_W"]["Ar_excitation"]>a["channels_W"]["Ar/8"]
    assert a["channels_W"]["H2/2"]>0 and a["secondary_available_W"]["qssa_H2"]>0
    old=m["thermochemistry_complete"]
    try:
        m["thermochemistry_complete"]=True
        assert r1_checks(actual)["formation_audit"]
    finally:m["thermochemistry_complete"]=old


@pytest.mark.slow
@pytest.mark.parametrize("field",["theta","deposition_cv","edge","element","port"])
def test_recheck(actual,tmp_path,field):
    file=actual.save(tmp_path/"raw.h5")
    with h5py.File(file,"r+") as h:
        meta=json.loads(h.attrs["summary"])
        if field=="theta":
            h["surface/theta_H_ads"][0]=1.2
            h["surface/theta_vacant"][0]=-.2
        elif field=="deposition_cv":meta["stats"]["deposition_cv"]+=.1
        elif field=="element":h["nodes/element_residual_H"][0]+=1.e20
        elif field=="port":h["series/exhaust_flow"][0]+=1.
        else:meta["metadata"]["wafer_deposition"]["edge_excluded"]["cv"]+=.1
        h.attrs["summary"]=json.dumps(meta)
    r=Result.load(file)
    assert "post_finish_check_failed" in r.assessment["warnings"]["numerical_invalid"]
    failure=dict(theta="coverage_bounds",deposition_cv="deposition_cv",element="element_projection",
                 port="ports",edge="stored_deposition")
    assert r.stats["post_finish_failed_"+failure[field]]==1.


@pytest.mark.slow
def test_policy_is_separate():
    fixed=dict(inlet_bc="fixed_mole_fraction",size=.005)
    a=project(**fixed).solve()
    b=project(**fixed,outlet_backflow_policy="inert_reservoir").solve()
    assert a.stats["exhaust_forward"]==0 and a.stats["exhaust_reverse"]>0
    # A reverse flow through a rejecting outlet fails only the policy check.
    assert a.metadata["r1_audit"]["stationary_ok"] and "reverse_policy" in a.metadata["r1_audit"]["failed"]
    assert b.convergence["converged"] and "reverse_policy" not in b.metadata["r1_audit"]["failed"]
    for r in (a,b):
        assert r.stats["outlet_backflow"] and not r.stats["inlet_backflow"]
        assert "outlet_backflow" in r.warnings and "feed_flux_mismatch" in r.warnings
    for k in a.nodes:np.testing.assert_array_equal(a.nodes[k],b.nodes[k])


@pytest.mark.slow
def test_ms_faces(actual):
    d=actual.series
    assert np.all(d["link_weight"]>0)
    m=maxwell_stefan(actual)
    assert m["faces"]==len(d["link_i"]) and len(m["species"])==9
    assert max(m["max_mass_defect_kg_s"].values())<1.e-15
    assert m["species"]["SiH3"]["wafer"]["MS_absolute_kg_s"]>0.


@pytest.mark.slow
def test_one_sided_limit_is_not_a_tolerance(actual,tmp_path):
    r=Result.load(actual.save(tmp_path/"trial.h5"))
    # Manufacture a recorded overdraw of a single ULP. A balance check
    # with a relative tolerance must not grant this strict bound.
    raw=float(np.nextafter(1.,2.))
    r.metadata["ledger"]["Si"]["eta_actual"]=raw
    silane.audit(r)
    assert "post_finish_check_failed" in r.assessment["warnings"]["numerical_invalid"] and "silicon_budget" in r.warnings
    assert not r.metadata["r1_audit"]["checks"]["strict_utilization"]
    assert r.metadata["ledger"]["Si"]["eta_actual"]==raw


@pytest.mark.slow
def test_reference_port_ledger():
    r=Project.from_template("icp_sih4_ar").set_parameters(size=.009).solve()
    assert r.convergence["converged"]
    assert silane.inlet_silicon(r.series)==r.metadata["ledger"]["Si"]["actual"]
    assert r.metadata["formation_audit"]["unassigned_energy_W"]==r.stats["unassigned_energy_W"]
    assert r.metadata["witness_quantities"]["growth"].startswith("net_electron_growth")
    assert r.stats["gas_re"]>0 and np.all(r.series["link_weight"]>0)


@pytest.mark.slow
def test_zero_gradient_singularity_is_flagged(actual):
    from extraordinaryfem.silane_physics import knudsen
    copy={k:v.copy() for k,v in actual.nodes.items()}
    k=int(actual.series["link_i"][0])
    copy["SiH3"][actual.mesh.kernel.gas_nodes[k]]=0.
    report=knudsen(actual.model,actual.mesh,dict(nodes=copy,series=actual.series,stats=actual.stats.copy(),warnings=[]))
    assert report["maxima"]["SiH3"] is None
    assert report["undefined"]["SiH3"]==1 and report["warning"]=="knudsen_invalid"
