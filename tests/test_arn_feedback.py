"""Independent checks on conditional mixed-ion chemistry and physical transport."""
import numpy as np
import pytest
from pydantic import ValidationError

from extraordinaryfem import ArNIonRates,Project,Result
from extraordinaryfem.arn import POSITIVE,ArNRates,chemistry,ArNState,TRACERS
from extraordinaryfem.config import Model
from extraordinaryfem.result import units
from extraordinaryfem.studies import variable_class


def parent(**params):
    return Project.from_template("kang_2011").set_parameters(size=.012,pressure=100.,gas={"Ar":.5,"N2":.5},
        cluster_ions="n3_n4",max_iterations=700,tolerance=1.e-4,**params)


ASSUMPTIONS=ArNIonRates(arn2_assoc_m6_s=1.e-43,arn_plus_ct_m3_s=2.e-21,
    arn2_break_m3_s=1.e-18,arn2_to_arn_s=2.e3,arn_to_arn2_m6_s=5.e-43,
    arn_plus_dr_m3_s=3.e-13,arn2_plus_dr_m3_s=1.e-13,arn_plus_cross_section_m2=1.e-19)


def test_conditional_controls_and_legacy_defaults():
    assert "arn_ions" not in Model().parameters.model_dump() and "arn_ions" not in Model().native()
    assert variable_class("arn_ions")=="uncertainty"
    for params in (dict(arn_ions={},cluster_ions="n4"),dict(arn_ions={},gas={"Ar":1.}),
                   dict(arn_ions={"arn2_assoc_m6_s":-1.}),dict(arn_ions={"ar2_assoc_scale":-1}),
                   dict(arn_ions={"arn_ionize_m3_s":1.e-17}),dict(arn_ions={"momentum_m2":0.})):
        with pytest.raises(ValidationError):parent().set_parameters(**params)
    p=parent().set_parameters(**{"arn_ions.arn2_assoc_m6_s":"1e-43"})
    assert p.model.native()["arn2_assoc_m6_s"]==1.e-43
    assert p.model.parameters.arn_ions.arn_plus_ct_m3_s is None
    assert any(w["code"]=="arn_sensitivity" for w in p.validate()["warnings"])
    with pytest.raises(ValueError):p.set_parameters(**{"arn_ions.tpyO":2.e-16})
    with pytest.raises(ValueError):parent().set_parameters(arn_ions=ArNRates(arn_assoc_m6_s=1.e-44))
    rates={"arn2_assoc_m6_s":1.e-45}
    check=parent().set_parameters(**{"arn_ions.arn2_assoc_m6_s":1.e-43,"arn_ions":rates})
    assert check.model.parameters.arn_ions.arn2_assoc_m6_s==1.e-43 and rates["arn2_assoc_m6_s"]==1.e-45
    high=parent().with_ar_n2_physics("high_pressure",**{"arn_ions.arn2_assoc_m6_s":1.e-43})
    assert high.model.parameters.arn_ions.arn2_assoc_m6_s==1.e-43
    p.with_ar_n2_physics("validated")
    assert "arn_ions" not in p.model.native()


def test_ion_inventory_is_balanced_and_skips_unknown_rates():
    p=parent(arn_ions={"arn2_assoc_m6_s":1.e-43})
    table=p.species_catalog()
    ids={s["id"] for s in table["species"] if s["charge"]>0}
    assert ids=={"Ar_plus","N_plus","N2_plus","N4_plus","N3_plus",*POSITIVE}
    rx={e["id"]:e for e in table["reactions"]}
    assert rx["candidate_arn2_assoc"]["coefficient"]==1.e-43
    assert rx["candidate_arn2_assoc"]["third_body"]=={"Ar":1.,"N2":1.}
    assert "candidate_arn_ct" not in rx and "candidate_arn_dr" not in rx
    assert rx["return_ArN2_plus"]["products"]=={"Ar":1,"N2":1}
    assert table["sources"]["arn_ions"]["evaluated"]==["ArN2_plus","Ar2_plus"]
    assert variable_class("arn_ions.arn2_assoc_m6_s")=="uncertainty"
    assert p.with_ar_n2_physics("high_pressure",arn_ions=ASSUMPTIONS).species_catalog()["mechanism_digest"]!=table["mechanism_digest"]


@pytest.fixture(scope="module")
def reservoir():
    base=parent().solve()
    assert base.convergence["converged"]
    return base


@pytest.mark.slow
def test_zero_target_limit_and_opt_in(reservoir):
    r=parent(arn_ions=dict(ar2_assoc_scale=0.,arn2_assoc_m6_s=0.)).solve(initial=reservoir)
    assert r.assessment["numerical_converged"] and r.assessment["conservation_passed"]
    for k in POSITIVE:
        np.testing.assert_array_equal(r.nodes[k],0.)
    for k in ("ne_avg","Te_max","absorbed","wall_ions_s"):
        assert r.stats[k]==pytest.approx(reservoir.stats[k],rel=.001)
    assert r.metadata["arn_ions"]["evaluated"]==["ArN2_plus","Ar2_plus"]
    assert r.stats["arn_balance_error"]==0.
    assert not r.assessment["design_eligible"] and not r.assessment["recommendation_eligible"]


def test_trace_species_converge_on_their_own_scale():
    base=parent().set_parameters(pressure=10.,tolerance=.001).solve()
    p=Project(base.model).set_parameters(arn_ions={"arn2_assoc_m6_s":1.e-45})
    r=p.solve(initial=base)
    assert r.assessment["numerical_converged"] and r.assessment["conservation_passed"]
    assert r.stats["ArN2_plus_source_s"]>1.
    assert r.series["history_arn_balance_error"][0]>.9
    assert r.stats["arn_balance_error"]<.001
    assert abs(r.stats["ArN2_plus_balance_error"])<.001


@pytest.mark.slow
def test_new_daughter_ion_has_no_initial_parent():
    base=Project.from_template("swp_50ohm").set_parameters(size=.008,cluster_ions="n3_n4").solve()
    p=Project(base.model).set_parameters(arn_ions={"arn2_assoc_m6_s":1.e-43,"arn2_to_arn_s":1000.,
                                                    "arn2_plus_dr_m3_s":1.e-13,"arn_plus_dr_m3_s":1.e-13})
    r=p.solve(initial=base)
    assert r.assessment["numerical_converged"] and r.assessment["conservation_passed"]
    assert r.stats["ArN_plus_source_s"]>0.
    assert r.stats["ArN_plus_source_s"]==pytest.approx(r.stats["arn2_to_arn_s"])


@pytest.fixture(scope="module")
def coupled(reservoir):
    return parent(arn_ions=ASSUMPTIONS).solve(initial=reservoir)


def check_species(r):
    assert r.assessment["numerical_converged"],r.convergence
    assert r.assessment["conservation_passed"],r.assessment
    names=r.metadata["cluster_ions"]["ions"]
    assert len(names)==8 and set(POSITIVE)<=set(names)
    s=r.stats
    np.testing.assert_allclose(sum(r.series[k+"_flux"] for k in names),r.series["ion_flux"],rtol=1.e-12)
    assert sum(s[k+"_wall_flux_s"] for k in names)==pytest.approx(s["wall_ions_s"],rel=1.e-12)
    assert s["arn_balance_error"]<.001
    for k in POSITIVE:
        assert r.nodes[k].max()>0 and r.nodes[k].min()>=0.
        assert units(k)=="m⁻³" and units(k+"_flux")=="m⁻² s⁻¹"
        loss=sum(s[k+suffix] for suffix in ("_transfer_out_s","_recomb_s","_wall_flux_s"))
        assert s[k+"_source_s"]==pytest.approx(loss+s.get(k+"_storage_s",0.),rel=.001)
        assert s[k+"_wafer_flux_s"]==pytest.approx(r.series[k+"_flux"]@r.series["area"],rel=1.e-10)
    assert abs(s["particle_error"])<.001 and abs(s["N_balance_error"])<.001


@pytest.mark.slow
def test_coupled_reactions_and_export(coupled,tmp_path):
    check_species(coupled)
    p=coupled.metadata["arn_ions"]
    assert p["evaluated"]==list(POSITIVE) and not p["recommendation_eligible"]
    assert coupled.assessment["research_only"] and "arn_sensitivity" in coupled.warnings
    assert abs(coupled.stats["energy_error"])<.001
    path=coupled.export(tmp_path/"eight-ion.h5")
    r=Result.load(path)
    assert r.solution_id()==coupled.solution_id()
    assert set(POSITIVE)<=set(r.initial_state())
    assert r.model.parameters.arn_ions==ASSUMPTIONS
    assert r.metadata["arn_ions"]==p
    with pytest.raises(ValueError,match="counting"):
        r.screen_arn()
    r.stats["arn_balance_error"]=.011
    assert not r.assessment["conservation_passed"]


@pytest.mark.slow
@pytest.mark.parametrize("transport",["poisson","ambipolar","momentum"])
def test_ion_block_and_neutral_complement(transport,coupled):
    options=dict(ion_transport="momentum") if transport=="momentum" else dict(transport_model=transport)
    r=parent(arn_ions=ASSUMPTIONS,gas_model="mixture",**options).solve(initial=coupled)
    check_species(r)
    assert abs(r.stats["element_error"])<1.e-8 and r.stats["element_local_error"]<.001
    if transport=="momentum":
        assert all(k+"_ur" in r.nodes and k+"_uz" in r.nodes for k in POSITIVE)


@pytest.mark.slow
def test_frozen_and_coupled_rate_normalization(coupled):
    from extraordinaryfem.arn import _chemistry
    r=coupled
    g=r.mesh.kernel.gas_nodes
    v=np.asarray(r.mesh.kernel.volumes)
    bath={k:r.nodes[k][g] for k in ("Ar","N2","N","Ar_meta","Ar_plus","N2_plus","ne","Te","Tg")}
    rates=ArNRates(**ASSUMPTIONS.model_dump())
    _,_,freq=_chemistry(bath,rates)
    for channel,ledger,parent_species in (
        ("ar2_assoc","ar2_assoc_s",None),("arn_ct","arn_ct_s",None),
        ("arn2_assoc","arn2_assoc_s",None),("arn2_break","arn2_break_s","ArN2_plus"),
        ("arn2_to_arn","arn2_to_arn_s","ArN2_plus"),("arn_to_arn2","arn_to_arn2_s","ArN_plus"),
        ("ar2_dr","Ar2_plus_recomb_s","Ar2_plus"),("arn_dr","ArN_plus_recomb_s","ArN_plus"),
        ("arn2_dr","ArN2_plus_recomb_s","ArN2_plus")):
        rate=freq[channel]*(1. if parent_species is None else r.nodes[parent_species][g])
        assert r.stats[ledger]==pytest.approx(v@rate,rel=2.e-10)
    # Check the chemical stoichiometry independently of the bulk solver.
    k=int(bath["ne"].argmax())
    state=ArNState(**{key:x[k] for key,x in bath.items()},gap_m=.1,radius_m=.1)
    network=chemistry(state,rates).compile()
    assert set(TRACERS)<=set(network.names)


@pytest.mark.slow
def test_coupled_charge_storage_and_freezing():
    p=Project.from_template("swp_50ohm").set_parameters(size=.008,cluster_ions="n3_n4",
        arn_ions=ASSUMPTIONS,inner_power_fraction=1.,max_iterations=500,tolerance=1.e-4)
    base=p.solve()
    check_species(base)
    w=base.wave_solution(wave_pressure=3.)
    assert w.model.parameters.arn_ions is None
    assert w.assessment["conservation_passed"]
    r=p.solve_pulsed(initial=base,power_on=500.,power_off=400.,duty=.5,frequency=1.e5,steps_per_cycle=4)
    check_species(r)
    for key in POSITIVE:
        assert r.series["pulse_"+key].shape==(4,)
        assert r.stats[key+"_storage_s"]!=0.
    with pytest.raises(ValueError,match="equations"):
        p.set_parameters(arn_ions=None).solve_pulsed(initial=r,power_on=500.,frequency=1.e5,duty=.5)


@pytest.mark.slow
def test_sheath_trajectories_include_populated_candidates():
    from extraordinaryfem.ions import IONS
    p=Project.from_template("swp_50ohm").set_parameters(size=.008,powered_ring_width=.008,
        cluster_ions="n3_n4",arn_ions=ASSUMPTIONS,inner_power_fraction=1.,max_iterations=500,
        ion_samples=256,ion_collisions="off",compute_device="cpu")
    r=p.solve()
    assert r.convergence["converged"]
    assert set(POSITIVE)<=set(r.metadata["ion_transport"]["tracked_species"])
    assert not r.metadata["ion_transport"]["partial_result"]
    assert all(k+"_iedf" in r.series for k in POSITIVE)
    opts=dict(samples=128,phases=16,bins=12,axial_cells=28,radial_cells=18,guard_cells=6,collisions="off")
    all_ions=r.edge_sheath(**opts)
    assert set(POSITIVE)<=set(all_ions.history) and not all_ions.metadata["partial_result"]
    limited=r.edge_sheath(ions=list(IONS),**opts)
    assert set(limited.metadata["omitted_species"])==set(POSITIVE)
    assert "ion_species_omitted" in limited.warnings
