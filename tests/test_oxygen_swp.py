"""Two-way microwave/oxygen transport, verified against prescribed-load solves."""
import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem import helium_oxygen, oxygen
from extraordinaryfem.mixtures import data_directory
from extraordinaryfem.studies import compatible


def test_oxygen_driver_contract():
    ar=Project.from_template("swp_ar_o2")
    he=Project.from_template("swp_he_o2").set_parameters(**{"gas.O2":.4})
    assert he.model.parameters.gas=={"He":.6,"O2":.4}
    assert not compatible(ar.model,he.model)
    for options in (dict(bias_mode="power"),dict(wave_refinements=1),dict(nonlocal_broadening=.1),
                    dict(conductivity_model="drude"),dict(ion_samples=100),dict(ne_initial=0)):
        with pytest.raises(ValueError):
            Project(ar.model).set_parameters(**options)
    for gas in ({"He":.8,"O2":.1,"Ar":.1},{"O2":.8,"N2":.2}):
        with pytest.raises(ValueError):
            Project(ar.model).set_parameters(gas=gas)
    with pytest.raises(ValueError):
        Project.from_template("icp_ar_o2").set_parameters(mode="swp")
    with pytest.raises(ValueError):
        Project(he.model).set_parameters(**{"gas.Ar":.2})


def test_helium_network():
    params=Project.from_template("swp_he_o2").model.parameters
    reactions=helium_oxygen.mechanism(params)
    net=reactions.compile()
    assert net.names[1]=="He_plus" and net.names[9]=="He_meta"
    assert not any("Ar" in k for k in net.names)
    assert {"penning_mol","penning_atom","exchange_split","impact_He_43"}<=set(net.reactions)
    penning=next(r for r in reactions.reactions if r.id=="penning_mol")
    assert penning.products=={"He":1,"O2_plus":1,"e":1}
    assert helium_oxygen.mobility()[0,0]>oxygen.reduced_mobility()[0,0]
    assert np.allclose(helium_oxygen.mobility()[1:,1:],oxygen.reduced_mobility()[1:,1:])


@pytest.mark.slow
@pytest.mark.parametrize("template",["swp_ar_o2","swp_he_o2"])
def test_coupled_and_frozen(template,tmp_path):
    helium=template=="swp_he_o2"
    if helium and not (data_directory()/"He_LXCat.txt").is_file():
        pytest.skip("External He file absent")
    p=Project.from_template(template)
    r=p.solve()
    assert r.assessment["conservation_passed"] and r.assessment["numerical_converged"],r.summary()
    assert not r.assessment["design_eligible"] and r.assessment["research_only"]
    assert r.stats["tm_fraction"]==1. and r.stats["pseudo_inverse_dt"]==0.
    assert r.stats["absorbed"]==pytest.approx(p.model.parameters.microwave_power,rel=1e-10)
    assert 0.<r.stats["alpha_inventory"] and r.stats["R_att_s"]>0.
    assert r.wafer.uniformity("O_flux")["mean"]>0.
    assert abs(r.stats["combined_energy_error"])<1.e-3
    if helium:
        assert "He_plus_flux" in r.series and "Ar_plus" not in r.nodes and "helium_oxygen" in r.warnings
        assert 0.<r.stats["penning_electron_source_fraction"]<1.
    loaded=Result.load(r.export(tmp_path/"discharge.h5"))
    assert r.solution_id()==loaded.solution_id()
    assert loaded.eedf_at(.05,.04)["integral"]==pytest.approx(1.,rel=1.e-9)
    frozen=loaded.wave_solution(microwave_reference="incident",microwave_power=r.stats["incident"])
    assert frozen.stats["absorbed"]==pytest.approx(r.stats["absorbed"],rel=1.e-8)
    np.testing.assert_allclose(r.nodes["q_mw"],frozen.nodes["q_mw"],rtol=1e-7,atol=1.e-6)
    assert "O_minus" not in frozen.nodes
    assert Result.load(frozen.export(tmp_path/"wave.h5")).convergence["converged"]
    if helium:
        with pytest.raises(ValueError,match="GeneralPlasma"):
            Project.from_template("swp_ar_o2").solve(initial=r)
    else:
        q=Project(r.model).set_parameters(wave_pressure=3.,pressure_poles=4)
        thermal=q.solve(initial=r)
        assert thermal.convergence["converged"] and "kinetic_pressure" in thermal.warnings
        np.testing.assert_allclose(thermal.wave_solution().cells["q_mw"],thermal.cells["q_mw"],
                                   rtol=1.e-7,atol=1.e-6)


@pytest.mark.slow
def test_incident_recovery():
    p=Project.from_template("swp_ar_o2").set_parameters(microwave_reference="incident")
    r=p.solve(auto_continue=True)
    assert r.convergence["converged"] and r.assessment["conservation_passed"]
    assert r.model.parameters.microwave_reference=="incident"
    assert r.stats["incident"]==pytest.approx(500.)
    meta=r.metadata["auto_continuation"]
    assert meta["completed"] and meta["target_reached"]
    if meta["used"]:
        assert [s["microwave_reference"] for s in meta["stages"]]==["absorbed","incident"]
