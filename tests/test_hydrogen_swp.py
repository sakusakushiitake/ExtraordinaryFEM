"""Checks of the hydrogen collision data, rate moments, inventories and ports."""
from pathlib import Path
import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem import hydrogen as h, oxygen
from extraordinaryfem.chemistry import EV, KB
from extraordinaryfem.mixtures import data_directory, PINS
from extraordinaryfem.studies import variable_class


data=data_directory()
requires_data=pytest.mark.skipif(not all((Path(data)/k).is_file() for k in PINS if k.startswith(("H2_","He_"))),
                                 reason="External hydrogen/helium data absent")


@pytest.mark.parametrize("v,threshold,peak",((0,3.72,3.22e-25),(1,3.21,5.18e-24),(2,2.72,4.16e-23)))
def test_discrete_thresholds(v,threshold,peak):
    assert h.attachment(threshold-.001,v)==0.
    assert h.attachment(threshold,v)==pytest.approx(peak,abs=1.e-35)
    assert h.attachment(threshold+.45,v)==pytest.approx(peak/np.e,abs=1.e-35)
    assert h.detachment(.7)==0 and h.detachment(5.)>0.
    # Exact integral for a constant distribution, including an energy bin
    # whose centre lies below the physical threshold.
    du=.05
    u=du*(np.arange(1000)+.5)
    a=h.attachment_average(u,du,threshold,lambda x:h.attachment(x,v))
    expected=peak*.45*(threshold+.45)
    assert abs(du*(u@a)/expected-1.)<1.e-6
    assert np.all(a[u+.5*du<=threshold]==0)


def test_hydrogen_atom():
    blocks=h.atom_blocks()
    assert len(blocks)==6 and blocks[-1].multiplicity==2
    assert all(np.all(b.sigma>=0) and np.all(np.diff(b.energy)>0) for b in blocks)
    assert np.interp(1.,blocks[0].energy,blocks[0].sigma)==pytest.approx(2.446e-19,abs=1.e-22)
    assert np.interp(12.,blocks[1].energy,blocks[1].sigma)==pytest.approx(.5025e-20,abs=1.e-29)
    assert blocks[-1].threshold==13.6 and blocks[-1].sigma[0]==0.
    for orig,longer in zip(blocks,h.atom_blocks(240.)):
        assert longer.energy[-1]==240. and np.all(longer.sigma>=0)
        assert np.all(np.diff(longer.energy)>0.)
        np.testing.assert_array_equal(orig.sigma,longer.sigma[:len(orig.sigma)])
    assert h.atom_blocks(240.)[0].sigma[-1]==blocks[0].sigma[-1]
    with pytest.raises(ValueError):h.atom_blocks(241.)
    with pytest.raises(ValueError,match="hydrogen"):Project.from_template("swp_50ohm").set_parameters(h2_energy_max_ev=180.)


@requires_data
def test_high_field_hydrogen_cutoff():
    p=Project.from_template("swp_he_h2")
    first=oxygen.OxygenCache(p.model.parameters,oxygen._chemistry(p.model.parameters))
    p.set_parameters(h2_energy_max_ev="180 eV",energy_cells=3600)
    ext=oxygen.OxygenCache(p.model.parameters,oxygen._chemistry(p.model.parameters))
    assert ext.max_ev/ext.n==first.max_ev/first.n and ext.model_key!=first.model_key
    for provider in (first,ext):
        state=provider.state([.1,.0625,300.],11.)
        gas=provider._gas(state)
        record=gas.direct(9700.)
        if provider is first:
            assert "Insufficient energy cutoff" in record["status"]
        else:
            assert record["status"]=="ok" and record["tail_probability"]<1.e-6


@pytest.mark.parametrize("template",("swp_ar_h2","swp_he_h2"))
def test_reactions(template):
    p=Project.from_template(template)
    he=template=="swp_he_h2"
    net=h.mechanism(p.model.parameters).compile()
    assert len(net.names)==13 and net.z[:7]==[-1,1,1,1,1,1,-1]
    assert net.names[5]==("HeH_plus" if he else "ArH_plus")
    assert "impact_H2_26" in net.reactions and "impact_v2_attach" in net.reactions
    assert variable_class("wall_h_recombination")=="calibration"
    assert h.mobility(p.model.parameters)[1].shape==(6,3)
    assert p.species_catalog()["mechanism_digest"]==net.digest
    p.set_parameters(**{"gas.H2":.75})
    assert p.model.parameters.gas[("He" if he else "Ar")]==.25
    with pytest.raises(ValueError):
        p.set_parameters(wall_h_recombination=1.1)
    if not he:
        with pytest.raises(ValueError):
            p.set_parameters(he_h2_penning_fraction=.1)


@requires_data
def test_rotational_faces():
    p=Project.from_template("swp_he_h2").model.parameters
    cache=oxygen.OxygenCache(p,oxygen._chemistry(p))
    state=cache.state((.1,.03,300.),3.)
    g=cache._gas(state)
    assert g.kernel.last_up==0
    record,raw=cache._record(g,500.,cache._options(state),retain=True)
    assert abs(raw["energy_error"])<1.e-9
    assert raw["rotation_N"]==pytest.approx(raw["costs"]["H2/rotation"]*.097,rel=1.e-9,abs=1.e-29)
    assert record["k/v2/attach"]>record["k/v1/attach"]>record["k/H2/26"]>0.
    cache.thermal_rotation=()
    ref=cache._gas(state)
    assert ref.kernel.last_up>0
    exact=ref.direct(500.)
    for k in ("temperature","ionization_N","attachment_N","mobility_ac_real_N"):
        assert raw[k]==pytest.approx(exact[k],rel=.005,abs=1.e-30)


@pytest.mark.slow
@requires_data
@pytest.mark.parametrize("template",("swp_ar_h2","swp_he_h2"))
def test_hydrogen_discharge(template,tmp_path):
    p=Project.from_template(template)
    r=p.solve()
    assert r.assessment["numerical_converged"] and r.assessment["conservation_passed"],r.warnings
    assert not r.assessment["design_eligible"] and "hydrogen_transport" in r.warnings
    n=r.nodes
    g=r.mesh.kernel.gas_nodes
    names=h.names(p.model.parameters)
    for key in names:
        assert np.min(n[key][g])>=0.
    np.testing.assert_allclose(sum(n[k][g] for k in names[1:]),p.model.parameters.pressure/(KB*n["Tg"][g]),rtol=1.e-10)
    np.testing.assert_allclose((sum(n[k] for k in names[1:6])-n["H_minus"]-n["ne"])[g]*EV,
                               n["space_charge"][g],atol=1.e-16,rtol=1.e-8)
    np.testing.assert_allclose(sum(r.series[k+"_flux"] for k in names[1:6]),r.series["ion_flux"],rtol=1.e-11)
    assert r.stats["R_att_s"]>0. and abs(r.stats["negative_balance_error"])<1.e-5
    assert r.stats["H2_v1_avg"]>r.stats["H2_v2_avg"]>0.
    assert r.wafer.uniformity("H_flux")["mean"]>0.
    assert r.stats["absorbed"]==pytest.approx(500.,rel=1.e-10)
    saved=Result.load(r.export(tmp_path/"hydrogen.h5"))
    assert r.solution_id()==saved.solution_id() and saved.assessment==r.assessment
    point=saved.eedf_at(.02,.05)
    assert point["integral"]==pytest.approx(1.,rel=1.e-8)
    assert set(point["targets"])=={h.noble(p.model.parameters),"H2","H"}
    assert saved.wave_solution().stats["absorbed"]==pytest.approx(500.,rel=1.e-9)
    assert set(names[1:7])<=saved.initial_state().keys()
