import numpy as np
import pytest
from extraordinaryfem import Project,Result
from extraordinaryfem.network import Mechanism,Reaction,REACTION_MAP
from extraordinaryfem.chemistry import EV

def test_mechanism_conservation_and_rates():
    assert len(Mechanism().processes)>=14
    assert REACTION_MAP["Ar_to_C"].rate(300)==pytest.approx(3.2e-17,abs=1.e-24)
    d=dict(name="CUSTOM",reactants={"Ar_meta":1},products={"Ar":1},prefactor=1.e4,
           exponent=.5,activation_ev=1.,temperature="electron",source="constructed test")
    reaction=Reaction(**d)
    assert reaction.rate(4.)==pytest.approx(2.e4*np.exp(-.25))
    for bad,pattern in [
        (dict(products={"Ar_plus":1}),"charge"),
        (dict(products={"Ar":1,"N2":1}),"violates N"),
        (dict(products={"N2":1}),"violates Ar"),
        (dict(reactants={"Ar_meta":4}),"order three"),
        (dict(products={"unknown":1}),"unknown species"),
        (dict(name="Ar_to_C"),"Duplicate")]:
        with pytest.raises(ValueError,match=pattern):Mechanism(reactions=[d|bad])
    with pytest.raises(ValueError):Mechanism(multipliers={"undefined":2})
    with pytest.raises(ValueError):Mechanism(surfaces={"wall":{"loss_probability":{"N":1.2}}})
    with pytest.raises(ValueError):Mechanism(surfaces={"wafer":{"loss_probability":{"Ar_plus":.1}}})

def test_custom_state_and_wall_balance(tmp_path):
    tracer=dict(name="N2_test",nitrogen=2,quench=.8)
    m=Mechanism(tracers=[tracer],include_rate_fields=True,
        reactions=[dict(name="test_branch",reactants={"N2_A":1},products={"N2_test":1},
                        prefactor=200.,source="synthetic conservation test"),
                   dict(name="test_return",reactants={"N2_test":1},products={"N2":1},
                        prefactor=1.e4,gas_heat_ev=.1,source="synthetic conservation test")],
        surfaces={"wafer":{"loss_probability":{"N":.16},"temperature":375,"n2_ion_dissociation":.3},
                  "window":{"loss_probability":{"N":.002}}})
    p=Project.from_template().set_parameters(mechanism=m,tolerance=.0002)
    p.save(tmp_path/"model.json")
    r=Project.load(tmp_path/"model.json").solve()
    assert r.convergence["converged"]
    full=Result.load(r.export(tmp_path/"result.h5"))
    assert full.model.mechanism==m
    assert "N2_test" in full.initial_state()
    np.testing.assert_allclose(r.nodes["rate_test_branch"],200*r.nodes["N2_A"],rtol=1e-10)
    assert r.wafer.uniformity("N2_test_flux")["mean"]>0
    assert r.stats["N_wall_source_s"]>0
    for name in ("N2_test","Ar_meta","N2_A","N2_B","N2_C","N"):
        assert abs(r.stats[name+"_balance_error"])<.003
    assert abs(r.stats["gas_energy_error"])<.01
    assert r.stats["reaction_radiation_W"]>0.
    assert r.stats["event_test_branch_s"]==pytest.approx(r.stats["N2_test_production_s"])
    assert r.stats["N_wafer_loss_s"]==pytest.approx(.16*(r.wafer["N_flux"]@r.wafer["area"]))
    assert r.stats["N2_test_wafer_loss_s"]==pytest.approx(.8*(r.wafer["N2_test_flux"]@r.wafer["area"]))
    g=r.mesh.kernel
    assert r.stats["reaction_radiation_W"]==pytest.approx(r.nodes["q_radiation"][g.gas_nodes]@g.volumes)

def test_dotted_parameters():
    p=Project.from_template().set_parameters(**{"gas.N2":.2,"mechanism.multipliers.Ar_to_C":0,
        "mechanism.surfaces.window.temperature":"400 K",
        "mechanism.surfaces.wall.loss_probability.N":.2,"slot_radii.0":"65 mm"})
    assert p.model.parameters.gas=={"Ar":.8,"N2":.2}
    assert p.model.geometry.slot_radii[0]==.065
    assert p.model.mechanism.multipliers["Ar_to_C"]==0.
    assert p.model.mechanism.surfaces.window.temperature==400.
    for k in ["gas.H2","mechanism.unknown.value","slot_radii.3","mechanism.multipliers.unknown"]:
        with pytest.raises(ValueError):p.set_parameters(**{k:.8})
