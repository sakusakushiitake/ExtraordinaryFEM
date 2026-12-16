import numpy as np
import pytest

from extraordinaryfem import Project
from validation.kinetic_pressure import transfer,column
from extraordinaryfem.refinement import integrals


@pytest.mark.parametrize("order,bound",[(4,.025),(6,.0062),(8,.001),(10,.0002)])
def test_kinetic_pressure_transfer(order,bound):
    info=transfer(order)
    assert info["loss_min"]>=0 and info["passivity_error"]<2.e-13
    assert info["relative_k_005_1p5"]<bound


def test_weak_pressure_solution():
    a,b=column(6,6),column(6,12)
    assert b["pressure_discretization"]<a["pressure_discretization"]/3.
    assert b["density_maxwellian"]<.01
    assert b["mixing_discretization"]<.001
    assert b["linear_residual"]<1.e-11


@pytest.mark.parametrize("coherent,reference",[(True,"incident"),(False,"absorbed")])
def test_phase_mixing_is_passive_and_in_response_forms(coherent,reference):
    q=Project.from_template("swp_50ohm").set_parameters(
        size=.009,mode="microwave",wave_pressure=3.,pressure_poles=4,
        phase_deg=37.,coherent=coherent,ne_initial=7e15,collision_frequency=1.2e8,
        microwave_reference=reference,microwave_power=30.)
    r=q.solve()
    w=integrals(r.mesh)[1]
    v=r.stats
    assert v["phase_mixing_W"]>0.
    assert v["absorbed"]==pytest.approx(v["collisional_mw_W"]+v["phase_mixing_W"],rel=2e-10)
    assert np.all(r.cells["q_phase_mixing"]>=0)
    assert r.cells["q_phase_mixing"]@w==pytest.approx(v["phase_mixing_W"],rel=2e-10)
    assert r.cells["q_mw"]@w==pytest.approx(v["absorbed"],rel=2e-10)
    assert abs(v["em_error"])<1.e-9 and v["pressure_global_error"]<1.e-9
    assert v["pressure_poles"]==4
    if reference=="absorbed":assert v["absorbed"]==pytest.approx(30.)
    m=r.mesh.kernel
    assert r.nodes["q_mw"][m.gas_nodes]@m.volumes==pytest.approx(v["absorbed"],rel=2e-10)


    row=r.microwave.scan(q.model.parameters.inner_power_fraction,coherent=coherent,
                          phase_deg=37.,power=v["incident"],reference="incident")
    assert row["absorbed"]==pytest.approx(v["absorbed"],rel=1e-9)
    assert r.microwave.scan()["absorbed"]==pytest.approx(v["absorbed"],rel=1e-9)


@pytest.mark.parametrize("order",[4,8])
def test_schur_elimination_reproduces_both_ports(order):
    p=Project.from_template("swp_50ohm").set_parameters(size=.010,mode="microwave",
        wave_pressure=3.,pressure_poles=order,ne_initial=3e16,collision_frequency=2.2e8,microwave_frequency=2.e9)
    r=p.solve()
    v=p.set_parameters(pressure_solver="direct").solve()
    assert r.stats["pressure_iterations"]>0
    assert "pressure_iterations" not in v.stats
    assert r.stats["linear_residual"]<2e-10
    for k in ["absorbed","phase_mixing_W","collisional_mw_W","reflected"]:
        assert r.stats[k]==pytest.approx(v.stats[k],rel=1.e-8)
    for k in ["E_rms","q_mw","q_phase_mixing","pressure_flux_r","pressure_flux_z"]:
        ref=v.cells[k]
        assert np.linalg.norm(ref-r.cells[k])<3.e-8*np.linalg.norm(ref)
