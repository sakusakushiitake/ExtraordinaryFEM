import numpy as np
import pytest
from extraordinaryfem import Project,_core
from validation.fields import (cavity,coax,magnet,electrodes,reflection,surface,rectangle,VACUUM,
    WAFER,FLOAT,AXIS,INSULATOR,GROUND,epsilon_0)

def test_sg_bernoulli():
    x=np.array([-1000,-8.,-.001,-1e-7,0.,1e-8,.005,21.,1300.])
    f=_core.bernoulli(x)
    assert np.isfinite(f).all() and np.all(f>=0)
    np.testing.assert_allclose(f+x,_core.bernoulli(-x),atol=1e-14)
    assert f[4]==1

def test_charge_dc_contact():
    assert max(electrodes(40).values())<2e-8

def test_amg_solve():
    p=Project.from_template("parallel_plate").set_parameters(linear_solver="amg")
    a=p.solve()
    np.testing.assert_allclose(a.nodes["potential"],100*(1-a.mesh.points[:,1]/.13),atol=1e-6)

def test_floating_electrode():
    mesh=rectangle(np.linspace(0,.1,15),np.linspace(0,.05,21),(AXIS,INSULATOR,FLOAT,GROUND))
    q=epsilon_0*np.pi*.1**2/.05*30
    r=mesh.kernel.field("scalar",dict(float_charge=q),[VACUUM])
    assert r["stats"]["float_voltage"]==pytest.approx(30.)

def test_magnetostatic_convergence():
    a,b=magnet(48),magnet(96)
    assert b["A_error"]<.001 and b["energy_error"]<.001
    assert b["B_l2_error"] < .51*a["B_l2_error"]

@pytest.mark.parametrize("engine",["tm","mfem"])
@pytest.mark.parametrize("freq",[915e6,2e9,2.45e9])
def test_coax_short(engine,freq):
    if engine=="mfem" and not _core.mfem:pytest.skip("not configured")
    values=reflection(24,freq,engine)
    assert values["s11_abs_error"]<.001
    assert values["power_error"]<1e-8

def test_through_port():
    s=coax(24,False).kernel.field("tm",dict(power=500,frequency=915e6),[VACUUM])["stats"]
    assert abs(complex(s["s11_re"],s["s11_im"]))<.001
    assert abs(complex(s["s21_re"],s["s21_im"]))==pytest.approx(1.,abs=.001)
    assert s["s21_im"]==pytest.approx(s["s12_im"],abs=1e-8)

@pytest.mark.parametrize("mode",["cavity_te","cavity_tm"])
def test_cylindrical_eigenmode(mode):
    s=cavity(mode)
    assert s["error"]<.002 and s["residual"]<1e-8

def test_surface_dispersion():
    s=surface(h=.002)
    assert s["error"]<.002 and s["residual"]<1e-8

def test_tm_power_and_local_phase_vector():
    m=coax(24,False)
    o=m.kernel.field("tm",dict(power=500,frequency=915e6),[VACUUM])
    r=m.points[m.triangles].mean(axis=1)[:,0]
    c=o["cells"];s=o["stats"]
    expected=-500/(2*np.pi*r**2*np.log(2))
    np.testing.assert_allclose(c["Poynting_z"],expected,rtol=2.e-4)
    assert max(abs(c["Poynting_r"]/expected))<1.e-4
    np.testing.assert_allclose(c["phase_k_z"],-2*np.pi*915e6/299792458.,rtol=2.e-4)
    assert s["port_impedance_inner"]==pytest.approx(376.7303134*np.log(2)/(2*np.pi),rel=1.e-5)
    assert s["s_reciprocity"]<1.e-9

def test_source_phase_averaging():
    p=Project.from_template().set_parameters(mode="microwave",collision_frequency=2e8,ne_initial=3e16)
    a=p.solve()
    b=p.set_parameters(coherent=True,phase_deg=0).solve()
    c=p.set_parameters(phase_deg=180).solve()
    assert np.linalg.norm(b.nodes["q_mw"]-c.nodes["q_mw"])>1.
    for field in ("absorbed","reflected","dielectric_loss","conductor_loss"):
        assert a.stats[field]==pytest.approx((b.stats[field]+c.stats[field])/2,rel=1e-7)
    np.testing.assert_allclose(a.nodes["q_mw"],(b.nodes["q_mw"]+c.nodes["q_mw"])*.5,rtol=1e-9)
    assert all(abs(r.stats["em_error"])<1e-6 for r in (a,b,c))
