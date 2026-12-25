import numpy as np
import pytest
from extraordinaryfem import Project,Result
from extraordinaryfem.result import Wafer
from extraordinaryfem.chemistry import EV

@pytest.fixture(scope="module")
def standard():
    return Project.from_template("swp_300mm").solve()

def test_user_example():
    m=Project.from_template()
    m.set_parameters(microwave_frequency="915 MHz",microwave_power="500 W",inner_power_fraction=.5,
        bias_frequency="13.56 MHz",bias_power="50 W",pressure="10 Pa",gas={"Ar":.9,"N2":.1})
    assert m.validate()["valid"]
    assert m.model.parameters.microwave_frequency==915e6
    assert m.mesh().quality["gas_volume"]==pytest.approx(np.pi*.235**2*.13)
    with pytest.raises(ValueError):m.set_parameters(pressure="10 mm")
    with pytest.raises(ValueError):m.set_parameters(gas={"N2":.4})
    with pytest.raises(ValueError):m.set_parameters(bad_key=1.)

@pytest.mark.slow
def test_mass_charge_and_power(standard):
    a=standard;s=a.stats
    assert a.convergence["converged"] and not a.convergence["extinct"]
    for k in ("particle_error","N_balance_error","flow_mass_error","energy_error",
              "rf_balance_error","rf_charge_error","ion_local_error","poisson_error","current_divergence"):
        assert abs(s[k])<.01,k
    assert 0<s["absorbed"]<s["incident"]
    assert abs(s["em_error"])<.005
    assert s['bias_power']==pytest.approx(50.,rel=1e-5)
    assert s["dc_bias"]<0
    assert s["ne_avg"]>0
    assert abs(s["ion_pressure_work"]+s["electron_pressure_work"])<1e-5
    rho=EV*(a.nodes["Ar_plus"]+a.nodes["N2_plus"]+a.nodes["N_plus"]-a.nodes["ne"])
    np.testing.assert_allclose(a.nodes["space_charge"],rho,atol=1e-17)
    m=a.mesh.kernel
    assert np.dot(a.nodes["q_mw"][m.gas_nodes],m.volumes)==pytest.approx(s["absorbed"],rel=1e-10)

@pytest.mark.slow
def test_circuit_period_and_capacitor(standard):
    d=standard.series
    s=standard.stats
    assert np.mean(d["wafer_voltage"])==pytest.approx(s["dc_bias"],abs=1e-6)
    assert np.mean(d["generator_voltage"]*d["current"])==pytest.approx(50.,rel=1e-5)
    assert abs(np.mean(d["displacement_current"]))<1e-6
    np.testing.assert_allclose(d["wafer_voltage"]+d["capacitor_voltage"],d["generator_voltage"],atol=1.e-10)
    assert np.mean(d["capacitor_voltage"])*1.e-8==pytest.approx(s["blocking_charge"])

@pytest.mark.slow
def test_wafer_flux(standard):
    a=standard.wafer
    np.testing.assert_allclose(a["ion_flux"],a["N2_plus_flux"]+a["Ar_plus_flux"]+a["N_plus_flux"],rtol=1.e-12)
    for field in ("ion_flux","N_flux","Ar_meta_flux"):
        assert 0<a.uniformity(field)["mean"]
        assert 0<=a.uniformity(field)["cv"]<1
    assert a.uniformity("N_recombined")["mean"]==pytest.approx(.05*a.uniformity("N_flux")["mean"])

def test_annular_area_weighting():
    w=Wafer({"r":np.array([.1,.04,0.]),"ion_flux":np.array([1.,.4,0.])},.02)
    assert w.uniformity()["mean"]==pytest.approx(.8*2./3.)
    assert w.uniformity()["cv"]==pytest.approx(1/np.sqrt(8))
    assert w.uniformity(edge_exclusion=0)["integral"]==pytest.approx(.01*2*np.pi/3)

@pytest.mark.slow
def test_checkpoint_restart(tmp_path):
    path=tmp_path/"state.npz"
    p=Project.from_template().set_parameters(max_iterations=38)
    a=p.solve(checkpoint=path)
    assert path.is_file() and not a.convergence["converged"]
    p.set_parameters(max_iterations=150)
    b=p.solve(checkpoint=path,resume=True)
    assert b.metadata["resumed_at"]==38 and b.convergence["converged"]
    with pytest.raises(ValueError,match="physics"):
        p.set_parameters(pressure=15).solve(checkpoint=path,resume=True)

@pytest.mark.slow
@pytest.mark.parametrize("suffix",["h5","vtk","vtu","csv","json"])
def test_persistence(standard,tmp_path,suffix):
    x=standard.export(tmp_path/f"data.{suffix}")
    assert x.stat().st_size>100
    if suffix=="h5":
        r=Result.load(x)
        assert r.mesh.digest==standard.mesh.digest
        np.testing.assert_allclose(standard.nodes["Te"],r.nodes["Te"])
        assert x.with_suffix(".xdmf").is_file()
    if suffix=="csv":
        assert "ion_flux" in x.read_text("utf-8-sig").splitlines()[0]

@pytest.mark.slow
def test_voltage_control():
    r=Project.from_template().set_parameters(bias_mode="voltage",bias_voltage="90 V").solve()
    assert r.convergence["converged"]
    assert r.stats["bias_voltage_fundamental"]==pytest.approx(90.,rel=1.e-5)

def test_extinction_is_not_convergence():
    r=Project.from_template().set_parameters(microwave_power=0,bias_mode="off").solve()
    assert r.convergence["extinct"] and not r.convergence["converged"]
