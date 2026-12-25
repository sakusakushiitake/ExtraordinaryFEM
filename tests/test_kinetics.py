import numpy as np
import pytest

from extraordinaryfem import Project,Result
from extraordinaryfem.pic import phelps_ar

def quick_pic(**options):
    config=dict(pic_particles=1200,pic_cycles=10,pic_average=4,pic_steps=512,
        ne_initial=8.e14,pic_cells=48)
    return Project.from_template("pic_ar_20pa").set_parameters(**(config|options))

def test_argon_thresholds():
    u=np.array([0,.01,.1,1,10,11.5,15.8,20,200.])
    elastic,excite,ion=phelps_ar(u)
    assert np.all(elastic>0) and np.all(excite[:6]==0) and np.all(ion[:7]==0)
    assert ion[-1]>0 and excite[-1]>0
    assert elastic[0]==pytest.approx(6.05e-20,abs=1e-28)

def test_pic_xt_restart(tmp_path):
    p=quick_pic()
    state=tmp_path/"pic.npz"
    a=p.solve(checkpoint=state)
    b=p.solve(checkpoint=state,resume=True)
    assert a.stats["particle_error"]==0
    assert abs(a.stats["pic_charge_error"])<1.e-12
    assert a.stats["bias_voltage_fundamental"]==pytest.approx(90.)
    assert a.stats["pic_period_samples"]==4
    assert "pic_periodic" in a.warnings and not a.convergence["converged"]
    assert b.metadata["resumed_at"]==6
    for field in ("pic_xt_ne","pic_xt_ni","pic_xt_field","pic_current","pic_potential","pic_eedf"):
        np.testing.assert_array_equal(a.series[field],b.series[field])
    s=a.series
    np.testing.assert_allclose(s["pic_xt_ne"].reshape(64,-1).mean(axis=0),s["pic_ne"])
    np.testing.assert_allclose(s["pic_xt_ni"].reshape(64,-1).mean(axis=0),s["pic_ni"])
    np.testing.assert_allclose(s["pic_xt_field"].reshape(64,-1).mean(axis=0),s["pic_field"])
    assert s["pic_eedf"].sum()*np.diff(s["energy_ev"])[0]==pytest.approx(1.)
    assert s["pic_iedf"].sum()*np.diff(s["pic_ion_energy"])[0]==pytest.approx(1.)
    assert abs(s["pic_potential"][-1])<1.e-10
    assert np.trapezoid(s["pic_ne"],s["pic_z"])/.025==pytest.approx(a.stats["ne_avg"])
    v=.5*(s["pic_voltage"]+np.roll(s["pic_voltage"],-1))
    assert np.mean(v*s["pic_current"])==pytest.approx(a.stats["pic_W_m2"])
    assert a.wafer.summary()=={}
    assert a.stats==Result.load(a.export(tmp_path/"a.h5")).stats

def test_pic_electrode_and_emission():
    r=quick_pic(pic_blocking=True,secondary_emission=.25).solve()
    assert r.stats["pic_secondary_count"]>0
    assert r.stats["pic_secondary_left"]<=r.stats["pic_secondary_count"]
    assert r.stats["particle_error"]==0 and abs(r.stats["pic_charge_error"])<1.e-12
    assert r.stats["dc_bias"]==pytest.approx(np.mean(r.series["pic_voltage"]))
    assert not np.allclose(r.series["pic_voltage"],r.series["pic_drive"])

def test_pic_invalid():
    for bad in [dict(gas={"N2":1.}),dict(pic_average=11),dict(pic_steps=327),dict(bias_mode="power")]:
        with pytest.raises(ValueError):quick_pic(**bad)

@pytest.mark.slow
def test_mcc_bookkeeping_and_reproducibility():
    result=Project.from_template().set_parameters(electron_samples=512,electron_time="40 ns").solve()
    s=result.stats
    assert s["mc_unlocated"]==0 and s["mc_collisions"]>100
    assert abs(s["mc_energy_error"])<1.e-10 and abs(s["mc_particle_error"])<1.e-12
    axis=result.series["mc_energy_ev"]
    assert result.series["mc_eedf"].sum()*np.diff(axis)[0]==pytest.approx(1.)
    assert "mcc_frozen" in result.warnings
    other=result.electron_mcc()
    np.testing.assert_array_equal(result.nodes["mc_Te"],other["nodes"]["mc_Te"])
    assert s["mc_rf_work_W"]==pytest.approx(other["stats"]["mc_rf_work_W"])
    with pytest.raises(ValueError):result.electron_mcc(pressure=15)
    assert s["bias_kirchhoff_error"]<1.e-8
    assert s["mc_bias_harmonics"]==result.model.parameters.rf_harmonics==9
    c=result.series
    assert s["bias_bulk"]==pytest.approx(.5*(c["rf_cos"]**2+c["rf_sin"]**2)@c["rf_bulk_real"])
    assert c["rf_bulk_W"][0]==pytest.approx(.5*s["bias_current_fundamental"]**2*s["bias_bulk_impedance_re"])
    m=result.mesh.kernel
    assert result.nodes["q_bias_bulk"][m.gas_nodes]@m.volumes==pytest.approx(s["bias_bulk"])

@pytest.mark.slow
def test_underresolved_hybrid_cannot_certify_convergence():
    result=Project.from_template().set_parameters(electron_samples=512,electron_time="40 ns",hybrid_iterations=1).solve()
    assert not result.convergence["converged"]
    assert "hybrid_iteration" in result.warnings
    assert 1<=len(result.metadata["hybrid"]["history"])<=2
    assert not result.metadata["hybrid"]["fully_kinetic"]

@pytest.mark.slow
def test_glow_closed_circuit():
    r=Project.from_template("dc_glow").solve()
    p=r.model.parameters
    s=r.stats
    assert r.convergence["converged"] and s["current"]<0
    assert "dc_lfa" in r.warnings and "dc_floor" in r.warnings
    assert p.voltage==pytest.approx(s["dc_bias"]+s["current"]*p.ballast_resistance,rel=1e-4)
    assert s["supply_power"]==pytest.approx(s["terminal_power"]+s["ballast_power"],rel=1e-4)
    for k in ("ion_local_error","energy_error","particle_error","poisson_error","current_divergence","ampere_error"):
        assert abs(s[k])<.01,k
    assert np.any(r.nodes["surface_charge"]!=0.)


def test_pic_marker_transfer(tmp_path):
    from extraordinaryfem.pic import transfer
    state=tmp_path/"particle.npz"
    p=quick_pic()
    p.solve(checkpoint=state)
    with np.load(state,allow_pickle=False) as saved:
        old={k:saved[k] for k in ("pic_ions","pic_electrons","pic_cycle")}
    q=quick_pic(pic_particles=3600,pic_cells=96,random_seed=111)
    seed=transfer(q.model,state)
    for k in ("pic_ions","pic_electrons"):
        x=old[k].reshape(-1,4)
        y=seed[k].reshape(-1,4)
        np.testing.assert_allclose(y,np.tile(x*[2.,1.,1.,1.],(3,1)))
    assert seed["pic_cycle"][0]==0
    assert seed["pic_cycle"][1]==old["pic_cycle"][1]
    r=q.solve(initial=seed)
    assert r.stats["particle_error"]==0 and r.stats["pic_period_samples"]==4
    for kwargs in (dict(pic_particles=1800),dict(pressure=40.),dict(pic_cycles=4)):
        with pytest.raises(ValueError):transfer(quick_pic(**kwargs).model,state)
