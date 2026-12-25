import json
import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.rf_fluid import phases
from validation import zapdos
from validation.rf_fluid import compare


@pytest.mark.skipif(not zapdos.DEFAULT.exists(),reason="Optional Zapdos regression archive not downloaded")
def test_zapdos_regression(tmp_path):
    report=zapdos.benchmark(output=tmp_path)
    log,conservative,sg=report["results"]
    assert max(v["space_time_L2"] for v in log["errors"].values())<2.e-7
    assert max(v["space_time_L2"] for v in conservative["errors"].values())<.0011
    assert max(v["space_time_L2"] for v in sg["errors"].values())<.005
    for method in (conservative,sg):
        assert method["peak_current_imbalance"]<1.e-8


def test_phase_shapes_and_units(tmp_path):
    p=Project.from_template("rf_argon_1torr").set_parameters(rf_samples=64,rf_cells=48,max_iterations=3)
    r=p.solve()
    assert not r.convergence["converged"]
    assert "rf_periodic" in r.warnings
    assert not r.wafer.summary()
    assert r.stats["rf_current_error"]<1.e-7
    assert len(r.mesh.points)==98
    q=phases(r.series)
    assert q["rf_ne"].shape==(64,49)
    assert q["rf_E"].shape==(64,48)
    np.testing.assert_allclose(q["rf_phi"][:,0],r.series["rf_voltage"])
    np.testing.assert_allclose(np.diff(q["rf_phi"],axis=1),-q["rf_E"]*np.diff(r.series["rf_z"]),atol=1.e-10)
    np.testing.assert_allclose(q["rf_Te"].mean(0),r.nodes["Te"][:49])
    r.export(tmp_path/"planar.h5")
    f=Result.load(tmp_path/"planar.h5")
    np.testing.assert_array_equal(f.series["rf_ne"],r.series["rf_ne"])
    json.dumps(f.summary(),allow_nan=False)

def test_rf_restart_bdf_and_blocking(tmp_path):
    p=Project.from_template("rf_argon_1torr").set_parameters(
        rf_cells=40,rf_samples=64,max_iterations=4,anderson=0,rf_ground_emission=.075)
    r=p.solve(checkpoint=tmp_path/"state.npz")
    assert r.stats["iterations"]==4
    p.set_parameters(max_iterations=6)
    resumed=p.solve(checkpoint=tmp_path/"state.npz",resume=True)
    direct=p.solve()
    for key in ("rf_voltage","rf_J_left","rf_ne","rf_ni","rf_phi"):
        np.testing.assert_allclose(resumed.series[key],direct.series[key],rtol=2.e-7,atol=1.e-6)
    s=direct.series
    area=np.pi*p.model.geometry.wafer_radius**2
    v=s["rf_drive"]-s["rf_voltage"]
    dx=1/(64*p.model.parameters.bias_frequency)
    i=1.e-8*(1.5*v[2:]-2*v[1:-1]+.5*v[:-2])/dx
    np.testing.assert_allclose(area*s["rf_J_left"][2:],i,atol=1e-7)
    assert "rf_periodic" in direct.warnings


@pytest.mark.slow
def test_becker_current_control():
    p=Project.from_template("rf_becker_40pa")
    r=p.solve()
    assert r.convergence["converged"]
    assert r.stats["rf_current_amplitude"]==pytest.approx(10.1,rel=2.e-6)
    assert r.stats["rf_current_error"]<1e-7
    assert abs(r.stats["rf_balance_error"])<.001
    assert r.stats["rf_ion_balance"]<.001
    assert r.stats["rf_background_fraction"]==0
    assert not r.stats["rf_refinements"]
    assert r.nodes["Ar_plus_uz"][0]<0<r.nodes["Ar_plus_uz"][90]
    ref,_=compare(r)
    assert ref["comparison"]["Fluid-DDA53"]["relative_l2"]<.03
    assert ref["comparison"]["pic_average"]["relative_l2"]>.25
    assert ref["voltage_V"]==pytest.approx(89.35,rel=.003)


def test_invalid_time_resolved_parameters():
    p=Project.from_template("rf_becker_20pa")
    with pytest.raises(ValueError,match="300 K"):p.set_parameters(gas_temperature="500 K")
    with pytest.raises(ValueError,match="argon"):p.set_parameters(gas={"N2":1.})
    with pytest.raises(ValueError,match="finite volumes"):p.set_parameters(rf_discretization="fem")
    with pytest.raises(ValueError,match="control"):Project.from_template("swp_300mm").set_parameters(bias_mode="current")
