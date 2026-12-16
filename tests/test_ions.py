import numpy as np
import pytest
from extraordinaryfem import _core,Project,Result
from extraordinaryfem.chemistry import EV
from extraordinaryfem.result import units


def trace(pressure=0.,exponent=1.,samples=1000):
    config=dict(species=0,count=samples,frequency=13.56e6,Te=3.,Tg=350.,Ti=0.,
                pressure=pressure,cx=5e-19,phelps=1,fraction_n2=0.,seed=14623)
    return _core.ion_trace(config,dict(width=[.01],voltage=[120.],exponent=[exponent]))


@pytest.mark.parametrize("exponent",[1.,4/3,5/3])
def test_cold_impact(exponent):
    t=trace(0,exponent)
    assert np.all(t["status"]==1)
    np.testing.assert_allclose(t["energy"],121.5,rtol=1.e-4)
    assert np.all(t["angle"]==0)
    if exponent==1.:
        m=39.948*1.6605390666e-27
        expected=2*.01/(np.sqrt(3.*EV/m)+np.sqrt(243*EV/m))
        np.testing.assert_allclose(t["time"],expected,rtol=1e-10)


def test_charge_exchange_reproducible():
    a=trace(10.,4/3)
    b=trace(10.,4/3)
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    hit=a["status"]==1.
    assert hit.sum()>900
    assert np.mean(a["energy"][hit])<60
    assert np.all((a["angle"]>=0)&(a["angle"]<90))
    assert np.median(a["cx"][hit])>=1


def test_ion_distributions(tmp_path):
    r=Project.from_template().set_parameters(ion_samples=512).solve()
    d=r.series
    assert d['iedf']@d["iedf_width"]==pytest.approx(1.)
    assert d['iadf'].sum()==pytest.approx(1.)
    assert d['iead_probability'].sum()==pytest.approx(1.)
    assert d['ion_phase_probability'].sum()==pytest.approx(1.)
    assert r.stats['ion_mean_ev']>r.stats['ion_se_ev']>0.
    assert r.stats['ion_impact_power']==pytest.approx(d["area"]@d["ion_heat_flux"])
    assert units("ion_heat_flux")=="W/m²"
    new=Result.load(r.export(tmp_path/"ion.h5"))
    assert new.wafer.uniformity("ion_heat_flux")==r.wafer.uniformity("ion_heat_flux")
    assert 0<r.stats["ion_mean_angle_deg"]<90


def test_sample_and_line():
    r=Project.from_template("parallel_plate").solve()
    v=r.line((0.,0.),(.15,.13),["potential"],count=83)
    assert np.all(v["cell"]>=0)
    assert v["distance"][-1]==pytest.approx(np.hypot(.13,.15))
    np.testing.assert_allclose(v["potential"],np.linspace(v["potential"][0],v["potential"][-1],83),atol=1e-6)
    d=r.sample([(1,1.),(.01,.02)],["potential"])
    assert d["cell"][0]==-1 and np.isnan(d["potential"][0])
    assert d["cell"][1]>=0 and np.isfinite(d["potential"][1])
    with pytest.raises(ValueError):r.sample([(0.,float("nan"))])
    with pytest.raises(ValueError):r.sample([(0.,0.)],["invalid"])
