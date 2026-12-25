import numpy as np
import pytest
from extraordinaryfem import _core,Project,Result,ions
from extraordinaryfem.chemistry import EV
from extraordinaryfem.field_metadata import units


def trace(pressure=0.,exponent=1.,samples=1000,species=0):
    config=dict(species=species,count=samples,frequency=13.56e6,Te=3.,Tg=350.,Ti=0.,
                pressure=pressure,cx=5e-19,phelps=1,fraction_n2=0.,seed=14623)
    return _core.ion_trace(config,dict(width=[.01],voltage=[120.],exponent=[exponent]))


@pytest.mark.parametrize("exponent",[1.,4/3,5/3])
@pytest.mark.parametrize("species,mass",list(enumerate([39.948,28.0134,14.0067,56.0268,42.0201,53.9547,67.9614,79.896])))
def test_cold_impact(exponent,species,mass):
    t=trace(0,exponent,species=species)
    assert np.all(t["status"]==1)
    np.testing.assert_allclose(t["energy"],121.5,rtol=1.e-4)
    assert np.all(t["angle"]==0)
    if exponent==1.:
        m=mass*1.6605390666e-27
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


@pytest.mark.slow
def test_ion_distributions(tmp_path):
    r=Project.from_template().set_parameters(ion_samples=512).solve()
    d=r.series
    transport=r.metadata["ion_transport"]
    assert transport["omitted_flux_fraction"]<1.e-12
    assert transport["tracked_species"]==[k for k in ions.FLOW_IONS if d["area"]@d[k+"_flux"]>0]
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


@pytest.mark.slow
def test_cluster_ion_distributions(tmp_path):
    r=Project.from_template("swp_300mm").with_ar_n2_physics(
        "high_pressure",pressure=30.,gas={"Ar":.8,"N2":.2},gas_heat=True,size=.008,
        max_iterations=800,relaxation=.12,ion_samples=256,compute_device="cpu").solve()
    d=r.series
    transport=r.metadata["ion_transport"]
    assert transport["omitted_flux_fraction"]<1.e-6
    assert transport["tracked_species"]==list(ions.IONS)
    assert not transport["partial_result"]
    assert "ion_species_omitted" not in r.warnings and "ion_mix" in r.warnings
    rate=sum(d["area"]@d[k+"_flux"] for k in transport["tracked_species"])
    assert rate==pytest.approx(d["area"]@d["ion_flux"],rel=1.e-6)
    assert transport["tracked_flux_s"]==pytest.approx(rate)
    assert d["iedf"]@d["iedf_width"]==pytest.approx(1.)
    new=Result.load(r.export(tmp_path/"clusters.h5"))
    for key in ("ion_heat_flux","N4_plus_iedf","N3_plus_iedf"):
        np.testing.assert_array_equal(new.series[key],d[key])
    assert new.metadata["ion_transport"]==transport


@pytest.mark.slow
def test_unsupported_ion_suppresses_mixture():
    r=Project.from_template().set_parameters(ion_samples=256,compute_device="cpu").solve()
    d=r.series
    d["Xe_plus_flux"]=.1*d["ion_flux"]
    d["ion_flux"]=d["ion_flux"]+d["Xe_plus_flux"]
    # Repeating the analysis must also clear the previously complete bundle.
    ions.append(r)
    transport=r.metadata["ion_transport"]
    assert "ion_species_omitted" in r.warnings
    assert transport["partial_result"] is True
    assert transport["omitted_species"]==["Xe_plus"]
    assert transport["omitted_flux_fraction"]==pytest.approx(1/11)
    assert r.stats["Ar_plus_hits"]>0
    assert not {"iedf","iadf","iedf_energy","iedf_width","iadf_angle","ion_impact_phase",
                "ion_heat_flux","ion_impact_power","iead_probability","ion_phase_probability",
                "ion_phase_energy"}.intersection(d)
    assert not {"ion_mean_ev","ion_se_ev","ion_mean_angle_deg","ion_impact_power"}.intersection(r.stats)
    assert "ion_heat_flux" not in r.wafer.data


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
