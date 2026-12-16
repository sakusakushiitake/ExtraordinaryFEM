import numpy as np
import pytest
from extraordinaryfem.chemistry import CrossSections,load,channels_on_grid,BUILTIN,rate_table,EV,KB
from extraordinaryfem import chemistry

def test_cross_section_provenance():
    xs=load()
    assert len(xs)==153
    assert all(x.energy.shape==x.sigma.shape and np.all(x.sigma>=0) for x in xs)
    assert set(x.gas for x in xs)=={"Ar","N2","N"}

def test_threshold_and_ionization_partition():
    u=np.arange(.1,90.,.1)
    raw=next(c for c in load() if c.kind=="IONIZATION" and c.gas=="N2")
    blocks={k:s for g,kind,k,t,s in channels_on_grid(BUILTIN,u,300.) if kind=="IONIZATION" and g=="N2"}
    assert np.all(blocks["di"][u<24.23]==0)
    np.testing.assert_allclose(blocks['ion']+blocks['di'],raw.interpolate(u),rtol=1e-13)

@pytest.mark.parametrize("mixture",[dict(Ar=1.),dict(Ar=.9,N2=.1),dict(N2=1.)])
def test_swarm_and_analytic_constraints(mixture):
    xs=CrossSections()
    dc=xs.solve(mixture,[30.,60.,100.,200.])
    assert np.min(dc["F"])>=0
    np.testing.assert_allclose(dc["F"]@np.sqrt(xs.u)*xs.du,1.,rtol=1e-12)
    assert np.all(np.diff(dc["energy_ev"])>0.)
    assert np.all(dc["mobility_N"]>0.) and np.all(dc["diffusion_N"]>0.)
    assert np.all(dc["mobility_imag_N"]==0.)
    ac=xs.solve(mixture,[100,1000],2*np.pi*915e6*KB*300/10)
    assert np.all(ac["mobility_imag_N"]<0)
    assert all(np.all(v>=0) for v in dc["rates"].values())

def test_equal_temperature_maxwellian():
    xs=CrossSections(n=4000)
    te=np.array([.5,1.,2.,4.])
    f=xs.maxwell(te)
    np.testing.assert_allclose(f@(xs.u**1.5)*xs.du,1.5*te,rtol=.002)
    r=xs.coefficients(f)
    assert np.all(np.diff(r["N2_diss"])>0.)
    assert np.all(r["Ar_meta"]>0.)

def test_licensed_local_import(tmp_path,monkeypatch):
    monkeypatch.setenv("EFEM_HOME",str(tmp_path))
    data=tmp_path/"sample.txt"
    data.write_text("ELASTIC\nAr\n1.3E-5\n-----\n0 1E-20\n100 1E-19\n-----\n",encoding="ascii")
    key=chemistry.register(data,source="constructed unit test",license_name="test",version="1")
    assert load(key)[0].gas=="Ar"
    assert chemistry.metadata(key)["units"]==["eV","m2"]
    with pytest.raises(ValueError):chemistry.metadata("../test")


def test_duplicate_selections():
    assert chemistry.duplicate_groups(load())==[[128,129]]
    key=chemistry.select(BUILTIN,[128])
    assert chemistry.metadata(key)["sha256"]==chemistry.metadata()["sha256"]
    assert chemistry.metadata(key)["omitted_labels"]==[load()[128].label]
    assert len(load(key))==152
    original=CrossSections()
    altered=CrossSections(key)
    np.testing.assert_allclose(original.channels["N2_di"],altered.channels["N2_di"])
    np.testing.assert_allclose(original.channels["Ar_exc"],altered.channels["Ar_exc"]+load()[128].interpolate(original.u))
    for bad in ("iaa-2023~0128","iaa-2023~128,129","iaa-2023~0","iaa-2023~"):
        with pytest.raises(ValueError):load(bad)
