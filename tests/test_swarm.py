import numpy as np
import pytest
from extraordinaryfem import SwarmStudy,_core
from extraordinaryfem.chemistry import EV,ME


@pytest.mark.parametrize("freq",(0.,915e6,2e9))
def test_impulse_and_phase_convention(freq):
    # Limit of vanishing cross section, zero initial speed and
    # a measurement over an integer number of complete cycles.
    density=2.e21
    xs=_core.ElectronTable(.1,[0],[0],[0.],[np.full(1000,1.e-42)])
    T=4./freq if freq else 4.e-9
    E=100.
    cfg=dict(field_rms=E,per_batch=24,batches=2,frames=37,burn=0,interval=T/37,frequency=freq,
             temperature=300.,seed=5)
    out=_core.swarm_mc(cfg,xs,[density,0.,0.],[0.],[1.])
    a=out["stats"]
    assert a["candidates"]==0 and a["ions"]==0
    if freq:
        w=2*np.pi*freq
        assert a["mobility_imag_N"]==pytest.approx(-EV*density/(ME*w),rel=2.e-11)
        assert a["mean_ev"]==pytest.approx(.5*EV/ME*(E/w)**2,rel=1.e-11)
        assert abs(a["absorbed_ev_s"])<1.e-6
    else:
        v=EV*E*T/(2*ME)
        assert a["bulk_velocity"]==pytest.approx(v,rel=1.e-12)
        assert a["flux_velocity"]==pytest.approx(v,rel=1.e-12)
        assert a["absorbed_ev_s"]==pytest.approx(v*E,rel=1.e-12)


def test_population_and_spectrum():
    study=SwarmStudy(field_td=100.,batches=4,per_batch=128,frames=128,burn_frames=32)
    data=study.solve()
    a=data["stats"]
    assert a["energy_error"]<1.e-10
    assert a["ions"]>0 and a["candidates"]>a["collisions"]>a["ions"]
    assert a["mean_ev"]==pytest.approx(np.mean(data["series"]["mean_ev"]))
    assert a["flux_velocity"]==pytest.approx(a["mobility_N"]*1.e-19)
    assert a["mobility_N"]==pytest.approx(data["two_term"]["mobility_N"],rel=.12)
    assert a["mean_ev"]==pytest.approx(data["two_term"]["energy_ev"],rel=.05)
    for name in ("pdf","two_term_pdf"):
        assert data["series"][name].sum()*study.max_ev/study.energy_bins==pytest.approx(1.)
    duplicate=study.solve()
    np.testing.assert_array_equal(data["series"]["pdf"],duplicate["series"]["pdf"])


def test_independent_injection():
    study=SwarmStudy(field_td=70.,frequency=13.56e6,launch_temperature=2.,compare_two_term=False,
              per_batch=48,batches=3,frames=64,burn_frames=32)
    out=study.report()
    assert out["two_term"]=={} and "two_term_pdf" not in out["series"]
    assert out["periods"]%2 and out["stats"]["energy_error"]<1.e-10
    assert len(out["provenance"]["sha256"])==64
    for opts in (dict(gas={"Ar":.9}),dict(temperature=-1),dict(compare_two_term=False),dict(gas={"Xe":1.})):
        with pytest.raises(ValueError):SwarmStudy(field_td=100.,**opts)


def test_substitutions_and_bounds():
    from extraordinaryfem.chemistry import CrossSections
    from extraordinaryfem.pic import phelps_ar
    for opts in (dict(ar_replacements=["ionization","ionization"]),dict(gas={"N2":1},ar_replacements=["excitation"]),
              dict(energy_bins=12001),dict(frames=100000,per_batch=10000,batches=2,burn_frames=1)):
        with pytest.raises(ValueError):SwarmStudy(field_td=80.,**opts)
    alt=("elastic","ionization","excitation")
    xs=CrossSections(ar_replacements=alt)
    e,x,i=phelps_ar(xs.u)
    np.testing.assert_allclose(xs.elastic["Ar"],e)
    np.testing.assert_allclose(xs.mt["Ar"],e+np.where(xs.u>=11.55,x,0.)+np.where(xs.u>=15.76,i,0.))
    assert not "Ar_meta" in xs.channels
    q=SwarmStudy(field_td=80.,ar_replacements=alt,per_batch=32,batches=2,frames=32,burn_frames=0).report()
    assert q["stats"]["energy_error"]<1.e-10
    assert "Ar_reference" in q["provenance"]
    assert q["settings"]["ar_replacements"]==list(alt)
