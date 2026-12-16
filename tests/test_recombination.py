"""Compare Hermitian port recombination against full FE solves."""
import numpy as np
import pytest

from extraordinaryfem import Project,Result
from extraordinaryfem.microwave import FeedScan


def chamber(**controls):
    return Project.from_template("swp_50ohm").set_parameters(**(dict(mode="microwave",
        ne_initial=5.3e16,collision_frequency=4.5e8,size=.007,matching="automatic")|controls))


@pytest.mark.parametrize("mode,fc,phase,coherent,matching,reference",[
    ("modal",915e6,110.,True,"off","incident"),
    ("tem",2.e9,232.,True,"fixed","net"),
    ("modal",2.45e9,45.,False,"automatic","absorbed"),
    ("modal",5.9e9,121.,True,"fixed","incident"),
])
def test_response_matches_independent_fe(mode,fc,phase,coherent,matching,reference,tmp_path):
    p=chamber(port_model=mode,microwave_frequency=fc)
    r=p.solve()
    file=tmp_path/"basis.h5"
    r.export(file)
    mw=Result.load(file).microwave
    assert mw.error<2.e-10
    rho=((.25,.4),(-.02,.57))
    for f in (0.,.32,1.):
        x=mw.scan(f,phase,coherent=coherent,matching=matching,rho=rho,power=225.,
                  reference=reference,profiles=True)
        v=p.set_parameters(microwave_power=225.,inner_power_fraction=f,phase_deg=phase,
            coherent=coherent,matching=matching,microwave_reference=reference,
            matching_inner=rho[0],matching_outer=rho[1]).solve().stats
        for key in set(x).intersection(v):
            assert x[key]==pytest.approx(v[key],abs=1.e-7,rel=1.e-9),key
        for key in ("radial","axial"):
            assert np.sum(x[key+"_W"])==pytest.approx(v["absorbed"],abs=1.e-8)


def test_scan_best_and_passive_limit():
    mw=chamber().solve().microwave
    grid=mw.grid(FeedScan(fractions=list(np.linspace(0,1,17)),phases=list(np.arange(-180.,181.,4.)),
                          coherent=True))
    best=mw.best_drive()
    y=mw.scan(best["inner_power_fraction"],best["phase_deg"],coherent=True)
    assert y["efficiency"]==pytest.approx(best["efficiency"])
    assert best["efficiency"]>=np.max(grid["values"]["efficiency"])-1.e-9
    assert best["efficiency"]<=1.+1.e-9
    inc=mw.scan(.45,[0.,180.],coherent=False)
    assert inc["absorbed"][0]==inc["absorbed"][1]
    limits=mw.match(forward_limit=1.8,reflection_limit=.93)
    assert max(abs(complex(*z)) for z in limits["rho"])<=.93+1.e-9
    assert limits["values_per_W"]["feed_forward"]<=1.80000001
    assert limits["values_per_W"]["absorbed"]>=mw.scan(matching="off")["efficiency"]-1.e-9


def test_regression_single_missing_channel():
    mw=Project.from_template("coax").solve().microwave
    with pytest.raises(ValueError,match="missing"):
        mw.scan(.5)
    assert mw.scan()["reflected"]==pytest.approx(500.,rel=.0001)
    assert mw.best_drive()["inner_power_fraction"]==1.
    with pytest.raises(ValueError):mw.match(forward_limit=.5)
    with pytest.raises(ValueError):mw.scan([-.1,.1])
    with pytest.raises(ValueError):mw.scan(matching="fixed",rho=[1.,.5])


def test_lightweight_basis_and_spectral_load(tmp_path):
    from extraordinaryfem.microwave import MicrowaveResponse
    p=chamber()
    k=p.mesh().kernel
    custom=dict(ne=np.linspace(1.0e14,5.0e16,len(k.gas_nodes)),nu=np.full(len(k.gas_nodes),5.e8))
    r=p.solve(fields=custom)
    file=tmp_path/"ne.h5"
    r.export(file)
    for z in [p.microwave_response(custom),MicrowaveResponse.load(file)]:
        assert z.scan()["absorbed"]==pytest.approx(r.stats["absorbed"],rel=2.e-11)
    for retune in (True,False):
        sweep=Result.load(file).spectrum(["915 MHz","2 GHz"],retune=retune)
        assert sweep["values"]["absorbed"][0]==pytest.approx(r.stats["absorbed"])
        next_p=Project(r.model).set_parameters(microwave_frequency="2 GHz")
        if not retune:
            next_p.set_parameters(matching="fixed",matching_inner=[r.stats["rho1_re"],r.stats["rho1_im"]],
                                  matching_outer=[r.stats["rho2_re"],r.stats["rho2_im"]])
        test=next_p.solve(fields=custom)
        assert sweep["values"]["absorbed"][1]==pytest.approx(test.stats["absorbed"])
        assert sweep["max_power_error"]<1.e-10
    with pytest.raises(ValueError):
        r.spectrum(["3 W"])
