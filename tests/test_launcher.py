import json
import pytest
import numpy as np

from extraordinaryfem import Project,_core
from extraordinaryfem.launcher import LauncherSpace,LauncherStudy,WindowResponse,FrozenLoad


@pytest.mark.parametrize("frequency,offset",[(915e6,0),(2e9,.003),(2.45e9,0)])
@pytest.mark.parametrize("basis",["tem","radial"])
def test_split_identical_to_full_microwave(frequency,offset,basis):
    p=Project.from_template("swp_50ohm").set_parameters(microwave_frequency=frequency,mode="microwave",
        tm_basis=basis,window_standoff=offset,size=.006,matching="off",microwave_power=1.)
    m=p.mesh()
    r,z=m.points[m.kernel.gas_nodes].T
    fields=dict(ne=1.2e17*np.exp(-((z-.105)/.04)**2)*(1+.2*np.sin(42*r)),nu=1.e8+3.e8*z)
    ref=p.microwave_response(fields)
    g=p.model.geometry
    media=[x.numeric() for x in p.model.materials]
    w=_core.WindowMap(m.kernel,g.gap+g.window,p.model.native(),media,[fields,fields],.11)
    one,two=w.screen(m.kernel)
    assert one==two
    full=ref.scan(.5,coherent=False,power=1.,profiles=True)
    s=np.array([[one[f"s{i}{j}_re"]+1j*one[f"s{i}{j}_im"] for j in [1,2]] for i in [1,2]])
    np.testing.assert_allclose(s,ref.S,atol=2.e-10)
    f=np.interp(.11,full["radial_edges_m"],np.r_[0,np.cumsum(full["radial_W"])])
    assert one["radial_fraction"]==pytest.approx(f/full["absorbed"],abs=1.e-10)
    assert one["absorption"]==pytest.approx(full["absorbed"],abs=1.e-10)
    assert one["reflected"]==pytest.approx(full["reflected"],abs=1.e-10)
    assert abs(one["em_error"])<1.e-11
    assert abs(one["reciprocity"])<1.e-11


def test_launcher_constraints_and_quantization():
    space=LauncherSpace()
    model=Project.from_template("swp_50ohm").model
    with pytest.raises(ValueError):space.quantize([5.,10.])
    with pytest.raises(ValueError):LauncherSpace(width_mm=(.11,.12))
    with pytest.raises(ValueError):LauncherStudy(model=model,start_mm=[40.])
    x=[69.05,188.,130.,12.,7.,10.,0.,10.25,2.75]
    g=space.geometry(model,x)
    assert g["slot_radii"][0]==pytest.approx(.069)
    for k,name in enumerate(["feed_width","outer_feed_width"]):
        a=g["feed_radii"][k]
        d=g[name]/2
        assert 376.730313412/(2*np.pi)*np.log((a+d)/(a-d))==pytest.approx(50.)


@pytest.mark.slow
def test_nonlinear_source_and_window_screen():
    p=Project.from_template("swp_50ohm").set_parameters(size=.007,gas_model="mixture",vibration_model="transport")
    r=p.solve()
    w=WindowResponse(r.model,[r])
    a=w.aligned(r.mesh)[0]
    assert a["absorption"]==pytest.approx(r.stats["absorbed"]/500.,rel=.001)
    v=w.screen()[0]
    assert abs(v["em_error"])<1.e-8
    assert abs(v["absorption"]-a["absorption"])<.1
    args=dict(screening="window",generations=1,coarse_mm=8,fine_mm=6,finalists=2,population=4)
    out=r.screen_launchers(**args)
    assert json.loads(json.dumps(out))["window"]["green_bytes"]>0
    x=out["candidates"]
    assert len(x)==2 and x[0]["cost"]<=x[1]["cost"]
    assert "upper_trace" in x[0]["coarse_loads"][0] and "upper_trace" not in x[0]["loads"][0]
    with pytest.raises(ValueError):
        FrozenLoad(Project(r.model).set_parameters(microwave_frequency=1.1e9).model,r)
