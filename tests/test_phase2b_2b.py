"""C2 off-vertex, immutable snapshot, branch, resource and ledger tests."""
from dataclasses import replace
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from extraordinaryfem import _core, Project
from extraordinaryfem.local_rates import AdaptiveMomentCache, RateState, _limits, _Store, BUDGET
from extraordinaryfem.studies import variable_class
from validation.phase2b_2b import CASES_C2, holdout, crossover, folding, settings


@pytest.mark.slow
@pytest.mark.parametrize("case",CASES_C2,ids=[c[0] for c in CASES_C2])
def test_holdout(case):
    result=holdout(case)
    assert result["immutable"]
    assert not result["failures"],result["errors"]


def test_crossing_and_fold():
    assert crossover()["relative"]<=.01
    x=folding()
    assert len(x["folds"])==2 and x["crossed"]==0
    np.testing.assert_allclose(x["fields"],[1/math.e,1.,math.e],rtol=1.e-8)


def test_boundary_and_model_identity():
    c,s=settings(CASES_C2[0])
    other=AdaptiveMomentCache(["O2"],c.fields,mechanism_hash="different")
    assert other.model_key!=c.model_key
    for k in ("Te","ne_N","omega_N","N","Tv","Tg","nz2_N"):
        u=replace(s,**{k:math.nextafter(getattr(s,k),math.inf)})
        assert c.state_key(s)!=c.state_key(u)
    v=c.prepare([s])
    before=c.fingerprint(),dict(c.stats)
    assert v.evaluate(replace(s,Te=100.))["status"]=="needs_refinement"
    assert v.derivative(replace(s,branch=1))["reason"]=="branch_conflict"
    assert v.evaluate(replace(s,Tg=0.5))["status"]=="needs_refinement"
    assert (c.fingerprint(),c.stats)==before
    base=v.evaluate(s)
    c.prepare([replace(s,Te=3.7)])
    assert v.evaluate(s)==base
    with pytest.raises(ValueError,match="branch_conflict"):
        c.prepare([s,replace(s,branch=1)])


def test_simplex_zero_channels_and_log_derivative():
    axes=[[0.,.5,1.]]*2
    for point in ((0.,0.),(.3,.3),(.499,.501),(.1,.9),(0.,1.)):
        limits=_limits(axes,[[*point,1.,2.]])
        assert all(0<=x<=y<=1 for x,y in limits)
        curves=[_core.MomentCurve([1.,2.],3,[0.,1.,2.,1.,4.,8.]) for _ in limits]
        view=_core.FrozenRateView(axes,list(limits),curves,["zero","ionization_N","attachment_N"],[],0)
        mid=view.evaluate(point,math.sqrt(2.),0,False)
        assert mid["zero"]==pytest.approx(.5) and mid["net_N"]==pytest.approx(-2.)
        assert view.evaluate(point,1.,0,False)["zero"]==0.
        assert view.evaluate(point,1.5,0,True)["net_N"]==pytest.approx(-3.)
        w=view.weights(point,1.5)
        assert all(x[2]>=0 for x in w) and sum(x[2] for x in w)==pytest.approx(1.)
        np.testing.assert_allclose(np.sum([np.asarray(k)*weight for k,j,weight in w],axis=0),point,atol=1.e-14)


def test_thermal_ladder():
    c=AdaptiveMomentCache(["Ar","N","N2"],np.geomspace(400,2800,9),bins=600,vibration=True)
    s=RateState((.89,.01,.1),340.,2.4e21,2*math.pi*915.e6/2.4e21,1.9,Tv=3900.)
    v=c.prepare([s])
    a=v.evaluate(s)
    assert a["loss/N2/superelastic"]<0<a["loss/N2/vibration"]
    assert a["mobility_N"]==pytest.approx(c.direct(s)["mobility_N"],rel=.01)


def test_budgets_and_eviction():
    class Toy(_Store):
        def build(self,key,lo,hi,previous):
            return _core.MomentCurve([lo,hi],1,[1.,2.]),2
    width=_core.MomentCurve([1.,2.],1,[1.,2.]).bytes
    c=Toy("key",["k"],1<<20,{"records":width*2})
    for i in range(3):
        c._publish([[0.,1.,2.]],{(i,):(1.,2.)})
    assert c.stats["evictions"]==1 and (0,(0,)) not in c.records
    with pytest.raises(MemoryError,match="record"):
        c._publish([[0.,1.,2.]],{(i,):(1.,2.) for i in range(3)})
    with pytest.raises(MemoryError,match="scratch"):
        Toy("key",["k"],129<<20,{"scratch":128<<20})
    # The shared multicore budget is larger than the original single-worker cap.
    assert Toy("key",["k"],BUDGET["scratch"]).workers == 1
    with pytest.raises(MemoryError,match="scratch"):
        Toy("key",["k"],BUDGET["scratch"]+1)
    blocked=Toy("key",["k"],1<<20,{"index":1})
    with pytest.raises(MemoryError,match="index"):
        blocked._publish([[0.]],{(0.,):(1.,2.)})


@pytest.mark.slow
def test_first_error_and_thread_digest():
    code="""from validation.phase2b_2b import *
from extraordinaryfem.local_rates import _Store
c,s=settings(CASES_C2[2])
v=c.prepare([s])
print(c.fingerprint(),sha256(repr(sorted(v.evaluate(s).items())).encode()).hexdigest())
def bad(i):raise ValueError(str(i))
try:c._jobs([(i,) for i in range(6)],bad,0)
except ValueError as e:print(e)
"""
    results=[subprocess.check_output([sys.executable,"-c",code],text=True,cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ,PYTHONHASHSEED=str(n),OMP_NUM_THREADS=str(n),OPENBLAS_NUM_THREADS="1"))
            for n in (1,6)]
    assert results[0]==results[1] and "job 0" in results[0]


@pytest.mark.slow
def test_default_and_non_linear_ledger():
    p=Project.from_template("swp_300mm").set_parameters(size=.008)
    assert p.model.parameters.rate_cache=="off" and variable_class("rate_cache")=="numerical"
    r=p.set_parameters(rate_cache="adaptive").solve()
    assert r.convergence["converged"]
    assert r.stats["energy_local_residual"]<2.e-6 and abs(r.stats["cost_error"])<1.e-10
    assert r.stats["reconstruction_normalization_error"]<1.e-10
    assert r.stats["reconstruction_temperature_error"]<=.01
    assert r.stats["direct_solves"] and r.stats["interpolation_hits"]
    assert r.metadata["moment_spots"] and r.metadata["moment_model_key"]


def test_distinct_cells_and_warm_witness():
    c,s=settings(CASES_C2[0])
    hot=replace(s,Tg=900.)
    v=c.prepare([hot,s,s])
    assert v.evaluate(replace(s,Tg=570.))["status"]=="needs_refinement"
    count=c.stats["direct_solves"]
    w=c.prepare([s,hot])
    assert c.stats["direct_solves"]==count
    assert v.evaluate(s)==w.evaluate(s)
    identity=c.fingerprint()
    batch=c.evaluate_many(w,[s,replace(s,branch=2)])
    assert batch[1]["status"]=="needs_refinement"
    assert identity==c.fingerprint() and c.stats["branch_conflicts"]==1 and c.stats["rejected_steps"]>=1


def test_released_snapshot_eviction():
    c,s=settings(CASES_C2[0])
    view=c.prepare([s])
    c.budget["records"]=view.native.bytes*3//2
    with pytest.raises(MemoryError,match="record"):
        c.prepare([replace(s,Tg=900.)])
    assert view.evaluate(s)["status"]=="ok"
    del view
    import gc
    gc.collect()
    assert c.prepare([replace(s,Tg=900.)]).evaluate(replace(s,Tg=900.))["status"]=="ok"
    assert c.stats["evictions"]>0
