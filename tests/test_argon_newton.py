"""Global pure Ar correction, including accepted-state and actual work limits."""
import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.argon_newton import ArgonCorrector
from validation.phase10_argon import change, project
from validation.phase10_orders import split, restrict
from extraordinaryfem.studies import selectable


def test_domain_and_compatibility():
    case=Project.from_template("kang_2011_ar")
    p=case.model.parameters
    assert p.ar_newton and p.ar_resonance_model=="two_state" and p.gas=={"Ar":1.}
    assert Project.from_template("kang_2011").model.parameters.model_dump()["ar_newton"] is False
    for kw in ({"gas.N2":.01},dict(gas_heat=True),dict(bias_mode="power"),dict(max_iterations=41),
               dict(transport_model="ambipolar"),dict(ar_resonance_model="off"),
               dict(ion_transport="momentum"),dict(vibration_model="transport")):
        with pytest.raises(ValueError,match="ar_newton"):
            Project(case.model).set_parameters(**kw)
    assert not Project(case.model).set_parameters(ar_newton=False,gas_heat=True).model.parameters.ar_newton


@pytest.mark.slow
def test_common_fixed_point_and_restart(tmp_path):
    p=Project.from_template("kang_2011_ar")
    progress=[]
    def record(i, metrics):
        progress.append((i,metrics["residual"]))
    r=p.solve(progress=record)
    assert r.assessment["converged"] and r.assessment["balances"]["passed"]
    n=r.metadata["ar_newton"]
    assert n["reason"]=="converged" and n["startup_iterations"]==40
    assert n["map_calls"]>len(n["trace"]) and n["trace"][-1]["residual"]<=1.e-6
    assert all(a["rms"]>b["rms"] for a,b in zip(n["trace"],n["trace"][1:]))
    assert n["total_evaluations"]==n["map_calls"]+n["final_iterations"]+40<=p.model.parameters.max_iterations
    assert r.stats["argon_newton_steps"]==len(n["trace"])-1
    assert [a for a,b in progress]==list(range(1,r.convergence["iterations"]+1))
    np.testing.assert_allclose([b for a,b in progress],r.series["history_residual"])
    q=Result.load(r.export(tmp_path/"argon.h5"))
    assert q.metadata["ar_newton"]==n
    assert q.solution_id()==r.solution_id()
    restarted=p.solve(initial=q)
    assert restarted.metadata["ar_newton"]["startup_iterations"]==0
    assert change(q,restarted)["verified"]
    # Independent cold start, conventional mixing, identical equations.
    baseline=project(200).solve()
    assert change(baseline,r)["verified"]


@pytest.mark.slow
def test_work_budget_and_cancellation():
    case=Project.from_template("kang_2011_ar").set_parameters(max_iterations=48)
    result=case.solve()
    assert "ar_newton_fallback" in result.warnings and not result.convergence["converged"]
    assert result.metadata["ar_newton"]["reason"]=="budget"
    assert result.stats["argon_evaluations"]==48
    assert not selectable(result.assessment,result.convergence)
    def stop(i,metrics):
        if i>40:raise RuntimeError("user cancellation")
    with pytest.raises(RuntimeError,match="user cancellation"):
        Project.from_template("kang_2011_ar").solve(progress=stop)


def test_scaling_and_gauge_invariance():
    class Mesh:
        gas_nodes=range(4)
    task=ArgonCorrector(Mesh(),{},[],{})
    state={k:np.arange(1.,5.)*v for k,v in zip(task.keys,task.scales)}
    state["phi_bulk"]=np.array([3.,1.,-1.,2.])
    x=task.pack(state)
    state["phi_bulk"]+=1024.
    np.testing.assert_allclose(x,task.pack(state))
    y=task.unpack(x)
    np.testing.assert_allclose(y["phi_bulk"],[0.,-2.,-4.,-1.])
    for name in task.keys:np.testing.assert_allclose(y[name],state[name])
    state["electron"][0]=0.
    with pytest.raises(ValueError,match="Non-positive"):
        task.pack(state)


def test_restriction_preserves_power_and_linear_work():
    pts=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    tri=np.array([[0,1,2],[0,2,3]])
    bd=np.array([[0,1,2],[1,2,1],[2,3,2],[3,0,2]])
    grid,cells,boundary,pairs=split(pts,tri,bd)
    assert len(grid)==9 and len(cells)==8 and len(boundary)==8
    assert list(boundary[:,2])==list(bd[:,2])*2
    watts=np.arange(1.,len(grid)+1.)
    y=restrict(watts,pairs)
    assert y.sum()==pytest.approx(watts.sum())
    np.testing.assert_allclose(y@pts,watts@grid)
