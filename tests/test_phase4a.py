"""Phase 4A: compare the same state and iteration budget before convergence.

The short trajectory is intentionally unfinished. No pseudo-time or inexact
solve can be certified just because its reported scalar residual is small.
"""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from extraordinaryfem import Project, Result, silane
from tests.support.r1 import r1_checks
from tests.support.silane import compare

pytestmark = pytest.mark.slow


def project(**options):
    return Project.from_template("icp_sih4_ar").set_parameters(
        **(dict(size=.009,chemistry_profile="r1_physical",h2_plus_model="explicit")|options))


@pytest.fixture(scope="module")
def coarse():
    r=project().solve()
    assert r.convergence["converged"] and r.stats["linear_exact_at_exit"]==1
    assert r.stats["charge_repeat_factors"]==0
    return r


def test_final_certificate(coarse,tmp_path):
    r=Result.load(coarse.save(tmp_path/"accepted.h5"))
    assert all(r1_checks(r).values())
    s=r.stats
    assert s["pseudo_inverse_dt"]==0 and s["inexact_linear_steps"]>0 and s["strict_linear_steps"]>0
    assert s["linear_target"]==r.model.parameters.r1_linear_tolerance
    assert s["linear_defect"]<=s["linear_target"] and s["schur_directions"]>0
    assert s["residual_evaluations"]>=s["iterations"]
    assert s["charge_linear_calls"]==s["strict_linear_steps"]+s["inexact_linear_steps"]
    for field,value in (("linear_exact_at_exit",0),("linear_defect",1.),("linear_target",.1),
                        ("strict_linear_steps",0),("pseudo_inverse_dt",.01)):
        baseline=s[field]
        s[field]=value
        assert not all(r1_checks(r).values())
        s[field]=baseline


@pytest.mark.parametrize("transport",["chapman_enskog","maxwell_stefan"])
def test_prepare_identical(transport,coarse):
    p=project(neutral_transport=transport)
    outputs=[]
    for stage in (1,2):
        token=silane._solver_stage.set(stage)
        try:
            outputs.append(p.solve(initial=coarse))
        finally:
            silane._solver_stage.reset(token)
    a,b=outputs
    assert a.convergence["converged"] and b.convergence["converged"]
    assert a.solution_id()==b.solution_id()
    assert b.stats["stencil_bytes"]>0 and b.stats["c2_peak_bytes"]<=320*2**20


@pytest.mark.parametrize("limit",[8,500])
def test_mixed_and_fp64(coarse,limit):
    states=[]
    for method in ("mixed","krylov"):
        r=project(size=.006,charge_solver=method,max_iterations=limit,tolerance=1.e-8,
                  r1_linear_tolerance=1.e-7,anderson=2).solve(initial=coarse)
        assert r.stats["charge_repeat_factors"]==0
        assert r.stats["ptc_steps"]>0
        states.append(r)
    a,b=states
    assert a.metadata["effective_initial_hash"]==b.metadata["effective_initial_hash"]
    d=compare(a,b)
    assert d["surface_L2"] and "ne" in d["field_L2"]
    if limit==8:
        assert not a.convergence["converged"] and not b.convergence["converged"]
        assert a.stats["iterations"]==b.stats["iterations"]==limit
        assert d["major_L2"]<1.e-6
    else:
        for r in states:
            assert r.convergence["converged"] and all(r1_checks(r).values())
            assert r.stats["pseudo_inverse_dt"]==0 and r.stats["linear_exact_at_exit"]==1
        assert d["major_L2"]<1.e-8 and d["deposition_relative"]<1.e-10
        assert d["surface_L2"]["deposition_rate"]<1.e-8


def test_thread_reproducibility(tmp_path,coarse):
    path=coarse.save(tmp_path/"parent.h5")
    ids=[]
    for t in (1,6):
        out=tmp_path/f"t{t}.h5"
        code="""from extraordinaryfem import Project,Result
import sys
a=Result.load(sys.argv[1])
p=Project.from_template('icp_sih4_ar').set_parameters(size=.006,chemistry_profile='r1_physical',
    h2_plus_model='explicit',anderson=2,tolerance=1.e-8,r1_linear_tolerance=1.e-7)
r=p.solve(initial=a)
assert r.convergence['converged']
r.save(sys.argv[2])"""
        subprocess.run([sys.executable,"-B","-c",code,str(path),str(out)],check=True,
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ,OMP_NUM_THREADS=str(t),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(t)))
        ids.append(Result.load(out).solution_id())
    assert ids[0]==ids[1]
