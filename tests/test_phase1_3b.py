"""Separate numerical certification, screening policy and process completion."""
import time

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from extraordinaryfem import Project
from extraordinaryfem.api import create_app
from extraordinaryfem.config import Controls, MeshControl, Shape
from extraordinaryfem.result import WARNINGS, WARNING_CATEGORY, WARNING_GROUPS
from extraordinaryfem.sheath_domain import coarse_sizes
from extraordinaryfem.studies import (Optimization, VARIABLE_CLASSES, VARIABLE_GROUPS,
                                      assess_case, variable_class)
from validation.helpers import field_data
from extraordinaryfem.studies import selectable


def test_unconverged_strict_energy_at_limit():
    r=Project.from_template().set_parameters(size=.008, max_iterations=1, te_initial=20.,
                                              energy_adaptive=False, transport_adaptive=False).solve()
    s=r.stats
    assert s["energy_inner_limit_hits"] == 2 and s["energy_inner_iters"] == 28
    assert s["energy_update_max"] >= 2e-6 and s["energy_local_residual"] > 2e-6
    assert s["energy_exact_at_exit"] == 0 and not r.convergence["converged"]
    assert not selectable(r.assessment,r.convergence)


@pytest.mark.slow
def test_post_ledger_downgrade(monkeypatch):
    from extraordinaryfem import power
    audit=power.audit

    def inject(r):
        audit(r)
        assert r.convergence["converged"]
        r.stats["worst_power_error"]=.011
        r.warnings.append("power_ledger")

    monkeypatch.setattr(power,"audit",inject)
    r=Project.from_template().set_parameters(size=.008).solve()
    # The post-finish downgrade is a warning; the solver's own convergence is kept.
    assert r.stats["post_finish_check_failed"] and not selectable(r.assessment,r.convergence)
    assert "post_finish_check_failed" in r.assessment["warnings"]["numerical_invalid"]
    assert not r.assessment["balances"]["passed"]


def test_warning_policy_is_exhaustive_and_shared():
    assert set(WARNING_CATEGORY)==set(WARNINGS)
    assert sum(map(len,WARNING_GROUPS.values()))==len(WARNINGS)
    assert set(WARNING_GROUPS)=={"numerical_invalid","model_applicability","advisory"}
    r=Project.from_template("parallel_plate").set_parameters(size=.015).solve()
    r.warnings=["geometry_approximation","nonlocal"]
    summary=r.summary()
    a=summary["assessment"]
    assert a["converged"] and selectable(a,summary["convergence"])
    assert a["warnings"]["model_applicability"]==["nonlocal"] and a["warnings"]["advisory"]==["geometry_approximation"]
    assert a["verification"]==dict(mesh="unchecked",timestep="unchecked",branch="unchecked")
    assert not a["provenance"]["experimentally_validated"]
    assert [w["category"] for w in summary["warnings"]]==["advisory","model_applicability"]
    for code in ("rate_grid","charge_residual","mesh_transmissibility","thermal_limited","future_unknown"):
        r.warnings=[code]
        item={}
        assess_case(r.summary(),item)
        assert not item["eligible"] and item["excluded"]==[code]
        assert item["assessment"]==r.assessment


@pytest.mark.parametrize("key,bounds", [
    ("edge_exclusion",(0.,.01)),("size",(.005,.009)),("tolerance",(.0001,.005)),
    ("sheath_tolerance",(.005,.01)),("max_iterations",(40.,80.)),("anderson",(3.,6.)),
    ("wall_n_recombination",(.01,.05)),("secondary_emission",(.01,.1)),
    ("mechanism.multipliers.Ar_ion",(1.,2.)),("fmg",(0.,1.)),("ordering",(0.,1.)),
    ("parallel_front",(0.,1.)),("charge_solver",(0.,1.)),("relaxation",(.1,.3)),
    ("transport_adaptive",(0.,1.)),("gas_heat",(0.,1.))])
def test_optimization_policy(key,bounds):
    with pytest.raises(ValidationError,match="Only design and operating"):
        Optimization(model=Project.from_template().model,bounds={key:bounds})


def test_optimization_classes_and_research_opt_in():
    keys=set(Controls.model_fields)|set(MeshControl.model_fields)|set(Shape.model_fields)
    assert keys <= VARIABLE_CLASSES.keys()
    assert len(VARIABLE_CLASSES)==sum(len(x.split()) for x in VARIABLE_GROUPS.values())
    model=Project.from_template().model
    opt=Optimization(model=model,bounds={"gap":(.11,.14),"pressure":(5.,20.),
                                          "inner_power_fraction":(.3,.6),"gas.N2":(.1,.2)})
    assert not opt.allow_non_design
    assert variable_class("slot_radii.0")=="design"
    assert variable_class("gas.N2")=="operating"
    assert variable_class("mechanism.surfaces.wall.T")=="calibration"
    assert Optimization(model=model,bounds={"size":(.005,.008)},allow_non_design=True)
    with pytest.raises(ValidationError):
        Optimization(model=model,bounds={"tolerance":(.0001,.001)},allow_non_design="yes")


@pytest.mark.slow
def test_completed_job_can_be_ineligible(tmp_path):
    token="0123456789abcdefghijklmno"
    app=create_app(tmp_path,token,workers=1,timeout=90,memory_mb=1536)
    with TestClient(app,headers={"Authorization":f"Bearer {token}"}) as client:
        caps=client.get("/v1/capabilities").json()
        assert caps["variable_classes"]["edge_exclusion"]=="evaluation"
        assert caps["warning_categories"]["charge_residual"]=="numerical_invalid"
        model=Project.from_template().set_parameters(size=.008,max_iterations=1).model.model_dump(mode="json")
        response=client.post("/v1/optimizations",json=dict(model=model,bounds={"size":[.005,.009]}))
        assert response.status_code==422
        task=client.post("/v1/jobs",json=dict(model=model)).json()
        end=time.monotonic()+90
        while task["state"] in ("queued","running") and time.monotonic()<end:
            time.sleep(.08)
            task=client.get("/v1/jobs/"+task["id"]).json()
        assert task["state"]=="completed" and task["exit_code"]==0
        report=client.get("/v1/results/"+task["id"]+"?summary=true").json()
        assert task["assessment"]==report["assessment"]
        assert not task["assessment"]["converged"]


@pytest.mark.slow
def test_transport_and_wave_refinement(tmp_path):
    p=Project.from_template("swp_915_ring").set_parameters(
        size=.0032, wave_refinements=1, max_nodes=32000)
    path=tmp_path/"strict.npz"
    strict=p.set_parameters(fmg=False,transport_adaptive=False).solve()
    assert strict.convergence["converged"]
    field_data(strict,path,True)
    r=p.set_parameters(fmg=True,transport_adaptive=True).solve()
    assert r.convergence["converged"]
    assert max(field_data(r,path,False)["relative_l2"].values())<.005
    assert r.stats["wave_levels"]==1 and r.stats["wave_nodes"]>len(r.mesh.points)
    assert all(level["wave_refinements"]==0 for level in r.metadata["fmg_levels"])
    assert r.stats["transport_relaxed_iters"]>0 and r.stats["transport_rel_tol_max"]>1e-19
    assert r.stats["transport_final_rel_tol"]==r.stats["transport_rel_tol_at_exit"]==1e-19
    assert r.stats["transport_exact_at_exit"]==r.stats["energy_exact_at_exit"]==1
    assert r.stats["energy_local_residual"]<2e-6
    ep=r.metadata["execution_profile"]
    assert ep["charge_solver"]=="mixed" and ep["factor_precision"]==32 and ep["fmg"]
    assert "FP32" in r.metadata["backend"]
    assert not coarse_sizes(p.set_parameters(refine=[(.05,.06,.01,.001)]).model)
    assert coarse_sizes(p.set_parameters(generator="mapped").model)
