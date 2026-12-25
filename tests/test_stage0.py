"""Stage 0: independent evidence, geometry, transport pins and timing."""
import math
from pathlib import Path
import tempfile

import numpy as np
import pytest

from extraordinaryfem import Model, Project, Result, silane
from extraordinaryfem.physics_db import PhysicsDB
from extraordinaryfem.silane_collisions import preflight
from extraordinaryfem.mcp_diagnostics import gauss_uniformity
from extraordinaryfem.refinement import profile_change
from extraordinaryfem.result import Wafer
from validation.phase2b_4c1 import fixture, outside
from tests.support.r1 import r1_checks, r1_states


def project(**kw):
    return Project.from_template("icp_sih4_ar").set_parameters(
        size=.009, **kw)


@pytest.fixture(scope="module")
def archive(tmp_path_factory):
    r=project(deposition_wall="wafer_only", r1_signed_potential=True).solve()
    assert r.convergence["converged"]
    return r.save(tmp_path_factory.mktemp("stage0")/"verified.h5")


@pytest.fixture
def result(archive):
    r=Result.load(archive).verify()
    assert r.convergence["converged"]
    return r


@pytest.mark.slow
def test_quadrature(result):
    r=result
    assert Wafer({},0.).discretization=="nodal_p1"
    assert r.wafer.discretization=="boundary_gauss_quadrature"
    assert profile_change(r,r,"ion_flux")==0
    for edge in (0.,r.model.parameters.edge_exclusion,.003713):
        for name in ("ion_flux","H2_plus_flux","SiH3_minus_flux","deposition_rate","Si_atoms_m2_s"):
            x=r.wafer.uniformity(name,edge)
            m=gauss_uniformity(r.series["r"],r.series["area"],r.series[name],edge,name.endswith(("_flux","_m2_s")))
            assert x["area_m2"]==pytest.approx(math.pi*(r.model.geometry.wafer_radius-edge)**2,rel=1.e-12)
            for k in ("mean","std","cv","integral","minimum","maximum","nonuniformity","underflow"):
                if m[k] is None:assert x[k] is None
                else:assert x[k]==pytest.approx(m[k],rel=1.e-12,abs=1.e-30)


@pytest.mark.slow
def test_passive_wall_arrivals(result):
    f=result.surface
    idle=f["patch"]!=2
    assert idle.any()
    assert np.all(f["SiH2_flux"][idle]>0.) and np.all(f["SiH_flux"][idle]>0.)
    for k in (*result.metadata["surface_growth_species"],"Si_atoms_m2_s"):
        assert np.all(f[k][idle]==0.)


@pytest.mark.slow
def test_missing_witness_is_independent(result):
    r=result
    r.metadata["witness_comparisons"]=[]
    r.warnings.extend(["silicon_budget","rate_cache_accuracy"])
    report=silane.audit(r)
    checks=report["checks"]
    state=r1_states(r)
    assert state["witness_pairs"]=="missing"
    assert all(checks[k]==(v=="passed") for k,v in state.items())
    assert all(checks[k] for k in ("strict_utilization","total_si_balance","element_projection",
        "projection_gap","ports","real_flow","surface","balance_Ar","balance_H","balance_Si"))
    assert "witness_unavailable" in r.warnings
    assert not {"rate_cache_accuracy","silicon_budget"}.intersection(r.warnings)
    assert not report["passed"] and "post_finish_check_failed" in r.assessment["warnings"]["numerical_invalid"]


@pytest.mark.slow
def test_witness_failed(result):
    result.metadata["witness_comparisons"][-1]["pairs"]["total"]["growth"]=.2
    silane.audit(result)
    assert r1_states(result)["witness_pairs"]=="failed"
    assert "rate_cache_accuracy" in result.warnings and "witness_unavailable" not in result.warnings


@pytest.mark.slow
def test_missing_evidence_and_projection(result):
    r=result
    del r.metadata["formation_audit"]
    del r.metadata["ledger"]["Si"]["eta_actual"]
    r.stats["H_projection_gap_s"]=1.e-10*r.stats["H_gross_in_s"]
    silane.audit(r)
    state=r1_states(r)
    assert state["formation_audit"]==state["strict_utilization"]=="missing"
    assert state["projection_gap"]=="failed"
    assert all(state[k]=="passed" for k in ("total_si_balance","balance_Ar","ports","eedf","real_flow"))
    assert "silicon_budget" not in r.warnings and not r.metadata["r1_audit"]["element_ok"]


@pytest.mark.slow
def test_ground_tags(result):
    r=result
    assert r.metadata["r1_audit"]["passed"] and r.convergence["converged"]
    assert not r.assessment["provenance"]["experimentally_validated"]
    i=int(r.mesh.boundary[int(r.surface["edge"][np.flatnonzero(r.surface["patch"]==2)[0]]),0])
    r.nodes["ground_drop"][i]=0.
    r.nodes["potential"][i]=-1.e-6
    assert not r1_checks(r)["sheath_domain"]


def test_conflicting_full_model():
    data=project().model.model_dump()
    p=data["parameters"]
    assert p["neutral_transport"]=="chapman_enskog"
    assert p["hydrogenated_density"] is None
    assert p["r1_linear_tolerance"]==1.e-5
    p.pop("neutral_transport")
    assert Model.model_validate(data).parameters.neutral_transport=="chapman_enskog"
    # Retired R1 switches and the common diffusion coefficient are rejected.
    for key,value in (("neutral_transport","common"),("chemistry_profile","r1_physical"),
                      ("h2_plus_model","qssa"),("collision_profile","distinct")):
        with pytest.raises(ValueError,match=key):
            Model.model_validate(data|{"parameters":p|{key:value}})


@pytest.mark.slow
@pytest.mark.parametrize("cells",[480,960,1920])
def test_pinned_bins(cells,monkeypatch,tmp_path):
    with tempfile.TemporaryDirectory(dir=outside()) as tmp:
        home=Path(tmp)
        monkeypatch.setenv("EFEM_PHYSICS_DB",str(home/"pins"))
        registry=PhysicsDB()
        pin=fixture(registry,home,"full")
        p=project(energy_cells=cells).with_registered_collisions(pin)
        pre=preflight(pin,p.model,db=registry)
        assert pre.passed and pre.energy_cells==cells
        r=p.solve()
        assert r.convergence["converged"] and len(r.series["energy_ev"])==cells
        b=Result.load(r.save(tmp_path/"roundtrip.h5")).verify()
        assert b.metadata["collision_preflight"]["energy_cells"]==cells
        assert b.metadata["r1_audit"]["checks"]["pinned_collision"]
        assert b.convergence["converged"] and home.name not in str(b.summary())
