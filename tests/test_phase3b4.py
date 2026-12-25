"""Phase 3B-4: lightweight GUI / REST / MCP parity and the five-stage decision display.

Two coarse r1_physical icp_sih4_ar cases (mesh size 9 mm) are solved once through the
REST job queue, in parallel:

  X  the C4c-2 research scenario: explicit H2+ transport, Maxwell-Stefan neutral
     transport, a prescribed film H fraction (a-Si:H thickness basis) and half of the
     unassigned electronic loss thermalized into the gas (research_only=true)
  W  the standard QSSA profile with wafer_only deposition (passive walls: SiH_flux)

Pillars covered: REST field metadata and result_status, the read-only registered
collision list (REST and MCP, never local paths), the shared wafer quadrature with
std / underflow in the MCP server, verification_scope, the five-stage decision and
the enriched diagnostics.pecvd_r1 block, and a Playwright run of the GUI on X.
"""
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time

from fastapi.testclient import TestClient
import h5py
import numpy as np
import pytest

from extraordinaryfem import result as result_module
from extraordinaryfem.api import create_app, field_metadata, wafer_series_names
from extraordinaryfem.jobs import TERMINAL, read_json
from extraordinaryfem.mcp_server import (DECISION_KEYS, STAGE_KEYS, Server, aggregate_decision, certification_summary,
                                         clean, decision, gauss_uniformity, registered_collisions, validate)
from extraordinaryfem.project import Project
from extraordinaryfem.result import Result

ROOT=Path(__file__).resolve().parents[1]
TOKEN="phase3b4-token-0123456789abcdef"
SCENARIO=dict(size=.009,chemistry_profile="r1_physical",h2_plus_model="explicit",neutral_transport="maxwell_stefan",
              film_hydrogen_fraction=.1,hydrogenated_density=2200.,electron_heat_fraction=.5)
CASES={"X":SCENARIO,"W":dict(size=.009,chemistry_profile="r1_physical",deposition_wall="wafer_only")}
UNIFORMITY=("mean","std","cv","underflow","nonuniformity","minimum","maximum","integral","edge_exclusion_m")
LIMIT=30000


def model(**kw):
    return Project.from_template("icp_sih4_ar").set_parameters(**kw).model.model_dump(mode="json")


def wait(client,key,limit=600):
    stop=time.monotonic()+limit
    while time.monotonic()<stop:
        info=client.get(f"/v1/jobs/{key}").json()
        if info["state"] in TERMINAL:
            assert info["state"]=="completed",info
            return key
        time.sleep(.2)
    raise TimeoutError(key)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    service=create_app(tmp_path_factory.mktemp("api3b4"),TOKEN,workers=2,memory_mb=4096,timeout=600)
    with TestClient(service,headers={"Authorization":f"Bearer {TOKEN}"}) as c:
        yield c


@pytest.fixture(scope="module")
def cases(client):
    """{name: (job id, result file, Result)} of X and W (solved concurrently)."""
    keys={}
    for name,options in CASES.items():
        response=client.post("/v1/jobs",json={"model":model(**options)})
        assert response.status_code==202,response.text
        keys[name]=response.json()["id"]
    out={}
    for name,key in keys.items():
        wait(client,key)
        file=client.app.state.jobs.directory(key)/"result.h5"
        out[name]=(key,file,Result.load(file))
    return out


def workspace(tmp_path,file,name="r.h5"):
    (tmp_path/"runs").mkdir(exist_ok=True)
    shutil.copyfile(file,tmp_path/"runs"/name)
    return Server(tmp_path,tmp_path/"runs")


def inspect(server,include,name="r.h5",**extra):
    return server.tool_inspect_result({"file":"runs/"+name,"include":include,**extra},{"cancelled":False,"jobs":set()},None)


def close(a,b,rel=1.e-12):
    if a is None or b is None or isinstance(a,bool) or isinstance(b,bool):return a==b
    return math.isclose(a,b,rel_tol=rel,abs_tol=1.e-300)


def path_free(text,*roots):
    """No local path (absolute, UNC or a known root) in a JSON text."""
    assert "\\\\" not in text and not re.search(r"\b[A-Za-z]:[\\/]",text),text[:400]
    for root in (ROOT,*roots):assert str(root) not in text and Path(root).as_posix() not in text


@pytest.mark.slow
def test_scenario(cases):
    x,w=cases["X"][2],cases["W"][2]
    for r in (x,w):
        assert r.convergence["converged"] and r.metadata["plasma_model"]=="CoupledDriver"
        assert r.metadata["wafer_discretization"]=="boundary_gauss_quadrature"
    p=x.model.parameters
    assert (p.h2_plus_model,p.neutral_transport,p.film_hydrogen_fraction,p.hydrogenated_density,p.electron_heat_fraction)==(
        "explicit","maxwell_stefan",.1,2200.,.5)
    a=x.assessment
    assert a["research_only"] is True and a["operating_point_valid"] is False and "research_only" in a["blocking_reasons"]
    assert a["recommendation_eligible"] is False and a["numerical_certified"] is True
    assert x.metadata["r1_audit"]["h2_plus_qssa"]["intermediate_transported"] is True
    assert x.metadata["formation_audit"]["thermalized_W"]>0
    assert w.assessment["research_only"] is False and "SiH_flux" in w.surface


# ------------------------------------------------------------------ Pillar 1: REST
@pytest.mark.slow
def test_field_metadata_c4c2(client,cases):
    key,file,ref=cases["X"]
    meta=client.get(f"/v1/results/{key}?summary=true").json()["field_metadata"]
    a=meta["a_Si_H_rate"]
    assert (a["quantity"],a["label"],a["unit"],a["location"],a["domain"])==(
        "deposition_rate","a-Si:H 換算成膜速度","m/s","wafer","wafer")
    assert a["quantity"]!="velocity" and set(a["locations"])=={"wafer","surface_quadrature"}
    assert meta["deposition_rate"]["quantity"]=="deposition_rate"
    h=meta["H_film_atoms_m2_s"]
    assert (h["domain"],h["location"],h["label"],h["species"],h["unit"])==(
        "boundary","surface_quadrature","膜中 H 取り込み束","H","m⁻² s⁻¹")
    assert h["is_boundary"] and h["nonnegative"] and h["quantity"]=="particle_flux" and "wafer" in h["locations"]
    assert field_metadata(Result.load(file).summary(),wafer_series_names(file))==meta
    key,file,ref=cases["W"]
    s=client.get(f"/v1/results/{key}?summary=true").json()["field_metadata"]["SiH_flux"]
    assert (s["domain"],s["location"],s["label"],s["species"],s["quantity"])==(
        "boundary","surface_quadrature","SiH ラジカル到達束","SiH","particle_flux")
    assert s["is_boundary"] and s["nonnegative"]


@pytest.mark.slow
@pytest.mark.parametrize("summary",[True,False])
def test_result_status(client,cases,summary):
    key,file,ref=cases["X"]
    body=client.get(f"/v1/results/{key}",params={"summary":"true"} if summary else {}).json()
    status=body["result_status"]
    a=ref.assessment
    assert status["wafer_discretization"]=="boundary_gauss_quadrature"
    assert status["stages"]=={k:a[k] for k in STAGE_KEYS}|{"operating_point_valid":False}
    # The stored summary carries the solver-run checks; Result.load (full result) adds the
    # solution_id content-hash check. Each response is compared with its own basis.
    stored=read_json(file.parent/"summary.json")["metadata"]
    cert=(stored if summary else ref.metadata)["certification_status"]
    assert ("solution_id" in cert) is (not summary)
    counts={k:sum(v==k for v in cert.values()) for k in ("passed","failed","not_evaluated","error")}
    assert status["certification"]["counts"]==counts and status["certification"]["total"]==len(cert)
    assert status["certification"]["not_passed"]=={k:v for k,v in cert.items() if v!="passed"}
    assert status["witness_unavailable"] is ("witness_unavailable" in ref.warnings)
    assert status["rate_cache_accuracy"] is ("rate_cache_accuracy" in ref.warnings)
    film=status["film"]
    wd=ref.metadata["wafer_deposition"]
    assert film["pure_Si_equivalent_A_min"]==pytest.approx(wd["full"]["mean_A_min"],rel=1.e-12)
    assert film["prescribed_a_Si_H_A_min"]==pytest.approx(wd["a_Si_H"]["full"]["mean_A_min"],rel=1.e-12)
    assert (film["film_H_atomic_fraction_assumed"],film["film_density_assumed"])==(.1,2200.)
    assert film["thickness_basis"]==ref.metadata["thickness_basis"] and film["stoichiometry"]=="prescribed_input_not_predicted"
    lib=status["collision_library"]
    meta=ref.metadata["collision_library"]
    assert (lib["id"],lib["version"],lib["raw_sha256_short"])==(meta["dataset_id"],meta["version"],meta["sha256"][:12])
    assert lib["registered"] is False and lib["synthetic"] is True
    path_free(json.dumps(status,ensure_ascii=False),client.app.state.jobs.directory(key))


def test_registered_collisions_unset(client,monkeypatch):
    monkeypatch.delenv("EFEM_COLLISION_REGISTRY",raising=False)
    assert client.get("/v1/collisions/registered").json()=={"configured":False,"datasets":[]}
    assert registered_collisions()=={"configured":False,"datasets":[]}
    caps=Server(ROOT).capabilities()
    assert caps["collision_registry"]["configured"] is False


def test_registered_collisions_configured(client,monkeypatch,tmp_path):
    from extraordinaryfem.collision_registry import CollisionRegistry
    from validation.phase2b_4c1 import fixture,outside
    with tempfile.TemporaryDirectory(dir=outside()) as tmp:
        home=Path(tmp)
        pins=home/"pins"
        monkeypatch.setenv("EFEM_COLLISION_REGISTRY",str(pins))
        registry=CollisionRegistry()
        full=fixture(registry,home,"full")
        hybrid=fixture(registry,home,"hybrid")
        (pins/"broken@1.json").write_text("{not json",encoding="utf8")
        (pins/"notes.txt").write_text("ignored",encoding="utf8")
        before=sorted(p.name for p in pins.iterdir())
        response=client.get("/v1/collisions/registered")
        assert response.status_code==200
        body=response.json()
        assert body["configured"] is True and body["available"] is True and body["invalid_entries"]==1
        rows={r["dataset_id"]:r for r in body["datasets"]}
        assert set(rows)=={"fixture_full","fixture_hybrid"}
        for pin,row in ((full,rows["fixture_full"]),(hybrid,rows["fixture_hybrid"])):
            assert (row["dataset_id"],row["version"],row["raw_sha256"],row["normalized_sha256"])==(
                pin.dataset_id,pin.version,pin.raw_sha256,pin.normalized_sha256)
            assert row["parameters"]==pin.parameters()
            assert row["source"]=="https://example.invalid/synthetic-ci" and row["license"]
            assert set(row["coverage"])>={"Ar","SiH4","H2"} and row["coverage"]["SiH4"]["ionization"]=="theoretical"
        assert rows["fixture_hybrid"]["hybrid"] is True and rows["fixture_full"]["hybrid"] is False
        text=response.text
        path_free(text,home,pins,tmp_path)
        assert "private.txt" not in text and '"file"' not in text and home.name not in text
        # MCP: the same read-only list, opt-in through efem_capabilities.
        server=Server(tmp_path)
        args={"include_collision_datasets":True}
        validate(args,next(t for t in server.tools() if t["name"]=="efem_capabilities")["inputSchema"])
        caps=server.tool_capabilities(args,{"cancelled":False,"jobs":set()},None)
        assert caps["collision_registry"]["configured"] is True
        assert clean(caps["collision_datasets"])==clean(body)
        path_free(json.dumps(clean(caps["collision_datasets"]),ensure_ascii=False),home,pins)
        assert "collision_datasets" not in server.tool_capabilities({},{"cancelled":False,"jobs":set()},None)
        # Read only: nothing was written and no route registers a file.
        assert sorted(p.name for p in pins.iterdir())==before
        assert client.post("/v1/collisions/registered",json={"file":str(home/"full_private.txt")}).status_code==405
        routes=[(r.path,sorted(getattr(r,"methods",None) or [])) for r in client.app.routes if "collision" in r.path]
        assert routes==[("/v1/collisions/registered",["GET"])],routes
        # A registry inside the repository is refused without echoing any path.
        monkeypatch.setenv("EFEM_COLLISION_REGISTRY",str(ROOT/"runs"/"pins"))
        refused=client.get("/v1/collisions/registered").json()
        assert refused["configured"] is True and refused["available"] is False and refused["datasets"]==[]
        path_free(json.dumps(refused),home)


# ------------------------------------------------------------------ Pillar 2: MCP
def test_gauss_uniformity_is_shared(monkeypatch):
    rng=np.random.default_rng(11)
    edges=np.r_[0.,np.sort(rng.uniform(0,.15,17)),.15]
    r=[];area=[]
    for a,b in zip(edges,edges[1:]):
        c,h=.5*(a+b),.5*(b-a)
        x=c+h*np.array([-1,1])/math.sqrt(3.)
        r.extend(x);area.extend(2*math.pi*x*h)
    flux=1.e18*(1.+.2*np.cos(30*np.array(r)))
    for edge in (0.,.004):
        assert gauss_uniformity(r,area,flux,edge,True)==result_module.gauss_uniformity(r,area,flux,edge,True)
    calls=[]
    monkeypatch.setattr(result_module,"gauss_uniformity",lambda *a:calls.append(a) or {"shared":True})
    assert gauss_uniformity(r,area,flux,0.,True)=={"shared":True} and len(calls)==1


@pytest.mark.slow
@pytest.mark.parametrize("name",["X","W"])
def test_mcp_general_wafer_std_underflow(cases,tmp_path,name):
    key,file,ref=cases[name]
    server=workspace(tmp_path,file)
    out=inspect(server,["wafer"])
    wafer=out["wafer"]
    general=wafer["general"]
    assert wafer["discretization"]=="boundary_gauss_quadrature" and general
    p=ref.model.parameters
    for series,row in general.items():
        assert row["basis"]=="boundary_gauss_quadrature"
        for part,edge in (("full",0.),("edge_excluded",p.edge_exclusion)):
            direct=ref.wafer.uniformity(series,edge)
            got=row[part]
            assert {"std","underflow"}<=set(got),(series,part)
            for metric in UNIFORMITY:
                if direct[metric] is None or isinstance(direct[metric],bool):assert got[metric]==direct[metric],(series,metric)
                else:assert abs(got[metric]-direct[metric])<=1.e-12*max(abs(direct[metric]),1.e-300),(series,part,metric)
    # The stored summary rows equal 'general' and are named instead of repeated.
    summary=ref.summary()
    for part,stored in (("edge_excluded",summary["wafer"]),("full",summary["wafer_full"])):
        for series in stored:
            if series in wafer["stored_identical_to_general"]:
                assert all(close(stored[series][m],general[series][part][m]) for m in stored[series])
            else:
                assert series in wafer[part]
    assert set(summary["wafer"])<=set(general)
    if name=="X":assert {"a_Si_H_rate","H_film_atoms_m2_s","H2_plus_flux"}<=set(general)


@pytest.mark.slow
def test_mcp_response_limits(cases,tmp_path):
    for name in ("X","W"):
        key,file,ref=cases[name]
        server=workspace(tmp_path,file,name+".h5")
        for include in (["summary"],["deposition"],["wafer"],["assessment"],["stats"],["wafer","wafer_profile"]):
            text=json.dumps(clean(inspect(server,include,name+".h5")))
            assert len(text)<LIMIT,(name,include,len(text))
            path_free(text,tmp_path)
        combined=json.dumps(clean(inspect(server,["summary","wafer","deposition","wafer_profile"],name+".h5")),ensure_ascii=False)
        assert len(combined)<2*LIMIT
        compact=json.dumps(clean(Server.compact(read_json(file.parent/"summary.json"))))
        assert len(compact)<LIMIT,(name,len(compact))


@pytest.mark.slow
def test_mcp_verification_scope(cases,tmp_path):
    key,file,ref=cases["X"]
    server=workspace(tmp_path,file)
    stored=inspect(server,["deposition"])["decision"]
    assert stored["verification_scope"]=="stored_summary"
    assert stored["verification"]["certificate_recomputed"] is False and stored["verification"]["content_hash_verified"] is None
    hashed=inspect(server,["deposition"],verify="content_hash")["decision"]
    assert hashed["verification_scope"]=="content_hash_verified" and hashed["verification"]["content_hash_verified"] is True
    assert hashed["verification"]["solution_id_short"]==ref.metadata["solution_id"][:12]
    full=inspect(server,["deposition","assessment"],verify="full")
    d=full["decision"]
    assert d["verification_scope"]=="full_certificate_recomputed" and d["verification"]["certificate_recomputed"] is True
    assert d["verification"]["content_hash_verified"] is True and d["verification"]["changed_from_stored"]==[]
    assert {k:d[k] for k in STAGE_KEYS}=={k:stored[k] for k in STAGE_KEYS}
    assert full["assessment"]["numerical_certified"] is True
    # The stored summary and the solve response agree on their (stored) basis.
    compact=Server.compact(read_json(file.parent/"summary.json"))
    assert compact["decision"]["verification_scope"]=="stored_summary"
    assert {k:compact["decision"][k] for k in DECISION_KEYS}=={k:stored[k] for k in DECISION_KEYS}
    # Tampered arrays: the stored summary still claims a certificate; only the
    # content hash and the recomputed certificate reveal it.
    tampered=tmp_path/"runs"/"t.h5"
    shutil.copyfile(file,tampered)
    with h5py.File(tampered,"r+") as h:h["nodes"]["Te"][0]*=1.001
    assert inspect(server,["deposition"],"t.h5")["decision"]["verification_scope"]=="stored_summary"
    assert inspect(server,["deposition"],"t.h5")["decision"]["numerical_certified"] is True
    bad=inspect(server,["deposition"],"t.h5",verify="content_hash")["decision"]
    assert bad["verification_scope"]=="stored_summary" and bad["verification"]["content_hash_verified"] is False
    assert "mismatch" in bad["verification"]["note"]
    rerun=inspect(server,["deposition"],"t.h5",verify="full")["decision"]
    assert rerun["verification_scope"]=="full_certificate_recomputed" and rerun["verification"]["content_hash_verified"] is False
    assert rerun["numerical_certified"] is False and "numerical_certified" in rerun["verification"]["changed_from_stored"]
    with pytest.raises(Exception):
        validate({"file":"runs/r.h5","verify":"guess"},next(t for t in server.tools() if t["name"]=="efem_inspect_result")["inputSchema"])


def test_mcp_verification_scope_other_models(tmp_path):
    r=Project.from_template("parallel_plate").solve()
    (tmp_path/"runs").mkdir()
    r.save(tmp_path/"runs"/"plate.h5")
    server=Server(tmp_path,tmp_path/"runs")
    out=inspect(server,["summary"],"plate.h5")
    assert "decision" not in out and out["verification_scope"]=="stored_summary"
    # Non-discharge models archive no solution_id: nothing to compare, so the scope stays stored_summary.
    hashed=inspect(server,["summary"],"plate.h5",verify="content_hash")
    assert "solution_id" not in r.metadata
    assert hashed["verification_scope"]=="stored_summary" and hashed["verification"]["content_hash_verified"] is False
    assert hashed["verification"]["note"]=="no stored solution_id"
    full=inspect(server,["summary"],"plate.h5",verify="full")
    assert full["verification_scope"]=="full_certificate_recomputed" and "no independent certification" in full["verification"]["note"]
    assert full["verification"]["content_hash_verified"] is False


@pytest.mark.slow
def test_mcp_decision_and_pecvd_r1(cases,tmp_path):
    key,file,ref=cases["X"]
    server=workspace(tmp_path,file)
    a=ref.assessment;m=ref.metadata
    dep=inspect(server,["deposition"])
    assert set(dep)=={"file","name","mode","decision","deposition"}
    d=dep["decision"]
    assert set(DECISION_KEYS)<=set(d)
    for k in STAGE_KEYS:assert d[k] is a[k],k
    assert (d["numerical_certified"],d["boundary_valid"],d["research_only"],d["recommendation_eligible"])==(True,True,True,False)
    assert d["operating_point_valid"] is False and "research_only" in d["blocking_reasons"]
    assert d["within_model_applicability"] is (not a["model_limitations"])
    cert=read_json(file.parent/"summary.json")["metadata"]["certification_status"]      # the stored basis
    assert "solution_id" not in cert and m["certification_status"]["solution_id"]=="passed"
    summary=d["certification_status_summary"]
    assert summary["total"]==len(cert) and sum(summary["counts"].values())==len(cert)
    assert summary["witness_pairs"]==cert.get("witness_pairs")
    assert d["witness_unavailable"] is ("witness_unavailable" in ref.warnings)
    assert d["rate_cache_accuracy"] is ("rate_cache_accuracy" in ref.warnings)
    r1=dep["deposition"]["r1"]
    q=m["r1_audit"]["h2_plus_qssa"]
    assert r1["H2_plus_model"]=="explicit" and r1["H2_plus_transported"] is True
    assert r1["H2_plus_wall_fraction"]==q["wall_s"]/q["production_s"] and 0<r1["H2_plus_wall_fraction"]<1
    assert r1["H2_plus_relative_balance"]==q["relative_balance"]<1.e-5
    f=m["formation_audit"]
    assert (r1["thermalized_W"],r1["remaining_unassigned_W"],r1["electron_heat_fraction"])==(
        f["thermalized_W"],f["remaining_unassigned_W"],.5)
    assert r1["thermalized_W"]==pytest.approx(ref.stats["electronic_to_gas_W"],rel=1.e-12)
    assert r1["thermalized_W"]+r1["remaining_unassigned_W"]==pytest.approx(f["unassigned_energy_W"],rel=1.e-10)
    h=m["r1_audit"]["higher_silane"]
    for k in ("omitted_Si2H5_s","omitted_Si3H8_s","propensity_to_formation","disilane_balance_relative"):
        assert r1["higher_silane"][k]==h[k],k
    film=r1["film"]
    wd=m["wafer_deposition"]
    assert film["pure_Si_equivalent_A_min"]==wd["full"]["mean_A_min"]
    assert film["prescribed_a_Si_H_A_min"]==wd["a_Si_H"]["full"]["mean_A_min"]==ref.stats["a_Si_H_A_min"]
    assert film["prescribed_a_Si_H_A_min"]>film["pure_Si_equivalent_A_min"]>0
    assert (film["film_H_atomic_fraction_assumed"],film["film_density_assumed"],film["pure_Si_density"])==(.1,2200.,2329.)
    assert film["thickness_basis"]==m["thickness_basis"]
    lib=r1["collision_dataset"]
    assert (lib["id"],lib["version"],lib["raw_sha256_short"],lib["hybrid"])==(
        m["collision_library"]["dataset_id"],m["collision_library"]["version"],m["collision_library"]["sha256"][:12],False)
    assert set(lib)>={"id","version","raw_sha256_short","coverage","hybrid"}
    # efem_solve (compact): the same five stages and diagnostics.pecvd_r1.
    out=clean(Server.compact(read_json(file.parent/"summary.json")))
    assert {k:out["decision"][k] for k in STAGE_KEYS}=={k:d[k] for k in STAGE_KEYS}
    p=out["diagnostics"]["pecvd_r1"]
    assert p["H2_plus_model"]=="explicit" and p["film"]["film_H_atomic_fraction_assumed"]==.1
    assert p["thermalized_W"]==pytest.approx(f["thermalized_W"],rel=1.e-5) and out["wafer_discretization"]=="boundary_gauss_quadrature"
    # The standard QSSA case is a normal operating point candidate, not research.
    key,file,w=cases["W"]
    other=inspect(workspace(tmp_path,file,"w.h5"),["deposition"],"w.h5")
    assert other["decision"]["research_only"] is False and other["deposition"]["r1"]["H2_plus_model"]=="qssa"
    assert other["deposition"]["r1"]["H2_plus_wall_fraction"] is None
    assert other["deposition"]["r1"]["thermalized_W"]==0 and other["deposition"]["r1"]["electron_heat_fraction"]==0


def test_decision_helpers():
    meta={"plasma_model":"CoupledDriver","certification_status":{"a":"passed","b":"failed","witness_pairs":"not_evaluated",
          "c":"error","d":"weird"},"numerical_certified":True,"research_only":False}
    s=certification_summary(meta)
    assert s["counts"]=={"passed":1,"failed":1,"not_evaluated":1,"error":2} and s["total"]==5
    assert s["not_passed"]=={"b":"failed","c":"error","d":"error","witness_pairs":"not_evaluated"} and s["witness_pairs"]=="not_evaluated"
    assert certification_summary({})is None
    base={"assessment":{"operating_point_valid":False,"numerical_converged":True,"stationary_residual_passed":True,
                        "element_balance_passed":True,"conservation_passed":True,"numerical_certified":False},"metadata":meta}
    unavailable=decision(base|{"warnings":[{"code":"witness_unavailable"}]})
    assert unavailable["witness_unavailable"] is True and unavailable["rate_cache_accuracy"] is False
    failed=decision(base|{"warnings":[{"code":"rate_cache_accuracy"}]})
    assert failed["witness_unavailable"] is False and failed["rate_cache_accuracy"] is True
    # The solver certificate and the split flags must both hold.
    assert unavailable["numerical_certified"] is False
    assert decision(base|{"assessment":base["assessment"]|{"numerical_certified":True}})["numerical_certified"] is True
    legacy=decision({"assessment":{"operating_point_valid":True},"metadata":{}})
    assert legacy["research_only"] is None and legacy["boundary_valid"] is False and legacy["witness_unavailable"] is None
    rows=[{"operating_point_valid":True,"research_only":True,"boundary_valid":True,"within_model_applicability":True},
          {"operating_point_valid":True,"research_only":False,"boundary_valid":False,"within_model_applicability":True}]
    agg=aggregate_decision(rows)
    assert agg["research_only"] is True and agg["boundary_valid"] is False and agg["within_model_applicability"] is True


# ------------------------------------------------------------------ Pillar 3: GUI (Playwright)
@pytest.mark.slow
def test_gui_five_stage_and_c4c2(cases,client,tmp_path,monkeypatch):
    sync_api=pytest.importorskip("playwright.sync_api")
    import uvicorn
    assert (ROOT/"gui"/"dist"/"index.html").is_file(),"gui/dist is not built"
    monkeypatch.setenv("EFEM_HOME",str(tmp_path))
    monkeypatch.delenv("EFEM_COLLISION_REGISTRY",raising=False)
    token=secrets.token_urlsafe(32)
    stamp=time.time()-100
    for i,name in enumerate(("W","X")):                   # X newest: opened at startup
        key=cases[name][0]
        target=tmp_path/"jobs"/key
        shutil.copytree(client.app.state.jobs.directory(key),target)
        os.utime(target,(stamp+10*i,stamp+10*i))
    app=create_app(tmp_path/"jobs",token,workers=1,memory_mb=4096,timeout=300)
    local=TestClient(app,headers={"Authorization":"Bearer "+token})
    sock=socket.socket();sock.bind(("127.0.0.1",0))
    port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=port,log_level="warning",access_log=False))
    thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
    thread.start()
    for _ in range(200):
        if server.started:break
        time.sleep(.02)
    errors=[]
    x=cases["X"][2];m=x.metadata
    q=m["r1_audit"]["h2_plus_qssa"];f=m["formation_audit"]
    fmt4=lambda v:f"{float(f'{v:.4g}'):,}".rstrip("0").rstrip(".") if abs(v)>=.001 else f"{v:.3e}"
    try:
        with sync_api.sync_playwright() as pw:
            try:browser=pw.chromium.launch(channel="msedge" if sys.platform=="win32" else None,headless=True)
            except Exception as ex:pytest.skip(f"No Playwright browser: {ex}")
            page=browser.new_page(viewport={"width":1440,"height":900},accept_downloads=True)
            page.on("pageerror",lambda exc:errors.append("pageerror: "+str(exc)))
            page.on("console",lambda msg:errors.append("console: "+msg.text) if msg.type=="error" else None)
            page.goto(f"http://127.0.0.1:{port}/#token={token}")
            page.wait_for_selector(".green,.toast.error",timeout=60000)
            expect=sync_api.expect
            expect(page.locator(".green")).to_have_text("収束")
            assert page.locator(".green").count()==1
            panel=page.locator(".pecvdPanel")
            expect(panel).to_be_visible()
            # ---- research_only is never a normal operating point.
            box=panel.locator(".pecvdDecision")
            expect(box).to_contain_text("研究・感度設定（通常運転対象外）")
            expect(box).to_have_class(re.compile(r"\bpecvdResearch\b"))
            expect(box.locator("[data-operating]")).to_have_attribute("data-operating","research")
            assert "通常運転有効" not in panel.inner_text()
            expect(panel.locator(".pecvdReasons code")).to_have_text(["research_only"])
            expect(panel.locator(".pecvdReasons")).to_contain_text("研究・感度設定（通常運転対象外）")
            bar=page.locator(".assessBar")
            expect(bar.locator("[data-assess='運転点']")).to_contain_text("研究・感度設定（通常運転対象外）")
            assert "通常運転有効" not in bar.inner_text()
            for label,state in (("数値認証","認証"),("境界成立","成立"),("研究・感度設定","研究用（通常運転対象外）"),
                                ("モデル適用性","要注意" if m["model_limitations"] else "範囲内"),("設計推奨適格","不適格")):
                expect(bar.locator(f"[data-assess='{label}']")).to_contain_text(state)
            assert bar.locator(".green").count()==0 and panel.locator(".green").count()==0
            stages=panel.locator(".pecvdStages .row")
            expect(stages).to_have_count(5)
            assert stages.evaluate_all("r=>r.map(x=>x.dataset.stage)")==list(STAGE_KEYS)
            expect(panel.locator("[data-stage=research_only] b")).to_have_text("研究用（通常運転対象外）")
            expect(panel.locator("[data-stage=numerical_certified] b")).to_have_text("認証")
            expect(panel.locator("[data-stage=recommendation_eligible] b")).to_have_text("不適格")
            cert=read_json(cases["X"][1].parent/"summary.json")["metadata"]["certification_status"]   # the GUI shows the stored summary
            expect(panel.locator(".pecvdCertification")).to_contain_text(f"合格 {sum(v=='passed' for v in cert.values())}")
            # ---- explicit H2+: never labelled as "explicit transport required".
            h2=panel.locator(".pecvdQssa")
            expect(h2).to_have_count(1)
            expect(h2.locator("[data-h2-model=explicit]")).to_contain_text("H₂⁺ 明示輸送")
            assert "明示輸送が必要" not in h2.inner_text() and "明示輸送が必要" not in panel.inner_text()
            expect(h2.locator(".row").filter(has_text="壁面損失割合")).to_contain_text(f"{q['wall_s']/q['production_s']*100:.2f}%")
            expect(h2).to_contain_text("H₂⁺ 収支誤差")
            expect(h2.locator(".row").filter(has_text="QSSA 近似の適用性（参考）")).to_contain_text("適用可" if q["valid"] else "不適用")
            expect(panel.locator("h4").filter(has_text="H₂⁺ 明示輸送")).to_have_count(1)
            expect(panel.locator("h4").filter(has_text="局所 QSSA")).to_have_count(0)
            # ---- thermalized electronic loss.
            energy=panel.locator(".pecvdEnergy")
            expect(energy.locator("[data-energy=thermalized]")).to_contain_text("気体加熱へ移行 (thermalized_W)")
            expect(energy.locator("[data-energy=thermalized]")).to_contain_text(fmt4(f["thermalized_W"])+" W")
            expect(energy.locator("[data-energy=remaining]")).to_contain_text("残余未確定損失 (remaining_unassigned_W)")
            expect(energy.locator("[data-energy=remaining]")).to_contain_text(fmt4(f["remaining_unassigned_W"])+" W")
            titles=" ".join(energy.locator(".row").evaluate_all("r=>r.map(x=>x.title)"))
            assert "気体加熱には加えない" not in titles and "気体加熱には加えない" not in energy.inner_text()
            # ---- a-Si:H next to the pure-Si equivalent, as an assumption.
            film=panel.locator(".pecvdFilm")
            a_si=m["wafer_deposition"]["a_Si_H"]["full"]["mean_A_min"];pure=m["wafer_deposition"]["full"]["mean_A_min"]
            expect(film.locator("[data-film=a_Si_H]")).to_contain_text(fmt4(a_si)+" Å/min")
            expect(film.locator(".row").filter(has_text="純 Si 換算")).to_contain_text(fmt4(pure)+" Å/min")
            expect(film).to_contain_text("H 10 at.% · 2,200 kg/m³")
            expect(film).to_contain_text("予測した膜組成（化学量論）ではありません")
            # ---- higher silanes: the four ratios plus the four formation rows.
            expect(panel.locator(".pecvdHigher .row")).to_have_count(4)
            formation=panel.locator(".pecvdHigherFormation .row")
            expect(formation).to_have_count(4)
            for text in ("未解像 Si₂H₅ 生成率","未解像 Si₃H₈ 生成率","未解像生成 / Si₂H₆ 生成","Si₂H₆ 収支の相対誤差"):
                expect(panel.locator(".pecvdHigherFormation")).to_contain_text(text)
            expect(panel.locator("[data-collision]")).to_contain_text(m["collision_library"]["dataset_id"])
            # ---- wafer series: the a-Si:H rate is a deposition rate (Å/min), never a velocity.
            assert "a_Si_H_rate" in page.get_by_label("評価する粒子種").locator("option").evaluate_all("o=>o.map(x=>x.value)")
            page.get_by_role("button",name="ウェハ分布",exact=True).click()
            page.get_by_label("径方向の分布").select_option("a_Si_H_rate")
            expect(page.locator(".chartUnit")).to_have_text("a-Si:H 換算成膜速度 [Å/min]")
            # ---- Controls (Advisor #5 §9.3 exposure matrix).
            page.get_by_role("button",name="物理条件").click()
            expect(page.get_by_label("反応系",exact=True)).to_have_value("r1_physical")
            expect(page.get_by_label("H₂⁺ 輸送モデル",exact=True)).to_have_value("explicit")
            expect(page.get_by_label("中性輸送",exact=True)).to_be_disabled()
            closure=page.get_by_label("化学種別の輸送式",exact=True)
            expect(closure).to_be_enabled()
            expect(closure).to_have_value("maxwell_stefan")
            closure.select_option("chapman_enskog")
            expect(closure).to_have_value("chapman_enskog")
            closure.select_option("maxwell_stefan")
            def saved():
                with page.expect_download() as item:
                    page.get_by_label("保存",exact=True).click()
                return json.loads(Path(item.value.path()).read_text(encoding="utf8"))
            def valid(project):
                response=local.post("/v1/validate",json=project)
                assert response.status_code==200,response.text
                return project["parameters"]
            assert valid(saved())["neutral_transport"]=="maxwell_stefan"
            page.get_by_role("button",name="感度・膜厚仮定・研究設定").click()
            expect(page.locator(".researchNote")).to_contain_text("research_only")
            expect(page.get_by_label("SiH₃ 非成長損失の分岐",exact=True)).to_have_value("coverage_split")
            share=page.get_by_label("膜中 H 比率（仮定）",exact=True)
            expect(share).to_have_value("10")
            expect(page.get_by_label("a-Si:H 膜密度（仮定）",exact=True)).to_have_value("2200")
            share.fill("0");share.press("Tab")
            expect(page.get_by_label("a-Si:H 膜密度（仮定）",exact=True)).to_have_count(0)
            cleared=valid(saved())
            assert cleared["film_hydrogen_fraction"]==0 and cleared["hydrogenated_density"] is None
            share.fill("5");share.press("Tab")
            expect(page.get_by_label("a-Si:H 膜密度（仮定）",exact=True)).to_have_value("2200")
            paired=valid(saved())
            assert paired["film_hydrogen_fraction"]==.05 and paired["hydrogenated_density"]==2200
            page.get_by_label("SiH₃ 非成長損失の分岐",exact=True).select_option("all_abstraction")
            page.locator(".r1Research summary").click()
            badge=page.locator(".r1Research .researchBadge")
            expect(badge).to_have_text("研究用")
            heat=page.get_by_label("電子損失の気体加熱移行",exact=True)
            expect(heat).to_have_value("0.5")
            heat.select_option("1")
            expect(page.get_by_label("符号付き電位（浮遊窓）",exact=True)).to_have_value("false")
            research=valid(saved())
            assert research["silyl_non_growth_branch"]=="all_abstraction" and research["electron_heat_fraction"]==1
            registry=page.get_by_label("登録済み衝突データ",exact=True)
            expect(registry).to_be_enabled(timeout=15000)
            assert registry.locator("option").evaluate_all("o=>o.map(x=>x.value)")==[""]
            expect(page.locator("[data-registry]")).to_have_attribute("data-registry","unset")
            left=page.locator(".leftPanel").inner_html()
            assert "r1_min_field_td" not in left and "h2_plus_rate_scale" not in left
            assert page.locator("input[type=file]").filter(has=page.locator("[accept*=json]")).count()==0
            # energy_cells: selectable with explicit H2+ (480 / 960 / 1920), fixed at 480 otherwise.
            page.get_by_role("button",name="数値設定").click()
            cells=page.get_by_label("エネルギー分割",exact=True)
            expect(cells).to_have_value("480")
            assert cells.locator("option").evaluate_all("o=>o.map(x=>x.value)")==["480","960","1920"]
            expect(page.locator("[data-r1-fixed='エネルギー分割']")).to_have_count(0)
            cells.select_option("960")
            fine=valid(saved())
            assert fine["energy_cells"]==960 and fine["neutral_transport"]=="maxwell_stefan" and fine["h2_plus_model"]=="explicit"
            page.get_by_label("H₂⁺ 輸送モデル",exact=True).select_option("qssa")
            expect(page.locator("[data-r1-fixed='エネルギー分割']")).to_contain_text("480")
            assert valid(saved())["energy_cells"]==480
            page.get_by_label("反応系",exact=True).select_option("reference")
            reference=valid(saved())
            assert reference["electron_heat_fraction"]==0 and reference["film_hydrogen_fraction"]==0
            assert reference["silyl_non_growth_branch"]=="coverage_split" and reference["neutral_transport"]=="chapman_enskog"
            expect(page.get_by_role("button",name="感度・膜厚仮定・研究設定")).to_have_count(0)
            # ---- the QSSA case keeps the QSSA wording and is not research.
            page.get_by_role("button",name="ジョブ履歴",exact=True).first.click()
            page.locator("tr").filter(has_text=cases["W"][0][:6]).get_by_role("button",name="開く").click()
            expect(page.locator(".pecvdQssa")).to_contain_text("QSSA の妥当性",timeout=30000)
            expect(page.locator("[data-stage=research_only] b")).to_have_text("通常設定")
            expect(page.locator(".pecvdDecision")).not_to_contain_text("研究・感度設定")
            expect(page.locator(".pecvdEnergy")).to_contain_text("行き先未確定の損失")
            expect(page.locator("[data-energy]")).to_have_count(0)
            assert page.locator(".green").count()==1
            browser.close()
    finally:
        server.should_exit=True;thread.join(15);sock.close()
        local.close()
    assert not errors,errors
