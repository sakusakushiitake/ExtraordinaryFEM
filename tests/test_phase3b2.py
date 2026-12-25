"""Phase 3B-2: SiH4/Ar ICP PECVD (C4a-2 CoupledDriver) in the API, MCP server and GUI.

A coarse icp_sih4_ar case (mesh size 8 mm, ~1.3k nodes, about 10 s) is solved
once through the REST job queue; the API, in-process MCP and GUI checks reuse
it. The stdio MCP check runs its own coarse solve through `efem mcp`.
"""
import json
import os
import re
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import unquote

from fastapi.testclient import TestClient
import h5py
import numpy as np
import pytest

from extraordinaryfem.api import SURFACE_PATCHES, create_app
from extraordinaryfem.field_metadata import field_metadata, is_wafer_name, species_label, wafer_series_names
from extraordinaryfem.jobs import TERMINAL
from extraordinaryfem.mcp_diagnostics import PECVD_STATS, plasma_diagnostics
from extraordinaryfem.mcp_results import deposition
from extraordinaryfem.mcp_schemas import COUPLED_DRIVER_CALIBRATION, clean, estimate
from extraordinaryfem.mcp_server import Server, ToolError
from extraordinaryfem.pecvd import PATCH
from extraordinaryfem.project import Project
from extraordinaryfem.result import Result

ROOT=Path(__file__).resolve().parents[1]
TOKEN="phase3b2-token-0123456789abcdef"
COARSE={"size":.008}
META_KEYS={"label","quantity","species","phase","location","domain","unit","nonnegative","preferred_scale","is_boundary","locations"}
INTERNAL=[f"Y{i}" for i in range(7,16)]
BOUNDARY=("alpha_s","sheath_drop","window_drop","ground_drop")
DENSITIES=("ne","Ar","Ar_meta","Ar_plus","SiH4","SiH3","SiH2","SiH","Si2H6","H2","H","SiH3_plus","SiH2_plus","H3_plus","SiH3_minus")
WAFER_SERIES=("ion_flux","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux","deposition_rate","Si_atoms_m2_s",
              "theta_H_ads","theta_vacant")


def sih4_model(**kw):
    return Project.from_template("icp_sih4_ar").set_parameters(**(COARSE|kw)).model.model_dump(mode="json")


def run(client,payload,limit=300):
    response=client.post("/v1/jobs",json=payload)
    assert response.status_code==202,response.text
    key=response.json()["id"]
    stop=time.monotonic()+limit
    while time.monotonic()<stop:
        info=client.get(f"/v1/jobs/{key}").json()
        if info["state"] in TERMINAL:
            assert info["state"]=="completed",info
            return key
        time.sleep(.1)
    raise TimeoutError(key)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    service=create_app(tmp_path_factory.mktemp("api3b2"),TOKEN,workers=1,memory_mb=4096,timeout=300)
    with TestClient(service,headers={"Authorization":f"Bearer {TOKEN}"}) as c:
        yield c


@pytest.fixture(scope="module")
def silane(client):
    key=run(client,{"model":sih4_model()})
    file=client.app.state.jobs.directory(key)/"result.h5"
    return key,file,Result.load(file).verify()


@pytest.fixture(scope="module")
def plain(client):
    """A completed result without a surface group (electrostatic parallel plate)."""
    model=client.post("/v1/projects",json={"template":"parallel_plate"}).json()
    key=run(client,{"model":model})
    return key,client.app.state.jobs.directory(key)/"result.h5"


# ------------------------------------------------------------------ API
@pytest.mark.slow
def test_summary_field_metadata_icp_sih4_ar(client,silane):
    key,file,ref=silane
    assert ref.convergence["converged"] and "SiH4" in ref.model.parameters.gas
    assert ref.metadata["plasma_model"]=="CoupledDriver" and ref.metadata["data_fidelity"]=="synthetic"
    summary=client.get(f"/v1/results/{key}?summary=true").json()
    meta=summary["field_metadata"]
    assert list(meta)==sorted(meta)
    fields=summary["fields"]
    assert set(fields["surface"])>={"r","z","area","patch","deposition_rate","theta_H_ads","ion_energy_eV","stefan_velocity"}
    names=set(fields["nodes"])|set(fields["cells"])|set(fields["surface"])|set(summary["wafer"])|set(WAFER_SERIES)
    assert names<=set(meta)
    for name,entry in meta.items():
        assert set(entry)==(META_KEYS|{"discretization"} if entry["location"]=="wafer" else META_KEYS),name                                 # unchanged key set (Phase 3B-1 contract)
        assert entry["preferred_scale"] in ("log","linear") and entry["domain"] in ("plasma_gas","all","wafer","boundary")
    # Species densities: formula labels, log scale, gas domain.
    for name in DENSITIES[1:]:
        m=meta[name]
        assert m["quantity"]=="number_density" and m["preferred_scale"]=="log" and m["domain"]=="plasma_gas",name
        assert m["location"]=="node" and m["is_boundary"] is False and m["unit"]=="m⁻³",name
    assert meta["SiH3_minus"]["label"]=="SiH₃⁻ 負イオン密度" and meta["SiH3_minus"]["species"]=="SiH3_minus"
    assert meta["SiH3_plus"]["label"]=="SiH₃⁺ イオン密度" and meta["H3_plus"]["label"]=="H₃⁺ イオン密度"
    assert meta["SiH4"]["label"]=="SiH₄ 密度" and meta["Si2H6"]["label"].startswith("Si₂H₆")
    assert meta["SiH3"]["label"]=="SiH₃ ラジカル密度" and meta["H"]["label"]=="H 原子密度"
    # Gas-state quantities stored without a unit get one.
    kn=meta["Kn_gap"]
    assert kn["quantity"]=="knudsen_number" and kn["unit"]=="1" and kn["domain"]=="plasma_gas" and kn["label"].startswith("クヌーセン数")
    assert kn["preferred_scale"]=="linear" and meta["rho"]["quantity"]=="mass_density" and meta["rho"]["unit"]=="kg/m³"
    # Internal continuation mass fractions: identified by quantity, never a species.
    for name in INTERNAL:
        m=meta[name]
        assert species_label(name) is None and m["species"] is None,name
        assert m["quantity"]=="mass_fraction" and m["domain"]=="plasma_gas" and m["preferred_scale"]=="linear",name
        assert m["label"]==f"内部質量分率 {name}" and m["location"]=="node" and m["is_boundary"] is False
    for name in BOUNDARY:
        assert meta[name]["location"]=="boundary_node" and meta[name]["is_boundary"] is True,name
    assert meta["alpha_s"]["locations"]==["boundary_node","surface_quadrature"]
    # Wafer series first (what the GUI draws), boundary quadrature as a second location.
    for name in WAFER_SERIES:
        m=meta[name]
        assert m["location"]=="wafer" and m["locations"]==["wafer","surface_quadrature"] and m["is_boundary"] is False,name
    d=meta["deposition_rate"]
    assert d["label"]=="堆積速度" and d["quantity"]=="deposition_rate" and d["unit"]=="m/s"
    assert meta["theta_H_ads"]["quantity"]=="surface_coverage" and meta["theta_H_ads"]["unit"]=="1"
    assert meta["theta_vacant"]["nonnegative"] and meta["Si_atoms_m2_s"]["quantity"]=="particle_flux"
    assert meta["SiH3_minus_flux"]["label"]=="SiH₃⁻ 束" and meta["SiH3_minus_flux"]["species"]=="SiH3_minus"
    # Surface-only quantities: boundary Gauss points.
    for name in ("ion_energy_eV","stefan_velocity","mass_flux","site_residual","patch","z","Tw","drop"):
        m=meta[name]
        assert m["location"]=="surface_quadrature" and m["locations"]==["surface_quadrature"],name
        assert m["phase"]=="surface" and m["domain"]=="boundary" and m["is_boundary"] is True and m["preferred_scale"]=="linear",name
    assert meta["ion_energy_eV"]["unit"]=="eV" and meta["stefan_velocity"]["quantity"]=="velocity"
    assert meta["z"]["unit"]=="m" and meta["Tw"]["unit"]=="K" and meta["patch"]["quantity"]=="index"
    # Discovered wafer series (non-flux names included, r/area/EEDF excluded).
    names=wafer_series_names(file)
    assert set(WAFER_SERIES)<=set(names) and not {"r","area","energy_ev","eedf","eedf_density"}&set(names)
    assert is_wafer_name("theta_H_ads") and is_wafer_name("Si_atoms_m2_s") and not is_wafer_name("history_theta_x")
    assert not is_wafer_name("ring_theta_H_ads") and not is_wafer_name("ring_Si_atoms_m2_s")
    # The full result carries the same metadata.
    full=client.get(f"/v1/results/{key}",params={"fields":"SiH3_minus"}).json()
    assert full["field_metadata"]==meta and list(full["nodes"])==["SiH3_minus"]
    # The stored summary path and the HDF5 path agree.
    again=Result.load(file).verify().summary()
    assert field_metadata(again,names)==meta


@pytest.mark.slow
def test_field_streams_pecvd_species(client,silane):
    key,file,ref=silane
    for name in ("SiH3_minus","SiH3","SiH2","Si2H6","Kn_gap","rho","Y7"):
        response=client.get(f"/v1/results/{key}/field/nodes/{name}.bin")
        assert response.status_code==200,name
        assert response.headers["content-type"]=="application/octet-stream"
        data=np.frombuffer(response.content,dtype="<f4")
        assert len(data)==len(ref.mesh.points)==int(response.headers["x-efem-count"])
        np.testing.assert_array_equal(data,ref.nodes[name].astype(np.float32))
    assert unquote(client.get(f"/v1/results/{key}/field/nodes/SiH3_minus.bin").headers["x-efem-unit"])=="m⁻³"
    assert client.get(f"/v1/results/{key}/field/nodes/theta_H_ads.bin").status_code==404   # surface data, not nodal
    response=client.get(f"/v1/results/{key}/field/nodes/SiH3_minus.bin")
    assert response.headers["x-content-type-options"]=="nosniff" and response.headers["cache-control"]=="no-store"
    assert client.get(f"/v1/results/{key}/field/nodes/SiH3_minus.bin",headers={"Authorization":"Bearer wrong"}).status_code==401
    series=client.get(f"/v1/results/{key}/series",params={"names":"r,deposition_rate,theta_H_ads,Si_atoms_m2_s"}).json()["series"]
    assert set(series)=={"r","deposition_rate","theta_H_ads","Si_atoms_m2_s"}


@pytest.mark.slow
def test_surface_endpoint(client,silane,plain):
    key,file,ref=silane
    response=client.get(f"/v1/results/{key}/surface")
    assert response.status_code==200,response.text
    assert response.headers["x-content-type-options"]=="nosniff" and response.headers["cache-control"]=="no-store"
    body=response.json()
    assert set(body)=={"surface","units","count","patches"}
    surface=body["surface"]
    assert set(surface)==set(ref.surface) and body["count"]==len(ref.surface["r"])
    for name,values in ref.surface.items():
        np.testing.assert_allclose(np.asarray(surface[name],dtype=float),values,rtol=0,atol=0)
    assert body["units"]["deposition_rate"]=="m/s" and body["units"]["ion_energy_eV"]=="eV" and body["units"]["z"]=="m"
    assert body["patches"]=={str(k):v for k,v in PATCH.items()} and SURFACE_PATCHES==PATCH
    # Name and patch filters.
    wafer=client.get(f"/v1/results/{key}/surface",params={"names":"r,deposition_rate,patch","patch":"wafer"}).json()
    assert set(wafer["surface"])=={"r","deposition_rate","patch"} and set(wafer["surface"]["patch"])=={2.}
    pick=ref.surface["patch"]==2
    assert wafer["count"]==int(pick.sum())>0
    np.testing.assert_array_equal(wafer["surface"]["deposition_rate"],ref.surface["deposition_rate"][pick])
    both=client.get(f"/v1/results/{key}/surface",params={"names":"patch","patch":"side,6"}).json()
    assert set(both["surface"]["patch"])=={3.,6.} and both["count"]==int(np.isin(ref.surface["patch"],[3,6]).sum())
    assert client.get(f"/v1/results/{key}/surface",params={"patch":"moon"}).status_code==422
    assert client.get(f"/v1/results/{key}/surface",params={"names":"../x"}).status_code==400
    assert client.get(f"/v1/results/{key}/surface",params={"case":200}).status_code==422
    # The response never carries local paths or collision tables.
    text=response.text
    assert str(file.parent) not in text and "sigma" not in text and "cross" not in text
    # Auth, origin and job id checks.
    assert client.get(f"/v1/results/{key}/surface",headers={"Authorization":"Bearer wrong"}).status_code==401
    assert client.get(f"/v1/results/{key}/surface",headers={"Origin":"http://evil.example"}).status_code==403
    assert client.get("/v1/results/"+"0"*32+"/surface").status_code==404
    assert client.get("/v1/results/..%2F..%2Fetc/surface").status_code in (404,422)
    # A result without boundary quadrature: 404.
    other,target=plain
    missing=client.get(f"/v1/results/{other}/surface")
    assert missing.status_code==404 and "surface" in missing.json()["detail"]
    # HDF5 link safety: soft, external and virtual storage are refused (checked in this order).
    with h5py.File(target,"a") as h:
        h["surface"]=h5py.SoftLink("/mesh")
    assert "soft links" in client.get(f"/v1/results/{other}/surface").json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface"]
        h["surface"]=h5py.ExternalLink("elsewhere.h5","/surface")
    rejected=client.get(f"/v1/results/{other}/surface")
    assert rejected.status_code==422 and "external links" in rejected.json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface"]
        g=h.create_group("surface")
        g.create_dataset("r",data=np.zeros(3))
        g["z"]=h5py.SoftLink("/surface/r")
    assert "soft links" in client.get(f"/v1/results/{other}/surface").json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface/z"]
        h["surface"]["z"]=h5py.ExternalLink("elsewhere.h5","/z")
    assert "external links" in client.get(f"/v1/results/{other}/surface").json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface/z"]
        h["surface"].create_dataset("z",shape=(3,),dtype="f8",external=[("raw.bin",0,24)])
    assert "external or virtual" in client.get(f"/v1/results/{other}/surface").json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface/z"]
        layout=h5py.VirtualLayout(shape=(3,),dtype="f8")
        layout[:]=h5py.VirtualSource(".","/surface/r",shape=(3,))
        h["surface"].create_virtual_dataset("z",layout)
    assert "external or virtual" in client.get(f"/v1/results/{other}/surface").json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface/z"]
        h["surface"].create_dataset("z",data=np.zeros(4))
    assert "Inconsistent" in client.get(f"/v1/results/{other}/surface").json()["detail"]
    with h5py.File(target,"a") as h:
        del h["surface/z"]
        h["surface"].create_dataset("z",data=np.ones(3))
    ok=client.get(f"/v1/results/{other}/surface").json()
    assert ok["surface"]=={"r":[0.,0.,0.],"z":[1.,1.,1.]} and ok["count"]==3


# ------------------------------------------------------------------ MCP (in process)
@pytest.mark.slow
def test_mcp_pecvd_inspect_and_policy(silane,tmp_path,monkeypatch):
    key,file,ref=silane
    root=tmp_path
    (root/"runs").mkdir()
    target=root/"runs"/"sih4.h5"
    shutil.copyfile(file,target)
    server=Server(root,root/"runs",strict_design_only=True)
    state={"cancelled":False,"jobs":set()}
    out=clean(server.tool_inspect_result({"file":"runs/sih4.h5","include":["summary","wafer","deposition","wafer_profile"]},state,None))
    text=json.dumps(out,ensure_ascii=False)
    s=out["summary"]
    for k in PECVD_STATS:
        assert s["stats"][k]==pytest.approx(ref.stats[k],rel=1.e-5),k    # clean() keeps 6 digits
    d=s["diagnostics"]
    assert d["plasma_model"]=="CoupledDriver" and d["data_fidelity"]=="synthetic" and d["thermochemistry_complete"] is False
    assert d["pecvd"]==pytest.approx({k:ref.stats[k] for k in PECVD_STATS},rel=1.e-5)
    assert d["active_collision_partners"]==ref.metadata["active_collision_partners"]
    assert d["excluded_reactions"]["count"]==len(ref.metadata["excluded_reactions"])>0
    assert s["discharge_state"]=="sustained" and not s["assessment"]["provenance"]["experimentally_validated"]
    # Non-flux wafer series: discovered and summarized.
    assert {"deposition_rate","Si_atoms_m2_s","theta_H_ads","theta_vacant"}<=set(out["wafer_series"]["other"])
    assert {"ion_flux","SiH3_flux","SiH2_flux","H_flux","SiH3_minus_flux"}<=set(out["wafer_series"]["flux"])
    g=out["wafer"]["general"]
    assert {"deposition_rate","Si_atoms_m2_s","theta_H_ads","theta_vacant"}<=set(g)
    assert g["deposition_rate"]["full"]["mean"]==pytest.approx(ref.metadata["wafer_deposition"]["full"]["mean_m_s"],rel=1.e-3)
    assert len(out["wafer_profile"]["r_m"])==len(out["wafer_profile"]["theta_H_ads"])<=200
    # Deposition report: metadata values verbatim plus a bounded per-patch summary.
    dep=out["deposition"]
    wd=ref.metadata["wafer_deposition"]
    assert dep["available"] is True and dep["data_fidelity"]=="synthetic" and dep["thermochemistry_complete"] is False
    assert dep["wafer_deposition"]["full"]["mean_A_min"]==pytest.approx(wd["full"]["mean_A_min"],rel=1.e-5)
    assert dep["wafer_deposition"]["edge_excluded"]["cv"]==pytest.approx(wd["edge_excluded"]["cv"],rel=1.e-5)
    si=dep["ledger"]["Si"]
    assert si["nominal_limit_A_min"]==pytest.approx(ref.metadata["ledger"]["Si"]["nominal_limit_A_min"],rel=1.e-5)
    assert si["fractions"]["wafer"]==pytest.approx(ref.stats["Si_utilization"],rel=1.e-5)
    assert set(dep["ledger"])=={"Ar","Si","H"}
    assert dep["collision_manifest_sha256"]==ref.metadata["collision_manifest_sha256"]
    assert dep["experimentally_validated"] is False
    patches=dep["patches"]
    assert {"wafer","side","window"}<=set(patches)
    w=patches["wafer"]
    pick=ref.surface["patch"]==2
    assert w["patch"]==2 and w["points"]==int(pick.sum())
    area=ref.surface["area"][pick]
    mean=float(area@ref.surface["deposition_rate"][pick]/area.sum())
    assert w["deposition_rate"]["mean"]==pytest.approx(mean,rel=1.e-5)
    assert w["deposition_rate"]["mean_A_min"]==pytest.approx(wd["full"]["mean_A_min"],rel=1.e-3)
    for name in ("deposition_rate","theta_H_ads","ion_energy_eV","stefan_velocity"):
        v=w[name]
        assert v["min"]<=v["mean"]<=v["max"],name
    # Bounded: no quadrature arrays, no local paths, no raw cross sections.
    assert len(text)<40000 and "sigma" not in text and "energy_ev" not in text
    assert str(tmp_path) not in text and str(ROOT) not in text and "\\\\" not in text
    for row in patches.values():
        assert all(not isinstance(v,list) for v in row.values())
    # Results without PECVD data report that plainly.
    assert deposition({"metadata":{},"stats":{}},None)["available"] is False
    assert plasma_diagnostics({"ne_avg":1.},{})=={}
    assert "pecvd" not in plasma_diagnostics({"element_error":1.e-9},{"plasma_model":"GeneralPlasma"})
    assert is_wafer_name("theta_H_ads") and is_wafer_name("theta_vacant") and is_wafer_name("Si_atoms_m2_s")
    assert not is_wafer_name("history_rate") and not is_wafer_name("ring_theta_H_ads") and not is_wafer_name("area")
    # Link safety applies to the surface group as well.
    for kind in ("soft","external"):
        bad=root/"runs"/f"{kind}.h5"
        shutil.copyfile(target,bad)
        with h5py.File(bad,"a") as h:
            h["surface"]["linked"]=h5py.SoftLink("/surface/r") if kind=="soft" else h5py.ExternalLink("other.h5","/x")
        with pytest.raises(ToolError,match=kind):
            server.tool_inspect_result({"file":f"runs/{kind}.h5","include":["deposition"]},state,None)
    # --strict-design-only: film_density is a calibration variable, gas.SiH4 an operating one.
    common={"template":"icp_sih4_ar","parameters":COARSE,"budget":3,"max_nodes":20000}
    with pytest.raises(ValueError,match="allow_non_design"):
        server.tool_optimize(common|{"bounds":{"film_density":[2000.,2400.]}},state,None)
    with pytest.raises(ToolError,match="strict-design-only"):
        server.tool_optimize(common|{"bounds":{"film_density":[2000.,2400.]},"allow_non_design":True},state,None)
    reached=[]
    def stop(spec,args,state,token):
        reached.append(spec)
        raise ToolError("stopped before solving")
    monkeypatch.setattr(server,"run_job",stop)
    with pytest.raises(ToolError,match="stopped before solving"):
        server.tool_optimize(common|{"bounds":{"gas.SiH4":[.85,.95]}},state,None)
    study=reached[0]["study"]
    assert reached[0]["kind"]=="optimization" and study["allow_non_design"] is False and "gas.SiH4" in study["bounds"]


def test_mcp_cost_estimate_coupled_driver():
    gas={"gas":{"Ar":.1,"SiH4":.9}}
    for nodes,seconds,mib in COUPLED_DRIVER_CALIBRATION:
        e=estimate("icp",nodes,gas)
        assert e["time_s_estimate"]==pytest.approx(seconds,rel=.01) and e["ram_mb_estimate"]==pytest.approx(mib,rel=.01)
        assert e["time_s_range"]==[round(seconds/3,1),round(seconds*3,1)]
        assert "CoupledDriver" in e["model"] and "±3x" in e["basis"] and e["data_fidelity"]=="synthetic"
        assert "continuation" in e["basis"]
    assert COUPLED_DRIVER_CALIBRATION==((3460,14.0,133),(14768,46.2,335),(39861,132.9,823))
    small,large=estimate("icp",1300,gas),estimate("icp",80000,gas)
    assert 0<small["time_s_estimate"]<14 and large["time_s_estimate"]>132.9 and large["ram_mb_estimate"]>823
    assert "GeneralPlasma" in estimate("icp",15400,{"gas":{"Ar":.1,"O2":.9}})["model"]
    assert "model" not in estimate("icp",15400,{"gas":{"Ar":.9,"N2":.1}})


# ------------------------------------------------------------------ MCP (stdio)
class Session:
    def __init__(self,root):
        env=os.environ|{"PYTHONPATH":str(ROOT),"PYTHONUTF8":"1","EFEM_HOME":str(root/"runs")}
        self.process=subprocess.Popen([sys.executable,"-m","extraordinaryfem.cli","mcp","--root",str(root),"--timeout","240",
                                       "--max-nodes","20000","--strict-design-only"],
                                      cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.next=0
    def request(self,method,params=None):
        self.next+=1
        self.process.stdin.write((json.dumps({"jsonrpc":"2.0","id":self.next,"method":method,
                                              **({"params":params} if params is not None else {})})+"\n").encode())
        self.process.stdin.flush()
        while True:
            line=self.process.stdout.readline()
            assert line,self.process.stderr.read().decode("utf8","replace")[-2000:]
            message=json.loads(line)
            if message.get("id")==self.next:return message
    def tool(self,name,arguments):
        result=self.request("tools/call",{"name":name,"arguments":arguments})["result"]
        return result["isError"],json.loads(result["content"][0]["text"])
    def close(self):
        self.process.stdin.close()
        code=self.process.wait(60)
        self.process.stdout.close();self.process.stderr.close()
        return code


@pytest.mark.slow
def test_mcp_stdio_icp_sih4_ar(tmp_path):
    session=Session(tmp_path)
    try:
        assert session.request("initialize",{"protocolVersion":"2025-06-18","capabilities":{},
                                             "clientInfo":{"name":"pytest","version":"1"}})["result"]
        tools={t["name"]:t for t in session.request("tools/list")["result"]["tools"]}
        for name in ("efem_solve","efem_estimate_cost","efem_validate_model","efem_sweep","efem_optimize"):
            assert "icp_sih4_ar" in tools[name]["inputSchema"]["properties"]["template"]["enum"],name
        include=tools["efem_inspect_result"]["inputSchema"]["properties"]["include"]["items"]["enum"]
        assert "deposition" in include and "wafer_profile" in include
        assert "CoupledDriver" in tools["efem_estimate_cost"]["description"] and "PECVD" in tools["efem_solve"]["description"]
        rows=json.loads(session.request("resources/read",{"uri":"efem://templates"})["result"]["contents"][0]["text"])["templates"]
        row=next(r for r in rows if r["name"]=="icp_sih4_ar")
        assert row["mode"]=="icp" and row["discharge"]
        error,caps=session.tool("efem_capabilities",{})
        assert not error and "icp_sih4_ar" in caps["templates"] and caps["strict_design_only"] is True
        assert "film_density" in caps["variable_classes"]["calibration"] and "gas.SiH4" in caps["variable_classes"]["operating"]
        error,cost=session.tool("efem_estimate_cost",{"template":"icp_sih4_ar","parameters":COARSE})
        assert not error and cost["mode"]=="icp" and cost["within_max_nodes"] and cost["nodes"]>500
        e=cost["estimate"]
        assert "CoupledDriver" in e["model"] and len(e["calibration"])==3 and e["data_fidelity"]=="synthetic"
        error,out=session.tool("efem_solve",{"template":"icp_sih4_ar","parameters":COARSE,"output":"pecvd/coarse.h5"})
        assert not error,out
        assert out["convergence"]["converged"] and out["discharge_state"]=="sustained"
        assert e["time_s_range"][0]<=out["elapsed_s"]<=e["time_s_range"][1]*2
        for k in PECVD_STATS:
            assert k in out["stats"],k
        d=out["diagnostics"]
        assert d["plasma_model"]=="CoupledDriver" and d["data_fidelity"]=="synthetic" and d["thermochemistry_complete"] is False
        assert set(d["pecvd"])==set(PECVD_STATS) and len(d["active_collision_partners"])>=3
        assert {"synthetic_plasma"}<={w["code"] for w in out["warnings"]}
        assert not out["assessment"]["provenance"]["experimentally_validated"]
        assert "nodes" not in out and len(json.dumps(out))<30000 and out["result_file"]=="runs/pecvd/coarse.h5"
        error,seen=session.tool("efem_inspect_result",{"file":out["result_file"],
                                                         "include":["summary","wafer","deposition","wafer_profile"]})
        assert not error,seen
        dep=seen["deposition"]
        assert dep["available"] and dep["wafer_deposition"]["full"]["mean_A_min"]>0
        assert dep["ledger"]["Si"]["fractions"]["wafer"]==pytest.approx(out["stats"]["Si_utilization"],rel=1.e-5)
        assert {"wafer","side","window"}<=set(dep["patches"]) and dep["experimentally_validated"] is False
        assert "theta_H_ads" in seen["wafer_series"]["other"] and "theta_H_ads" in seen["wafer_profile"]
        text=json.dumps(seen,ensure_ascii=False)
        assert str(tmp_path) not in text and "sigma" not in text and len(text)<60000
        error,refused=session.tool("efem_optimize",{"template":"icp_sih4_ar","parameters":COARSE,
                                                     "bounds":{"film_density":[2000,2400]},"budget":3})
        assert error and "allow_non_design" in refused["message"]
        error,refused=session.tool("efem_optimize",{"template":"icp_sih4_ar","parameters":COARSE,
                                                     "bounds":{"film_density":[2000,2400]},"budget":3,"allow_non_design":True})
        assert error and "strict-design-only" in refused["message"]
    finally:
        assert session.close()==0


# ------------------------------------------------------------------ GUI (Playwright)
@pytest.mark.slow
def test_gui_icp_sih4_ar(silane,client,tmp_path,monkeypatch):
    sync_api=pytest.importorskip("playwright.sync_api")
    import uvicorn
    if not (ROOT/"gui"/"dist"/"index.html").is_file():pytest.skip("gui/dist is not built")
    key,file,ref=silane
    monkeypatch.setenv("EFEM_HOME",str(tmp_path))
    token=secrets.token_urlsafe(32)
    # Reuse the completed SiH4/Ar job: the workbench opens the newest result at startup.
    shutil.copytree(client.app.state.jobs.directory(key),tmp_path/"jobs"/key)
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
    try:
        with sync_api.sync_playwright() as pw:
            try:browser=pw.chromium.launch(channel="msedge" if sys.platform=="win32" else None,headless=True)
            except Exception as ex:pytest.skip(f"No Playwright browser: {ex}")
            page=browser.new_page(viewport={"width":1440,"height":900},accept_downloads=True)
            page.on("pageerror",lambda exc:errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{port}/#token={token}")
            page.wait_for_selector(".green,.toast.error",timeout=60000)
            expect=sync_api.expect
            expect(page.locator(".green")).to_have_text("収束")
            assert page.locator(".green").count()==1 and page.locator(".rightPanel .green").count()==1
            # PECVD deposition and Si ledger, values straight from the metadata.
            panel=page.locator(".pecvdPanel")
            expect(panel).to_be_visible()
            wd=ref.metadata["wafer_deposition"];si=ref.metadata["ledger"]["Si"]
            for text in ("PECVD 成膜・Si 元素収支","合成データ（設計適用外）","熱化学データ","不完全","電子衝突の相手種",
                         f"{len(ref.metadata['active_collision_partners'])} / 9 種","平均堆積速度（全面）","Si 利用率",
                         f"{si['fractions']['wafer']*100:.2f}","全面 CV","端部除外 平均","端部除外 CV","Si 供給上限",
                         "Å/min","Si の行き先","ウェハ","チャンバー壁・窓","排気"):
                expect(panel).to_contain_text(text)
            expect(panel.locator(".siBar span")).to_have_count(4)
            assert panel.locator(".green").count()==0
            assert f"{wd['full']['mean_A_min']:.4g}"[:4] in panel.inner_text().replace(",","")
            # Volume colour map: densities and gas state only.
            select=page.get_by_label("表示する物理量")
            expect(select.locator("option[value=SiH3_minus]")).to_have_count(1,timeout=30000)
            values=set(select.locator("option").evaluate_all("o=>o.map(x=>x.value)"))
            assert set(DENSITIES)|{"Kn_gap","rho","Te","Tg","potential","alpha","velocity_r","velocity_z","pressure_delta"}<=values
            assert not (set(INTERNAL)|set(BOUNDARY))&values,values
            assert not set(ref.surface)&values-{"alpha_s"},set(ref.surface)&values    # no surface_quadrature fields
            labels=select.locator("option").evaluate_all("o=>o.map(x=>x.textContent)")
            assert "SiH₃⁻ 負イオン密度" in labels and "クヌーセン数 Kn（ギャップ基準）" in labels
            select.select_option("SiH3_minus")
            expect(page.locator(".legend")).to_contain_text("m⁻³")
            expect(page.locator(".logButton")).to_have_class(re.compile(r"\bactive\b"))
            expect(page.locator(".fieldLoading")).to_have_count(0,timeout=15000)
            select.select_option("Kn_gap")
            expect(page.locator(".logButton")).not_to_have_class(re.compile(r"\bactive\b"))
            # Wafer uniformity selector and radial profiles include the non-flux series.
            flux=page.get_by_label("評価する粒子種")
            assert set(WAFER_SERIES)<=set(flux.locator("option").evaluate_all("o=>o.map(x=>x.value)"))
            page.get_by_role("button",name="ウェハ分布",exact=True).click()
            radial=page.get_by_label("径方向の分布")
            assert set(WAFER_SERIES)<=set(radial.locator("option").evaluate_all("o=>o.map(x=>x.value)"))
            radial.select_option("deposition_rate")
            expect(page.locator(".chartUnit")).to_have_text("堆積速度 [Å/min]")
            radial.select_option("theta_H_ads")
            expect(page.locator(".chartUnit")).to_contain_text("吸着 H 被覆率")
            # EEDF: stored averages only (local evaluation needs the collision manifest).
            page.get_by_role("button",name="EEDF",exact=True).click()
            choice=page.get_by_label("EEDF の評価範囲")
            options=choice.locator("option").evaluate_all("o=>o.map(x=>x.value)")
            assert {"eedf","eedf_density","both"}<=set(options) and "point" not in options
            choice.select_option("both")
            expect(page.locator(".chartKey")).to_contain_text("電子数加重")
            # Physics: Ar / SiH4 mixture (never rewritten to N2 or O2) and the film density.
            page.get_by_role("button",name="物理条件").click()
            mix=page.locator(".split").filter(has_text="混合比")
            expect(mix).to_contain_text("SiH₄ 90%")
            slider=page.get_by_label("混合比")
            slider.focus()
            for _ in range(5):slider.press("ArrowRight")
            expect(mix).to_contain_text("Ar 15%")
            expect(mix).to_contain_text("SiH₄ 85%")
            assert "N₂" not in mix.inner_text() and "O₂" not in mix.inner_text()
            density=page.get_by_label("膜密度 (Si 基準)",exact=True)
            expect(density).to_have_value("2329")
            density.fill("2400");density.press("Tab")
            expect(page.get_by_label("O 原子の壁面再結合確率 γ_O")).to_have_count(0)
            page.get_by_role("button",name="熱・壁面反応").click()
            expect(page.get_by_label("壁温度",exact=True)).to_have_count(1)
            expect(page.get_by_label("N 再結合確率",exact=True)).to_have_count(0)
            with page.expect_download() as saved:
                page.get_by_label("保存",exact=True).click()
            project=json.loads(Path(saved.value.path()).read_text(encoding="utf8"))
            assert project["parameters"]["gas"]=={"Ar":.15,"SiH4":.85}
            assert project["parameters"]["film_density"]==2400
            assert project["parameters"]["hydrogenated_density"] is None
            assert project["parameters"]["silyl_sticking"]==.09
            checked=local.post("/v1/validate",json=project)
            assert checked.status_code==200,checked.text
            # The PECVD template is offered in the new-model dialog.
            page.get_by_label("新規モデル").click()
            expect(page.locator(".dialogItem").filter(has_text="icp_sih4_ar")).to_contain_text("SiH₄/Ar ICP · PECVD 成膜")
            page.keyboard.press("Escape")
            assert page.locator(".green").count()==1
            browser.close()
    finally:
        server.should_exit=True;thread.join(15);sock.close()
        local.close()
    assert not errors,errors
