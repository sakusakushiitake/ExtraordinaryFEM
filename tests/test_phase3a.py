"""Phase 3A: binary result streaming, report serving and the stdio MCP server."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from urllib.parse import unquote

from fastapi.testclient import TestClient
import numpy as np
import pytest

from extraordinaryfem.api import create_app, MESH_HEADER, report_file
from extraordinaryfem.jobs import TERMINAL
from extraordinaryfem.project import Project
from extraordinaryfem.result import Result, units

ROOT=Path(__file__).resolve().parents[1]
TOKEN="phase3a-token-0123456789abcdef"
TINY=float(np.finfo(np.float32).tiny)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    service=create_app(tmp_path_factory.mktemp("api3a"),TOKEN,workers=1,memory_mb=4096,timeout=300)
    with TestClient(service,headers={"Authorization":f"Bearer {TOKEN}"}) as c:
        yield c


def run(client,endpoint,payload):
    response=client.post("/v1/"+endpoint,json=payload)
    assert response.status_code==202,response.text
    key=response.json()["id"]
    limit=time.monotonic()+240
    while time.monotonic()<limit:
        info=client.get(f"/v1/jobs/{key}").json()
        if info["state"] in TERMINAL:
            assert info["state"]=="completed",info
            return key
        time.sleep(.1)
    raise TimeoutError(key)


@pytest.fixture(scope="module")
def swp(client):
    model=Project.from_template("swp_300mm").set_parameters(size=.008).model.model_dump(mode="json")
    key=run(client,"jobs",{"model":model})
    return key,Result.load(client.app.state.jobs.directory(key)/"result.h5")


def parse_mesh(data):
    magic,version,n,m,b,cols,reserved=MESH_HEADER.unpack_from(data,0)
    assert (magic,version,reserved)==(b"EFEMMSH1",1,0)
    at=MESH_HEADER.size
    def take(dtype,count):
        nonlocal at
        out=np.frombuffer(data,dtype=dtype,count=count,offset=at);at+=out.nbytes;return out
    points=take("<f4",2*n).reshape(n,2)
    triangles=take("<i4",3*m).reshape(m,3)
    material=take("<i4",m)
    boundary=take("<i4",b*cols).reshape(b,cols)
    assert at==len(data)
    return points,triangles,material,boundary


def test_mesh_binary_matches_result(client,swp):
    key,ref=swp
    response=client.get(f"/v1/results/{key}/mesh.bin")
    assert response.status_code==200
    assert response.headers["content-type"]=="application/octet-stream"
    assert response.headers["x-efem-mesh-format"].startswith("EFEMMSH1")
    assert response.headers["x-efem-mesh-hash"]==ref.mesh.digest
    assert int(response.headers["x-efem-nodes"])==len(ref.mesh.points)
    points,triangles,material,boundary=parse_mesh(response.content)
    np.testing.assert_allclose(points,ref.mesh.points,rtol=1e-6,atol=TINY)
    np.testing.assert_array_equal(triangles,ref.mesh.triangles)
    np.testing.assert_array_equal(material,ref.mesh.material)
    np.testing.assert_array_equal(boundary,ref.mesh.boundary)


@pytest.mark.parametrize("location",["nodes","cells"])
def test_field_binary_matches_result(client,swp,location):
    key,ref=swp
    block=getattr(ref,location)
    names=["ne","Te","potential"] if location=="nodes" else ["q_mw","E_rms"]
    for name in [n for n in names if n in block]+[next(iter(block))]:
        response=client.get(f"/v1/results/{key}/field/{location}/{name}.bin")
        assert response.status_code==200,name
        h=response.headers
        values=np.frombuffer(response.content,dtype="<f4")
        expected=block[name]
        assert h["x-efem-dtype"]=="float32" and int(h["x-efem-count"])==len(expected)==len(values)
        assert len(values)==(len(ref.mesh.points) if location=="nodes" else len(ref.mesh.triangles))
        np.testing.assert_allclose(values,expected,rtol=1e-6,atol=TINY)
        assert float(h["x-efem-min"])==pytest.approx(expected.min(),rel=1e-12)
        assert float(h["x-efem-max"])==pytest.approx(expected.max(),rel=1e-12)
        assert unquote(h["x-efem-unit"])==units(name)


def test_field_binary_rejects_invalid_requests(client,swp):
    key,ref=swp
    base=f"/v1/results/{key}/field"
    assert client.get(f"{base}/edges/ne.bin").status_code==400
    assert client.get(f"{base}/nodes/ne%3Bdel.bin").status_code==400
    assert client.get(f"{base}/nodes/n.e.bin").status_code==400
    assert client.get(f"{base}/nodes/no_such_field.bin").status_code==404
    assert client.get(f"{base}/nodes/..%2F..%2Fstatus.bin").status_code in (400,404)
    assert client.get(f"{base}/../../status.json").status_code==404
    only_nodes=next(k for k in ref.nodes if k not in ref.cells)
    assert client.get(f"{base}/cells/{only_nodes}.bin").status_code==404
    assert client.get(f"{base}/nodes/ne.bin",params={"case":3}).status_code==404
    assert client.get(f"/v1/results/{'0'*32}/mesh.bin").status_code==404
    assert client.get(f"/v1/results/not-a-job/mesh.bin").status_code==404
    assert client.get(f"/v1/results/{key}/mesh.bin",headers={"Authorization":"Bearer wrong"}).status_code==401
    assert client.get(f"/v1/results/{key}/field/nodes/ne.bin",headers={"Origin":"https://example.org"}).status_code==403


def test_binary_payload_is_much_smaller_than_json(client,swp):
    key,ref=swp
    legacy=client.get(f"/v1/results/{key}")
    assert legacy.status_code==200
    data=legacy.json()
    assert len(data["mesh"]["points"])==len(ref.mesh.points) and data["nodes"] and data["cells"]
    summary=client.get(f"/v1/results/{key}",params={"summary":True})
    mesh=client.get(f"/v1/results/{key}/mesh.bin")
    field=client.get(f"/v1/results/{key}/field/nodes/ne.bin")
    first_view=len(summary.content)+len(mesh.content)+len(field.content)
    print(f"\nfull JSON {len(legacy.content)} B | summary {len(summary.content)} B + mesh.bin {len(mesh.content)} B"
          f" + ne.bin {len(field.content)} B = {first_view} B ({len(legacy.content)/first_view:.1f}x smaller)")
    assert first_view*5<len(legacy.content)
    assert len(field.content)==4*len(ref.mesh.points)


def test_summary_and_series_endpoints(client,swp):
    key,ref=swp
    summary=client.get(f"/v1/results/{key}",params={"summary":True}).json()
    assert summary["assessment"]["numerical_converged"]==ref.assessment["numerical_converged"]
    assert "execution_profile" in summary["metadata"]
    assert set(summary["fields"]["nodes"])==set(ref.nodes) and "nodes" not in summary
    legacy=client.get(f"/v1/results/{key}",params={"fields":"ne"}).json()
    meta=client.get(f"/v1/results/{key}/series").json()
    assert meta["project"]==legacy["project"]
    assert meta["series"]==legacy["series"]
    some=sorted(meta["series"])[:2]
    part=client.get(f"/v1/results/{key}/series",params={"names":",".join(some)}).json()
    assert sorted(part["series"])==some
    assert client.get(f"/v1/results/{key}/series",params={"names":"a/b"}).status_code==400


def test_study_cases_stream(client):
    model=Project.from_template("parallel_plate").model.model_dump(mode="json")
    key=run(client,"sweeps",{"model":model,"axes":{"voltage":[50,100]}})
    assert client.get(f"/v1/results/{key}/mesh.bin").status_code==404
    one=client.get(f"/v1/results/{key}/field/nodes/potential.bin",params={"case":1})
    assert one.status_code==200
    ref=Result.load(client.app.state.jobs.directory(key)/"case-1.h5")
    np.testing.assert_allclose(np.frombuffer(one.content,"<f4"),ref.nodes["potential"],rtol=1e-6,atol=1e-5)
    assert parse_mesh(client.get(f"/v1/results/{key}/mesh.bin",params={"case":0}).content)[0].shape==ref.mesh.points.shape


def test_technical_report_read_only(client):
    file=report_file()
    if file is None:pytest.skip("docs report not present")
    response=client.get("/v1/report")
    assert response.status_code==200
    assert response.headers["content-type"].startswith("text/html")
    assert response.content==file.read_bytes()
    csp=response.headers["content-security-policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp
    for script in re.findall(rb"<script(?:\s[^>]*)?>(.*?)</script>",response.content,flags=re.S):
        assert "'sha256-"+base64.b64encode(hashlib.sha256(script).digest()).decode()+"'" in csp
    assert response.headers["x-content-type-options"]=="nosniff"
    assert client.get("/v1/report",headers={"Authorization":"Bearer wrong"}).status_code==401
    assert client.post("/v1/report").status_code==405
    # Browser link: navigations cannot send the bearer token.
    public=client.get("/report",headers={"Authorization":""})
    assert public.status_code==200 and public.content==response.content
    assert "default-src 'none'" in public.headers["content-security-policy"]
    assert client.get("/report",headers={"Host":"evil.example"}).status_code==400


# --------------------------------------------------------------------- MCP
class Session:
    def __init__(self,root,extra=()):
        env=os.environ|{"PYTHONPATH":str(ROOT),"PYTHONUTF8":"1","EFEM_HOME":str(root/"runs")}
        self.process=subprocess.Popen([sys.executable,"-m","extraordinaryfem.cli","mcp","--root",str(root),"--timeout","240",
                                       "--max-nodes","20000","--max-budget","12",*extra],
                                      cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        self.next=0
        self.notifications=[]
    def send(self,message):
        self.process.stdin.write((json.dumps(message)+"\n").encode());self.process.stdin.flush()
    def receive(self):
        while True:
            line=self.process.stdout.readline()
            assert line,self.process.stderr.read().decode("utf8","replace")[-2000:]
            message=json.loads(line)     # every stdout line must be a JSON-RPC frame
            assert message["jsonrpc"]=="2.0"
            if "id" in message:return message
            self.notifications.append(message)
    def request(self,method,params=None):
        self.next+=1
        self.send({"jsonrpc":"2.0","id":self.next,"method":method,**({"params":params} if params is not None else {})})
        reply=self.receive()
        assert reply["id"]==self.next
        return reply
    def tool(self,name,arguments,**meta):
        reply=self.request("tools/call",{"name":name,"arguments":arguments,**({"_meta":meta} if meta else {})})
        assert "result" in reply,reply
        result=reply["result"]
        assert result["content"][0]["type"]=="text"
        return result["isError"],json.loads(result["content"][0]["text"])
    def close(self):
        self.process.stdin.close()
        code=self.process.wait(60)
        self.process.stdout.close();self.process.stderr.close()
        return code


@pytest.fixture(scope="module")
def mcp(tmp_path_factory):
    root=tmp_path_factory.mktemp("mcp")
    session=Session(root)
    session.root=root
    reply=session.request("initialize",{"protocolVersion":"2025-03-26","capabilities":{},
                                        "clientInfo":{"name":"pytest","version":"1"}})
    assert reply["result"]["protocolVersion"]=="2025-03-26"
    assert reply["result"]["serverInfo"]["name"]=="extraordinaryfem"
    assert set(reply["result"]["capabilities"])>={"tools","resources"}
    session.send({"jsonrpc":"2.0","method":"notifications/initialized"})
    yield session
    assert session.close()==0


def test_mcp_local_physics(mcp):
    fail,inventory=mcp.tool("efem_validate_model",dict(template="swp_he_h2",estimate=False,include_species=True))
    assert not fail,inventory
    assert inventory["valid"] and {s["id"] for s in inventory["inventory"]["species"]} >= {
        "H_minus","H2_plus","H3_plus","HeH_plus","H_plus"}
    assert "H2_LXCat.txt" in inventory["inventory"]["external"]
    fail,mixture=mcp.tool("efem_mixture",dict(template="swp_50ohm",study=dict(
        mode="swarm",gas={"Ar":.7,"N2":.3},field_td=1000.,bins=1600)))
    assert not fail,mixture
    assert mixture["report"]["solution"]["temperature"]>0.
    fail,source=mcp.tool("efem_solve",dict(template="swp_50ohm",parameters=dict(tm_basis="radial",
        inner_power_fraction=1.,coherent=True,max_iterations=700,compute_device="cpu")))
    assert not fail,source
    for name,study in (("efem_nonlinear_layer",dict(cells=24,time_reference=False,field_scale=.01)),
                       ("efem_axis_harmonics",dict(field_scale=.01)),
                       ("efem_arn_screen",dict(arn2_assoc_m6_s=1.e-43))):
        args=dict(job_id=source["job_id"],study=study)
        fail,reply=mcp.tool(name,args)
        assert not fail,reply
        assert not reply["report"]["recommendation_eligible"]
        assert "profile" not in reply["report"].get("solutions",{}).get("balance",{})
        fail,_=mcp.tool(name,args|dict(max_nodes=100))
        assert fail
    args=dict(job_id=source["job_id"],study=dict(frequency=1.e5,duty=.5,power_on=500.,steps_per_cycle=4))
    failed,data=mcp.tool("efem_pulse",args)
    assert not failed,data
    assert not data["recommendation_eligible"] and data["pulse"]["steps"]==4
    args["study"]["cycles"]=100
    failed,_=mcp.tool("efem_pulse",args)
    assert failed


def test_mcp_paired_wave_study(mcp):
    args=dict(template="swp_50ohm",parameters=dict(size=.008,max_iterations=600),
              study=dict(closures=["local","isothermal"],references=["incident"],
                         levels=0,check_seed=False,coupled=False))
    failed,data=mcp.tool("efem_wave_sensitivity",args)
    assert not failed,data
    assert data["recommendation_eligible"] is False
    assert data["rows"][0]["effect"]["absorbed"]["band"]=="unresolved"
    failed,_=mcp.tool("efem_wave_sensitivity",args|dict(max_nodes=100))
    assert failed


def test_mcp_lists_tools_and_resources(mcp):
    tools={t["name"]:t for t in mcp.request("tools/list")["result"]["tools"]}
    assert set(tools)=={"efem_capabilities","efem_validate_model","efem_estimate_cost","efem_solve",
                        "efem_sweep","efem_optimize","efem_inspect_result","efem_wave_sensitivity",
                        "efem_nonlinear_layer","efem_arn_screen","efem_axis_harmonics","efem_vibration_tail",
                        "efem_pulse","efem_mixture","efem_physics_db_list","efem_physics_provenance",
                        "efem_export_citations"}
    for tool in tools.values():
        schema=tool["inputSchema"]
        assert schema["type"]=="object" and schema["additionalProperties"] is False and tool["description"]
    assert tools["efem_optimize"]["inputSchema"]["required"]==["bounds"]
    resources={r["uri"] for r in mcp.request("resources/list")["result"]["resources"]}
    assert resources=={"efem://capabilities","efem://templates"}
    content=mcp.request("resources/read",{"uri":"efem://templates"})["result"]["contents"][0]
    rows=json.loads(content["text"])["templates"]
    assert content["mimeType"]=="application/json" and {r["name"] for r in rows}>={"swp_300mm","parallel_plate"}
    assert mcp.request("resources/read",{"uri":"efem://nope"})["error"]["code"]==-32002
    assert mcp.request("ping")["result"]=={}


def test_mcp_protocol_errors(mcp):
    assert mcp.request("no/such_method")["error"]["code"]==-32601
    assert mcp.request("tools/call",{"name":"efem_nope","arguments":{}})["error"]["code"]==-32602
    bad=mcp.request("tools/call",{"name":"efem_solve","arguments":{"template":"swp_300mm","bogus":1}})
    assert bad["error"]["code"]==-32602 and "bogus" in bad["error"]["message"]
    bad=mcp.request("tools/call",{"name":"efem_solve","arguments":{"max_nodes":10**9}})
    assert bad["error"]["code"]==-32602
    mcp.process.stdin.write(b"{not json\n");mcp.process.stdin.flush()
    reply=mcp.receive()
    assert reply["id"] is None and reply["error"]["code"]==-32700


def test_mcp_capabilities_validate_and_estimate(mcp):
    error,caps=mcp.tool("efem_capabilities",{})
    assert not error and "swp_300mm" in caps["templates"] and "schema" not in caps
    assert caps["warning_categories"]["low_pressure"] and "edge_exclusion" in caps["variable_classes"]["evaluation"]
    assert caps["limits"]["max_nodes"]==20000 and caps["experimental_validation"]=="not established"
    error,check=mcp.tool("efem_validate_model",{"template":"swp_300mm","parameters":{"pressure":2}})
    assert not error and check["valid"] and {w["code"] for w in check["warnings"]}=={"low_pressure"}
    assert check["preflight"]["nodes"]>100 and check["preflight"]["time_category"]
    error,check=mcp.tool("efem_validate_model",{"template":"swp_300mm","parameters":{"gas":{"Ar":.9,"N2":.3}}})
    assert not error and check["valid"] is False and check["errors"]
    error,cost=mcp.tool("efem_estimate_cost",{"template":"swp_300mm","parameters":{"size":.004}})
    assert not error and cost["nodes"]>1000 and cost["within_max_nodes"] and cost["estimate"]["ram_mb_estimate"]>0


def test_mcp_solve_and_inspect(mcp):
    error,out=mcp.tool("efem_solve",{"template":"swp_300mm","parameters":{"size":.008},"output":"mcp/swp.h5"},progressToken="solve-1")
    assert not error,out
    assert out["convergence"]["converged"] and out["assessment"]["numerical_converged"] is True
    assert "conservation_passed" in out["assessment"] and out["execution_profile"]["factor_precision"] in (32,64)
    assert out["power_balance"]["absorbed"]>0 and out["wafer"]["ion_flux"]["cv"]>=0
    assert out["mesh"]["quality"]["nodes"]>100 and "nodes" not in out and "cells" not in out
    assert len(json.dumps(out))<20000
    assert out["result_file"]=="runs/mcp/swp.h5" and (mcp.root/"runs"/"mcp"/"swp.h5").is_file()
    progress=[n["params"] for n in mcp.notifications if n["method"]=="notifications/progress" and n["params"]["progressToken"]=="solve-1"]
    assert progress and all(b["progress"]>a["progress"] for a,b in zip(progress,progress[1:]))
    error,again=mcp.tool("efem_solve",{"template":"swp_300mm","parameters":{"size":.008},"output":"mcp/swp.h5"})
    assert error and "exists" in again["message"]
    error,escape=mcp.tool("efem_solve",{"template":"parallel_plate","output":"a/../../escape.h5"})
    assert error and "runs" in escape["message"]
    error,big=mcp.tool("efem_solve",{"template":"swp_300mm","max_nodes":500})
    assert error and "max_nodes" in big["message"]
    error,seen=mcp.tool("efem_inspect_result",{"file":"runs/mcp/swp.h5","include":["assessment","wafer","power","fields"],
        "points":[[.05,.05],[5.,5.]],"fields":["ne","q_mw"],"line":{"start":[0,.05],"end":[.15,.05],"count":7}})
    assert not error,seen
    assert seen["assessment"]["numerical_converged"] and "ion_flux" in seen["wafer"]["edge_excluded"]
    assert seen["points"][0]["inside"] and seen["points"][0]["ne"]>0
    assert not seen["points"][1]["inside"] and seen["points"][1]["ne"] is None
    assert len(seen["line"]["distance_m"])==7 and len(seen["line"]["ne"])==7
    error,by_job=mcp.tool("efem_inspect_result",{"job_id":out["job_id"]})
    assert not error and by_job["summary"]["assessment"]==out["assessment"]
    for path in ["../outside.h5",str(Path(os.environ.get("SystemRoot","C:/Windows"))/"win.ini"),"runs/mcp/missing.h5"]:
        error,denied=mcp.tool("efem_inspect_result",{"file":path})
        assert error,path


def test_mcp_optimize_enforces_design_policy(mcp):
    for variable,bounds in [("edge_exclusion",[.001,.005]),("size",[.004,.008]),("tolerance",[1e-6,1e-4])]:
        error,out=mcp.tool("efem_optimize",{"template":"parallel_plate","bounds":{variable:bounds},"budget":3})
        assert error,variable
        assert variable in out["message"] and "allow_non_design" in out["message"]
    error,out=mcp.tool("efem_optimize",{"template":"parallel_plate","bounds":{"voltage":[50,150]},
        "objective":"stats.electric_energy","direction":"max","budget":3,
        "constraints":[{"metric":"stats.electric_energy","operator":"<=","value":1e-7}]})
    assert not error,out
    assert out["variable_classes"]=={"voltage":"operating"} and out["allow_non_design"] is False
    assert out["assessment"]["scope"]=="study" and out["best"]["parameters"]["voltage"]==pytest.approx(100)
    assert out["pareto"] and out["solves"]==3


def test_mcp_sweep(mcp):
    error,out=mcp.tool("efem_sweep",{"template":"parallel_plate","axes":{"voltage":[50,100]}})
    assert not error,out
    assert out["assessment"]["cases"]==2 and out["eligible_count"]==2
    assert "operating_points" in out and out["multiple_solutions"] is False
    assert [c["parameters"]["voltage"] for c in out["cases"]]==[50,100]
    error,out=mcp.tool("efem_sweep",{"template":"parallel_plate","axes":{"voltage":[10,20,30,40,50,60,70,80],"pressure":[1,2,3,4,5]}})
    assert error and "limit" in out["message"]


def test_mcp_content_length_framing(tmp_path):
    session=Session(tmp_path)
    body=json.dumps({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{}}}).encode()
    session.process.stdin.write(b"Content-Length: %d\r\n\r\n"%len(body)+body)
    session.process.stdin.write(b'[{"jsonrpc":"2.0","method":"notifications/initialized"},{"jsonrpc":"2.0","id":2,"method":"ping"}]\n')
    session.process.stdin.flush()
    header=session.process.stdout.readline()
    assert header.lower().startswith(b"content-length:")
    assert session.process.stdout.readline()==b"\r\n"
    reply=json.loads(session.process.stdout.read(int(header.split(b":")[1])))
    assert reply["id"]==1 and reply["result"]["protocolVersion"]=="2024-11-05"
    assert json.loads(session.process.stdout.readline())=={"jsonrpc":"2.0","id":2,"result":{}}
    assert session.close()==0


# ------------------------------------------------- Phase 3A hardening (H1-H3)
import io
import shutil
import threading

import h5py

from extraordinaryfem import mcp_server
from extraordinaryfem.api import field_binary, mesh_binary
from extraordinaryfem.mcp_server import FrameError, Server, ToolError
from extraordinaryfem.result import WARNING_GROUPS, assessment, update_metadata
from extraordinaryfem.studies import Sweep, execute, finalize_cases, manifest


def job_dir(session,key):
    return session.root/"runs"/"mcp-jobs"/key


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """A small converged electrostatic result exported to HDF5."""
    folder=tmp_path_factory.mktemp("plate")
    r=Project.from_template("parallel_plate").set_parameters(size=.015).solve()
    return r,r.export(folder/"plate.h5")


# H1 ---------------------------------------------------------------------------
def test_recommendation_eligible_is_strict_and_orthogonal():
    converged=dict(converged=True,mesh_converged=True)
    full=dict(branch_checked=True,multiple_solutions=False,experimentally_validated=True)
    a=assessment(converged,[],{},full)
    assert a["design_eligible"] and a["recommendation_eligible"]
    caution=next(iter(WARNING_GROUPS["model_applicability"]))
    variants=[(converged,[],full|{"experimentally_validated":False}),
              (converged,[],full|{"multiple_solutions":True}),
              (converged,[],{k:v for k,v in full.items() if k!="branch_checked"}),
              (converged,[],full|{"branch_checked":"yes"}),
              (dict(converged=True),[],full),
              (converged,[caution],full)]
    for conv,warnings,meta in variants:
        b=assessment(conv,warnings,{},meta)
        assert b["recommendation_eligible"] is False,(conv,warnings,meta)
        assert b["design_eligible"] is True          # unchanged: orthogonal criterion
    failed=assessment(dict(converged=False,mesh_converged=True),[],{},full)
    assert not failed["design_eligible"] and not failed["recommendation_eligible"]


def test_update_metadata_rewrites_summary_atomically(plate,tmp_path):
    r,file=plate
    target=tmp_path/"case-0.h5"
    shutil.copyfile(file,target)
    before=Result.load(target)
    assert before.assessment["branch_checked"] is False and "recommendation_eligible" in before.assessment
    update_metadata(target,{"branch_checked":True,"multiple_solutions":True},{"solution":2,"finalized":True})
    after=Result.load(target)
    assert after.metadata["branch_checked"] is True and after.metadata["multiple_solutions"] is True
    assert after.metadata["study"]=={"solution":2,"finalized":True}
    assert after.assessment["branch_checked"] and after.assessment["multiple_solutions"]
    assert not after.assessment["recommendation_eligible"]
    assert after.solution_id()==before.solution_id()      # arrays untouched
    with h5py.File(target) as h:
        stored=json.loads(h.attrs["summary"])
    assert stored["assessment"]==after.assessment
    assert after.summary()["assessment"]["multiple_solutions"] is True
    after.export(tmp_path/"again.h5")
    assert Result.load(tmp_path/"again.h5").assessment["multiple_solutions"] is True
    assert sorted(p.name for p in tmp_path.iterdir())==["again.h5","again.xdmf","case-0.h5"]


def test_execute_finalizes_stored_cases(tmp_path):
    from extraordinaryfem.worker import finalize_case
    study=Sweep(model=Project.from_template("parallel_plate").set_parameters(size=.015).model,axes={"voltage":[50,100]})
    report=execute(study,store=lambda i,r:r.export(tmp_path/f"case-{i}.h5"),
                   finalize=lambda i,meta,info:finalize_case(tmp_path,i,meta,info))
    assert report["finalized"] and report["assessment"]["recommendation_eligible"] is False
    assert report["assessment"]["recommendation_eligible_count"]==0
    for case in report["cases"]:
        stored=Result.load(tmp_path/f"case-{case['index']}.h5")
        assert stored.metadata["study"]["finalized"] is True
        assert stored.metadata["study"]["solution_id"]==case["solution_id"]==stored.solution_id()
        assert stored.assessment==case["assessment"]
    rows=manifest(report)["cases"]
    assert [r["file"] for r in rows]==["case-0.h5","case-1.h5"] and all(r["branch_checked"] is False for r in rows)
    # Finalized flags win over the state at storage time.
    seen=[]
    fake=dict(cases=[dict(index=0,solution=1,solution_id="x",assessment=dict(branch_checked=True,multiple_solutions=True)),
                     dict(index=1,error="failed")])
    finalize_cases(fake,lambda i,meta,info:seen.append((i,meta,info)))
    assert seen[0]==(0,dict(branch_checked=True,multiple_solutions=True),
                     dict(branch_checked=True,multiple_solutions=True,finalized=True,solution=1,solution_id="x"))
    assert seen[1][1]==dict(branch_checked=False,multiple_solutions=False)
    finalize_case(tmp_path,7,{"branch_checked":True},{})      # never stored: ignored


def test_mcp_sweep_branch_status_persisted(mcp):
    model=Project.from_template("swp_300mm").set_parameters(size=.008).model.model_dump(mode="json")
    error,out=mcp.tool("efem_sweep",{"model":model,"axes":{"microwave_power":[500]},"max_nodes":5000,
                                     "paths":[{"ne_initial":1e17},{"ne_initial":1.3e17}]})
    assert not error,out
    assert out["branch_checked"] is True and out["assessment"]["branch_checked"] is True
    assert out["recommendation_eligible"] is False and out["assessment"]["recommendation_eligible"] is False
    assert out["max_nodes"]==5000 and out["solves"]==2
    folder=job_dir(mcp,out["job_id"])
    request=json.loads((folder/"request.json").read_text(encoding="utf8"))
    assert request["study"]["model"]["mesh"]["max_nodes"]==5000
    listed=json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    assert listed["finalized"] and len(listed["cases"])==2
    for case,row in zip(out["cases"],listed["cases"]):
        assert case["branch_checked"] is True and case["assessment"]["branch_checked"] is True
        assert case["multiple_solutions"]==out["multiple_solutions"]==row["multiple_solutions"]
        assert case["recommendation_eligible"] is False and "solution" in case
        stored=Result.load(folder/f"case-{case['index']}.h5")
        assert stored.metadata["branch_checked"] is True
        assert stored.metadata["multiple_solutions"]==case["multiple_solutions"]
        assert stored.metadata["study"]["finalized"] and stored.metadata["study"]["solution_id"]==row["solution_id"]
        assert stored.assessment["branch_checked"] is True
        assert stored.assessment["multiple_solutions"]==case["multiple_solutions"]
        error,seen=mcp.tool("efem_inspect_result",{"job_id":out["job_id"],"case":case["index"],"include":["assessment"]})
        assert not error and seen["assessment"]==stored.assessment


def test_mcp_optimize_reports_branch_status(mcp):
    error,out=mcp.tool("efem_optimize",{"template":"parallel_plate","parameters":{"size":.015},
        "bounds":{"voltage":[50,150]},"objective":"stats.electric_energy","direction":"max","budget":3})
    assert not error,out
    entries=[out["best"],*out["pareto"],*out["designs"]]
    assert out["best"] and out["pareto"] and len(out["designs"])==out["design_count"]==3
    for d in entries:
        assert d["branch_checked"] is False and d["multiple_solutions"] is False
        assert "branch_unchecked" in d["diagnostics"] and d["recommendation_eligible"] is False
    assert out["branch_checked"] is False and out["recommendation_eligible"] is False
    assert "branch_unchecked" in out["diagnostics"] and "not branch checked" in out["note"]
    case=out["best"]["case"]
    assert case["branch_checked"] is False and case["recommendation_eligible"] is False
    stored=Result.load(job_dir(mcp,out["job_id"])/f"case-{case['index']}.h5")
    assert stored.metadata["study"]["finalized"] and stored.metadata["study"]["design"]==out["best"]["design"]
    assert stored.assessment["recommendation_eligible"] is False


# H2 ---------------------------------------------------------------------------
def test_mcp_max_nodes_reaches_workers(mcp):
    error,out=mcp.tool("efem_solve",{"template":"parallel_plate","parameters":{"size":.015},"max_nodes":5000})
    assert not error,out
    request=json.loads((job_dir(mcp,out["job_id"])/"request.json").read_text(encoding="utf8"))
    assert request["model"]["mesh"]["max_nodes"]==out["max_nodes"]==5000
    model=Project.from_template("parallel_plate").set_parameters(size=.015,max_nodes=3000).model.model_dump(mode="json")
    error,out=mcp.tool("efem_solve",{"model":model,"max_nodes":5000})
    assert not error and json.loads((job_dir(mcp,out["job_id"])/"request.json").read_text(encoding="utf8"))["model"]["mesh"]["max_nodes"]==3000
    error,out=mcp.tool("efem_solve",{"template":"parallel_plate","parameters":{"size":.015}})
    assert not error and out["max_nodes"]==20000
    error,out=mcp.tool("efem_sweep",{"template":"parallel_plate","parameters":{"size":.015},"axes":{"voltage":[50]},"max_nodes":4000})
    assert not error,out
    request=json.loads((job_dir(mcp,out["job_id"])/"request.json").read_text(encoding="utf8"))
    assert request["study"]["model"]["mesh"]["max_nodes"]==4000
    error,out=mcp.tool("efem_sweep",{"template":"parallel_plate","axes":{"max_nodes":[50000]},"max_nodes":4000})
    assert error and "max_nodes" in out["message"]
    error,cost=mcp.tool("efem_estimate_cost",{"template":"swp_300mm","parameters":{"size":1e-4}})
    assert not error and cost["within_max_nodes"] is False and cost["nodes"] is None and "max_nodes" in cost["message"]


def test_mcp_preflight_seed_via_and_corners(mcp):
    before=set((mcp.root/"runs"/"mcp-jobs").iterdir())
    base={"template":"swp_300mm","parameters":{"size":.008},"axes":{"microwave_power":[500]},"max_nodes":3000}
    for paths in ([{"seed_mesh":.004}],[{"via":[{"size":.004}]}]):
        error,out=mcp.tool("efem_sweep",base|{"paths":paths})
        assert error and "max_nodes=3000" in out["message"],paths
    # Every single-axis extreme and the center fit 900 nodes; the joint corner does not.
    error,out=mcp.tool("efem_optimize",{"template":"parallel_plate","parameters":{"gap":.04},"max_nodes":900,
                                        "bounds":{"gap":[.03,.08],"radius":[.2,.4]},"budget":3})
    assert error and "max_nodes=900" in out["message"]
    assert set((mcp.root/"runs"/"mcp-jobs").iterdir())==before       # rejected before any job


def test_mcp_sweep_solve_budget():
    server=Server(".",max_cases=32,max_solves=10)
    study=Sweep(model=Project.from_template("swp_300mm").model,axes={"pressure":[10,20]},continuation=True,
                paths=[{"seed_mesh":.01},{"via":[{"pressure":15},{"pressure":12}]}])
    assert server.sweep_solves(study)==2*2+2+2*3
    plain=Sweep(model=Project.from_template("parallel_plate").model,axes={"voltage":[1,2,3]})
    assert server.sweep_solves(plain)==3


def test_mcp_tool_annotations(tmp_path):
    tools={t["name"]:t["annotations"] for t in Server(tmp_path).tools()}
    for name in ("efem_solve","efem_sweep","efem_optimize"):
        assert tools[name]["idempotentHint"] is False and tools[name]["readOnlyHint"] is False
    assert tools["efem_solve"]["destructiveHint"] is True
    assert tools["efem_sweep"]["destructiveHint"] is False and tools["efem_optimize"]["destructiveHint"] is False
    for name in ("efem_capabilities","efem_validate_model","efem_estimate_cost","efem_inspect_result"):
        assert tools[name]["readOnlyHint"] is True


def test_mcp_strict_design_only(tmp_path):
    state={"jobs":set(),"cancelled":False}
    strict=Server(tmp_path,strict_design_only=True)
    with pytest.raises(ToolError,match="strict-design-only"):
        strict.tool_optimize({"template":"parallel_plate","bounds":{"size":[.004,.008]},"allow_non_design":True},state,None)
    assert strict.capabilities()["strict_design_only"] is True
    session=Session(tmp_path,["--strict-design-only"])
    try:
        session.request("initialize",{"protocolVersion":"2025-03-26","capabilities":{}})
        error,out=session.tool("efem_optimize",{"template":"parallel_plate","bounds":{"size":[.004,.008]},
                                                "allow_non_design":True,"budget":3})
        assert error and "strict-design-only" in out["message"]
        error,caps=session.tool("efem_capabilities",{})
        assert not error and caps["strict_design_only"] is True
    finally:
        assert session.close()==0
    assert not (tmp_path/"runs"/"mcp-jobs").exists() or not any((tmp_path/"runs"/"mcp-jobs").iterdir())


def frames(data):
    return list(Server.read_messages(io.BufferedReader(io.BytesIO(data))))


def test_mcp_frame_limits_in_process():
    big=mcp_server.MAX_FRAME
    out=frames(b"x"*(big+10)+b"\n"+b'{"a":1}\n')
    assert isinstance(out[0][0],FrameError) and out[1]==(b'{"a":1}',"lines")
    out=frames(b"Content-Length: %d\r\n\r\n"%(big+1)+b"y"*(big+1)+b'{"b":2}\n')
    assert isinstance(out[0][0],FrameError) and out[0][1]=="content-length" and out[1]==(b'{"b":2}',"lines")
    out=frames(b"Content-Length: 7\r\n"+b"X-Pad: z\r\n"*40+b"\r\n{\"c\":3}"+b'{"d":4}\n')
    assert len(out)==1 and isinstance(out[0][0],FrameError)          # header block too long: session ends
    out=frames(b"Content-Length: -5\r\n\r\n{}\n")
    assert len(out)==1 and isinstance(out[0][0],FrameError)
    out=frames(b"Content-Length: 7\r\n\r\n"+b'{"e":5}')
    assert out==[(b'{"e":5}',"content-length")]


def test_mcp_rejects_oversized_frames(tmp_path):
    session=Session(tmp_path)
    try:
        session.process.stdin.write(b'{"pad":"'+b"x"*(mcp_server.MAX_FRAME+16)+b'"}\n');session.process.stdin.flush()
        reply=session.receive()
        assert reply["id"] is None and reply["error"]["code"]==-32600 and "exceeds" in reply["error"]["message"]
        assert session.request("ping")["result"]=={}
        body=b"z"*(mcp_server.MAX_FRAME+1)
        session.process.stdin.write(b"Content-Length: %d\r\n\r\n"%len(body)+body);session.process.stdin.flush()
        header=session.process.stdout.readline()
        assert header.lower().startswith(b"content-length:") and session.process.stdout.readline()==b"\r\n"
        reply=json.loads(session.process.stdout.read(int(header.split(b":")[1])))
        assert reply["error"]["code"]==-32600
        assert session.request("ping")["result"]=={}
    finally:
        assert session.close()==0


def test_mcp_jobs_initialized_once(tmp_path,monkeypatch):
    import extraordinaryfem.jobs as jobs
    made=[]
    class Slow:
        def __init__(self,*args):
            time.sleep(.05);made.append(self)
        def close(self):pass
    monkeypatch.setattr(jobs,"Jobs",Slow)
    server=Server(tmp_path)
    got=[]
    threads=[threading.Thread(target=lambda:got.append(server.jobs)) for _ in range(8)]
    for t in threads:t.start()
    for t in threads:t.join()
    assert len(made)==1 and all(g is made[0] for g in got)


def test_mcp_cancel_during_submit(tmp_path):
    server=Server(tmp_path)
    state={"jobs":set(),"cancelled":False}
    class Fake:
        cancelled=[]
        def submit(self,spec,timeout,memory):
            server.inflight[1]=state
            server.cancel(1)                 # arrives before the job is registered
            return "a"*32
        def cancel(self,key):self.cancelled.append(key)
        def status(self,key):return {"state":"running"}
    server._jobs=Fake()
    with pytest.raises(ToolError,match="Cancelled"):
        server.run_job({"kind":"solve"},{},state,None)
    assert Fake.cancelled==["a"*32] and not state["jobs"]


def test_mcp_publish_is_atomic_and_exclusive(tmp_path):
    server=Server(tmp_path)
    source=tmp_path/"source.h5";source.write_bytes(b"new")
    target=server.reserve_output({"output":"out/a.h5"})
    with pytest.raises(ToolError,match="another request"):server.reserve_output({"output":"out/a.h5"})
    server.publish(source,target,False)
    assert target.read_bytes()==b"new"
    source.write_bytes(b"newer")
    with pytest.raises(ToolError,match="exists"):server.publish(source,target,False)
    assert target.read_bytes()==b"new"
    server.publish(source,target,True)
    assert target.read_bytes()==b"newer" and sorted(p.name for p in target.parent.iterdir())==["a.h5"]
    for bad in ("../x.h5","out/a.txt","out"):
        with pytest.raises(ToolError):server.reserve_output({"output":bad})


def test_mcp_inspect_rejects_links_and_skips_arrays(plate,tmp_path,monkeypatch):
    r,file=plate
    server=Server(tmp_path)
    state={"jobs":set(),"cancelled":False}
    good=tmp_path/"good.h5";shutil.copyfile(file,good)
    def refuse(*args,**kwargs):raise AssertionError("full result load")
    monkeypatch.setattr(Result,"load",classmethod(refuse))
    out=server.tool_inspect_result({"file":"good.h5","include":["summary","assessment","wafer","power","fields","stats"]},state,None)
    assert out["assessment"]==r.assessment and out["summary"]["name"]==r.model.name and out["fields"]["nodes"]
    monkeypatch.undo()
    out=server.tool_inspect_result({"file":"good.h5","points":[[.05,.05]],"fields":["potential"]},state,None)
    assert out["points"][0]["inside"]
    (tmp_path/"other.h5").write_bytes(b"")
    for kind,make in [("external",lambda h:h["series"].__setitem__("evil",h5py.ExternalLink("other.h5","/x"))),
                      ("soft",lambda h:h["series"].__setitem__("loop",h5py.SoftLink("/series"))),
                      ("external",lambda h:h["series"].create_dataset("raw",shape=(4,),dtype="f8",external=[("other.h5",0,32)]))]:
        bad=tmp_path/f"bad_{kind}.h5"
        shutil.copyfile(file,bad)
        with h5py.File(bad,"r+") as h:make(h)
        with pytest.raises(ToolError,match=kind):
            server.tool_inspect_result({"file":bad.name},state,None)
    junk=tmp_path/"junk.h5";junk.write_bytes(b"not hdf5")
    with pytest.raises(ToolError):server.tool_inspect_result({"file":"junk.h5"},state,None)


# H3 ---------------------------------------------------------------------------
def mesh_arrays():
    points=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    return dict(points=points,triangles=np.array([[0,1,2],[1,3,2]]),material=np.array([0,1]),
                boundary=np.array([[0,1,2],[1,3,3]]))


def test_mesh_binary_rejects_invalid_meshes():
    data=mesh_binary(**mesh_arrays())
    assert parse_mesh(data)[1].tolist()==[[0,1,2],[1,3,2]]
    for change in [dict(points=np.array([[0.,0.],[np.nan,0.],[0.,1.],[1.,1.]])),
                   dict(points=np.array([[0.,0.],[np.inf,0.],[0.,1.],[1.,1.]])),
                   dict(points=np.array([[0.,0.],[1e39,0.],[0.,1.],[1.,1.]])),
                   dict(triangles=np.array([[0,1,2],[1,4,2]])),dict(triangles=np.array([[0,1,2],[1,-1,2]])),
                   dict(triangles=np.array([[0,1,2],[1,3.5,2]])),dict(material=np.array([0,-1])),
                   dict(material=np.array([0])),dict(boundary=np.array([[0,9,1]])),dict(boundary=np.array([[0,1]])),
                   dict(points=np.zeros(5))]:
        with pytest.raises(ValueError):mesh_binary(**(mesh_arrays()|change))


def test_field_binary_rejects_non_finite_and_overflow():
    assert np.frombuffer(field_binary([1.,2.],2),"<f4").tolist()==[1.,2.]
    for values in ([1.,np.nan],[np.inf,1.],[1e39,0.],[-1e300,0.]):
        with pytest.raises(ValueError):field_binary(values,2)
    with pytest.raises(ValueError,match="mesh needs"):field_binary([1.,2.,3.],2)


def test_binary_streams_reject_corrupt_files(client):
    model=Project.from_template("parallel_plate").set_parameters(size=.015).model.model_dump(mode="json")
    key=run(client,"jobs",{"model":model})
    file=client.app.state.jobs.directory(key)/"result.h5"
    assert client.get(f"/v1/results/{key}/field/nodes/potential.bin").status_code==200
    with h5py.File(file,"r+") as h:
        data=h["nodes/potential"][:];data[0]=np.nan;h["nodes/potential"][...]=data
        tri=h["mesh/triangles"][:];tri[0,0]=len(h["mesh/points"]);h["mesh/triangles"][...]=tri
        h["cells"].create_dataset("short",data=np.ones(3))
    assert client.get(f"/v1/results/{key}/field/nodes/potential.bin").status_code==422
    assert client.get(f"/v1/results/{key}/field/cells/short.bin").status_code==422
    assert client.get(f"/v1/results/{key}/mesh.bin").status_code==422


GUI=ROOT/"gui"
HARNESS="""
import {meshFromBinary,range,normalize,MESH_LIMITS} from "TYPES"
const out:Record<string,unknown>={}
function header(n:number,m:number,b:number,extra:Record<number,number>={}){
 const buf=new ArrayBuffer(32+8*n+16*m+12*b),v=new DataView(buf)
 "EFEMMSH1".split("").forEach((c,i)=>v.setUint8(i,c.charCodeAt(0)))
 v.setUint32(8,1,true);v.setUint32(12,n,true);v.setUint32(16,m,true);v.setUint32(20,b,true);v.setUint32(24,3,true)
 for(const [k,x] of Object.entries(extra))v.setUint32(Number(k),x,true)
 return buf
}
function good(){
 const buf=header(3,1,1),f=new Float32Array(buf,32,6),t=new Int32Array(buf,56,3),m=new Int32Array(buf,68,1),b=new Int32Array(buf,72,3)
 f.set([0,0,1,0,0,1]);t.set([0,1,2]);m.set([0]);b.set([0,1,2])
 return {buf,f,t,b}
}
function fails(name:string,make:()=>ArrayBuffer){
 try{meshFromBinary(make(),{},"");out[name]="accepted"}catch(e){out[name]="rejected"}
}
const ok=meshFromBinary(good().buf,{},"h")
out.valid=[ok.nodes,ok.elements,Array.from(ok.tri),ok.bounds.xmax]
fails("short",()=>new ArrayBuffer(31))
fails("empty",()=>new ArrayBuffer(0))
fails("magic",()=>{const g=good();new DataView(g.buf).setUint8(0,88);return g.buf})
fails("version",()=>{const g=good();new DataView(g.buf).setUint32(8,2,true);return g.buf})
fails("reserved",()=>{const g=good();new DataView(g.buf).setUint32(28,1,true);return g.buf})
fails("bcols",()=>{const g=good();new DataView(g.buf).setUint32(24,2,true);return g.buf})
fails("length",()=>good().buf.slice(0,good().buf.byteLength-4))
fails("huge",()=>header(0,0,0,{12:0xffffffff,16:0xffffffff,20:0xffffffff}))
fails("limit",()=>header(0,0,0,{12:MESH_LIMITS.nodes+1}))
fails("negative",()=>{const g=good();g.t[1]=-1;return g.buf})
fails("range",()=>{const g=good();g.t[2]=3;return g.buf})
fails("boundary",()=>{const g=good();g.b[1]=7;return g.buf})
fails("nan",()=>{const g=good();g.f[3]=NaN;return g.buf})
fails("inf",()=>{const g=good();g.f[0]=Infinity;return g.buf})
const mesh=meshFromBinary(good().buf,{},"")
const res:any={fields:{nodes:{x:"1"},cells:{}},nodes:{x:new Float32Array([1e17,1e17,1e17])},cells:{},mesh,series:{}}
const c=range(res,"x",false),cl=range(res,"x",true)
out.constant=[c.constant,c.max>c.min,Math.fround(c.max)>Math.fround(c.min),c.scale(1e17),cl.scale(1e17),cl.log]
res.nodes.x=new Float32Array([0,0,0])
const z=range(res,"x",false)
out.zero=[z.constant,Math.fround(z.max)>Math.fround(z.min),z.scale(0)]
res.nodes.x=new Float32Array([1,2,3])
const lin=range(res,"x",false)
out.linear=[lin.constant,lin.scale(1),lin.scale(3),lin.scale(2)]
out.normalize=[normalize(5,1e17,1e17,false),normalize(5,2,2,true),normalize(5,1,3,false,true),normalize(2,1,3,false)]
console.log(JSON.stringify(out))
"""


def test_gui_mesh_and_range_logic(tmp_path):
    """meshFromBinary, range and normalize from gui/src/types.ts, bundled by
    the esbuild that ships with Vite and run in Node (no browser needed)."""
    default=Path(r"C:\Program Files\nodejs\node.exe")
    node=shutil.which("node") or (str(default) if default.exists() else None)
    if node is None or not (GUI/"node_modules"/"esbuild").is_dir():pytest.skip("node or esbuild is not available")
    entry=tmp_path/"harness.ts"
    entry.write_text(HARNESS.replace("TYPES",(GUI/"src"/"types.ts").as_posix()),encoding="utf8")
    bundle=tmp_path/"harness.mjs"
    banner=("globalThis.location={hash:'',pathname:'/'};globalThis.sessionStorage={getItem(){return null},setItem(){}};"
            "globalThis.history={replaceState(){}};globalThis.document={title:''};")
    build=("require('esbuild').buildSync({entryPoints:[process.argv[1]],bundle:true,platform:'node',format:'esm',"
           "logLevel:'error',banner:{js:process.argv[3]},outfile:process.argv[2]})")
    subprocess.run([node,"-e",build,str(entry),str(bundle),banner],check=True,cwd=GUI,timeout=120)
    result=subprocess.run([node,str(bundle)],capture_output=True,text=True,timeout=60)
    assert result.returncode==0,result.stderr
    out=json.loads(result.stdout)
    assert out["valid"]==[3,1,[0,1,2],1]
    for name in ("short","empty","magic","version","reserved","bcols","length","huge","limit","negative","range","boundary","nan","inf"):
        assert out[name]=="rejected",name
    assert out["constant"]==[True,True,True,.5,.5,False]
    assert out["zero"]==[True,True,.5]
    assert out["linear"]==[False,0,1,.5]
    assert out["normalize"]==[.5,.5,.5,.5]
