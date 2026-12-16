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
    def __init__(self,root):
        env=os.environ|{"PYTHONPATH":str(ROOT),"PYTHONUTF8":"1","EFEM_HOME":str(root/"runs")}
        self.process=subprocess.Popen([sys.executable,"-m","extraordinaryfem.cli","mcp","--root",str(root),"--timeout","240",
                                       "--max-nodes","20000","--max-budget","12"],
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


def test_mcp_lists_tools_and_resources(mcp):
    tools={t["name"]:t for t in mcp.request("tools/list")["result"]["tools"]}
    assert set(tools)=={"efem_capabilities","efem_validate_model","efem_estimate_cost","efem_solve",
                        "efem_sweep","efem_optimize","efem_inspect_result"}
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
