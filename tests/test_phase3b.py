"""Phase 3B-1: general-species (Ar/O2 ICP) support in the API, MCP server and GUI.

A coarse icp_ar_o2 case (mesh size 12 mm, ~1.7k nodes, a few seconds) is solved
once through the REST job queue; every check below reuses it.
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

from extraordinaryfem.api import create_app, with_field_metadata
from extraordinaryfem.field_metadata import (BOUNDARY_NODE_FIELDS, field_metadata, is_wafer_name, species_label,
                                             wafer_series_names)
from extraordinaryfem.jobs import TERMINAL
from extraordinaryfem.mcp_diagnostics import plasma_diagnostics
from extraordinaryfem.mcp_schemas import estimate
from extraordinaryfem.mcp_server import Server, ToolError
from extraordinaryfem.project import Project
from extraordinaryfem.result import Result

ROOT=Path(__file__).resolve().parents[1]
TOKEN="phase3b-token-0123456789abcdef"
COARSE={"size":.012}
META_KEYS={"label","quantity","species","phase","location","domain","unit","nonnegative","preferred_scale","is_boundary","locations"}


def o2_model(**kw):
    return Project.from_template("icp_ar_o2").set_parameters(**(COARSE|kw)).model.model_dump(mode="json")


def run(client,payload):
    response=client.post("/v1/jobs",json=payload)
    assert response.status_code==202,response.text
    key=response.json()["id"]
    limit=time.monotonic()+300
    while time.monotonic()<limit:
        info=client.get(f"/v1/jobs/{key}").json()
        if info["state"] in TERMINAL:
            assert info["state"]=="completed",info
            return key
        time.sleep(.1)
    raise TimeoutError(key)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    service=create_app(tmp_path_factory.mktemp("api3b"),TOKEN,workers=1,memory_mb=4096,timeout=300)
    with TestClient(service,headers={"Authorization":f"Bearer {TOKEN}"}) as c:
        yield c


@pytest.fixture(scope="module")
def oxygen(client):
    key=run(client,{"model":o2_model()})
    file=client.app.state.jobs.directory(key)/"result.h5"
    return key,file,Result.load(file).verify()


# ------------------------------------------------------------------ API
@pytest.mark.slow
def test_summary_field_metadata_icp_ar_o2(client,oxygen):
    key,file,ref=oxygen
    assert ref.convergence["converged"] and "O2" in ref.model.parameters.gas
    summary=client.get(f"/v1/results/{key}?summary=true").json()
    meta=summary["field_metadata"]
    assert list(meta)==sorted(meta)                       # deterministic order
    # Every node, cell and wafer quantity is described, with the full key set.
    names=set(summary["fields"]["nodes"])|set(summary["fields"]["cells"])|set(summary["wafer"])
    assert names<=set(meta)
    for name,entry in meta.items():
        assert set(entry)==(META_KEYS|{"discretization"} if entry["location"]=="wafer" else META_KEYS),name
        assert entry["preferred_scale"] in ("log","linear") and entry["domain"] in ("plasma_gas","all","wafer")
    o=meta["O_minus"]
    assert {k:o[k] for k in META_KEYS-{"locations"}}==dict(label="O⁻ 負イオン密度",quantity="number_density",species="O_minus",
        phase="gas",location="node",domain="plasma_gas",unit="m⁻³",nonnegative=True,preferred_scale="log",is_boundary=False)
    for name,text in (("O2_plus","O₂⁺"),("O_plus","O⁺"),("O2","O₂"),("O","O"),("O2_a","O₂(a¹Δg)"),("O_D","O(¹D)"),("Ar_meta","Ar*")):
        assert meta[name]["quantity"]=="number_density" and meta[name]["label"].startswith(text),name
        assert meta[name]["domain"]=="plasma_gas" and meta[name]["species"]==name
    assert meta["alpha"]["quantity"]=="electronegativity" and meta["alpha"]["location"]=="node"
    assert meta["alpha"]["is_boundary"] is False and meta["alpha"]["domain"]=="plasma_gas"
    for name in ("alpha_s","sheath_drop","window_drop","ground_drop"):
        assert meta[name]["location"]=="boundary_node" and meta[name]["is_boundary"] is True,name
    assert meta["ion_z2_density"]["unit"]=="m⁻³" and meta["O2_equivalent"]["quantity"]=="ratio"
    assert meta["q_mw"]["location"]=="cell" and meta["q_mw"]["locations"]==["node","cell"]
    assert meta["E_rms"]["domain"]=="all" and meta["E_rms"]["location"]=="cell"
    for name in ("ion_flux","Ar_plus_flux","O2_plus_flux","O_plus_flux","O_minus_flux","O_flux"):
        assert meta[name]["location"]=="wafer" and meta[name]["quantity"]=="particle_flux",name
        assert meta[name]["unit"]=="m⁻² s⁻¹"
    assert meta["O_minus_flux"]["label"]=="O⁻ 束" and meta["O_minus_flux"]["species"]=="O_minus"
    # The boundary-only fields really are zero away from the boundary.
    on_boundary=np.zeros(len(ref.mesh.points),bool)
    on_boundary[np.asarray(ref.mesh.boundary)[:,:2].ravel()]=True
    for name in BOUNDARY_NODE_FIELDS:
        assert not ref.nodes[name][~on_boundary].any() and ref.nodes[name][on_boundary].any()
    # Same metadata for the HDF5 summary path (case query) and the full result.
    again=client.get(f"/v1/results/{key}?summary=true").json()["field_metadata"]
    assert json.dumps(again,sort_keys=False)==json.dumps(meta,sort_keys=False)
    full=client.get(f"/v1/results/{key}",params={"fields":"O_minus"}).json()
    assert full["field_metadata"]==meta and list(full["nodes"])==["O_minus"]


@pytest.mark.slow
def test_field_streams_for_new_species(client,oxygen):
    key,file,ref=oxygen
    for name in ("O_minus","alpha","O2_plus","O_D"):
        response=client.get(f"/v1/results/{key}/field/nodes/{name}.bin")
        assert response.status_code==200,name
        assert response.headers["content-type"]=="application/octet-stream"
        data=np.frombuffer(response.content,dtype="<f4")
        assert len(data)==len(ref.mesh.points)==int(response.headers["x-efem-count"])
        np.testing.assert_allclose(data,ref.nodes[name].astype(np.float32),rtol=0,atol=0)
        assert unquote(response.headers["x-efem-unit"])==("1" if name=="alpha" else "m⁻³")
    # Security headers and authentication stay intact on the new data.
    response=client.get(f"/v1/results/{key}/field/nodes/O_minus.bin")
    assert response.headers["x-content-type-options"]=="nosniff" and response.headers["cache-control"]=="no-store"
    anonymous=client.get(f"/v1/results/{key}/field/nodes/O_minus.bin",headers={"Authorization":"Bearer wrong"})
    assert anonymous.status_code==401
    foreign=client.get(f"/v1/results/{key}?summary=true",headers={"Origin":"http://evil.example"})
    assert foreign.status_code==403
    series=client.get(f"/v1/results/{key}/series",params={"names":"r,O_minus_flux,eedf,eedf_density"}).json()["series"]
    assert set(series)=={"r","O_minus_flux","eedf","eedf_density"}


@pytest.mark.slow
def test_field_metadata_future_species_and_wafer_series(oxygen,tmp_path):
    summary={"fields":{"nodes":{"SiH4":"","SiH3_plus":"","H_minus":"","H2":"m⁻³","ne":"m⁻³","Te":"eV","alpha_s":"1",
                                "SiH3_plus_ur":"m/s","rate_custom":"m⁻³ s⁻¹","mystery":""},
                       "cells":{"B":"T","E_rms":"V/m"}},
             "wafer":{"ion_flux":{},"SiH3_flux":{}}}
    meta=field_metadata(summary,["deposition_rate"])
    assert meta["SiH4"]["label"]=="SiH₄ 密度" and meta["SiH4"]["unit"]=="m⁻³" and meta["SiH4"]["preferred_scale"]=="log"
    assert meta["SiH3_plus"]["label"]=="SiH₃⁺ イオン密度" and meta["H_minus"]["label"]=="H⁻ 負イオン密度"
    assert meta["SiH3_plus_ur"]["quantity"]=="velocity" and meta["SiH3_plus_ur"]["species"]=="SiH3_plus"
    assert meta["SiH3_plus_ur"]["domain"]=="plasma_gas" and meta["rate_custom"]["domain"]=="plasma_gas"
    assert meta["B"]["quantity"]=="magnetic_flux_density" and meta["B"]["species"] is None   # not boron
    assert meta["mystery"]=={**meta["mystery"],"label":"mystery","quantity":"scalar","species":None,"domain":"all"}
    assert meta["alpha_s"]["is_boundary"] and meta["Te"]["quantity"]=="electron_temperature"
    assert meta["SiH3_flux"]["label"]=="SiH₃ 束" and meta["SiH3_flux"]["location"]=="wafer"
    d=meta["deposition_rate"]
    assert d["location"]=="wafer" and d["quantity"]!="particle_flux" and d["label"]=="堆積速度"
    assert species_label("O2_plus")=="O₂⁺" and species_label("Te") is None and species_label("H_rms") is None
    assert with_field_metadata({"cases":[]})=={"cases":[]}               # studies are untouched
    # A stored non-flux wafer series is discovered from the file (shape only).
    key,file,ref=oxygen
    copy=tmp_path/"deposition.h5"
    shutil.copyfile(file,copy)
    with h5py.File(copy,"a") as h:
        r=h["series/r"][:]
        h["series"].create_dataset("deposition_rate",data=1.e-9*(1.+r))
        h["series"].create_dataset("history_rate",data=np.zeros(3))
    names=wafer_series_names(copy)
    assert "deposition_rate" in names and "O_minus_flux" in names and "history_rate" not in names
    assert "r" not in names and "area" not in names and wafer_series_names(tmp_path/"missing.h5")==[]


# ------------------------------------------------------------------ MCP (in process)
@pytest.mark.slow
def test_mcp_compact_diagnostics_and_general_wafer(oxygen,tmp_path):
    key,file,ref=oxygen
    root=tmp_path
    (root/"runs").mkdir()
    target=root/"runs"/"o2.h5"
    shutil.copyfile(file,target)
    with h5py.File(target,"a") as h:
        r=h["series/r"][:]
        h["series"].create_dataset("deposition_rate",data=2.e-9*(1.+10*r))
        h["series"].create_dataset("ring_deposition_rate",data=np.ones(2))
    server=Server(root,root/"runs")
    state={"cancelled":False,"jobs":set()}
    out=server.tool_inspect_result({"file":"runs/o2.h5","include":["summary","wafer","wafer_profile"]},state,None)
    s=out["summary"]
    for k in ("alpha_inventory","alpha_0","alpha_s","alpha_s_max","alpha_local_avg","front_position","witness_error",
              "moment_reconstruction_error","eedf_norm_error","c2_peak_bytes","ground_current_A","positive_current_A"):
        assert k in s["stats"] and s["stats"][k]==ref.stats[k],k
    d=s["diagnostics"]
    assert s["discharge_state"]==d["discharge_state"]=="sustained" and d["plasma_model"]=="GeneralPlasma"
    assert d["continuation_stages"]==len(ref.metadata["continuation_stages"])>=1
    assert d["temperature_ladder_used"] is (len({x["Tminus_K"] for x in ref.metadata["continuation_stages"]})>1)
    assert d["electronegativity"]["alpha_inventory"]==ref.stats["alpha_inventory"]
    assert set(d["c2_cache"])>={"witness_error","moment_reconstruction_error","eedf_norm_error","c2_peak_bytes"}
    assert set(d["currents"])>={"ground_current_A","dielectric_current_A","positive_current_A","wall_O2_recombined_s"}
    assert not s["assessment"]["provenance"]["experimentally_validated"]
    # Flux and general (non-flux) wafer series side by side.
    assert out["wafer_series"]["other"]==["deposition_rate"]
    assert {"ion_flux","O_minus_flux","O2_plus_flux"}<=set(out["wafer_series"]["flux"])
    g=out["wafer"]["general"]["deposition_rate"]
    assert g["full"]["mean"]>2.e-9 and g["full"]["cv"]>0 and g["edge_excluded"]["edge_exclusion_m"]==ref.model.parameters.edge_exclusion
    assert "deposition_rate" in out["wafer_profile"] and "ring_deposition_rate" not in out["wafer_profile"]
    assert len(out["wafer_profile"]["r_m"])==len(out["wafer_profile"]["deposition_rate"])
    # Link safety still applies to files that carry general series.
    for kind in ("soft","external"):
        bad=root/"runs"/f"{kind}.h5"
        shutil.copyfile(target,bad)
        with h5py.File(bad,"a") as h:
            h["series"]["linked_rate"]=h5py.SoftLink("/series/r") if kind=="soft" else h5py.ExternalLink("other.h5","/x")
        with pytest.raises(ToolError,match=kind):
            server.tool_inspect_result({"file":f"runs/{kind}.h5"},state,None)
    # Non-electronegative summaries carry no diagnostics block.
    assert plasma_diagnostics({"ne_avg":1.},{})=={}
    assert is_wafer_name("deposition_rate") and not is_wafer_name("ring_ion_flux") and not is_wafer_name("eedf")


def test_mcp_cost_estimate_general_plasma():
    gas={"gas":{"Ar":.1,"O2":.9}}
    for nodes,seconds,mib in ((4100,5.4,115),(15400,30.,246),(38700,100.,542)):
        e=estimate("icp",nodes,gas)
        assert e["time_s_estimate"]==pytest.approx(seconds,rel=.05)
        assert e["ram_mb_estimate"]==pytest.approx(mib,rel=.05)
        assert e["time_s_range"][0]<=seconds<=e["time_s_range"][1]
        assert "GeneralPlasma" in e["model"] and "±3x" in e["basis"]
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
def test_mcp_stdio_icp_ar_o2(tmp_path):
    session=Session(tmp_path)
    try:
        assert session.request("initialize",{"protocolVersion":"2025-06-18","capabilities":{},
                                             "clientInfo":{"name":"pytest","version":"1"}})["result"]
        tools={t["name"]:t for t in session.request("tools/list")["result"]["tools"]}
        assert "icp_ar_o2" in tools["efem_solve"]["inputSchema"]["properties"]["template"]["enum"]
        assert "branch" in tools["efem_optimize"]["description"]
        assert "deposition" in tools["efem_inspect_result"]["description"]
        rows=json.loads(session.request("resources/read",{"uri":"efem://templates"})["result"]["contents"][0]["text"])["templates"]
        row=next(r for r in rows if r["name"]=="icp_ar_o2")
        assert row["mode"]=="icp" and row["discharge"]
        error,caps=session.tool("efem_capabilities",{})
        assert not error and "icp_ar_o2" in caps["templates"] and caps["strict_design_only"] is True
        error,cost=session.tool("efem_estimate_cost",{"template":"icp_ar_o2","parameters":COARSE})
        assert not error and cost["mode"]=="icp" and cost["within_max_nodes"] and cost["nodes"]>500
        assert "GeneralPlasma" in cost["estimate"]["model"] and len(cost["estimate"]["calibration"])==3
        error,out=session.tool("efem_solve",{"template":"icp_ar_o2","parameters":COARSE,"output":"o2/coarse.h5"})
        assert not error,out
        assert out["convergence"]["converged"] and out["discharge_state"]=="sustained"
        for k in ("alpha_0","alpha_inventory","alpha_s","alpha_s_max","witness_error","c2_peak_bytes"):
            assert k in out["stats"],k
        assert out["diagnostics"]["continuation_stages"]>=1 and isinstance(out["diagnostics"]["temperature_ladder_used"],bool)
        assert {"oxygen_transport"}<={w["code"] for w in out["warnings"]}
        assert "oxygen_transport" in out["assessment"]["warnings"]["model_applicability"]
        assert "nodes" not in out and len(json.dumps(out))<30000
        error,seen=session.tool("efem_inspect_result",{"file":out["result_file"],"include":["summary","wafer","fields"],
                                                         "points":[[.05,.08]],"fields":["O_minus","alpha"]})
        assert not error,seen
        assert seen["summary"]["stats"]["alpha_inventory"]==out["stats"]["alpha_inventory"]
        assert seen["summary"]["diagnostics"]["discharge_state"]=="sustained"
        assert "O_minus_flux" in seen["wafer"]["edge_excluded"] and seen["wafer_series"]["other"]==[]
        assert "O_minus" in seen["fields"]["nodes"] and seen["points"][0]["O_minus"]>0 and seen["points"][0]["alpha"]>0
        error,refused=session.tool("efem_optimize",{"template":"icp_ar_o2","parameters":COARSE,"bounds":{"gamma_O":[.1,.3]},
                                                     "allow_non_design":True})
        assert error and "strict-design-only" in refused["message"]
    finally:
        assert session.close()==0


# ------------------------------------------------------------------ GUI (Playwright)
@pytest.mark.slow
def test_gui_icp_ar_o2(tmp_path,monkeypatch):
    sync_api=pytest.importorskip("playwright.sync_api")
    import uvicorn
    if not (ROOT/"gui"/"dist"/"index.html").is_file():pytest.skip("gui/dist is not built")
    monkeypatch.setenv("EFEM_HOME",str(tmp_path))
    token=secrets.token_urlsafe(32)
    app=create_app(tmp_path/"jobs",token,workers=1,memory_mb=4096,timeout=300)
    # A completed Ar/O2 job: the workbench opens the newest result at startup.
    local=TestClient(app,headers={"Authorization":"Bearer "+token})
    run(local,{"model":o2_model()})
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
            assert page.locator(".green").count()==1
            assert "tag" in page.locator(".green").get_attribute("class")
            assert page.locator(".rightPanel .green").count()==1        # owned by Diagnostics
            # Dynamic species fields; boundary-only alpha_s / sheath_drop are not colour maps.
            # The summary (and .green) is shown before the arrays: wait for the selector.
            select=page.get_by_label("表示する物理量")
            expect(select.locator("option[value=O_minus]")).to_have_count(1,timeout=30000)
            values=select.locator("option").evaluate_all("o=>o.map(x=>x.value)")
            labels=select.locator("option").evaluate_all("o=>o.map(x=>x.textContent)")
            assert {"O_minus","O2_plus","O_plus","O2","O","O2_a","O_D","Ar_meta","alpha","ion_z2_density","O2_equivalent"}<=set(values)
            assert not {"alpha_s","sheath_drop","window_drop","ground_drop"}&set(values)
            assert "O⁻ 負イオン密度" in labels and "電気陰性度 α = n₋/nₑ" in labels
            select.select_option("O_minus")
            expect(page.locator(".legend")).to_contain_text("m⁻³")
            expect(page.locator(".logButton")).to_have_class(re.compile(r"\bactive\b"))   # preferred log scale
            expect(page.locator(".fieldLoading")).to_have_count(0,timeout=15000)
            select.select_option("alpha")
            expect(page.locator(".logButton")).not_to_have_class(re.compile(r"\bactive\b"))
            # Electronegative, C2 and species diagnostics.
            panel=page.locator(".rightPanel")
            for text in ("電気陰性度・放電状態","放電維持","継続段数","α 中心","α 在庫比","α 局所平均","αₛ 壁面平均","αₛ 壁面最大",
                         "前線位置","C2 EEDF キャッシュ精度","検証点の誤差","モーメント再構成誤差","EEDF 規格化誤差",
                         "キャッシュ最大メモリ","電流・壁面収支","正イオン電流","粒子種の体積平均","O⁻ 負イオン密度","O₂⁺"):
                expect(panel).to_contain_text(text)
            flux=page.get_by_label("評価する粒子種")
            options=flux.locator("option").evaluate_all("o=>o.map(x=>x.value)")
            assert {"ion_flux","O_minus_flux","O2_plus_flux","O_plus_flux","O_flux"}<=set(options)
            flux.select_option("O_minus_flux")
            expect(panel).to_contain_text("O⁻フラックス")
            # Applicability codes are named but judged by the server assessment only.
            expect(page.locator(".assessBar")).to_contain_text("適用性")
            title=page.locator(".assessPill",has_text="適用性").get_attribute("title")
            assert "oxygen_transport" in title
            # EEDF: volume and electron-density averages, separately and overlaid.
            page.get_by_role("button",name="EEDF",exact=True).click()
            choice=page.get_by_label("EEDF の評価範囲")
            assert {"eedf","eedf_density","both"}<=set(choice.locator("option").evaluate_all("o=>o.map(x=>x.value)"))
            choice.select_option("both")
            expect(page.locator(".chartKey")).to_contain_text("体積平均")
            expect(page.locator(".chartKey")).to_contain_text("電子数加重")
            page.get_by_role("button",name="ウェハ分布",exact=True).click()
            radial=page.get_by_label("径方向の分布").locator("option").evaluate_all("o=>o.map(x=>x.value)")
            assert {"O_minus_flux","O2_plus_flux","ne_flux"}<=set(radial)
            # Gas mixture editing keeps O2 (the old code rewrote it into Ar/N2).
            page.get_by_role("button",name="物理条件").click()
            mix=page.locator(".split")
            expect(mix).to_contain_text("O₂ 90%")
            slider=page.get_by_label("混合比")
            slider.focus()
            for _ in range(5):slider.press("ArrowRight")
            expect(mix).to_contain_text("Ar 15%")
            expect(mix).to_contain_text("O₂ 85%")
            assert "N₂" not in mix.inner_text()
            expect(page.get_by_label("N 再結合確率",exact=True)).to_have_count(0)
            gamma=page.get_by_label("O 原子の壁面再結合確率 γ_O")
            expect(gamma).to_have_value("0.2")
            gamma.fill("0.25");gamma.press("Tab")
            tminus=page.get_by_label("負イオン温度",exact=True)
            expect(tminus).to_have_value("0")
            tminus.fill("400");tminus.press("Tab")
            with page.expect_download() as saved:
                page.get_by_label("保存",exact=True).click()
            project=json.loads(Path(saved.value.path()).read_text(encoding="utf8"))
            assert project["parameters"]["gas"]=={"Ar":.15,"O2":.85}
            assert project["parameters"]["gamma_O"]==.25 and project["parameters"]["negative_ion_temperature"]==400
            # Solve the edited Ar/O2 project from the GUI on a coarse mesh.
            page.get_by_label("負イオン温度",exact=True).fill("0");page.get_by_label("負イオン温度",exact=True).press("Tab")
            page.get_by_role("button",name="メッシュ",exact=True).first.click()
            size=page.get_by_label("基準要素寸法",exact=True)
            size.fill("12");size.press("Tab")
            page.get_by_role("button",name="解析実行").click()
            page.wait_for_selector(".tag.blue",timeout=20000)
            page.wait_for_selector(".green,.toast.error",timeout=120000)
            expect(page.locator(".green")).to_have_text("収束")
            expect(page.get_by_label("表示する物理量").locator("option[value=O_minus]")).to_have_count(1,timeout=30000)
            values=page.get_by_label("表示する物理量").locator("option").evaluate_all("o=>o.map(x=>x.value)")
            assert "O_minus" in values and "alpha_s" not in values
            with page.expect_download() as saved:
                page.get_by_label("保存",exact=True).click()
            assert json.loads(Path(saved.value.path()).read_text(encoding="utf8"))["parameters"]["gas"]=={"Ar":.15,"O2":.85}
            # Non-O2 templates show no oxygen controls and keep their N2 partner.
            page.get_by_label("新規モデル").click()
            page.locator(".dialogItem").filter(has_text="icp_300mm").click()
            page.wait_for_selector(".rightPanel .empty")
            page.get_by_role("button",name="物理条件").click()
            expect(page.locator(".split")).to_contain_text("N₂")
            expect(page.get_by_label("O 原子の壁面再結合確率 γ_O")).to_have_count(0)
            expect(page.get_by_role("button",name="酸素・負イオン")).to_have_count(0)
            # The Ar/O2 template is offered in the new-model dialog.
            page.get_by_label("新規モデル").click()
            expect(page.locator(".dialogItem").filter(has_text="icp_ar_o2")).to_contain_text("Ar/O₂ ICP")
            page.keyboard.press("Escape")
            browser.close()
    finally:
        server.should_exit=True;thread.join(15);sock.close()
        local.close()
    assert not errors,errors
