"""Run all API calls over FastAPI's in-process transport and isolated real jobs."""
import time

from fastapi.testclient import TestClient
import pytest

from extraordinaryfem.api import create_app
from extraordinaryfem.jobs import TERMINAL
from extraordinaryfem import Project

TOKEN="0123456789abcdefghijklmno"


@pytest.mark.slow
@pytest.mark.parametrize("phase,terminal",[(0,"off"),(180,"power")])
def test_worker_pulse_resume(tmp_path,monkeypatch,phase,terminal):
    import json
    from extraordinaryfem import Result, worker
    from validation.phase7_pulse import make_project
    parent=tmp_path/("a"*32)
    job=tmp_path/"child"
    parent.mkdir()
    job.mkdir()
    options=dict(frequency=1.e5,duty=.5,power_on=500.,power_off=0.,steps_per_cycle=4,
                 bias_power_on=50.,bias_phase_deg=phase)
    p=make_project("fast").set_parameters(size=.012,bias_mode="power",bias_power=25.)
    source=p.solve_pulsed(**options)
    assert source.model.parameters.bias_mode==terminal
    source.metadata["pulse"].pop("bias_mode")
    source.export(parent/"result.h5")
    (job/"request.json").write_text(json.dumps(dict(kind="pulse",source=parent.name,study=options)))
    worker.work(job)
    out=Result.load(job/"result.h5")
    assert out.metadata["pulse"]["mean_bias_setpoint_W"]==pytest.approx(25.)
    assert out.model.parameters.bias_mode==terminal

    source.metadata["pulse"].update(wave_response="maxwell",wave_harmonics=5)
    monkeypatch.setattr(Result,"load",lambda path:source)
    import extraordinaryfem.config as config
    class Inspected(Exception):
        pass
    def inspect(model,settings):
        assert settings["wave_response"]=="maxwell" and settings["wave_harmonics"]==5
        assert settings["microwave_power"]==500. and settings["bias_power"]==50.
        assert settings["bias_mode"]=="power"
        raise Inspected
    monkeypatch.setattr(config,"changed",inspect)
    with pytest.raises(Inspected):
        worker.work(job)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    service=create_app(tmp_path_factory.mktemp("api"),TOKEN,workers=1,memory_mb=1536,timeout=120)
    with TestClient(service,headers={"Authorization":f"Bearer {TOKEN}"}) as client:
        yield client

def submit(client,endpoint,payload):
    response=client.post("/v1/"+endpoint,json=payload)
    assert response.status_code==202,response.text
    key=response.json()["id"]
    assert len(key)==32
    return key

def wait(client,key,expected="completed"):
    limit=time.monotonic()+120
    while time.monotonic()<limit:
        response=client.get(f"/v1/jobs/{key}")
        assert response.status_code==200,response.text
        info=response.json()
        if info["state"] in TERMINAL:
            assert info["state"]==expected,info.get("error",info)
            return info
        time.sleep(.08)
    raise TimeoutError(key)

def test_access_control(app):
    for route in ["/v1/capabilities","/v1/jobs","/openapi.json"]:
        assert app.get(route,headers={"Authorization":"Bearer invalid"}).status_code==401
        assert app.get(route,headers={"Origin":"https://example.org"}).status_code==403
        assert app.get(route,headers={"Host":"example.org"}).status_code==400
    assert app.get("/v1/jobs/invalid").status_code==404
    assert app.get("/v1/jobs/"+"1"*32+"/request").status_code==404
    with pytest.raises(ValueError):create_app(".","")

def test_contract_and_validation(app):
    caps=app.get("/v1/capabilities").json()
    assert "swp_300mm" in caps["templates"]
    assert caps["limits"]["workers"]==1
    assert "parameters" in caps["schema"]["properties"]
    project=app.post("/v1/projects",json={}).json()
    assert app.post("/v1/validate",json=project).json()["valid"]
    mesh=app.post("/v1/mesh",json=project).json()
    assert len(mesh["triangles"])>100 and len(mesh["points"])>100
    assert mesh["quality"]["gas_volume"]>0
    assert app.post("/v1/projects",json={"template":"unknown"}).status_code==422
    assert app.post("/v1/validate",json=project|{"wrong":5}).status_code==422
    project["parameters"]["gas"]={"Ar":.9,"N2":.2}
    assert app.post("/v1/jobs",json={"model":project}).status_code==422
    assert app.post("/v1/jobs",json={"model":{},"resume":"../a"}).status_code==422
    assert app.post("/v1/geometry/dxf",content=b"Bad DXF").status_code==422
    assert app.get("/v1/chemistry?index=100000").status_code==404
    xs=app.get("/v1/chemistry?index=0").json()
    assert len(xs["energy"])==len(xs["sigma"])

@pytest.mark.slow
def test_job_and_line_probe(app):
    model=app.post("/v1/projects",json={"template":"parallel_plate"}).json()
    key=submit(app,"jobs",dict(model=model,memory_mb=4096,timeout=150))
    info=wait(app,key)
    assert 0<info["peak_rss_bytes"]<1536*2**20
    assert info["timeout"]==120 and info["memory_mb"]==1536
    assert app.get(f"/v1/jobs/{key}/request").json()["model"]==model
    url=f"/v1/results/{key}"
    result=app.get(url,params={"fields":"potential"}).json()
    assert list(result["nodes"])==["potential"] and result["cells"]=={}
    assert app.get(url,params={"summary":True}).json()["convergence"]["converged"]
    assert app.get(url,params={"case":5}).status_code==404
    line=dict(start=[.1,0],end=[.1,.26],fields=["potential","cells.Ez"],count=5)
    probe=app.post(url+"/line",json=line).json()
    assert probe["potential"][:3]==pytest.approx([100,50,0],abs=1.e-7)
    assert probe["cells.Ez"][0]==pytest.approx(100/.13)
    assert probe["cell"][-1]==-1 and probe["potential"][-1] is None
    assert app.post(url+"/line",json=line|{"fields":["nonsense"]}).status_code==422
    assert app.get(url+"/download").content[:4]==b"\x89HDF"
    assert b"UnstructuredGrid" in app.get(url+"/download?fmt=vtu").content
    assert app.get(url+"/download?fmt=abc").status_code==422
    assert key in {item["id"] for item in app.get("/v1/jobs").json()}

@pytest.mark.slow
def test_timeout_queue_and_cancel(app):
    job={"model":Project.from_template("pic_ar_80pa").model.model_dump(mode="json")}
    first=submit(app,"jobs",job|{"timeout":1})
    second=submit(app,"jobs",job)
    assert app.get(f"/v1/results/{second}").status_code==409
    assert app.post(f"/v1/jobs/{second}/cancel").is_success
    wait(app,first,"timeout")
    wait(app,second,"cancelled")
    third=submit(app,"jobs",job)
    time.sleep(.25)
    assert app.post(f"/v1/jobs/{third}/cancel").is_success
    wait(app,third,"cancelled")

@pytest.mark.slow
def test_sweep_and_optimization(app):
    model=app.post("/v1/projects",json={"template":"parallel_plate"}).json()
    key=submit(app,"sweeps",dict(model=model,axes={"voltage":["50 V",100]}))
    wait(app,key)
    url=f"/v1/results/{key}"
    summary=app.get(url).json()
    assert summary["eligible_count"]==2
    a,b=summary["cases"]
    assert b["stats"]["electric_energy"]==pytest.approx(4*a["stats"]["electric_energy"])
    assert app.get(url,params={"case":0}).json()["mode"]=="electrostatic"
    key=submit(app,"optimizations",dict(model=model,bounds={"voltage":[50,150]},
        objective="stats.electric_energy",direction="max",budget=3,
        constraints=[dict(metric="stats.electric_energy",operator="<=",value=1.e-7)]))
    wait(app,key)
    best=app.get(f"/v1/results/{key}").json()
    assert best["feasible_count"]==2 and best["best_index"]==0
    assert app.post("/v1/sweeps",json={"model":model,"axes":{"voltage":[1]*129}}).status_code==422


@pytest.mark.slow
def test_feed_and_spectrum(app):
    model=app.post("/v1/projects",json={"template":"swp_50ohm",
        "parameters":{"mode":"microwave","size":"7 mm","collision_frequency":4.e8}}).json()
    key=submit(app,"jobs",dict(model=model))
    wait(app,key)
    link=f"results/{key}/"
    scan=app.post("/v1/"+link+"feed-scan",json={"fractions":[.1,.5,.9],"phases":[0.,90.],"coherent":True})
    assert scan.status_code==200,scan.text
    assert len(scan.json()["values"]["absorbed"][1])==3
    assert scan.json()["power_form_error"]<1.e-10
    assert app.post("/v1/"+link+"feed-scan",json={"fractions":[-1.]}).status_code==422
    match=app.post("/v1/"+link+"match",json={"forward_limit":1.5})
    assert match.json()["values_per_W"]["feed_forward"]<=1.500001
    task=submit(app,link+"spectrum",dict(frequencies=["915 MHz","1.8 GHz"]))
    wait(app,task)
    data=app.get(f"/v1/results/{task}").json()
    assert data["source"]==key
    assert data["frequency_Hz"]==[915.e6,1.8e9]
    assert data["values"]["absorbed"][0]==pytest.approx(app.get(f"/v1/results/{key}?summary=true").json()["stats"]["absorbed"])
    assert data["max_power_error"]<1.e-8


@pytest.mark.slow
def test_edge_job(app):
    model=app.post("/v1/projects",json={"template":"swp_50ohm","parameters":{"size":"7 mm"}}).json()
    origin=submit(app,"jobs",dict(model=model))
    wait(app,origin)
    task=submit(app,f"results/{origin}/edge",dict(samples=200,ions=["Ar_plus"],phases=16,
            boundary="linear",radial_cells=18,axial_cells=24))
    wait(app,task)
    link=f"/v1/results/{task}"
    data=app.get(link).json()
    assert data["kind"]=="edge" and data["source"]==origin and data["id"]==task
    assert data["collection"]["Ar_plus"]["wafer"]>0.
    assert "preview" not in app.get(link+"?summary=1").json()
    assert app.get(link+"/iead?ion=Ar_plus").json()["hits"]>0
    assert app.get(link+"/download?fmt=csv").content.startswith(b"\xef\xbb\xbf")
    assert app.get(link+"/download").content.startswith(b"\x89HDF")
    assert app.get(link+"/download?fmt=vtk").status_code==404


@pytest.mark.slow
def test_launcher_request(app):
    model=app.post("/v1/projects",json={"template":"swp_50ohm","parameters":{"size":"7 mm"}}).json()
    key=submit(app,"jobs",dict(model=model))
    wait(app,key)
    link=f"results/{key}/launchers"
    assert app.post("/v1/"+link,json={"additional":[{"id":"../.."}]}).status_code==422
    task=submit(app,link,dict(screening="window",generations=1,population=4,coarse_mm=7,fine_mm=6,finalists=2))
    wait(app,task)
    out=app.get(f"/v1/results/{task}").json()
    assert out["kind"]=="launchers" and out["source"]==key
    assert out["candidates"][0]["parameters"]["feed_layout"]=="coaxial"
    model["parameters"]["inner_power_fraction"]=.51
    next_run=submit(app,"jobs",dict(model=model,initial=dict(id=key)))
    wait(app,next_run)
    meta=app.get(f"/v1/results/{next_run}?summary=true").json()["metadata"]
    origin=app.get(f"/v1/results/{key}?summary=true").json()["metadata"]
    assert meta["continued_from"]["solution_id"]==origin["solution_id"]
    assert meta["solution_id"]!=origin["solution_id"] and meta["continuation_steps"]==1
    assert meta["initial_job"]["id"]==key
    assert app.post("/v1/jobs",json=dict(model=model,initial=dict(id=key),resume=key)).status_code==422


@pytest.mark.slow
def test_swarm_and_frozen_job(app):
    key=submit(app,"swarms",dict(field_td=120.,per_batch=64,batches=4,frames=64))
    wait(app,key)
    data=app.get("/v1/results/"+key).json()
    assert data["kind"]=="swarm" and data["stats"]["energy_error"]<1.e-10
    assert data["ensemble"]==256 and len(data["series"]["pdf"])==4800
    assert app.post("/v1/swarms",json=dict(field_td=0.)).status_code==422
    p=Project.from_template("coax").set_parameters(wave_refinements=1)
    base=submit(app,"jobs",dict(model=p.model.model_dump()))
    wait(app,base)
    fine=submit(app,"results/"+base+"/wave",dict(additional_levels=1))
    wait(app,fine)
    v=app.get("/v1/results/"+fine).json()
    assert v["metadata"]["frozen_wave"]["job_id"]==base
    for overrides in (dict(additional_levels=1,wave_pressure_levels=2,wave_pressure=3.),
                      dict(additional_levels=1,wave_pressure_levels=1,wave_pressure=0.)):
        assert app.post("/v1/results/"+base+"/wave",json=overrides).status_code==422
    assert v["mesh"]["quality"]["nodes"]>app.get("/v1/results/"+base).json()["stats"]["wave_nodes"]
    assert v["stats"]["em_error"]<1.e-8


@pytest.mark.slow
def test_local_physics_workers(app):
    helium=Project.from_template("swp_he_n2")
    catalog=app.post("/v1/species",json=helium.model.model_dump())
    assert catalog.status_code==200 and catalog.json()==helium.species_catalog()
    project=Project.from_template("swp_50ohm").set_parameters(tm_basis="radial",inner_power_fraction=1.,
        coherent=True,max_iterations=700,compute_device="cpu")
    key=submit(app,"jobs",dict(model=project.model.model_dump()))
    wait(app,key)
    endpoint=f"results/{key}/"
    gas=submit(app,endpoint+"mixture",dict(gas={"Ar":.5,"O2":.5},field_td=2000.,bins=1600))
    wait(app,gas)
    mix=app.get("/v1/results/"+gas).json()
    assert mix["kind"]=="mixture" and mix["report"]["solution"]["temperature"]>0.
    assert app.post("/v1/"+endpoint+"nonlinear-layer",json={"cells":0}).status_code==422
    assert app.post("/v1/"+endpoint+"arn-screen",json={"arn2_assoc_m6_s":-1.}).status_code==422
    for action,settings in (("nonlinear-layer",dict(cells=24,time_reference=False,field_scale=.01)),
                            ("axis-harmonics",dict(field_scale=.01)),
                            ("arn-screen",dict(arn2_assoc_m6_s=1.e-43))):
        child=submit(app,endpoint+action,settings)
        wait(app,child)
        data=app.get("/v1/results/"+child).json()
        assert data["source"]==key and data["kind"]==action.replace("-","_")
        assert data["report"]["experimentally_validated"] is False
        if action=="nonlinear-layer":
            assert data["report"]["solutions"]["balance"]["converged"]
        elif action=="axis-harmonics":
            assert data["report"]["nonlinear"]["converged"]
        else:
            assert data["report"]["transport_verified"]
            assert data["report"]["wafer_ion_ratio"]["ArN2_plus"]>0
    child=submit(app,endpoint+"pulse",dict(frequency=1.e5,duty=.5,power_on=500.,steps_per_cycle=4))
    wait(app,child)
    record=app.get(f"/v1/results/{child}?summary=true").json()
    assert not record["metadata"]["pulse"]["periodic"]
    assert record["stats"]["pulse_steps"]==4
    assert not record["assessment"]["provenance"]["experimentally_validated"]


@pytest.mark.slow
def test_wave_sensitivity_worker(app):
    p=Project.from_template("swp_50ohm").set_parameters(size=.008,max_iterations=600)
    key=submit(app,"jobs",dict(model=p.model.model_dump()))
    wait(app,key)
    endpoint=f"results/{key}/wave-sensitivity"
    assert app.post("/v1/"+endpoint,json=dict(closures=["local"])).status_code==422
    child=submit(app,endpoint,dict(closures=["local","isothermal"],references=["incident"],
                                  levels=0,check_seed=False,coupled=False))
    wait(app,child)
    data=app.get("/v1/results/"+child).json()
    assert data["kind"]=="wave_sensitivity" and data["source"]==key
    rows=data["report"]["rows"]
    assert len(rows)==4 and rows[1]["mesh"]==rows[3]["mesh"]
    assert rows[3]["effect"]["absorbed"]["band"]=="unresolved"


def test_local_chemistry_registration(app, tmp_path, monkeypatch):
    from base64 import b64encode
    from hashlib import sha256
    monkeypatch.setenv("EFEM_HOME",str(tmp_path))
    catalog=app.get("/v1/chemistry").json()
    assert catalog["duplicate_groups"]==[[128,129]]
    raw=b"\xef\xbb\xbfELASTIC\r\nAr\r\n1.3E-5\r\n-----\r\n0 1E-20\r\n100 1E-19\r\n-----\r\n"
    body=dict(source="test sample",license_name="test",version="r1",content_base64=b64encode(raw).decode())
    response=app.post("/v1/chemistry",json=body)
    assert response.status_code==201,response.text
    result=response.json()
    key=result["key"]
    assert key==sha256(raw).hexdigest()
    assert app.get("/v1/chemistry",params=dict(key=key,index=0)).json()["sigma"]==[1.e-20,1.e-19]
    repeat=app.post("/v1/chemistry",json=body|dict(source="changed")).json()
    assert repeat["metadata"]==result["metadata"]
    assert app.get("/v1/chemistry/library").json()[1]==result
    for change in (dict(source=" "),dict(content_base64="?"),dict(content_base64="QUJD"),dict(retrieved="2026-13-11")):
        assert app.post("/v1/chemistry",json=body|change).status_code==422
    assert app.get("/v1/chemistry",params=dict(key="1"*64)).status_code==422
    monkeypatch.setenv("EFEM_HOME",str(tmp_path/"other"))
    assert app.get("/v1/chemistry",params=dict(key=key)).status_code==422


def test_channel_selection_api(app):
    url="/v1/chemistry/selection"
    data=dict(key="iaa-2023",omit=[128])
    a=app.post(url,json=data)
    assert a.status_code==200 and a.json()["metadata"]["omitted"]==[128]
    key=a.json()["key"]
    assert len(app.get("/v1/chemistry",params=dict(key=key)).json()["channels"])==152
    for omit in ([0],[128,129],[128,128],[-1],[500000]):
        assert app.post(url,json=data|dict(omit=omit)).status_code==422
