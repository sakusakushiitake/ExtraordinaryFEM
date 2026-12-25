"""Phase 3B-3: R1 (C4b-2 / C4b-2.1) parity across Python, REST, MCP and the GUI.

Three coarse r1_physical icp_sih4_ar cases (mesh size 9 mm, ~1.1k nodes) are
solved once through the REST job queue, in parallel:

  A1  total_species_flux inlet, pressure outlet rejecting backflow (valid operating point)
  B1  fixed_mole_fraction inlet, inert_reservoir outlet, wafer_and_chamber deposition
  B2  as B1 with wafer_only deposition (converged, but never a valid operating point:
      utilization above the nominal supply, outlet backflow, feed flux mismatch)

Pillars covered: exact wafer Gauss-quadrature integration in the MCP server,
field metadata (C4b-2/2.1 fields, boundary domain, signed residuals, growth
labels), the anti-hiding PECVD panel, R1 controls in the GUI, the mandatory
MCP decision block and the --strict-design-only policy for R1 parameters.
"""
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time

from fastapi.testclient import TestClient
import h5py
import numpy as np
import pytest

from extraordinaryfem.api import create_app, field_metadata, is_wafer_name, wafer_series_names
from extraordinaryfem.jobs import TERMINAL
from extraordinaryfem.mcp_server import (DECISION_KEYS, KEY_STATS, PECVD_STATS, Server, ToolError, aggregate_decision,
                                         clean, decision, gauss_uniformity, is_wafer_series, pecvd_r1)
from extraordinaryfem.pecvd import uniformity
from extraordinaryfem.project import Project
from extraordinaryfem.result import Result
from extraordinaryfem.silane import AMU, deposition
from extraordinaryfem.studies import variable_class

ROOT=Path(__file__).resolve().parents[1]
TOKEN="phase3b3-token-0123456789abcdef"
COARSE={"size":.009,"chemistry_profile":"r1_physical"}
B2=dict(inlet_bc="fixed_mole_fraction",outlet_backflow_policy="inert_reservoir",deposition_wall="wafer_only")
CASES={"A1":{},"B1":dict(B2,deposition_wall="wafer_and_chamber"),"B2":B2}
META_KEYS={"label","quantity","species","phase","location","domain","unit","nonnegative","preferred_scale","is_boundary","locations"}
FLOW_SERIES=re.compile(r"^(link_|port_|inlet_|exhaust_)")
R1_NON_DESIGN=("chemistry_profile","abstraction_rate","silyl_loss","silyl_sticking","inlet_bc","deposition_wall",
               "outlet_backflow_policy","r1_linear_tolerance")
UNIFORMITY=("mean","cv","nonuniformity","minimum","maximum","edge_exclusion_m")


def model(**kw):
    return Project.from_template("icp_sih4_ar").set_parameters(**(COARSE|kw)).model.model_dump(mode="json")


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
    service=create_app(tmp_path_factory.mktemp("api3b3"),TOKEN,workers=3,memory_mb=4096,timeout=600)
    with TestClient(service,headers={"Authorization":f"Bearer {TOKEN}"}) as c:
        yield c


@pytest.fixture(scope="module")
def cases(client):
    """{name: (job id, result file, Result)} of A1, B1 and B2 (solved concurrently)."""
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


def relative(a,b):
    return abs(a-b)/max(abs(a),abs(b),1.e-300)


# ------------------------------------------------------------------ the three operating points
@pytest.mark.slow
def test_operating_points(cases):
    a1,b1,b2=(cases[k][2] for k in ("A1","B1","B2"))
    for r in (a1,b1,b2):
        assert r.metadata["chemistry_profile"]=="r1_physical" and r.metadata["plasma_model"]=="CoupledDriver"
        assert r.metadata["effective_parameters"]["neutral_transport"]=="chapman_enskog"
    assert a1.convergence["converged"] and a1.assessment["operating_point_valid"] is True
    assert b2.convergence["converged"] and b2.assessment["operating_point_valid"] is False
    assert not b1.assessment["operating_point_valid"]
    for r in (b1,b2):
        reasons=set(r.assessment["blocking_reasons"])
        assert {"comparison_inlet","comparison_reservoir","feed_flux_mismatch","outlet_backflow"}<=reasons,reasons
        assert r.stats["outlet_backflow"]==1. and r.stats["feed_flux_mismatch"]==1.
    # B2: wafer Si above the nominal supply, actual utilization within 1 % of unity.
    si=b2.metadata["ledger"]["Si"]
    assert si["eta_nominal"]>1 and abs(si["eta_actual"]-1)<.01


# ------------------------------------------------------------------ Pillar 1: wafer integration
def test_gauss_uniformity_matches_pecvd_uniformity():
    rng=np.random.default_rng(7)
    edges=np.r_[0.,np.sort(rng.uniform(0,.15,23)),.15]
    r=[];area=[]
    for a,b in zip(edges,edges[1:]):
        c,h=.5*(a+b),.5*(b-a)
        x=c+h*np.array([-1,1])/math.sqrt(3.)
        r.extend(x);area.extend(2*math.pi*x*h)
    r=np.array(r);area=np.array(area)
    flux=1.e18*(1.+.3*np.sin(40*r))
    pts=np.zeros((len(r),7));pts[:,4]=r;pts[:,6]=area
    shuffled=rng.permutation(len(r)//2)
    perm=np.ravel([[2*k+1,2*k] for k in shuffled])           # reversed Gauss order inside a facet
    for edge in (0.,.003,edges[-3]+1.e-4):
        ref=uniformity(pts,flux,1.,edge)
        got=gauss_uniformity(r[perm],area[perm],flux[perm],edge,True)
        assert relative(got["mean"],ref["mean_m_s"])<1.e-12 and relative(got["cv"],ref["cv"])<1.e-12
        assert got["minimum"]==ref["minimum_m_s"] and got["maximum"]==ref["maximum_m_s"]
        assert relative(got["integral"],ref["integral_atoms_s"])<1.e-12 and relative(got["area_m2"],ref["area_m2"])<1.e-12
        assert got["edge_exclusion_m"]==edge
    with pytest.raises(ValueError):gauss_uniformity(r[:-1],area[:-1],flux[:-1],0.)
    # Coverage-type series are never floored as particle fluxes (pecvd's FLUX_ABS rule).
    assert gauss_uniformity(r,area,np.full(len(r),.3)+r,0.)["cv"]>0


@pytest.mark.slow
@pytest.mark.parametrize("name",["A1","B1","B2"])
def test_mcp_wafer_integration_exact(cases,tmp_path,name):
    key,file,ref=cases[name]
    p=ref.model.parameters
    (tmp_path/"runs").mkdir()
    shutil.copyfile(file,tmp_path/"runs"/"r.h5")
    server=Server(tmp_path,tmp_path/"runs")
    out=server.tool_inspect_result({"file":"runs/r.h5","include":["wafer"]},{"cancelled":False,"jobs":set()},None)
    general=out["wafer"]["general"]
    assert out["wafer"]["basis"].startswith("general: exact boundary Gauss-quadrature")
    dep=deposition(ref.surface,p)                           # silane.deposition: the stored wafer_deposition
    wafer=ref.surface["patch"]==2
    pts=np.zeros((int(wafer.sum()),7));pts[:,4]=ref.surface["r"][wafer];pts[:,6]=ref.surface["area"][wafer]
    volume=28.*AMU/p.film_density
    for part,edge in (("full",0.),("edge_excluded",p.edge_exclusion)):
        d=dep[part]
        g=general["deposition_rate"][part]
        assert relative(g["mean"],d["mean_m_s"])<1.e-12,(part,g,d)
        assert relative(g["mean"],ref.metadata["wafer_deposition"][part]["mean_m_s"])<1.e-12
        assert relative(g["cv"],d["cv"])<1.e-12
        assert relative(g["minimum"],d["minimum_m_s"])<1.e-12 and relative(g["maximum"],d["maximum_m_s"])<1.e-12
        assert relative(g["nonuniformity"],(d["maximum_m_s"]-d["minimum_m_s"])/(d["maximum_m_s"]+d["minimum_m_s"]))<1.e-12
        assert g["edge_exclusion_m"]==edge==d["edge_exclusion"]
        s=general["Si_atoms_m2_s"][part]
        u=uniformity(pts,ref.surface["Si_atoms_m2_s"][wafer],1.,edge)
        assert relative(s["mean"],u["mean_m_s"])<1.e-12 and relative(s["cv"],u["cv"])<1.e-12
        assert relative(s["integral"],u["integral_atoms_s"])<1.e-12 and relative(s["mean"]*volume,d["mean_m_s"])<1.e-12
        assert s["minimum"]==u["minimum_m_s"] and s["maximum"]==u["maximum_m_s"]
        for flux in ("ion_flux","SiH3_flux","H_flux"):
            f=uniformity(pts,ref.surface[flux][wafer],1.,edge)
            assert relative(general[flux][part]["mean"],f["mean_m_s"])<1.e-12,flux
        if part=="full":
            assert relative(s["integral"],ref.metadata["ledger"]["Si"]["wafer"])<1.e-8
    # The quadrature covers the whole wafer: no P1 re-interpolation of Gauss points.
    assert relative(out["wafer"]["quadrature_area_m2"],math.pi*ref.model.geometry.wafer_radius**2)<1.e-12
    for part,key,edge in (("full","wafer_full",0.),("edge_excluded","wafer",p.edge_exclusion)):
        summary=ref.summary()[key]
        for name in ("ion_flux","SiH2_flux","SiH3_flux","H_flux","deposition_rate","Si_atoms_m2_s"):
            direct=ref.wafer.uniformity(name,edge)
            for field in ("mean","std","cv","integral","minimum","maximum","nonuniformity","underflow"):
                assert direct[field]==summary[name][field]
                if field in general[name][part]:
                    assert general[name][part][field]==pytest.approx(direct[field],rel=1.e-12,abs=1.e-30)
                if name=="deposition_rate":
                    assert dep[part][field]==pytest.approx(direct[field],rel=1.e-12,abs=1.e-30)
    # Never a flow / port / link series among the wafer profiles.
    assert not any(FLOW_SERIES.match(k) for k in general)
    listed=server.tool_inspect_result({"file":"runs/r.h5","include":["wafer_profile"]},{"cancelled":False,"jobs":set()},None)
    names=listed["wafer_series"]["flux"]+listed["wafer_series"]["other"]
    assert names and not any(FLOW_SERIES.match(k) for k in names) and "area" not in names
    assert not any(FLOW_SERIES.match(k) for k in listed["wafer_profile"]) and "area" not in listed["wafer_profile"]
    with h5py.File(file) as h:
        flows=[k for k in h["series"] if FLOW_SERIES.match(k)]
    assert {"link_mass","link_flux_6","port_8","inlet_flow","exhaust_flow"}<=set(flows)


def test_wafer_name_filters():
    for name in ("link_flux_6","link_flux_14","link_mass","link_charged","link_weight","link_i","port_6","port_14",
                 "inlet_flow","inlet_node","exhaust_flow","exhaust_node","link_SiH3_flux","port_SiH3_flux",
                 "inlet_mass_rate","exhaust_Si_m2_s","inlet_theta","r","area"):
        assert not is_wafer_name(name) and not is_wafer_series(name),name
    for name in ("ion_flux","SiH3_flux","deposition_rate","Si_atoms_m2_s","theta_H_ads","theta_vacant"):
        assert is_wafer_name(name) and is_wafer_series(name),name


# ------------------------------------------------------------------ Pillar 2: field metadata
@pytest.mark.slow
def test_field_metadata_r1(client,cases):
    key,file,ref=cases["A1"]
    summary=client.get(f"/v1/results/{key}?summary=true").json()
    meta=summary["field_metadata"]
    assert list(meta)==sorted(meta)
    for name,entry in meta.items():
        assert set(entry)==META_KEYS,name
        assert entry["domain"] in ("plasma_gas","all","wafer","boundary"),name
        if entry["location"]=="surface_quadrature":assert entry["domain"]=="boundary" and entry["is_boundary"],name
        if entry["location"]=="wafer":assert entry["domain"]=="wafer",name
    e=meta["electrode"]
    assert (e["label"],e["quantity"],e["location"],e["domain"])==("電極電荷移行束","charge_transfer_flux","surface_quadrature","boundary")
    assert e["unit"]=="m⁻² s⁻¹" and e["nonnegative"] is False
    m=meta["mass_flux"]
    assert (m["quantity"],m["unit"],m["domain"])==("mass_flux","kg m⁻² s⁻¹","boundary") and m["nonnegative"] is False
    for name in ("ion_energy_eV","stefan_velocity","patch","Tw","drop","site_residual"):
        assert meta[name]["domain"]=="boundary" and meta[name]["phase"]=="surface",name
    q=meta["H2_plus_qssa"]
    assert {k:q[k] for k in ("domain","phase","species","quantity","unit","label")}==dict(domain="plasma_gas",phase="gas",
        species="H2_plus",quantity="number_density",unit="m⁻³",label="H₂⁺ 密度（局所 QSSA・非輸送）")
    if "H2_plus_source" in meta:
        s=meta["H2_plus_source"]
        assert (s["domain"],s["phase"],s["quantity"],s["unit"],s["label"])==("plasma_gas","gas","volumetric_rate","m⁻³ s⁻¹","H₂⁺ 生成率")
    expected={"Kn_inlet":"knudsen_number","Kn_rho":"knudsen_number","Kn_T":"knudsen_number","Kn_SiH4":"knudsen_number",
              "Kn_SiH3":"knudsen_number","Re_gap":"reynolds_number","flow_inertia_ratio":"ratio","mass_residual":"mass_residual",
              "mixture_total_density":"mass_density","element_residual_Ar":"element_residual",
              "element_residual_Si":"element_residual","element_residual_H":"element_residual"}
    for name,quantity in expected.items():
        entry=meta[name]
        assert entry["quantity"]==quantity and entry["domain"]=="plasma_gas" and entry["phase"]=="gas",name
        assert entry["label"]!=name and re.search(r"[ぁ-んァ-ン一-龥]",entry["label"]),name     # readable Japanese label
        assert entry["location"]=="node" and entry["preferred_scale"]=="linear",name
    for name in ("element_residual_Ar","element_residual_Si","element_residual_H","mass_residual"):
        assert meta[name]["nonnegative"] is False and meta[name]["preferred_scale"]=="linear",name
        assert (ref.nodes[name]<0).any() or name=="mass_residual",name                   # genuinely signed data
    assert meta["element_residual_Si"]["unit"]=="atoms/s" and meta["mass_residual"]["unit"]=="kg/s"
    assert meta["Kn_inlet"]["unit"]=="1" and meta["mixture_total_density"]["unit"]=="kg/m³"
    growth=ref.metadata["surface_growth_species"]
    for name,species in growth.items():
        g=meta[name]
        assert g["label"]==f"{species.replace('3','₃').replace('2','₂')} 固相成長束 ({name})" and g["species"]==species,name
    assert meta["growth_9"]["label"]=="SiH₃ 固相成長束 (growth_9)"
    # Internal continuation state stays internal; transport-graph series are never wafer series.
    assert all(meta[f"Y{i}"]["quantity"]=="mass_fraction" for i in range(6,15))
    names=wafer_series_names(file)
    assert names and not any(FLOW_SERIES.match(k) for k in names)
    assert not any(FLOW_SERIES.match(k) for k,v in meta.items() if v["location"]=="wafer")
    series=client.get(f"/v1/results/{key}/series",params={"names":"port_8,inlet_flow,link_mass"}).json()["series"]
    assert set(series)=={"port_8","inlet_flow","link_mass"}
    # Python and REST agree.
    assert field_metadata(Result.load(file).summary(),names)==meta


# ------------------------------------------------------------------ Pillar 5: MCP decision and diagnostics
def inspect(server,include):
    return server.tool_inspect_result({"file":"runs/r.h5","include":include},{"cancelled":False,"jobs":set()},None)


@pytest.mark.slow
@pytest.mark.parametrize("name",["A1","B2"])
def test_mcp_decision_and_r1_diagnostics(cases,tmp_path,name):
    key,file,ref=cases[name]
    (tmp_path/"runs").mkdir()
    shutil.copyfile(file,tmp_path/"runs"/"r.h5")
    server=Server(tmp_path,tmp_path/"runs")
    a=ref.assessment
    for include in (["deposition"],["wafer"],["stats"],["fields"],["assessment"],["summary","wafer","deposition","wafer_profile"]):
        out=inspect(server,include)
        d=out["decision"]
        assert set(DECISION_KEYS)<=set(d),include
        for k in ("stationary_residual_passed","element_balance_passed","strict_utilization_passed",
                  "utilization_bound_resolved","operating_point_valid"):
            assert d[k] is (a[k] is True),(include,k)
        assert d["blocking_reasons"]==a["blocking_reasons"] and d["model_limitations"]==a["model_limitations"]
        assert d["recommendation_eligible"] is False and d["physics_validated"] is False and d["comparison_level"]=="L0"
        assert d["numerical_certified"] is bool(a["numerical_converged"] and a["stationary_residual_passed"]
                                                and a["element_balance_passed"])
    dep=inspect(server,["deposition"])
    assert set(dep)=={"file","name","mode","decision","deposition"}                    # standalone deposition request
    r1=dep["deposition"]["r1"]
    si=ref.metadata["ledger"]["Si"]
    supply=r1["silicon_supply"]
    for k in ("eta_nominal","eta_actual","actual_limit_A_min","nominal_limit_A_min"):
        assert supply[k]==si[k],k
    assert supply["Si_nominal_deviation"]==ref.stats["Si_nominal_deviation"]
    assert supply["gross_inlet"]==si["gross_inlet"] and supply["backflow"]==si["backflow"]
    assert supply["eta_actual_excess"]==si["eta_actual"]-1 and supply["overdraw"] is (si["eta_actual"]>1 or si["eta_nominal"]>1)
    flow=r1["flow"]
    for k in ("inlet_forward","inlet_reverse","exhaust_forward","exhaust_reverse","gas_re","flow_mass_error",
              "Kn_inlet_max","element_local_error"):
        assert flow[k]==ref.stats[k],k
    assert flow["inlet_backflow"] is bool(ref.stats["inlet_backflow"]) and flow["outlet_backflow"] is bool(ref.stats["outlet_backflow"])
    assert flow["backflow_ratio"]==ref.stats["backflow_kg_s"]/ref.stats["inlet_kg_s"]
    audit=ref.metadata["r1_audit"]
    assert set(r1["h2_plus_qssa"])>={"valid","ratio_max","source_weighted_violation","relative_balance"}
    assert r1["h2_plus_qssa"]["valid"]==audit["h2_plus_qssa"]["valid"]
    h=r1["higher_silane"]
    for k in ("Si2H6_exhaust_Si_fraction","omitted_insertion_propensity_ratio","omitted_insertion_to_SiH2_loss_ratio",
              "pair_wall_fraction"):
        assert h[k]==audit["higher_silane"][k],k
    f=r1["formation_audit"]
    assert set(f)>={"audit_version","chemical_storage_W","gross_electronic_loss_W","unassigned_energy_W","grouped_W","unmodeled"}
    assert f["unassigned_energy_W"]==ref.stats["unassigned_energy_W"]
    p=ref.model.parameters
    assert (r1["chemistry_profile"],r1["inlet_bc"],r1["deposition_wall"],r1["outlet_backflow_policy"])==(
        "r1_physical",p.inlet_bc,p.deposition_wall,p.outlet_backflow_policy)
    assert r1["effective_parameters"]["chemistry_profile"]=="r1_physical"
    assert r1["effective_parameters"]["binary_diffusion"] is None and "geometry" in r1["effective_parameters_omitted"]
    assert r1["fidelity"]["heavy_chemistry_fidelity"]=="literature_with_synthetic_remainders"
    # compact (efem_solve): stats, diagnostics.pecvd (flat scalar block) and pecvd_r1 next to it.
    from extraordinaryfem.jobs import read_json
    summary=read_json(file.parent/"summary.json")
    out=clean(Server.compact(summary))
    assert set(DECISION_KEYS)<=set(out["decision"])
    assert set(PECVD_STATS)<=set(KEY_STATS) and set(out["diagnostics"]["pecvd"])==set(PECVD_STATS)
    assert all(not isinstance(v,(dict,list)) for v in out["diagnostics"]["pecvd"].values())
    assert out["diagnostics"]["pecvd_r1"]["silicon_supply"]["eta_actual"]==pytest.approx(si["eta_actual"],rel=1.e-5)
    # clean() keeps 6 digits; the excess over unity keeps an overdraw visible regardless.
    assert out["diagnostics"]["pecvd_r1"]["silicon_supply"]["eta_actual_excess"]==pytest.approx(si["eta_actual"]-1,rel=1.e-5)
    text=json.dumps(clean(inspect(server,["summary","wafer","deposition","wafer_profile"])),ensure_ascii=False)
    assert len(text)<60000 and str(tmp_path) not in text and str(ROOT) not in text and "\\\\" not in text
    if name=="B2":
        assert out["decision"]["operating_point_valid"] is False
        assert {"comparison_inlet","feed_flux_mismatch","outlet_backflow"}<=set(out["decision"]["blocking_reasons"])
        assert supply["overdraw"] is True and supply["eta_nominal_excess"]>0 and supply["feed_flux_mismatch"] is True
        assert flow["outlet_backflow"] is True
    else:
        assert out["decision"]["operating_point_valid"] is True and out["decision"]["blocking_reasons"]==[]
    # Path-like strings never leave the server.
    leaky={"metadata":{"plasma_model":"CoupledDriver","blocking_reasons":["C:\\secret\\x"],"model_limitations":["/home/x"],
                       "validation_level":"..\\up"},"assessment":{"operating_point_valid":False}}
    assert decision(leaky)["blocking_reasons"]==[None] and decision(leaky)["model_limitations"]==[None]
    assert decision(leaky)["comparison_level"] is None
    assert pecvd_r1({},{"plasma_model":"GeneralPlasma"})=={}


class StubJobs:
    def __init__(self,folder):self.folder=folder
    def directory(self,key):return self.folder
    def close(self):pass


@pytest.mark.slow
def test_mcp_study_decisions(cases,tmp_path,monkeypatch):
    a1,b2=cases["A1"][2],cases["B2"][2]
    (tmp_path/"runs").mkdir()
    folder=tmp_path/"job";folder.mkdir()
    server=Server(tmp_path,tmp_path/"runs",strict_design_only=True)
    server._jobs=StubJobs(folder)
    rows=[dict(index=i,parameters={"microwave_power":w},assessment=r.assessment,convergence=r.convergence,eligible=False,
               stats={k:float(r.stats[k]) for k in ("absorbed","deposition_A_min","Si_utilization")})
          for i,(w,r) in enumerate(((50,a1),(60,b2)))]
    report=dict(assessment={"scope":"study"},cases=rows,designs=[dict(design=0,parameters={"microwave_power":50},indices=[0],
                eligible=False,feasible=True)],best_design=0,best_index=1,pareto=[0])
    (folder/"summary.json").write_text(json.dumps(report,allow_nan=False),encoding="utf8")
    monkeypatch.setattr(server,"run_job",lambda spec,args,state,token:("0"*32,{"elapsed":1.}))
    state={"cancelled":False,"jobs":set()}
    common={"template":"icp_sih4_ar","parameters":COARSE,"max_nodes":20000}
    sweep=server.tool_sweep(common|{"axes":{"microwave_power":[50,60]}},state,None)
    d=sweep["decision"]
    assert d["operating_point_valid"] is False and d["operating_point_valid_cases"]==1 and d["cases"]==2
    assert {"comparison_inlet","outlet_backflow"}<=set(d["blocking_reasons"])
    assert sweep["cases"][0]["decision"]["operating_point_valid"] is True
    assert sweep["cases"][1]["decision"]["operating_point_valid"] is False
    best=server.tool_optimize(common|{"bounds":{"microwave_power":[40.,60.]},"budget":3},state,None)
    assert best["decision"]["operating_point_valid"] is False and best["best_decision"]["operating_point_valid"] is False
    assert aggregate_decision([a1.assessment,None])["blocking_reasons"][-1]=="case_failed"
    assert aggregate_decision([])["operating_point_valid"] is False


def test_strict_design_only_rejects_r1_parameters(tmp_path,monkeypatch):
    (tmp_path/"runs").mkdir()
    server=Server(tmp_path,tmp_path/"runs",strict_design_only=True)
    state={"cancelled":False,"jobs":set()}
    common={"template":"icp_sih4_ar","parameters":COARSE,"budget":3,"max_nodes":20000}
    caps=server.capabilities()
    for key in R1_NON_DESIGN:
        kind=variable_class(key)
        assert kind in ("uncertainty","numerical") and key in caps["variable_classes"][kind],key
        bounds={key:[1.e-8,1.e-6] if key=="r1_linear_tolerance" else [0.,.5]}
        with pytest.raises(ValueError,match="allow_non_design"):
            server.tool_optimize(common|{"bounds":bounds},state,None)
        with pytest.raises(ToolError,match="strict-design-only"):
            server.tool_optimize(common|{"bounds":bounds,"allow_non_design":True},state,None)
    reached=[]
    def stop(spec,args,state,token):
        reached.append(spec["study"]["bounds"])
        raise ToolError("stopped before solving")
    monkeypatch.setattr(server,"run_job",stop)
    for bounds in ({"gas.SiH4":[.85,.95]},{"microwave_power":[40.,60.]},{"inlet_height":[.008,.010]}):
        with pytest.raises(ToolError,match="stopped before solving"):
            server.tool_optimize(common|{"bounds":bounds},state,None)
    assert [list(b) for b in reached]==[["gas.SiH4"],["microwave_power"],["inlet_height"]]


# ------------------------------------------------------------------ MCP (stdio)
class Session:
    def __init__(self,root):
        env=os.environ|{"PYTHONPATH":str(ROOT),"PYTHONUTF8":"1","EFEM_HOME":str(root/"runs")}
        self.process=subprocess.Popen([sys.executable,"-m","extraordinaryfem.cli","mcp","--root",str(root),"--timeout","300",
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
def test_mcp_stdio_r1(tmp_path):
    session=Session(tmp_path)
    try:
        assert session.request("initialize",{"protocolVersion":"2025-06-18","capabilities":{},
                                             "clientInfo":{"name":"pytest","version":"1"}})["result"]
        tools={t["name"]:t for t in session.request("tools/list")["result"]["tools"]}
        assert "decision" in tools["efem_solve"]["description"] and "pecvd_r1" in tools["efem_solve"]["description"]
        assert "decision" in tools["efem_inspect_result"]["description"]
        error,out=session.tool("efem_solve",{"template":"icp_sih4_ar","parameters":COARSE,"output":"r1/a1.h5"})
        assert not error,out
        assert out["convergence"]["converged"] and set(DECISION_KEYS)<=set(out["decision"])
        assert out["decision"]["operating_point_valid"] is True and out["decision"]["recommendation_eligible"] is False
        r1=out["diagnostics"]["pecvd_r1"]
        assert r1["chemistry_profile"]=="r1_physical" and r1["inlet_bc"]=="total_species_flux"
        assert {"valid","ratio_max","source_weighted_violation"}<=set(r1["h2_plus_qssa"])
        assert {"Si2H6_exhaust_Si_fraction","omitted_insertion_propensity_ratio","pair_wall_fraction"}<=set(r1["higher_silane"])
        assert set(PECVD_STATS)==set(out["diagnostics"]["pecvd"])
        error,seen=session.tool("efem_inspect_result",{"file":out["result_file"],"include":["deposition"]})
        assert not error and set(seen)=={"file","name","mode","decision","deposition"}
        assert seen["decision"]==out["decision"] and seen["deposition"]["r1"]["silicon_supply"]["eta_actual"]>0
        error,wafer=session.tool("efem_inspect_result",{"file":out["result_file"],"include":["wafer","wafer_profile"]})
        assert not error and "decision" in wafer
        dep=Result.load(tmp_path/"runs"/"r1"/"a1.h5").metadata["wafer_deposition"]
        assert wafer["wafer"]["general"]["deposition_rate"]["full"]["mean"]==pytest.approx(dep["full"]["mean_m_s"],rel=1.e-5)
        assert not any(FLOW_SERIES.match(k) for k in wafer["wafer_series"]["flux"]+wafer["wafer_series"]["other"])
        text=json.dumps(wafer,ensure_ascii=False)
        assert str(tmp_path) not in text and "\\\\" not in text
        for key,bounds in (("silyl_sticking",[.05,.09]),("chemistry_profile",[0,1]),("inlet_bc",[0,1]),
                           ("r1_linear_tolerance",[1.e-8,1.e-6])):
            error,refused=session.tool("efem_optimize",{"template":"icp_sih4_ar","parameters":COARSE,"bounds":{key:bounds},"budget":3})
            assert error and "allow_non_design" in refused["message"],key
            error,refused=session.tool("efem_optimize",{"template":"icp_sih4_ar","parameters":COARSE,"bounds":{key:bounds},
                                                         "budget":3,"allow_non_design":True})
            assert error and "strict-design-only" in refused["message"],key
    finally:
        assert session.close()==0


# ------------------------------------------------------------------ Pillars 3 and 4: GUI (Playwright)
@pytest.mark.slow
def test_gui_r1_parity(cases,client,tmp_path,monkeypatch):
    sync_api=pytest.importorskip("playwright.sync_api")
    import uvicorn
    if not (ROOT/"gui"/"dist"/"index.html").is_file():pytest.skip("gui/dist is not built")
    monkeypatch.setenv("EFEM_HOME",str(tmp_path))
    token=secrets.token_urlsafe(32)
    stamp=time.time()-100
    for i,name in enumerate(("A1","B2")):                 # B2 newest: opened at startup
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
    b2=cases["B2"][2];si=b2.metadata["ledger"]["Si"]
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
            assert page.locator(".green").count()==1 and page.locator(".rightPanel .tag.green").count()==1
            # ---- Pillar 3: the B2 operating point is never shown as a normal one.
            panel=page.locator(".pecvdPanel")
            expect(panel).to_be_visible()
            decision_box=panel.locator(".pecvdDecision")
            expect(decision_box).to_contain_text("通常運転対象外")
            expect(decision_box).to_have_class(re.compile(r"\bpecvdInvalid\b"))
            reasons=b2.assessment["blocking_reasons"]
            expect(panel.locator(".pecvdReasons li")).to_have_count(len(reasons))
            codes=panel.locator(".pecvdReasons code").all_inner_texts()
            assert codes==reasons
            expect(panel.locator(".pecvdReasons")).to_contain_text("固定モル分率入口（比較用の境界条件）")
            expect(panel.locator(".pecvdLimits")).to_contain_text("synthetic_plasma")
            flags=panel.locator(".pecvdFlags")
            for title,key in (("定常残差","stationary_residual_passed"),("元素収支","element_balance_passed"),
                              ("Si 利用率の厳密上限","strict_utilization_passed"),("上限の分解能","utilization_bound_resolved")):
                row=flags.locator(".row").filter(has_text=title)
                expect(row).to_contain_text("合格" if b2.assessment[key] else "不合格")
                if not b2.assessment[key]:expect(row.locator("b")).to_have_text("不合格")
            supply=panel.locator(".pecvdSupply")
            for text in ("公称 Si 供給上限","実 Si 流入換算上限","公称利用率","実利用率","入口流束の不一致"):
                expect(supply).to_contain_text(text)
            nominal=f"{si['eta_nominal']*100:.8f}%";actual=f"{si['eta_actual']*100:.8f}%"
            expect(supply.locator(".row").filter(has_text="公称利用率")).to_contain_text(nominal)
            expect(supply.locator(".row").filter(has_text="実利用率")).to_contain_text(actual)
            assert "100.00%" not in supply.inner_text() and "%.2f%%"%(si["eta_actual"]*100) not in supply.inner_text()
            expect(panel.locator(".metrics")).to_contain_text(f"{si['eta_actual']*100:.8f}")
            expect(supply.locator("[data-overdraw=eta_nominal]")).to_contain_text("公称供給の超過（overdraw）")
            expect(supply.locator("[data-overdraw=eta_actual]")).to_have_count(0)
            expect(supply.locator(".row").filter(has_text="入口流束の不一致")).to_contain_text("あり")
            flow=panel.locator(".pecvdFlow")
            for text in ("排気逆流比","入口の逆流","出口の逆流","固定モル分率（比較用）","不活性リザーバ（比較用）","ウェハのみ"):
                expect(flow).to_contain_text(text)
            expect(flow.locator(".row").filter(has_text="出口の逆流")).to_contain_text("あり")
            qssa=b2.metadata["r1_audit"]["h2_plus_qssa"]
            expect(panel.locator(".pecvdQssa")).to_contain_text("有効" if qssa["valid"] else "無効（明示輸送が必要）")
            expect(panel.locator(".pecvdQssa")).to_contain_text("基準外の生成率割合")
            higher=panel.locator(".pecvdHigher .row")
            expect(higher).to_have_count(4)
            for text in ("Si₂H₆ 排気の Si 割合","未解像挿入の傾向比","未解像挿入 / SiH₂ 消失","壁面対再結合の割合"):
                expect(panel.locator(".pecvdHigher")).to_contain_text(text)
            for text in ("電子の総非弾性損失","化学エネルギーとして蓄積","行き先未確定の損失"):
                expect(panel.locator(".pecvdEnergy")).to_contain_text(text)
            for text in ("電子衝突","重粒子反応","表面反応","中性輸送","検証水準","合成データ（設計適用外）"):
                expect(panel.locator(".pecvdNotice")).to_contain_text(text)
            assert panel.locator(".green").count()==0
            expect(page.locator("[data-assess='運転点']")).to_contain_text("通常運転対象外")
            # Effective parameters in the full metrics modal.
            page.get_by_role("button",name="全指標・モデル情報").click()
            eff=page.locator(".dialog .effectiveParameters")
            expect(eff).to_be_visible()
            for text in ("chemistry_profile","r1_physical","fixed_mole_fraction","inert_reservoir","wafer_only","null（無効）"):
                expect(eff).to_contain_text(text)
            page.keyboard.press("Escape")
            # ---- Viewport: C4b-2.1 gas diagnostics are inspectable, signed residuals stay linear.
            select=page.get_by_label("表示する物理量")
            expect(select.locator("option[value=element_residual_Si]")).to_have_count(1,timeout=30000)
            values=set(select.locator("option").evaluate_all("o=>o.map(x=>x.value)"))
            assert {"Kn_inlet","Kn_rho","Kn_T","Kn_SiH4","Kn_SiH3","Re_gap","flow_inertia_ratio","mass_residual",
                    "mixture_total_density","element_residual_Ar","element_residual_Si","element_residual_H","H2_plus_qssa"}<=values
            assert not any(re.fullmatch(r"[YD]\d+",v) for v in values),values
            assert not {"electrode","mass_flux","growth_9","ion_energy_eV","patch"}&values
            labels=select.locator("option").evaluate_all("o=>o.map(x=>x.textContent)")
            assert "H₂⁺ 密度（局所 QSSA・非輸送）" in labels and "Si 元素の局所残差（符号付き）" in labels
            select.select_option("element_residual_Si")
            expect(page.locator(".logButton")).to_be_disabled()
            expect(page.locator(".logButton")).not_to_have_class(re.compile(r"\bactive\b"))
            expect(page.locator(".legend")).to_contain_text("atoms/s")
            expect(page.locator(".fieldLoading")).to_have_count(0,timeout=15000)
            legend=[float(x.replace(",","")) for x in page.locator(".legend span").all_inner_texts()]
            assert min(legend)<0<max(legend),legend                          # the signed range is kept
            select.select_option("H2_plus_qssa")
            expect(page.locator(".logButton")).to_be_enabled()
            # Wafer selectors never offer transport-graph or port series.
            flux=page.get_by_label("評価する粒子種").locator("option").evaluate_all("o=>o.map(x=>x.value)")
            page.get_by_role("button",name="ウェハ分布",exact=True).click()
            radial=page.get_by_label("径方向の分布").locator("option").evaluate_all("o=>o.map(x=>x.value)")
            assert "deposition_rate" in radial and not any(FLOW_SERIES.match(k) for k in flux+radial),(flux,radial)
            # ---- Pillar 4: R1 controls match the backend validation.
            page.get_by_role("button",name="物理条件").click()
            r1=page.get_by_label("反応系",exact=True)
            expect(r1).to_have_value("r1_physical")
            expect(page.get_by_label("中性輸送",exact=True)).to_be_disabled()
            expect(page.get_by_label("電子衝突断面積",exact=True)).to_be_disabled()
            expect(page.get_by_label("入口条件",exact=True)).to_have_value("fixed_mole_fraction")
            expect(page.get_by_label("出口逆流の扱い",exact=True)).to_have_value("inert_reservoir")
            expect(page.get_by_label("成膜する境界",exact=True)).to_have_value("wafer_only")
            expect(page.get_by_label("H 引き抜き反応の速度式",exact=True)).to_have_value("arthur_miles")
            expect(page.locator(".r1Hint").filter(has_text="comparison_inlet")).to_have_count(1)
            for name in ("RF バイアス","非局所電子・MCC","入射イオン・MCC"):
                expect(page.get_by_role("button",name=name)).to_have_count(0)
            expect(page.locator("[data-r1-fixed='Ar・SiH₄ 拡散係数']")).to_contain_text("化学種別")
            sticking=page.get_by_label("SiH₃ 実効付着確率 s",exact=True)
            expect(sticking).to_have_value("0.09")
            expect(page.get_by_label("SiH₃ 損失確率 β",exact=True)).to_have_value("0.26")
            sticking.fill("0.3");sticking.press("Tab")
            expect(page.locator(".r1Hint[role=alert]")).to_contain_text("s > β")
            def saved():
                with page.expect_download() as item:
                    page.get_by_label("保存",exact=True).click()
                return json.loads(Path(item.value.path()).read_text(encoding="utf8"))
            bad=saved()
            assert bad["parameters"]["silyl_sticking"]==.3
            refused=local.post("/v1/validate",json=bad)
            assert refused.status_code==422 and "s <= beta" in refused.text      # the hint matches the backend
            r1.select_option("reference")
            expect(page.get_by_label("SiH₃ 実効付着確率 s",exact=True)).to_have_count(0)
            reference=saved()
            assert reference["parameters"].get("silyl_sticking",.09)==.09 and reference["parameters"].get("chemistry_profile","reference")=="reference"
            assert local.post("/v1/validate",json=reference).status_code==200
            expect(page.get_by_label("中性輸送",exact=True)).to_be_enabled()
            page.get_by_label("中性輸送",exact=True).select_option("common")
            expect(page.get_by_label("Ar・SiH₄ 拡散係数",exact=True)).to_have_count(1)
            r1.select_option("r1_physical")
            physical=saved()["parameters"]
            assert physical["chemistry_profile"]=="r1_physical" and physical["neutral_transport"]=="chapman_enskog"
            assert physical["collision_profile"]=="distinct" and physical["binary_diffusion"]==2.e-5
            assert local.post("/v1/validate",json=saved()).status_code==200
            # Settings R1 fixes are displayed as fixed, never as ignored inputs.
            page.get_by_role("button",name="数値設定").click()
            expect(page.locator("[data-r1-fixed='エネルギー分割']")).to_contain_text("480")
            for name in ("エネルギー分割","イオン輸送","高周波導電率","電磁場の細分化","多重格子初期化 (FMG)"):
                expect(page.get_by_label(name,exact=True)).to_have_count(0)
                expect(page.locator(f"[data-r1-fixed='{name}']")).to_have_count(1)
                assert page.locator(f"[data-r1-fixed='{name}']").get_attribute("title").startswith("R1")
            expect(page.get_by_label("Anderson 履歴",exact=True)).to_have_attribute("max","8")
            expect(page.get_by_label("収束許容値",exact=True)).to_have_attribute("max","4e-7")
            expect(page.get_by_label("R1 線形許容値",exact=True)).to_have_count(1)
            page.get_by_role("button",name="熱・壁面反応").click()
            expect(page.locator("[data-r1-fixed='二次電子放出率']")).to_contain_text("0")
            expect(page.get_by_label("二次電子放出率",exact=True)).to_have_count(0)
            # ---- The valid A1 operating point (opened from the job history).
            page.get_by_role("button",name="ジョブ履歴",exact=True).first.click()
            row=page.locator("tr").filter(has_text=cases["A1"][0][:6])
            row.get_by_role("button",name="開く").click()
            expect(page.locator(".pecvdDecision")).to_contain_text("通常運転有効",timeout=30000)
            expect(page.locator("[data-assess='運転点']")).to_contain_text("通常運転有効")
            a1=cases["A1"][2].metadata["ledger"]["Si"]["eta_actual"]
            expect(page.locator(".pecvdSupply .row").filter(has_text="実利用率")).to_contain_text(f"{a1*100:.2f}%")
            expect(page.locator(".pecvdReasons")).to_have_count(0)
            assert page.locator(".green").count()==1
            browser.close()
    finally:
        server.should_exit=True;thread.join(15);sock.close()
        local.close()
    assert not errors,errors
