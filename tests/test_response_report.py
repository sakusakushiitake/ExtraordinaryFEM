"""Offline report assembly from summary records (standard library only).

The fixtures are small synthetic summaries. They exercise the optional
Maxwell, afterglow and spatial-diagnosis sections without HDF5 files, the
native core or the local ``runs`` folder.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
REASONS = ("density_limit","line_search","mixed_line_search","iteration_limit")
LABEL = ("2.45 GHz quartz-tube Ar afterglow benchmark (Carbone et al., 2015) "
         "\u2014 NOT a 915 MHz SWP validation")


def maxwell_row(i, reason=None):
    row = dict(template="swp_50ohm",size_mm=4,nodes=4026,harmonics=3+2*(i%3),field_scale=1.,incident_W=500.,
               converged=reason is None,status="converged" if reason is None else "failed",iterations=10,
               residual=.84,warnings=[],source_warnings=["longitudinal_resolution"],initialization={},
               solution_id=f"id{i}",recommendation_eligible=False)
    if reason:
        row["reason"] = reason
    else:
        row.update(min_density_ratio=.64,min_density_rz=[.0004,.13],discarded_harmonics=2.e-8,absorbed_W=417.,
                   harmonic_drag_W=[0.,417.,1.e-3])
    return row


def diag_row(**kw):
    return dict(background="swp_50ohm-4.h5",order=5,field_scale=.9,incident_W=405.,width=24,gmres_maxiter=1,
                continued=True,min_density_ratio=.0202,min_density_rz=[.0004,.13],recommendation_eligible=False)|kw


def afterglow_row(case, predict, mbar=5):
    error = dict(count=13,median_relative=.05,last_relative=.15,early_median_relative=.04,late_median_relative=.1)
    return dict(te_mode="predicted_Te" if predict else "measured_Te",case=case,mbar=mbar,Tg_K=500.,
                predict_temperature=predict,verified=True,density_error=error,
                temperature_error=error|dict(median_relative=.2) if predict else None,
                series=dict(time_us=[0.,1.,2.],ne=[3.e19,2.e19,1.e19],Te=[1.3,.8,.5]))


def band(lo, hi, flux):
    return dict(mm=[lo,hi],flux=flux,contribution=flux/3,ne=3.e14,Te=1.6,Ar_plus_fraction=.2,N2_plus_fraction=.8)


def spatial(size, change=None):
    def mode(scale):
        d = dict(saved=1.e18*scale,reconstructed=1.e18*scale,relative_error=2.e-16,reporting_radius_m=.147,
                 bands=[band(0.,100.,1.3e18*scale),band(100.,140.,1.1e18*scale),band(140.,150.,1.e18*scale)])
        if change is not None:
            d.update(change_pct=change,band_percentage_points=[-2.5,-1.8,-.3])
        return d
    return dict(size_mm=size,pulse=mode(1.),cw=mode(1.6))


def trace(n):
    """Newton trace with the initial state (step 0) followed by n accepted corrections."""
    return [dict(step=k,residual=.6/(k+1),weight=1.,trials=1,admissible_trials=1) for k in range(n+1)]


def operating_map():
    frozen = dict(index=0,source="driven",template="swp_50ohm",size_mm=4,order=3,field_scale=1.,incident_W=500.,
                  status="converged",band="<0.1",R_min=.085,headroom=.065,D_Q=.153,accepted_steps=None,
                  continuation_admissible=False,time_budget_exhausted=False,min_density_observation="accepted")
    timeout = frozen|dict(index=22,source="rows",size_mm=3,order=5,field_scale=.75,incident_W=281.25,status="timeout",
                          band=None,R_min=None,headroom=None,D_Q=None,accepted_steps=0,time_budget_exhausted=True,
                          min_density_observation="seed_only",timeout_detail="External 300 s batch timeout")
    reach = frozen|dict(index=18,source="rows",order=7,field_scale=.8,incident_W=320.,band="0.1-0.2",R_min=.123,
                        accepted_steps=4,continuation_admissible=True)
    ring = reach|dict(index=21,template="swp_915_ring",field_scale=.825,incident_W=340.3125,band="<0.1",R_min=.097,
                      continuation_admissible=False)
    side = dict(absorbed_W=415.,reflected_W=61.,axial_depth_mm=3.3,radial_W=[181.,208.,26.],carrier_coarse_fraction=.018)
    disc = dict(source="updated/feedback.json",power_reference="absorbed",power_W=100,branch="up",size_mm=5.,
                linear=dict(ne=1.4e16,ion_flux=1.4e18,N_flux=1.7e20),coupled=dict(ne=1.41e16,ion_flux=1.41e18,N_flux=1.7e20),
                converged=True,conservation=True,reason=None,warnings=["wave_nonlinear"])
    failed = disc|dict(source="continued/mesh.json",branch=None,size_mm=2.,converged=False,reason="amplitude_iteration_limit")
    return dict(frequency_Hz=9.15e8,definitions=dict(D_Q="Half L1 distance",R_min="Minimum accepted ratio"),
                local_to_longitudinal=[dict(template="swp_50ohm",size_mm=s,background=f"swp_50ohm-{s}.h5",D_Q=d,
                                            local=side,longitudinal=side) for s,d in ((5,.0817),(4,.1548))],
                longitudinal_to_nonlinear_frozen=[frozen,reach,ring,timeout],
                linear_to_coupled_discharge=[disc,failed],experimentally_validated=False,recommendation_eligible=False)


def cw_em():
    def row(n, flux):
        return dict(wave_refinements=n,converged=True,conservation=True,warnings=["thick_sheath"],
                    values=dict(absorbed=228.,ion_flux=flux,sheath_drop_V=1915.),
                    bands=[dict(mm=[0,100],ion_flux=2.4e18),dict(mm=[100,140],ion_flux=1.5e18),
                           dict(mm=[140,147],ion_flux=1.1e18),dict(mm=[0,147],ion_flux=flux)])
    return dict(source="spatial45/fine.h5",transport_mm=4.5,D_Q=.1308,shift_pct=-1.4253754,observed_shift_pct=-4.267,
                attribution_ratio=.33404627,threshold=.5,conclusion="transport_dominated",
                settings=dict(microwave_frequency=9.15e8,microwave_power=250.,microwave_reference="incident",pressure=10.,
                              bias_power=50.),rows=[row(0,1.902e18),row(1,1.875e18)],
                experimentally_validated=False,recommendation_eligible=False)


def h2_limit():
    stage = dict(iterations=14,converged=False,residual=.013,limiter_kind="potential_floor",limiter_node=1307.,
                 limiter_wall_tag="window",limiter_wall_mixed=True,limiter_area_inlet=.002885,limiter_area_window=.002971,
                 limiter_window_drop=1.624,limiter_grounded_drop=2.08e-16,limiter_window_current_A=6.3e-21,
                 limiter_grounded_current_A=-6.78e-4)
    ok = dict(iterations=76,converged=True,residual=4.e-7,limiter_kind="unknown",limiter_node=-1.)
    head = dict(path="ladder",diluent="helium",H2=.9,anderson=6,warnings=["hydrogen_transport"])
    return dict(conclusion="boundary_model_applicability_limit",experimentally_validated=False,recommendation_eligible=False,
                rows=[head|dict(initial_pressure_Pa=9.375,pressure_Pa=9.6875,converged=True,conservation=True,stages=[ok,ok]),
                      head|dict(initial_pressure_Pa=9.6875,pressure_Pa=9.84375,converged=False,conservation=True,
                                stages=[stage])])


FAMILIES = ("Ar/N2, ArN family and Ar/Ar2+","He and He/N2","Ar/O2 and He/O2","Ar/H2 and He/H2","NH3",
            "SiH4/Ar PECVD and SWP","Carbone 2.45 GHz Ar afterglow")


def gas_matrix():
    def family(i, name):
        rows = [dict(index=j,converged=j!=0,conservation=j!=0) for j in range(3)]
        evidence = dict(file=f"phase{i}/x.json",total=3,converged=None if i==6 else 2,conservation_passed=2,rows=rows)
        return dict(family=name,datasets=[f"ds-{i}@v1"],evidence=[evidence],sensitivities=dict(scope="test"),
                    experimentally_validated=False,recommendation_eligible=False)
    return dict(families=[family(i,n) for i,n in enumerate(FAMILIES)],notes="Counts include failed attempts.",
                experimentally_validated=False,recommendation_eligible=False)


def records(folder: Path, *, optional=True, legacy=False, phase_e=None):
    phase_e = optional if phase_e is None else phase_e
    waves = {k:[] for k in ("axis","feedback","tracers","kinetic","layer","harmonics","spatial","initial_grid",
                            "controls","spectra","ion_grids","resolution")}
    waves.update(schema="phase6-v2",ions=dict(rows=[],assumptions={}),experimentally_validated=False,
                 recommendation_eligible=False)
    pulse = dict(case="mesh3375_fine",steps=64,spatial_verified=False,
                 mesh_change=dict(ion_flux=-.0463,residual_ne=.0204),profile_l2=dict(ion_flux=.049))
    pulses = dict(schema="phase7-v2",rows=[pulse],failures=[],wafer={},experimentally_validated=False,
                  recommendation_eligible=False,profiles={"mesh3375_fine":dict(time_us=[0.,1.],ne=[1.,2.])})
    if optional:
        old,new = ("maxwell_frozen","maxwell_coupled") if legacy else ("maxwell_frozen_legacy","maxwell_frozen_revised")
        waves[old] = [maxwell_row(0),*(maxwell_row(i+1,r) for i,r in enumerate(REASONS))]
        waves[new] = [maxwell_row(0),maxwell_row(1,"line_search")]
        if not legacy:
            for key,variant in ((old,"frozen_legacy"),(new,"frozen_revised")):
                waves[key] = [r|dict(solver_variant=variant,electron_background="frozen") for r in waves[key]]
        waves["maxwell_diag"] = dict(
            rows=[diag_row(status="converged",field_scale=.75,incident_W=281.25,true_linear_residual=8.5e-4,
                           discarded_harmonics=7.4e-4,accepted_steps=3,seed_min_density_ratio=.64,
                           accepted_min_density_ratio=.208,rejected_min_density_ratio=None,
                           min_density_observation="accepted",time_budget_exhausted=False,newton_trace=trace(3)),
                  diag_row(status="iteration_limit",time_budget_exhausted=True,true_linear_residual=None,
                           discarded_harmonics=None,accepted_steps=4,seed_min_density_ratio=.236,
                           accepted_min_density_ratio=.0203,rejected_min_density_ratio=-.158,
                           min_density_observation="accepted",density_trace=[dict(min_density_ratio=.23)]),
                  diag_row(status="iteration_limit",time_budget_exhausted=True,accepted_steps=0,
                           seed_min_density_ratio=.234,accepted_min_density_ratio=None,rejected_min_density_ratio=None,
                           min_density_observation="seed_only"),
                  # Older diagnostic rows lack accepted_steps; the initial state is not a step.
                  diag_row(status="converged",field_scale=.5,incident_W=125.,newton_trace=trace(2))],
            krylov=[diag_row(comparison="krylov_comparison",status="iteration_limit",field_scale=1.,incident_W=500.,
                             true_linear_residual=.0745,discarded_harmonics=None)],
            seconds=1.,recommendation_eligible=False)
        measured = [afterglow_row(c,False) for c in ("atomic","dimer","recombination")]
        predicted = [afterglow_row(c,True) for c in ("cooling","wall","weighted","combined")]
        pulses["afterglow_benchmark"] = dict(
            schema="carbone-decay-v1",source="https://doi.org/10.1088/0963-0252/24/1/015015",radius_m=.003,
            carrier_Hz=2.45e9,pulse_Hz=1000.,duty=.5,figure="3",assumptions=["first cylindrical diffusion mode"],
            omissions=["axial transport"],measurements=[],measured_Te=measured,predicted_Te=predicted,benchmark=LABEL,
            swp_validation=False,experimentally_validated=False,recommendation_eligible=False)
        pulses["spatial_diagnosis"] = dict(rows=[spatial(6.),spatial(4.5,-3.53),spatial(3.375,-4.63)],
                                           pulse_fields="end of final cycle",cw_fields="mean power",
                                           fractions="density share",recommendation_eligible=False)
    gas = {k:[] for k in ("swarm","global_He","incident_seeds","retuned","limits","hot","rich")}
    gas.update(measurements=dict(panels=[]),discharges={})
    if phase_e:
        waves["operating_map"] = operating_map()
        pulses["cw_em_isolation"] = cw_em()
        gas["h2_limit_diagnosis"] = h2_limit()
        gas["gas_qualification_matrix"] = gas_matrix()
    process = dict(ammonia=[],silane=[])
    solvers = dict(argon=[],fields=[])
    folder.mkdir(parents=True,exist_ok=True)
    for i,info in enumerate((waves,pulses,gas,process,solvers),6):
        (folder/f"phase{i}_summary.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf-8")
    return folder


def report(records_dir: Path, out: Path):
    archive = out.with_suffix(".zip")
    subprocess.run([sys.executable,"-m","validation.response_report",str(records_dir),str(out),"--from-records",
                    "--zip",str(archive)],cwd=ROOT,check=True,capture_output=True,text=True)
    return archive


def table(path: Path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def payload(out: Path):
    html = (out/"index.html").read_text(encoding="utf-8")
    start = html.index("const data=")+len("const data=")
    return json.loads(html[start:html.index("\n",start)])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("report")
    src = records(tmp/"records")
    return tmp,report(src,tmp/"one"),report(src,tmp/"two")


def test_zip_is_byte_identical(built):
    _,first,second = built
    assert hashlib.sha256(first.read_bytes()).digest()==hashlib.sha256(second.read_bytes()).digest()
    with zipfile.ZipFile(first) as z:
        names = z.namelist()
        assert names[0]=="index.html" and len(names)==len(set(names))
        assert {i.date_time for i in z.infolist()}=={(2026,1,1,0,0,0)}
        assert {i.compress_type for i in z.infolist()}=={zipfile.ZIP_DEFLATED}
        for member in ("maxwell_frozen_legacy.csv","maxwell_frozen_revised.csv","maxwell_diag.csv","maxwell_krylov.csv",
                       "phase7_afterglow.csv","pulse_spatial_diagnosis.csv","operating_map_linear.csv",
                       "operating_map_frozen.csv","operating_map_coupled.csv","cw_em_isolation.csv",
                       "h2_limit_diagnosis.csv","gas_qualification_matrix.csv"):
            assert member in names
        assert "maxwell_frozen.csv" not in names and "maxwell_coupled.csv" not in names


def test_failed_maxwell_rows_are_kept(built):
    tmp,_,_ = built
    frozen = table(tmp/"one"/"maxwell_frozen_legacy.csv")
    assert len(frozen)==5 and [r["reason"] for r in frozen[1:]]==list(REASONS)
    assert all(r["recommendation_eligible"]=="False" for r in frozen)
    assert all(r["status"]=="failed" and r["min_density_ratio"]=="" for r in frozen[1:])
    assert frozen[0]["min_density_ratio"]=="0.64" and json.loads(frozen[0]["min_density_rz"])==[.0004,.13]
    assert len(table(tmp/"one"/"maxwell_frozen_revised.csv"))==2
    diag = table(tmp/"one"/"maxwell_diag.csv")
    assert [r["status"] for r in diag]==["converged","iteration_limit","iteration_limit","converged"]
    assert diag[1]["time_budget_exhausted"]=="True" and diag[1]["true_linear_residual"]==""
    assert diag[0]["discarded_harmonics"]=="0.00074" and diag[0]["true_linear_residual"]=="0.00085"
    assert table(tmp/"one"/"maxwell_krylov.csv")[0]["comparison"]=="krylov_comparison"
    waves = payload(tmp/"one")["waves"]
    assert [r.get("reason") for r in waves["maxwell_frozen_legacy"]]==[None,*REASONS]
    assert waves["maxwell_diag"]["rows"][1]["time_budget_exhausted"] is True
    assert not any(r["recommendation_eligible"] for r in waves["maxwell_frozen_legacy"]+waves["maxwell_frozen_revised"])


def test_frozen_variants_are_not_labeled_coupled(built):
    tmp,_,_ = built
    for name,variant in (("maxwell_frozen_legacy","frozen_legacy"),("maxwell_frozen_revised","frozen_revised")):
        raw = (tmp/"one"/(name+".csv")).read_text(encoding="utf-8-sig")
        assert "coupled" not in raw.lower() and "結合" not in raw and "連成" not in raw
        rows = table(tmp/"one"/(name+".csv"))
        assert {r["solver_variant"] for r in rows}=={variant} and {r["electron_background"] for r in rows}=={"frozen"}
    frozen = table(tmp/"one"/"operating_map_frozen.csv")
    driven = [r for r in frozen if r["source"]=="driven"]
    assert driven and {r["source_label"] for r in driven}=={"frozen_revised"}
    html = (tmp/"one"/"index.html").read_text(encoding="utf-8")
    assert "maxwell_coupled" not in html and "入射電力連成" not in html and "結合（" not in html
    assert "凍結背景・旧ソルバー" in html and "凍結背景・改訂ソルバー" in html
    template = (ROOT/"validation"/"response_report.html").read_text(encoding="utf-8")
    start = template.index("panel===20")
    maxwell = template[start:template.index("panel===21",start)]
    assert "coupled" not in maxwell and "結合" not in maxwell and "連成の" not in maxwell
    waves = payload(tmp/"one")["waves"]
    assert "maxwell_frozen" not in waves and "maxwell_coupled" not in waves


def test_accepted_steps_and_density_observations(built):
    tmp,_,_ = built
    diag = table(tmp/"one"/"maxwell_diag.csv")
    # The trace holds the initial state plus accepted corrections.
    assert diag[0]["accepted_steps"]=="3" and diag[0]["trace_entries"]=="4"
    assert diag[3]["accepted_steps"]=="2" and diag[3]["trace_entries"]=="3"
    assert diag[1]["accepted_steps"]=="4" and diag[1]["trace_entries"]=="0"
    assert "newton_steps" not in diag[0]
    assert [r["seed_min_density_ratio"] for r in diag[:3]]==["0.64","0.236","0.234"]
    assert [r["accepted_min_density_ratio"] for r in diag[:3]]==["0.208","0.0203",""]
    assert [r["rejected_min_density_ratio"] for r in diag[:3]]==["","-0.158",""]
    assert [r["min_density_observation"] for r in diag[:3]]==["accepted","accepted","seed_only"]
    assert [r["time_budget_exhausted"] for r in diag[:3]]==["False","True","True"]
    rows = payload(tmp/"one")["waves"]["maxwell_diag"]["rows"]
    assert rows[0]["accepted_steps"]==3 and len(rows[0]["newton_trace"])==4
    assert rows[2]["min_density_observation"]=="seed_only" and rows[2]["accepted_min_density_ratio"] is None
    html = (tmp/"one"/"index.html").read_text(encoding="utf-8")
    for heading in ("受理段数","トレース長","初期値の最小密度比","受理補正の最小密度比","棄却試行の最小密度比",
                    "最小密度の出所","時間予算切れ"):
        assert heading in html


def test_phase_e_records_render_and_export(built):
    tmp,_,_ = built
    out = tmp/"one"
    linear = table(out/"operating_map_linear.csv")
    assert [r["D_Q"] for r in linear]==["0.0817","0.1548"] and linear[0]["longitudinal_absorbed_W"]=="415.0"
    frozen = table(out/"operating_map_frozen.csv")
    assert len(frozen)==4 and [r["status"] for r in frozen].count("timeout")==1
    assert frozen[3]["timeout_detail"]=="External 300 s batch timeout" and frozen[3]["R_min"]==""
    assert [r["band"] for r in frozen[:3]]==["<0.1","0.1-0.2","<0.1"]
    coupled = table(out/"operating_map_coupled.csv")
    assert [r["converged"] for r in coupled]==["True","False"] and coupled[1]["reason"]=="amplitude_iteration_limit"
    assert coupled[0]["coupled_ne"]=="1.41e+16" and coupled[0]["linear_ne"]=="1.4e+16"
    cw = table(out/"cw_em_isolation.csv")
    assert len(cw)==2 and {r["conclusion"] for r in cw}=={"transport_dominated"}
    assert cw[0]["shift_pct"]=="-1.4253754" and cw[0]["attribution_ratio"]=="0.33404627"
    assert cw[0]["ion_flux_0-100mm"]=="2.4e+18" and cw[1]["wave_refinements"]=="1"
    h2 = table(out/"h2_limit_diagnosis.csv")
    assert len(h2)==3 and {r["conclusion"] for r in h2}=={"boundary_model_applicability_limit"}
    corner = h2[-1]
    assert corner["limiter_wall_mixed"]=="True" and corner["limiter_wall_tag"]=="window"
    assert corner["limiter_area_inlet"]=="0.002885" and corner["limiter_area_window"]=="0.002971"
    assert corner["limiter_window_drop"]=="1.624" and corner["limiter_grounded_drop"]=="2.08e-16"
    assert corner["limiter_window_current_A"]=="6.3e-21" and corner["limiter_grounded_current_A"]=="-0.000678"
    assert corner["pressure_Pa"]=="9.84375" and corner["converged"]=="False"
    gas = table(out/"gas_qualification_matrix.csv")
    assert [r["family"] for r in gas]==list(FAMILIES)
    assert all(r["experimentally_validated"]=="False" and r["recommendation_eligible"]=="False" for r in gas)
    assert all(r["failed_or_unconverged_rows"]=="1" for r in gas) and json.loads(gas[0]["datasets"])==["ds-0@v1"]
    from validation.response_report import gas_matrix_csv
    carbone = gas_matrix_csv({"families":[{"family":"afterglow","evidence":[{"rows":[{"converged":None,"verified":True},{"converged":None,"verified":False}]}]}]})
    assert carbone[0]["failed_or_unconverged_rows"]==1
    data = payload(out)
    assert data["waves"]["operating_map"]["recommendation_eligible"] is False
    assert data["pulses"]["cw_em_isolation"]["conclusion"]=="transport_dominated"
    assert data["gas"]["h2_limit_diagnosis"]["rows"][1]["stages"][0]["limiter_node"]==1307
    assert len(data["gas"]["gas_qualification_matrix"]["families"])==7
    html = (out/"index.html").read_text(encoding="utf-8")
    for tab in ("915 MHz 運転マップ","CW 電磁場の寄与","He/H₂ 混合角","ガス別の適格性"):
        assert tab in html


def test_phase_e_rejects_certified_records():
    from validation import response_report as rr
    matrix = gas_matrix()
    matrix["families"][4]["recommendation_eligible"] = True
    with pytest.raises(ValueError):
        rr.gas_matrix(matrix)
    with pytest.raises(ValueError):
        rr.operating_map(operating_map()|dict(recommendation_eligible=True))
    with pytest.raises(ValueError):
        rr.cw_em_isolation(cw_em()|dict(experimentally_validated=True))
    assert rr.operating_map(operating_map())["recommendation_eligible"] is False


def test_afterglow_is_a_separate_benchmark(built):
    tmp,_,_ = built
    rows = table(tmp/"one"/"phase7_afterglow.csv")
    modes = {r["case"]:r["te_mode"] for r in rows}
    assert modes=={"atomic":"measured_Te","dimer":"measured_Te","recombination":"measured_Te",
                   "cooling":"predicted_Te","wall":"predicted_Te","weighted":"predicted_Te","combined":"predicted_Te"}
    for r in rows:
        assert r["benchmark"]==LABEL and r["swp_validation"]=="False" and float(r["carrier_Hz"])==2.45e9
        assert float(r["radius_m"])==.003 and json.loads(r["omissions"])==["axial transport"]
        assert (r["predict_temperature"]=="True")==(r["te_mode"]=="predicted_Te")
        assert (r["temperature_error_median_relative"]!="")==(r["te_mode"]=="predicted_Te")
        assert r["density_error_median_relative"]=="0.05"
    bench = payload(tmp/"one")["pulses"]["afterglow_benchmark"]
    assert bench["benchmark"]==LABEL and "915 MHz SWP" in bench["benchmark"] and not bench["recommendation_eligible"]
    assert {r["case"] for r in bench["measured_Te"]}=={"atomic","dimer","recombination"}
    assert all(r["predict_temperature"] for r in bench["predicted_Te"])
    assert "NOT a 915 MHz SWP validation" in (tmp/"one"/"index.html").read_text(encoding="utf-8")


def test_spatial_diagnosis_and_unverified_grid(built):
    tmp,_,_ = built
    rows = table(tmp/"one"/"pulse_spatial_diagnosis.csv")
    assert len(rows)==3*2*4
    assert [r["band"] for r in rows[:4]]==["0-100 mm","100-140 mm","140-150 mm","total r<=147 mm"]
    fine = [r for r in rows if r["size_mm"]=="3.375" and r["mode"]=="pulse"]
    assert fine[-1]["change_pct"]=="-4.63" and fine[0]["band_percentage_points"]=="-2.5"
    pulse = table(tmp/"one"/"pulse.csv")[0]
    assert pulse["spatial_verified"]=="False" and json.loads(pulse["mesh_change"])["residual_ne"]==.0204
    data = payload(tmp/"one")["pulses"]
    assert data["rows"][0]["spatial_verified"] is False
    assert [r["size_mm"] for r in data["spatial_diagnosis"]["rows"]]==[6.,4.5,3.375]


PHASE_E = ("operating_map_linear.csv","operating_map_frozen.csv","operating_map_coupled.csv","cw_em_isolation.csv",
           "h2_limit_diagnosis.csv","gas_qualification_matrix.csv")


def test_older_records_without_optional_sections(tmp_path):
    archive = report(records(tmp_path/"records",optional=False),tmp_path/"old")
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
    assert not {n for n in names if n.startswith("maxwell_") or n in ("phase7_afterglow.csv","pulse_spatial_diagnosis.csv")}
    assert not names&set(PHASE_E)
    data = payload(tmp_path/"old")
    assert "maxwell_frozen_legacy" not in data["waves"] and "afterglow_benchmark" not in data["pulses"]
    assert "operating_map" not in data["waves"] and "cw_em_isolation" not in data["pulses"]
    assert "h2_limit_diagnosis" not in data["gas"] and "gas_qualification_matrix" not in data["gas"]
    assert data["pulses"]["rows"][0]["spatial_verified"] is False


def test_legacy_maxwell_keys_are_renamed(tmp_path):
    """Records written before the relabel use maxwell_frozen / maxwell_coupled (both frozen background)."""
    old = report(records(tmp_path/"legacy",legacy=True,phase_e=False),tmp_path/"legacy-out")
    new = report(records(tmp_path/"current",phase_e=False),tmp_path/"current-out")
    with zipfile.ZipFile(old) as z:
        names = set(z.namelist())
    assert {"maxwell_frozen_legacy.csv","maxwell_frozen_revised.csv"}<=names
    assert "maxwell_frozen.csv" not in names and "maxwell_coupled.csv" not in names
    assert not names&set(PHASE_E)
    waves = payload(tmp_path/"legacy-out")["waves"]
    assert "maxwell_coupled" not in waves and "maxwell_frozen" not in waves
    assert {r["solver_variant"] for r in waves["maxwell_frozen_revised"]}=={"frozen_revised"}
    for name in ("maxwell_frozen_legacy","maxwell_frozen_revised"):
        assert (tmp_path/"legacy-out"/(name+".csv")).read_bytes()==(tmp_path/"current-out"/(name+".csv")).read_bytes()
    # Legacy and current records with the same content give the same archive.
    assert hashlib.sha256(old.read_bytes()).digest()==hashlib.sha256(new.read_bytes()).digest()


def test_phase_e_present_without_legacy_maxwell(tmp_path):
    src = records(tmp_path/"records",optional=False,phase_e=True)
    archive = report(src,tmp_path/"e")
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
    assert set(PHASE_E)<=names and not {n for n in names if n.startswith("maxwell_")}
    assert archive.read_bytes()==report(src,tmp_path/"e2").read_bytes()
