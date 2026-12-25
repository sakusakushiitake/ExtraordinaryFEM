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


def records(folder: Path, *, optional=True):
    waves = {k:[] for k in ("axis","feedback","tracers","kinetic","layer","harmonics","spatial","initial_grid",
                            "controls","spectra","ion_grids","resolution")}
    waves.update(schema="phase6-v2",ions=dict(rows=[],assumptions={}),experimentally_validated=False,
                 recommendation_eligible=False)
    pulse = dict(case="mesh3375_fine",steps=64,spatial_verified=False,
                 mesh_change=dict(ion_flux=-.0463,residual_ne=.0204),profile_l2=dict(ion_flux=.049))
    pulses = dict(schema="phase7-v2",rows=[pulse],failures=[],wafer={},experimentally_validated=False,
                  recommendation_eligible=False,profiles={"mesh3375_fine":dict(time_us=[0.,1.],ne=[1.,2.])})
    if optional:
        waves["maxwell_frozen"] = [maxwell_row(0),*(maxwell_row(i+1,r) for i,r in enumerate(REASONS))]
        waves["maxwell_coupled"] = [maxwell_row(0),maxwell_row(1,"line_search")]
        waves["maxwell_diag"] = dict(
            rows=[diag_row(status="converged",field_scale=.75,incident_W=281.25,true_linear_residual=8.5e-4,
                           discarded_harmonics=7.4e-4,newton_trace=[dict(step=0,residual=.6,trials=1,admissible_trials=1)]),
                  diag_row(status="iteration_limit",time_budget_exhausted=True,true_linear_residual=None,
                           discarded_harmonics=None,density_trace=[dict(min_density_ratio=.23)])],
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
        for member in ("maxwell_frozen.csv","maxwell_coupled.csv","maxwell_diag.csv","maxwell_krylov.csv",
                       "phase7_afterglow.csv","pulse_spatial_diagnosis.csv"):
            assert member in names


def test_failed_maxwell_rows_are_kept(built):
    tmp,_,_ = built
    frozen = table(tmp/"one"/"maxwell_frozen.csv")
    assert len(frozen)==5 and [r["reason"] for r in frozen[1:]]==list(REASONS)
    assert all(r["recommendation_eligible"]=="False" for r in frozen)
    assert all(r["status"]=="failed" and r["min_density_ratio"]=="" for r in frozen[1:])
    assert frozen[0]["min_density_ratio"]=="0.64" and json.loads(frozen[0]["min_density_rz"])==[.0004,.13]
    assert len(table(tmp/"one"/"maxwell_coupled.csv"))==2
    diag = table(tmp/"one"/"maxwell_diag.csv")
    assert [r["status"] for r in diag]==["converged","iteration_limit"]
    assert diag[1]["time_budget_exhausted"]=="True" and diag[1]["true_linear_residual"]==""
    assert diag[0]["discarded_harmonics"]=="0.00074" and diag[0]["true_linear_residual"]=="0.00085"
    assert table(tmp/"one"/"maxwell_krylov.csv")[0]["comparison"]=="krylov_comparison"
    waves = payload(tmp/"one")["waves"]
    assert [r.get("reason") for r in waves["maxwell_frozen"]]==[None,*REASONS]
    assert waves["maxwell_diag"]["rows"][1]["time_budget_exhausted"] is True
    assert not any(r["recommendation_eligible"] for r in waves["maxwell_frozen"]+waves["maxwell_coupled"])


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


def test_older_records_without_optional_sections(tmp_path):
    archive = report(records(tmp_path/"records",optional=False),tmp_path/"old")
    with zipfile.ZipFile(archive) as z:
        names = set(z.namelist())
    assert not {n for n in names if n.startswith("maxwell_") or n in ("phase7_afterglow.csv","pulse_spatial_diagnosis.csv")}
    data = payload(tmp_path/"old")
    assert "maxwell_frozen" not in data["waves"] and "afterglow_benchmark" not in data["pulses"]
    assert data["pulses"]["rows"][0]["spatial_verified"] is False
