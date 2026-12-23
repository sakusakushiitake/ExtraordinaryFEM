"""Assemble compact evidence records and a self-contained offline report from completed runs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import json
import re
import zipfile


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def subset(d,keys):
    return {k:d[k] for k in keys.split() if k in d}


def compact(obj):
    if isinstance(obj,dict):
        return {k:compact(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [compact(v) for v in obj]
    if isinstance(obj,float):
        return float(f"{obj:.8g}")
    return obj


def phase6(root):
    waves = read(root/"waves/waves.json")
    harmonics=read(root/"harmonics.json")
    if len({(r["name"],r["harmonics"]) for r in harmonics})!=26:
        raise ValueError("Missing harmonic orders")
    rows = []
    for sample in waves["cases"]:
        row = subset(sample,"name numerically_verified checks comparison")
        row["drive_v_m"] = sample["input"]["drive_v_m"]
        for k in ("linear","balance","time"):
            value = sample["methods"][k]
            row[k] = subset(value,"converged reason absorbed_w_m2 min_stretch full_residual power_error cycles")
            if k=="balance" and value["converged"]:
                row["spectrum"] = value["harmonics"]
        rows.append(row)
    kinetic = []
    for folder in ("kinetic","kinetic-fine","wider"):
        for row in read(root/folder/"kinetic.json")["rows"]:
            kinetic.append(subset(row,"case nx nv vmax cycles converged verified warnings error input_w_m2 "
                                 "bath_w_m2 velocity_tail power_error particle_error power_grid_error"))
    area = read(root/"axis/axis.json")
    axis = [subset(r,"level harmonics field_scale converged reason gas_nodes carrier_W absorbed_W "
                   "projection_error charge_error continuity_residual peak_modulation power_error "
                   "discarded_harmonics warnings") for r in area]
    feedback = read(root/"updated/feedback.json")
    if len(feedback)!=8 or any(r.get("recommendation_eligible") for r in feedback):
        raise ValueError("Missing or ineligible feedback records")
    controls = read(root/"updated/controls.json")
    spatial = read(root/"continued/mesh.json")
    initial_grid = read(root/"spatial/mesh.json")
    if len({(r["power"],r["size_m"]) for r in spatial})!=12:
        raise ValueError("Incomplete nonlinear grid study")
    spectra = read(root/"spectra.json")
    key=lambda r:(r["power"],r.get("branch","refined"),r.get("size_m",.005))
    coupled=[r for r in [*feedback,*spatial] if r["converged"] and r["conservation"]]
    if ({key(r) for r in coupled}!={key(r) for r in spectra} or len(coupled)!=len(spectra)):
        raise ValueError("Missing or duplicate harmonic replays")
    replay={key(r):r for r in spectra}
    for r in coupled:
        audit=replay[key(r)]
        if abs(sum(audit["drag_W"])/r["power"]-1.)>1.e-5:
            raise ValueError("Harmonic work does not match the setpoint")
        r.update(subset(audit,"nodes nonlinear_heat_shift nonlinear_coarse_fraction source"))
        r["pressure_resolved"]=max(r["nonlinear_coarse_fraction"],r["pressure_coarse_fraction"])<=.01
    resolution=[]
    for priority,file in ((False,"resolution.json"),(True,"resolution-priority.json")):
        for study in read(root/file):
            if priority!=study["focus"] or study["source"] not in {q["source"] for q in spectra}:
                raise ValueError("Mismatched carrier refinement source")
            resolution.append(study)
    for c in controls:
        c.pop("feedback")
        c["controls"] = {k:subset(v,"converged conservation relative error reason")
                         for k,v in c["controls"].items()}
    gas = read(root/"arn/arn.json")
    tracers = []
    for r in gas["rows"]:
        data = subset(r,"template pressure_Pa N2 error warnings")
        if "cases" in r:
            ref = r["cases"]["reference"]
            data.update(critical=ref["critical_arn2_association_m6_s"], ar2=ref["wafer_ion_ratio"]["Ar2_plus"],
                        dr=ref["electron_dr_ratio"], inventory=ref["charge_inventory_ratio"],
                        transport_verified=all(s["transport_verified"] for s in r["cases"].values()))
            data["assumed"] = {k:s["wafer_ion_ratio"]["ArN2_plus"] for k,s in r["cases"].items()
                               if s.get("wafer_ion_ratio",{}).get("ArN2_plus") is not None}
        tracers.append(data)
    ions=read(root/"arn/feedback/feedback.json")
    if len({(r["index"],r["case"]) for r in ions["rows"]})!=96:
        raise ValueError("Incomplete coupled-ion study")
    for r in ions["rows"]:
        prior=gas["rows"][r["index"]]
        if r.get("parent") and prior["source"]["solution_id"]!=r["parent"]:
            raise ValueError("Mismatched five-ion background")
        if bool(r.get("metrics"))!=bool(r.get("converged") and r.get("conservation")):
            raise ValueError("Invalid candidate-ion certification")
    ion_grids=read(root/"arn/feedback/mesh.json")
    if len(ion_grids)!=8:
        raise ValueError("Incomplete spatial controls for eight-ion transport")
    tail = read(root/"tail-native.json")
    if len(rows)!=9 or len(kinetic)!=24 or len(axis)!=40 or len(tracers)!=12 or len(tail["chamber"])!=6:
        raise ValueError("Missing Phase 6 cases")
    return dict(schema="phase6-v2",source=waves["source"],source_warnings=waves["source_warnings"],
                location=waves["location"],layer=rows,harmonics=harmonics,kinetic=kinetic,axis=axis,
                feedback=feedback,controls=controls,spatial=spatial,initial_grid=initial_grid,
                spectra=spectra,resolution=resolution,ions=ions,ion_grids=ion_grids,
                tracers=tracers,scenarios=gas["scenarios"],
                tail=subset(tail,"score chamber_score chamber"),
                experimentally_validated=False,recommendation_eligible=False)


def phase7(root):
    from extraordinaryfem import Pulse, Result
    from extraordinaryfem.pulse import response_times
    rows,curves,wafer = [],{},{}
    failures=[]
    additional=[f"periodic/{k}-{s}" for k in ("fast","ramps","unbiased","vibrational","nonlinear")
                for s in ("settling","fine","check1","check2","check3","check4")]
    for name in ("constant","unbiased","vibrational","nonlinear","refined/fast","refined/ramps",
                 "refined/shallow","refined/slow","continued/settling","continued/fine",
                 "spatial6/settling","spatial6/fine","spatial45/settling","spatial45/fine",
                 "spatial3375/settling","spatial3375/fine",*additional):
        path = root/(name+".json")
        if not path.exists() and name.startswith(("spatial","periodic/")):
            continue
        data = read(path)
        if "error" in data:
            if name.startswith(("spatial","periodic/")):
                failures.append(dict(path=name,**data))
                continue
            raise ValueError(f"Unresolved failed case {name}")
        r = Result.load(path.with_suffix(".h5"))
        if not r.convergence["converged"] or not r.assessment["conservation_passed"]:
            raise ValueError(f"Invalid final pulse step {name}")
        meta = r.metadata["pulse"]
        row = subset(data,"case settings cycle_error grid_change grid periodic steps mean_power mean_ne "
                     "mean_absorbed_W mean_ion_flux residual_ne initial_ne cycles electron_storage_error "
                     "peak_energy_error peak_particle_error warnings parent solution")
        if data.get("solution") and data["solution"]!=r.solution_id():
            raise ValueError(f"Pulse HDF5 does not match {name}")
        cw = data.get("continuous",{}).get("values",{})
        for k in ("ne","absorbed","ion_flux","N_flux","Te_mean"):
            row["cw_"+k]=cw.get(k)
        row.update(subset(data,"mesh_change profile_l2 spatial_verified grid_source nodes charge_blocks_reused charge_factorizations"))
        if name.startswith("spatial"):
            row["case"]="mesh"+name.split("/")[0][7:]+"_"+data["case"]
        row.update(nodes=len(r.mesh.points),charge_blocks_reused=meta.get("charge_blocks_reused"),
                   charge_factorizations=meta.get("charge_factorizations"),coarse_periodic=meta.get("coarse_periodic"),
                   pressure_Pa=r.model.parameters.pressure,wave_response=meta.get("wave_response",r.model.parameters.wave_response))
        row["cycle_changes"]=[c["change"] for c in meta["cycles"]]
        if "coarse_cycles" in meta:
            row.update(coarse_cycle_changes=[c["change"] for c in meta["coarse_cycles"]],
                       coarse_steps=meta["coarse_steps"])
        replay=root/"replay"/(name.replace("/","-")+".json")
        if row["coarse_periodic"] is None and replay.exists():
            other=read(replay)
            check=Result.load(replay.with_suffix(".h5"))
            if (other["fine"]!=r.solution_id() or other["coarse"]!=check.solution_id()
                    or not other["conservation"] or not check.assessment["conservation_passed"]
                    or len(other["cycles"])!=row["cycles"] or other["grid_difference"]>1.e-5):
                raise ValueError(f"Unconfirmed coarse grid replay {name}")
            row.update(coarse_periodic=other["periodic"],coarse_steps=other["steps"],
                       coarse_cycle_changes=[c["change"] for c in other["cycles"]],
                       coarse_replay=other["coarse"],replay_error=other["grid_difference"])
        if row["grid"] and row["periodic"] and name!="constant":
            if (not row["coarse_periodic"] or any(len(seq)<3 or max(seq[-3:])>=.01
                    for seq in (row["cycle_changes"],row["coarse_cycle_changes"]))):
                raise ValueError(f"Require periodicity on both time grids {name}")
        row.update(response_times(Pulse(**data["settings"]),r.series["pulse_time_s"],r.series["pulse_ne"],
                                  meta["initial"]["ne"]))
        row["mesh_size_m"]=r.model.mesh.size
        row["mean_N_flux"]=meta["last_cycle_mean"]["N_flux"]
        row["mean_Te"]=meta["last_cycle_mean"]["Te_mean"]
        row["peak_absorbed_W"]=float(r.series["pulse_absorbed"][r.series["pulse_cycle"]==data["cycles"]].max())
        row.update(bias_mode=r.model.parameters.bias_mode,bias_power_W=r.stats.get("bias_power"),
                   power_reference=meta["reference"],solution_id=r.solution_id(),fall10_s=meta["fall10_s"],
                   rise90_s=meta["rise90_s"],energy_J=r.stats["pulse_absorbed_J"])
        rows.append(row)
        n = r.series["pulse_cycle"] == data["cycles"]
        series = {k:r.series["pulse_"+k][n].tolist() for k in (
            "time_s","power_W","absorbed","ne","Te_mean","N_flux_mean","ion_flux_mean","Ar_meta","N2_A")}
        period = 1./data["settings"]["frequency"]
        series["time_us"] = [1e6*(t-period*(data["cycles"]-1)) for t in series.pop("time_s")]
        grid_case=name=="continued/fine" or name.startswith("spatial") and name.endswith("/fine")
        if grid_case or name=="refined/shallow":
            coarse=r.pulse_kinetics(substeps=2)
            fine=r.pulse_kinetics(substeps=4)
            if not coarse["balances_passed"] or not fine["balances_passed"]:
                raise ValueError("0D charge or elemental imbalance")
            row.update(reactor_mean_ne=fine["mean_ne_m3"],reactor_errors=fine["inventory_errors"],
                       reactor_grid_error=abs(coarse["mean_ne_m3"]/fine["mean_ne_m3"]-1.))
            series["reactor_ne"]=fine["series"]["e"]
        if grid_case:
            wafer[row["case"]] = dict(radius_mm=(r.series["r"]*1000.).tolist(),
                ion_flux=r.series["pulse_avg_ion_flux"].tolist(),N_flux=r.series["pulse_avg_N_flux"].tolist())
        curves[row["case"]] = series
    return dict(schema="phase7-v2",rows=rows,failures=failures,wafer=wafer,
                experimentally_validated=False,recommendation_eligible=False),curves


def phase8(root):
    data = read(root/"mixtures.json")
    branches = read(root/"incident.json")
    data["incident_seeds"] = [dict(x=r.get("input",{}).get("gas",{}).get("N2",r.get("N2")),
        **subset(r,"initial_ne converged power_error charge_error error"),
        **(subset(r,"ne_m3 Te_eV") if r["converged"] else {})) for r in branches]
    if len(data["swarm"])!=24 or len(data["global_He"])!=12 or len(branches)!=20:
        raise ValueError("Missing gas cases")
    data.update(schema="phase8-mixtures-v3",discharges={},rotation_check={})
    measured=read(root/"swarm-refined-pairs.json")
    coarse=read(root/"swarm-uniform.json")
    if measured["pdf_sha256"]!=coarse["pdf_sha256"] or len(measured["panels"])!=7:
        raise ValueError("Mismatched experimental series")
    for a,b in zip(measured["panels"],coarse["panels"],strict=True):
        if a["panel"]!=b["panel"]:raise ValueError("Mismatched reference panels")
        a["uniform"]=subset(b,"count stable median_abs_relative max_grid_change")
        for q,t in zip(a["points"],b["points"],strict=True):
            if (q["field_Td"],q["measurement"],q["series"])!=(t["field_Td"],t["measurement"],t["series"]):
                raise ValueError("Mismatched measurement")
            q.update(uniform_prediction=t.get("prediction"),uniform_grid_change=t.get("grid_change"))
    data["measurements"]=measured
    data["retuned"]=read(root/"drive/power.json")["rows"]
    data["hot"]=read(root/"drive/hot/cutoff.json")["rows"]
    data["rich"]=read(root/"rich/pressure.json")["rows"]
    if len({e["case"] for e in data["hot"]})!=9:
        raise ValueError("Missing high-energy controls")
    for row in data["hot"]+data["rich"]:
        if bool(row.get("metrics"))!=row["converged"]:
            raise ValueError("Unconfirmed hydrogen result used as a prediction")
    data["limits"]=read(root/"limits.json")
    if {r["gas"] for r in data["limits"] if r["verified"]}!={"O2","H2"}:
        raise ValueError("Missing or failed pure-gas comparison")
    if len({r["template"] for r in data["retuned"]})!=6:
        raise ValueError("Missing matching comparisons")
    for folder,path,template,expected in (
        ("helium-nitrogen","nitrogen","swp_he_n2",17),("oxygen","oxygen","swp_ar_o2",19),
        ("helium-oxygen","oxygen","swp_he_o2",19),
        ("argon-hydrogen-averaged","hydrogen","swp_ar_h2",14),
        ("helium-hydrogen-averaged","hydrogen","swp_he_h2",15)):
        collection=read(root/folder/(path+".json"))
        rows=collection["rows"]
        if len({r["case"] for r in rows})!=expected:
            raise ValueError(f"Incomplete {template} study, {len(rows)} rows")
        summary=[]
        if "collisions" in collection:
            data["rotation_check"][template]=collection["collisions"]
        for r in rows:
            q=subset(r,"case parent requested_parent options error nodes solution_id iterations converged warnings "
                      "element_error element_local_error energy_error combined_energy_error species_error current_error "
                      "charge_error gas_energy_error em_error witness_checks witness_error worst_power_error residual "
                      "pressure_coarse_fraction wave_modulation_max reconstruction heat_error metrics relative "
                      "profile_l2 grid_verified negative_balance_error")
            q["inputs"]=subset(r["parameters"],"gas microwave_reference microwave_power pressure energy_cells "
                               "he_penning wall_h_recombination he_h2_penning_fraction")
            q["inputs"]["size_m"]=r["options"].get("size",.008)
            if q["converged"]:
                if not r["assessment"]["conservation_passed"] or r["assessment"]["recommendation_eligible"]:
                    raise ValueError(f"Invalid certification {template}/{r['case']}")
                if not q.get("metrics"):
                    raise ValueError("No metrics for a valid gas case")
            elif q.get("metrics"):
                raise ValueError("Do not use unconverged metrics")
            summary.append(q)
        data["discharges"][template]=summary
    return data


def phase9(root):
    exposure=read(root/"verified/ammonia.json")
    silane=read(root/"r1/verified/results.json")
    if len({(r["feed"],r["case"],r["energy_grid"]) for r in exposure["rows"]})!=50:
        raise ValueError("Missing NHx cases")
    expected=set("base seed qssa energy960 energy1920 grid6 grid45 incident pressure poles five twenty zero matched "
                 "zero6 zero45 zero45cold trace45 grid3375 zero3375 grid4 zero4 grid5 zero5".split())
    if {r["case"] for r in silane["rows"]}!=expected or len(silane["rows"])!=len(expected):
        raise ValueError("Missing R1 microwave cases")
    for r in silane["rows"]:
        r["parameters"]=subset(r.pop("model"),"pressure gas microwave_power microwave_reference matching "
            "chemistry_profile energy_cells h2_plus_model wave_pressure pressure_poles")
        if r.get("deposition_prediction") or bool(r.get("metrics"))!=r["converged"]:
            raise ValueError("Uncertified process result")
    return dict(schema="phase9-v1",ammonia=exposure["rows"],silane=silane["rows"],deposition_prediction=False,
                experimentally_validated=False,recommendation_eligible=False)


def phase10(root):
    from extraordinaryfem import Result
    argon = read(root/"argon/results.json")["rows"]
    fields = read(root/"fields/orders.json")["cases"]
    expected = {f"p{p}-L{i}" for p in (100,150,200) for i in range(3)}
    for batch in (argon,fields):
        if len(batch)!=len(expected) or {r["case"] for r in batch}!=expected:
            raise ValueError("Incomplete pure Ar comparison")
    for row in argon:
        field=next(t for t in fields if t["case"]==row["case"])
        if (field["solution_id"]!=row["newton"]["solution_id"] or row["mesh"]!=field["mesh"]
                or not row["newton"]["converged"] or field["native_heat_L2"]>1.e-6
                or abs(field["native_coil_change"])>1.e-6):
            raise ValueError("Unverified conductivity in the frozen TE check")
        for method in ("anderson","restart","newton"):
            solve=row[method]
            if solve["converged"]!=bool(solve.get("metrics")):
                raise ValueError("Unverified Ar metrics")
            if solve["converged"]:
                result=Result.load(root/"argon"/(row["case"]+"-"+method+".h5"))
                if (result.solution_id()!=solve["solution_id"] or not result.assessment["numerical_converged"]
                        or not result.assessment["conservation_passed"]):
                    raise ValueError("Different or unbalanced Ar solution")
                if method!="newton":
                    solve["em_fraction"]=result.stats["seconds_maxwell"]/result.stats["core_seconds"]
    return dict(schema="phase10-v1",argon=argon,fields=fields,experimentally_validated=False,
                recommendation_eligible=False)


def write_csv(folder, name, rows):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",name):
        raise ValueError("Invalid report member")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (folder/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        table = csv.DictWriter(f,fieldnames=keys)
        table.writeheader()
        for r in rows:
            table.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path,help="Run root, or the folder of summary records when using --from-records")
    parser.add_argument("out",type=Path)
    parser.add_argument("--records",type=Path)
    parser.add_argument("--from-records",action="store_true",help="Recreate the report using only the Python standard library")
    parser.add_argument("--zip",type=Path,help="Optional portable copy of the HTML and its CSV exports")
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    if args.from_records:
        if args.records:
            parser.error("Select --from-records or --records, not both")
        waves,pulses,gas,process,solvers=(read(args.runs/f"phase{i}_summary.json") for i in (6,7,8,9,10))
        series=pulses.pop("profiles")
    else:
        waves = phase6(args.runs/"phase6")
        pulses,series = phase7(args.runs/"phase7")
        gas = phase8(args.runs/"phase8")
        process = phase9(args.runs/"phase9")
        solvers = phase10(args.runs/"phase10")
    waves,pulses,gas,series,process,solvers=map(compact,(waves,pulses,gas,series,process,solvers))
    if len(pulses["rows"])!=len(series) or set(series)!={r["case"] for r in pulses["rows"]}:
        raise ValueError("Inconsistent pulse profiles")
    for record in series.values():
        if not record.get("time_us") or len({len(x) for x in record.values()})!=1:
            raise ValueError("Invalid time history")
    if args.records:
        args.records.mkdir(parents=True,exist_ok=True)
        for i,info in enumerate((waves,pulses|dict(profiles=series),gas,process,solvers),6):
            raw = json.dumps(info,ensure_ascii=False,allow_nan=False,separators=(",",":"))
            (args.records/f"phase{i}_summary.json").write_text(raw.replace("},{","},\n{")+"\n",encoding="utf-8")
    keys=("axis","feedback","tracers","kinetic","layer","harmonics","spatial","initial_grid","controls","spectra","ion_grids")
    for key in keys:
        write_csv(args.out,key,waves[key])
    write_csv(args.out,"pulse",pulses["rows"])
    write_csv(args.out,"pulse_wafer",[dict(case=k,**dict(zip(record,x)))
        for k,record in pulses["wafer"].items() for x in zip(*record.values(),strict=True)])
    if pulses["failures"]:
        write_csv(args.out,"pulse_failures",pulses["failures"])
    write_csv(args.out,"mixtures",gas["swarm"])
    write_csv(args.out,"helium",gas["global_He"])
    write_csv(args.out,"seeds",gas["incident_seeds"])
    write_csv(args.out,"matching",gas["retuned"])
    write_csv(args.out,"limits",gas["limits"])
    for k in ("hot","rich"):
        write_csv(args.out,k,[{key:v for key,v in r.items() if key not in ("metrics","assessment")}|r.get("metrics",{})
                              for r in gas[k]])
    for k in ("ammonia","silane"):
        write_csv(args.out,k,[{key:v for key,v in r.items() if key not in ("density_m3","history","metrics")}|
                              r.get("density_m3",{})|r.get("metrics",{}) for r in process[k]])
    write_csv(args.out,"nhx_history",[dict(feed=r["feed"],energy_grid=r["energy_grid"],time_s=sample["time_s"],
        coverage=sample["coverage"],**sample["density_m3"]) for r in process["ammonia"] for sample in r.get("history",[])])
    write_csv(args.out,"ions",[r|{"assumptions":waves["ions"]["assumptions"][r["case"]]} for r in waves["ions"]["rows"]])
    write_csv(args.out,"resolution",[subset(d,"transport_size_m source budget focus")|row
        for d in waves["resolution"] for row in d["rows"]])
    write_csv(args.out,"radial",[subset(d,"transport_size_m focus")|dict(zip(d["profile"],v))
        for d in waves["resolution"] for v in zip(*d["profile"].values(),strict=True)])
    write_csv(args.out,"measurements",[subset(panel,"gas panel quantity comparison max_ev grid_bins")|q
        for panel in gas["measurements"]["panels"] for q in panel["points"]])
    for template,rows in gas["discharges"].items():
        write_csv(args.out,template,[{k:v for k,v in r.items() if k!="metrics"}|r.get("metrics",{}) for r in rows])
    for name,record in series.items():
        write_csv(args.out,"time-"+name,[dict(zip(record,x)) for x in zip(*record.values())])
    write_csv(args.out,"argon",[subset(case,"case pressure_mTorr size_m gas_nodes power_W threads")|
        dict(method=method)|{k:v for k,v in case[method].items() if k not in ("metrics","trace")}|
        case[method].get("metrics",{}) for case in solvers["argon"] for method in ("anderson","restart","newton")])
    write_csv(args.out,"newton",[dict(case=t["case"])|item for t in solvers["argon"] for item in t["newton"]["trace"]])
    write_csv(args.out,"orders",[subset(t,"case pressure_mTorr size_m native_heat_L2 native_coil_change")|item
                                for t in solvers["fields"] for item in t["rows"]])
    view = dict(waves=waves,pulses=pulses,series=series,gas=gas,process=process,solvers=solvers)
    html = Path(__file__).with_name("response_report.html").read_text(encoding="utf-8")
    raw = json.dumps(view,ensure_ascii=False,allow_nan=False,separators=(",",":"))
    (args.out/"index.html").write_text(html.replace("/*DATA*/{}",raw.replace("<",r"\u003c")),encoding="utf-8")
    if args.zip:
        members=[*keys,"pulse","pulse_wafer","mixtures","helium","seeds","matching","limits","ions","resolution","radial",
                  "measurements","hot","rich","ammonia","silane","nhx_history","argon","newton","orders",
                 *gas["discharges"],*("time-"+n for n in series)]
        if pulses["failures"]:members.append("pulse_failures")
        args.zip.parent.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(args.zip,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ["index.html",*(n+".csv" for n in members)]:
                archive.write(args.out/name,name)
    print("Saved", args.out, len(pulses["rows"]), "pulse cases")


if __name__=="__main__":
    main()
