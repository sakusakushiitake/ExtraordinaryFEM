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


# Fixed timestamp and attributes keep repeated archives byte-identical.
ZIP_DATE = (2026,1,1,0,0,0)
ZIP_MODE = 0o100644 << 16
AFTERGLOW_LABEL = ("2.45 GHz quartz-tube Ar afterglow benchmark (Carbone et al., 2015) "
                   "\u2014 NOT a 915 MHz SWP validation")
MAXWELL_KEYS = ("template size_mm nodes harmonics field_scale incident_W status converged reason iterations residual "
                "time_budget_exhausted linear_W linear_outgoing_W absorbed_W outgoing_W harmonic_outgoing_W passive_loss_W "
                "power_error em_balance_error charge_error continuity_residual relative_absorption redistributed "
                "coarse_fraction carrier_coarse_fraction peak_modulation peak_dc_fraction rectified_voltage_span_V "
                "min_density_ratio min_density_rz discarded_harmonics true_linear_residual newton_steps warnings "
                "source_warnings initialization solution_id")
DIAG_KEYS = ("background order field_scale incident_W width gmres_maxiter continued linear_seed_scale steps status reason "
             "accepted_steps seed_min_density_ratio accepted_min_density_ratio rejected_min_density_ratio "
             "min_density_observation dense_min_density_ratio dense_phases timeout_detail "
             "time_budget_exhausted min_density_ratio min_density_phase min_density_cell min_density_rz "
             "discarded_harmonics true_linear_residual")
STEP_KEYS = ("step residual norm true_linear_residual linear_residual krylov linear_flag weight "
             "min_density_ratio min_density_phase")


# Both harmonic Maxwell sweeps (maxwell/fixed.json and maxwell/driven.json)
# solve on a frozen electron background; neither couples back to transport.
# Older summary records used the keys on the right.
MAXWELL_VARIANTS = (("maxwell_frozen_legacy","maxwell/fixed.json","frozen_legacy","maxwell_frozen"),
                    ("maxwell_frozen_revised","maxwell/driven.json","frozen_revised","maxwell_coupled"))


def maxwell_rows(record, variant=None):
    """Keep every harmonic Maxwell row, including failed ones, without per-harmonic tables."""
    if record.get("recommendation_eligible"):
        raise ValueError("Maxwell harmonic records cannot be recommendation eligible")
    rows = []
    for r in record["rows"]:
        q = subset(r,MAXWELL_KEYS)
        q.setdefault("status","converged" if r.get("converged") else "failed")
        if r.get("spectrum"):
            q["harmonic_drag_W"] = [s.get("drag_W") for s in r["spectrum"]]
        if variant:
            q.update(solver_variant=variant,electron_background="frozen")
        q["recommendation_eligible"] = False
        rows.append(q)
    return rows


def legacy_maxwell(waves):
    """Rename Maxwell sections of older records in place of the old keys.

    Both variants use a frozen background. Key order is kept so that legacy
    and current records with the same content give identical reports.
    """
    renamed = {old:(key,variant) for key,_,variant,old in MAXWELL_VARIANTS}
    out = {}
    for k,v in waves.items():
        if k in renamed:
            key,variant = renamed[k]
            if key not in waves:
                out[key] = [r|dict(solver_variant=variant,electron_background="frozen") for r in v]
        else:
            out[k] = v
    return out


def newton_summary(trace):
    out = []
    for step in trace:
        q = subset(step,STEP_KEYS)
        trials = step.get("trials",[])
        q.update(trials=len(trials),admissible_trials=sum(bool(t.get("admissible")) for t in trials))
        out.append(q)
    return out


def diag_rows(rows, comparison=None):
    out = []
    for r in rows:
        q = (dict(comparison=comparison) if comparison else {})|subset(r,DIAG_KEYS)
        if "newton_trace" in r:
            q["newton_trace"] = newton_summary(r["newton_trace"])
        if "density_trace" in r:
            q["density_trace"] = [subset(d,"min_density_ratio min_density_phase min_density_cell")
                                  for d in r["density_trace"]]
        q["recommendation_eligible"] = False
        out.append(q)
    return out


def maxwell_diag(record):
    if record.get("recommendation_eligible"):
        raise ValueError("Maxwell diagnostics cannot be recommendation eligible")
    return dict(rows=diag_rows(record["rows"]),
                krylov=diag_rows(record.get("krylov_comparison",[]),"krylov_comparison")
                + diag_rows(record.get("first_correction",[]),"first_correction"),
                seconds=record.get("seconds"),recommendation_eligible=False)


def flat_diag(r):
    """CSV form of a diagnostic row: scalar fields plus a compact trace digest.

    ``accepted_steps`` counts accepted Newton corrections. The trace also
    holds the initial state (step 0), so its length is reported separately.
    """
    q = {k:v for k,v in r.items() if k not in ("newton_trace","density_trace")}
    trace = r.get("newton_trace") or []
    if q.get("accepted_steps") is None and trace:
        q["accepted_steps"] = sum(1 for s in trace if (s.get("step") or 0)>0)
    q["trace_entries"] = len(trace)
    q["newton_residuals"] = [s.get("residual") for s in trace]
    q["step_true_linear_residuals"] = [s.get("true_linear_residual") for s in trace]
    if r.get("density_trace"):
        q["density_trace_ratios"] = [d.get("min_density_ratio") for d in r["density_trace"]]
    return q


def afterglow(record):
    """Carbone et al. (2015) afterglow decay: a 2.45 GHz quartz-tube benchmark, not an SWP validation."""
    if record.get("recommendation_eligible") or record.get("experimentally_validated"):
        raise ValueError("Afterglow benchmark cannot certify the SWP model")
    meta = subset(record,"schema source pdf sha256 figure rate_source radius_m carrier_Hz pulse_Hz duty gas "
                  "gas_temperature_source location density_absolute_accuracy_bound relative_uncertainty_estimate "
                  "digitization_half_pt initial assumptions omissions measurements")
    groups = dict(measured_Te=[],predicted_Te=[])
    for r in record["rows"]:
        mode = "predicted_Te" if r["predict_temperature"] else "measured_Te"
        if mode=="measured_Te" and r.get("temperature_error") is not None:
            raise ValueError("Measured electron temperature cannot be scored as a prediction")
        q = dict(te_mode=mode)|subset(r,"case mbar Tg_K predict_temperature verified particle_error energy_error "
                                      "time_change grid_change initial_molecular_fraction gas_density_m3 conversion_s "
                                      "density_error temperature_error")
        q["series"] = subset(r,"time_us ne Te")
        groups[mode].append(q)
    return meta|groups|dict(benchmark=AFTERGLOW_LABEL,swp_validation=False,
                            experimentally_validated=False,recommendation_eligible=False)


def afterglow_csv(bench):
    common = subset(bench,"source radius_m carrier_Hz")|dict(benchmark=bench["benchmark"])
    rows = []
    for mode in ("measured_Te","predicted_Te"):
        for r in bench.get(mode,[]):
            q = {k:v for k,v in r.items() if k not in ("series","density_error","temperature_error")}
            q["te_mode"] = mode
            for k in ("density_error","temperature_error"):
                for m,v in (r.get(k) or {}).items():
                    q[k+"_"+m] = v
            rows.append(q|common|subset(bench,"assumptions omissions")|dict(swp_validation=False))
    return rows


def spatial_csv(diag):
    rows = []
    for r in diag["rows"]:
        for mode in ("pulse","cw"):
            d = r.get(mode)
            if not d:
                continue
            points = d.get("band_percentage_points") or [None]*len(d["bands"])
            for band,change in zip(d["bands"],points,strict=True):
                lo,hi = band["mm"]
                rows.append(dict(size_mm=r["size_mm"],mode=mode,band=f"{lo:g}-{hi:g} mm",band_lo_mm=lo,band_hi_mm=hi)
                            |{k:v for k,v in band.items() if k!="mm"}|dict(band_percentage_points=change))
            rows.append(dict(size_mm=r["size_mm"],mode=mode,band=f"total r<={1000*d['reporting_radius_m']:g} mm",
                             band_lo_mm=0.,band_hi_mm=1000*d["reporting_radius_m"])
                        |subset(d,"saved reconstructed relative_error reporting_radius_m change_pct"))
    return rows


def uncertified(record, name):
    """Phase E diagnostics are research records: never validated or eligible."""
    if record.get("recommendation_eligible") or record.get("experimentally_validated"):
        raise ValueError(f"{name} cannot be validated or recommendation eligible")
    return record|dict(experimentally_validated=False,recommendation_eligible=False)


def operating_map(record):
    """915 MHz operating map: three matched comparisons, failed rows kept."""
    record = uncertified(record,"Operating map")
    for key in ("local_to_longitudinal","longitudinal_to_nonlinear_frozen","linear_to_coupled_discharge"):
        if not isinstance(record.get(key),list):
            raise ValueError(f"Operating map lacks {key}")
    return record


def cw_em_isolation(record):
    record = uncertified(record,"CW EM isolation")
    settings = subset(record.get("settings",{}),"mode microwave_frequency microwave_power microwave_reference "
                      "pressure gas bias_mode bias_power bias_frequency energy_cells transport_model")
    return record|dict(settings=settings)


def gas_matrix(record):
    record = uncertified(record,"Gas qualification matrix")
    for f in record["families"]:
        if f.get("recommendation_eligible") or f.get("experimentally_validated"):
            raise ValueError(f"Gas family {f.get('family')} cannot be validated or eligible")
    return record


# Display names: "driven" is the revised frozen-background sweep, not a
# transport-coupled solve.
FROZEN_SOURCES = {"driven":"frozen_revised","rows":"continuation","krylov_comparison":"krylov_comparison",
                  "first_correction":"first_correction"}


def nested(prefix, d):
    return {f"{prefix}_{k}":v for k,v in (d or {}).items()}


def operating_csv(record):
    linear = [subset(r,"template size_mm background D_Q")|nested("local",r.get("local"))
              |nested("longitudinal",r.get("longitudinal")) for r in record["local_to_longitudinal"]]
    frozen = [dict(source_label=FROZEN_SOURCES.get(r.get("source"),r.get("source")))|r
              for r in record["longitudinal_to_nonlinear_frozen"]]
    coupled = [{k:v for k,v in r.items() if k not in ("linear","coupled")}|nested("linear",r.get("linear"))
               |nested("coupled",r.get("coupled")) for r in record["linear_to_coupled_discharge"]]
    return linear,frozen,coupled


def cw_em_csv(record):
    common = subset(record,"source transport_mm D_Q shift_pct observed_shift_pct attribution_ratio threshold conclusion")
    rows = []
    for r in record["rows"]:
        q = subset(r,"wave_refinements converged conservation warnings")|r.get("values",{})
        for b in r.get("bands",[]):
            q[f"ion_flux_{b['mm'][0]:g}-{b['mm'][1]:g}mm"] = b.get("ion_flux")
        rows.append(q|common|dict(experimentally_validated=False,recommendation_eligible=False))
    return rows


def h2_limit_csv(record):
    rows = []
    for r in record["rows"]:
        head = subset(r,"path diluent H2 initial_pressure_Pa pressure_Pa anderson converged conservation warnings initial")
        for i,stage in enumerate(r.get("stages",[])):
            rows.append(head|dict(stage=i)|stage|dict(conclusion=record.get("conclusion")))
    return rows


def gas_matrix_csv(record):
    rows = []
    for f in record["families"]:
        for e in f.get("evidence",[]):
            failed = sum(x.get("converged") is False or (x.get("converged") is None and x.get("verified") is False)
                         for x in e.get("rows",[]))
            rows.append(dict(family=f["family"],datasets=f.get("datasets",[]))|subset(e,"file total converged conservation_passed")
                        |dict(failed_or_unconverged_rows=failed,sensitivities=f.get("sensitivities",{}),
                              experimentally_validated=False,recommendation_eligible=False))
    return rows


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
    maxwell = {}
    for key,file,variant,_ in MAXWELL_VARIANTS:
        if (root/file).exists():
            maxwell[key] = maxwell_rows(read(root/file),variant)
    if (root/"maxwell_diag/results.json").exists():
        maxwell["maxwell_diag"] = maxwell_diag(read(root/"maxwell_diag/results.json"))
    if (root/"operating_map.json").exists():
        maxwell["operating_map"] = operating_map(read(root/"operating_map.json"))
    if len(rows)!=9 or len(kinetic)!=24 or len(axis)!=40 or len(tracers)!=12 or len(tail["chamber"])!=6:
        raise ValueError("Missing Phase 6 cases")
    return dict(schema="phase6-v2",source=waves["source"],source_warnings=waves["source_warnings"],
                location=waves["location"],layer=rows,harmonics=harmonics,kinetic=kinetic,axis=axis,
                feedback=feedback,controls=controls,spatial=spatial,initial_grid=initial_grid,
                spectra=spectra,resolution=resolution,ions=ions,ion_grids=ion_grids,
                tracers=tracers,scenarios=gas["scenarios"],
                tail=subset(tail,"score chamber_score chamber"),**maxwell,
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
    extra = {}
    if (root/"experiment/decay.json").exists():
        extra["afterglow_benchmark"] = afterglow(read(root/"experiment/decay.json"))
    if (root/"spatial_ion_flux_diagnosis.json").exists():
        diag = read(root/"spatial_ion_flux_diagnosis.json")
        if diag.get("recommendation_eligible"):
            raise ValueError("Spatial diagnosis cannot be recommendation eligible")
        extra["spatial_diagnosis"] = diag|dict(recommendation_eligible=False)
    if (root/"cw_em_isolation.json").exists():
        extra["cw_em_isolation"] = cw_em_isolation(read(root/"cw_em_isolation.json"))
    return dict(schema="phase7-v2",rows=rows,failures=failures,wafer=wafer,**extra,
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
    if (root/"h2_limit_diagnosis.json").exists():
        data["h2_limit_diagnosis"]=uncertified(read(root/"h2_limit_diagnosis.json"),"H2 limit diagnosis")
    if (root/"gas_qualification_matrix.json").exists():
        data["gas_qualification_matrix"]=gas_matrix(read(root/"gas_qualification_matrix.json"))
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
        waves=legacy_maxwell(waves)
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
    optional = []
    for key,*_ in MAXWELL_VARIANTS:
        if waves.get(key) is not None:
            write_csv(args.out,key,waves[key])
            optional.append(key)
    if waves.get("maxwell_diag") is not None:
        write_csv(args.out,"maxwell_diag",[flat_diag(r) for r in waves["maxwell_diag"]["rows"]])
        write_csv(args.out,"maxwell_krylov",[flat_diag(r) for r in waves["maxwell_diag"]["krylov"]])
        optional += ["maxwell_diag","maxwell_krylov"]
    if waves.get("operating_map") is not None:
        for name,rows in zip(("operating_map_linear","operating_map_frozen","operating_map_coupled"),
                             operating_csv(waves["operating_map"]),strict=True):
            write_csv(args.out,name,rows)
            optional.append(name)
    for name,record,flatten in (("cw_em_isolation",pulses.get("cw_em_isolation"),cw_em_csv),
                                ("h2_limit_diagnosis",gas.get("h2_limit_diagnosis"),h2_limit_csv),
                                ("gas_qualification_matrix",gas.get("gas_qualification_matrix"),gas_matrix_csv)):
        if record is not None:
            write_csv(args.out,name,flatten(record))
            optional.append(name)
    if pulses.get("afterglow_benchmark") is not None:
        write_csv(args.out,"phase7_afterglow",afterglow_csv(pulses["afterglow_benchmark"]))
        optional.append("phase7_afterglow")
    if pulses.get("spatial_diagnosis") is not None:
        write_csv(args.out,"pulse_spatial_diagnosis",spatial_csv(pulses["spatial_diagnosis"]))
        optional.append("pulse_spatial_diagnosis")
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
        members += optional
        args.zip.parent.mkdir(exist_ok=True,parents=True)
        # Fixed member order, timestamps and attributes: identical inputs
        # give a byte-identical archive.
        with zipfile.ZipFile(args.zip,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            for name in ["index.html",*(n+".csv" for n in members)]:
                info = zipfile.ZipInfo(name,date_time=ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = ZIP_MODE
                info.create_system = 3
                archive.writestr(info,(args.out/name).read_bytes(),compresslevel=6)
    print("Saved", args.out, len(pulses["rows"]), "pulse cases")


if __name__=="__main__":
    main()
