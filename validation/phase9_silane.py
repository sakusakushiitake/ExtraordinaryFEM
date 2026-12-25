"""Numerical TM checks of the Ar/SiH4 driver. No manufactured film prediction."""
import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Result, Project
from extraordinaryfem.refinement import profile_change


def cases():
    yield "base",None,{}
    yield "seed",None,dict(ne_initial=1.5e16)
    yield "qssa",None,dict(h2_plus_model="qssa")
    yield "energy960","base",dict(energy_cells=960)
    yield "energy1920","energy960",dict(energy_cells=1920)
    yield "grid6","base",dict(size=.006)
    yield "grid45","grid6",dict(size=.0045)
    yield "incident","base",dict(microwave_reference="incident")
    yield "pressure","base",dict(wave_pressure=3.)
    yield "poles","base",dict(wave_pressure=3.,pressure_poles=4)
    yield "five","base",{"gas.SiH4":.05,"max_iterations":1600}
    yield "twenty","base",{"gas.SiH4":.2}
    yield "zero","base",{"gas.SiH4":0.}
    yield "matched","base",dict(microwave_reference="incident",matching="automatic")
    yield "zero6","grid6",{"gas.SiH4":0.,"size":.006,"max_iterations":400}
    yield "zero45","grid45",{"gas.SiH4":0.,"size":.0045}
    yield "zero45cold",None,{"gas.SiH4":0.,"size":.0045}
    yield "trace45","grid45",{"gas.SiH4":.0001,"size":.0045,"max_iterations":1500}
    yield "grid3375","grid45",dict(size=.003375)
    yield "zero3375","zero45",{"gas.SiH4":0.,"size":.003375}
    for step in (4,5):
        size=.008*.75**step
        for prefix in ("grid","zero"):
            source=prefix+("3375" if step==4 else "4")
            yield prefix+str(step),source,{"size":size,"gas.SiH4":0. if prefix=="zero" else .1}


def compare(r):
    a=r.assessment
    audit=r.metadata["r1_audit"]
    s=r.stats
    record=dict(solution_id=r.solution_id(),warnings=r.warnings,iterations=r.convergence["iterations"],
        numerical_converged=a["converged"],conservation=a["balances"]["passed"],
        certified=audit["passed"],boundary_valid=all(audit["checks"][k] for k in
            ("feed","raw_feed","ports","port_directions","surface","reverse_policy"))
            and not any(s.get(k) for k in ("feed_flux_mismatch","inlet_backflow","outlet_backflow"))
            and r.model.parameters.inlet_bc=="total_species_flux" and r.model.parameters.outlet_backflow_policy=="reject",
        element_balance=audit["element_ok"],failed_balances=a["balances"]["failed"],
        nodes=len(r.mesh.points),residual=s["residual"],deposition_prediction=r.metadata["deposition_prediction"],
        electron_data=r.metadata["electron_collision_fidelity"],heavy_data=r.metadata["heavy_chemistry_fidelity"])
    if record["deposition_prediction"]:raise AssertionError("Unvalidated film quantities")
    for k in ("tm_fraction","em_error","species_error","energy_error","combined_energy_error","worst_power_error",
              "element_error","element_local_error","eedf_norm_error","mass_error","site_error",
              "pressure_coarse_fraction","wave_modulation_max"):
        if k in s:record[k]=s[k]
    ok=all(record[k] for k in ("numerical_converged","conservation","certified","boundary_valid","element_balance"))
    record["converged"]=bool(ok)
    if not r.model.parameters.gas["SiH4"]:
        ids=r.mesh.kernel.gas_nodes
        ar=r.nodes["Ar_plus"][ids]
        record.update(min_Ar_plus=float(ar.min()),min_Ar_node_m=r.mesh.points[ids[np.argmin(ar)]].tolist())
        if any(np.any(r.nodes[k][ids]) for k in ("SiH4","SiH3","H2","H","SiH3_minus","H2_plus","H3_plus")):
            raise AssertionError("Nonzero silicon or hydrogen in pure argon")
    if ok:
        wave=r.wave_solution()
        ids=r.mesh.kernel.gas_nodes
        volume=np.asarray(r.mesh.kernel.volumes)
        if not wave.assessment["balances"]["passed"]:
            raise ValueError("Invalid frozen-wave diagnostic")
        q=r.nodes["q_mw"][ids]
        record.update(transfer_error=float(abs(q@volume/s["absorbed"]-1.)),
                      reconstruction=float(volume@abs(q-wave.nodes["q_mw"][ids])/s["absorbed"]))
        if max(record["transfer_error"],record["reconstruction"])>1.e-7:
            raise ArithmeticError("Reconstructed heating disagrees")
        d={k:s[k] for k in ("ne_avg","Te_volume_average","Tg_avg","SiH4_avg","SiH3_avg","H_avg",
                            "absorbed","incident","reflected","feed_forward")}
        for k in ("SiH3_flux","ion_flux","H_flux"):
            d[k]=r.wafer.uniformity(k)["mean"]
        record["metrics"]=d
    return record


def run(root,resume=False):
    root.mkdir(exist_ok=True,parents=True)
    prior=root/"results.json"
    previous={r["case"]:r for r in json.loads(prior.read_text(encoding="utf-8"))["rows"]} if resume and prior.exists() else {}
    records=[]
    solutions={}
    for label,parent,options in cases():
        seed=solutions.get(parent)
        options=options.copy()
        if label=="incident" and seed is not None:
            options["microwave_power"]=seed.stats["incident"]
        p=Project.from_template("swp_sih4_ar").set_parameters(**options)
        case=dict(case=label,parent=parent,seed=seed.solution_id() if seed is not None else None,
                  options=options,model=p.model.parameters.model_dump(),size_m=p.model.mesh.size)
        file=root/(label+".h5")
        old=previous.get(label)
        try:
            if old and old.get("solution_id") and old["seed"]==case["seed"]:
                check=Result.load(file)
                if check.model!=p.model or check.solution_id()!=old["solution_id"]:
                    raise ValueError("Old model or solution for "+label)
            else:
                r=p.solve(initial=seed,progress=lambda j,v: print(label,j,v.get("residual"),flush=True)
                          if j%300==0 else None)
                check=Result.load(r.export(file))
                if r.solution_id()!=check.solution_id():raise AssertionError("Round trip failed")
            case.update(compare(check))
            if case["converged"]:
                solutions[label]=check
                k={"zero45cold":"zero45","trace45":"zero45","qssa":"base","seed":"base"}.get(label,parent)
                reference=solutions.get(k)
                if reference is not None and label!="base":
                    case["comparison"]=k
                    ref=next(row["metrics"] for row in records if row["case"]==k)
                    case["relative"]={key:value/ref[key]-1. for key,value in case["metrics"].items() if ref[key]>0.}
                    same_gas=p.model.parameters.gas==reference.model.parameters.gas
                    profiles=["ion_flux"]
                    if ref["SiH3_flux"] and case["metrics"]["SiH3_flux"]:profiles.append("SiH3_flux")
                    case["profile_l2"]={key:profile_change(reference,check,key) for key in profiles}
                    if same_gas and (label.startswith(("grid","zero")) or label in
                                     ("energy960","energy1920","seed","incident")):
                        main=["incident","absorbed","ne_avg","ion_flux"]
                        if ref["SiH3_flux"]:main.extend(["SiH3_flux","H_flux"])
                        case["verified"]=bool(max(abs(case["relative"][key]) for key in main)<=.02 and
                                              max(case["profile_l2"].values())<=.05)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            case.update(error=str(exc),converged=False)
            case.pop("metrics",None)
        records.append(case)
        print(label,case.get("converged"),case.get("verified"),case.get("error"),flush=True)
        prior.write_text(json.dumps(dict(schema="r1-swp-v1",rows=records,experimentally_validated=False,
            deposition_prediction=False),allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.root,args.resume)
