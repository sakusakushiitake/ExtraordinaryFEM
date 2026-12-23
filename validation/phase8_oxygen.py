"""Independent TM power, gas inventory, seed, composition and resolution checks."""
from __future__ import annotations
from pathlib import Path
import argparse
import json
import numpy as np

from extraordinaryfem import Project, Result
from extraordinaryfem.refinement import profile_change


def cases(helium=False):
    # Keep the original coarse energy discretization reproducible even
    # when the template adopts a finer one after these checks.
    yield "base", None, {}
    yield "grid6", "base", dict(size=.006)
    yield "grid45", "grid6", dict(size=.0045)
    yield "seed", None, dict(ne_initial=1.5e16,te_initial=2.05)
    yield "incident", None, dict(microwave_reference="incident")
    yield "continued", "base", dict(microwave_reference="incident")
    yield "pressure", "base", dict(wave_pressure=3.)
    yield "poles", "base", dict(wave_pressure=3.,pressure_poles=4)
    yield "energy1200", "base", dict(energy_cells=1200)
    yield "energy2400", "energy1200", dict(energy_cells=2400)
    yield "energy4800", "energy2400", dict(energy_cells=4800)
    yield "default", None, dict(energy_cells=2400)
    yield "default_incident", "default", dict(energy_cells=2400,microwave_reference="incident")
    yield "oxygen50", None, {"gas.O2":.5}
    yield "oxygen90", "oxygen50", {"gas.O2":.9}
    if helium:
        yield "oxygen10", None, {"gas.O2":.1,"max_iterations":2200}
        yield "inert", None, {"gas.O2":0., "gas_heat":False,"te_initial":4.,"ne_initial":5.e16}
    else:
        yield "inert", None, {"gas.O2":0., "gas_heat":False}
    yield "pure", None, {"gas.O2":1., "gas_heat":False}
    yield "30Pa", None, dict(pressure=30.,te_initial=1.8,ne_initial=8.e15)
    if not helium:
        yield "30Pa-extended", None, dict(pressure=30.,te_initial=1.8,ne_initial=8.e15,max_iterations=1600)


def evaluate(r):
    ok = r.assessment["numerical_converged"] and r.assessment["conservation_passed"]
    record = dict(nodes=len(r.mesh.points),iterations=r.convergence["iterations"],converged=bool(ok),
                  warnings=r.warnings,assessment=r.assessment,solution_id=r.solution_id())
    for k in ("element_error","element_local_error","energy_error","combined_energy_error","species_error",
              "current_error","charge_error","gas_energy_error","em_error","witness_checks","witness_error",
              "worst_power_error","residual","pressure_coarse_fraction","wave_modulation_max"):
        if k in r.stats:
            record[k]=r.stats[k]
    if not ok:
        return record
    if r.assessment["design_eligible"] or r.assessment["recommendation_eligible"]:
        raise AssertionError("An unverified SWP model must not enter the design ranking")
    # Reassemble from the stored effective inertia and AC momentum loss.
    wave = r.wave_solution(microwave_reference="incident",microwave_power=r.stats["incident"])
    nodes=r.mesh.kernel.gas_nodes
    vol=r.mesh.kernel.volumes
    heat=r.nodes["q_mw"][nodes]
    record["heat_error"]=float(abs(heat@vol/r.stats["absorbed"]-1.))
    record["reconstruction"]=float(abs(heat-wave.nodes["q_mw"][nodes])@vol/r.stats["absorbed"])
    if max(record["heat_error"],record["reconstruction"])>1e-7:
        raise AssertionError("TM control-volume power mismatch")
    metrics={k:r.stats[k] for k in ("incident","reflected","absorbed","ne_avg","Te_volume_average","Tg_avg")}
    atom=next(k for k in ("O","H","N") if k+"2" in r.model.parameters.gas)
    for key in ("ion_flux",atom+"_flux"):
        metrics[key]=r.wafer.uniformity(key)["mean"]
    for key in ("He_plus_avg","He2_plus_avg","He_meta_avg","penning_s","penning_electron_source_fraction",
                "omitted_dimer_ratio","O_avg","O_minus_avg","alpha_inventory","R_att_s","R_det_s","R_mutual_s",
                "N_avg","N2_A_avg","N2_B_avg","N_plus_avg","N2_plus_avg",
                "H_avg","H2_avg","H_minus_avg","H_plus_avg","H2_plus_avg","H3_plus_avg",
                "HeH_plus_avg","ArH_plus_avg","H2_excited_fraction","negative_wall_s"):
        if key in r.stats:
            metrics[key]=r.stats[key]
    record["metrics"]=metrics
    return record


def run(output,template,only=None,reuse=False):
    output.mkdir(exist_ok=True,parents=True)
    info=dict(template=template,rows=[],experimentally_validated=False,recommendation_eligible=False)
    results={}
    for label,parent,options in cases(template=="swp_he_o2"):
        if only and label not in only:
            continue
        row=dict(case=label,requested_parent=parent,options=options)
        try:
            p=Project.from_template(template).set_parameters(**(dict(energy_cells=600)|options))
            target=output/(label+".h5")
            initial=results.get(parent)
            row.update(parent=parent if initial else None,parameters=p.model.parameters.model_dump())
            if reuse and target.is_file():
                saved=Result.load(target)
                if saved.model.frozen_kinetics()!=p.model.frozen_kinetics():
                    raise ValueError("Stale saved model")
            else:
                r=p.solve(initial=initial)
                saved=Result.load(r.export(target))
                if saved.solution_id()!=r.solution_id():
                    raise AssertionError("HDF5 changed the SWP solution")
            row.update(evaluate(saved))
            if row["converged"]:
                results[label]=saved
                baseline=initial if label.startswith(("grid","energy")) else results.get("base")
                if baseline and label in ("grid6","grid45","seed","pressure","poles","energy1200","energy2400","energy4800"):
                    reference=evaluate(baseline)["metrics"]
                    row["relative"]={k:v/reference[k]-1. for k,v in row["metrics"].items() if reference[k]}
                    row["profile_l2"]={k:profile_change(baseline,saved,k) for k in ("ion_flux","O_flux")}
                    if label.startswith("grid"):
                        row["grid_verified"]=bool(max(abs(row["relative"][k]) for k in ("ne_avg","incident",
                            "ion_flux","O_flux","O_avg","alpha_inventory"))<=.02 and max(row["profile_l2"].values())<=.05)
        except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            row.update(converged=False,error=str(exc))
        info["rows"].append(row)
        (output/"oxygen.json").write_text(json.dumps(info,allow_nan=False),encoding="utf-8")
        print(label,row.get("converged"),row.get("iterations"),row.get("error"),
              row.get("metrics",{}).get("ne_avg"),row.get("grid_verified"),flush=True)
    if not only and "base" not in results:
        raise SystemExit("The baseline did not pass convergence and conservation")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--template",default="swp_ar_o2",choices=("swp_ar_o2","swp_he_o2"))
    parser.add_argument("--only",nargs="+")
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    run(args.output,args.template,args.only,args.reuse)
