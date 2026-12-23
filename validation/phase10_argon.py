"""Compare a global Newton–GMRES correction with Anderson in the two-state pure Ar ICP.

The nonlinear residual is one full *unrelaxed* solver sweep minus its input.
An accepted state is an initial guess only. The original discharge driver
always performs final recovery and certification.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from extraordinaryfem.argon_newton import ArgonCorrector

from extraordinaryfem import Project, Result, chemistry
from extraordinaryfem.network import ar_n2_mechanism
from extraordinaryfem.refinement import profile_change


def project(pressure, size=.006, tolerance=.001):
    mechanism = ar_n2_mechanism(fix_n_plus=False, ar_bc_split=False, pooling_heat="legacy", ar_resonance=True)
    return Project.from_template("kang_2011").set_parameters(
        pressure=f"{pressure} mTorr", gas={"Ar": 1.}, size=size, max_iterations=900, tolerance=tolerance,
        ar_resonance_model="two_state", ar_trapping_mode="continuous", mechanism=mechanism, fmg=False)


class Problem(ArgonCorrector):
    def __init__(self, case):
        self.case = case
        self.model = case.model
        self.mesh = case.mesh()
        super().__init__(self.mesh.kernel, self.model.native(), [a.numeric() for a in self.model.materials],
                         chemistry.for_model(self.model)[0])
def inspect(r):
    a,s = r.assessment,r.stats
    keys = ("residual","particle_error","energy_error","gas_energy_error","em_error","poisson_error",
            "charge_newton_error","Ar_meta_balance_error","Ar_res4_balance_error","Ar_res2_balance_error")
    errors = {k:s[k] for k in keys if k in s}
    accepted = bool(a["numerical_converged"] and a["conservation_passed"] and not r.convergence["extinct"]
                    and all(abs(errors[k+"_balance_error"]) < .001 for k in Problem.keys[3:]))
    out = dict(solution_id=r.solution_id(),converged=accepted,iterations=r.convergence["iterations"],
               warnings=r.warnings,errors=errors,conservation=a["conservation_passed"],
               failed_balances=a["failed_balances"])
    if accepted:
        metrics = {k:s[k] for k in ("ne_avg","Te_max","Te_volume_average","absorbed")}
        ids = r.mesh.kernel.gas_nodes
        for k in Problem.keys[3:]:
            metrics[k] = float(np.average(r.nodes[k][ids], weights=r.mesh.kernel.volumes))
        metrics["ion_flux"] = r.wafer.uniformity("ion_flux")["mean"]
        out["metrics"] = metrics
    return out


def change(source, trial):
    old,new = inspect(source),inspect(trial)
    if not old["converged"] or not new["converged"]:
        return dict(verified=False)
    relative = {k:new["metrics"][k]/v-1. for k,v in old["metrics"].items()}
    profiles = {"ion_flux":profile_change(source,trial,"ion_flux")}
    if source.mesh.digest == trial.mesh.digest:
        ids,vol = source.mesh.kernel.gas_nodes,np.array(source.mesh.kernel.volumes)
        for k in ("ne","Te",*Problem.keys[3:]):
            a,b = source.nodes[k][ids],trial.nodes[k][ids]
            profiles[k] = float(np.sqrt(((b-a)**2)@vol/((a*a)@vol)))
    return dict(relative=relative,profile_L2=profiles,
                verified=max(map(abs,relative.values()))<=.02 and max(profiles.values())<=.05)


def run(folder, *, resume=False):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"results.json"
    rows=[]
    old={}
    if resume and path.is_file():
        saved=json.loads(path.read_text(encoding="utf-8"))
        if saved["schema"]!="argon-corrector-v1":
            raise ValueError("Unknown comparison record")
        old={row["case"]:row for row in saved["rows"]}
    previous={}
    for level in (0,1,2):
        for pressure in (100,150,200):
            key=f"p{pressure}-L{level}"
            size=.006*.75**level
            case=project(pressure,size)
            task=Problem(case)
            data=dict(case=key,pressure_mTorr=pressure,size_m=size,gas_nodes=task.n,mesh=task.mesh.digest,
                      power_W=case.model.parameters.microwave_power,threads=int(os.environ.get("OMP_NUM_THREADS","0")),
                      startup_iterations=40)
            def filename(name):
                return folder/f"{key}-{name}.h5"
            if key in old and all(old[key][k]==v for k,v in data.items()):
                row=old[key]
                for name in ("anderson","restart","newton"):
                    if "solution_id" not in row[name]:continue
                    saved=Result.load(filename(name))
                    if saved.model!=case.model or saved.solution_id()!=row[name]["solution_id"]:
                        raise ValueError("Inconsistent saved solve "+key)
                    if name=="newton" and row[name]["converged"]:
                        previous[pressure]=saved
                rows.append(row)
                continue
            start=perf_counter()
            state=task.startup()
            startup=perf_counter()-start
            data["startup_s"]=startup
            solutions={}
            # Alternate order to limit systematic timing bias. Mesh and
            # rate-table construction are performed before all timings.
            order=["anderson","restart","newton"]
            if (level+pressure//50)%2:order.reverse()
            for name in order:
                row=data[name]={}
                start=perf_counter()
                try:
                    seed=None if name=="anderson" else state
                    if name=="newton":
                        seed,reason=task.newton(state)
                        row.update(reason=reason,trace=task.trace,map_calls=task.calls)
                        if reason!="converged":
                            raise ValueError("Global Newton did not converge")
                    r=case.solve(initial=seed)
                    elapsed=perf_counter()-start
                    r.metadata["argon_comparison"]=dict(method=name,case=key,startup_iterations=0 if name=="anderson" else 40,
                                                         map_calls=row.get("map_calls",0))
                    check=Result.load(r.export(filename(name)))
                    if check.solution_id()!=r.solution_id():
                        raise AssertionError("Solution changed during export")
                    row.update(inspect(check))
                    prefix=0 if name=="anderson" else 40
                    row.update(total_evaluations=prefix+row.get("map_calls",0)+row["iterations"],
                               elapsed_s=elapsed+(startup if prefix else 0.))
                    if row["converged"]:solutions[name]=check
                except (ValueError,RuntimeError,ArithmeticError) as exc:
                    row.update(converged=False,error=str(exc))
                    if name=="newton":row.update(map_calls=task.calls,trace=task.trace)
                print(key,name,row["converged"],row.get("total_evaluations"),row.get("elapsed_s"),row.get("error"),flush=True)
            if "newton" in solutions:
                for method in ("anderson","restart"):
                    if method in solutions:
                        data[method+"_comparison"]=change(solutions[method],solutions["newton"])
                coarse=previous.get(pressure)
                if coarse is not None:
                    data["grid"]=change(coarse,solutions["newton"])
                    data["coarse_size_m"]=coarse.model.mesh.size
                previous[pressure]=solutions["newton"]
            rows.append(data)
            tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(schema="argon-corrector-v1",rows=rows,
                           experimentally_validated=False,recommendation_eligible=False),
                           allow_nan=False,indent=2),encoding="utf-8")
            tmp.replace(path)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.folder,resume=args.resume)
