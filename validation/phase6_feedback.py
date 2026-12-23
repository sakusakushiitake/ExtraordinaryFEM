"""Conditional eight-ion tests starting from the same five-ion Ar/N2 discharges.

Unknown rates are scenario inputs. Never infer a nominal ArN abundance
from the no-destruction bound. Ratios use the old and the new total flux
separately so that depletion of the parent ions is visible.
"""
from pathlib import Path
import argparse
import json
import numpy as np

from extraordinaryfem import ArNIonRates,Project,Result
from extraordinaryfem.arn import POSITIVE
from extraordinaryfem.refinement import profile_change
from validation.phase6_arn import cases,scenarios


def controls():
    inputs=dict(scenarios())
    yield "zero",ArNIonRates(ar2_assoc_scale=0.,arn2_assoc_m6_s=0.,arn_plus_ct_m3_s=0.)
    for label in ("reference","k1e-45","k1e-43","loss","mobility","k1e-41"):
        yield label,ArNIonRates(**inputs[label].model_dump(include=set(ArNIonRates.model_fields)))
    loss=inputs["loss"].model_dump(include=set(ArNIonRates.model_fields))
    yield "conversion",ArNIonRates(**(loss|dict(arn_plus_ct_m3_s=1.e-21,arn_to_arn2_m6_s=1.e-43)))


def metrics(r):
    s=r.stats
    return dict(ne=s["ne_avg"],N=r.wafer.uniformity("N_flux")["mean"],
                ion=r.wafer.uniformity("ion_flux")["mean"],Te=s["Te_max"],
                loss=s["recombination_s"]+s["wall_ions_s"],
                N2_plus=s["N2_plus_wafer_flux_s"],Ar_plus=s["Ar_plus_wafer_flux_s"],
                all_ions_s=float(r.series["area"]@r.series["ion_flux"]))


def evaluate(base,options,*,save=None,initial=None):
    p=Project(base.model).set_parameters(arn_ions=options)
    out=p.solve(initial=initial if initial is not None else base)
    assessed=out.assessment
    if not assessed["research_only"] or assessed["recommendation_eligible"]:
        raise ValueError("Unexpected applicability of conditional rates")
    row=dict(converged=bool(assessed["numerical_converged"] and not out.convergence["extinct"]),
             conservation=assessed["conservation_passed"],failed_balances=assessed["failed_balances"],
             warnings=out.warnings,iterations=out.convergence["iterations"],parent=base.solution_id(),
             solution=out.solution_id(),nodes=len(out.mesh.points))
    s=out.stats
    row["balances"]={k:s[k] for k in ("particle_error","N_balance_error","energy_error","vibration_error",
        "current_divergence","arn_balance_error","worst_power_error","poisson_error","ion_local_error",
        "element_error","element_local_error") if k in s}
    if not row["converged"] or not row["conservation"]:
        return row
    if initial is not None:
        row["seed"]=initial.solution_id()
    if save:
        check=Result.load(out.export(save))
        if check.solution_id()!=out.solution_id():
            raise ArithmeticError("HDF5 changed the ion result")
    names=out.metadata["cluster_ions"]["ions"]
    if len(names)!=8 or not np.isclose(sum(s[k+"_wall_flux_s"] for k in names),s["wall_ions_s"],rtol=1.e-10):
        raise ArithmeticError("Missing wall current")
    np.testing.assert_allclose(sum(out.series[k+"_flux"] for k in names),out.series["ion_flux"],rtol=1.e-10)
    current,ref=metrics(out),metrics(base)
    active=out.metadata["arn_ions"]["evaluated"]
    def column(suffix,scale=1.):
        return {k:s[k+suffix]/scale if k in active else None for k in POSITIVE}
    relative={k:v/ref[k]-1. for k,v in current.items() if ref[k]}
    relative_profiles={key:profile_change(base,out,key) for key in ("ion_flux","N_flux")}
    return row|dict(metrics=current,relative=relative,profile_l2=relative_profiles,
        fraction=column("_wafer_flux_fraction"),relative_to_parent=column("_wafer_flux_s",ref["all_ions_s"]),
        inventory=column("_fraction_avg"),dr=column("_recomb_s",current["loss"]),
        exceeds_five_percent=any(abs(relative[k])>=.05 for k in ("N","ion","loss","ne")))


def run(directory,resume=False):
    out=directory/"feedback"
    out.mkdir(exist_ok=True)
    inputs=dict(controls())
    path=out/"feedback.json"
    prior={}
    if resume and path.is_file():
        archive=json.loads(path.read_text(encoding="utf-8"))
        if archive["assumptions"]!={k:v.model_dump() for k,v in inputs.items()}:
            raise ValueError("The earlier study uses different rates")
        prior={(r["index"],r["case"]):r for r in archive["rows"]}
    data=dict(schema="arn-feedback-v1",assumptions={k:v.model_dump() for k,v in inputs.items()},
              experimentally_validated=False,recommendation_eligible=False,rows=[])
    for idx,(shape,pressure,fraction) in enumerate(cases()):
        base=Result.load(directory/f"arn-{idx:02d}.h5")
        p=base.model.parameters
        if (p.arn_ions is not None or p.cluster_ions!="n3_n4" or p.gas["N2"]!=fraction or
            abs(p.pressure-pressure)>1.e-6 or not base.assessment["conservation_passed"] or
            not base.assessment["numerical_converged"]):
            raise ValueError("Unusable parent discharge")
        for label,options in inputs.items():
            row=dict(index=idx,case=label,template=shape,pressure_Pa=pressure,N2=fraction)
            old=prior.get((idx,label))
            if old and old.get("parent")==base.solution_id() and old.get("conservation") and old.get("converged"):
                row.update(old)
            else:
                try:
                    target=out/f"{idx:02d}-{label}.h5"
                    # At two Torr and higher the loss-free model can load
                    # the plasma strongly. Walk the hypothetical association
                    # parameter upwards only from a balanced solution.
                    seed=None
                    lower=out/f"{idx:02d}-k1e-43.h5"
                    if label=="k1e-41" and pressure>200. and shape=="swp_50ohm" and lower.is_file():
                        candidate=Result.load(lower)
                        if candidate.assessment["numerical_converged"] and candidate.assessment["conservation_passed"]:
                            seed=candidate
                            row["continuation"]=[]
                            for value in (3.e-43,1.e-42,3.e-42):
                                step=out/f"{idx:02d}-intermediate-{value:.0e}.h5"
                                case=evaluate(base,ArNIonRates(arn2_assoc_m6_s=value),save=step,initial=seed)
                                row["continuation"].append(dict(arn2_assoc_m6_s=value,**case))
                                print(idx,value,case["converged"],case["conservation"],flush=True)
                                if "metrics" not in case:break
                                seed=Result.load(step)
                    row.update(evaluate(base,options,save=target,initial=seed))
                except (RuntimeError,ValueError,ArithmeticError) as exc:
                    row.update(error=str(exc),converged=False)
            data["rows"].append(row)
            print(idx,label,row.get("converged"),row.get("conservation"),row.get("relative",{}).get("ne"),
                  row.get("balances",{}).get("arn_balance_error"),row.get("error",""),flush=True)
            path.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    run(args.directory,resume=args.resume)
