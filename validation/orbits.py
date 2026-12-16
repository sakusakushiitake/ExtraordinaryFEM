"""Finite-time electron energy transfer on the 915 MHz chamber fields.

Start from the unmodified fluid solutions. Refinement applies to the
electromagnetic field only. Use the same number of independent initial
electrons for both interpolation methods. No power fitting is performed.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from extraordinaryfem import Result

FIELDS=("adRing0","nest1_0_swp_915_ring","couplePole2_4_swp_915_ring","nest1_3_swp_915_ring")
BASE=Path(__file__).resolve().parent


def measure(r,settings):
    out=r.electron_mcc(**settings)
    s=out["stats"]
    k=r.mesh.kernel
    integrals={key:float(out["nodes"][key][k.gas_nodes]@k.volumes) for key in ("mc_q_mw","mc_q_dc","mc_q_bias")}
    for label in ("mw","dc","bias"):
        if not np.isclose(integrals["mc_q_"+label],s["mc_window_"+label+"_W"],rtol=1.e-9,atol=1.e-10):
            raise ArithmeticError("Failed transfer of "+label+" work to transport mesh")
    # Compare power over the full ensemble, and over the post-transient window.
    return dict(source=r.origin(),settings=settings,fluid={key:r.stats[key] for key in
        ("production_s","absorbed","ne_avg","Te_electron_average","bias_power")},
        mcc=s,warnings=out["warnings"],window_integrals=integrals,
        power_ratio=s["mc_rf_work_W"]/r.stats["absorbed"],
        window_ratio=s["mc_window_mw_W"]/r.stats["absorbed"],
        ionization_ratio=s["mc_ionizations_s"]/r.stats["production_s"])


def run(results=Path(".cache/coupled"),output=BASE/"orbits.json",load=False,count=98304,
        time=160.e-9,steps=(32,64),names=FIELDS,fields=("cell","continuous","edge")):
    record=[]
    for rate in steps:
        for label in names:
            r=Result.load(results/(label+".h5"))
            for kind in fields:
                options=dict(electron_field=kind,electron_samples=count,electron_time=time,electron_steps_per_cycle=rate,
                            electron_max_ev=400.,electron_energy_bins=8000,random_seed=237)
                cache=results/f"orbits_{label}_{kind}_{rate}_{count}.json"
                if load:
                    row=json.loads(cache.read_text(encoding="utf8"))
                    if row["settings"]!=options or row["source"]!=r.origin():
                        raise ValueError("Different settings or source fields")
                else:
                    row=measure(r,options)
                    cache.write_text(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
                record.append(row)
                s=row["mcc"]
                print(label,kind,rate,round(s["mc_rf_work_W"],2),round(s["mc_power_se"],2),
                      round(s["mc_window_mw_W"],2),round(s["mc_dc_error_W"],3),s["mc_ionization_events"],
                      round(row["ionization_ratio"],3),row["warnings"],flush=True)
    report=dict(notes=["Orbit diagnostic with the same random seed. No feedback to fields or chemistry.",
                       "Bulk electron trajectories only. Oscillating wall barriers, no sheath-resolved electron heating.",
                       "mc_power_se is a standard error of full-interval microwave work, mc_window_se refers to the shorter window.",
                       "Batch uncertainties do not cover discretization, field interpolation or model biases.",
                       "The MCC samples v=0 cross sections and excludes Coulomb collisions."],
                data=record)
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load",action="store_true")
    parser.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    parser.add_argument("--count",type=int,default=98304)
    parser.add_argument("--fields",choices=["cell","continuous","edge"],nargs="+",default=["cell","continuous","edge"])
    parser.add_argument("--output",type=Path,default=BASE/"orbits.json")
    run(**vars(parser.parse_args()))
