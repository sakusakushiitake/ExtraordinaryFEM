"""915 MHz 80 mTorr Ar. A sensitivity comparison with the JJAP abstract, no fit."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project, Result


HERE=Path(__file__).resolve().parent
POWERS=(100,250,500,750,1000)
DISTANCES=(.002,.010,.030,.055,.100,.230)


def benchmark(output=HERE,*,load=False,results=None,overrides=None):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    if results:
        results=Path(results)
        results.mkdir(parents=True,exist_ok=True)
    if load and not results:
        raise ValueError("--load needs --results")
    cases=[]
    traces=[]
    for power in POWERS:
        project=Project.from_template("nagatsu_1999").set_parameters(
            microwave_power=power,max_iterations=600,anderson=8,**(overrides or {}))
        path=results/f"nagatsu_{power}.h5" if results else None
        if load:
            q=Result.load(path)
            if q.model!=project.model:raise ValueError(f"Old model in {path}")
        else:
            q=project.solve()
            if path:q.export(path)
        probes=[]
        for offset in DISTANCES:
            z=project.model.geometry.gap-offset
            ne=q.line((0.,z),(.100,z),["ne"],51,material=0)["ne"]
            probes.append(dict(distance_m=offset,axis_ne_m3=float(ne[0]),mean_ne_m3=float(np.mean(ne)),
                         half_range=float(np.ptp(ne)/(ne.min()+ne.max())) if ne.max()>0 else None))
            traces.extend(zip([power]*len(ne),[offset]*len(ne),np.linspace(0,.1,len(ne)),ne))
        s=q.stats
        cases.append(dict(net_W=power,prediction=probes,simulation=q.convergence,
            max_ne_m3=s["ne_max"],volume_ne_m3=s["ne_avg"],warnings=q.warnings,power=q.power_balance))
        print(power,q.convergence,s["incident"],s["absorbed"],s["ne_max"],probes[1],probes[-1],flush=True)
    # The measurement position of the endpoint densities was not available.
    # Report ratios at several independent locations without selecting a best fit.
    by_location=[]
    for j,distance in enumerate(DISTANCES):
        field=np.array([row["prediction"][j]["axis_ne_m3"] for row in cases])
        fit=np.polyval(np.polyfit(POWERS,field,1),POWERS)
        by_location.append(dict(distance_m=distance,high_to_low_ratio=field[-1]/field[0] if field[0]>0 else None,
                           linear_relative_L2=float(np.linalg.norm(fit-field)/np.linalg.norm(field)) if field.max()>0 else None))
    report=dict(source="https://doi.org/10.1143/JJAP.38.L679",template="nagatsu_1999",
        reference=dict(net_W=[100,1000],ne_m3=[5e16,6e17],reported_uniformity=.05,uniformity_distance_m=.23,
                       uniformity_diameter_m=.20,endpoint_probe_location_m=None),
        assumptions="Assumed axisymmetric annular slots, chamber height and feed. Endpoint density probe position and uniformity power unknown. No absolute pass criterion.",
        trend=by_location,cases=cases,calibration=False,validated=False,overrides=overrides or {})
    (output/"nagatsu.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    with (output/"nagatsu_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["net_W","below_window_m","r_m","ne_m3"])
        w.writerows(traces)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--load",action="store_true")
    benchmark(**vars(parser.parse_args()))
