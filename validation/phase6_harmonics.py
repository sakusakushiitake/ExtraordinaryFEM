"""Separate Fourier truncation from grid and independent time integration errors."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from extraordinaryfem import Layer


def run(waves,output):
    rows=[]
    for name in ("bench-3000","swp-0.1","swp-0.25"):
        study=json.loads((waves/(name+".json")).read_text(encoding="utf-8"))
        time=study["solutions"]["time"]
        if not study["checks"]["time_balance"]:
            raise ValueError("No balanced time reference for "+name)
        # DOP853 uses the physical time-domain RHS and is completely
        # independent of the number of retained Fourier harmonics.
        orders=(3,5,7,9,11,13)
        if name=="swp-0.25":
            orders+=(15,17,19,21,23,25,27,29)
        for order in orders:
            if order==15:
                time=Layer(**(time["layer"]|dict(phases=128))).solve(method="time",max_cycles=400)
                if not time["converged"] or time["power_error"]>.005 or time["particle_error"]>1.e-10:
                    raise ValueError("Invalid 128-phase reference")
            layer=Layer(**(time["layer"]|dict(harmonics=order)))
            calculation=study if order==3 else layer.compare(time_reference=False)
            checks=calculation["checks"].copy()
            model=calculation["solutions"]["balance"]
            checks.update(time_reference=True,time_balance=True,time_agreement=False)
            row=dict(name=name,harmonics=order,phases=layer.phases,checks=checks,converged=model["converged"],
                     time_w_m2=time["absorbed_w_m2"],full_residual=model.get("full_residual"),
                     reason=model.get("reason"),grid=calculation["comparison"].get("fine"),
                     higher=calculation["comparison"].get("higher"))
            if model["converged"]:
                if model["profile"]["x_m"]!=time["profile"]["x_m"]:
                    raise ValueError("Different spatial coordinates")
                a,b=(np.array(s["profile"]["field_1_peak_v_m"]) for s in (model,time))
                row.update(power_w_m2=model["absorbed_w_m2"],min_stretch=model["min_stretch"],
                           time_power=model["absorbed_w_m2"]/time["absorbed_w_m2"]-1.,
                           time_field_L2=float(np.linalg.norm(a-b)/np.linalg.norm(b)))
                checks["time_agreement"]=abs(row["time_power"])<=.02 and row["time_field_L2"]<=.05
            row["verified"]=all(checks.values())
            rows.append(row)
            print(name,order,row["verified"],row["full_residual"],row.get("time_power"),flush=True)
            output.write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("waves",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    run(args.waves,args.output)
