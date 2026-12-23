"""Retuned 500 W He/H2 discharge, separating the cutoff, step and spatial controls."""
from pathlib import Path
import argparse
import json

import numpy as np

from extraordinaryfem import Result,Project
from extraordinaryfem.refinement import profile_change
from validation.phase8_oxygen import evaluate


def tail(record):
    ids=record.mesh.kernel.gas_nodes
    index=ids[np.argmax(record.nodes["Te"][ids])]
    r,z=record.mesh.points[index]
    point=record.eedf_at(float(r),float(z))
    u=point["energy_ev"]
    weights=point["eedf"]*(u[1]-u[0])
    if abs(sum(weights)-1.)>1.e-8:
        raise ArithmeticError("Hot-node EEDF not normalized")
    return dict(peak_Te_eV=point["Te_eV"],rz_m=[r,z],field_Td=point["reduced_field_Td"],
                probability_above_100_eV=float(np.sum(weights[u>100.])),
                probability_last_5_percent=float(np.sum(weights[u>.95*u[-1]])))


def run(root):
    path=root/"drive/hot"
    path.mkdir(exist_ok=True,parents=True)
    base=Result.load(root/"helium-hydrogen-averaged/base.h5")
    if not (base.assessment["numerical_converged"] and base.assessment["conservation_passed"]):
        raise ValueError("Invalid base model")
    accepted={"base":base}
    rows=[]
    for label,initial,power,cut,steps,size,control in (
            ("pilot","base",440.,120.,2400,.008,None),
            ("low","pilot",500.,120.,2400,.008,None),
            ("extended","pilot",500.,180.,3600,.008,None),
            ("higher","extended",500.,240.,4800,.008,"extended"),
            ("fine","higher",500.,240.,6000,.008,"higher"),
            ("cold",None,500.,180.,3600,.008,"extended"),
            ("warm","base",500.,180.,3600,.008,"extended"),
            ("grid6","extended",500.,180.,3600,.006,"extended"),
            ("grid45","grid6",500.,180.,3600,.0045,"grid6")):
        plane="absorbed" if label=="pilot" else "incident"
        row=dict(case=label,reference=plane,power_W=power,energy_max_eV=cut,bins=steps,
                 size_m=size,requested_parent=initial)
        if initial and initial not in accepted:
            initial="extended" if "extended" in accepted else "base"
        seed=accepted.get(initial)
        row.update(parent=initial,initial_solution=seed.solution_id() if seed is not None else None)
        p=Project(base.model).set_parameters(matching="automatic",microwave_reference=plane,
            microwave_power=power,h2_energy_max_ev=cut,energy_cells=steps,size=size,max_iterations=1000)
        try:
            r=p.solve(initial=seed)
            row.update(evaluate(r))
            if row["converged"]:
                if abs(r.stats[plane]-power)>1.e-6:raise AssertionError("Wrong delivered power")
                row["feed_forward"]=r.stats["feed_forward"]
                row["tail"]=tail(r)
                accepted[label]=Result.load(r.export(path/(label+".h5")))
                if accepted[label].solution_id()!=row["solution_id"]:
                    raise AssertionError("Saved solution mismatch")
                if control in accepted:
                    other=accepted[control]
                    comp=next(t for t in rows if t["case"]==control)["metrics"]
                    ratio={k:row["metrics"][k]/comp[k]-1. for k in (
                        "absorbed","ne_avg","Te_volume_average","ion_flux","H_flux","alpha_inventory","H_minus_avg")}
                    profiles={k:profile_change(other,r,k) for k in ("ion_flux","H_flux")}
                    row.update(comparison=control,relative=ratio,profile_l2=profiles,
                               verified=max(map(abs,ratio.values()))<=.02 and max(profiles.values())<=.05)
        except (ValueError,RuntimeError,ArithmeticError) as err:
            row.update(error=str(err),converged=False)
            row.pop("metrics",None)
        rows.append(row)
        print(label,row["converged"],row.get("metrics",{}).get("absorbed"),row.get("verified"),
              row.get("error"),flush=True)
        (path/"cutoff.json").write_text(json.dumps(dict(rows=rows,experimentally_validated=False,
            recommendation_eligible=False),allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
