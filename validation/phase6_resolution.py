"""Resolve the TM carrier on the two limiting 400 W discharge backgrounds.

The warm response and the nonlinear heating ratio are frozen at different
stages. Here only the former is recomputed. No nonlinear response on an
unresolved transport grid is promoted by the carrier test.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Result
from extraordinaryfem.refinement import integrals
from extraordinaryfem.wave_study import describe


def compare(coarse,fine):
    marks=fine.series["transport_wave_marks"]
    names=("drude_ne","drude_nu","drude_Te","drude_physical_Te")
    nodes,cells=coarse.mesh.kernel.wave_prolong(marks,{k:coarse.nodes[k] for k in names if k in coarse.nodes},
                                              {"q":coarse.cells["q_mw"]})
    for key,values in nodes.items():
        if not np.allclose(values,fine.nodes[key],atol=0,rtol=1.e-12):
            raise ArithmeticError("Changing frozen load in "+key)
    _,vol=integrals(fine.mesh)
    a,b=cells["q"],fine.cells["q_mw"]
    if abs(vol@a/coarse.stats["absorbed"]-1.)>1.e-8 or abs(vol@b/fine.stats["absorbed"]-1.)>1.e-8:
        raise ArithmeticError("Heat transfer does not conserve power")
    return dict(heat_l2=float(np.sqrt((vol@(a-b)**2)/(vol@b**2))),
                heat_shift=float(.5*vol@abs(a-b)/(vol@b)),
                incident_change=fine.stats["incident"]/coarse.stats["incident"]-1.,
                reflected_change=fine.stats["reflected"]/coarse.stats["reflected"]-1.)


def profile(r):
    """Locate power by element centroid for display. All totals use actual cylindrical volumes."""
    x,w=integrals(r.mesh)
    q=w*r.cells["q_mw"]
    coarse=r.cells["longitudinal_step"]>np.pi/5
    strong=r.nodes["wave_modulation"][r.mesh.triangles].max(axis=1)>.2
    edges=np.linspace(0.,.235,48)
    bins=np.searchsorted(edges,x[:,:,0].mean(axis=1),side="right")-1
    if bins.min()<0 or bins.max()>=len(edges)-1:
        raise ValueError("Unexpected 50 ohm device extent")
    def distribution(mask):
        return np.bincount(bins,weights=q*mask,minlength=len(edges)-1).tolist()
    return dict(radius_mm=((edges[1:]+edges[:-1])*500.).tolist(),total_W=distribution(1.),
                coarse_W=distribution(coarse),strong_W=distribution(strong),
                overlap_W=distribution(coarse&strong))


def track(parent,levels,budget,focus=False):
    if (not parent.assessment["numerical_converged"] or not parent.assessment["conservation_passed"]
        or not np.isclose(parent.stats["absorbed"],400.) or parent.model.parameters.wave_pressure!=3.
        or parent.model.parameters.wave_response!="nonlinear"):
        raise ValueError("Expected a valid 400 W nonlinear discharge")
    previous=None
    rows=[]
    for level in range(levels+1):
        base=previous if previous else parent
        method="initial" if level==0 else "general"
        priority=focus and previous is not None and len(previous.mesh.points)>=24000
        r=base.wave_solution(additional_levels=int(level>0),max_nodes=budget,wave_pressure_levels=int(priority))
        if priority:
            history=r.metadata["frozen_wave"]["history"]
            method="pressure" if history["wave_level_pressure_focus"][0] else "control"
        d=describe(r)
        if not d["converged"] or not d["conservation"]:
            raise ArithmeticError("Carrier failed its residual or conservation checks")
        row=d["values"]|dict(level=level,method=method,nodes=len(r.mesh.points),issues=d["issues"],warnings=d["warnings"],
                             conservation=d["conservation"],mesh=d["mesh"],grid_verified=False)
        if previous is not None:
            if previous.mesh.digest==r.mesh.digest:
                break
            row.update(compare(previous,r))
            row["grid_verified"]=bool(method!="pressure" and "wave_budget" not in r.warnings
                and row["pressure_coarse_fraction"]<=.01 and row["heat_l2"]<=.05
                and max(abs(row["incident_change"]),abs(row["reflected_change"]))<=.02)
        else:
            if not np.allclose(parent.cells["q_tm_carrier"],r.cells["q_mw"],atol=1.e-4,rtol=1.e-5):
                raise ArithmeticError("The initial carrier differs from the coupled solution")
        rows.append(row)
        previous=r
        print(parent.model.mesh.size,level,row["nodes"],row["pressure_coarse_fraction"],row.get("heat_l2"),flush=True)
        if "wave_budget" in r.warnings or row["grid_verified"]:
            break
    return dict(transport_size_m=parent.model.mesh.size,source=parent.solution_id(),rows=rows,budget=budget,focus=focus,
                profile=profile(previous),experimentally_validated=False,recommendation_eligible=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--levels",type=int,default=12,choices=range(1,17))
    p.add_argument("--budget",type=int,default=360000)
    p.add_argument("--focus",action="store_true",help="Target pressure wavelengths after the initial EM refinement")
    args=p.parse_args()
    records=[]
    for name in ("updated/feedback-up-400.h5","continued/400-2000.h5"):
        records.append(track(Result.load(args.root/name),args.levels,args.budget,args.focus))
        output="resolution-priority.json" if args.focus else "resolution.json"
        (args.root/output).write_text(json.dumps(records,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
