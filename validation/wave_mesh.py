"""Thermal and kinetic longitudinal response of three dual-feed designs.

The frozen tests are not a re-evaluation of particle and energy balances.
The second table contains separately converged nonlinear solutions.
Run validation.coupled (ring) and validation.ghz (split) first, with the same
--results path, to reproduce the initial high-density branch exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from extraordinaryfem import Project,Result
from extraordinaryfem.refinement import integrals
from extraordinaryfem.resonance import diagnose
from .coupled import BASE,save,summary,profile


CASES={"swp_915_ring":(.005,"adRing0.h5"),"swp_50ohm":(.005,None),
       "swp_2ghz":(.0035,"ghz_power2_8_500.h5"),"yasaka_2013":(.004,None)}
INFO=["incident","absorbed","em_error","reflected","conductor_loss","dielectric_loss","wave_nodes","wave_levels",
      "wave_modulation_max","pressure_coarse_fraction","pressure_redistribution_W","pressure_global_error",
      "pressure_iterations","pressure_residual","linear_residual","collisional_mw_W","phase_mixing_W",
      "pressure_restart","wave_transfer_error","s_reciprocity","ne_avg","dc_bias"]


def record(r):
    p=r.model.parameters
    stats={k:v for k,v in r.stats.items() if k in INFO}
    data=r.metadata.get("frozen_wave",{})
    levels=data.get("history") or {k:v.tolist() for k,v in r.series.items() if k.startswith("wave_level_")}
    if "wave_marks" not in r.series and "wave_modulation" in r.nodes:
        _,v=integrals(r.mesh)
        strong=r.nodes["wave_modulation"][r.mesh.triangles].max(axis=1)>.2
        stats["heat_fraction_on_cells_above_20pct"]=float(v[strong]@r.cells["q_mw"][strong]/r.stats["absorbed"])
    if p.mode=="microwave" and "drude_physical_Te" not in r.nodes:
        raise ValueError("Regenerate the frozen solution including the physical temperature")
    _,layer=diagnose(r)
    return dict(solution=r.origin()["solution_id"],source=data.get("source",{}).get("solution_id"),
                wave_pressure=p.wave_pressure,poles=p.pressure_poles,mode=p.mode,mesh=r.mesh.digest,
                nodes=len(r.mesh.points),elements=len(r.mesh.triangles),levels=levels,values=stats,
                diagnostics=layer,warnings=r.warnings,converged=r.convergence["converged"])


def experiment(results=Path(".cache/coupled"),out=BASE,load=False,stage="all",extended=False,which=None):
    results.mkdir(exist_ok=True,parents=True)
    out.mkdir(exist_ok=True,parents=True)
    records=[]
    profiles=[]
    notes=[
        "No experimental validation. These are numerical sensitivities, not operating recommendations.",
        "In each frozen group the effective density, damping and electron temperature are fixed. Their source is the unrefined adiabatic calculation.",
        "A mesh change also changes the local truncation error at a dielectric discontinuity. Increase the grid and compare again.",
        "Cells above 20% touch a node with RMS density modulation above 20%. The fraction is normalized by total plasma absorption.",
        "Peak modulation above 20% can invalidate a linear response. Additional kinetic poles do not address wave breaking or trapping.",
        "For coupled runs the critical surface is evaluated on the transport mesh. The peak modulation is measured before projection.",
        "Timing data from concurrent runs are diagnostic only."
    ]
    def get(name,create):
        path=results/(name+".h5")
        if load:
            r=Result.load(path)
        else:
            r=create()
            r.export(path)
        print(name,r.convergence["converged"],len(r.mesh.points),round(r.stats["absorbed"],5),flush=True)
        return r
    def append(ref,tag,r,depth=None):
        i=len(records)
        item=record(r)|dict(index=i,case=ref,tag=tag,requested_depth=depth)
        if r.model.parameters.mode=="swp":
            rec=summary(r)
            item.update({k:rec[k] for k in ("wafer","full_wafer","ledger")})
            profiles.extend(profile(r,i))
        records.append(item)
    for ref,(h,seed) in CASES.items():
        if which and ref not in which:continue
        def launch():
            model=Project.from_template(ref).set_parameters(size=h,wave_pressure=3.,max_iterations=320,
                                                          charge_solver="mixed",rf_field_tolerance=.02)
            return model.solve(initial=Result.load(results/seed) if seed else None)
        if stage=="base" or not (results/f"warming2_{ref}.h5").exists() or load:
            base=get("warming2_"+ref,launch)
        else:base=Result.load(results/f"warming2_{ref}.h5")
        append(ref,"base",base,0)
        if stage in ("frozen","all","simple","poles"):
            for k in (0,3,4,8,10):
                if k>3 and (ref=="swp_50ohm" or stage=="simple"):continue
                if k<=3 and stage=="poles":continue
                label=f"mixWave2_{ref}_{k}" if k>3 else f"freeze2_{k}_{ref}"
                def frozen():
                    return base.wave_solution(wave_pressure=min(k,3),pressure_poles=k if k>3 else 0,
                                              additional_levels=6,max_nodes=170000,wave_fraction=.78)
                solution=get(label,frozen)
                append(ref,"frozen",solution,6)
                if extended and k==4:
                    for depth,step in ((8,2),(9,1),(10,1)):
                        def more():
                            return solution.wave_solution(additional_levels=step,max_nodes=455000,wave_fraction=.78)
                        solution=get(f"extra_{depth}_{ref}",more)
                        append(ref,"extended",solution,depth)
                        if len(solution.mesh.points)>=380000 or "wave_budget" in solution.warnings:break
        if stage in ("all","coupled","slow") and ref!="yasaka_2013":
            for k,levels in ((0,5),(3,4),(4,3)):
                if k<4 and stage=="slow":continue
                label=f"couplePole2_4_{ref}" if k==4 else f"nest1_{k}_{ref}"
                def coupled():
                    p=Project.from_template(ref).set_parameters(wave_pressure=min(k,3),pressure_poles=k if k>3 else 0,
                             wave_refinements=levels,charge_solver="mixed",max_iterations=840,rf_field_tolerance=.02)
                    return p.solve(initial=base if k==4 else None)
                result=get(label,coupled)
                append(ref,"coupled",result,levels)
    report=dict(notes=notes,records=records)
    tag="wave_mesh" if stage=="all" and not which else "wave_mesh_"+stage
    save(out,tag,report,profiles)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load",action="store_true")
    parser.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    parser.add_argument("--out",type=Path,default=BASE)
    parser.add_argument("--stage",choices=["base","frozen","simple","poles","coupled","slow","all"],default="all")
    parser.add_argument("--which",nargs="+",choices=CASES)
    parser.add_argument("--extended",action="store_true")
    experiment(**vars(parser.parse_args()))
