"""Grid and phase resolution study. Never silently discards an unconverged case."""
from pathlib import Path
import argparse
import csv
import sys
import math
from extraordinaryfem import Project

def measure(name,**overrides):
    p=Project.from_template(name).set_parameters(**overrides)
    r=p.solve()
    m=r.mesh
    metrics={k:r.stats[k] for k in ("iterations","converged","residual","ne_avg","ne_max","Te_max",
        "absorbed","dc_bias","sheath_width","em_error","energy_error","rf_balance_error",
        "N_balance_error","particle_error","poisson_error","current_divergence","ion_local_error") if k in r.stats}
    row=dict(size=p.model.mesh.size,rf_samples=p.model.parameters.rf_samples,
             energy_cells=p.model.parameters.energy_cells,mesh_hash=m.digest,
             nodes=len(m.points),elements=len(m.triangles),solve_seconds=r.metadata["solve_seconds"],
             warnings="|".join(r.warnings),**metrics)
    for key,v in r.wafer.summary().items():
        for field in ("mean","cv","nonuniformity"):
            row[f"{key}_{field}"]=v[field]
    return row

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template",default="swp_300mm")
    ap.add_argument("--output",default="validation/mesh_resolution.csv",type=Path)
    ap.add_argument("--physics",choices=["poisson","ambipolar"],default="poisson")
    ap.add_argument("--parameter",choices=["size","wall_factor","rf_samples","energy_cells"],default="size")
    ap.add_argument("--values",nargs="+",type=float,default=[.006,.004,.003,.0025,.002])
    ap.add_argument("--tolerance",type=float,default=.0002)
    opt=ap.parse_args()
    with opt.output.open("w",newline="",encoding="utf8") as stream:
        writer=None
        prev=None
        for value in opt.values:
            spec={opt.parameter:value}
            r=measure(opt.template,transport_model=opt.physics,tolerance=opt.tolerance,**spec)
            print(f"{value:g} {r['nodes']} nodes, residual {r['residual']:.3g}",flush=True)
            for key in ("ne_avg","absorbed","dc_bias","ion_flux_mean","ion_flux_cv","N_flux_mean","N_flux_cv"):
                diff=None
                if prev and prev[key] and prev["converged"] and r["converged"] and r[key]:
                    diff=(r[key]-prev[key])/r[key]
                r["change_"+key]=diff
                print(f"  {key} {r[key]:.6g}"+(f" ({diff:+.2%})" if diff is not None else ""))
            if writer is None:
                writer=csv.DictWriter(stream,fieldnames=list(r))
                writer.writeheader()
            writer.writerow(r)
            stream.flush()
            prev=r

if __name__=="__main__":main()
