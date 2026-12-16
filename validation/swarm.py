"""Cross-solver comparison under spatially uniform, DC fields.

The two solvers share the collision tables, threshold energies, rotational
population weights and ionization split. Each independently discretizes the
Boltzmann equation and computes transport/rates.
"""
import argparse
import csv
from pathlib import Path
import logging
from time import perf_counter

import numpy as np

from extraordinaryfem.chemistry import CrossSections, KB, EV, ME, MASSES


def bolos_init(xs, mixture):
    # BOLOS 0.2 uses an alias removed by SciPy 1.14.
    from scipy import integrate
    if not hasattr(integrate, "simps"):
        integrate.simps = integrate.simpson
    from bolos import grid,solver
    engine=solver.BoltzmannSolver(grid.LinearGrid(0, xs.du*len(xs.u),len(xs.u)))
    procs=[]
    for name in mixture:
        procs.append(dict(target=name,kind="ELASTIC",
          mass_ratio=ME/(MASSES[name]*1.6605390666e-27),data=np.column_stack([xs.u,xs.elastic[name]])))
    for j,(gas,energy,mul,sigma) in enumerate(xs.processes):
        if gas not in mixture: continue
        procs.append(dict(target=gas,kind="IONIZATION" if mul==2 else "EXCITATION",
                          product="exc"+str(j),threshold=energy,data=np.column_stack([xs.u,sigma])))
    engine.load_collisions(procs)
    engine.kT=xs.tg*KB/EV
    for k,v in mixture.items():
        engine.target[k].density=v
    return engine


def bolos_run(engine,td):
    with np.errstate(divide="ignore",invalid="ignore",over="ignore",under="ignore"):
        engine.EN=td*1e-21
        engine.init()
        f=engine.converge(engine.maxwell(3.),maxn=250,rtol=1e-7)
        ion=sum(target.density*engine.rate(f,process) for target,process in engine.iter_growth())
        return np.array([engine.mean_energy(f),engine.mobility(f),engine.diffusion(f),ion])


def compare(n=3000,fields=(30,60,100,200),mixtures=(0.,.1,1.)):
    logging.getLogger().setLevel(logging.ERROR)
    xs=CrossSections(n=n,max_ev=120.)
    for frac in mixtures:
        mix={k:v for k,v in dict(Ar=1-frac,N2=frac).items() if v>0}
        b=bolos_init(xs,mix)
        t=perf_counter()
        data=xs.solve(mix,fields)
        elapsed=(perf_counter()-t)/len(fields)
        for j,td in enumerate(fields):
            t=perf_counter()
            ref=bolos_run(b,td)
            bref=perf_counter()-t
            ion=sum(v*data["rates"][k+"_ion"][j] for k,v in mix.items())+frac*data["rates"]["N2_di"][j]
            val=np.array([data["energy_ev"][j],data["mobility_N"][j],data["diffusion_N"][j],ion])
            er=val/ref-1
            entry=dict(n2=frac,td=td,n=n,batch_seconds_per_case=elapsed,bolos_seconds=bref)
            for k,v,r,e in zip(("mean_ev","muN","DN","ion_m3s"),val,ref,er):
                entry.update({k:v,"bolos_"+k:r,"error_"+k:e})
            print(frac,td,"relative %",np.round(er*100,3),flush=True)
            yield entry


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--n",type=int,default=3000)
    parser.add_argument("--output",type=Path,default=Path("validation/swarm.csv"))
    args=parser.parse_args()
    rows=list(compare(n=args.n))
    with args.output.open("w",encoding="utf8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
