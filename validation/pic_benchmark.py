"""Evaluate RF PIC/MCC results by both source codes and the average PIC profile."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from extraordinaryfem import Project, Result

BASE=Path(__file__).resolve().parent
METHODS=("PIC-ITAP","PIC-INP","Fluid-DDAn","Fluid-DDA53")
CASES={20:90.,40:70.,80:60.}
# Becker et al., Table 6. Current is compared at the fundamental, and
# hence does not include higher harmonics in a waveform peak.
TABLE6={20:(10.1,1.90e15,.74e18),40:(10.1,2.16e15,.69e18),80:(10.9,2.59e15,.71e18)}
SCALARS=("pic_current_density_peak","pic_ni_max","pic_ion_flux")

def settings(pressure):
    return dict(pic_particles=11000,pic_steps=1024 if pressure==20 else 2048,
           pic_cycles={20:1800,40:2600,80:4000}[pressure],pic_average=250,ne_initial=1.2e15)

def compare(result):
    p=result.model.parameters
    pressure=int(p.pressure)
    chemistry=result.metadata.get("chemistry",{})
    if chemistry.get("revision")!="ar-fig3-r2" or chemistry.get("ion_model")!=p.pic_ion_fit:
        raise ValueError("Old or unknown Ar collision data revision. Recompute the PIC run.")
    if (p.mode!="pic" or p.pressure not in CASES or p.bias_voltage!=CASES[pressure] or
        p.bias_frequency!=13.56e6 or p.voltage or p.pic_blocking or result.model.geometry.gap!=.025 or
        p.gas_temperature!=300. or p.secondary_emission!=0. or p.pic_cross_sections!="becker"):
        raise ValueError("Physical setup differs from Becker et al., Tables 1 and 4")
    f=BASE/"reference"/f"argon{pressure}.csv"
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    if sha not in (f.parent/"README.md").read_text(encoding="utf8"):raise ValueError("Reference hash mismatch")
    data=np.loadtxt(f,delimiter=",",skiprows=1)
    s=result.series
    x=data[:,0]
    pred=np.interp(x,s["pic_z"]/.025,s["pic_ni"])*1.e-15
    reference=np.mean(data[:,1:3],axis=1)
    def errors(y):
        return dict(relative_l2=float(np.linalg.norm(pred-y)/np.linalg.norm(y)),
                    peak_error=float(np.max(pred)/np.max(y)-1.),
                    integral_error=float(np.trapezoid(pred,x)/np.trapezoid(y,x)-1.))
    stats={k:v for k,v in result.stats.items() if k.startswith("pic_") or
               k in ("energy_error","particle_error","core_seconds","ne_avg","bias_power")}
    out=dict(chemistry=chemistry,pressure_Pa=pressure,voltage_peak_V=p.bias_voltage,reference=sha,
             convergence=result.convergence,warnings=result.warnings,stats=stats,
             parameters={k:v for k,v in p.model_dump().items() if k.startswith("pic_") or k in ("random_seed","ne_initial","electron_max_ev","electron_energy_bins")},
             comparison={k:errors(col) for k,col in zip(METHODS,data[:,1:].T)},
             pic_average=errors(reference),peak_1e15=float(np.max(pred)),
             reference_peak_1e15=float(np.max(reference)))
    out["table_6"]={name:dict(reference=value,computed=stats[name],relative_error=stats[name]/value-1.)
                    for name,value in zip(SCALARS,TABLE6[pressure])}
    return out,zip([pressure]*len(x),x,pred,*data[:,1:].T)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=Path(".cache/becker"))
    ap.add_argument("--output",type=Path,default=BASE)
    ap.add_argument("--pressure",type=int,nargs="+",choices=list(CASES),default=list(CASES))
    ap.add_argument("--load",action="store_true")
    ap.add_argument("--fine",action="store_true")
    ap.add_argument("--splitting",choices=("centered","end"),default="centered")
    ap.add_argument("--ion-fit",choices=("becker_figure","phelps_1994"),default="becker_figure")
    ap.add_argument("--seed",type=int,default=237)
    ap.add_argument("--particles",type=int)
    ap.add_argument("--steps",type=int)
    args=ap.parse_args()
    args.results.mkdir(parents=True,exist_ok=True)
    args.output.mkdir(parents=True,exist_ok=True)
    records=[]
    rows=[]
    for pressure in args.pressure:
        name=f"pic_ar_{pressure}pa"
        path=args.results/(name+".h5")
        if args.load:
            r=Result.load(path)
        else:
            params=settings(pressure)
            if args.fine:params.update(pic_cells=256,pic_steps=3072 if pressure==20 else 4096,pic_particles=33000)
            if args.steps:params["pic_steps"]=args.steps
            if args.particles:params["pic_particles"]=args.particles
            params.update(random_seed=args.seed,pic_splitting=args.splitting,pic_ion_fit=args.ion_fit)
            model=Project.from_template(name).set_parameters(**params)
            def progress(i,info):
                if i%100==0:print(pressure,i,info["ne_avg"],info["elapsed"],flush=True)
            r=model.solve(progress=progress,checkpoint=path.with_suffix(".npz"))
            r.export(path)
        record,profile=compare(r)
        print(name,record["pic_average"],record["convergence"],r.warnings,flush=True)
        rows.extend(profile);records.append(record)
    (args.output/"pic_comparison.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf8")
    with (args.output/"pic_profiles.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["pressure_Pa","z/d","ExtraordinaryFEM",*METHODS])
        writer.writerows(rows)

if __name__=="__main__":main()
