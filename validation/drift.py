"""Independent swarm trajectories, equilibrium two-term EEDF and drift-tube observations.

A pulsed Townsend velocity refers to motion of the ensemble centre.
Only the bulk observable is compared to that measurement. The two-term
flux mobility is compared to the MC time integral of the flux velocity.
"""
import argparse
from pathlib import Path
import json
from extraordinaryfem import SwarmStudy

BASE=Path(__file__).resolve().parent
SOURCES={
    "Ar":"https://plasma.szfki.kfki.hu/~zoli/pdfs/JPD_2016_Korolov_drift_tube_measurements.pdf#page=10",
    "N2":"https://doi.org/10.1088/0022-3727/45/48/485201",
}
# SI conversion of selected observations. E/N in Td. The velocity
# data and effective rates are from Tables A1 and A3 of Korolov et al.,
# and Table 2 of Dahl et al. Near-zero effective rates are not compared.
SAMPLES={
    "Ar":[(30.78,26100,.6e-18),(50.75,42300,5.9e-18),(89.38,69200,3.9e-17),
          (131.9,97900,1.2e-16),(193.8,137000,3.4e-16),(298.7,207000,9.5e-16)],
    "N2":[(45.,56030,None),(75.,83580,None),(95.,103000,.53e-18),
          (112.5,121000,2.44e-18),(137.5,147100,10.52e-18),(172.5,182300,34.96e-18)],
}
MIX=[(0.,30.),(0.,100.),(0.,200.),(13.56e6,40.),(13.56e6,100.),
     (915.e6,500.),(915.e6,900.),(915.e6,1600.),(2.e9,2000.),(2.45e9,3000.)]


def run(folder=Path(".cache/drift"),output=BASE/"drift.json",load=False,per_batch=2048,batches=16,energy_bins=9600):
    from statistics import median
    folder.mkdir(exist_ok=True,parents=True)
    rows=[]
    def compare(name,td,temp,f,obs,rate):
        gas={name:1.} if name!="mixture" else {"Ar":.9,"N2":.1}
        study=SwarmStudy(field_td=td,gas=gas,temperature=temp,frequency=f,energy_bins=energy_bins,
                         per_batch=per_batch,batches=batches,frames=512,burn_frames=256,seed=237)
        dest=folder/f"case-{len(rows)}.json"
        if load:
            v=json.loads(dest.read_text(encoding="utf8"))
            if SwarmStudy.model_validate(v["settings"])!=study:raise ValueError("Swarm configuration mismatch")
        else:
            v=study.solve()
            del v["series"]
            dest.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n",encoding="utf8")
        s=v["stats"]
        ref=v["two_term"]
        comparison={key:s[key]/ref[refkey]-1. for key,refkey in
                    (("mean_ev","energy_ev"),("mobility_N","mobility_N"),
                     ("mobility_imag_N","mobility_imag_N"),("ion_m3s","ion_m3s")) if ref[refkey]!=0.}
        v.update(target=name,vs_two_term=comparison)
        if obs:
            measured=dict(bulk_mps=obs,relative=s["bulk_velocity"]/obs-1.)
            if rate:measured.update(effective_rate=rate,rate_relative=s["ion_m3s"]/rate-1.)
            v.update(vs_observation=measured)
        print(name,td,f,"bulk",round(s["bulk_velocity"]),round(s["se_bulk_velocity"]),"flux mu rel",
              round(comparison["mobility_N"],4),"bulk relative",
              round(s["bulk_velocity"]/obs-1.,4) if obs else "-",v["warnings"],flush=True)
        rows.append(v)
    for gas,table in SAMPLES.items():
        for td,w,k in table:
            compare(gas,td,293. if gas=="Ar" else 296.5,0.,w,k)
    for f,td in MIX:
        compare("mixture",td,300.,f,None,None)
    report=dict(sources=SOURCES,notes=[
        "Ar at 293 K. N2 uses the midpoint of the measured 293 to 300 K range.",
        "Uniform gas at 10 Pa at the same E/N, binary collisions only. Measured pressures are not matched.",
        "Model includes direct and dissociative ionization. Measured ionization is effective and can include other mechanisms.",
        "The DC velocities are bulk observables. No measured mixture or AC data in this comparison.",
        "Quoted standard errors are over independent batches, and do not bound physical or discretization uncertainty."],
        rows=rows)
    for name in SAMPLES:
        y=[abs(v["vs_observation"]["relative"]) for v in rows if v["target"]==name]
        report[name]=dict(count=len(y),median_abs_bulk=median(y),maximum_abs_bulk=max(y))
        print(name,report[name],flush=True)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load",action="store_true")
    parser.add_argument("--folder",type=Path,default=Path(".cache/drift"))
    parser.add_argument("--output",type=Path,default=BASE/"drift.json")
    parser.add_argument("--per-batch",type=int,default=2048)
    parser.add_argument("--batches",type=int,default=16)
    parser.add_argument("--energy-bins",type=int,default=9600)
    run(**vars(parser.parse_args()))
