"""Factorial sensitivity of the Ar swarm to three scattering inputs."""
import argparse
import json
from pathlib import Path
from itertools import product
import numpy as np
from extraordinaryfem import SwarmStudy
from .drift import SAMPLES,BASE,SOURCES


def run(folder=Path(".cache/ar_sensitivity"),output=BASE/"argon_swarm.json",load=False):
    folder.mkdir(exist_ok=True,parents=True)
    records=[]
    means=[]
    labels=("elastic","excitation","ionization")
    for code in product((0,1),repeat=3):
        key="".join(map(str,code))
        replace=[k for k,x in zip(labels,code) if x]
        batch=[]
        for td,W,rate in SAMPLES["Ar"]:
            study=SwarmStudy(gas={"Ar":1.},ar_replacements=replace,field_td=td,temperature=293.,
               per_batch=1024,batches=12,seed=823,frames=512,burn_frames=256,energy_bins=9600)
            path=folder/f"{key}_{td}.json"
            if load:
                entry=json.loads(path.read_text(encoding="utf8"))
                assert entry["settings"]==study.model_dump(mode="json")
            else:
                entry=study.report()
                entry.pop("series")
                path.write_text(json.dumps(entry,indent=2,allow_nan=False)+"\n",encoding="utf8")
            obs=entry["stats"]
            err=obs["bulk_velocity"]/W-1
            batch.append(dict(code=key,td=td,bulk_error=err,flux_error=obs["flux_velocity"]/entry["two_term"]["flux_velocity"]-1,
                rate_error=obs["ion_m3s"]/rate-1,bulk_se_relative=obs["se_bulk_velocity"]/W,
                flux_mps=obs["flux_velocity"],bulk_mps=obs["bulk_velocity"],observed_mps=W,
                mean_ev=obs["mean_ev"],ion_m3s=obs["ion_m3s"],effective_rate=rate,events=obs["ions"],warnings=entry["warnings"]))
        e=np.array([x["bulk_error"] for x in batch])
        means.append(dict(code=key,replaced=replace,median=float(np.median(abs(e))),maximum=float(abs(e).max()),
                          RMS=float(np.sqrt(e@e/len(e)))))
        records.extend(batch)
        print(key,means[-1],flush=True)
    effects=[]
    for i,label in enumerate(labels):
        for td,_,_ in SAMPLES["Ar"]:
            subsets=[[x["bulk_error"] for x in records if x["td"]==td and x["code"][i]==flag] for flag in ("0","1")]
            effects.append(dict(td=td,channel=label,mean_change=float(np.mean(subsets[1])-np.mean(subsets[0]))))
    report=dict(measurement=SOURCES["Ar"],baseline="https://doi.org/10.5281/zenodo.8192503",
                alternative="https://doi.org/10.1088/0963-0252/8/3/201",codes=list(labels),
                notes=["Set bits substitute the analytic fit with thresholds as in the Becker benchmark.",
                       "Mixed sets are diagnostics. No self-consistency of the resulting cross sections is assumed.",
                       "Each main effect is the signed change of relative bulk speed averaged over the other switches.",
                       "No in situ data. Reusing the same measurement to select channels is not independent validation."],
                errors=means,effects=effects,cases=records)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path(".cache/ar_sensitivity"))
    parser.add_argument("--output",type=Path,default=BASE/"argon_swarm.json")
    parser.add_argument("--load",action="store_true")
    run(**vars(parser.parse_args()))
