"""One-at-a-time sensitivity to the ambiguous Ar 3d label. No fit to data."""
import json
import argparse
from pathlib import Path
import numpy as np
from extraordinaryfem import Project, Result, chemistry

def run(folder=Path(".cache/ar_levels"),output=Path(__file__).with_suffix(".json"),load=False):
    folder.mkdir(parents=True,exist_ok=True)
    gas={"Ar":.9,"N2":.1}
    rows=[]
    N=10./(chemistry.KB*300)
    levels=[2.,2.5,3.,3.5,4.,4.5]
    groups=chemistry.duplicate_groups(chemistry.load())
    assert groups==[[128,129]]
    for omit in ([],[128],[129]):
        key=chemistry.select(chemistry.BUILTIN,omit)
        xs=chemistry.CrossSections(key,tg=300,n=3000)
        b=xs.inverse(gas,levels,0.,N,2*np.pi*915.e6/N)
        rates={k:b["rates"][k].tolist() for k in ("Ar_ion","Ar_meta","Ar_exc","Ar_loss","N2_diss","N2_ion")}
        chambers=[]
        for name in ("swp_50ohm","swp_915_ring"):
            p=Project.from_template(name)
            p.model.chemistry=key
            target=folder/f"{name}-{omit[0] if omit else 'all'}.h5"
            if load:
                r=Result.load(target)
                assert r.model==p.model
            else:
                r=p.solve()
                r.export(target)
            item=dict(name=name,converged=r.convergence["converged"],warnings=r.warnings,
                      metrics={k:float(r.stats[k]) for k in ("ne_avg","absorbed","Te_volume_average")},
                      ion=r.wafer.uniformity("ion_flux"),N=r.wafer.uniformity("N_flux"))
            print(key,item,flush=True)
            chambers.append(item)
        rows.append(dict(key=key,omitted=omit,rates=rates,reactors=chambers))
    report=dict(source=chemistry.metadata(),temperature_ev=levels,frequency_hz=915.e6,pressure_pa=10.,
                candidates=[chemistry.load()[i].info for i in groups[0]],zero_based=True,cases=rows,
                note="Screening meshes. Sensitivity to two records, not a measurement or uncertainty bound.")
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load",action="store_true")
    run(**vars(parser.parse_args()))
