"""Short-time NHx sensitivity at a prescribed 915 MHz electron distribution.

This is a closed reference reactor. The two Ar/NH3 percentages reflect
experimental inlet settings only. E/N and initial densities are assumed.
"""
from pathlib import Path
import argparse
import json

from extraordinaryfem import AmmoniaExposure,ElectronMixture

GASES={"argon3":{"Ar":.97,"NH3":.03},"argon5":{"Ar":.95,"NH3":.05},"ammonia":{"NH3":1.},
       "binary":{"N2":.25,"H2":.75},"ternary":{"N2":.25,"H2":.70,"NH3":.05}}
WALL=dict(ion_wall_s=1.e4,area_per_volume=25.,sites_m2=1.e19)
SEED=dict(H=.1,NH2=.1)


def scenarios():
    yield "gas",{}
    yield "return",dict(ion_wall_s=1.e4)
    yield "vacant",WALL
    yield "loaded",WALL|dict(initial_coverage=SEED)
    yield "partial",WALL|dict(initial_coverage=SEED,dissociation_yield=.5)


def run(folder):
    folder.mkdir(parents=True,exist_ok=True)
    output=folder/"ammonia.json"
    rows=[]
    for name,gas in GASES.items():
        # N2 on its tabulated effective cross section has a small negative
        # elastic remainder near 0.8 eV on certain energy grids. Keep the
        # rejection policy and make a separate, flagged sensitivity test.
        for grid in ("uniform","refined"):
            cfg=dict(pressure=8.,temperature=350.,frequency=915.e6,bins=3200,energy_grid=grid)
            try:
                table=ElectronMixture(gas=gas,**cfg).prepare()
            except ValueError as exc:
                if "negative elastic reconstruction" not in str(exc):raise
                cfg["effective_policy"]="raise_total"
                table=ElectronMixture(gas=gas,**cfg).prepare()
            for tag,setup in scenarios():
                record=dict(feed=name,case=tag,gas=gas,**cfg)
                try:
                    for n in (128,256,512,1024):
                        r=table.ammonia(1500.,5.e16,exposure=AmmoniaExposure(steps=n,duration_s=1.e-7,**setup))
                        if r["converged"]:break
                    if not r["balances_passed"]:raise AssertionError("NHx inventory mismatch")
                    if r["converged"]:
                        (folder/f"{name}-{grid}-{tag}.json").write_text(json.dumps(r,allow_nan=False),encoding="utf-8")
                        record.update({k:r[k] for k in ("density_m3","coverage","surface_NH3_m3","NH3_change_m3",
                                      "ion_fraction","max_neutral_change","max_ionization")})
                        if tag=="loaded":record["history"]=r["history"]
                    record.update({k:r[k] for k in ("initial_ne","field_td","temperature_eV","steps","exposure",
                        "warnings","mechanism_digest","timestep_change","timestep_verified","inventory_errors","converged")})
                    record["reaction_count"]=len(r["reactions"])
                except (RuntimeError,ValueError,ArithmeticError) as err:
                    record.update(converged=False,error=str(err))
                rows.append(record)
                print(name,grid,tag,record.get("steps"),record["converged"],record.get("error",""),flush=True)
                output.write_text(json.dumps(dict(schema="ammonia-controls-v1",rows=rows,
                    experimentally_validated=False,recommendation_eligible=False),allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
