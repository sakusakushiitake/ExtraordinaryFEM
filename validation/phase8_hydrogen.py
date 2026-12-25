"""Ar/H2 and He/H2 SWP chemistry, grid, control-volume and collision checks."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Project, Result
from extraordinaryfem.refinement import profile_change
from extraordinaryfem.general_plasma import GeneralPlasmaCache, _chemistry
from validation.phase8_oxygen import evaluate


def collisions(template):
    p=Project.from_template(template).model.parameters
    cache=GeneralPlasmaCache(p,_chemistry(p))
    state=cache.state([.1,.03,300.],2.2)
    rows=[]
    for td in (500.,2500.):
        pair=[]
        for scheme in ((),("H2",)):
            cache.thermal_rotation=scheme
            gas=cache._gas(state)
            _,raw=cache._record(gas,td,cache._options(state),retain=True)
            if abs(raw["energy_error"])>1.e-7 or abs(raw["normalization_error"])>1.e-8:
                raise ValueError("Failed electron moment check")
            pair.append({k:raw[k] for k in ("temperature","ionization_N","attachment_N","mobility_ac_real_N")})
        rows.append(dict(field_td=td,explicit=pair[0],faces=pair[1],
                         change={k:v/pair[0][k]-1. for k,v in pair[1].items()}))
    return rows


def cases(he):
    yield "base", None, {}
    yield "energy1200","base",dict(energy_cells=1200)
    yield "energy4800","base",dict(energy_cells=4800)
    yield "grid6","base",dict(size=.006)
    yield "grid45","grid6",dict(size=.0045)
    yield "seed",None,dict(ne_initial=2.e16)
    yield "wall","base",dict(wall_h_recombination=.02)
    if he:
        yield "penning_upper","base",dict(he_h2_penning_fraction=1.)
    yield "hydrogen50", None, {"gas.H2":.5}
    yield "hydrogen90", "hydrogen50", {"gas.H2":.9}
    yield "pure", "hydrogen90", {"gas.H2":1., "te_initial":1.55,"ne_initial":5.e15}
    for x in (.9,1.):
        yield f"cold5-{100*x:g}",None,{"gas.H2":x,"pressure":5.,"te_initial":2.,"gas_heat":False}
    yield "diluent", None, {"gas.H2":0.,"te_initial":4. if he else 2.2,"ne_initial":5.e16 if he else 1.e16}
    yield "incident","base",dict(microwave_reference="incident")


def run(output,template,reuse=False):
    output.mkdir(exist_ok=True,parents=True)
    info=dict(schema="phase8-hydrogen-v1",template=template,rows=[],collisions=collisions(template),
              experimentally_validated=False)
    results={}
    for label,parent,options in cases(template=="swp_he_h2"):
        row=dict(case=label,requested_parent=parent,options=options)
        initial=results.get(parent)
        try:
            p=Project.from_template(template).set_parameters(**options)
            row.update(parent=parent if initial else None,parameters=p.model.parameters.model_dump())
            archive=output/(label+".h5")
            if reuse and archive.is_file():
                saved=Result.load(archive).verify()
                if saved.model.frozen_kinetics()!=p.model.frozen_kinetics():
                    raise ValueError("Stale model")
            else:
                r=p.solve(initial=initial)
                saved=Result.load(r.export(archive)).verify()
                if saved.solution_id()!=r.solution_id():
                    raise AssertionError("HDF5 changed the SWP solution")
            row.update(evaluate(saved),negative_balance_error=saved.stats.get("negative_balance_error"))
            if row["converged"]:
                results[label]=saved
                baseline=initial if label.startswith("grid") else results.get("base")
                if baseline and label in ("grid6","grid45","seed","energy1200","energy4800","wall","penning_upper"):
                    ref=evaluate(baseline)["metrics"]
                    row["relative"]={k:v/ref[k]-1. for k,v in row["metrics"].items() if ref[k]}
                    row["profile_l2"]={k:profile_change(baseline,saved,k) for k in ("ion_flux","H_flux")}
                    if label.startswith("grid"):
                        row["grid_verified"]=bool(max(abs(row["relative"][k]) for k in (
                            "ne_avg","incident","ion_flux","H_flux","H_avg","alpha_inventory"))<=.02
                            and max(row["profile_l2"].values())<=.05)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            row.update(error=str(exc),converged=False)
        info["rows"].append(row)
        (output/"hydrogen.json").write_text(json.dumps(info,allow_nan=False),encoding="utf-8")
        print(label,row["converged"],row.get("iterations"),row.get("error"),
              row.get("metrics",{}).get("ne_avg"),row.get("grid_verified"),flush=True)
    if "base" not in results:
        raise SystemExit("The base case failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--template",required=True,choices=("swp_he_h2","swp_ar_h2"))
    parser.add_argument("--reuse",action="store_true")
    args=parser.parse_args()
    run(args.output,args.template,args.reuse)
