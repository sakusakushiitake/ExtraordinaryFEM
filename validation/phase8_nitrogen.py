"""Spatial He/N2 SWP checks. Keep power plane, mesh and Penning controls distinct."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Project, Result
from extraordinaryfem.refinement import profile_change
from validation.phase8_oxygen import evaluate


def cases():
    yield "base", None, {}
    yield "low_rate", "base", dict(he_penning=5.e-17)
    yield "no_molecular_penning", "base", dict(he_penning=0.)
    yield "grid6", "base", dict(size=.006)
    yield "grid45", "grid6", dict(size=.0045)
    yield "pressure", "base", dict(wave_pressure=3.)
    yield "energy600", "base", dict(energy_cells=600)
    yield "energy2400", "base", dict(energy_cells=2400)
    yield "seed", None, dict(ne_initial=1.e16,te_initial=2.2)
    yield "helium", None, {}
    yield "nitrogen1", None, {"gas.N2":.01,"te_initial":3.2}
    yield "nitrogen1_continued", "helium", {"gas.N2":.01}
    yield "nitrogen50", "base", {"gas.N2":.5}
    yield "nitrogen100", None, {"gas.N2":1.,"te_initial":1.8}
    yield "incident", "base", dict(microwave_reference="incident")
    yield "30Pa", None, dict(pressure=30.,te_initial=2.,ne_initial=1.e16)
    yield "30Pa-continued", "base", dict(pressure=30.)


def run(output):
    output.mkdir(exist_ok=True,parents=True)
    info=dict(schema="phase8-he-n2-v1",rows=[],experimentally_validated=False,recommendation_eligible=False)
    results={}
    for label,parent,options in cases():
        template="swp_he" if label=="helium" else "swp_he_n2"
        row=dict(case=label,requested_parent=parent,options=options,template=template)
        try:
            p=Project.from_template(template).set_parameters(**options)
            initial=results.get(parent)
            row.update(parent=parent if initial else None,parameters=p.model.parameters.model_dump())
            r=p.solve(initial=initial)
            saved=Result.load(r.export(output/(label+".h5")))
            if saved.solution_id()!=r.solution_id():
                raise AssertionError("HDF5 changed the SWP solution")
            row.update(evaluate(saved))
            if row["converged"]:
                results[label]=saved
                baseline=initial if label.startswith("grid") else results.get("base")
                if baseline and label in ("grid6","grid45","seed","pressure","low_rate","no_molecular_penning",
                                          "energy600","energy2400"):
                    ref=evaluate(baseline)["metrics"]
                    row["relative"]={k:v/ref[k]-1. for k,v in row["metrics"].items() if ref[k]}
                    row["profile_l2"]={k:profile_change(baseline,saved,k) for k in ("ion_flux","N_flux")}
                    if label.startswith("grid"):
                        row["grid_verified"]=bool(max(abs(row["relative"][k]) for k in
                            ("ne_avg","incident","ion_flux","N_flux","N_avg"))<=.02 and
                            max(row["profile_l2"].values())<=.05)
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            row.update(error=str(exc),converged=False)
        info["rows"].append(row)
        (output/"nitrogen.json").write_text(json.dumps(info,allow_nan=False),encoding="utf-8")
        print(label,row.get("converged"),row.get("iterations"),row.get("error"),
              row.get("metrics",{}).get("ne_avg"),row.get("grid_verified"),flush=True)
    if not {"base","helium"}<=results.keys():
        raise SystemExit("The pure or binary reference failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    run(p.parse_args().output)
