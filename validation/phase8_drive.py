"""Compare commanded and absorbed power on converged, unmatched and retuned SWP loads."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Project, Result
from validation.phase8_oxygen import evaluate


CASES={"swp_he":"helium-nitrogen/helium","swp_he_n2":"helium-nitrogen/base",
       "swp_ar_o2":"oxygen/default","swp_he_o2":"helium-oxygen/default",
       "swp_ar_h2":"argon-hydrogen-averaged/base","swp_he_h2":"helium-hydrogen-averaged/base"}


def run(root):
    path=root/"drive"
    path.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,filename in CASES.items():
        source=Result.load(root/(filename+".h5"))
        if not source.assessment["numerical_converged"] or not source.assessment["conservation_passed"]:
            raise ValueError("Invalid reference discharge")
        row=dict(template=name,source=source.solution_id(),gas=source.model.parameters.gas,
                 required_incident_W=source.stats["incident"],reference_absorbed_W=source.stats["absorbed"])
        try:
            for mode in ("off","automatic"):
                wave=source.wave_solution(microwave_reference="incident",microwave_power=500.,matching=mode)
                if not wave.assessment["conservation_passed"]:
                    raise ValueError("TM balance failed")
                row[mode]=dict(absorbed=wave.stats["absorbed"],reflected=wave.stats["reflected"],
                               incident=wave.stats["incident"],feed_forward=wave.stats.get("feed_forward"),
                               warnings=wave.warnings)
            p=Project(source.model).set_parameters(microwave_reference="incident",microwave_power=500.,
                                                    matching="automatic")
            r=p.solve(initial=source)
            if not r.assessment["numerical_converged"]:
                row["first_attempt"]=evaluate(r)
                row["retry_relaxation"]=.06
                r=p.set_parameters(relaxation=.06).solve(initial=source)
            check=Result.load(r.export(path/(name+".h5")))
            if check.solution_id()!=r.solution_id():
                raise AssertionError("HDF5 changed the solution")
            row["retuned"]=evaluate(check)
            if check.stats["feed_forward"]>10*check.stats["incident"] and "strong_matching" not in check.warnings:
                raise AssertionError("Missing circulating power warning")
            if row["retuned"]["converged"]:
                row["feed_forward"]=check.stats.get("feed_forward")
                row["retuned"]["reference_ratio"]=check.stats["ne_avg"]/source.stats["ne_avg"]
        except (ValueError,RuntimeError,ArithmeticError) as exc:
            row["error"]=str(exc)
        print(name,row.get("off",{}).get("absorbed"),row.get("automatic",{}).get("absorbed"),
              row.get("retuned",{}).get("metrics",{}).get("absorbed"),row.get("error"),flush=True)
        rows.append(row)
        (path/"power.json").write_text(json.dumps(dict(
            schema="tm-retuned-v1",rows=rows,experimentally_validated=False,
            recommendation_eligible=False),allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path,help="Directory containing the phase 8 archives")
    run(parser.parse_args().root)
