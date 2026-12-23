"""Carrier and mesh controls for the fixed absorbed-power feedback experiment."""
from pathlib import Path
import argparse
import json
import numpy as np

from extraordinaryfem import Result
from extraordinaryfem.refinement import integrals, profile_change
from validation.phase6_axis import case, snapshot


def compare(a,b):
    out = dict(ne=b.stats["ne_avg"]/a.stats["ne_avg"]-1.)
    for k in ("N_flux","ion_flux"):
        out[k] = b.wafer.uniformity(k)["mean"]/a.wafer.uniformity(k)["mean"]-1.
        out[k+"_L2"] = profile_change(a,b,k)
    if a.mesh.digest == b.mesh.digest:
        vol = integrals(a.mesh)[1]
        out["heat_shift"] = float(vol@abs(a.cells["q_mw"]-b.cells["q_mw"])/(2*a.stats["absorbed"]))
    return out


def experiment(directory):
    records = []
    for power in (100,200,300,400):
        base = Result.load(directory/f"feedback-up-{power}.h5")
        data = dict(power=power, feedback=snapshot(base), controls={})
        if not base.assessment["numerical_converged"] or not base.assessment["conservation_passed"]:
            raise ValueError("Missing valid source")
        linear = case(power).set_parameters(wave_response="linear").solve()
        if linear.assessment["numerical_converged"] and linear.assessment["conservation_passed"]:
            data["linear_to_nonlinear"] = compare(linear,base)
        else:
            data["linear_failed"] = linear.warnings
        print(power, "linear", data.get("linear_to_nonlinear"), flush=True)
        if power in (100,300):
            for label, size, h in (("third",.005,3),("seventh",.005,7),("refined",.004,5)):
                try:
                    r = case(power, size=size,order=h).solve(initial=base)
                    row = snapshot(r)
                    if row["converged"] and row["conservation"]:
                        row["relative"] = compare(base,r)
                except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                    row = dict(error=str(exc), converged=False)
                data["controls"][label] = row
                print(power,label,row.get("converged"),row.get("reason",row.get("error")),flush=True)
        records.append(data)
        (directory/"controls.json").write_text(json.dumps(records,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path)
    experiment(parser.parse_args().sweep)
