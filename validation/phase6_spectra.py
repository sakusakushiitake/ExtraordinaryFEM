"""Replay the final harmonic state of each converged R-Z discharge."""
import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Result
from extraordinaryfem.axis_harmonics import AxisResponse, AxisStudy, at_absorbed_power, heating_diagnostics


def replay(path):
    result=Result.load(path)
    p=result.model.parameters
    axis=AxisResponse(result,AxisStudy(harmonics=p.wave_harmonics))
    response,state=at_absorbed_power(axis,p.microwave_power)
    if state is None or set(response["warnings"])-{"large_modulation"}:
        raise ValueError(f"Cannot reproduce {path.name}")
    applied=result.cells["q_mw"][axis.mask]
    mismatch=float(.5*axis.vol@abs(np.asarray(response["fields"]["heat_w_m3"])-applied)/p.microwave_power)
    if abs(mismatch-result.stats["nonlinear_heat_residual"])>1.e-6 or mismatch>.001:
        raise ValueError("Replayed harmonic response disagrees with the transport solution")
    spectrum=response["spectrum"]
    drag=[s["drag_W"] for s in spectrum]
    if not np.isclose(sum(drag),response["absorbed_W"],rtol=1.e-10):
        raise ArithmeticError("Dissipation spectrum failed")
    if "nonlinear_drag_W" in result.series:
        np.testing.assert_allclose(result.series["nonlinear_drag_W"],drag,rtol=1.e-7,atol=1.e-9)
    return dict(source=result.solution_id(),nodes=len(result.mesh.points),drag_W=drag,
                nonlinear_absorbed_W=response["absorbed_W"],
                nonlinear_heat_residual=mismatch,**heating_diagnostics(result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    rows=[]
    for folder,name in (("updated","feedback"),("continued","mesh")):
        directory=args.root/folder
        for r in json.loads((directory/(name+".json")).read_text(encoding="utf-8")):
            if not r.get("converged") or not r.get("conservation"):
                continue
            power=r["power"]
            file=(f"feedback-{r['branch']}-{power}.h5" if name=="feedback"
                  else f"{power}-{r['size_m']*1e6:g}.h5")
            row=replay(directory/file)
            rows.append(dict(power=power,branch=r.get("branch","refined"),size_m=r.get("size_m",.005),**row))
            print(file,row["nonlinear_heat_shift"],row["nonlinear_coarse_fraction"],sum(row["drag_W"][2:]),flush=True)
            (args.root/"spectra.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
