"""Check whether the nonlinear/linear contrast survives transport-grid refinement."""
from argparse import ArgumentParser
import json
from pathlib import Path

from extraordinaryfem import Result
from extraordinaryfem.axis_harmonics import coupled
from validation.phase6_axis import case, snapshot
from validation.phase6_controls import compare


def run(directory,source,powers,direct=False):
    directory.mkdir(exist_ok=True,parents=True)
    rows=[]
    for power in powers:
        previous=Result.load(source/f"feedback-up-{power}.h5")
        for size in (.004,.003,.0025,.002):
            row=dict(power=power,size_m=size,previous_size_m=previous.model.mesh.size)
            try:
                project=case(power,size=size).set_parameters(max_iterations=1200)
                result=(coupled(project,initial=previous,amplitude_continuation=False) if direct
                        else project.solve(initial=previous))
                row.update(snapshot(result),nodes=len(result.mesh.points))
                row["continued_passes"]=sum(bool(v.get("response",{}).get("amplitude_continued"))
                                             for v in result.metadata["nonlinear_swp"]["history"])
                print(power,size,row["converged"],row["reason"],flush=True)
                if row["converged"] and row["conservation"]:
                    row["grid"]=compare(previous,result)
                    row["grid_verified"]=bool(max(abs(row["grid"][k]) for k in ("ne","N_flux","ion_flux"))<=.02
                        and max(row["grid"][k] for k in ("N_flux_L2","ion_flux_L2"))<=.05)
                    row["pressure_resolved"]=row["pressure_coarse_fraction"]<=.01
                    result.export(directory/f"{power}-{size*1e6:g}.h5")
                    previous=result
                    linear=project.set_parameters(wave_response="linear").solve(initial=result)
                    if linear.assessment["numerical_converged"] and linear.assessment["conservation_passed"]:
                        row["linear_to_nonlinear"]=compare(linear,result)
                    else:
                        row["linear_failed"]=linear.warnings
            except (ValueError,RuntimeError,ArithmeticError) as err:
                row.update(error=str(err))
                print(power,size,str(err),flush=True)
            rows.append(row)
            (directory/"mesh.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("--powers",type=int,nargs="+",choices=(100,200,300,400),default=[100,300,400])
    p.add_argument("--direct",action="store_true",help="Disable amplitude continuation for the initial comparison")
    args=p.parse_args()
    run(args.directory,args.source,args.powers,args.direct)
