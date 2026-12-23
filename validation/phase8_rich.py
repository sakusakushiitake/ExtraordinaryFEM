"""Continue hydrogen-rich solutions in pressure with gas heating active.

The first state at 5 Pa comes from an independent isothermal solve.
An inadmissible iterate never serves as the source of a new trial.
"""
import argparse
import json
from pathlib import Path

from extraordinaryfem import Project,Result
from validation.phase8_oxygen import evaluate


def sweep(root):
    folder=root/"rich"
    folder.mkdir(exist_ok=True)
    rows=[]
    for diluent in ("argon","helium"):
        for level in (90,100):
            name=f"{diluent}-{level}"
            source=root/(diluent+"-hydrogen-averaged")/f"cold5-{level}.h5"
            seed=Result.load(source)
            if not seed.assessment["numerical_converged"] or not seed.assessment["conservation_passed"]:
                raise ValueError("Invalid initial hydrogen state")
            lo,hi=None,10.
            for attempt in range(7):
                pressure=(5.,7.5,10.)[attempt] if attempt<3 else (lo+hi)/2.
                if attempt>1 and lo is not None and hi-lo<=.625:break
                if attempt==2 and hi<10.:continue
                row=dict(diluent=diluent,H2=level*.01,pressure_Pa=pressure,initial=seed.solution_id(),
                         initial_pressure_Pa=seed.model.parameters.pressure,gas_heat=True)
                p=Project(seed.model).set_parameters(pressure=pressure,gas_heat=True,max_iterations=1000)
                try:
                    r=p.solve(initial=seed)
                    row.update(evaluate(r))
                    if row["converged"]:
                        lo=pressure
                        row["min_potential_V"]=float(min(r.nodes["potential"][r.mesh.kernel.gas_nodes]))
                        seed=Result.load(r.export(folder/f"{name}-{pressure:g}.h5"))
                        if seed.solution_id()!=row["solution_id"]:
                            raise ArithmeticError("Solution changed on export")
                    elif "potential_limit" in r.warnings:
                        ids=r.mesh.kernel.gas_nodes
                        pos=ids[r.nodes["potential"][ids].argmin()]
                        row["limiting_node_m"]=r.mesh.points[pos].tolist()
                except (RuntimeError,ValueError) as err:
                    row.update(converged=False,error=str(err))
                if not row["converged"]:hi=pressure
                rows.append(row)
                print(name,pressure,row["converged"],row.get("min_potential_V"),row.get("error"),flush=True)
                (folder/"pressure.json").write_text(json.dumps(dict(rows=rows,experimentally_validated=False,
                    recommendation_eligible=False),allow_nan=False),encoding="utf-8")
                if lo is None or lo==10.:break


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    sweep(parser.parse_args().root)
