"""Repeat the two rich-mixture pressure steps without advancing failed states."""
import json
from pathlib import Path

from extraordinaryfem import Project, Result


def run():
    root=Path("runs/phase8")
    rows=[]
    for gas,previous,target in (("argon",6.875,7.5),("helium",9.375,10.),
                                ("argon",5.,7.5),("helium",7.5,10.)):
        seed=Result.load(root/"rich"/f"{gas}-90-{previous:g}.h5")
        if not all(seed.assessment[k] for k in ("numerical_converged","conservation_passed")):
            raise ValueError("Invalid continuation state")
        p=Project(seed.model).set_parameters(pressure=target,gas_heat=True,max_iterations=1000)
        r=p.solve(initial=seed)
        stages=[{k:v for k,v in stage.items() if k!="timing"} for stage in r.metadata["continuation_stages"]]
        rows.append(dict(path="original_jump" if target-previous>1 else "short_step",diluent=gas,H2=.9,initial_pressure_Pa=previous,pressure_Pa=target,
                         initial=seed.solution_id(),warnings=r.warnings,stages=stages))
        print(gas,target,stages[-1],flush=True)
    (root/"h2_limit_diagnosis.json").write_text(json.dumps(dict(rows=rows,
        recommendation_eligible=False),allow_nan=False),encoding="utf8")


if __name__=="__main__":
    run()
