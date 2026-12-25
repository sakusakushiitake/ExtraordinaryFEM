"""Repeat the two rich-mixture pressure steps without advancing failed states."""
import json
from pathlib import Path

from extraordinaryfem import Project, Result


def run():
    root=Path("runs/phase8")
    rows=[]
    def attempt(seed,gas,target,path,**options):
        if not all(seed.assessment[k] for k in ("numerical_converged","conservation_passed")):
            raise ValueError("Invalid continuation state")
        p=Project(seed.model).set_parameters(pressure=target,gas_heat=True,max_iterations=1000,**options)
        r=p.solve(initial=seed)
        stages=[{k:v for k,v in stage.items() if k!="timing"} for stage in r.metadata["continuation_stages"]]
        rows.append(dict(path=path,diluent=gas,H2=.9,initial_pressure_Pa=seed.model.parameters.pressure,pressure_Pa=target,
                         anderson=p.model.parameters.anderson,
                         converged=r.assessment["numerical_converged"],conservation=r.assessment["conservation_passed"],
                         initial=seed.solution_id(),warnings=r.warnings,stages=stages))
        print(gas,target,path,stages[-1].get("limiter_kind"),flush=True)
        return r

    for gas,previous,target in (("argon",6.875,7.5),("helium",9.375,10.),
                                ("argon",5.,7.5),("helium",7.5,10.)):
        seed=Result.load(root/"rich"/f"{gas}-90-{previous:g}.h5")
        attempt(seed,gas,target,"original_jump" if target-previous>1 else "short_step")
    seed=Result.load(root/"rich/helium-90-9.375.h5")
    conclusion="completed"
    for target in (9.6875,9.84375,10.):
        result=attempt(seed,"helium",target,"ladder")
        if rows[-1]["converged"] and rows[-1]["conservation"]:
            seed=result
            continue
        conclusion="failed"
        stage=rows[-1]["stages"][-1]
        if stage.get("limiter_kind")=="potential_floor":
            if target in (9.6875,10.):
                attempt(seed,"helium",target,"anderson_off",anderson=0)
            if stage["limiter_area_inlet"]>0 and stage["limiter_grounded_drop"]<1.e-3:
                conclusion="boundary_model_applicability_limit"
        break
    (root/"h2_limit_diagnosis.json").write_text(json.dumps(dict(rows=rows,conclusion=conclusion,experimentally_validated=False,
        recommendation_eligible=False),allow_nan=False),encoding="utf8")


if __name__=="__main__":
    run()
