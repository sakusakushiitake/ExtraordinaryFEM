"""Pure molecular endpoints with identical transport data and two zero-density diluents."""
from pathlib import Path
import argparse
import json
import numpy as np

from extraordinaryfem import Project,Result
from extraordinaryfem.refinement import profile_change
from validation.phase8_oxygen import evaluate


def run(root):
    rows=[]
    for molecule,name,baseline in (
            ("O2","swp_he_o2","oxygen/pure.h5"),
            ("H2","swp_he_h2","argon-hydrogen-averaged/cold5-100.h5")):
        a=Result.load(root/baseline).verify()
        p=a.model.parameters
        q=Project.from_template(name).set_parameters(
            pressure=p.pressure,gas={"He":0.,molecule:1.},gas_heat=p.gas_heat,energy_cells=p.energy_cells,
            te_initial=p.te_initial,ne_initial=p.ne_initial,binary_diffusion=p.binary_diffusion)
        b=q.solve()
        baseline_metrics=evaluate(a)["metrics"]
        metrics=evaluate(b)["metrics"]
        if a.mesh.digest!=b.mesh.digest:
            raise AssertionError("Different gas meshes")
        for r,carrier in ((a,"Ar"),(b,"He")):
            if any(np.any(r.nodes[k]!=0.) for k in r.nodes if k.startswith(carrier)):
                raise AssertionError("Nonzero inventory of a missing diluent")
        relative={k:metrics[k]/v-1. for k,v in baseline_metrics.items() if k in metrics and v
                  and k not in ("negative_wall_s",)}
        profiles={k:profile_change(a,b,k) for k in ("ion_flux",molecule[0]+"_flux")}
        ok=max(abs(v) for v in relative.values())<.02 and max(profiles.values())<.05
        rows.append(dict(gas=molecule,pressure_Pa=p.pressure,binary_diffusion=p.binary_diffusion,
                         energy_cells=p.energy_cells,relative=relative,profiles=profiles,verified=ok,
                         source=a.solution_id(),comparison=b.solution_id()))
        print(molecule,ok,max(abs(v) for v in relative.values()),profiles,flush=True)
        (root/"limits.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf-8")
    if not all(row["verified"] for row in rows):
        raise SystemExit("An endpoint failed")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
