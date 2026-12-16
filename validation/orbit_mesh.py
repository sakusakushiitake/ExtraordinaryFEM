"""Field interpolation sensitivity, including 8 wave refinements on frozen loads."""
from pathlib import Path
import json
from argparse import ArgumentParser

from extraordinaryfem import Result
from .orbits import FIELDS,BASE,measure


def run(results=Path(".cache/coupled"),output=BASE/"orbit_mesh.json",load=False,count=49152):
    items=[]
    for name in FIELDS[1:]:
        r=Result.load(results/(name+".h5"))
        for field in ("edge","continuous","cell"):
            dest=results/f"orbit8_{name}_{field}.json"
            controls=dict(electron_samples=count,electron_time=160.e-9,electron_steps_per_cycle=64,
              electron_wave_refinements=8-r.model.parameters.wave_refinements,electron_field=field,
              electron_max_ev=400.,electron_energy_bins=8000,random_seed=237)
            if load:
                data=json.loads(dest.read_text(encoding="utf8"))
                if data["settings"]!=controls or data["source"]!=r.origin():raise ValueError("Check study parameters")
            else:
                data=measure(r,controls)
                s=data["mcc"]
                data["window_vs_fine"]=s["mc_window_mw_W"]/s["mc_wave_absorbed_W"]
                data["full_vs_fine"]=s["mc_rf_work_W"]/s["mc_wave_absorbed_W"]
                dest.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
            s=data["mcc"]
            print(name,field,s["mc_grid_nodes"],round(s["mc_wave_absorbed_W"],2),round(s["mc_rf_work_W"],2),
                  round(s["mc_window_mw_W"],2),round(s["mc_window_se"],2),round(s["mc_dc_error_W"],3),
                  data["warnings"],flush=True)
            items.append(data)
    report=dict(notes=["Eight nested levels in the microwave field only. Same plasma as the shorter-grid case in orbits.json.",
        "The Q integrals, full-interval and post-burn averages do not use a fitted amplitude. Oscillating sheath barriers only.",
        "power_ratio and window_ratio use the original wave grid. full_vs_fine and window_vs_fine use the recomputed field.",
        "Changing the grid also changes the trajectories and random-event counts. Batches within each trial are independent."],
        data=items)
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--load",action="store_true")
    parser.add_argument("--results",type=Path,default=Path(".cache/coupled"))
    parser.add_argument("--count",type=int,default=49152)
    parser.add_argument("--output",type=Path,default=BASE/"orbit_mesh.json")
    run(**vars(parser.parse_args()))
