"""Resolution and energy checks for the 1D1V reference. Preserve failures."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import Result, Layer, LayerStudy
from extraordinaryfem.nonlinear import extract_layer


def run(path, reference, extended=False, scale=None, velocity_limit=None):
    path.mkdir(exist_ok=True, parents=True)
    report = dict(schema="phase6-kinetic-v1", experimentally_validated=False,
                  recommendation_eligible=False, rows=[])
    source = Result.load(reference)
    for name, layer in (("control",Layer(nu_s=1.8e9, drive_v_m=1500.)),
                        *((str(x),extract_layer(source, LayerStudy(field_scale=x))[0])
                          for x in (.1,.5,1.))):
        previous = None
        if extended and name == "control":
            continue
        if scale is not None and name != str(scale):
            continue
        vmax = (12. if name == "0.5" else 16. if name == "1.0" else 8.) if extended else 7.
        if velocity_limit is not None:
            vmax = velocity_limit
        grids = ((64, int(vmax*20)), (96, int(vmax*30)), (128, int(vmax*40))) if extended else (
                  (32,64), (64,128), (96,192))
        for nx, nv in grids:
            l = Layer.model_validate(layer.model_dump()|dict(cells=nx))
            try:
                out = l.kinetic(velocity_bins=nv, vmax=vmax, max_cycles=320, tolerance=1.e-6, max_steps=1400000)
                out.pop("profile")
                if previous and previous["converged"] and out["converged"] and out["input_w_m2"] > 0:
                    out["power_grid_error"] = abs(previous["input_w_m2"]/out["input_w_m2"]-1.)
                out["verified"] = bool(out.get("power_grid_error", 1.)<.02 and not out["warnings"]
                                       and previous and not previous["warnings"])
                previous = out
            except (ValueError, RuntimeError) as e:
                out = dict(error=str(e), verified=False)
                previous = None
            row = dict(case=name, nx=nx, nv=nv, **out)
            report["rows"].append(row)
            print(name, nx, {k:row.get(k) for k in ("cycles","input_w_m2","power_error","power_grid_error",
                                                     "particle_error","warnings","error")}, flush=True)
            (path/"kinetic.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--extended", action="store_true")
    parser.add_argument("--scale", type=float, choices=(.1,.5,1.))
    parser.add_argument("--vmax", type=int, choices=range(4,17))
    args = parser.parse_args()
    run(args.output,args.source,args.extended,args.scale,args.vmax)
