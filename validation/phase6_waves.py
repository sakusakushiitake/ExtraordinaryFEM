"""Compare harmonic balance to independent time stepping and the weak-field limit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from extraordinaryfem import Layer, Project
from extraordinaryfem.nonlinear import LayerStudy, extract_layer


def brief(study):
    compact = {key: value for key, value in study.items() if key != "solutions"}
    compact["methods"] = {key: {k: v for k, v in row.items()
                                if k not in ("profile", "continuation", "layer")}
                          for key, row in study["solutions"].items()}
    compact["input"] = study["solutions"]["balance"]["layer"]
    return compact


def check(layer, name, output):
    study = layer.compare(max_cycles=400)
    item = brief(study)
    item["name"] = name
    (output/(name+".json")).write_text(json.dumps(study, allow_nan=False), encoding="utf-8")
    print(name, item["numerically_verified"], item["comparison"].get("linear"),
          item["comparison"].get("time"), flush=True)
    return item


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("output", type=Path)
    args = arg.parse_args()
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    results = dict(schema="phase6-waves-v1", experimentally_validated=False,
                   recommendation_eligible=False, cases=[])
    for field in (1., 500., 1500., 3000.):
        layer = Layer(nu_s=1.8e9, cells=48, drive_v_m=field)
        results["cases"].append(check(layer, f"bench-{int(field)}", dest))
    p = Project.from_template("swp_50ohm").set_parameters(
        tm_basis="radial", inner_power_fraction=1., coherent=True, phase_deg=0.,
        max_iterations=700, compute_device="cpu")
    r = p.solve()
    r.export(dest/"source.h5")
    spec = LayerStudy()
    nominal, location = extract_layer(r, spec)
    results.update(location=location, source=r.origin(), source_warnings=r.warnings,
                   absorbed_W=r.stats["absorbed"], source_assessment=r.assessment)
    for factor in (.01, .1, .25, .5, 1.):
        layer = Layer.model_validate(nominal.model_dump() | dict(drive_v_m=nominal.drive_v_m*factor))
        results["cases"].append(check(layer, f"swp-{factor:g}", dest))
        (dest/"waves.json").write_text(json.dumps(results, allow_nan=False), encoding="utf-8")
    for row in results["cases"][:3]:
        if not row["numerically_verified"]:
            raise SystemExit("Reference integration failed: "+row["name"])
    if abs(results["cases"][0]["comparison"]["linear"]["relative_power"]) > .01:
        raise SystemExit("Weak-field regression")


if __name__ == "__main__":
    main()
