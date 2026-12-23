"""Hold 10 Pa, N2=10%, 500 W fixed. Compare closures on the same refined meshes."""
import argparse
import json
from pathlib import Path

from extraordinaryfem.wave_study import describe, relative, settings
from validation.phase5_waves import CASES, project


def study(index, limit):
    source = project(CASES[index]).set_parameters(**settings("local"), max_nodes=limit).solve()
    report = dict(index=index, source=describe(source), max_nodes=limit, rows=[])
    if not source.assessment["numerical_converged"] or not source.assessment["conservation_passed"]:
        raise ValueError("No converged, balanced SWP baseline")
    grid = source
    previous = None
    for depth in range(6, 11):
        warm = grid.wave_solution(additional_levels=6 if depth == 6 else 1, **settings("kinetic4"))
        cold = warm.wave_solution(**settings("local"))
        if warm.mesh.digest != cold.mesh.digest:
            raise ValueError("Paired meshes do not match")
        a, b = describe(cold), describe(warm)
        row = dict(depth=depth, local=a, kinetic4=b, relative=relative(a["values"], b["values"]))
        if previous:
            row["grid"] = {key: relative(previous[key]["values"], row[key]["values"])
                           for key in ("local", "kinetic4")}
        report["rows"].append(row)
        print(index, depth, b["nodes"], b["values"].get("pressure_coarse_fraction"),
              row["relative"]["absorbed"], flush=True)
        if ("wave_budget" in b["warnings"] or b["nodes"] >= limit or
                (previous and b["values"]["pressure_coarse_fraction"] <= .01 and
                 all(abs(change["absorbed"]) <= .02 for change in row["grid"].values()))):
            break
        grid, previous = warm, row
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--max-nodes", type=int, default=360000)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for index in (1, 0):
        data = study(index, args.max_nodes)
        (args.directory / f"resolved-{index}.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
