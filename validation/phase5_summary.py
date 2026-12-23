"""Compact numerical record. Keep the larger raw reports in runs/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from validation.phase5_report import records


def rounded(value):
    if isinstance(value, float):
        return float(f"{value:.7g}")
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, dict):
        return {key: rounded(v) for key, v in value.items()}
    return value


def summary(directory):
    def read(name):
        return json.loads((directory/name).read_text(encoding="utf-8"))

    data = list(records(directory))
    pressure = read("pressure-grid.json")
    hashes = {read(str(f.relative_to(directory)))["core_sha256"]
              for f in directory.glob("*/wave-*.json") if f.parent.name in
              {"paired", "deep2", "deep5", "probes", "retry", "mesh4"}}
    if hashes != {pressure["core_sha256"]}:
        raise ValueError("Mixed native builds")
    if len(pressure["cases"]) != 6:
        raise ValueError("Incomplete high pressure suite")
    primary = [r for r in data if r["group"] == "paired"]
    if {r["index"] for r in primary} != set(range(13)):
        raise ValueError("Missing primary cases")
    out = dict(schema="phase5-v1", experimentally_validated=False, recommendation_eligible=False,
               core_sha256=pressure["core_sha256"],
               primary=dict(cases=13, rows=sum("closure" in r for r in primary),
                            numerical_pass=sum(bool(r.get("converged") and r.get("conservation")) for r in primary),
                            failed_baselines=[r["index"] for r in primary if "closure" not in r]),
               notes="Wave rows: incident power, local vs kinetic4, fractional changes. Numerical sensitivity only.",
               wave=[], pressure=[], optical=[], clusters=[])
    for row in data:
        if row.get("closure") and (row["reference"] != "incident" or row["closure"] != "kinetic4"):
            continue
        if row.get("levels") in (0, 2, 4) or row["group"] == "deep5":
            continue
        out["wave"].append({k: row[k] for k in (
            "group", "index", "template", "Pa", "N2", "MHz", "input_W", "mode", "levels", "nodes", "transport_mm",
            "usable_pair", "local_absorbed", "absorbed", "delta_absorbed", "delta_ne_avg",
            "delta_N_flux", "delta_ion_flux", "pressure_coarse_fraction", "wave_modulation_max",
            "issues", "band_absorbed", "error") if row.get(k) is not None})
    for c in pressure["cases"]:
        item = {k: c[k] for k in ("template", "Torr", "N2", "numerical_verified")}
        item["arms"] = {key: {k: v for k, v in row.items() if k in (
            "passed", "iterations", "nodes", "mesh_size_m", "Te_min", "floor_nodes",
            "vibration_cold_fraction", "N_avg", "N_flux", "ion_flux", "Tg_max", "N4_wafer_frac",
            "N3_plus_wafer_flux_fraction", "vibration_N_source_s", "vibration_N_share", "Q_diss_W",
            "error", "reference_error", "warnings")} for key, row in c["arms"].items()}
        item["grids"] = c["grids"]
        item["local"] = c["arms"]["base"].get("local")
        item["seed"] = c["arms"]["seed"].get("change")
        out["pressure"].append(item)
    em = read("pressure-em.json")
    if em["core_sha256"] != pressure["core_sha256"] or len(em["cases"]) != 3:
        raise ValueError("Invalid high-pressure EM control")
    out["pressure_em"] = [{k: c[k] for k in ("Torr", "N2", "wave_levels", "grids")} for c in em["cases"]]
    for c in read("references.json")["comparisons"]:
        out["optical"].append({k: v for k, v in c.items() if k != "rows"} |
                              dict(total=len(c["rows"]), rejected_Ar=[x["Ar"] for x in c["rows"] if "proxy" not in x]))
    for case in read("clusters.json")["cases"]:
        out["clusters"].append({k: case[k] for k in ("template", "Pa", "N2", "ions", "error") if k in case})
    return rounded(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = json.dumps(summary(args.directory), separators=(",", ":"), allow_nan=False)
    args.output.write_text(text.replace("},{", "},\n{")+"\n", encoding="utf-8")
