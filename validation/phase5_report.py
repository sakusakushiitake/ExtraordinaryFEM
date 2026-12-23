"""Render the paired study as an offline map. Failed cases stay visible."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from extraordinaryfem.wave_study import CLOSURES, assess
from validation.phase5_waves import BASE_COUNT, CASES

METRICS = ("incident", "absorbed", "reflected", "ne_avg", "Te_max", "N_flux", "ion_flux",
           "N_flux_cv", "ion_flux_cv", "heat_z_m", "heat_r_m")


def records(directory):
    ring_local = {}
    for group in ("paired", "mesh4", "deep2", "deep5", "probes", "retry"):
        for file in sorted((directory / group).glob("wave-*.json")):
            report = json.loads(file.read_text(encoding="utf-8"))
            index = report["index"]
            if report["template"] != CASES[index][0]:
                raise ValueError(f"Unexpected template in {file}")
            p = report["input"]["parameters"]
            header = dict(group=group, index=index, template=report["template"],
                          MHz=p["microwave_frequency"]/1e6, Pa=p["pressure"],
                          N2=p["gas"].get("N2", 0.), input_W=p["microwave_power"],
                          transport_mm=report["input"]["mesh"]["size"]*1000)
            if not report["rows"]:
                yield header | dict(error=report.get("error", "No comparison"),
                                    issues="|".join(report.get("source", {}).get("issues", [])))
                continue
            by_key = {}
            for row in report["rows"]:
                key = (row["mode"], row["reference"], row["levels"], row["closure"])
                if key in by_key:
                    raise ValueError(f"Duplicate comparison in {file}")
                by_key[key] = row
            if group in ("paired", "mesh4"):
                expected = {(mode, ref, level, closure) for mode in ("frozen", "coupled")
                            for ref in ("incident", "absorbed") for level in (0, 1) for closure in CLOSURES}
                if set(by_key) != expected:
                    raise ValueError(f"Missing or unexpected primary comparison in {file}")
            for key, row in by_key.items():
                local = by_key.get(key[:3]+("local",), {})
                if local and row.get("effect") and "incident" not in row["effect"]:
                    # Earlier raw runs saved all powers but only classified
                    # absorbed power. Re-evaluate using their two mesh levels.
                    prior = by_key.get((key[0], key[1], key[2]-1, key[3]))
                    prior_local = by_key.get((key[0], key[1], key[2]-1, "local"))
                    if prior and prior_local and "values" in prior and "values" in prior_local:
                        assess(row, local, prior, prior_local)
                if group == "deep2" and index == 1 and key[:2] == ("coupled", "incident") and key[3] == "local":
                    ring_local[key[2]] = row
                values = row.get("values", {})
                if key[0] == "frozen" and local.get("mesh") and row.get("mesh") != local["mesh"] and "error" not in row:
                    raise ValueError(f"Unpaired frozen meshes in {file}")
                out = header | {k: row.get(k) for k in ("mode", "reference", "levels", "closure",
                                                        "nodes", "converged", "conservation", "iterations", "error")}
                out.update(values)
                out["issues"] = "|".join(row["issues"])
                out["warnings"] = "|".join(row.get("warnings", []))
                out["usable_pair"] = bool(all(r.get("converged") and r.get("conservation")
                                               for r in (row, local)))
                for k in METRICS:
                    ref = local.get("values", {}).get(k)
                    if ref is None or k not in values:
                        continue
                    if local.get("converged") and local.get("conservation"):
                        out["local_"+k] = ref
                    if ref and out["usable_pair"]:
                        out["delta_"+k] = (values[k]-ref)/abs(ref)
                    if key[3] != "local":
                        effect = row.get("effect", {}).get(k, {})
                        out["uncertainty_"+k] = effect.get("uncertainty") if out["usable_pair"] else None
                        out["band_"+k] = effect.get("band", "unresolved") if out["usable_pair"] else "unresolved"
                for k, v in row.get("grid", {}).get("profile_L2", {}).items():
                    out["L2_"+k] = v
                yield out
    branch = directory/"branch-ring.json"
    if branch.exists():
        for row in json.loads(branch.read_text(encoding="utf-8")):
            a = ring_local[row["level"]]
            usable = all(r.get("converged") and r.get("conservation") for r in (a, row))
            out = dict(group="restart", index=1, template=CASES[1][0], MHz=915, Pa=10, N2=.1, input_W=500,
                       levels=row["level"], mode="coupled", reference="incident", closure="kinetic4",
                       usable_pair=usable, nodes=row["nodes"], converged=row["converged"],
                       conservation=row["conservation"], warnings="|".join(row["warnings"]),
                       issues="|".join(sorted(set(a["issues"]+row["issues"]+["adiabatic_seed"]))),
                       **row["values"])
            for k in METRICS:
                ref = a["values"].get(k)
                if ref is not None and k in row["values"]:
                    out["local_"+k] = ref
                    if usable and ref:
                        out["delta_"+k] = (row["values"][k]-ref)/abs(ref)
                    out["band_"+k] = "unresolved"
            yield out
    for file in sorted((directory / "resolution").glob("resolved-*.json")):
        report = json.loads(file.read_text(encoding="utf-8"))
        index = report["index"]
        name, pressure, fraction, power = CASES[index]
        for pair in report["rows"]:
            a, b = pair["local"], pair["kinetic4"]
            if a["mesh"] != b["mesh"]:
                raise ValueError(f"Unpaired resolution meshes in {file}")
            usable = all(r["converged"] and r["conservation"] for r in (a, b))
            out = dict(group="resolution", index=index, template=name, MHz=915, Pa=pressure, N2=fraction,
                       input_W=power, levels=pair["depth"], mode="frozen", reference="incident",
                       closure="kinetic4", usable_pair=usable, nodes=b["nodes"], converged=b["converged"],
                       conservation=b["conservation"], issues="|".join(sorted(set(a["issues"]+b["issues"]))),
                       warnings="|".join(b["warnings"]), **b["values"])
            for metric in METRICS:
                if metric not in a["values"]:
                    continue
                out["local_"+metric] = a["values"][metric]
                if usable:
                    out["delta_"+metric] = pair["relative"].get(metric)
                if "grid" in pair:
                    out["uncertainty_"+metric] = max(abs(change.get(metric, 0.)) for change in pair["grid"].values())
                out["band_"+metric] = "unresolved"
            yield out


def render(directory, output):
    data = list(records(directory))
    indices = {r["index"] for r in data if r["group"] == "paired"}
    if indices != set(range(BASE_COUNT)):
        raise ValueError(f"Incomplete campaign. Missing {set(range(BASE_COUNT))-indices}")
    output.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(k for row in data for k in row))
    with (output/"wave_map.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.DictWriter(stream, fieldnames=columns)
        table.writeheader()
        table.writerows(data)
    # Keep the full raw CSV and embed a small, script-safe comparison table.
    compact = [{k: v for k, v in row.items() if v is not None and
                (k in {"group", "index", "template", "MHz", "Pa", "N2", "input_W", "mode", "transport_mm",
                       "reference", "levels", "closure", "nodes", "issues", "error", "usable_pair",
                       "wave_modulation_max", "pressure_coarse_fraction", "warnings"} or
                 any(k == prefix+name for name in METRICS
                     for prefix in ("", "delta_", "band_", "uncertainty_", "local_")))}
               for row in data if row.get("closure") != "local"]
    payload = json.dumps(compact, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("phase5_map.html").read_text(encoding="utf-8")
    (output/"index.html").write_text(template.replace("/*DATA*/[]", payload), encoding="utf-8")
    primary = [r for r in data if r["group"] == "paired"]
    attempted = [r for r in primary if r.get("closure") in CLOSURES]
    print(dict(cases=len(indices), rows=len(attempted), passed=sum(
        bool(r.get("converged") and r.get("conservation")) for r in attempted),
        failed_sources=[r["index"] for r in primary if "closure" not in r]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.directory, args.output)
