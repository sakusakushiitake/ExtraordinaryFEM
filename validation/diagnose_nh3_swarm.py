"""300 K DC flux diagnostics against the nearest digitized Baghel markers."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase8_swarm import PANELS, PAPER, REFERENCE, observable

from extraordinaryfem.mixtures import MASS, CollisionSet, _external, data_directory


def main():
    blocks = tuple(_external(data_directory(), "NH3"))
    with REFERENCE.open() as f:
        markers = list(csv.DictReader(f))
    points = {}
    # The digitized ranges differ. Choose six distinct observations per
    # panel without extrapolating any measured quantity.
    targets = {
        "12a": (0.5, 2, 10, 25, 50, 65),
        "12b": (12, 18, 25, 35, 70, 95),
        "12d": (24, 35, 50, 70, 95, 120),
    }
    for panel, fields in targets.items():
        rows = [r for r in markers if r["panel"] == panel]
        selected = {}
        for field in fields:
            row = min(rows, key=lambda r: abs(math.log(float(r["field_Td"]) / field)))
            selected[float(row["field_Td"])] = row
        points[PANELS[panel][1]] = list(selected.values())
    summary = {
        "reference": PAPER,
        "temperature_K": 300,
        "frequency_Hz": 0,
        "bins": 6000,
        "max_ev": 120,
        "momentum": next(b.kind for b in blocks if b.kind in ("EFFECTIVE", "ELASTIC")),
        "markers": points,
        "runs": [],
        "experimentally_validated": False,
        "rotation_off": "forward only, without thermal reverse transitions",
        "attachment": "temporal flux estimate, not spatial growth",
    }
    for grid in ("uniform", "refined"):
        for thermal in (False, True):
            for cutoff in (0.0, 2.0, 4.0) if thermal and grid == "refined" else (None,):
                for policy in ("reject", "raise_total"):
                    kernel = CollisionSet(
                        {"NH3": 1.0},
                        blocks=blocks,
                        masses=MASS,
                        bins=6000,
                        energy_grid=grid,
                        reversible=thermal,
                        effective_policy=policy,
                        thermal_rotation=("NH3",) if thermal else (),
                        rotation_cutoff=cutoff or 0.0,
                    )
                    run = {
                        "grid": grid,
                        "thermal_rotation": thermal,
                        "cutoff_ev": cutoff,
                        "policy": policy,
                        "prediction": {},
                        "errors_percent": {},
                        "median_absolute_percent": {},
                        "failures": [],
                    }
                    for key, rows in points.items():
                        errors = []
                        run["prediction"][key] = []
                        for r in rows:
                            field = float(r["field_Td"])
                            rec = kernel.direct(field)
                            if rec["status"] != "ok" or not rec.get("closure_valid"):
                                run["failures"].append([key, field, rec["status"]])
                                errors.append(None)
                                run["prediction"][key].append(None)
                            else:
                                value = observable(rec, key)
                                run["prediction"][key].append(float(f"{value:.7g}"))
                                errors.append(round(100 * (value / float(r["measurement"]) - 1), 4))
                        run["errors_percent"][key] = errors
                        valid = [abs(v) for v in errors if v is not None]
                        run["median_absolute_percent"][key] = median(valid) if valid else None
                    summary["runs"].append(run)
                    print(
                        grid,
                        thermal,
                        cutoff,
                        policy,
                        run["median_absolute_percent"],
                        len(run["failures"]),
                    )
    path = ROOT / "runs/phase8/nh3_swarm_diagnosis.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
