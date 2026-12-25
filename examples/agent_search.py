"""Find a voltage for a target stored energy, then check the mesh."""

import json
import math

from extraordinaryfem.agent import Experiment
from extraordinaryfem.studies import selectable


def main():
    target = 3e-8  # J
    voltage = 50.0
    with Experiment("parallel_plate", budget={"max_jobs": 3, "timeout_s": 60}) as experiment:
        for step, reason in enumerate(("Baseline", "Scale voltage using energy", "Verify mesh")):
            result = experiment.run(
                {
                    "changes": {"voltage": voltage},
                    "reason": reason,
                    "refine_levels": 2 if step == 2 else None,
                }
            )
            if not result["ok"] or not selectable(result["assessment"], result["convergence"]):
                raise SystemExit(f"Check diagnostics in {experiment.path}")
            energy = result["stats"]["electric_energy"]
            print(
                json.dumps(
                    {
                        "voltage": voltage,
                        "energy_J": energy,
                        "result": result["result"],
                        "assessment": result["assessment"],
                    }
                )
            )
            if step == 0:
                voltage *= math.sqrt(target / energy)
            elif not math.isclose(energy, target, rel_tol=0.02):
                raise SystemExit("Energy outside 2% tolerance")


if __name__ == "__main__":
    main()
