"""Follow an absorbed-power branch back to a specified incident power.

An absorbed-power solve is only a seed. A candidate must converge with
the original incident-power boundary condition to qualify for comparison.
"""
import argparse
import json
from pathlib import Path

from extraordinaryfem import Project
from extraordinaryfem.wave_study import settings, describe
from validation.phase5_waves import CASES, project


def recover(index, seed_w, step_w, output, tolerance=5.e-5):
    p = project(CASES[index]).set_parameters(**settings("local"))
    target = p.model.parameters.microwave_power
    path = output / f"branch-{index:02d}.json"
    data = dict(index=index, target_W=target, seed_W=seed_w, step_W=step_w,
                history=[], recovered=False, tolerance=tolerance)

    def record(r, power):
        data["history"].append(dict(reference=r.model.parameters.microwave_reference,
                                    requested=power, residual=r.convergence["residual"], **describe(r)))
        print(index, power, r.stats.get("incident"), r.convergence["converged"],
              r.convergence["iterations"], flush=True)
        path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")

    current = None
    power = seed_w
    samples = []
    for _ in range(12):
        q = Project(p.model).set_parameters(microwave_reference="absorbed", microwave_power=power,
                                             tolerance=tolerance, relaxation=.12, max_iterations=720)
        try:
            r = q.solve(initial=current)
        except (ValueError, RuntimeError) as e:
            data["history"].append(dict(reference="absorbed", requested=power, error=str(e)))
            path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
            break
        record(r, power)
        if not r.assessment["numerical_converged"] or not r.assessment["conservation_passed"]:
            if current is None:
                break
            power = .5*(power+samples[-1][0])
            continue
        current = r
        mismatch = r.stats["incident"]-target
        samples.append((power, mismatch))
        if abs(mismatch) < max(tolerance, 1.e-5)*target:
            final = p.solve(initial=current)
            record(final, target)
            if (final.assessment["numerical_converged"] and final.assessment["conservation_passed"]
                    and not final.convergence["extinct"] and abs(final.stats["incident"]-target) < target*1e-6):
                final.export(output/f"seed-{index:02d}.h5")
                data["recovered"] = True
                path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
            break
        step = step_w if mismatch < 0 else -step_w
        if len(samples) >= 2:
            old, f = samples[-2]
            if f != mismatch:
                dx = -mismatch*(power-old)/(mismatch-f)
                step = min(2*step_w, max(-2*step_w, dx))
        power += step
        if not 0 < power <= target:
            break
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--index", type=int, default=4)
    parser.add_argument("--seed", type=float, default=190.)
    parser.add_argument("--step", type=float, default=4.)
    parser.add_argument("--tolerance", type=float, default=5.e-5)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    result = recover(args.index, args.seed, args.step, args.directory, args.tolerance)
    raise SystemExit(0 if result["recovered"] else 1)
