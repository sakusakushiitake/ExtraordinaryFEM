"""Reproducible 915 MHz screening pairs and a 2.45 GHz control, one JSON per case."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from extraordinaryfem import Project, Result, _core
from extraordinaryfem.wave_study import describe, settings


# Compare geometry within each pair. These are representative operating
# points, not a factorial design or an interpolation over the whole range.
POINTS = [(10, .1, 500), (30, .5, 250), (50, 0., 500), (50, 1., 100),
          (100, .9, 100), (200, .5, 50)]
CASES = [(name, *point) for point in POINTS for name in ("swp_50ohm", "swp_915_ring")]
CASES.append(("yasaka_2013", 31*.133322368421, 0., 470))
# One-factor pressure and power probes around the strongest 915 MHz pair.
BASE_COUNT = len(CASES)
CASES += [(name, *point) for point in ((20, .1, 500), (30, .1, 500), (10, .1, 250))
          for name in ("swp_50ohm", "swp_915_ring")]


def project(case):
    name, pressure, fraction, power = case
    gas = {k: v for k, v in (("Ar", 1-fraction), ("N2", fraction)) if v}
    return Project.from_template(name).set_parameters(
        pressure=pressure, gas=gas, microwave_power=power, microwave_reference="incident",
        matching="off", max_iterations=840, compute_device="cpu")


def ring_restart(directory):
    """Record a distinct initialization, retaining the failed local-seed pair."""
    p = project(CASES[1])
    seed = Project(p.model).set_parameters(**settings("adiabatic")).solve()
    if not seed.assessment["numerical_converged"] or not seed.assessment["conservation_passed"]:
        raise ValueError("Invalid adiabatic seed")
    rows = []
    for level in (2, 3):
        q = Project(p.model).set_parameters(**settings("kinetic4"), wave_refinements=level)
        result = q.solve(initial=seed)
        rows.append(dict(level=level, **describe(result)))
        print(level, result.convergence, result.stats.get("absorbed"), flush=True)
    (directory/"branch-ring.json").write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cases", nargs="+", type=int, choices=range(len(CASES)), default=range(BASE_COUNT))
    parser.add_argument("--levels", type=int, default=0)
    parser.add_argument("--mesh-size", type=float, help="Override the transport mesh size (m)")
    parser.add_argument("--frozen-only", action="store_true")
    parser.add_argument("--ring-restart", action="store_true")
    parser.add_argument("--closures", nargs="+")
    seed = parser.add_mutually_exclusive_group()
    seed.add_argument("--seed-dir", type=Path, help="Use an incident solution from phase5_branch")
    seed.add_argument("--absorbed-seed", type=float, help="Try a fixed absorbed W start")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    if args.ring_restart:
        return ring_restart(args.directory)
    core = sha256(Path(_core.__file__).read_bytes()).hexdigest()
    for index in args.cases:
        path = args.directory / f"wave-{index:02d}.json"
        if path.exists():
            raise FileExistsError(f"Choose a new directory or skip completed cases: {path}")
        options = dict(levels=args.levels, coupled=not args.frozen_only)
        if args.closures:
            options.update(closures=args.closures)
        start = monotonic()

        def progress(row):
            if row["mode"] == "coupled" and row["levels"] == args.levels:
                print(index, row["reference"], row["closure"], round(monotonic()-start, 1), flush=True)

        p = project(CASES[index])
        if args.mesh_size is not None:
            p.set_parameters(size=args.mesh_size)
        try:
            initial = None
            if args.seed_dir:
                initial = Result.load(args.seed_dir/f"seed-{index:02d}.h5")
            if args.absorbed_seed:
                p.set_parameters(relaxation=.12)
                initial = Project(p.model).set_parameters(**settings("local"), microwave_reference="absorbed",
                                                        microwave_power=args.absorbed_seed).solve()
            if initial is not None and not (initial.assessment["numerical_converged"] and initial.assessment["conservation_passed"]):
                raise ValueError("Invalid continuation seed")
            report = p.wave_sensitivity(**options, progress=progress, initial=initial)
            if initial is not None:
                report["seed"] = dict(solution=initial.origin()["solution_id"], incident=initial.stats["incident"],
                                      absorbed=initial.stats["absorbed"])
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            report = dict(error=str(exc), rows=[], input=p.model.model_dump(mode="json"))
        report.update(index=index, template=CASES[index][0], core_sha256=core,
                      elapsed_s=round(monotonic()-start, 2))
        path.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        print(index, CASES[index], report.get("error") or len(report["rows"]), report["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
