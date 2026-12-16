"""Compatibility CLI for a single ring solve. See validation/bench_phase1.py."""
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from validation.bench_phase1 import RING, profile


if __name__ == "__main__":
    size = float(sys.argv[1])
    run = profile("swp_915_ring", dict(RING, size=size))
    status = run["convergence"]
    print(json.dumps(dict(size=size, threads=os.environ["OMP_NUM_THREADS"],
                          nodes=run["nodes"], **run["metrics"],
                          converged=status["converged"],
                          sheath_converged=status["sheath_domain_converged"])))
    if not status["converged"] or status["extinct"]:
        raise SystemExit(1)
