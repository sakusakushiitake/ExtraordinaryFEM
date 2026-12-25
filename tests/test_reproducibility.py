"""Exercise the launcher load in fresh interpreters with different hash salts."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[1]


def launcher_load():
    sys.path.insert(0, str(ROOT))
    import numpy as np
    from extraordinaryfem import Project, chemistry

    project = Project.from_template("swp_50ohm").set_parameters(
        size=.007, gas_model="mixture", vibration_model="transport")
    table, _, _ = chemistry.for_model(project.model)
    digest = hashlib.sha256()
    for key in sorted(table):
        digest.update(key.encode())
        digest.update(np.asarray(table[key], dtype="<f8").tobytes())
    result = project.solve()
    stats = result.stats
    for key in ("bias_assemble", "bias_factor", "bias_solve", "rf_circuit",
                "charge_assemble", "charge_factor", "charge_krylov",
                "energy_assemble", "energy_factor", "energy_solve",
                "neutral_heavy", "neutral_heat_eq", "neutral_mixture", "neutral_vibration"):
        assert stats["seconds_"+key] > 0, key
    assert stats["seconds_bias_lift"] > 0 and stats["bias_field_reuse"] > 0
    assert stats["rf_exact_at_exit"] == stats["bias_field_exact"] == stats["energy_exact_at_exit"] == 1
    assert stats["anderson_rejected"] == stats["anderson_rejected_rank"] + stats["anderson_rejected_norm"]
    assert stats["iterations"] <= stats["energy_inner_iters"] <= 14*(stats["iterations"]+1)
    assert 0 <= stats["anderson_rejected"] <= stats["anderson_calls"] <= stats["iterations"]
    assert 0 <= stats["anderson_resets"] <= stats["anderson_calls"]
    keys = ("iterations", "residual", "absorbed", "reflected", "ne_avg", "Te_volume_average", "dc_bias")
    print(json.dumps(dict(table=digest.hexdigest(), mesh=result.mesh.digest,
                          convergence=result.convergence, **{k: stats[k] for k in keys},
                          **{k: result.wafer.uniformity(k) for k in ("ion_flux", "N_flux")}),
                     allow_nan=False))


def test_launcher_hash_seeds():
    results = []
    for seed in ("5", "10", "19"):
        env = dict(os.environ, PYTHONHASHSEED=seed, OMP_NUM_THREADS="4")
        if seed == "19":
            env["OPENBLAS_NUM_THREADS"] = "1"
        else:
            env.pop("OPENBLAS_NUM_THREADS", None)
        output = subprocess.check_output([sys.executable, __file__], cwd=ROOT, env=env)
        data = json.loads(output)
        assert data["convergence"]["converged"] and not data["convergence"]["extinct"]
        results.append(data)
    assert results[0] == results[1] == results[2]


if __name__ == "__main__":
    launcher_load()
