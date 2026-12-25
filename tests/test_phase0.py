"""Run the native phase0 executable produced by Build.cmd."""
from pathlib import Path
import os
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def native():
    target = ROOT / "build" / ("phase0.exe" if os.name == "nt" else "phase0")
    if not target.is_file():
        pytest.fail(f"Missing {target}. Run Build.cmd --skip-gui before pytest.")
    return target


@pytest.mark.parametrize("case", ["heat", "barrier", "transport", "mixture", "jacobian", "anderson", "qr", "nd", "schur", "certification", "topology", "mixed_fallback", "swarm_kernel", "saved_state", "general_plasma_state_copy", "signed_swarm", "charge_blocks", "explicit_h2", "charge_rows", "c4"])
def test_native(native, case):
    subprocess.run([native, case], check=True)
