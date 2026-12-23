"""Native unit tests using the Windows toolchain and objects produced by Build.cmd."""
from pathlib import Path
import os
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def native(tmp_path_factory):
    target = tmp_path_factory.mktemp("native") / "phase0.exe"
    return build_native(target)


def build_native(target):
    compiler = ROOT / ".tools/mingw64/bin/g++.exe"
    objects = ROOT / "build/CMakeFiles/_core.dir/core"
    # Four translation units are included directly for anonymous-namespace access.
    excluded = {"bind", "reference", "flight", "plasma", "rf_fluid", "spacecharge"}
    linked = [p for p in sorted(objects.glob("*.cpp.obj")) if p.name.split(".")[0] not in excluded]
    env = os.environ.copy()
    env["PATH"] = str(compiler.parent) + os.pathsep + env["PATH"]
    command = [compiler, "-std=c++20", "-fopenmp", "-static", "-Wa,-mbig-obj",
               "-DEIGEN_DONT_PARALLELIZE", "-I.tools/eigen-3.4.0",
               "tests/phase0.cpp", *linked, "-ldl", "-o", target]
    # Match the optimized Eigen AVX calling convention of the linked objects.
    # Keep assertions enabled (no -DNDEBUG).
    from extraordinaryfem import _core
    if _core.avx2:
        # The amalgamated test TU also triggers MinGW's 32-byte stack
        # spills for by-value GMRES callbacks. Match the CMake workaround
        # for 16-byte Win64 caller stacks without changing the Eigen ABI.
        command[1:1] = ["-O3", "-mavx2", "-mfma", "-ffp-contract=off",
                        "-mprefer-vector-width=128", "-mstackrealign"]
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    return target


@pytest.mark.parametrize("case", ["heat", "barrier", "transport", "mixture", "jacobian", "anderson", "qr", "nd", "schur", "certification", "topology", "mixed_fallback", "swarm_kernel", "saved_state", "signed_swarm", "charge_blocks", "explicit_h2", "charge_rows", "c4"])
def test_native(native, case):
    subprocess.run([native, case], check=True)
