"""Tests for S1 template defaults, multi-core CPU parallelism, and OpenCL GPU compute."""
from __future__ import annotations

import numpy as np
import pytest

from extraordinaryfem import Project, _core, capabilities
from extraordinaryfem import ions as ions_mod


def test_s1_template_defaults():
    shin = Project.from_template("shin_2022").model.parameters
    assert shin.vibration_model == "transport"
    assert shin.electron_transport == "eedf"

    kang = Project.from_template("kang_2011").model.parameters
    assert kang.electron_transport == "eedf"

    yasaka = Project.from_template("yasaka_2013").model.parameters
    assert yasaka.microwave_reference == "net"


def test_multicore_and_capabilities_defaults():
    p = Project.from_template("icp_300mm").model.parameters
    assert p.parallel_front is True
    assert p.ordering == "auto"
    assert p.compute_device == "auto"

    cap = capabilities()
    assert cap["cpu_cores"] >= 1
    assert cap["omp_threads"] >= 1
    assert isinstance(cap["gpu"], dict)
    assert "available" in cap["gpu"] and "devices" in cap["gpu"]


def test_opencl_gpu_benchmark_and_ion_trace_parity():
    info = _core.gpu_info()
    bm = _core.gpu_benchmark(16384)
    if not info["available"]:
        assert bm["available"] is False
        pytest.skip("No FP64 OpenCL GPU on this host")

    assert bm["available"] is True
    assert bm["max_abs_error"] < 1e-12
    assert bm["gpu_ms"] >= 0.0

    # Verify GPU OpenCL FP64 ion trace matches multi-core CPU OpenMP statistically
    r = Project.from_template("icp_300mm").set_parameters(
        size=0.008, bias_mode="power", bias_power=40.0
    ).solve()
    assert r.convergence["converged"]

    r.model.parameters.compute_device = "cpu"
    h_cpu = ions_mod.impacts(r, samples=8192, collisions="constant")
    r.model.parameters.compute_device = "gpu"
    h_gpu = ions_mod.impacts(r, samples=8192, collisions="constant")

    species = next(iter(h_cpu))
    assert "gpu_used" in h_gpu[species]
    ec, eg = h_cpu[species]["energy"], h_gpu[species]["energy"]
    ac, ag = h_cpu[species]["angle"], h_gpu[species]["angle"]
    sc, sg = h_cpu[species]["status"], h_gpu[species]["status"]
    hit_c, hit_g = float(np.mean(sc == 1)), float(np.mean(sg == 1))
    assert abs(hit_g - hit_c) < 0.02
    assert abs(float(np.mean(eg[sg == 1])) - float(np.mean(ec[sc == 1]))) / float(np.mean(ec[sc == 1])) < 0.03
    assert abs(float(np.mean(ag[sg == 1])) - float(np.mean(ac[sc == 1]))) < 0.5
