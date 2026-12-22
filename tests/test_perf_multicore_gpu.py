"""Wave 1B multi-core and OpenCL optimizations.

* Thread-count invariance: the elimination-tree DAG factorizations of
  Sym<double>/Sym<C> and Blocks<5|6|7>, the split block substitution and the
  fused serial GCR kernels must give bit-identical solutions for every team
  size (1, 2 and all threads).
* OpenCL ion tracing mirrors the CPU histories for both the constant and the
  Phelps Ar+/Ar collision models, including warm calls that reuse (and grow)
  the persistent device buffers.
"""
import hashlib

import numpy as np
import pytest

from extraordinaryfem import Project, _core

MAX_THREADS = _core.rate_threads()


def digest(r):
    h = hashlib.sha256()
    for k in sorted(r.nodes):
        h.update(k.encode())
        h.update(np.ascontiguousarray(r.nodes[k], dtype="<f8").tobytes())
    return h.hexdigest()


@pytest.fixture
def threads():
    yield _core.set_omp_threads
    _core.set_omp_threads(MAX_THREADS)


def solve_at(threads, n, template, **params):
    threads(n)
    assert _core.rate_threads() == n
    return Project.from_template(template).set_parameters(**params).solve()


def team_sizes():
    return sorted({1, 2, MAX_THREADS})


needs_threads = pytest.mark.skipif(MAX_THREADS < 2, reason="needs an OpenMP team")


@needs_threads
def test_swp_sym_and_blocks5_bitwise_across_teams(threads):
    """swp_300mm @ 3 mm: 4,042 gas nodes. Sym<double> energy/flow factors,
    Sym<C> wave and bias factors, Blocks<5> charge DAG + split substitution
    and the space-charge GCR kernels."""
    runs = {n: solve_at(threads, n, "swp_300mm", size=0.003) for n in team_sizes()}
    ref = runs[MAX_THREADS]
    assert ref.convergence["converged"] and ref.stats["gas_n"] >= 2048
    for n, r in runs.items():
        assert r.convergence["converged"], n
        assert r.stats["iterations"] == ref.stats["iterations"], n
        assert digest(r) == digest(ref), f"{n} threads differ from {MAX_THREADS}"


@needs_threads
def test_icp_ar_o2_blocks6_gcr_bitwise_across_teams(threads):
    """icp_ar_o2 @ 4 mm: 4,578 nodes, Blocks<6> charge preconditioner (DAG
    factor, split solve above 2,048 nodes) and the fused GCR kernels."""
    runs = {n: solve_at(threads, n, "icp_ar_o2", size=0.004) for n in sorted({2, MAX_THREADS})}
    ref = runs[MAX_THREADS]
    assert ref.convergence["converged"]
    assert ref.stats["charge_factorizations"] > 0 and ref.stats["charge_krylov_steps"] > 0
    for n, r in runs.items():
        assert r.convergence["converged"], n
        assert r.stats["iterations"] == ref.stats["iterations"], n
        assert r.stats["residual"] == ref.stats["residual"], n
        assert digest(r) == digest(ref), f"{n} threads differ from {MAX_THREADS}"


@needs_threads
def test_sih4_coupled_charge_bitwise_across_teams(threads):
    """icp_sih4_ar @ 4 mm (1,701 nodes): Charge<K> GCR runs fully serial below
    16k nodes, the block DAG factor still uses a team; results must agree."""
    runs = {n: solve_at(threads, n, "icp_sih4_ar", size=0.004) for n in sorted({1, MAX_THREADS})}
    ref = runs[MAX_THREADS]
    assert ref.convergence["converged"]
    for n, r in runs.items():
        assert r.stats["iterations"] == ref.stats["iterations"], n
        assert digest(r) == digest(ref), f"{n} threads differ from {MAX_THREADS}"


@needs_threads
def test_cluster_ions_blocks7_bitwise_across_teams(threads):
    """kang_2011 with N3+/N4+ (Blocks<7> Poisson block) on a mesh above the
    split-solve threshold."""
    kw = dict(size=0.0018, cluster_ions="n3_n4")  # 2,205 gas nodes
    runs = {n: solve_at(threads, n, "kang_2011", **kw) for n in sorted({1, MAX_THREADS})}
    ref = runs[MAX_THREADS]
    assert ref.convergence["converged"] and ref.stats["gas_n"] >= 2048
    assert "N4_plus" in ref.nodes and "N3_plus" in ref.nodes
    for n, r in runs.items():
        assert r.stats["iterations"] == ref.stats["iterations"], n
        assert digest(r) == digest(ref), f"{n} threads differ from {MAX_THREADS}"


# ------------------------------------------------------------------ OpenCL ion tracing
gpu = pytest.mark.skipif(not _core.gpu_info()["available"], reason="No FP64 OpenCL GPU on this host")

RF = dict(width=[.004, .006, .005, .0045], voltage=[60., 120., 90., 75.], exponent=[4 / 3, 1.5, 4 / 3, 1.2])
FIXED = dict(width=[.005], voltage=[100.], exponent=[4 / 3])


def trace(collisions, count, device, species=0, rf=RF, seed=4242, **kw):
    cfg = dict(species=species, count=count, frequency=13.56e6, Te=3., Tg=350., Ti=580., pressure=2.0,
               cx=5e-19, iso=1e-19, phelps=float(collisions == "phelps"), fraction_n2=0.3, seed=seed,
               compute_gpu={"cpu": -1., "gpu": 1.}[device], **kw)
    return _core.ion_trace(cfg, rf)


def assert_parity(cpu, gpu_out):
    assert "gpu_used" in gpu_out and "gpu_used" not in cpu
    sc, sg = cpu["status"], gpu_out["status"]
    hc, hg = sc == 1, sg == 1
    assert hc.mean() > .9
    # Statistical parity of every tally.
    assert abs(hg.mean() - hc.mean()) < .01
    ec, eg = cpu["energy"][hc].mean(), gpu_out["energy"][hg].mean()
    assert abs(eg - ec) / ec < .01
    assert abs(gpu_out["angle"][hg].mean() - cpu["angle"][hc].mean()) < .1
    for key in ("cx", "scattering", "steps"):
        a, b = cpu[key].mean(), gpu_out[key].mean()
        assert abs(a - b) <= .01 * max(1., abs(a)), key
    # The kernel consumes each history's SplitMix64 stream in the CPU order,
    # so nearly every history agrees (libm ulp differences may flip a few).
    agree = (sc == sg) & np.isclose(cpu["energy"], gpu_out["energy"], rtol=1e-6, atol=1e-9)
    assert agree.mean() > .95


@gpu
@pytest.mark.parametrize("collisions", ["constant", "phelps"])
@pytest.mark.parametrize("species", [0, 1])
def test_ion_trace_gpu_matches_cpu(collisions, species):
    cpu = trace(collisions, 8192, "cpu", species)
    out = trace(collisions, 8192, "gpu", species)
    assert_parity(cpu, out)
    # Warm call on the cached kernel and buffers is deterministic.
    again = trace(collisions, 8192, "gpu", species)
    for k in cpu:
        np.testing.assert_array_equal(out[k], again[k])


@gpu
@pytest.mark.parametrize("collisions", ["constant", "phelps"])
def test_ion_trace_gpu_buffer_reuse_and_growth(collisions):
    # Grow the coalesced output buffer, shrink back (reuse), switch to a
    # time-independent profile (fixed fast path) with a smaller potential.
    for count, rf in ((4096, RF), (20000, RF), (1000, RF), (6000, FIXED), (300, FIXED)):
        cpu = trace(collisions, count, "cpu", rf=rf, seed=count)
        out = trace(collisions, count, "gpu", rf=rf, seed=count)
        assert_parity(cpu, out)


@gpu
def test_phelps_auto_mode_uses_gpu_and_cpu_override():
    # Auto mode dispatches large Phelps runs to the GPU, never small ones.
    big = trace("phelps", 4096, "cpu") | {}
    auto = _core.ion_trace(dict(species=0, count=4096, frequency=13.56e6, Te=3., Tg=350., Ti=580., pressure=2.0,
                                cx=5e-19, iso=1e-19, phelps=1., fraction_n2=0.3, seed=4242), RF)
    assert "gpu_used" in auto
    assert_parity(big, auto)
    small = trace("phelps", 200, "gpu")
    assert "gpu_used" not in small
