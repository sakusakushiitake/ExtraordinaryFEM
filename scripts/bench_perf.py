"""Hardware and hot-spot profiling harness for Anemone / Karyl.

Run remotely on Karyl via::

    node scripts/karyl.mjs test scripts/bench_perf.py -s

or locally via::

    .runtime/Scripts/python.exe scripts/bench_perf.py
"""
from __future__ import annotations

import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from extraordinaryfem import Project, _core, ar_n2_physics  # noqa: E402
from extraordinaryfem import ions as ions_mod  # noqa: E402


def cpu_brand() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def hardware_info() -> dict:
    from numpy._core._multiarray_umath import __cpu_features__ as feats

    vm = psutil.virtual_memory()
    info = dict(
        host=socket.gethostname(),
        cpu=cpu_brand(),
        phys_cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        log_cores=os.cpu_count() or 1,
        omp_env=os.environ.get("OMP_NUM_THREADS"),
        ram_total_gib=round(vm.total / 2**30, 1),
        ram_free_gib=round(vm.available / 2**30, 1),
        avx2=bool(feats.get("AVX2")),
        fma3=bool(feats.get("FMA3")),
        gpu=_core.gpu_info(),
        gpu_bench=_core.gpu_benchmark(131072),
    )
    return info


def run_case(label: str, proj: Project, threads: int, *, optional: bool = False) -> dict:
    _core.set_omp_threads(threads)
    try:
        t0 = time.perf_counter()
        r = proj.solve()
        dt = time.perf_counter() - t0
    except Exception as exc:
        if not optional:
            raise
        rec = dict(label=label, threads=threads, converged=False, error=repr(exc))
        print("CASE", json.dumps(rec), flush=True)
        return rec
    s = r.stats
    secs = {
        k: round(float(v), 4)
        for k, v in sorted(s.items(), key=lambda kv: -kv[1] if isinstance(kv[1], (int, float)) else 0)
        if k.startswith("seconds_") and isinstance(v, (int, float)) and v > 0.01
    }
    rec = dict(
        label=label,
        threads=threads,
        wall_s=round(dt, 3),
        core_s=round(float(s.get("core_seconds", 0.0)), 3),
        nodes=int(len(r.mesh.kernel.gas_nodes)),
        iterations=int(r.convergence["iterations"]),
        converged=bool(r.convergence["converged"]),
        absorbed_W=round(float(s.get("absorbed", 0.0)), 4) if "absorbed" in s else None,
        ne_avg=float(f"{s['ne_avg']:.6g}") if "ne_avg" in s else None,
        Tg_max=round(float(s["Tg_max"]), 3) if "Tg_max" in s else None,
        top_secs=secs,
    )
    if "vibration_vv_W" in s:
        rec["vibration_vv_W"] = round(float(s["vibration_vv_W"]), 6)
    if "vibration_newton_residual" in s:
        rec["vibration_newton_residual"] = float(f"{s['vibration_newton_residual']:.3g}")
    if "charge_factorizations" in s:
        rec["charge_factorizations"] = int(s["charge_factorizations"])
    if "factor_reuses" in s:
        rec["factor_reuses"] = int(s["factor_reuses"])
    if "anderson_restarts" in s:
        rec["anderson_restarts"] = int(s["anderson_restarts"])
    print("CASE", json.dumps(rec), flush=True)
    return rec


def _ion_stats(h: dict) -> dict:
    sp = next(iter(h))
    sc = h[sp]["status"]
    hits = sc == 1
    en = h[sp]["energy"][hits]
    return dict(
        gpu_used=bool(h[sp].get("gpu_used", False)),
        hit_frac=round(float(np.mean(hits)), 5),
        mean_ev=round(float(np.mean(en)), 4) if en.size else None,
    )


def run_ions_seed(threads: int):
    _core.set_omp_threads(threads)
    r = Project.from_template("icp_300mm").set_parameters(
        size=0.008, bias_mode="power", bias_power=40.0
    ).solve()
    assert r.convergence["converged"], "icp_300mm ion seed failed"
    return r


def run_ions_case(
    r,
    label: str,
    threads: int,
    *,
    samples: int,
    collisions: str,
    warmup_gpu: bool = False,
) -> dict:
    _core.set_omp_threads(threads)
    if warmup_gpu:
        r.model.parameters.compute_device = "gpu"
        ions_mod.impacts(r, samples=1024, collisions=collisions)
    out = dict(label=label, threads=threads, samples=samples, collisions=collisions, warm=warmup_gpu)
    for dev in ("cpu", "gpu"):
        r.model.parameters.compute_device = dev
        t0 = time.perf_counter()
        h = ions_mod.impacts(r, samples=samples, collisions=collisions)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out[dev] = dict(wall_ms=round(dt_ms, 2), **_ion_stats(h))
    if out["gpu"]["wall_ms"] > 0:
        out["speedup"] = round(out["cpu"]["wall_ms"] / out["gpu"]["wall_ms"], 3)
    print("IONS", json.dumps(out), flush=True)
    return out


def run_pic_case(label: str, threads: int) -> dict:
    _core.set_omp_threads(threads)
    try:
        proj = Project.from_template("pic_ar_20pa").set_parameters(
            pic_particles=20000, pic_cycles=40, pic_average=10
        )
        t0 = time.perf_counter()
        r = proj.solve()
        dt = time.perf_counter() - t0
        s = r.stats
        rec = dict(
            label=label,
            threads=threads,
            wall_s=round(dt, 3),
            core_s=round(float(s.get("core_seconds", 0.0)), 3),
            cycles=40,
            particles=20000,
            ne_avg=float(f"{s['ne_avg']:.6g}") if "ne_avg" in s else None,
            converged=bool(r.convergence["converged"]),
        )
    except Exception as exc:
        rec = dict(label=label, threads=threads, converged=False, error=repr(exc))
    print("PIC", json.dumps(rec), flush=True)
    return rec


def run_profile() -> list[dict]:
    hw = hardware_info()
    print("HARDWARE", json.dumps(hw), flush=True)
    phys = max(1, int(hw["phys_cores"]))
    results = []

    # 1. Ar/N2 high-pressure full stack (V4 + N3+/N4+ + two_state Ar + state_resolved N)
    results.append(
        run_case(
            "kang_2T_hp_6mm",
            Project.from_template("kang_2011").set_parameters(
                **ar_n2_physics(
                    "high_pressure",
                    pressure="2000 mTorr",
                    gas={"Ar": 0.5, "N2": 0.5},
                    gas_heat=True,
                    size=0.006,
                    max_iterations=800,
                    relaxation=0.25,
                )
            ),
            phys,
        )
    )

    # 2. SWP 300mm fine mesh (2 vs phys threads scaling)
    for thr in ([2, phys] if phys > 2 else [phys]):
        results.append(
            run_case(
                f"swp_300mm_3mm_t{thr}",
                Project.from_template("swp_300mm").set_parameters(size=0.003),
                thr,
            )
        )

    # 3. SWP 915 MHz ring fine mesh
    results.append(
        run_case(
            "swp_915_ring_3.5mm",
            Project.from_template("swp_915_ring").set_parameters(size=0.0035),
            phys,
        )
    )

    # 4. ICP 300mm fine mesh
    results.append(
        run_case(
            "icp_300mm_2.5mm",
            Project.from_template("icp_300mm").set_parameters(size=0.0025),
            phys,
        )
    )

    # 5. Ar/O2 electronegative ICP (general_plasma, 2 vs phys threads scaling)
    for thr in ([2, phys] if phys > 2 else [phys]):
        results.append(
            run_case(
                f"icp_ar_o2_4mm_t{thr}",
                Project.from_template("icp_ar_o2").set_parameters(size=0.004),
                thr,
            )
        )

    # 6. SiH4/Ar PECVD ICP (coupled_driver)
    results.append(
        run_case(
            "icp_sih4_ar_4mm",
            Project.from_template("icp_sih4_ar").set_parameters(size=0.004),
            phys,
        )
    )

    # 7. RF sheath ion trace CPU vs GPU (original baseline case + warm/phelps/200k)
    seed = run_ions_seed(phys)
    results.append(
        run_ions_case(
            seed, "ions_50k_cpu_vs_gpu", phys, samples=50000, collisions="constant", warmup_gpu=False
        )
    )
    results.append(
        run_ions_case(
            seed, "ions_50k_warm_constant", phys, samples=50000, collisions="constant", warmup_gpu=True
        )
    )
    results.append(
        run_ions_case(
            seed, "ions_50k_warm_phelps", phys, samples=50000, collisions="phelps", warmup_gpu=True
        )
    )
    results.append(
        run_ions_case(
            seed, "ions_200k_warm_phelps", phys, samples=200000, collisions="phelps", warmup_gpu=True
        )
    )

    # 8. Large-mesh stress benchmarks (optional so baseline assertions stay strict)
    results.append(
        run_case(
            "kang_2T_hp_3mm",
            Project.from_template("kang_2011").set_parameters(
                **ar_n2_physics(
                    "high_pressure",
                    pressure="2000 mTorr",
                    gas={"Ar": 0.5, "N2": 0.5},
                    gas_heat=True,
                    size=0.003,
                    max_iterations=800,
                    relaxation=0.25,
                )
            ),
            phys,
            optional=True,
        )
    )
    for thr in ([2, phys] if phys > 2 else [phys]):
        results.append(
            run_case(
                f"swp_300mm_1.8mm_t{thr}",
                Project.from_template("swp_300mm").set_parameters(size=0.0018),
                thr,
                optional=True,
            )
        )
    for thr in ([2, phys] if phys > 2 else [phys]):
        results.append(
            run_case(
                f"icp_ar_o2_2.5mm_t{thr}",
                Project.from_template("icp_ar_o2").set_parameters(size=0.0025),
                thr,
                optional=True,
            )
        )

    # 9. Short PIC benchmark (1t vs phys threads speedup)
    results.append(run_pic_case("pic_ar_20pa_short_t1", 1))
    results.append(run_pic_case("pic_ar_20pa_short", phys))
    return results


def test_profile_suite():
    results = run_profile()
    core_labels = {
        "kang_2T_hp_6mm",
        "swp_915_ring_3.5mm",
        "icp_300mm_2.5mm",
        "icp_sih4_ar_4mm",
    }
    for rec in results:
        lbl = rec.get("label", "")
        if lbl in core_labels or lbl.startswith(("swp_300mm_3mm_t", "icp_ar_o2_4mm_t")):
            assert rec["converged"], f"Case {lbl} did not converge"


if __name__ == "__main__":
    run_profile()
