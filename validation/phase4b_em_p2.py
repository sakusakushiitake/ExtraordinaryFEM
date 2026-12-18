"""Phase 4B-1 Standalone 2D Axisymmetric EM-Only P1 vs P2 Benchmark Runner.

Compiles tests/phase4b_em_p2.cpp with g++ (-O3 -std=c++20 -Wall -Wextra),
runs all 4 Advisor #5 §12.1 benchmark cases + isolated Case 4 memory/timing
runs + direct cross-check against extraordinaryfem._core.Mesh.field("te", ...),
writes validation/phase4b_em_p2_results.json, and prints a summary table + SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CPP_SRC = ROOT / "tests" / "phase4b_em_p2.cpp"
HDR_SRC = ROOT / "core" / "em_p2.hpp"
OUT_JSON = ROOT / "validation" / "phase4b_em_p2_results.json"
GXX = ROOT / ".tools" / "mingw64" / "bin" / "g++.exe"
MINGW_BIN = ROOT / ".tools" / "mingw64" / "bin"
EIGEN_INC = ROOT / ".tools" / "eigen-3.4.0"
CORE_INC = ROOT / "core"


def _tool_env(tmp_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["TMP"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["PATH"] = f"{MINGW_BIN};{env.get('PATH', '')}"
    return env


def compile_driver(build_dir: Path) -> tuple[Path, dict[str, Any]]:
    build_dir.mkdir(parents=True, exist_ok=True)
    exe = build_dir / "phase4b_em_p2.exe"
    cmd = [
        str(GXX),
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        f"-I{CORE_INC}",
        f"-I{EIGEN_INC}",
        str(CPP_SRC),
        "-o",
        str(exe),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        env=_tool_env(build_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    ver = subprocess.run(
        [str(GXX), "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    compiler_line = (ver.stdout.splitlines() or ["unknown"])[0].strip()
    stderr_clean = proc.stderr.strip()
    stdout_clean = proc.stdout.strip()
    info = {
        "compiler": compiler_line,
        "flags": ["-O3", "-std=c++20", "-Wall", "-Wextra"],
        "exit_code": proc.returncode,
        "stderr": stderr_clean,
        "stdout": stdout_clean,
        "warning_count": (stderr_clean + "\n" + stdout_clean).lower().count("warning:"),
    }
    if proc.returncode != 0:
        raise RuntimeError(f"Compilation failed (rc={proc.returncode}):\n{stderr_clean}\n{stdout_clean}")
    return exe, info


def run_json_cmd(exe: Path, args: list[str], tmp_dir: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [str(exe), *args],
        cwd=str(ROOT),
        env=_tool_env(tmp_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Execution failed ({args}, rc={proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def convergence_orders(rows: list[dict[str, Any]], key: str) -> list[float | None]:
    out: list[float | None] = []
    for a, b in zip(rows, rows[1:]):
        ea, eb = a.get(key, 0.0), b.get(key, 0.0)
        ha, hb = a.get("h", 0.0), b.get("h", 0.0)
        if ea and eb and ea > 0.0 and eb > 0.0 and ha > 0.0 and hb > 0.0 and ha != hb:
            out.append(round(math.log(ea / eb) / math.log(ha / hb), 3))
        else:
            out.append(None)
    return out


def interpolate_at_target_error(
    rows: list[dict[str, Any]], err_key: str, target: float
) -> dict[str, Any]:
    """Log-log interpolation of (dofs, nnz, total_ms, peak_rss_mb) at target relative error."""
    pts = [(r[err_key], r) for r in rows if r.get(err_key, 0.0) > 0.0]
    pts.sort(key=lambda x: x[0], reverse=True)  # coarse (large error) -> fine (small error)

    def _interp_pair(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        ea, eb = a[err_key], b[err_key]
        t = (math.log(target) - math.log(ea)) / (math.log(eb) - math.log(ea))
        res: dict[str, Any] = {
            "bracket_subdiv": [a["subdiv"], b["subdiv"]],
            "bracket_err": [ea, eb],
            "extrapolated": not (0.0 <= t <= 1.0),
        }
        for k in ("dofs", "free_dofs", "nnz", "total_ms", "assembly_ms", "factor_ms", "peak_rss_mb", "matrix_bytes"):
            va, vb = a.get(k, 0.0), b.get(k, 0.0)
            if va and vb and va > 0.0 and vb > 0.0:
                res[k] = math.exp(math.log(va) + t * (math.log(vb) - math.log(va)))
        return res

    for (ea, ra), (eb, rb) in zip(pts, pts[1:]):
        if ea >= target >= eb:
            return _interp_pair(ra, rb)
    if target > pts[0][0]:
        return _interp_pair(pts[0][1], pts[1][1])
    return _interp_pair(pts[-2][1], pts[-1][1])


def crosscheck_with_efem_core(cc: dict[str, Any]) -> dict[str, Any]:
    """Feed the exact Case 4 mesh and Drude plasma fields into extraordinaryfem._core."""
    sys.path.insert(0, str(ROOT))
    from extraordinaryfem import _core  # type: ignore

    r_grid = cc["r_grid"]
    z_grid = cc["z_grid"]
    nr = len(r_grid)
    nz = len(z_grid)
    R = 0.200
    H_plasma = 0.085
    z_win_top = 0.103
    z_coil_bot = 0.108
    z_coil_top = 0.118
    coil_r = (0.035, 0.080, 0.125, 0.170)
    coil_w = 0.010

    def classify(rm: float, zm: float) -> int:
        if zm < H_plasma:
            return 0
        if zm < z_win_top:
            return 1
        if z_coil_bot < zm < z_coil_top:
            for rc in coil_r:
                if abs(rm - rc) < 0.5 * coil_w:
                    return 3
        return 2

    pts = [(float(r_grid[ir]), float(z_grid[iz])) for iz in range(nz) for ir in range(nr)]
    cells: list[tuple[int, int, int]] = []
    mats: list[int] = []
    for iz in range(nz - 1):
        zm = 0.5 * (z_grid[iz] + z_grid[iz + 1])
        for ir in range(nr - 1):
            rm = 0.5 * (r_grid[ir] + r_grid[ir + 1])
            reg = classify(rm, zm)
            v00 = iz * nr + ir
            v10 = iz * nr + (ir + 1)
            v11 = (iz + 1) * nr + (ir + 1)
            v01 = (iz + 1) * nr + ir
            cells.append((v00, v10, v11))
            mats.append(reg)
            cells.append((v00, v11, v01))
            mats.append(reg)

    # Boundary tags matching core/mesh.hpp: Axis=1, Ground=3
    bd: list[tuple[int, int, int]] = []
    for iz in range(nz - 1):
        bd.append((iz * nr + 0, (iz + 1) * nr + 0, 1))
        bd.append((iz * nr + (nr - 1), (iz + 1) * nr + (nr - 1), 3))
    for ir in range(nr - 1):
        bd.append((0 * nr + ir, 0 * nr + (ir + 1), 3))
        bd.append(((nz - 1) * nr + ir, (nz - 1) * nr + (ir + 1), 3))

    core_mesh = _core.Mesh(pts, cells, mats, bd)

    # Compute identical nodal (ne, nu) on gas nodes in core_mesh.gas_nodes order
    ne_bg = 5.0e15
    ne_peak = 2.5e17
    nu_0 = 8.0e7
    gas_nodes = list(core_mesh.gas_nodes)
    ne_arr = np.empty(len(gas_nodes), dtype=np.float64)
    nu_arr = np.empty(len(gas_nodes), dtype=np.float64)
    for k, gid in enumerate(gas_nodes):
        r, z = pts[gid]
        cr = math.cos(0.5 * math.pi * r / R)
        sz = max(0.0, math.sin(math.pi * z / H_plasma))
        dz = (z - 0.68 * H_plasma) / (0.20 * H_plasma)
        peak = 0.4 + 0.6 * math.exp(-0.5 * dz * dz)
        ne_arr[k] = ne_bg + ne_peak * (cr * cr) * sz * peak
        nu_arr[k] = nu_0 * (1.0 + 0.35 * min(1.0, max(0.0, z / H_plasma)))

    media = [
        [1.0, 0.0, 0.0, 1.0, 0.0],
        [3.78, 0.0002, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 1.0, 1.0e6],
    ]
    params = {
        "frequency": float(cc["freq_hz"]),
        "discharge": 0.0,  # unscaled impressed J_phi = 1e6 A/m^2, PEC walls
        "power": 0.0,
        "wall_sigma": 0.0,
    }
    out = core_mesh.field("te", params, media, {"ne": ne_arr, "nu": nu_arr})
    stats = out["stats"]
    A_core = np.asarray(out["nodes"]["Aphi_re"]) + 1j * np.asarray(out["nodes"]["Aphi_im"])
    A_p1 = np.asarray(cc["A_re"]) + 1j * np.asarray(cc["A_im"])

    A_rel_l2 = float(np.linalg.norm(A_p1 - A_core) / max(np.linalg.norm(A_core), 1e-30))
    A_rel_linf = float(np.max(np.abs(A_p1 - A_core)) / max(np.max(np.abs(A_core)), 1e-30))
    p_abs_core = float(stats["absorbed"])
    p_diel_core = float(stats["dielectric_loss"])
    p_in_core = float(stats["incident"])
    w_mag_core = float(stats["magnetic_energy"])

    return {
        "subdiv": cc["subdiv"],
        "nodes": len(pts),
        "tris": len(cells),
        "standalone_p1_P_in_W": cc["P_in_W"],
        "core_P_in_W": p_in_core,
        "P_in_rel_diff": abs(cc["P_in_W"] - p_in_core) / max(abs(p_in_core), 1e-30),
        "standalone_p1_P_abs_W": cc["P_abs_W"],
        "core_P_abs_W": p_abs_core,
        "P_abs_rel_diff": abs(cc["P_abs_W"] - p_abs_core) / max(abs(p_abs_core), 1e-30),
        "standalone_p1_P_diel_W": cc["P_diel_W"],
        "core_P_diel_W": p_diel_core,
        "P_diel_rel_diff": abs(cc["P_diel_W"] - p_diel_core) / max(abs(p_diel_core), 1e-30),
        "standalone_p1_W_mag_J": cc["W_mag_J"],
        "core_W_mag_J": w_mag_core,
        "W_mag_rel_diff": abs(cc["W_mag_J"] - w_mag_core) / max(abs(w_mag_core), 1e-30),
        "nodal_A_phi_rel_l2": A_rel_l2,
        "nodal_A_phi_rel_linf": A_rel_linf,
        "notes": (
            "Standalone P1 uses 12-pt Dunavant deg-6 quadrature vs core Wave::te 7-pt Dunavant deg-5 "
            "and exact element-averaged plasma sigma; W_mag in core Wave::te uses centroid B approximation "
            "while standalone P1 integrates |B|^2 with 12-pt quadrature."
        ),
    }


def main() -> int:
    build_dir = ROOT / "runs" / "phase4b_em_p2_build"
    exe, comp_info = compile_driver(build_dir)
    if comp_info["warning_count"] != 0:
        raise RuntimeError(f"Expected 0 compiler warnings, got {comp_info['warning_count']}:\n{comp_info['stderr']}")

    raw = run_json_cmd(exe, ["--ref-subdiv", "16"], build_dir)

    # Isolated OS-level peak RSS and cold timing per Case 4 (order, subdiv)
    c4 = raw["case4_icp_frozen_plasma"]
    for ord_key in ("p1", "p2"):
        for row in c4[ord_key]:
            iso = run_json_cmd(exe, ["--single-case4", ord_key, str(row["subdiv"])], build_dir)
            row["peak_rss_mb"] = iso["peak_rss_mb"]
            row["isolated_total_ms"] = iso["total_ms"]

    # Attach observed convergence orders
    c1 = raw["case1_cavity_te011"]
    c1["orders"] = {
        k: {
            "L2_E_rel": convergence_orders(c1[k], "L2_E_rel"),
            "energy_B_rel": convergence_orders(c1[k], "energy_B_rel"),
            "freq_rel_err": convergence_orders(c1[k], "freq_rel_err"),
        }
        for k in ("p1", "p2")
    }

    c2 = raw["case2_layered_dielectric"]
    c2["orders"] = {
        k: {
            "L2_E_rel": convergence_orders(c2[k], "L2_E_rel"),
            "energy_B_rel": convergence_orders(c2[k], "energy_B_rel"),
            "freq_rel_err": convergence_orders(c2[k], "freq_rel_err"),
            "interface_E_rel_err": convergence_orders(c2[k], "interface_E_rel_err"),
        }
        for k in ("p1", "p2")
    }

    c3 = raw["case3_lossy_wall"]
    for sub in ("sidewall_ss_13p56mhz", "sidewall_ss_2ghz", "all_walls_al_13p56mhz"):
        sc = c3[sub]
        sc["orders"] = {}
        for k in ("p1", "p2"):
            sc["orders"][k] = {"P_wall_rel_err": convergence_orders(sc[k], "P_wall_rel_err")}
            if "L2_E_rel" in sc[k][0]:
                sc["orders"][k]["L2_E_rel"] = convergence_orders(sc[k], "L2_E_rel")

    c4["orders"] = {
        k: {
            "L2_E_plasma_rel": convergence_orders(c4[k], "L2_E_plasma_rel"),
            "L2_Q_plasma_rel": convergence_orders(c4[k], "L2_Q_plasma_rel"),
            "dP_abs_rel": convergence_orders(c4[k], "dP_abs_rel"),
            "dZ_coil_rel": convergence_orders(c4[k], "dZ_coil_rel"),
        }
        for k in ("p1", "p2")
    }

    # Equal-accuracy comparison for Case 4 at 1% (1e-2) and 0.1% (1e-3) in L2(Q)
    eq_acc: dict[str, Any] = {}
    for label, metric, target in [
        ("L2_Q_1pct", "L2_Q_plasma_rel", 1.0e-2),
        ("L2_Q_0p1pct", "L2_Q_plasma_rel", 1.0e-3),
        ("dP_abs_0p1pct", "dP_abs_rel", 1.0e-3),
        ("dZ_coil_1pct", "dZ_coil_rel", 1.0e-2),
    ]:
        p1_i = interpolate_at_target_error(c4["p1"], metric, target)
        p2_i = interpolate_at_target_error(c4["p2"], metric, target)
        eq_acc[label] = {
            "metric": metric,
            "target_rel_err": target,
            "p1": p1_i,
            "p2": p2_i,
            "p2_advantage_ratios_p1_over_p2": {
                k: round(p1_i[k] / p2_i[k], 2)
                for k in ("dofs", "nnz", "total_ms", "peak_rss_mb")
                if k in p1_i and k in p2_i and p2_i[k] > 0
            },
        }
    c4["equal_accuracy_comparison"] = eq_acc

    # Cross-check P1 against production extraordinaryfem._core Wave::te
    cc_raw = run_json_cmd(exe, ["--crosscheck-core", "4"], build_dir)
    c4["core_crosscheck"] = crosscheck_with_efem_core(cc_raw)

    # Honest coupled-PECVD Amdahl assessment (Advisor #5 §12.1)
    q01_speedup = eq_acc["L2_Q_0p1pct"]["p2_advantage_ratios_p1_over_p2"]["total_ms"]
    em_frac_lo, em_frac_hi = 0.04, 0.08
    amdahl_lo = 1.0 / ((1.0 - em_frac_lo) + em_frac_lo / q01_speedup)
    amdahl_hi = 1.0 / ((1.0 - em_frac_hi) + em_frac_hi / q01_speedup)
    c4["coupled_pecvd_assessment"] = {
        "standalone_em_p2_speedup_at_0p1pct_L2Q": q01_speedup,
        "em_share_of_r1_e2_total_time_range": [em_frac_lo, em_frac_hi],
        "amdahl_max_end_to_end_speedup_range": [round(amdahl_lo, 4), round(amdahl_hi, 4)],
        "recommendation": (
            "Standalone 2D axisymmetric EM P2 delivers strong equal-accuracy gains over P1 "
            f"(~{eq_acc['L2_Q_1pct']['p2_advantage_ratios_p1_over_p2']['dofs']:.1f}x-"
            f"{eq_acc['L2_Q_0p1pct']['p2_advantage_ratios_p1_over_p2']['dofs']:.1f}x fewer DOFs and "
            f"~{eq_acc['L2_Q_1pct']['p2_advantage_ratios_p1_over_p2']['total_ms']:.1f}x-"
            f"{q01_speedup:.1f}x faster at 1%-0.1% L2(Q) error). However, because EM accounts for only "
            "~4-8% of total coupled 2D R1 SiH4/Ar PECVD runtime, replacing 2D EM with P2 yields at most "
            f"a {(amdahl_lo - 1.0)*100:.1f}%-{(amdahl_hi - 1.0)*100:.1f}% end-to-end coupled speedup. "
            "EM-only P2 is therefore NOT a high-leverage runtime optimization for 2D R1 PECVD; its primary "
            "value is eliminating EM discretization/skin-depth error on the existing transport mesh (without "
            "nested EM sub-meshing) and serving as a verified high-order prototype ahead of 3D EM."
        ),
    }

    payload = {
        "schema_version": 1,
        "benchmark": "phase4b1_em_p2_axisymmetric",
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "compilation": comp_info,
            "sources_sha256": {
                "core/em_p2.hpp": hashlib.sha256(HDR_SRC.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                "tests/phase4b_em_p2.cpp": hashlib.sha256(CPP_SRC.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            },
        },
        **raw,
    }

    json_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    OUT_JSON.write_bytes(json_bytes)
    out_sha = hashlib.sha256(json_bytes).hexdigest()

    # Print clear summary table
    print("=== Phase 4B-1 Axisymmetric EM P1 vs P2 Benchmark Summary ===")
    print(f"Compiler : {comp_info['compiler']} ({' '.join(comp_info['flags'])}) | warnings={comp_info['warning_count']}")
    print(f"Case 1 TE011   | P1 L2 ord={c1['orders']['p1']['L2_E_rel'][-1]:.2f}, freq ord={c1['orders']['p1']['freq_rel_err'][-1]:.2f} "
          f"| P2 L2 ord={c1['orders']['p2']['L2_E_rel'][-1]:.2f}, E_B ord={c1['orders']['p2']['energy_B_rel'][-1]:.2f}, freq ord={c1['orders']['p2']['freq_rel_err'][-1]:.2f}")
    print(f"Case 2 Layered | P1 L2 ord={c2['orders']['p1']['L2_E_rel'][-1]:.2f}, freq ord={c2['orders']['p1']['freq_rel_err'][-1]:.2f} "
          f"| P2 L2 ord={c2['orders']['p2']['L2_E_rel'][-1]:.2f}, E_B ord={c2['orders']['p2']['energy_B_rel'][-1]:.2f}, freq ord={c2['orders']['p2']['freq_rel_err'][-1]:.2f}")
    for sub in ("sidewall_ss_13p56mhz", "sidewall_ss_2ghz", "all_walls_al_13p56mhz"):
        sc = c3[sub]
        pbal_max = max(max(x["power_balance_rel_err"] for x in sc["p1"]), max(x["power_balance_rel_err"] for x in sc["p2"]))
        print(f"Case 3 {sub:22s} | P2 P_wall ord={sc['orders']['p2']['P_wall_rel_err'][-1]:.2f} | max |dP|/P_in={pbal_max:.2e}")

    print("\n--- Case 4 Frozen-Plasma ICP (13.56 MHz, icp_sih4_ar 4-region geometry) ---")
    print(f"Reference: P2 subdiv={c4['ref_subdiv']} ({c4['ref_dofs']} DOFs) | P_abs={c4['ref_P_abs_W']:.3f} W | "
          f"Z_coil={c4['ref_Z_coil_re_ohm']:.4f} + j{c4['ref_Z_coil_im_ohm']:.4f} Ohm | pbal={c4['ref_power_balance_rel_err']:.2e}")
    print(f"{'Ord':>3} {'Sub':>3} {'DOFs':>7} {'NNZ':>8} {'Total ms':>9} {'RSS MB':>7} {'L2(E_p)':>9} {'L2(Q)':>9} {'dP_abs':>9} {'dZ_coil':>9} {'|dP|/Pin':>9}")
    for ord_key in ("p1", "p2"):
        for r in c4[ord_key]:
            print(
                f"{ord_key.upper():>3} {r['subdiv']:>3d} {r['dofs']:>7d} {r['nnz']:>8d} "
                f"{r['total_ms']:>9.2f} {r['peak_rss_mb']:>7.1f} "
                f"{r['L2_E_plasma_rel']:>9.2e} {r['L2_Q_plasma_rel']:>9.2e} "
                f"{r['dP_abs_rel']:>9.2e} {r['dZ_coil_rel']:>9.2e} {r['power_balance_rel_err']:>9.1e}"
            )

    print("\n--- Equal-Accuracy Comparison (P1 / P2 ratio; >1 favors P2) ---")
    for label, entry in eq_acc.items():
        rat = entry["p2_advantage_ratios_p1_over_p2"]
        print(
            f"  {label:14s} (err={entry['target_rel_err']:.0e}): "
            f"DOFs {rat['dofs']:5.2f}x | NNZ {rat['nnz']:5.2f}x | Time {rat['total_ms']:5.2f}x | PeakRSS {rat['peak_rss_mb']:4.2f}x"
        )

    cc = c4["core_crosscheck"]
    print(
        f"\n_core Wave::te cross-check (subdiv={cc['subdiv']}): "
        f"nodal A_phi rel_L2={cc['nodal_A_phi_rel_l2']:.2e} | "
        f"P_in rel_diff={cc['P_in_rel_diff']:.2e} | P_abs rel_diff={cc['P_abs_rel_diff']:.2e}"
    )
    print(f"Coupled R1 PECVD Amdahl speedup bound (4-8% EM share): {amdahl_lo:.3f}x - {amdahl_hi:.3f}x")
    print(f"Output : {OUT_JSON.relative_to(ROOT)}")
    print(f"SHA-256: {out_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
