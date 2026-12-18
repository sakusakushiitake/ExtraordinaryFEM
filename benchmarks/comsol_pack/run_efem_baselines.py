"""Generate ExtraordinaryFEM baseline results for the COMSOL 6.4 / v2027 cross-validation pack.

Runs Separation-Ladder Cases C0, C1, C2, and C3, records cold/warm wall-clock
times and Windows process PeakWorkingSetSize RSS, and writes lightweight 1D
line-profile CSVs plus a compact JSON summary (< 60 KB) to efem_results/.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import shutil
import sys
import time
from ctypes import wintypes
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.special import j0

from extraordinaryfem import Project
from extraordinaryfem.chemistry import EV
from extraordinaryfem.config import Boundary, Material, Region

EFEM_OUT = PACK_DIR / "efem_results"
M_AR = 39.948 * 1.66053906660e-27
J01 = 2.404825557695773


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def peak_rss_mb() -> float | None:
    if os.name == "nt":
        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        proc = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(proc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    return None


def _clean(val) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _write_csv(path: Path, header: list[str], cols: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        n = len(cols[0])
        for i in range(n):
            w.writerow([f"{float(c[i]):.8e}" for c in cols])


def build_c0_c1_icp_project(mesh_size: float, *, mode: str = "icp") -> Project:
    p = Project.from_template("icp_300mm")
    mats = [m.model_dump() for m in p.model.materials]
    mats[1].update(name="Quartz", epsilon_r=3.78, loss_tangent=0.0002, conductivity=0.0)
    mats[3].update(name="Coil", conductivity=0.0, source=1.0)
    p.set_parameters(
        radius=0.150,
        gap=0.080,
        stage_height=0.0,
        wafer_radius=0.120,
        guard=0.005,
        outlet_width=0.020,
        inlet_height=0.008,
        window=0.015,
        shield_height=0.060,
        rings=[0.030, 0.060, 0.090, 0.120],
        coil_width=0.010,
        coil_height=0.010,
        coil_standoff=0.005,
        materials=mats,
        size=mesh_size,
        wall_conductivity=0.0,
        bias_mode="off",
        gas={"Ar": 1.0},
        gas_temperature=300.0,
        wall_temperature=300.0,
        gas_heat=False,
        flow_sccm=0.0,
        secondary_emission=0.0,
    )
    if mode == "magnetic":
        p.set_parameters(
            mode="magnetic",
            magnetic_frequency=13.56e6,
            microwave_power=0.0,
            ne_initial=0.0,
        )
    else:
        p.set_parameters(
            mode="icp",
            microwave_frequency=13.56e6,
            icp_power_plane="absorbed",
            electron_transport="eedf",
            ne_initial=1.0e17,
            te_initial=2.5,
            relaxation=0.18,
            max_iterations=360,
        )
    return p


def build_c0_c2_swp_project(mesh_size: float, *, mode: str = "swp") -> Project:
    regions = [
        Region(
            name="plasma",
            material=0,
            points=[(0.0, 0.0), (0.150, 0.0), (0.150, 0.100), (0.0, 0.100)],
        ),
        Region(
            name="quartz",
            material=1,
            points=[(0.0, 0.100), (0.150, 0.100), (0.150, 0.120), (0.0, 0.120)],
        ),
        Region(
            name="coax_air",
            material=2,
            points=[(0.010, 0.120), (0.023, 0.120), (0.023, 0.180), (0.010, 0.180)],
        ),
    ]
    boundaries = [
        Boundary(kind="wafer", start=(0.0, 0.0), end=(0.150, 0.0)),
        Boundary(kind="inner", start=(0.010, 0.180), end=(0.023, 0.180)),
    ]
    materials = [
        Material(name="Argon plasma", epsilon_r=1.0, loss_tangent=0.0, conductivity=0.0),
        Material(name="Quartz window", epsilon_r=3.78, loss_tangent=0.0002, conductivity=0.0),
        Material(name="Coax air", epsilon_r=1.0, loss_tangent=0.0, conductivity=0.0),
    ]
    p = Project(
        {
            "name": "C0_C2_SINGLE_COAX_SWP",
            "geometry": {
                "template": "custom",
                "radius": 0.150,
                "wafer_radius": 0.150,
                "gap": 0.100,
                "window": 0.020,
                "regions": [r.model_dump() for r in regions],
                "boundaries": [b.model_dump() for b in boundaries],
            },
            "mesh": {"size": mesh_size, "wall_factor": 0.6, "interface_spacing": min(0.001, mesh_size / 3.0)},
            "materials": [m.model_dump() for m in materials],
            "parameters": {
                "mode": mode,
                "microwave_frequency": 2.45e9,
                "microwave_power": 300.0,
                "inner_power_fraction": 1.0,
                "matching": "off",
                "microwave_reference": "incident" if mode == "microwave" else "absorbed",
                "wall_conductivity": 0.0,
                "bias_mode": "off",
                "gas": {"Ar": 1.0},
                "pressure": 20.0 * 0.133322368421,
                "gas_temperature": 300.0,
                "wall_temperature": 300.0,
                "gas_heat": False,
                "flow_sccm": 0.0,
                "secondary_emission": 0.0,
                "electron_transport": "eedf",
                "ne_initial": 0.0 if mode == "microwave" else 1.5e17,
                "te_initial": 2.5,
                "relaxation": 0.14,
                "max_iterations": 420,
            },
        }
    )
    return p


def _frozen_ne_nu(mesh, R: float, H: float, ne0: float, nu: float) -> dict[str, np.ndarray]:
    pts = mesh.points[mesh.kernel.gas_nodes]
    r = pts[:, 0]
    z = pts[:, 1]
    shape = np.maximum(1e-3, j0(J01 * r / R) * np.sin(np.pi * z / H))
    ne = ne0 * shape
    return {"ne": ne, "nu": np.full_like(ne, nu)}


def run_c0_icp() -> dict:
    runs = []
    for h in (0.006, 0.003, 0.0015):
        p = build_c0_c1_icp_project(h, mode="magnetic")
        mesh = p.mesh()
        fields = _frozen_ne_nu(mesh, 0.150, 0.080, 2.0e17, 5.0e7)
        t0 = time.perf_counter()
        r = p.solve(fields=fields)
        cold_s = time.perf_counter() - t0
        # Scale linear 1 A/m^2 field to P_abs = 300 W for direct comparison
        p_abs_unit = float(r.stats.get("absorbed", 0.0))
        scale = math.sqrt(300.0 / p_abs_unit) if p_abs_unit > 0 else 1.0
        # Coil area is 4 turns * (0.01*0.01 m^2); each turn has 1 A/m^2 -> I_turn = 1e-4 A peak
        i_turn_unit = 0.010 * 0.010
        r_coil = 2.0 * p_abs_unit / (i_turn_unit * i_turn_unit) if i_turn_unit > 0 else 0.0
        entry = {
            "h_m": h,
            "nodes": len(mesh.points),
            "elements": len(mesh.triangles),
            "cold_wall_s": round(cold_s, 4),
            "unit_absorbed_W": _clean(p_abs_unit),
            "unit_dielectric_loss_W": _clean(r.stats.get("dielectric_loss", 0.0)),
            "scaled_300W_E_scale": round(scale, 6),
            "coil_plasma_resistance_ohm": _clean(r_coil),
            "em_error": _clean(r.stats.get("em_error")),
        }
        runs.append(entry)
        if h == 0.0015:
            rad = r.line((0.0, 0.065), (0.150, 0.065), ["E_rms", "q_mw"], 61, material=0)
            ax = r.line((0.060, 0.0), (0.060, 0.080), ["E_rms", "q_mw"], 41, material=0)
            _write_csv(
                EFEM_OUT / "C0_icp_frozen_em_radial.csv",
                ["r_m", "E_rms_V_m", "q_mw_W_m3"],
                [np.linspace(0.0, 0.150, 61), rad["E_rms"] * scale, rad["q_mw"] * (scale * scale)],
            )
            _write_csv(
                EFEM_OUT / "C0_icp_frozen_em_axial.csv",
                ["z_m", "E_rms_V_m", "q_mw_W_m3"],
                [np.linspace(0.0, 0.080, 41), ax["E_rms"] * scale, ax["q_mw"] * (scale * scale)],
            )
        print(f"[C0-icp] h={h} nodes={entry['nodes']} cold={entry['cold_wall_s']}s R_coil={entry['coil_plasma_resistance_ohm']:.4f} ohm", flush=True)
    return {"case_id": "C0_icp_frozen_em", "refinement_runs": runs}


def run_c0_swp() -> dict:
    sub_out = {}
    for sub_id, ne0, subcell in (
        ("subcritical", 4.0e16, True),
        ("overdense_subcell_on", 2.0e17, True),
        ("overdense_subcell_off", 2.0e17, False),
    ):
        runs = []
        for h in (0.005, 0.003, 0.002):
            p = build_c0_c2_swp_project(h, mode="microwave").set_parameters(subcell=subcell)
            mesh = p.mesh()
            fields = _frozen_ne_nu(mesh, 0.150, 0.100, ne0, 2.0e8)
            t0 = time.perf_counter()
            r = p.solve(fields=fields)
            cold_s = time.perf_counter() - t0
            p_inc = float(r.stats.get("incident", 300.0))
            p_ref = float(r.stats.get("reflected", 0.0))
            s11_mag = math.sqrt(max(0.0, p_ref / p_inc)) if p_inc > 0 else 0.0
            entry = {
                "h_m": h,
                "nodes": len(mesh.points),
                "elements": len(mesh.triangles),
                "cold_wall_s": round(cold_s, 4),
                "incident_W": _clean(p_inc),
                "reflected_W": _clean(p_ref),
                "absorbed_W": _clean(r.stats.get("absorbed")),
                "dielectric_loss_W": _clean(r.stats.get("dielectric_loss")),
                "S11_mag": round(s11_mag, 6),
                "em_error": _clean(r.stats.get("em_error")),
            }
            runs.append(entry)
            if h == 0.002 and sub_id in ("subcritical", "overdense_subcell_on"):
                tag = "subcritical" if sub_id == "subcritical" else "overdense"
                rad = r.line((0.0, 0.095), (0.150, 0.095), ["E_rms", "H_rms", "q_mw"], 61, material=0)
                ax = r.line((0.030, 0.0), (0.030, 0.100), ["E_rms", "H_rms", "q_mw"], 51, material=0)
                _write_csv(
                    EFEM_OUT / f"C0_swp_{tag}_radial.csv",
                    ["r_m", "E_rms_V_m", "H_rms_A_m", "q_mw_W_m3"],
                    [np.linspace(0.0, 0.150, 61), rad["E_rms"], rad["H_rms"], rad["q_mw"]],
                )
                _write_csv(
                    EFEM_OUT / f"C0_swp_{tag}_axial.csv",
                    ["z_m", "E_rms_V_m", "H_rms_A_m", "q_mw_W_m3"],
                    [np.linspace(0.0, 0.100, 51), ax["E_rms"], ax["H_rms"], ax["q_mw"]],
                )
            print(f"[C0-swp:{sub_id}] h={h} nodes={entry['nodes']} P_abs={entry['absorbed_W']:.2f}W |S11|={entry['S11_mag']}", flush=True)
        sub_out[sub_id] = runs
    return {"case_id": "C0_swp_frozen_em", "subcases": sub_out}


def run_c1_ar_icp() -> dict:
    points = [
        ("20mTorr_100W_maxwell", 20.0, 100.0, "maxwellian"),
        ("20mTorr_300W_maxwell", 20.0, 300.0, "maxwellian"),
        ("50mTorr_300W_maxwell", 50.0, 300.0, "maxwellian"),
        ("20mTorr_300W_twoterm", 20.0, 300.0, "two_term"),
        ("50mTorr_300W_twoterm", 50.0, 300.0, "two_term"),
    ]
    out = []
    for pid, p_mtorr, p_abs, eedf in points:
        p = build_c0_c1_icp_project(0.003, mode="icp").set_parameters(
            pressure=f"{p_mtorr} mTorr",
            microwave_power=p_abs,
            eedf=eedf,
        )
        t0 = time.perf_counter()
        r = p.solve()
        cold_s = time.perf_counter() - t0
        center = r.sample([[0.0, 0.040]], ["ne", "Te", "potential", "Ar_meta"], material=0)
        entry = {
            "point_id": pid,
            "pressure_mTorr": p_mtorr,
            "P_abs_W": p_abs,
            "eedf": eedf,
            "converged": bool(r.convergence["converged"]),
            "iterations": int(r.convergence["iterations"]),
            "nodes": len(r.mesh.points),
            "cold_wall_s": round(cold_s, 3),
            "ne_max_m3": _clean(r.stats.get("ne_max")),
            "ne_center_m3": _clean(center["ne"][0]),
            "Te_center_eV": _clean(center["Te"][0]),
            "phi_center_V": _clean(center["potential"][0]),
            "Ar_meta_center_m3": _clean(center["Ar_meta"][0]),
            "absorbed_W": _clean(r.power_balance.get("absorbed")),
            "electron_wall_loss_W": _clean(r.power_balance.get("electron_wall_loss")),
            "energy_error": _clean(r.power_balance.get("energy_error")),
            "warnings": list(r.warnings),
        }
        out.append(entry)
        if pid in ("20mTorr_300W_maxwell", "20mTorr_300W_twoterm", "50mTorr_300W_twoterm"):
            rad = r.line((0.0, 0.040), (0.150, 0.040), ["ne", "Te", "potential", "Ar_meta"], 61, material=0)
            ax = r.line((0.0, 0.0), (0.0, 0.080), ["ne", "Te", "potential", "q_mw"], 41, material=0)
            _write_csv(
                EFEM_OUT / f"C1_ar_icp_{pid}_radial.csv",
                ["r_m", "ne_m3", "Te_eV", "potential_V", "Ar_meta_m3"],
                [np.linspace(0.0, 0.150, 61), rad["ne"], rad["Te"], rad["potential"], rad["Ar_meta"]],
            )
            _write_csv(
                EFEM_OUT / f"C1_ar_icp_{pid}_axial.csv",
                ["z_m", "ne_m3", "Te_eV", "potential_V", "q_mw_W_m3"],
                [np.linspace(0.0, 0.080, 41), ax["ne"], ax["Te"], ax["potential"], ax["q_mw"]],
            )
        print(f"[C1-icp] {pid}: conv={entry['converged']} ne0={entry['ne_center_m3']:.3e} Te0={entry['Te_center_eV']:.3f}eV t={entry['cold_wall_s']}s", flush=True)
    return {"case_id": "C1_pure_ar_icp", "points": out}


def run_c2_ar_swp() -> dict:
    points = [
        ("20mTorr_200W_maxwell", 20.0, 200.0, "maxwellian"),
        ("50mTorr_200W_maxwell", 50.0, 200.0, "maxwellian"),
        ("50mTorr_400W_maxwell", 50.0, 400.0, "maxwellian"),
        ("50mTorr_200W_twoterm", 50.0, 200.0, "two_term"),
    ]
    out = []
    for pid, p_mtorr, p_abs, eedf in points:
        p = build_c0_c2_swp_project(0.0035, mode="swp").set_parameters(
            pressure=f"{p_mtorr} mTorr",
            microwave_power=p_abs,
            eedf=eedf,
        )
        t0 = time.perf_counter()
        r = p.solve()
        cold_s = time.perf_counter() - t0
        rad = r.line((0.0, 0.045), (0.150, 0.045), ["ne", "Te", "potential", "Ar_meta", "Ar_plus"], 61, material=0)
        jis = 0.61 * EV * rad["Ar_plus"] * np.sqrt(EV * np.maximum(rad["Te"], 1e-6) / M_AR)
        r_grid = np.linspace(0.0, 0.150, 61)
        # Area-weighted wafer-disk (r <= 0.147 m) mean and CV
        mask = r_grid <= 0.147
        w = r_grid[mask]
        j_mean = float(np.trapezoid(jis[mask] * w, r_grid[mask]) / np.trapezoid(w, r_grid[mask]))
        j_var = float(np.trapezoid(((jis[mask] - j_mean) ** 2) * w, r_grid[mask]) / np.trapezoid(w, r_grid[mask]))
        j_cv_pct = math.sqrt(max(0.0, j_var)) / max(j_mean, 1e-30) * 100.0
        entry = {
            "point_id": pid,
            "pressure_mTorr": p_mtorr,
            "P_abs_W": p_abs,
            "eedf": eedf,
            "converged": bool(r.convergence["converged"]),
            "iterations": int(r.convergence["iterations"]),
            "nodes": len(r.mesh.points),
            "cold_wall_s": round(cold_s, 3),
            "ne_max_m3": _clean(r.stats.get("ne_max")),
            "ne_probe_center_m3": _clean(rad["ne"][0]),
            "Te_probe_center_eV": _clean(rad["Te"][0]),
            "Jis_area_mean_A_m2": round(j_mean, 3),
            "Jis_area_cv_pct": round(j_cv_pct, 3),
            "incident_W": _clean(r.power_balance.get("incident")),
            "reflected_W": _clean(r.power_balance.get("reflected")),
            "absorbed_W": _clean(r.power_balance.get("absorbed")),
            "em_error": _clean(r.power_balance.get("em_error")),
            "energy_error": _clean(r.power_balance.get("energy_error")),
            "warnings": list(r.warnings),
        }
        out.append(entry)
        if pid in ("50mTorr_200W_maxwell", "50mTorr_200W_twoterm"):
            ax = r.line((0.0, 0.0), (0.0, 0.100), ["ne", "Te", "potential", "q_mw"], 51, material=0)
            _write_csv(
                EFEM_OUT / f"C2_ar_swp_{pid}_radial.csv",
                ["r_m", "ne_m3", "Te_eV", "potential_V", "Ar_meta_m3", "Jis_A_m2"],
                [r_grid, rad["ne"], rad["Te"], rad["potential"], rad["Ar_meta"], jis],
            )
            _write_csv(
                EFEM_OUT / f"C2_ar_swp_{pid}_axial.csv",
                ["z_m", "ne_m3", "Te_eV", "potential_V", "q_mw_W_m3"],
                [np.linspace(0.0, 0.100, 51), ax["ne"], ax["Te"], ax["potential"], ax["q_mw"]],
            )
        print(f"[C2-swp] {pid}: conv={entry['converged']} ne0={entry['ne_probe_center_m3']:.3e} Te0={entry['Te_probe_center_eV']:.3f}eV CV={entry['Jis_area_cv_pct']}% t={entry['cold_wall_s']}s", flush=True)
    return {"case_id": "C2_single_coax_ar_swp", "points": out}


def run_c3_ar_o2() -> dict:
    p = Project.from_template("icp_ar_o2")
    t0 = time.perf_counter()
    r = p.solve()
    cold_s = time.perf_counter() - t0
    center = r.sample([[0.0, 0.075]], ["ne", "O_minus", "O2_plus", "Ar_plus", "Te", "potential"], material=0)
    rad = r.line((0.0, 0.075), (0.300, 0.075), ["ne", "O_minus", "O2_plus", "Ar_plus", "Te", "potential"], 61, material=0)
    ax = r.line((0.0, 0.0), (0.0, 0.150), ["ne", "O_minus", "O2_plus", "Te", "potential"], 51, material=0)
    _write_csv(
        EFEM_OUT / "C3_ar_o2_icp_radial.csv",
        ["r_m", "ne_m3", "O_minus_m3", "O2_plus_m3", "Ar_plus_m3", "Te_eV", "potential_V"],
        [np.linspace(0.0, 0.300, 61), rad["ne"], rad["O_minus"], rad["O2_plus"], rad["Ar_plus"], rad["Te"], rad["potential"]],
    )
    _write_csv(
        EFEM_OUT / "C3_ar_o2_icp_axial.csv",
        ["z_m", "ne_m3", "O_minus_m3", "O2_plus_m3", "Te_eV", "potential_V"],
        [np.linspace(0.0, 0.150, 51), ax["ne"], ax["O_minus"], ax["O2_plus"], ax["Te"], ax["potential"]],
    )
    ne0 = float(center["ne"][0])
    om0 = float(center["O_minus"][0])
    entry = {
        "case_id": "C3_ar_o2_icp",
        "driver": r.metadata.get("plasma_model", "GeneralPlasma"),
        "converged": bool(r.convergence["converged"]),
        "iterations": int(r.convergence["iterations"]),
        "nodes": len(r.mesh.points),
        "cold_wall_s": round(cold_s, 3),
        "ne_max_m3": _clean(r.stats.get("ne_max")),
        "O_minus_max_m3": _clean(np.max(r.nodes["O_minus"])),
        "alpha_0": round(om0 / max(ne0, 1e-30), 4),
        "alpha_s_max": _clean(r.stats.get("alpha_s_max")),
        "Te_center_eV": _clean(center["Te"][0]),
        "phi_center_V": _clean(center["potential"][0]),
        "absorbed_W": _clean(r.power_balance.get("absorbed")),
        "element_error": _clean(r.stats.get("element_error")),
        "warnings": list(r.warnings),
    }
    print(f"[C3-Ar/O2] conv={entry['converged']} alpha0={entry['alpha_0']} Te0={entry['Te_center_eV']:.3f}eV t={entry['cold_wall_s']}s", flush=True)
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workdir", type=Path, default=PACK_DIR.parent.parent / "runs" / "comsol_pack_work")
    ap.add_argument("--only", choices=["all", "c0", "c1", "c2", "c3"], default="all")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    EFEM_OUT.mkdir(parents=True, exist_ok=True)
    t_begin = time.perf_counter()
    summary = {
        "schema_version": 1,
        "solver": {
            "name": "ExtraordinaryFEM",
            "os": platform.platform(),
            "machine": platform.machine(),
            "omp_threads": os.environ.get("OMP_NUM_THREADS", "default"),
        },
        "cases": {},
    }
    try:
        if args.only in ("all", "c0"):
            summary["cases"]["C0_icp_frozen_em"] = run_c0_icp()
            summary["cases"]["C0_swp_frozen_em"] = run_c0_swp()
        if args.only in ("all", "c1"):
            summary["cases"]["C1_pure_ar_icp"] = run_c1_ar_icp()
        if args.only in ("all", "c2"):
            summary["cases"]["C2_single_coax_ar_swp"] = run_c2_ar_swp()
        if args.only in ("all", "c3"):
            summary["cases"]["C3_ar_o2_icp"] = run_c3_ar_o2()
        summary["peak_rss_mb"] = peak_rss_mb()
        summary["total_elapsed_s"] = round(time.perf_counter() - t_begin, 2)
        dest = EFEM_OUT / "efem_baselines_summary.json"
        dest.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")
        print(f"Wrote {dest} ({dest.stat().st_size} bytes), peak_rss={summary['peak_rss_mb']} MB", flush=True)
    finally:
        if args.workdir.exists():
            shutil.rmtree(args.workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
