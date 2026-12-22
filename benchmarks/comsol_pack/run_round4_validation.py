"""Cross-validate ExtraordinaryFEM against COMSOL v2027 Round 4 converged benchmarks.

Reads benchmarks/comsol_pack/comsol_results/comsol_round4_bundle.json and runs
three zero-fitting, reproducible comparisons:
  1. B2  : Maxwellian rate-integral quadrature on iaa-2023 at Te = 3.0 eV
           (from C1_diag.audit.rate_values).
  2. B3a : 1D slab stationary drift-diffusion + Poisson + sheath (L = 0.08 m,
           20 mTorr Ar, Te = 3 eV, S = 1e20 m^-3 s^-1):
             (a) Exact operator check: EFEM's Scharfetter-Gummel FVM applied to
                 the exact B3a resolved PDE & wall BC.
             (b) Physical closure comparison: EFEM's spacecharge.cpp matched-Bohm
                 sheath (with/without high-field charge-exchange saturation) vs
                 COMSOL's resolved pure drift-diffusion sheath.
  3. GEC : 2D axisymmetric coupled Ar ICP (argon_gec_icp: 20 mTorr, 13.56 MHz,
           P_abs = 1206.24 W, Maxwellian EEDF, Tg = 300 K) across controlled
           physical-model ablations (default EFEM, matched mu_e*N = 4e24,
           e+Ar* quenching + low-field mu_i, and stepped GEC outer chamber).

Writes a compact JSON summary to efem_results/round4_cross_validation_summary.json.
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
import time
from ctypes import wintypes
from pathlib import Path

PACK_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACK_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from extraordinaryfem import Project
from extraordinaryfem.chemistry import CrossSections, EPS0, EV, KB, ME
from extraordinaryfem.config import Boundary, Material, Region

BUNDLE_PATH = PACK_DIR / "comsol_results" / "comsol_round4_bundle.json"
OUT_JSON = PACK_DIR / "efem_results" / "round4_cross_validation_summary.json"
M_AR = 39.948 * 1.66053906660e-27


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
    if sys.platform != "win32":
        return None
    psapi = ctypes.WinDLL("psapi.dll")
    kernel32 = ctypes.WinDLL("kernel32.dll")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ok = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if ok:
        return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
    return None


def _rel_pct(efem_val: float, comsol_val: float) -> float:
    return (efem_val - comsol_val) / comsol_val * 100.0


def _rel_l2_pct(efem_arr: np.ndarray, comsol_arr: np.ndarray, weights: np.ndarray | None = None) -> float:
    diff = efem_arr - comsol_arr
    if weights is None:
        denom = float(np.linalg.norm(comsol_arr))
        return float(np.linalg.norm(diff) / denom * 100.0) if denom > 0 else 0.0
    denom = float(np.sqrt(np.sum(weights * comsol_arr ** 2)))
    return float(np.sqrt(np.sum(weights * diff ** 2)) / denom * 100.0) if denom > 0 else 0.0


def _bern(x: float) -> float:
    if abs(x) < 1e-4:
        return 1.0 - 0.5 * x + x * x / 12.0 - (x ** 4) / 720.0
    if x > 700.0:
        return 0.0
    if x < -700.0:
        return -x
    return x / math.expm1(x)


def _bern_deriv(x: float, b: float) -> float:
    if abs(x) < 1e-3:
        return -0.5 + x * (1.0 / 6.0 - x * x / 180.0)
    if x < -80.0:
        return -1.0
    if x > 700.0:
        return 0.0
    return b * ((1.0 - b) / x - 1.0)


def run_b2_rate_check(bundle: dict) -> dict:
    rv = bundle["diagnostics"]["C1_diag"]["audit"]["rate_values"]
    cs = CrossSections("iaa-2023")
    te = 3.0
    coeff = cs.coefficients(cs.maxwell(te))
    ef_ion = float(np.asarray(coeff["Ar_ion"]).flat[0])
    ef_meta = float(np.asarray(coeff["Ar_meta"]).flat[0])
    # EFEM core/plasma.cpp:80 stepwise rate formula and network.py pooling rate
    ef_step = 6.80e-15 * (te ** 0.67) * math.exp(-4.20 / te)
    ef_pool = 6.2e-16

    co_ion = float(rv["k_ion_m3_s"])
    co_meta = float(rv["k_meta_m3_s"])
    co_step = float(rv["k_step_m3_s"])
    co_pool = float(rv["k_pool_m3_s"])
    return {
        "Te_eV": te,
        "Ar_ion": {"efem": ef_ion, "comsol": co_ion, "rel_diff_pct": _rel_pct(ef_ion, co_ion)},
        "Ar_meta": {"efem": ef_meta, "comsol": co_meta, "rel_diff_pct": _rel_pct(ef_meta, co_meta)},
        "Ar_step": {"efem": ef_step, "comsol": co_step, "rel_diff_pct": _rel_pct(ef_step, co_step)},
        "Ar_pool": {"efem": ef_pool, "comsol": co_pool, "rel_diff_pct": _rel_pct(ef_pool, co_pool)},
    }


def _solve_b3a_sg_resolved(cond: dict, sc: dict, prof: dict) -> dict:
    """Solve COMSOL's exact B3a resolved DD+Poisson PDE with EFEM's SG-FVM."""
    L = float(cond["geometry"]["length_m"])
    half = L / 2.0
    Te = float(cond["operation"]["Te_eV"])
    Ti = float(cond["operation"]["Ti_K"]) * KB / EV
    S = float(cond["operation"]["production_pairs_m3_s"])
    mu_e = float(cond["transport"]["mu_e_m2_V_s"])
    mu_i = float(cond["transport"]["mu_i_m2_V_s"])
    v_th_e = math.sqrt(8.0 * EV * Te / (math.pi * ME))
    v_th_i = math.sqrt(8.0 * EV * Ti / (math.pi * M_AR))

    # Graded 1D half-slab mesh [0, L/2] matching COMSOL's 40 um resolution near wall
    n_cells = 400
    s_u = np.linspace(0.0, 1.0, n_cells + 1)
    x = half * (0.15 * s_u + 0.85 * s_u ** 2)
    n = len(x)
    dx = np.diff(x)
    vol = np.zeros(n)
    vol[0] = 0.5 * dx[0]
    vol[-1] = 0.5 * dx[-1]
    vol[1:-1] = 0.5 * (dx[:-1] + dx[1:])

    x_co = np.array(prof["x_m"])
    ne_co = np.array(prof["ne_m3"])
    ni_co = np.array(prof["ni_m3"])
    phi_co = np.array(prof["potential_V"])

    # Unknowns per node i: [phi_i, ln(ne_i), ln(ni_i)]
    phi = np.interp(x, x_co[:6], phi_co[:6])
    ln_e = np.log(np.maximum(np.interp(x, x_co[:6], ne_co[:6]), 1e11))
    ln_i = np.log(np.maximum(np.interp(x, x_co[:6], ni_co[:6]), 1e11))
    y = np.empty(3 * n)
    y[0::3] = phi
    y[1::3] = ln_e
    y[2::3] = ln_i

    scale_p = 1e15
    scale_c = 1e18

    def assemble(vec: np.ndarray, build_jac: bool = True):
        p = vec[0::3]
        ne = np.exp(np.clip(vec[1::3], -50.0, 80.0))
        ni = np.exp(np.clip(vec[2::3], -50.0, 80.0))
        r = np.zeros(3 * n)
        J = lil_matrix((3 * n, 3 * n)) if build_jac else None

        # Volume terms
        for i in range(n):
            r[3 * i] += vol[i] * (ne[i] - ni[i]) / scale_p
            r[3 * i + 1] += -vol[i] * S / scale_c
            r[3 * i + 2] += -vol[i] * S / scale_c
            if build_jac:
                J[3 * i, 3 * i + 1] += vol[i] * ne[i] / scale_p
                J[3 * i, 3 * i + 2] += -vol[i] * ni[i] / scale_p

        # Wall BC at node 0 (left wall, outward normal -x, E_out = (p[1]-p[0])/dx[0])
        E_out = (p[1] - p[0]) / dx[0]
        E_pos = max(0.0, E_out)
        r[1] += (0.25 * v_th_e * ne[0]) / scale_c
        r[2] += ((0.25 * v_th_i + mu_i * E_pos) * ni[0]) / scale_c
        if build_jac:
            J[1, 1] += (0.25 * v_th_e * ne[0]) / scale_c
            J[2, 2] += ((0.25 * v_th_i + mu_i * E_pos) * ni[0]) / scale_c
            if E_out > 0.0:
                dE_dp = 1.0 / dx[0]
                J[2, 3] += (mu_i * dE_dp * ni[0]) / scale_c
                J[2, 0] += (-mu_i * dE_dp * ni[0]) / scale_c

        # Edge fluxes (EFEM core/spacecharge.hpp sg() Scharfetter-Gummel FVM)
        for e in range(n - 1):
            i, j = e, e + 1
            dV = p[i] - p[j]
            cap = EPS0 / (EV * dx[e])
            fp = cap * dV / scale_p
            r[3 * i] += fp
            r[3 * j] -= fp
            if build_jac:
                c_s = cap / scale_p
                J[3 * i, 3 * i] += c_s
                J[3 * i, 3 * j] -= c_s
                J[3 * j, 3 * i] -= c_s
                J[3 * j, 3 * j] += c_s

            # Electrons (z = -1, theta = Te): x_e = +dV / Te
            xe = dV / Te
            Be_p = _bern(xe)
            Be_m = _bern(-xe)
            De = mu_e * Te / dx[e]
            fe = De * (Be_p * ne[i] - Be_m * ne[j]) / scale_c
            r[3 * i + 1] += fe
            r[3 * j + 1] -= fe
            if build_jac:
                dBe_p = _bern_deriv(xe, Be_p)
                dBe_m = _bern_deriv(-xe, Be_m)
                dfe_ddv = (De / Te) * (dBe_p * ne[i] + dBe_m * ne[j]) / scale_c
                dfe_dli = De * Be_p * ne[i] / scale_c
                dfe_dlj = -De * Be_m * ne[j] / scale_c
                J[3 * i + 1, 3 * i] += dfe_ddv
                J[3 * i + 1, 3 * j] -= dfe_ddv
                J[3 * j + 1, 3 * i] -= dfe_ddv
                J[3 * j + 1, 3 * j] += dfe_ddv
                J[3 * i + 1, 3 * i + 1] += dfe_dli
                J[3 * i + 1, 3 * j + 1] += dfe_dlj
                J[3 * j + 1, 3 * i + 1] -= dfe_dli
                J[3 * j + 1, 3 * j + 1] -= dfe_dlj

            # Ions (z = +1, theta = Ti): x_i = -dV / Ti
            xi = -dV / Ti
            Bi_p = _bern(xi)
            Bi_m = _bern(-xi)
            Di = mu_i * Ti / dx[e]
            fi = Di * (Bi_p * ni[i] - Bi_m * ni[j]) / scale_c
            r[3 * i + 2] += fi
            r[3 * j + 2] -= fi
            if build_jac:
                dBi_p = _bern_deriv(xi, Bi_p)
                dBi_m = _bern_deriv(-xi, Bi_m)
                dfi_ddv = -(Di / Ti) * (dBi_p * ni[i] + dBi_m * ni[j]) / scale_c
                dfi_dli = Di * Bi_p * ni[i] / scale_c
                dfi_dlj = -Di * Bi_m * ni[j] / scale_c
                J[3 * i + 2, 3 * i] += dfi_ddv
                J[3 * i + 2, 3 * j] -= dfi_ddv
                J[3 * j + 2, 3 * i] -= dfi_ddv
                J[3 * j + 2, 3 * j] += dfi_ddv
                J[3 * i + 2, 3 * i + 2] += dfi_dli
                J[3 * i + 2, 3 * j + 2] += dfi_dlj
                J[3 * j + 2, 3 * i + 2] -= dfi_dli
                J[3 * j + 2, 3 * j + 2] -= dfi_dlj

        # Dirichlet wall potential phi[0] = 0
        r[0] = p[0]
        if build_jac:
            J.rows[0] = [0]
            J.data[0] = [1.0]
            J = J.tocsr()
        return r, J

    t0 = time.perf_counter()
    converged = False
    iters = 0
    res_norm = float("inf")
    for it in range(1, 50):
        iters = it
        r, J = assemble(y, True)
        res_norm = float(np.linalg.norm(r, np.inf))
        if res_norm < 1e-8:
            converged = True
            break
        dy = spsolve(J, -r)
        # Damped backtracking on log-density & potential
        max_dl = float(np.max(np.abs(np.concatenate([dy[1::3], dy[2::3]]))))
        alpha = min(1.0, 2.0 / max(max_dl, 1e-12))
        accepted = False
        for _ in range(16):
            y_try = y + alpha * dy
            r_try, _ = assemble(y_try, False)
            if float(np.linalg.norm(r_try, np.inf)) < res_norm:
                y = y_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            y = y + alpha * dy
    wall_s = time.perf_counter() - t0

    p = y[0::3]
    ne = np.exp(y[1::3])
    ni = np.exp(y[2::3])
    E_out = max(0.0, (p[1] - p[0]) / dx[0])
    Ge = 0.25 * v_th_e * ne[0]
    Gi = (0.25 * v_th_i + mu_i * E_out) * ni[0]
    ratio = np.abs(ni - ne) / ni
    idx = int(np.argmax(ratio < 0.1))
    sheath_m = float(np.interp(0.1, [ratio[idx], ratio[idx - 1]], [x[idx], x[idx - 1]]))

    # Mirror onto full 11-pt COMSOL grid
    x_full = np.concatenate([x, L - x[-2::-1]])
    ne_full = np.concatenate([ne, ne[-2::-1]])
    ni_full = np.concatenate([ni, ni[-2::-1]])
    phi_full = np.concatenate([p, p[-2::-1]])
    ne_s = np.interp(x_co, x_full, ne_full)
    ni_s = np.interp(x_co, x_full, ni_full)
    phi_s = np.interp(x_co, x_full, phi_full)

    return {
        "converged": converged,
        "iterations": iters,
        "inf_residual": res_norm,
        "wall_s": round(wall_s, 4),
        "dofs": 3 * n,
        "ne_center_m3": float(ne[-1]),
        "ni_center_m3": float(ni[-1]),
        "phi_center_V": float(p[-1]),
        "Gamma_e_m2_s": float(Ge),
        "Gamma_i_m2_s": float(Gi),
        "sheath_m": sheath_m,
        "diff_pct": {
            "ne_center": _rel_pct(float(ne[-1]), float(sc["ne_center_m3"])),
            "ni_center": _rel_pct(float(ni[-1]), float(sc["ni_center_m3"])),
            "phi_center": _rel_pct(float(p[-1]), float(sc["phi_center_V"])),
            "Gamma_e": _rel_pct(float(Ge), float(sc["Gamma_e_left_m2_s"])),
            "Gamma_i": _rel_pct(float(Gi), float(sc["Gamma_i_left_m2_s"])),
            "sheath_m": _rel_pct(sheath_m, float(sc["sheath_left_m"])),
        },
        "profile_l2_pct": {
            "ne_all": _rel_l2_pct(ne_s, ne_co),
            "ni_all": _rel_l2_pct(ni_s, ni_co),
            "phi_all": _rel_l2_pct(phi_s, phi_co),
        },
    }


def _solve_b3a_efem_matched(cond: dict, sc: dict, prof: dict, *, use_cx_sat: bool) -> dict:
    """Solve B3a using EFEM's exact core/spacecharge.cpp matched-Bohm SG-FVM."""
    L = float(cond["geometry"]["length_m"])
    half = L / 2.0
    Te = float(cond["operation"]["Te_eV"])
    Ti = float(cond["operation"]["Ti_K"]) * KB / EV
    S = float(cond["operation"]["production_pairs_m3_s"])
    mu_e = float(cond["transport"]["mu_e_m2_V_s"])
    mu_i = float(cond["transport"]["mu_i_m2_V_s"])
    N_gas = float(cond["transport"]["neutral_density_m3"])
    u_B = math.sqrt(EV * Te / M_AR)
    D_a = (mu_i * float(cond["transport"]["D_e_m2_s"]) + mu_e * float(cond["transport"]["D_i_m2_s"])) / (mu_e + mu_i)
    mfp = 1.0 / (5e-19 * N_gas)

    n_cells = 200
    x = np.linspace(0.0, half, n_cells + 1)
    n = len(x)
    dx = half / n_cells
    vol = np.full(n, dx)
    vol[0] = 0.5 * dx
    vol[-1] = 0.5 * dx

    n_s = (S * half) / u_B
    n0 = n_s + S / (2.0 * D_a) * (half ** 2 - (half - x) ** 2)
    phi0 = Te * np.log(n0 / n_s)
    y = np.empty(3 * n)
    y[0::3] = phi0
    y[1::3] = np.log(n0)
    y[2::3] = np.log(n0)

    scale_p = 1e15
    scale_c = 1e18

    def assemble(vec: np.ndarray, build_jac: bool = True):
        p = vec[0::3]
        ne = np.exp(np.clip(vec[1::3], -50.0, 80.0))
        ni = np.exp(np.clip(vec[2::3], -50.0, 80.0))
        r = np.zeros(3 * n)
        J = lil_matrix((3 * n, 3 * n)) if build_jac else None

        for i in range(n):
            r[3 * i] += vol[i] * (ne[i] - ni[i]) / scale_p
            r[3 * i + 1] += -vol[i] * S / scale_c
            r[3 * i + 2] += -vol[i] * S / scale_c
            if build_jac:
                J[3 * i, 3 * i + 1] += vol[i] * ne[i] / scale_p
                J[3 * i, 3 * i + 2] += -vol[i] * ni[i] / scale_p

        # Matched Bohm wall at x = 0 (core/spacecharge.cpp:305-309)
        r[1] += u_B * ni[0] / scale_c
        r[2] += u_B * ni[0] / scale_c
        if build_jac:
            J[1, 2] += u_B * ni[0] / scale_c
            J[2, 2] += u_B * ni[0] / scale_c

        for e in range(n - 1):
            i, j = e, e + 1
            dV = p[i] - p[j]
            cap = EPS0 / (EV * dx)
            fp = cap * dV / scale_p
            r[3 * i] += fp
            r[3 * j] -= fp
            if build_jac:
                c_s = cap / scale_p
                J[3 * i, 3 * i] += c_s
                J[3 * i, 3 * j] -= c_s
                J[3 * j, 3 * i] -= c_s
                J[3 * j, 3 * j] += c_s

            xe = dV / Te
            Be_p = _bern(xe)
            Be_m = _bern(-xe)
            De = mu_e * Te / dx
            fe = De * (Be_p * ne[i] - Be_m * ne[j]) / scale_c
            r[3 * i + 1] += fe
            r[3 * j + 1] -= fe
            if build_jac:
                dBe_p = _bern_deriv(xe, Be_p)
                dBe_m = _bern_deriv(-xe, Be_m)
                dfe_ddv = (De / Te) * (dBe_p * ne[i] + dBe_m * ne[j]) / scale_c
                dfe_dli = De * Be_p * ne[i] / scale_c
                dfe_dlj = -De * Be_m * ne[j] / scale_c
                J[3 * i + 1, 3 * i] += dfe_ddv
                J[3 * i + 1, 3 * j] -= dfe_ddv
                J[3 * j + 1, 3 * i] -= dfe_ddv
                J[3 * j + 1, 3 * j] += dfe_ddv
                J[3 * i + 1, 3 * i + 1] += dfe_dli
                J[3 * i + 1, 3 * j + 1] += dfe_dlj
                J[3 * j + 1, 3 * i + 1] -= dfe_dli
                J[3 * j + 1, 3 * j + 1] -= dfe_dlj

            if use_cx_sat:
                a = mu_i * mu_i * M_AR / (EV * mfp * dx)
                h = math.hypot(0.5, a * dV)
                mi = mu_i / math.sqrt(0.5 + h)
                dlogmu = -0.5 * a * a * dV / (h * (0.5 + h))
            else:
                mi = mu_i
                dlogmu = 0.0
            xi = -dV / Ti
            Bi_p = _bern(xi)
            Bi_m = _bern(-xi)
            Di = mi * Ti / dx
            fi_raw = Di * (Bi_p * ni[i] - Bi_m * ni[j])
            fi = fi_raw / scale_c
            r[3 * i + 2] += fi
            r[3 * j + 2] -= fi
            if build_jac:
                dBi_p = _bern_deriv(xi, Bi_p)
                dBi_m = _bern_deriv(-xi, Bi_m)
                dfi_ddv = (-(Di / Ti) * (dBi_p * ni[i] + dBi_m * ni[j]) + dlogmu * fi_raw) / scale_c
                dfi_dli = Di * Bi_p * ni[i] / scale_c
                dfi_dlj = -Di * Bi_m * ni[j] / scale_c
                J[3 * i + 2, 3 * i] += dfi_ddv
                J[3 * i + 2, 3 * j] -= dfi_ddv
                J[3 * j + 2, 3 * i] -= dfi_ddv
                J[3 * j + 2, 3 * j] += dfi_ddv
                J[3 * i + 2, 3 * i + 2] += dfi_dli
                J[3 * i + 2, 3 * j + 2] += dfi_dlj
                J[3 * j + 2, 3 * i + 2] -= dfi_dli
                J[3 * j + 2, 3 * j + 2] -= dfi_dlj

        r[0] = p[0]
        if build_jac:
            J.rows[0] = [0]
            J.data[0] = [1.0]
            J = J.tocsr()
        return r, J

    for _ in range(40):
        r, J = assemble(y, True)
        if float(np.linalg.norm(r, np.inf)) < 1e-11:
            break
        dy = spsolve(J, -r)
        y = y + dy

    p = y[0::3]
    ne = np.exp(y[1::3])
    ni = np.exp(y[2::3])
    phi_sh = Te * 0.5 * math.log(M_AR / (2.0 * math.pi * ME))
    phi_tot = p + phi_sh
    x_co = np.array(prof["x_m"])
    ne_co = np.array(prof["ne_m3"])
    phi_co = np.array(prof["potential_V"])
    x_full = np.concatenate([x, L - x[-2::-1]])
    ne_s = np.interp(x_co, x_full, np.concatenate([ne, ne[-2::-1]]))
    phi_s = np.interp(x_co, x_full, np.concatenate([phi_tot, phi_tot[-2::-1]]))

    return {
        "ne_center_m3": float(ne[-1]),
        "ne_wall_edge_m3": float(ne[0]),
        "phi_center_V": float(phi_tot[-1]),
        "phi_bulk_V": float(p[-1]),
        "phi_sheath_V": float(phi_sh),
        "Gamma_wall_m2_s": float(ni[0] * u_B),
        "bulk_drop_40_to_8mm_m3": float(ne_s[5] - ne_s[1]),
        "diff_vs_comsol_pct": {
            "ne_center": _rel_pct(float(ne[-1]), float(sc["ne_center_m3"])),
            "phi_center": _rel_pct(float(phi_tot[-1]), float(sc["phi_center_V"])),
            "Gamma_wall": _rel_pct(float(ni[0] * u_B), float(sc["Gamma_i_left_m2_s"])),
            "bulk_drop_40_to_8mm": _rel_pct(float(ne_s[5] - ne_s[1]), float(ne_co[5] - ne_co[1])),
            "ne_interior_l2": _rel_l2_pct(ne_s[1:-1], ne_co[1:-1]),
            "phi_interior_l2": _rel_l2_pct(phi_s[1:-1], phi_co[1:-1]),
        },
    }


def run_b3a_validation(bundle: dict) -> dict:
    b3 = bundle["cases"]["B3a"]
    cond = b3["conditions"]
    sc = b3["scalars"]
    prof = b3["profiles"]["axial"]
    L = float(cond["geometry"]["length_m"])
    Te = float(cond["operation"]["Te_eV"])
    S = float(cond["operation"]["production_pairs_m3_s"])
    mu_e = float(cond["transport"]["mu_e_m2_V_s"])
    mu_i = float(cond["transport"]["mu_i_m2_V_s"])
    D_e = float(cond["transport"]["D_e_m2_s"])
    D_i = float(cond["transport"]["D_i_m2_s"])
    D_a = (mu_i * D_e + mu_e * D_i) / (mu_e + mu_i)
    u_B = math.sqrt(EV * Te / M_AR)
    x_co = np.array(prof["x_m"])
    ne_co = np.array(prof["ne_m3"])
    ni_co = np.array(prof["ni_m3"])
    co_curv = ne_co[5] - ne_co[1:5]
    an_curv = S / (2.0 * D_a) * (x_co[1:5] - L / 2.0) ** 2
    max_bulk_curv_err_pct = float(np.max(np.abs(co_curv - an_curv) / an_curv) * 100.0)
    v_i_wall_comsol = float(sc["Gamma_i_left_m2_s"]) / float(ni_co[0])

    return {
        "comsol_ref": {
            "cold_wall_s": b3["cold_wall_s"],
            "dofs": b3["dofs"],
            "ne_center_m3": sc["ne_center_m3"],
            "phi_center_V": sc["phi_center_V"],
            "sheath_m": sc["sheath_left_m"],
            "Gamma_wall_m2_s": sc["Gamma_i_left_m2_s"],
            "implied_wall_vi_m_s": v_i_wall_comsol,
            "implied_wall_vi_over_uB": v_i_wall_comsol / u_B,
            "max_bulk_ambipolar_curvature_err_pct": max_bulk_curv_err_pct,
        },
        "sg_fvm_same_pde_resolved": _solve_b3a_sg_resolved(cond, sc, prof),
        "efem_matched_bohm_const_mui": _solve_b3a_efem_matched(cond, sc, prof, use_cx_sat=False),
        "efem_matched_bohm_cx_sat": _solve_b3a_efem_matched(cond, sc, prof, use_cx_sat=True),
    }


def _eval_gec_result(res, dt: float, gec: dict) -> dict:
    sc = gec["scalars"]
    r_co = np.array(gec["profiles"]["radial"]["r_m"])
    z_co = np.array(gec["profiles"]["axial"]["z_m"])
    ne_rad_co = np.array(gec["profiles"]["radial"]["ne_m3"])
    Te_rad_co = np.array(gec["profiles"]["radial"]["Te_eV"])
    phi_rad_co = np.array(gec["profiles"]["radial"]["potential_V"])
    ne_ax_co = np.array(gec["profiles"]["axial"]["ne_m3"])
    Te_ax_co = np.array(gec["profiles"]["axial"]["Te_eV"])
    phi_ax_co = np.array(gec["profiles"]["axial"]["potential_V"])

    sr = res.sample(np.column_stack([r_co, np.full_like(r_co, 0.02)]), fields=["ne", "Te", "potential", "Ar_meta"], material=0)
    sz = res.sample(np.column_stack([np.zeros_like(z_co), z_co]), fields=["ne", "Te", "potential", "Ar_meta"], material=0)
    ne_r, Te_r, phi_r = np.asarray(sr["ne"]), np.asarray(sr["Te"]), np.asarray(sr["potential"])
    ne_z, Te_z, phi_z = np.asarray(sz["ne"]), np.asarray(sz["Te"]), np.asarray(sz["potential"])
    ne_max = float(np.max(res.nodes["ne"]))
    w_r = np.maximum(r_co, 1e-6)
    ledger = res.power_ledger
    trust = res.trust

    nh = trust.get("numerical_health", {})

    return {
        "cold_wall_s": round(dt, 4),
        "nodes": int(len(res.nodes["ne"])),
        "iterations": int(res.stats.get("iterations", 0)),
        "residual": float(res.stats.get("residual", 0.0)),
        "converged": bool(nh.get("converged")),
        "conservation_ok": bool(nh.get("conservation_ok")),
        "electron_power_rel_err": float(ledger["electrons"]["relative_error"]),
        "total_power_rel_err": float(ledger["modeled_total"]["relative_error"]),
        "scalars": {
            "ne_max_m3": ne_max,
            "ne_center_m3": float(ne_r[0]),
            "Te_center_eV": float(Te_r[0]),
            "phi_center_V": float(phi_r[0]),
            "Ar_meta_center_m3": float(sr["Ar_meta"][0]),
            "axial_hL_edge_to_center": float(ne_z[0] / ne_z[5]),
        },
        "diff_vs_comsol_pct": {
            "ne_max": _rel_pct(ne_max, float(sc["ne_max_m3"])),
            "ne_center": _rel_pct(float(ne_r[0]), float(sc["ne_center_m3"])),
            "Te_center": _rel_pct(float(Te_r[0]), float(sc["Te_center_eV"])),
            "phi_center": _rel_pct(float(phi_r[0]), float(sc["phi_center_V"])),
        },
        "profile_l2_pct": {
            "radial_ne_2pir": _rel_l2_pct(ne_r, ne_rad_co, w_r),
            "radial_Te_2pir": _rel_l2_pct(Te_r, Te_rad_co, w_r),
            "radial_phi_int_2pir": _rel_l2_pct(phi_r[:-1], phi_rad_co[:-1], w_r[:-1]),
            "axial_ne_all": _rel_l2_pct(ne_z, ne_ax_co),
            "axial_Te_all": _rel_l2_pct(Te_z, Te_ax_co),
            "axial_phi_int": _rel_l2_pct(phi_z[1:-1], phi_ax_co[1:-1]),
        },
    }


def run_gec_icp_validation(bundle: dict) -> dict:
    gec = bundle["cases"]["argon_gec_icp"]
    sc = gec["scalars"]
    N_gas = float(sc["pressure_Pa"]) / (KB * 300.0)
    nu_comsol = EV / (ME * (4e24 / N_gas))

    def build_cyl(**extra):
        p = Project.from_template("icp_300mm")
        mats = [m.model_dump() for m in p.model.materials]
        mats[1].update(name="Quartz", epsilon_r=3.8, loss_tangent=0.0, conductivity=0.0)
        mats[3].update(name="Coil", conductivity=0.0, source=1.0)
        kw = dict(
            radius=0.14,
            gap=0.04,
            stage_height=0.0,
            wafer_radius=0.05,
            guard=0.005,
            outlet_width=0.02,
            inlet_height=0.005,
            window=0.01,
            shield_height=0.03,
            rings=[0.0065, 0.0185, 0.0305, 0.0425, 0.0545],
            coil_width=0.003,
            coil_height=0.003,
            coil_standoff=0.0002,
            materials=mats,
            size=0.003,
            wall_conductivity=0.0,
            bias_mode="off",
            gas={"Ar": 1.0},
            pressure=float(sc["pressure_Pa"]),
            gas_temperature=300.0,
            wall_temperature=300.0,
            gas_heat=False,
            flow_sccm=0.0,
            secondary_emission=0.0,
            mode="icp",
            microwave_frequency=13.56e6,
            microwave_power=float(sc["absorbed_W"]),
            icp_power_plane="absorbed",
            eedf="maxwellian",
            electron_transport="eedf",
            ne_initial=1.0e17,
            te_initial=3.0,
            relaxation=0.18,
            max_iterations=360,
        )
        kw.update(extra)
        p.set_parameters(**kw)
        return p

    out: dict[str, dict] = {
        "comsol_ref": {
            "cold_wall_s": gec["cold_wall_s"],
            "server_peak_rss_mb": gec["server_peak_rss_mb"],
            "dofs": gec["dofs"],
            "scalars": sc,
        }
    }

    # A1: Default EFEM cylindrical (R=0.14, gap=0.04, iaa-2023, eedf)
    p = build_cyl()
    t0 = time.perf_counter()
    res = p.solve()
    out["A1_cyl_default_efem"] = _eval_gec_result(res, time.perf_counter() - t0, gec)

    # A2: Matched COMSOL reduced electron mobility mu_e*N = 4e24
    p = build_cyl(electron_transport="einstein", collision_frequency=nu_comsol)
    t0 = time.perf_counter()
    res = p.solve()
    out["A2_cyl_matched_mueN"] = _eval_gec_result(res, time.perf_counter() - t0, gec)

    # A3: Literature e+Ar*->e+Ar quenching (2e-13 m^3/s) + low-field Ar+ mobility
    mech = p.model.mechanism.model_dump()
    mech["reactions"].append(
        {
            "name": "Ar_meta_quench_e",
            "prefactor": 2.0e-13,
            "reactants": {"e": 1, "Ar_meta": 1},
            "products": {"e": 1, "Ar": 1},
            "source": "Lymberopoulos & Economou 1993 / COMSOL GEC Ar ICP",
        }
    )
    p = build_cyl(mechanism=mech, ion_cx_cross_section=1e-23)
    t0 = time.perf_counter()
    res = p.solve()
    out["A3_cyl_quench_lowfield_mui"] = _eval_gec_result(res, time.perf_counter() - t0, gec)

    # B1: Stepped GEC Reference Cell outer chamber (z in [-0.025, 0.08]) with e+Ar* quenching
    plasma_pts = [
        (0.0, 0.0), (0.05, 0.0), (0.05, -0.025), (0.14, -0.025),
        (0.14, 0.08), (0.062, 0.08), (0.062, 0.04), (0.0, 0.04),
    ]
    quartz_pts = [(0.0, 0.04), (0.062, 0.04), (0.062, 0.05), (0.0, 0.05)]
    coil_r = [0.0065, 0.0185, 0.0305, 0.0425, 0.0545]
    cw = 0.003
    regions = [
        Region(name="plasma", material=0, points=plasma_pts),
        Region(name="quartz", material=1, points=quartz_pts),
        Region(name="air_top", material=2, points=[(0.0, 0.053), (0.062, 0.053), (0.062, 0.08), (0.0, 0.08)]),
    ]
    x_prev = 0.0
    for idx, rc in enumerate(coil_r):
        xl, xr = rc - cw / 2.0, rc + cw / 2.0
        if xl > x_prev + 1e-9:
            regions.append(Region(name=f"air_gap_{idx}", material=2, points=[(x_prev, 0.05), (xl, 0.05), (xl, 0.053), (x_prev, 0.053)]))
        regions.append(Region(name=f"coil_{idx}", material=3, points=[(xl, 0.05), (xr, 0.05), (xr, 0.053), (xl, 0.053)]))
        x_prev = xr
    regions.append(Region(name="air_gap_end", material=2, points=[(x_prev, 0.05), (0.062, 0.05), (0.062, 0.053), (x_prev, 0.053)]))
    boundaries = [Boundary(kind="wafer", start=(0.0, 0.0), end=(0.05, 0.0))]
    materials = [
        Material(name="Argon plasma", epsilon_r=1.0, loss_tangent=0.0, conductivity=0.0),
        Material(name="Quartz", epsilon_r=3.8, loss_tangent=0.0, conductivity=0.0),
        Material(name="Air", epsilon_r=1.0, loss_tangent=0.0, conductivity=0.0),
        Material(name="Coil", epsilon_r=1.0, loss_tangent=0.0, conductivity=0.0, source=1.0),
    ]
    p_step = Project(
        {
            "name": "GEC_ICP_STEPPED",
            "geometry": {
                "template": "custom",
                "radius": 0.14,
                "wafer_radius": 0.05,
                "gap": 0.04,
                "window": 0.01,
                "regions": [r.model_dump() for r in regions],
                "boundaries": [bd.model_dump() for bd in boundaries],
            },
            "mesh": {"size": 0.003, "wall_factor": 0.6},
            "materials": [m.model_dump() for m in materials],
            "mechanism": mech,
            "parameters": {
                "mode": "icp",
                "microwave_frequency": 13.56e6,
                "microwave_power": float(sc["absorbed_W"]),
                "pressure": float(sc["pressure_Pa"]),
                "gas": {"Ar": 1.0},
                "gas_temperature": 300.0,
                "wall_temperature": 300.0,
                "gas_heat": False,
                "flow_sccm": 0.0,
                "secondary_emission": 0.0,
                "wall_conductivity": 0.0,
                "bias_mode": "off",
                "eedf": "maxwellian",
                "electron_transport": "eedf",
                "ne_initial": 1.0e17,
                "te_initial": 3.0,
                "relaxation": 0.18,
                "max_iterations": 360,
            },
        }
    )
    t0 = time.perf_counter()
    res = p_step.solve()
    out["B1_stepped_gec_quench"] = _eval_gec_result(res, time.perf_counter() - t0, gec)

    return out


def main() -> None:
    bundle = json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))
    summary = {
        "schema_version": 1,
        "comsol_version": bundle["meta"]["comsol_version"],
        "efem_peak_rss_mb": None,
        "B2_maxwellian_rates": run_b2_rate_check(bundle),
        "B3a_1d_sheath_slab": run_b3a_validation(bundle),
        "argon_gec_icp": run_gec_icp_validation(bundle),
    }
    summary["efem_peak_rss_mb"] = peak_rss_mb()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    b2 = summary["B2_maxwellian_rates"]
    b3 = summary["B3a_1d_sheath_slab"]
    gec = summary["argon_gec_icp"]
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes), EFEM Peak RSS = {summary['efem_peak_rss_mb']} MB")
    print(
        f"[B2] Ar_ion={b2['Ar_ion']['rel_diff_pct']:+.4f}%, "
        f"Ar_meta={b2['Ar_meta']['rel_diff_pct']:+.4f}%, "
        f"Ar_step={b2['Ar_step']['rel_diff_pct']:+.4f}%"
    )
    sg = b3["sg_fvm_same_pde_resolved"]
    print(
        f"[B3a same-PDE SG-FVM] conv={sg['converged']} ({sg['iterations']} iters, {sg['wall_s']}s): "
        f"ne_c={sg['diff_pct']['ne_center']:+.4f}%, phi_c={sg['diff_pct']['phi_center']:+.4f}%, "
        f"sheath={sg['diff_pct']['sheath_m']:+.3f}%, L2(ne)={sg['profile_l2_pct']['ne_all']:.4f}%, "
        f"L2(phi)={sg['profile_l2_pct']['phi_all']:.4f}%"
    )
    mb = b3["efem_matched_bohm_const_mui"]
    print(
        f"[B3a EFEM Matched-Bohm] ne_c={mb['diff_vs_comsol_pct']['ne_center']:+.2f}%, "
        f"phi_c={mb['diff_vs_comsol_pct']['phi_center']:+.2f}%, "
        f"Gamma={mb['diff_vs_comsol_pct']['Gamma_wall']:+.6f}%, "
        f"bulk_curv={mb['diff_vs_comsol_pct']['bulk_drop_40_to_8mm']:+.3f}% "
        f"(COMSOL v_i(wall)={b3['comsol_ref']['implied_wall_vi_over_uB']:.2f}*u_B)"
    )
    for k in ("A1_cyl_default_efem", "A2_cyl_matched_mueN", "A3_cyl_quench_lowfield_mui", "B1_stepped_gec_quench"):
        v = gec[k]
        d = v["diff_vs_comsol_pct"]
        print(
            f"[GEC {k}] dt={v['cold_wall_s']}s (vs COMSOL 53.94s), "
            f"ne_max={d['ne_max']:+.1f}%, ne_c={d['ne_center']:+.1f}%, "
            f"Te_c={d['Te_center']:+.1f}%, phi_c={d['phi_center']:+.1f}%, "
            f"Ar_meta={v['scalars']['Ar_meta_center_m3']:.2e}, h_L={v['scalars']['axial_hL_edge_to_center']:.3f}"
        )


if __name__ == "__main__":
    main()
