"""Phase S1 non-fitting physical root-cause ablation across Pure Ar, Yasaka SWP, and Pure N2 ICP.

Runs controlled, non-destructive ablations using existing solver controls and
Mechanism.reactions extensions (no parameter fitting, no C++ edits).
Outputs a compact JSON summary (< 40 KB) and cleans up any temporary workdir.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import time
from pathlib import Path

import numpy as np

from extraordinaryfem import Project
from extraordinaryfem.chemistry import EV
from extraordinaryfem.network import Reaction

HERE = Path(__file__).resolve().parent
M_AR = 39.948 * 1.66053906660e-27
YASAKA_REFLECTED = {290: 100, 350: 110, 400: 120, 450: 150}
YASAKA_OUTER = 180.0


def _clean_float(val) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _arm_quenching_reactions() -> list[dict]:
    """Literature Ar metastable quenching channels absent from default Mechanism:
    1) Electron-impact 4s metastable -> resonant mixing + radiative decay
       (Ashida et al., JVSTA 13, 2498 (1995); Lieberman & Lichtenberg: ~2e-13 m3/s).
    2) Two-body neutral Ar quenching (Ar_m + Ar -> 2 Ar: ~3e-21 m3/s).
    """
    return [
        Reaction(
            name="Ar_meta_e_mix",
            reactants={"Ar_meta": 1, "e": 1},
            products={"Ar": 1, "e": 1},
            prefactor=2.0e-13,
            temperature="electron",
            radiation_ev=11.55,
            source="Ashida et al. (1995) JVSTA 13, 2498; e + Ar(4s_m) -> e + Ar(4s_r) -> Ar + hv",
        ).model_dump(),
        Reaction(
            name="Ar_meta_Ar_quench",
            reactants={"Ar_meta": 1, "Ar": 1},
            products={"Ar": 2},
            prefactor=3.0e-21,
            temperature="gas",
            source="Standard two-body Ar(4s_m) + Ar -> 2 Ar quenching rate",
        ).model_dump(),
    ]


def _load_kang_pure_ar() -> list[dict]:
    rows = []
    with (HERE / "reference" / "kang_2011.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if float(row["N2_percent"]) == 0.0:
                rows.append(
                    {
                        "pressure_mTorr": float(row["pressure_mTorr"]),
                        "Te_obs_eV": float(row["Te_eV"]),
                        "ne_obs_m3": float(row["ne_m3"]),
                    }
                )
    return rows


def run_s1a_pure_ar() -> dict:
    """S1-A: Decompose Pure Ar pressure scaling (Kang 2011 N2=0%, 20/50/200 mTorr)."""
    ref = _load_kang_pure_ar()
    variants = [
        ("baseline", {}, False, 1.0),
        ("eedf_transport", {"electron_transport": "eedf"}, False, 1.0),
        (
            "coulomb_ee_ei",
            {
                "coulomb": "ee_ei",
                "electron_transport": "eedf",
            },
            False,
            1.0,
        ),
        (
            "maxwellian_eedf",
            {
                "eedf": "maxwellian",
                "electron_transport": "eedf",
            },
            False,
            1.0,
        ),
        (
            "coulomb_ee_ei_arm_quench_heat",
            {
                "coulomb": "ee_ei",
                "electron_transport": "eedf",
                "gas_heat": True,
            },
            True,
            1.0,
        ),
        (
            "coulomb_ee_ei_arm_quench_heat_eta070",
            {
                "coulomb": "ee_ei",
                "electron_transport": "eedf",
                "gas_heat": True,
                "icp_power_plane": "absorbed",
            },
            True,
            0.70,
        ),
    ]
    out = {}
    for name, overrides, add_quench, power_scale in variants:
        cases = []
        for item in ref:
            p = Project.from_template("kang_2011")
            params = {
                "pressure": f"{item['pressure_mTorr']} mTorr",
                "gas.N2": 0.0,
                "microwave_power": 160.0 * power_scale,
                **overrides,
            }
            if add_quench:
                mech = p.model.mechanism.model_dump()
                mech["reactions"] = list(mech.get("reactions", [])) + _arm_quenching_reactions()
                params["mechanism"] = mech
            p.set_parameters(**params)
            t0 = time.perf_counter()
            try:
                r = p.solve()
                dt = time.perf_counter() - t0
                conv = bool(r.convergence["converged"])
                pt = r.sample([[0.0, 0.025]], ["ne", "Te", "Ar_meta", "Tg"], material=0)
                te = float(pt["Te"][0])
                ne = float(pt["ne"][0])
                arm = float(pt["Ar_meta"][0])
                tg = float(pt["Tg"][0])
                cases.append(
                    {
                        "pressure_mTorr": item["pressure_mTorr"],
                        "converged": conv,
                        "seconds": round(dt, 3),
                        "Te_obs_eV": item["Te_obs_eV"],
                        "Te_pred_eV": round(te, 4),
                        "Te_rel_err": round(te / item["Te_obs_eV"] - 1.0, 4),
                        "ne_obs_m3": item["ne_obs_m3"],
                        "ne_pred_m3": float(f"{ne:.4e}"),
                        "ne_rel_err": round(ne / item["ne_obs_m3"] - 1.0, 4),
                        "Ar_meta_probe_m3": float(f"{arm:.4e}"),
                        "Tg_probe_K": round(tg, 2),
                        "absorbed_W": round(float(r.stats.get("absorbed", 0.0)), 3),
                        "warnings": list(r.warnings),
                    }
                )
            except Exception as exc:
                cases.append(
                    {
                        "pressure_mTorr": item["pressure_mTorr"],
                        "converged": False,
                        "error": str(exc),
                    }
                )
        te_vals = [c["Te_pred_eV"] for c in cases if c.get("converged")]
        te_errs = [abs(c["Te_rel_err"]) for c in cases if c.get("converged")]
        ne_errs = [abs(c["ne_rel_err"]) for c in cases if c.get("converged")]
        out[name] = {
            "te_monotonic_decreasing": len(te_vals) == 3 and te_vals[0] > te_vals[1] > te_vals[2],
            "median_abs_Te_err": round(statistics.median(te_errs), 4) if te_errs else None,
            "median_abs_ne_err": round(statistics.median(ne_errs), 4) if ne_errs else None,
            "cases": cases,
        }
        print(
            f"[S1-A] {name}: mono_Te={out[name]['te_monotonic_decreasing']} "
            f"med|dTe|={out[name]['median_abs_Te_err']} med|dne|={out[name]['median_abs_ne_err']}",
            flush=True,
        )
    return out


def _yasaka_probe(r):
    gap = r.model.geometry.gap
    row = r.line((0.0, gap - 0.055), (0.15, gap - 0.055), ["Ar_plus", "Te"], 31, material=0)
    return 0.61 * EV * row["Ar_plus"] * np.sqrt(EV * row["Te"] / M_AR)


def _yasaka_metrics(j):
    return {
        "mean_A_m2": round(float(j.mean()), 3),
        "cv_pct": round(float(j.std() / j.mean() * 100.0), 3),
        "gradient": round(float((j[-1] - j[0]) / (j[-1] + j[0])), 4),
    }


def run_s1b_yasaka_swp() -> dict:
    """S1-B: Decompose Yasaka 2013 2.45 GHz Ar SWP radial CV and cavity wall losses."""
    data = np.genfromtxt(HERE / "yasaka_fig4.csv", delimiter=",", names=True)
    variants = [
        ("baseline_incident_automatch", False, {}, [290, 350, 400, 450]),
        ("net_power_automatch", True, {}, [290, 350, 400, 450]),
        (
            "matching_off_absorbed_net",
            True,
            {"matching": "off", "microwave_reference": "absorbed", "wall_conductivity": 0.0},
            [290, 350, 400, 450],
        ),
        (
            "matching_off_net_realwall",
            True,
            {"matching": "off", "microwave_reference": "net"},
            [290, 350, 400, 450],
        ),
        (
            "ar_closure_ee_matching_off_absorbed",
            True,
            {
                "matching": "off",
                "microwave_reference": "absorbed",
                "wall_conductivity": 0.0,
                "coulomb": "ee_ei",
                "electron_transport": "eedf",
            },
            [290, 350, 450],
        ),
        (
            "wave_refined_p3_350W",
            True,
            {
                "matching": "off",
                "microwave_reference": "absorbed",
                "wall_conductivity": 0.0,
                "wave_refinements": 1,
                "wave_pressure": 3.0,
                "max_iterations": 480,
            },
            [350],
        ),
    ]
    out = {}
    for name, use_net, overrides, powers in variants:
        cases = []
        for p_inc in powers:
            refl = YASAKA_REFLECTED[p_inc]
            inner = (p_inc - refl) if use_net else float(p_inc)
            total = inner + YASAKA_OUTER
            p = Project.from_template("yasaka_2013")
            p.set_parameters(
                microwave_power=total,
                inner_power_fraction=inner / total,
                **overrides,
            )
            t0 = time.perf_counter()
            try:
                r = p.solve()
                dt = time.perf_counter() - t0
                jis = _yasaka_probe(r)
                meas = data[f"Jis_{p_inc}"]
                rms = lambda x: float(np.sqrt(np.mean(x * x)))
                rel_l2 = rms(jis - meas) / rms(meas)
                norm_rms = rms(jis / jis.mean() - meas / meas.mean())
                pb = r.power_balance
                cases.append(
                    {
                        "incident_inner_W": p_inc,
                        "model_input_W": round(total, 2),
                        "inner_fraction": round(inner / total, 4),
                        "converged": bool(r.convergence["converged"]),
                        "iterations": int(r.convergence["iterations"]),
                        "seconds": round(dt, 3),
                        "measured": _yasaka_metrics(meas),
                        "predicted": _yasaka_metrics(jis),
                        "relative_L2": round(rel_l2, 4),
                        "normalized_profile_rms": round(norm_rms, 4),
                        "power_W": {
                            "incident": _clean_float(pb.get("incident")),
                            "reflected": _clean_float(pb.get("reflected")),
                            "conductor_loss": _clean_float(pb.get("conductor_loss")),
                            "dielectric_loss": _clean_float(pb.get("dielectric_loss")),
                            "absorbed": _clean_float(pb.get("absorbed")),
                            "feed_forward": _clean_float(r.stats.get("feed_forward")),
                        },
                        "warnings": list(r.warnings),
                    }
                )
            except Exception as exc:
                cases.append(
                    {"incident_inner_W": p_inc, "converged": False, "error": str(exc)}
                )
        grads = [c["predicted"]["gradient"] for c in cases if c.get("converged")]
        # Measured gradient goes +0.029 (290W) -> +0.003 (350W) -> -0.010 (400W) -> -0.027 (450W)
        # i.e. increasing inner power makes profile MORE center-peaked (decreasing gradient).
        trend_sign_ok = len(grads) >= 2 and grads[-1] < grads[0]
        out[name] = {
            "gradient_trend_matches_exp_sign": trend_sign_ok,
            "cases": cases,
        }
        c350 = next((c for c in cases if c.get("incident_inner_W") == 350 and c.get("converged")), None)
        if c350:
            print(
                f"[S1-B] {name}: 350W mean={c350['predicted']['mean_A_m2']} "
                f"CV={c350['predicted']['cv_pct']}% grad={c350['predicted']['gradient']} "
                f"cond_loss={c350['power_W']['conductor_loss']} trend_ok={trend_sign_ok}",
                flush=True,
            )
        else:
            print(f"[S1-B] {name}: completed ({len(cases)} cases)", flush=True)
    return out


def _load_shin_n2() -> list[dict]:
    rows = []
    with (HERE / "reference" / "shin_2022.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            rows.append(
                {
                    "pressure_mTorr": float(row["pressure_mTorr"]),
                    "power_W": float(row["power_W"]),
                    "Te_obs_eV": float(row["Te_eV"]),
                    "ne_obs_m3": float(row["ne_m3"]),
                }
            )
    return rows


def run_s1c_shin_n2() -> dict:
    """S1-C: Decompose Pure N2 ICP (Shin 2022, 10/20/30 mTorr) Te collapse and RF coupling."""
    ref = _load_shin_n2()
    # Run 600 W pressure sweep for fast ablation, plus full 9-point holdout check for vib_transport_eta050.
    variants = [
        ("baseline_600W", {}, 1.0, [r for r in ref if r["power_W"] == 600.0]),
        (
            "vib_transport_600W",
            {
                "vibration_model": "transport",
                "electron_transport": "eedf",
                "max_iterations": 480,
            },
            1.0,
            [r for r in ref if r["power_W"] == 600.0],
        ),
        (
            "vib_transport_eta040_all9",
            {
                "vibration_model": "transport",
                "electron_transport": "eedf",
                "icp_power_plane": "absorbed",
                "max_iterations": 480,
            },
            0.40,
            ref,
        ),
    ]
    out = {}
    for name, overrides, power_scale, subset in variants:
        cases = []
        for item in subset:
            p = Project.from_template("shin_2022")
            p.set_parameters(
                pressure=f"{item['pressure_mTorr']} mTorr",
                microwave_power=item["power_W"] * power_scale,
                **overrides,
            )
            t0 = time.perf_counter()
            try:
                r = p.solve()
                dt = time.perf_counter() - t0
                conv = bool(r.convergence["converged"])
                pt = r.sample([[0.20, 0.020]], ["ne", "Te", "Tg"], material=0)
                te = float(pt["Te"][0])
                ne = float(pt["ne"][0])
                tg = float(pt["Tg"][0])
                cases.append(
                    {
                        "pressure_mTorr": item["pressure_mTorr"],
                        "generator_W": item["power_W"],
                        "model_W": round(item["power_W"] * power_scale, 2),
                        "converged": conv,
                        "seconds": round(dt, 3),
                        "Te_obs_eV": item["Te_obs_eV"],
                        "Te_pred_eV": round(te, 4),
                        "Te_rel_err": round(te / item["Te_obs_eV"] - 1.0, 4),
                        "ne_obs_m3": item["ne_obs_m3"],
                        "ne_pred_m3": float(f"{ne:.4e}"),
                        "ne_rel_err": round(ne / item["ne_obs_m3"] - 1.0, 4),
                        "Tg_probe_K": round(tg, 2),
                        "Tv_max_K": _clean_float(r.stats.get("Tv_max")),
                        "warnings": list(r.warnings),
                    }
                )
            except Exception as exc:
                cases.append(
                    {
                        "pressure_mTorr": item["pressure_mTorr"],
                        "generator_W": item["power_W"],
                        "converged": False,
                        "error": str(exc),
                    }
                )
        te_errs = [abs(c["Te_rel_err"]) for c in cases if c.get("converged")]
        ne_errs = [abs(c["ne_rel_err"]) for c in cases if c.get("converged")]
        out[name] = {
            "converged_count": sum(1 for c in cases if c.get("converged")),
            "total_count": len(cases),
            "median_abs_Te_err": round(statistics.median(te_errs), 4) if te_errs else None,
            "median_abs_ne_err": round(statistics.median(ne_errs), 4) if ne_errs else None,
            "cases": cases,
        }
        print(
            f"[S1-C] {name}: conv={out[name]['converged_count']}/{out[name]['total_count']} "
            f"med|dTe|={out[name]['median_abs_Te_err']} med|dne|={out[name]['median_abs_ne_err']}",
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=HERE / "s1_root_cause_summary.json")
    ap.add_argument("--workdir", type=Path, default=HERE.parent / "runs" / "s1_diag")
    ap.add_argument("--only", choices=["all", "s1a", "s1b", "s1c"], default="all")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    report = {
        "phase": "S1_root_cause_ablation",
        "calibration": False,
        "notes": "Non-destructive physical ablation with zero empirical fitting.",
    }
    try:
        if args.only in ("all", "s1a"):
            report["s1a_pure_ar_kang2011"] = run_s1a_pure_ar()
        if args.only in ("all", "s1b"):
            report["s1b_ar_swp_yasaka2013"] = run_s1b_yasaka_swp()
        if args.only in ("all", "s1c"):
            report["s1c_pure_n2_shin2022"] = run_s1c_shin_n2()
        report["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes) in {report['elapsed_seconds']}s", flush=True)
    finally:
        if args.workdir.exists():
            shutil.rmtree(args.workdir, ignore_errors=True)


if __name__ == "__main__":
    main()
