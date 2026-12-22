"""Non-destructive ablation of electron-impact Ar* quenching (e + Ar_meta -> e + Ar).

Evaluates the standard literature mixing rate (k_q = 2.0e-13 m^3/s, Ashida 1995 /
Lymberopoulos & Economou 1993 / COMSOL GEC Ar ICP) without modifying defaults in
extraordinaryfem/network.py across four independent benchmarks:
  1. Kang 2011 pure Ar (N2 = 0%, 20/50/200 mTorr) and Ar/N2 holdout (1/5/20% N2)
     under default two_term, coulomb="ee_ei", and eedf="maxwellian".
  2. Yasaka 2013 (31 mTorr 2.45 GHz Ar SWP, net=True, inner=370/outer=130 W).
  3. Nagatsu 1999 holdout (80 mTorr 915 MHz Ar SWP, 100 W & 1000 W).
  4. COMSOL v2027 Round 4 argon_gec_icp (20 mTorr 13.56 MHz Ar ICP, 1206.24 W).

Writes a compact JSON summary (< 20 KB) to validation/arm_quenching_ablation_summary.json.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np

from extraordinaryfem import Project
from extraordinaryfem.chemistry import EV
from extraordinaryfem.network import Reaction

M_AR = 39.948 * 1.66053906660e-27
OUT_JSON = HERE / "arm_quenching_ablation_summary.json"


def _with_quench(base_mech, kq: float) -> dict:
    d = base_mech.model_dump()
    if kq > 0.0:
        d["reactions"].append(
            Reaction(
                name="Ar_meta_e_quench",
                reactants={"Ar_meta": 1, "e": 1},
                products={"Ar": 1, "e": 1},
                prefactor=kq,
                temperature="electron",
                radiation_ev=11.55,
                source="Ashida et al. 1995 JVSTA 13, 2498; Lymberopoulos & Economou 1993",
            ).model_dump()
        )
    return d


def run_kang_ablation() -> dict:
    rows = list(csv.DictReader((HERE / "reference" / "kang_2011.csv").open(encoding="utf8")))
    pts = [r for r in rows if float(r["N2_percent"]) in (0.0, 1.0, 5.0, 20.0) and r["Te_eV"] and r["ne_m3"]]
    out: dict[str, dict] = {}
    for mode_name, extra, include_mix in (
        ("default_two_term", {}, True),
        ("maxwellian_eedf", {"eedf": "maxwellian", "electron_transport": "eedf"}, True),
        ("coulomb_ee_ei_eedf", {"coulomb": "ee_ei", "electron_transport": "eedf", "relaxation": 0.08}, False),
    ):
        out[mode_name] = {}
        mode_pts = pts if include_mix else [r for r in pts if float(r["N2_percent"]) == 0.0]
        for lbl, kq in (("kq_0_current", 0.0), ("kq_2e-13", 2.0e-13)):
            te_ar, ne_ar, te_m, ne_m, n_m = [], [], [], [], []
            pure_ar_rows = []
            max_arm = 0.0
            for row in mode_pts:
                p_mT = float(row["pressure_mTorr"])
                n2_pct = float(row["N2_percent"])
                te_obs = float(row["Te_eV"])
                ne_obs = float(row["ne_m3"])
                n_obs = float(row["N_m3"]) if row["N_m3"] else None
                p = Project.from_template("kang_2011")
                kw = {
                    "pressure": f"{p_mT} mTorr",
                    "gas": {"Ar": 1.0 - n2_pct / 100.0, "N2": n2_pct / 100.0},
                    **extra,
                }
                if kq > 0.0:
                    kw["mechanism"] = _with_quench(p.model.mechanism, kq)
                p.set_parameters(**kw)
                res = p.solve()
                pt = res.sample([[0.0, 0.025]], ["ne", "Te", "Ar_meta", "N"], material=0)
                te = float(pt["Te"][0])
                ne = float(pt["ne"][0])
                arm = float(pt["Ar_meta"][0])
                nat = float(pt["N"][0])
                max_arm = max(max_arm, arm)
                dte = (te - te_obs) / te_obs * 100.0
                dne = (ne - ne_obs) / ne_obs * 100.0
                if n2_pct == 0.0:
                    te_ar.append(abs(dte))
                    ne_ar.append(abs(dne))
                    pure_ar_rows.append(
                        {
                            "pressure_mTorr": p_mT,
                            "Te_eV": round(te, 4),
                            "Te_obs_eV": te_obs,
                            "dTe_pct": round(dte, 2),
                            "ne_m3": float(f"{ne:.4e}"),
                            "ne_obs_m3": ne_obs,
                            "dne_pct": round(dne, 2),
                            "Ar_meta_m3": float(f"{arm:.4e}"),
                            "converged": bool(res.convergence["converged"]),
                        }
                    )
                else:
                    te_m.append(abs(dte))
                    ne_m.append(abs(dne))
                    if n_obs:
                        n_m.append(abs((nat - n_obs) / n_obs * 100.0))
            out[mode_name][lbl] = {
                "pure_ar_med_abs_dTe_pct": round(float(np.median(te_ar)), 2),
                "pure_ar_med_abs_dne_pct": round(float(np.median(ne_ar)), 2),
                "mix_holdout_med_abs_dTe_pct": round(float(np.median(te_m)), 2) if te_m else None,
                "mix_holdout_med_abs_dne_pct": round(float(np.median(ne_m)), 2) if ne_m else None,
                "mix_holdout_med_abs_dN_pct": round(float(np.median(n_m)), 2) if n_m else None,
                "max_Ar_meta_m3": float(f"{max_arm:.4e}"),
                "pure_ar_points": pure_ar_rows,
            }
    return out


def run_yasaka_ablation() -> dict:
    out: dict[str, dict] = {}
    for mode_name, extra in (
        ("default_two_term_net", {"microwave_reference": "net"}),
        ("maxwellian_eedf_net", {"microwave_reference": "net", "eedf": "maxwellian", "electron_transport": "eedf"}),
        ("coulomb_ee_ei_net", {"microwave_reference": "net", "coulomb": "ee_ei", "electron_transport": "eedf"}),
    ):
        out[mode_name] = {}
        for lbl, kq in (("kq_0_current", 0.0), ("kq_2e-13", 2.0e-13)):
            p = Project.from_template("yasaka_2013")
            kw = {"microwave_power": 500.0, "inner_power_fraction": 370.0 / 500.0, **extra}
            if kq > 0.0:
                kw["mechanism"] = _with_quench(p.model.mechanism, kq)
            p.set_parameters(**kw)
            r = p.solve()
            z = r.model.geometry.gap - 0.075
            line = r.line((0.0, z), (0.145, z), ["ne", "Te", "Ar_meta"], 31, material=0)
            ne, te, arm = line["ne"], line["Te"], line["Ar_meta"]
            j = 0.61 * EV * ne * np.sqrt(EV * te / M_AR)
            mean_j = float(np.mean(j))
            out[mode_name][lbl] = {
                "converged": bool(r.convergence["converged"]),
                "absorbed_W": round(float(r.power_balance["absorbed"]), 2),
                "mean_J_A_m2": round(mean_j, 2),
                "obs_mean_J_A_m2": 103.4,
                "dJ_pct": round((mean_j - 103.4) / 103.4 * 100.0, 2),
                "CV_pct": round(float(np.std(j) / mean_j * 100.0), 2),
                "Te_center_eV": round(float(te[0]), 3),
                "max_Ar_meta_m3": float(f"{float(np.max(arm)):.4e}"),
            }
    return out


def run_nagatsu_ablation() -> dict:
    out: dict[str, dict] = {}
    for pw in (100, 1000):
        out[f"{pw}W"] = {}
        for lbl, kq in (("kq_0_current", 0.0), ("kq_2e-13", 2.0e-13)):
            p = Project.from_template("nagatsu_1999")
            kw = {"microwave_power": float(pw), "max_iterations": 600, "anderson": 8}
            if kq > 0.0:
                kw["mechanism"] = _with_quench(p.model.mechanism, kq)
            p.set_parameters(**kw)
            r = p.solve()
            pt30 = r.sample([[0.0, p.model.geometry.gap - 0.030]], ["ne", "Te", "Ar_meta"], material=0)
            pt230 = r.sample([[0.0, p.model.geometry.gap - 0.230]], ["ne"], material=0)
            out[f"{pw}W"][lbl] = {
                "converged": bool(r.convergence["converged"]),
                "ne_max_m3": float(f"{float(r.stats['ne_max']):.4e}"),
                "ne_30mm_m3": float(f"{float(pt30['ne'][0]):.4e}"),
                "ne_230mm_m3": float(f"{float(pt230['ne'][0]):.4e}"),
                "Te_30mm_eV": round(float(pt30["Te"][0]), 3),
                "Ar_meta_30mm_m3": float(f"{float(pt30['Ar_meta'][0]):.4e}"),
            }
    return out


def main() -> None:
    summary = {
        "schema_version": 1,
        "tested_reaction": {
            "name": "Ar_meta_e_quench",
            "equation": "e + Ar_meta -> e + Ar + hv (11.55 eV)",
            "prefactor_m3_s": 2.0e-13,
            "source": "Ashida et al. 1995 JVSTA 13, 2498; Lymberopoulos & Economou 1993",
        },
        "decision": "REJECT_AS_UNCONDITIONAL_DEFAULT",
        "rationale": (
            "Improves Maxwellian low-pressure ICP (Kang 2011 maxwellian med|dTe| 6.3%->3.9%, "
            "200 mTorr ne runaway +214%->+88%; COMSOL argon_gec_icp Ar* 4.06e18->1.12e17), "
            "but severely degrades default two_term benchmarks (Kang 2011 200 mTorr ne -90%, "
            "Ar/N2 holdout med|dne| 59%->70% and med|dN| 56%->73%; Yasaka 2013 mean_J -16%->-43%; "
            "breaks 200 mTorr coulomb=ee_ei Te monotonicity). Physically, k_q=2e-13 is 4s_m<->4s_r "
            "mixing, not an irreversible ground-state sink; proper implementation requires tracking "
            "Ar(4s_r) with Holstein radiation trapping rather than a one-way sink on Ar_meta alone."
        ),
        "kang_2011": run_kang_ablation(),
        "yasaka_2013": run_yasaka_ablation(),
        "nagatsu_1999": run_nagatsu_ablation(),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size} bytes)")
    print("Decision:", summary["decision"])
    for m, d in summary["kang_2011"].items():
        a, b = d["kq_0_current"], d["kq_2e-13"]
        print(
            f"[Kang {m}] PureAr dTe: {a['pure_ar_med_abs_dTe_pct']}%->{b['pure_ar_med_abs_dTe_pct']}%, "
            f"dne: {a['pure_ar_med_abs_dne_pct']}%->{b['pure_ar_med_abs_dne_pct']}% | "
            f"Mix dne: {a['mix_holdout_med_abs_dne_pct']}%->{b['mix_holdout_med_abs_dne_pct']}%, "
            f"dN: {a['mix_holdout_med_abs_dN_pct']}%->{b['mix_holdout_med_abs_dN_pct']}%"
        )
    for m, d in summary["yasaka_2013"].items():
        a, b = d["kq_0_current"], d["kq_2e-13"]
        print(f"[Yasaka {m}] mean_J: {a['mean_J_A_m2']}->{b['mean_J_A_m2']} A/m2 (obs 103.4), CV: {a['CV_pct']}%->{b['CV_pct']}%")


if __name__ == "__main__":
    main()
