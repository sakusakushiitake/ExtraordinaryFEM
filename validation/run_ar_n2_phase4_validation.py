"""Final Phase 4 Ar/N2 kinetics validation campaign (Waves 1-7).

Usage::

    python validation/run_ar_n2_phase4_validation.py
    python validation/run_ar_n2_phase4_validation.py --check-existing [path]

Covers 4-8 Pa benchmarks, the 10-60 Pa primary pressure series, the 2 Torr
secondary regime with cluster/VDF/sensitivity ablations, pure-Ar two-state
resonance checks, and a 30 Pa Ar/N2 SWP verification. Writes a compact summary
JSON (< 65 KB) to ``validation/ar_n2_phase4_final_validation.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "validation" / "ar_n2_phase4_final_validation.json"
# v2 includes per-case conditions, warnings and a compact assessment.
MAX_BYTES = 65000
SCHEMA = "arn2-phase4-final-v2"
HP = dict(max_iterations=800, relaxation=0.25)
REQUIRED_LABELS = (
    "singh_30mT_400W_validated", "kang_50mT_20N2_validated",
    "singh_30mT_400W_full", "kang_50mT_20N2_full",
    "singh_30mT_400W_high_pressure", "kang_50mT_20N2_high_pressure",
    "pure_ar_kang_50mT", "pure_ar_kang_200mT", "yasaka_2013_two_state",
    "scan_10Pa_50N2_hp", "scan_30Pa_50N2_hp", "scan_60Pa_50N2_hp", "scan_60Pa_90N2_hp",
    "2T_50N2_full_v2_3ion", "2T_50N2_v2_n4", "2T_50N2_v2_n3n4",
    "2T_50N2_hp_v4_n3n4", "2T_50N2_hp_r29", "2T_50N2_hp_xiAr0", "2T_50N2_hp_xiAr1",
    "swp_300mm_30Pa_20N2_hp",
)
SCOPE_GAPS = {
    "2_3Torr_SWP": "Outside the 21-case gate. The 2 Torr cases use Kang ICP geometry. SWP is tested at 30 Pa.",
    "2Torr_90N2": "Separate Phase 5 high-pressure study; not tested by this gate.",
    "3Torr_50N2": "Separate Phase 5 high-pressure study; not tested by this gate.",
}


def evaluate_gate(data, required_labels=REQUIRED_LABELS) -> dict:
    """Check required rows only. Legacy v1 lacks assessments, so conservation is unchecked."""
    required = set(required_labels)
    rows = [r for r in data.get("rows", []) if r.get("label") in required and r.get("tier") != "exploratory"]
    legacy = data.get("schema") == "arn2-phase4-final-v1"
    failures = dict(
        missing=sorted(required - {r["label"] for r in rows}),
        unconverged=sorted({r["label"] for r in rows if not r.get("converged")}),
        post_finish_failed=sorted({r["label"] for r in rows if r.get("post_finish_failed")}),
        conservation_failed=sorted({r["label"] for r in rows
                                    if (r.get("assessment") or {}).get("conservation_passed", legacy) is not True}),
    )
    reasons = [f"{key} ({len(labels)})" for key, labels in failures.items() if labels]
    if len(rows) != len({r["label"] for r in rows}):
        reasons.append("duplicate required labels")
    if not legacy and data.get("schema") != SCHEMA:
        reasons.append("unknown schema")
    return dict(passed=not reasons, **failures, reasons=reasons)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def rnd(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return float(f"{x:.5g}") if isinstance(x, float) else int(x)
    return x


def metrics(label, group, r, probe=None, *, template, preset, tier="required"):
    s = r.stats
    p = r.model.parameters
    assessment = r.assessment
    row = dict(
        label=label,
        group=group,
        template=template,
        mode=p.mode, pressure_Pa=p.pressure, gas=dict(p.gas), mesh_size_m=r.model.mesh.size,
        preset=preset, tier=tier,
        warnings=sorted(w["code"] if isinstance(w, dict) else w for w in r.warnings),
        assessment={k: assessment[k] for k in ("numerical_converged", "conservation_passed",
                                              "failed_balances", "within_model_applicability", "design_eligible")},
        converged=bool(r.convergence["converged"]),
        iterations=int(r.convergence["iterations"]),
        post_finish_failed=bool(s.get("post_finish_check_failed", 0.0)),
    )
    for out_k, src_k in (
        ("Tg_max", "Tg_max"),
        ("Tv_max", "vibration_T_max"),
        ("Tv_high_max", "vibration_T_high_max"),
        ("ne_avg", "ne_avg"),
        ("N4_ne_vol", "N4_plus_fraction_avg"),
        ("N4_wafer_frac", "N4_plus_wafer_flux_fraction"),
        ("N3_ne_vol", "N3_plus_fraction_avg"),
        ("Q_vv_W", "vibration_vv_W"),
        ("Q_vv_gas_W", "gas_vv_W"),
        ("Q_diss_W", "vibration_diss_W"),
        ("vibration_N2_loss_s", "vibration_N2_loss_s"),
        ("vibration_N_source_s", "vibration_N_source_s"),
        ("p14_24_avg", "p14_24_avg"),
        ("particle_error", "particle_error"),
        ("N_balance_error", "N_balance_error"),
        ("vibration_error", "vibration_error"),
        ("vibration_lo_error", "vibration_lo_error"),
        ("vibration_hi_error", "vibration_hi_error"),
        ("gas_energy_error", "gas_energy_error"),
        ("cost_error", "cost_error"),
    ):
        if src_k in s:
            row[out_k] = rnd(s[src_k])
    if "N3_plus_wafer_flux_s" in s and s.get("N2_plus_wafer_flux_s", 0.0) > 0:
        row["N3_N2_wafer"] = rnd(s["N3_plus_wafer_flux_s"] / s["N2_plus_wafer_flux_s"])
    if probe is not None:
        names = [k for k in ("N", "N2", "N_plus", "N2_plus", "N3_plus", "N4_plus") if k in r.nodes]
        vals = {k: float(v[0]) for k, v in r.sample([probe], names, material=0).items()}
        if vals.get("N2", 0.0) > 0 and "N" in vals:
            row["N_N2"] = rnd(vals["N"] / vals["N2"])
        if vals.get("N2_plus", 0.0) > 0 and "N_plus" in vals:
            row["Np_N2p"] = rnd(vals["N_plus"] / vals["N2_plus"])
            if "N_N2" in row and row["N_N2"] > 0:
                row["DR"] = rnd(row["Np_N2p"] / row["N_N2"])
        if vals.get("N2_plus", 0.0) > 0 and "N3_plus" in vals:
            row["N3_N2_bulk"] = rnd(vals["N3_plus"] / vals["N2_plus"])
    return row


def run_all():
    from extraordinaryfem import Project, ar_n2_physics, _core
    from extraordinaryfem.network import ar_n2_mechanism
    from validation import ar_n2_kinetics_benchmark as bench

    t0 = time.perf_counter()
    rows = []

    def add(label, group, proj, probe=None, *, template, preset, tier="required"):
        if proj.model.parameters.vibration_vdf == "two_moment":
            proj.set_parameters(vibration_products=True)
        r = proj.solve()
        row = metrics(label, group, r, probe, template=template, preset=preset, tier=tier)
        rows.append(row)
        print(
            f"{label:<32} conv={str(row['converged']):<5} it={row['iterations']:<4} "
            f"Tg={row.get('Tg_max')} N4={row.get('N4_ne_vol')}/{row.get('N4_wafer_frac')} "
            f"Qvv={row.get('Q_vv_W')} cost={row.get('cost_error')}",
            flush=True,
        )

    # 1. 4-8 Pa ICP benchmarks: Singh Table II and Kang 50 mTorr across preset tiers
    for lvl in ("validated", "full", "high_pressure"):
        p_singh = bench.build_singh_2000_model(
            pressure_mTorr=30.0, gas={"N2": 1.0}, power_W=400.0,
            wall_n_recombination=0.20, gas_heat=True, size=0.006,
            **ar_n2_physics(lvl),
        )
        add(f"singh_30mT_400W_{lvl}", "4_8Pa_singh", p_singh, bench.SINGH_PROBE,
            template="singh_2000", preset=lvl)
        p_kang = Project.from_template("kang_2011").set_parameters(
            **ar_n2_physics(lvl, pressure="50 mTorr", gas={"Ar": 0.8, "N2": 0.2},
                            gas_heat=True, size=0.006)
        )
        add(f"kang_50mT_20N2_{lvl}", "4_8Pa_kang", p_kang, (0.0, 0.025), template="kang_2011", preset=lvl)

    # Pure Ar two-state coupled Ar(4s) checks
    ar_mech = ar_n2_mechanism(fix_n_plus=False, ar_bc_split=False, pooling_heat="legacy", ar_resonance=True)
    for label, press, max_it in (
        ("pure_ar_kang_50mT", "50 mTorr", 360),
        ("pure_ar_kang_200mT", "200 mTorr", 700),
    ):
        proj = Project.from_template("kang_2011").set_parameters(
            pressure=press, gas={"Ar": 1.0}, size=0.006, max_iterations=max_it,
            ar_resonance_model="two_state", ar_trapping_mode="continuous", mechanism=ar_mech,
        )
        add(label, "pure_ar", proj, template="kang_2011", preset="two_state")
    add(
        "yasaka_2013_two_state", "pure_ar",
        Project.from_template("yasaka_2013").set_parameters(
            ar_resonance_model="two_state", ar_trapping_mode="continuous", mechanism=ar_mech
        ),
        template="yasaka_2013", preset="two_state",
    )

    # 2. 10-60 Pa primary regime pressure series (high_pressure preset)
    for label, press, n2 in (
        ("scan_10Pa_50N2_hp", "75 mTorr", 0.5),
        ("scan_30Pa_50N2_hp", "225 mTorr", 0.5),
        ("scan_60Pa_50N2_hp", "450 mTorr", 0.5),
        ("scan_60Pa_90N2_hp", "450 mTorr", 0.9),
    ):
        proj = Project.from_template("kang_2011").set_parameters(
            **ar_n2_physics("high_pressure", pressure=press, gas={"Ar": 1.0 - n2, "N2": n2},
                            gas_heat=True, size=0.006, **HP)
        )
        add(label, "10_60Pa_hp", proj, (0.0, 0.025), template="kang_2011", preset="high_pressure")

    # 3. 2 Torr secondary regime ablation & N4+ sensitivity checks
    for label, lvl, extra in (
        ("2T_50N2_full_v2_3ion", "full", {}),
        ("2T_50N2_v2_n4", "full", dict(cluster_ions="n4")),
        ("2T_50N2_v2_n3n4", "full", dict(cluster_ions="n3_n4")),
        ("2T_50N2_hp_v4_n3n4", "high_pressure", {}),
        ("2T_50N2_hp_r29", "high_pressure", dict(n4_breakup_law="thorsteinsson_r29")),
        ("2T_50N2_hp_xiAr0", "high_pressure", dict(n4_ar_efficiency=0.0)),
        ("2T_50N2_hp_xiAr1", "high_pressure", dict(n4_ar_efficiency=1.0)),
    ):
        proj = Project.from_template("kang_2011").set_parameters(
            **ar_n2_physics(lvl, pressure="2000 mTorr", gas={"Ar": 0.5, "N2": 0.5},
                            gas_heat=True, size=0.006, **HP, **extra)
        )
        add(label, "2Torr_ablation", proj, (0.0, 0.025), template="kang_2011", preset=lvl)

    # 4. SWP mode verification with full Phase 4 stack
    swp = Project.from_template("swp_300mm").set_parameters(
        **ar_n2_physics("high_pressure", pressure=30.0, gas={"Ar": 0.8, "N2": 0.2},
                        gas_heat=True, size=0.008, max_iterations=800, relaxation=0.12)
    )
    add("swp_300mm_30Pa_20N2_hp", "swp", swp, template="swp_300mm", preset="high_pressure")

    core_sha = hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest()
    data = dict(
        schema=SCHEMA,
        provenance=dict(git_commit=git_commit(), core_sha256=core_sha, python=sys.version.split()[0],
                        elapsed_s=round(time.perf_counter() - t0, 1)),
        scope_gaps=SCOPE_GAPS,
        summary=dict(
            total=len(rows),
            converged=sum(1 for r in rows if r["converged"]),
            post_finish_failed=sum(1 for r in rows if r["post_finish_failed"]),
        ),
        notes=(
            "Phase 4 final Ar/N2 validation across validated (Waves 1-2), full (Waves 1-3, "
            "Kimura k43/k44, coupled Ar(4s), ssh_suppressed V-V), and high_pressure (adds native "
            "N3+/N4+ cluster ions and two-moment V4 VDF) presets. Legacy defaults remain unchanged."
        ),
        rows=rows,
    )
    raw = (json.dumps(data, separators=(",", ":"), allow_nan=False)
           .replace("},{", "},\n{") + "\n").encode("utf-8")
    if len(raw) >= MAX_BYTES:
        raise SystemExit(f"{OUT} is {len(raw)} bytes (limit {MAX_BYTES})")
    OUT.write_bytes(raw)
    gate = evaluate_gate(data)
    print(json.dumps(dict(output=str(OUT), bytes=len(raw), summary=data["summary"], gate=gate)))
    if not gate["passed"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-existing", nargs="?", type=Path, const=OUT, metavar="PATH",
                        help="Check a saved summary without solving or writing files")
    args = parser.parse_args()
    if args.check_existing is None:
        return run_all()
    data = json.loads(args.check_existing.read_text(encoding="utf-8"))
    report = evaluate_gate(data)
    report["schema"] = data.get("schema")
    if report["schema"] == "arn2-phase4-final-v1":
        report["note"] = "Legacy v1 has no assessment. Conservation was not checked."
    print(json.dumps(report))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
