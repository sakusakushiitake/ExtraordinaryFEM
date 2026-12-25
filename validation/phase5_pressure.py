"""Six independent high-pressure studies. Numerical gates do not certify experiments."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import time

import numpy as np

from extraordinaryfem import Project, _core
from extraordinaryfem.refinement import profile_change
from validation import benchmark_vdf_46level as ladder
from validation.run_ar_n2_phase4_validation import metrics

CASES = [(name, pressure, fraction) for name in ("swp_50ohm", "kang_2011")
         for pressure, fraction in ((2, .5), (2, .9), (3, .5))]
ARMS = {"base": {}, "seed": {}, "fine": {"size": .0045}, "ledger": {"vibration_products": False},
        "pump": {"vibration_pumping": "state_resolved"}}


def local_reference(r):
    """Compare two reconstructions at the hottest dissociation node.

    V3 and its V4 projection share moments. The chamber V4 moments also
    include transport, non-Maxwellian rates and different wall losses.
    """
    y = r.nodes
    nodes = np.asarray(r.mesh.kernel.gas_nodes)
    j = nodes[np.argmax(y["vibration_diss_rate"][nodes])]
    ar, n2, n = (float(y[key][j]) for key in ("Ar", "N2", "N"))
    tg = float(y["Tg"][j])
    case = ladder.Case("peak", (ar+n2+n)*ladder.KB*tg, n2/(ar+n2), tg,
                       float(y["Te"][j]), float(y["ne"][j]), n/n2)
    vt, vv = ladder.escape(case)

    def observables(p):
        return dict(diss_m3_s=float(case.n2*p[-1]*(vt+vv@p[1:])),
                    p14_24=float(sum(p[14:25])), vv_W_m3=float(ladder.heat(case, p)*1e3))

    exact = ladder.solve(case)
    return dict(rz_m=r.mesh.points[j].tolist(), Te=case.Te, Tg=tg, ne=case.ne,
                reference_46=observables(exact),
                projected_v4=observables(ladder.reconstruct(case, *(exact@ladder.BANDS))),
                chamber_v4=dict(diss_m3_s=float(y["vibration_diss_rate"][j]),
                                p14_24=float(y["p14_24"][j]), vv_W_m3=float(y["q_vv"][j])))


def collect(r, name, arm):
    row = metrics(arm, "high_pressure", r, template=name, preset="high_pressure")
    y, s = r.nodes, r.stats
    vol = r.mesh.kernel.volumes
    nodes = r.mesh.kernel.gas_nodes
    row.update(nodes=len(r.mesh.points), ne_initial=r.model.parameters.ne_initial,
               rates=r.model.kinetic_options(), pumping=r.model.parameters.vibration_pumping,
               products=r.model.parameters.vibration_products,
               Te_min=float(y["Te"][nodes].min()),
               N_avg=float(np.average(y["N"][nodes], weights=vol)),
               N_flux=r.wafer.uniformity("N_flux")["mean"],
               ion_flux=r.wafer.uniformity("ion_flux")["mean"])
    for k in ("floor_nodes", "floor_absolute_W", "vibration_cold_fraction",
              "vibration_pump_hi_W", "vibration_pump_lo_W", "vibration_vt_W",
              "N3_plus_wafer_flux_fraction", "absorbed", "N_production_s", "vibration_escape_s",
              "vibration_N_source_s", "vibration_N2_loss_s", "vibration_newton_residual"):
        if k in s:
            row[k] = float(s[k])
    if s.get("N_production_s", 0.) > 0:
        row["vibration_N_share"] = s.get("vibration_N_source_s", 0.)/s["N_production_s"]
    row["passed"] = bool(row["converged"] and r.assessment["balances"]["passed"]
                         and not row["post_finish_failed"] and not r.convergence["extinct"]
                         and not r.assessment["warnings"]["numerical_invalid"]
                         and s["vibration_cold_fraction"] <= 1e-10 and not s.get("floor_nodes")
                         and s["vibration_newton_residual"] <= 1e-9
                         and all(abs(s[k]) < .001 for k in
                                 ("vibration_error", "vibration_lo_error", "vibration_hi_error",
                                  "gas_energy_error")))
    if arm == "base" and row["converged"]:
        try:
            row["local"] = local_reference(r)
        except (RuntimeError, ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row["reference_error"] = str(exc)
    return row


def compare(base, current, a, b):
    fields = ("ne_avg", "N_avg", "Tg_max", "ion_flux", "N_flux", "absorbed",
              "vibration_N2_loss_s", "N4_wafer_frac", "N3_plus_wafer_flux_fraction")
    delta = {k: (b[k]-a[k])/a[k] for k in fields if a.get(k) and k in b}
    profiles = {k: profile_change(base, current, k) for k in ("N_flux", "ion_flux")}
    # Compare fields at the fine grid gas vertices, weighted by their
    # cylindrical control volumes. A missing vertex invalidates this check.
    nodes = current.mesh.kernel.gas_nodes
    vol = np.asarray(current.mesh.kernel.volumes)
    keys = ["ne", "Te", "N", "Tg"]
    ref = base.sample(current.mesh.points[nodes], keys, material=0)
    if (ref["cell"] < 0).any():
        return dict(relative=delta, profile_L2=profiles, passed=False, missing=int(sum(ref["cell"] < 0)))
    for k in keys:
        values = current.nodes[k][nodes]
        profiles[k] = float(np.sqrt((vol@(ref[k]-values)**2)/max(vol@values**2, 1e-60)))
    return dict(relative=delta, profile_L2=profiles,
                passed=bool(a["passed"] and b["passed"] and
                            all(abs(v) <= .02 for v in delta.values()) and max(profiles.values()) <= .05))


def study(name, pressure, fraction, wave_levels=0):
    rows = {}
    baseline = previous = None
    grids = []
    # Continue up to two further refinements if the preceding pair fails.
    arms = ARMS | {"finer": {"size": .003375}, "finest": {"size": .00253125}}
    if wave_levels:
        # Isolate the EM grid contribution to the failed transport pair.
        # This diagnostic does not replace the independent seed/mesh gate.
        arms = {key: arms[key] for key in ("base", "fine")}
    for arm, extra in arms.items():
        if arm in ("finer", "finest") and (previous is None or not grids or grids[-1]["passed"]):
            break
        parameters = dict(pressure=f"{pressure} Torr", gas={"Ar": 1-fraction, "N2": fraction},
                          size=.006, gas_heat=True, max_iterations=800, cold_rates="extended",
                          triplet_solver="coupled", compute_device="cpu", vibration_products=True,
                          wave_refinements=wave_levels)
        p = Project.from_template(name).with_ar_n2_physics("high_pressure", **(parameters | extra))
        if arm == "seed":
            p.set_parameters(ne_initial=.5*baseline.model.parameters.ne_initial if baseline is not None
                             else .5*Project.from_template(name).model.parameters.ne_initial)
        try:
            r = p.solve()
            row = collect(r, name, arm)
            if arm == "base":
                baseline = r
            elif baseline is not None and row["converged"] and rows["base"]["converged"]:
                row["change"] = compare(baseline, r, rows["base"], row)
            if arm in ("base", "fine", "finer", "finest"):
                if previous is not None:
                    prev, prev_row = previous
                    grids.append(dict(first=prev_row["label"], second=arm,
                                      **compare(prev, r, prev_row, row)))
                previous = (r, row)
        except (RuntimeError, ArithmeticError, ValueError) as exc:
            row = dict(passed=False, error=str(exc))
            if arm in ("base", "fine", "finer", "finest"):
                previous = None
        rows[arm] = row
        print(name, pressure, fraction, arm, row.get("iterations"), row["passed"],
              row.get("error", ""), flush=True)
    verified = bool(rows.get("seed", {}).get("change", {}).get("passed") and grids and grids[-1]["passed"])
    return dict(template=name, Torr=pressure, N2=fraction, arms=rows, grids=grids,
                wave_levels=wave_levels, numerical_verified=verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--wave-levels", type=int, choices=range(1, 9), default=0)
    args = parser.parse_args()
    start = time.monotonic()
    data = dict(schema="phase5-pressure-v1", core_sha256=hashlib.sha256(Path(_core.__file__).read_bytes()).hexdigest(),
                experimentally_validated=False, cases=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        if args.wave_levels and case[0] != "swp_50ohm":
            continue
        data["cases"].append(study(*case, wave_levels=args.wave_levels))
        data["elapsed_s"] = round(time.monotonic()-start, 2)
        args.output.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
