"""Competing charge transfer and dissociation sensitivity of parent cluster impacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project
from extraordinaryfem.ions import CLUSTER_IONS, impacts


def retention(trace, transfer, dissociation):
    """Reweight elastic histories under fixed total collision rate.

    At each accepted elastic collision the parent disappears with probability
    transfer+dissociation. Products are not followed. Only statistics of the
    original parent species and the unperturbed hits are reported.
    """
    loss = transfer+dissociation
    if not (0 <= transfer <= 1 and 0 <= dissociation <= 1 and loss <= 1):
        raise ValueError("Invalid branching probabilities")
    hit = trace["status"] == 1
    if not hit.any() or np.any(trace["status"] == 0):
        raise ValueError("No impacts or incomplete histories")
    survival = (1.-loss)**trace["scattering"][hit]
    energies = trace["energy"][hit]
    lost = 1.-float(survival.mean())
    return dict(transfer=transfer, dissociation=dissociation, hits=int(hit.sum()),
                returned=int((~hit).sum()), surviving_fraction=1.-lost,
                transfer_fraction=lost*transfer/loss if loss else 0.,
                dissociation_fraction=lost*dissociation/loss if loss else 0.,
                parent_energy_fraction=float(survival@energies/energies.sum()) if energies.sum() else None,
                mean_eV=float(np.average(energies, weights=survival)) if survival.sum() else None)


def sensitivity(r, samples=4096):
    if not r.assessment["numerical_converged"] or not r.assessment["conservation_passed"]:
        raise ValueError("Unconverged or unbalanced discharge")
    traces = impacts(r, samples=samples, seed=237, elastic=1e-19)
    total = r.series["area"]@r.series["ion_flux"]
    return {ion: dict(incident_fraction=float(trace["rate"]/total),
                      scenarios=[retention(trace, cx, diss) for cx, diss in
                                 ((0., 0.), (.01, 0.), (0., .05), (.01, .05), (.1, .1))])
            for ion, trace in traces.items() if ion in CLUSTER_IONS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = dict(schema="phase5-clusters-v1", experimentally_validated=False,
                  assumption="Hypothetical collision branching, fixed total 1e-19 m2; parent-only, no daughter flux.",
                  samples=4096, seed=237, cases=[])
    for template, pressure, fraction in (("swp_300mm", 30., .2), ("swp_50ohm", 200., .5),
                                         ("swp_50ohm", 2*133.322368421, .5)):
        p = Project.from_template(template).with_ar_n2_physics(
            "high_pressure", pressure=pressure, gas={"Ar": 1-fraction, "N2": fraction},
            size=.006, max_iterations=800, gas_heat=True, vibration_products=True, compute_device="cpu")
        data = dict(template=template, Pa=pressure, N2=fraction)
        try:
            r = p.solve()
            data.update(warnings=r.warnings, assessment=r.assessment)
            data["ions"] = sensitivity(r)
        except (ValueError, RuntimeError) as exc:
            data["error"] = str(exc)
        print(template, pressure, data.get("error") or list(data["ions"]), flush=True)
        report["cases"].append(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
