"""Ar/N2 kinetics benchmark driver. Phase 0 freezes uncalibrated baseline snapshots.

Usage::

    python validation/ar_n2_kinetics_benchmark.py --phase phase0
    python validation/ar_n2_kinetics_benchmark.py --subset kang_2011 --gamma-n 0.01 --label gN_0p01 --out runs/x.json

Each operating point is solved once with the current solver and stored as
an energy-ledger snapshot plus point-probe densities. Nothing is fitted to
the measurements. Later waves (docs/ar_n2_kinetics_design_2026-12-22.md,
Sec. 8) rerun the same cases with ``--label`` and compare against the frozen
``validation/ar_n2_phase0_baseline.json``.

Singh & Graves (2000) geometry (``build_singh_2000_model``): 20 cm diameter
stainless-steel ICP, 10 cm plasma length set by a grounded 15 cm diameter
plate, three-turn stove-top coil, 9.5 mm alumina window, 13.56 MHz, probe
at r=0, 7.6 cm below the window. Singh reports *net generator power
including transmission and matching losses*. The model is driven with
``icp_power_plane="absorbed"`` so ``power_W`` is absorbed power and must not
be equated with the paper's 400-700 W. Compare n_e or species ratios, not W.
Flow, wall temperature and the alumina loss tangent are not given in the
paper and are documented assumptions below.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extraordinaryfem import Project  # noqa: E402
from extraordinaryfem.config import Controls, Material  # noqa: E402

HERE = ROOT/"validation"
REFERENCE = HERE/"reference"
DEFAULT_OUT = {"phase0": HERE/"ar_n2_phase0_baseline.json"}
SCRATCH = ROOT/"runs"/"arn2_phase0"
SCHEMA = "arn2-benchmark-v1"

# Singh & Graves (2000), Sec. II
SINGH_RADIUS = 0.100          # 20 cm diameter vessel
SINGH_GAP = 0.100             # 10 cm plasma length
SINGH_WINDOW = 0.0095         # 9.5 mm alumina
SINGH_EPSILON_R = 9.8         # alumina (assumed, not stated in paper)
SINGH_LOSS_TANGENT = 1.e-4    # assumption
SINGH_RINGS = [0.025, 0.050, 0.075]
SINGH_PLATE_RADIUS = 0.075    # grounded 15 cm diameter plate
SINGH_PROBE_DEPTH = 0.076     # 7.6 cm below the dielectric
SINGH_PROBE = (0.0, SINGH_GAP-SINGH_PROBE_DEPTH)

PROBES = {"kang_2011": (0.0, 0.025), "shin_2022": (0.20, 0.020), "singh_2000": SINGH_PROBE}
FIELDS = ("Te", "ne", "N", "N2", "Ar_plus", "N2_plus", "N_plus", "Ar_meta", "N2_A", "Tg")
LEDGER = ("incident", "absorbed", "electron_input", "electron_volume_loss", "electron_wall_loss",
          "cost_error", "reaction_heat_W", "reaction_radiation_W", "reaction_electron_loss_W",
          "gas_deposited_W", "gas_energy_error", "vibration_input_W", "vibration_vt_W",
          "vibration_chemical_W", "vibration_wall_W", "vibration_exhaust_W", "vibration_inlet_W",
          "particle_error", "N_balance_error", "energy_local_residual", "combined_energy_error",
          "worst_power_error")
VOLUME = ("ne_avg", "Te_volume_average", "Tg_max", "vibration_T_avg")
PREDISSOCIATION = ("legacy", "core4", "iaa_full")


def build_singh_2000_model(pressure_mTorr=30.0, gas=None, power_W=100.0, **overrides):
    """Return a ``Project`` for the Singh & Graves (2000) ICP at absorbed ``power_W``."""
    mix = dict(gas) if gas is not None else {"N2": 1.0}
    total = sum(mix.values())
    if total <= 0 or any(v < 0 for v in mix.values()):
        raise ValueError("Gas fractions must be non-negative with a positive sum")
    mix = {k: v/total for k, v in mix.items()}
    p = Project.from_template("kang_2011")
    materials = [m.model_copy() for m in p.model.materials]
    materials[1] = Material(name="Alumina 9.5 mm (Singh 2000)", epsilon_r=SINGH_EPSILON_R,
                            loss_tangent=SINGH_LOSS_TANGENT)
    params = dict(
        radius=SINGH_RADIUS, gap=SINGH_GAP, window=SINGH_WINDOW, rings=list(SINGH_RINGS),
        wafer_radius=SINGH_PLATE_RADIUS, guard=0.004, outlet_width=0.012, inlet_height=0.006,
        shield_height=0.055, materials=[m.model_dump() for m in materials],
        microwave_frequency=13.56e6, microwave_power=float(power_W), icp_power_plane="absorbed",
        pressure=f"{float(pressure_mTorr)} mTorr", gas=mix,
        # Not stated in the paper: room-temperature walls, 50 sccm feed.
        gas_temperature=300., wall_temperature=300., gas_heat=True, flow_sccm=50.,
        vibration_model="transport" if mix.get("N2", 0.) > 0 else "off",
        ne_initial=1.e17, te_initial=2.5)
    params.update(overrides)
    return p.set_parameters(**params)


def sig(x, n=4):
    """JSON-safe rounding to ``n`` significant digits."""
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, int):
        return x
    x = float(x)
    if not math.isfinite(x):
        return None
    return 0.0 if x == 0 else float(f"{x:.{n}g}")


def _reference(name):
    path = REFERENCE/(name+".csv")
    if not path.exists():
        return []
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def cases(subset=None):
    """Representative operating points for every benchmark group."""
    out = []
    kang = {(float(r["pressure_mTorr"]), float(r["N2_percent"])): r for r in _reference("kang_2011")}
    for p, n2s in ((20, (0, 5, 20, 50, 100)), (50, (0, 5, 20, 50, 100)), (200, (0, 5, 50))):
        for n2 in n2s:
            row = kang.get((float(p), float(n2)), {})
            ref = {k: float(row[k]) for k in ("Te_eV", "ne_m3", "N_m3", "N_over_N2") if row.get(k)}
            out.append(dict(group="kang_2011", label=f"kang_{p}mT_{n2}N2", template="kang_2011",
                            params={"pressure": f"{p} mTorr", "gas.N2": n2/100}, reference=ref))
    shin = {(float(r["pressure_mTorr"]), float(r["power_W"])): r for r in _reference("shin_2022")}
    for p in (10, 20, 30):
        row = shin.get((float(p), 600.), {})
        ref = {k: float(row[k]) for k in ("Te_eV", "ne_m3") if row.get(k)}
        out.append(dict(group="shin_2022", label=f"shin_{p}mT_600W", template="shin_2022",
                        params={"pressure": f"{p} mTorr", "microwave_power": 600.}, reference=ref))
    out.append(dict(group="yasaka_2013", label="yasaka_470W_inner290", template="yasaka_2013",
                    params={"microwave_power": 470., "inner_power_fraction": 290/470}, reference={}))
    for label, p, gas, power in (("singh_30mT_N2_100Wabs", 30., {"N2": 1.}, 100.),
                                 ("singh_30mT_N2_200Wabs", 30., {"N2": 1.}, 200.),
                                 ("singh_20mT_Ar_100Wabs", 20., {"Ar": 1.}, 100.)):
        out.append(dict(group="singh_2000", label=label, builder="singh_2000",
                        params=dict(pressure_mTorr=p, gas=gas, power_W=power), reference={}))
    if subset:
        keep = set(subset)
        out = [c for c in out if c["group"] in keep or c["label"] in keep]
        if not out:
            raise SystemExit(f"--subset matched no cases: {sorted(keep)}")
    return out


def project_for(case, extra):
    if case.get("builder") == "singh_2000":
        return build_singh_2000_model(**case["params"], **extra)
    p = Project.from_template(case["template"])
    return p.set_parameters(**(case["params"] | extra))


def probe_point(case, result):
    if case["group"] == "yasaka_2013":
        # Same plane as validation/yasaka.py, on the axis.
        return (0.0, result.model.geometry.gap-0.055)
    return PROBES[case["group"]]


def snapshot(case, extra):
    item = dict(label=case["label"], group=case["group"], controls=sig_tree(case["params"]))
    if case.get("reference"):
        item["reference"] = sig_tree(case["reference"])
    t0 = time.perf_counter()
    try:
        p = project_for(case, extra)
        r = p.solve()
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        item.update(converged=False, post_finish_check_failed=None, error=str(exc)[:200])
        return item, time.perf_counter()-t0
    seconds = time.perf_counter()-t0
    s = r.stats
    item.update(
        converged=bool(r.convergence["converged"]),
        post_finish_check_failed=bool(s.get("post_finish_check_failed", 0)),
        iterations=int(r.convergence["iterations"]), residual=sig(r.convergence["residual"], 3),
        warnings=sorted(set(r.warnings)), nodes=len(r.mesh.points))
    ledger = {k: sig(s.get(k)) for k in LEDGER}
    ledger.update({k: sig(v) for k, v in sorted(s.items()) if k.startswith("cost_") and k.endswith("_W")})
    item["ledger"] = ledger
    item["volume"] = {k: sig(s[k]) for k in VOLUME if k in s}
    point = probe_point(case, r)
    names = [f for f in FIELDS if f in r.nodes]
    probe = {}
    try:
        sample = r.sample([point], names, material=0)
        if sample["cell"][0] < 0:
            raise ValueError("probe outside gas")
        probe = {f: float(sample[f][0]) for f in names}
    except (ValueError, KeyError, IndexError) as exc:
        item["probe_error"] = str(exc)[:120]
    if probe:
        n2 = probe.get("N2", 0.)
        probe["N_over_N2"] = probe["N"]/n2 if n2 > 0 and "N" in probe else None
        probe.pop("N2", None)
        item["probe_m"] = [sig(point[0]), sig(point[1])]
        item["probe"] = {k: sig(probe.get(k)) for k in (*FIELDS[:2], "N", "N_over_N2", *FIELDS[4:]) if k != "N2"}
    return item, seconds


def sig_tree(obj):
    if isinstance(obj, dict):
        return {k: sig_tree(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sig_tree(v) for v in obj]
    return sig(obj)


def provenance():
    from extraordinaryfem import _core
    pyd = Path(_core.__file__)
    return dict(core_sha256=hashlib.sha256(pyd.read_bytes()).hexdigest()[:16], python=sys.version.split()[0])


def summarize(items):
    ok = [x for x in items if x.get("converged")]
    worst = {}
    for key in ("cost_error", "gas_energy_error", "particle_error", "N_balance_error",
                "energy_local_residual", "combined_energy_error", "worst_power_error"):
        vals = [abs(x["ledger"][key]) for x in ok if x["ledger"].get(key) is not None]
        if vals:
            worst[key] = sig(max(vals), 3)
    return dict(cases=len(items), converged=len(ok),
                post_finish_check_failed=sum(bool(x.get("post_finish_check_failed")) for x in items),
                worst_abs=worst)


def overrides_from(args):
    extra = dict(args.parameters)
    if args.gamma_n is not None:
        extra["wall_n_recombination"] = args.gamma_n
    if args.predissociation and args.predissociation != "legacy":
        # Phase 1A adds this control. Refuse silently ignoring the request.
        if "predissociation" not in Controls.model_fields:
            raise SystemExit(f"--predissociation {args.predissociation} is not supported by this build "
                             "(no 'predissociation' control); only 'legacy' (current behaviour) runs today")
        extra["predissociation"] = args.predissociation
    return extra


def write_json(path, data):
    # One case per line keeps diffs readable while staying compact.
    head = {k: v for k, v in data.items() if k != "groups"}
    lines = [json.dumps(head, separators=(",", ":"), allow_nan=False)[:-1]+',"groups":{']
    groups = list(data["groups"].items())
    for gi, (name, items) in enumerate(groups):
        lines.append(json.dumps(name)+":[")
        for i, item in enumerate(items):
            lines.append(json.dumps(item, separators=(",", ":"), allow_nan=False)+("," if i < len(items)-1 else ""))
        lines.append("]"+("," if gi < len(groups)-1 else ""))
    lines.append("}}")
    text = "\n".join(lines)+"\n"
    json.loads(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")
    return len(text.encode("utf8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--phase", choices=sorted(DEFAULT_OUT), default="phase0")
    ap.add_argument("--label", default=None, help="run label stored in the JSON (default: <phase>_baseline)")
    ap.add_argument("--out", type=Path, default=None, help="output JSON path")
    ap.add_argument("--subset", default="", help="comma-separated groups or case labels")
    ap.add_argument("--predissociation", choices=PREDISSOCIATION, default=None,
                    help="Phase 1A predissociation mode; only 'legacy' exists today")
    ap.add_argument("--gamma-n", type=float, default=None,
                    help="override wall_n_recombination (surface N recombination probability) for all cases")
    ap.add_argument("--parameters", type=json.loads, default={},
                    help="extra JSON overrides passed to set_parameters / build_singh_2000_model")
    args = ap.parse_args(argv)
    extra = overrides_from(args)
    out = args.out or DEFAULT_OUT[args.phase]
    subset = [s.strip() for s in args.subset.split(",") if s.strip()]
    items = {}
    total = 0.
    for case in cases(subset):
        item, seconds = snapshot(case, extra)
        total += seconds
        items.setdefault(case["group"], []).append(item)
        pr = item.get("probe", {})
        print(f"{case['label']:<26} conv={item.get('converged')} {seconds:6.1f}s "
              f"Te={pr.get('Te')} ne={pr.get('ne')} N/N2={pr.get('N_over_N2')} "
              f"cost_err={item.get('ledger', {}).get('cost_error')}", flush=True)
    data = dict(schema=SCHEMA, phase=args.phase, label=args.label or f"{args.phase}_baseline",
                overrides=sig_tree(extra), predissociation=args.predissociation or "legacy",
                source="docs/ar_n2_kinetics_design_2026-12-22.md Sec. 8 Phase 0",
                notes=("Uncalibrated snapshots. Probe values at the listed (r,z) in metres, z from the wafer. "
                       "singh_2000 power is absorbed W (paper reports net generator W). "
                       "Ledger values in W; *_error and residual keys are relative. null = not produced by this case."),
                provenance=provenance(), summary={g: summarize(v) for g, v in items.items()}, groups=items)
    size = write_json(out, data)
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    print(f"wrote {out} ({size} bytes) in {total:.1f}s solve time", flush=True)
    return data


if __name__ == "__main__":
    main()
