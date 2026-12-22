"""Compare returned COMSOL 6.4 / v2027 results against ExtraordinaryFEM baselines.

Supports TWO return modes in comsol_results/:
1. Ultra-compact single-file JSON bundle (`comsol_bundle.json`, ~5-15 KB total
   for all C0-C3 cases using 11-point grids and 4 significant digits) — recommended
   for bandwidth-constrained manual/air-gapped transfers.
2. Individual CSV files + `*_summary.json` files (full-resolution mode).

Enforces cylindrical 2*pi*r integration weights on radial profiles, validates
schema compliance, computes relative L2 profile differences and scalar diffs,
and reports wall-clock / Peak RSS performance ratios.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

PACK_DIR = Path(__file__).resolve().parent
EFEM_DIR = PACK_DIR / "efem_results"
COMSOL_DIR = PACK_DIR / "comsol_results"

# Canonical mapping from compact comsol_bundle.json profile keys -> efem_results CSV filenames.
BUNDLE_PROFILE_MAP = {
    "C0_icp_radial": "C0_icp_frozen_em_radial.csv",
    "C0_icp_axial": "C0_icp_frozen_em_axial.csv",
    "C0_swp_sub_radial": "C0_swp_subcritical_radial.csv",
    "C0_swp_sub_axial": "C0_swp_subcritical_axial.csv",
    "C0_swp_over_radial": "C0_swp_overdense_radial.csv",
    "C0_swp_over_axial": "C0_swp_overdense_axial.csv",
    "C1_20mT_300W_maxwell_radial": "C1_ar_icp_20mTorr_300W_maxwell_radial.csv",
    "C1_20mT_300W_maxwell_axial": "C1_ar_icp_20mTorr_300W_maxwell_axial.csv",
    "C1_20mT_300W_twoterm_radial": "C1_ar_icp_20mTorr_300W_twoterm_radial.csv",
    "C1_20mT_300W_twoterm_axial": "C1_ar_icp_20mTorr_300W_twoterm_axial.csv",
    "C1_50mT_300W_twoterm_radial": "C1_ar_icp_50mTorr_300W_twoterm_radial.csv",
    "C1_50mT_300W_twoterm_axial": "C1_ar_icp_50mTorr_300W_twoterm_axial.csv",
    "C2_50mT_200W_maxwell_radial": "C2_ar_swp_50mTorr_200W_maxwell_radial.csv",
    "C2_50mT_200W_maxwell_axial": "C2_ar_swp_50mTorr_200W_maxwell_axial.csv",
    "C2_50mT_200W_twoterm_radial": "C2_ar_swp_50mTorr_200W_twoterm_radial.csv",
    "C2_50mT_200W_twoterm_axial": "C2_ar_swp_50mTorr_200W_twoterm_axial.csv",
    "C3_aro2_radial": "C3_ar_o2_icp_radial.csv",
    "C3_aro2_axial": "C3_ar_o2_icp_axial.csv",
}


def _load_csv_columns(path: Path) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    with path.open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    headers = list(rows[0].keys())
    coord_name = headers[0]
    coord = np.array([float(r[coord_name]) for r in rows], dtype=float)
    data = {k: np.array([float(r[k]) for r in rows], dtype=float) for k in headers[1:]}
    return coord_name, coord, data


def relative_l2_diff(
    coord_ref: np.ndarray,
    val_ref: np.ndarray,
    coord_cmp: np.ndarray,
    val_cmp: np.ndarray,
    *,
    cylindrical_r: bool = False,
) -> float:
    """Compute relative L2 difference on the common (coarser) coordinate grid.

    Interpolating the finer curve onto the coarser sample coordinates avoids
    spurious linear-interpolation overshoot when comparing a 61-point baseline
    against a compact 11-point COMSOL bundle near steep skin/resonance layers.
    Uses 2*pi*r weighting when cylindrical_r=True (mandatory for axisymmetric radial
    profiles per docs/external_benchmark_protocol.md #6).
    """
    if len(coord_cmp) < len(coord_ref):
        grid = coord_cmp
        a = np.interp(grid, coord_ref, val_ref)
        b = val_cmp
    else:
        grid = coord_ref
        a = val_ref
        b = np.interp(grid, coord_cmp, val_cmp)
    weight = (2.0 * math.pi * np.maximum(grid, 0.0)) if cylindrical_r else np.ones_like(grid)
    num = float(np.trapezoid(((b - a) ** 2) * weight, grid))
    den = float(np.trapezoid((a ** 2) * weight, grid))
    if den <= 1e-60:
        den = float(np.trapezoid((b ** 2) * weight, grid))
    if den <= 1e-60:
        return 0.0 if num <= 1e-60 else math.inf
    return math.sqrt(max(0.0, num) / den)


def _compare_arrays(
    label: str,
    c_ref_name: str,
    x_ref: np.ndarray,
    d_ref: dict[str, np.ndarray],
    x_cmp: np.ndarray,
    d_cmp: dict[str, np.ndarray],
) -> dict:
    is_radial = c_ref_name == "r_m"
    metrics = {}
    for col, arr_ref in d_ref.items():
        if col not in d_cmp:
            metrics[col] = {"status": "missing_in_comsol"}
            continue
        rel = relative_l2_diff(x_ref, arr_ref, x_cmp, d_cmp[col], cylindrical_r=is_radial)
        metrics[col] = {
            "relative_L2": round(rel, 6),
            "cylindrical_2pi_r_weight": is_radial,
            "comsol_points": int(len(x_cmp)),
            "efem_max": float(np.max(np.abs(arr_ref))),
            "comsol_max": float(np.max(np.abs(d_cmp[col]))),
        }
    return {"file": label, "coordinate": c_ref_name, "fields": metrics}


def compare_profile_csv(efem_csv: Path, comsol_csv: Path) -> dict:
    c_ref_name, x_ref, d_ref = _load_csv_columns(efem_csv)
    c_cmp_name, x_cmp, d_cmp = _load_csv_columns(comsol_csv)
    if c_ref_name != c_cmp_name:
        raise ValueError(f"Coordinate mismatch: {c_ref_name} vs {c_cmp_name} in {comsol_csv.name}")
    return _compare_arrays(efem_csv.name, c_ref_name, x_ref, d_ref, x_cmp, d_cmp)


def validate_comsol_summary(data: dict) -> list[str]:
    errors = []
    for req in ("schema_version", "case_id", "comsol_version", "threads", "cold_wall_s", "peak_rss_mb", "scalars"):
        if req not in data:
            errors.append(f"Missing required field: {req}")
    if data.get("schema_version") != 1:
        errors.append(f"Unsupported schema_version: {data.get('schema_version')}")
    return errors


def validate_comsol_bundle(bundle: dict) -> list[str]:
    errors = []
    if bundle.get("schema_version") != 1:
        errors.append(f"Unsupported schema_version: {bundle.get('schema_version')}")
    meta = bundle.get("meta")
    if not isinstance(meta, dict):
        errors.append("Missing 'meta' object")
    else:
        for req in ("comsol_version", "threads", "execution_mode"):
            if req not in meta:
                errors.append(f"Missing meta.{req}")
    cases = bundle.get("cases")
    if not isinstance(cases, dict) or not cases:
        errors.append("Missing non-empty 'cases' object")
    return errors


def _compare_bundle(bundle_path: Path, efem_dir: Path) -> tuple[list[dict], list[dict], list[str]]:
    bundle = json.loads(bundle_path.read_text(encoding="utf8"))
    bundle_errors = validate_comsol_bundle(bundle)
    meta = bundle.get("meta") or {}
    profiles_out: list[dict] = []
    summaries_out: list[dict] = []

    for case_id, cdata in (bundle.get("cases") or {}).items():
        rec_errors = list(bundle_errors)
        if "cold_wall_s" not in cdata:
            rec_errors.append(f"{case_id}: missing cold_wall_s")
        rss = cdata.get("server_peak_rss_mb", cdata.get("peak_rss_mb"))
        if rss is None:
            rec_errors.append(f"{case_id}: missing server_peak_rss_mb / peak_rss_mb")
        summaries_out.append(
            {
                "file": bundle_path.name,
                "case_id": case_id,
                "comsol_version": meta.get("comsol_version"),
                "execution_mode": meta.get("execution_mode"),
                "threads": meta.get("threads"),
                "cold_wall_s": cdata.get("cold_wall_s"),
                "peak_rss_mb": rss,
                "schema_errors": rec_errors,
                "scalars": cdata.get("scalars", {}),
                "modeling_notes": cdata.get("notes", cdata.get("modeling_notes", [])),
            }
        )

    for pkey, pdata in (bundle.get("profiles") or {}).items():
        csv_name = BUNDLE_PROFILE_MAP.get(pkey, pkey if pkey.endswith(".csv") else f"{pkey}.csv")
        efem_csv = efem_dir / csv_name
        if not efem_csv.is_file():
            continue
        c_ref_name, x_ref, d_ref = _load_csv_columns(efem_csv)
        # Allow explicit coordinate array (r_m / z_m) OR implicit uniform grid matching [x_ref[0], x_ref[-1]]
        if c_ref_name in pdata:
            x_cmp = np.asarray(pdata[c_ref_name], dtype=float)
        else:
            first_vals = next((v for k, v in pdata.items() if isinstance(v, list)), None)
            if not first_vals or len(first_vals) < 2:
                continue
            x_cmp = np.linspace(float(x_ref[0]), float(x_ref[-1]), len(first_vals))
        d_cmp = {
            k: np.asarray(v, dtype=float)
            for k, v in pdata.items()
            if k != c_ref_name and isinstance(v, list) and len(v) == len(x_cmp)
        }
        profiles_out.append(_compare_arrays(f"{pkey} -> {csv_name}", c_ref_name, x_ref, d_ref, x_cmp, d_cmp))

    return profiles_out, summaries_out, bundle_errors


def compare_directories(efem_dir: Path = EFEM_DIR, comsol_dir: Path = COMSOL_DIR) -> dict:
    efem_summary_path = efem_dir / "efem_baselines_summary.json"
    efem_summary = json.loads(efem_summary_path.read_text(encoding="utf8")) if efem_summary_path.exists() else {}

    profile_reports: list[dict] = []
    scalar_reports: list[dict] = []
    bundle_bytes: int | None = None

    bundle_path = comsol_dir / "comsol_bundle.json"
    if bundle_path.is_file():
        bundle_bytes = bundle_path.stat().st_size
        b_profiles, b_summaries, _ = _compare_bundle(bundle_path, efem_dir)
        profile_reports.extend(b_profiles)
        scalar_reports.extend(b_summaries)

    for efem_csv in sorted(efem_dir.glob("*.csv")):
        comsol_csv = comsol_dir / efem_csv.name
        if comsol_csv.exists():
            profile_reports.append(compare_profile_csv(efem_csv, comsol_csv))

    for sum_file in sorted(comsol_dir.glob("*_summary.json")):
        cdata = json.loads(sum_file.read_text(encoding="utf8"))
        errs = validate_comsol_summary(cdata)
        scalar_reports.append(
            {
                "file": sum_file.name,
                "case_id": cdata.get("case_id"),
                "comsol_version": cdata.get("comsol_version"),
                "execution_mode": cdata.get("execution_mode", "standalone"),
                "threads": cdata.get("threads"),
                "cold_wall_s": cdata.get("cold_wall_s"),
                "peak_rss_mb": cdata.get("server_peak_rss_mb", cdata.get("peak_rss_mb")),
                "schema_errors": errs,
                "scalars": cdata.get("scalars", {}),
                "modeling_notes": cdata.get("modeling_notes", []),
            }
        )

    return {
        "schema_version": 1,
        "efem_dir": str(efem_dir),
        "comsol_dir": str(comsol_dir),
        "bundle_bytes": bundle_bytes,
        "efem_solver": efem_summary.get("solver", {}),
        "matched_profiles": len(profile_reports),
        "matched_summaries": len(scalar_reports),
        "profiles": profile_reports,
        "summaries": scalar_reports,
    }


def render_markdown(report: dict) -> str:
    lines = [
        "# COMSOL vs ExtraordinaryFEM Cross-Validation Report",
        "",
        f"- Matched 1D profiles: **{report['matched_profiles']}**",
        f"- Matched COMSOL case summaries: **{report['matched_summaries']}**",
    ]
    if report.get("bundle_bytes") is not None:
        lines.append(f"- Compact bundle size (`comsol_bundle.json`): **{report['bundle_bytes']/1024.0:.2f} KB**")
    lines.append("")
    if report["profiles"]:
        lines.extend(
            [
                "## 1D Profile Relative L2 Comparison",
                "",
                "| Profile | Field | Weight | Pts | Relative L2 | EFEM Max | COMSOL Max |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for p in report["profiles"]:
            for field, vals in p["fields"].items():
                if vals.get("status") == "missing_in_comsol":
                    lines.append(f"| `{p['file']}` | `{field}` | - | - | MISSING | - | - |")
                else:
                    w = "2πr dr" if vals["cylindrical_2pi_r_weight"] else "dz"
                    lines.append(
                        f"| `{p['file']}` | `{field}` | {w} | {vals['comsol_points']} | "
                        f"{vals['relative_L2']*100:.2f}% | {vals['efem_max']:.3e} | {vals['comsol_max']:.3e} |"
                    )
        lines.append("")
    if report["summaries"]:
        lines.extend(
            [
                "## COMSOL Summary Records",
                "",
                "| Case ID | Version | Mode | Threads | Cold Wall (s) | Peak RSS (MB) | Schema OK |",
                "|---|---|---|---:|---:|---:|---|",
            ]
        )
        for s in report["summaries"]:
            ok = "YES" if not s["schema_errors"] else f"NO ({len(s['schema_errors'])})"
            lines.append(
                f"| `{s['case_id']}` | {s['comsol_version']} | {s.get('execution_mode','-')} | {s['threads']} | "
                f"{s['cold_wall_s']} | {s['peak_rss_mb']} | {ok} |"
            )
        lines.append("")
    if not report["profiles"] and not report["summaries"]:
        lines.append("> No COMSOL result files found yet in `comsol_results/`. Run Sol 6.2 instructions first.")
    return "\n".join(lines).rstrip() + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efem-dir", type=Path, default=EFEM_DIR)
    ap.add_argument("--comsol-dir", type=Path, default=COMSOL_DIR)
    ap.add_argument("--json-out", type=Path, default=None)
    ap.add_argument("--md-out", type=Path, default=None)
    args = ap.parse_args()

    rep = compare_directories(args.efem_dir, args.comsol_dir)
    md = render_markdown(rep)
    if args.json_out:
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf8")
    if args.md_out:
        args.md_out.write_text(md, encoding="utf8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
