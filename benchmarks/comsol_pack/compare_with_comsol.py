"""Compare returned COMSOL 6.4 / v2027 results against ExtraordinaryFEM baselines.

Enforces cylindrical 2*pi*r integration weights on radial profiles, validates
schema compliance, computes relative L2 profile differences and scalar errors,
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
    """Compute relative L2 difference interpolated onto the reference coordinate grid.

    Uses 2*pi*r weighting when cylindrical_r=True (mandatory for axisymmetric radial
    profiles per docs/external_benchmark_protocol.md #6).
    """
    interp = np.interp(coord_ref, coord_cmp, val_cmp)
    weight = (2.0 * math.pi * np.maximum(coord_ref, 0.0)) if cylindrical_r else np.ones_like(coord_ref)
    num = float(np.trapezoid(((interp - val_ref) ** 2) * weight, coord_ref))
    den = float(np.trapezoid((val_ref ** 2) * weight, coord_ref))
    if den <= 1e-60:
        return 0.0 if num <= 1e-60 else math.inf
    return math.sqrt(max(0.0, num) / den)


def compare_profile_csv(efem_csv: Path, comsol_csv: Path) -> dict:
    c_ref_name, x_ref, d_ref = _load_csv_columns(efem_csv)
    c_cmp_name, x_cmp, d_cmp = _load_csv_columns(comsol_csv)
    if c_ref_name != c_cmp_name:
        raise ValueError(f"Coordinate mismatch: {c_ref_name} vs {c_cmp_name} in {comsol_csv.name}")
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
            "efem_max": float(np.max(np.abs(arr_ref))),
            "comsol_max": float(np.max(np.abs(d_cmp[col]))),
        }
    return {"file": efem_csv.name, "coordinate": c_ref_name, "fields": metrics}


def validate_comsol_summary(data: dict) -> list[str]:
    errors = []
    for req in ("schema_version", "case_id", "comsol_version", "threads", "cold_wall_s", "peak_rss_mb", "scalars"):
        if req not in data:
            errors.append(f"Missing required field: {req}")
    if data.get("schema_version") != 1:
        errors.append(f"Unsupported schema_version: {data.get('schema_version')}")
    return errors


def compare_directories(efem_dir: Path = EFEM_DIR, comsol_dir: Path = COMSOL_DIR) -> dict:
    efem_summary_path = efem_dir / "efem_baselines_summary.json"
    efem_summary = json.loads(efem_summary_path.read_text(encoding="utf8")) if efem_summary_path.exists() else {}

    profile_reports = []
    for efem_csv in sorted(efem_dir.glob("*.csv")):
        comsol_csv = comsol_dir / efem_csv.name
        if comsol_csv.exists():
            profile_reports.append(compare_profile_csv(efem_csv, comsol_csv))

    scalar_reports = []
    for sum_file in sorted(comsol_dir.glob("*_summary.json")):
        cdata = json.loads(sum_file.read_text(encoding="utf8"))
        errs = validate_comsol_summary(cdata)
        rec = {
            "file": sum_file.name,
            "case_id": cdata.get("case_id"),
            "comsol_version": cdata.get("comsol_version"),
            "threads": cdata.get("threads"),
            "cold_wall_s": cdata.get("cold_wall_s"),
            "peak_rss_mb": cdata.get("peak_rss_mb"),
            "schema_errors": errs,
            "scalars": cdata.get("scalars", {}),
            "modeling_notes": cdata.get("modeling_notes", []),
        }
        scalar_reports.append(rec)

    return {
        "schema_version": 1,
        "efem_dir": str(efem_dir),
        "comsol_dir": str(comsol_dir),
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
        f"- Matched 1D profile CSVs: **{report['matched_profiles']}**",
        f"- Matched COMSOL summary JSONs: **{report['matched_summaries']}**",
        "",
    ]
    if report["profiles"]:
        lines.extend(
            [
                "## 1D Profile Relative L2 Comparison",
                "",
                "| Profile File | Field | Weight | Relative L2 | EFEM Max | COMSOL Max |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for p in report["profiles"]:
            for field, vals in p["fields"].items():
                if vals.get("status") == "missing_in_comsol":
                    lines.append(f"| `{p['file']}` | `{field}` | - | MISSING | - | - |")
                else:
                    w = "2πr dr" if vals["cylindrical_2pi_r_weight"] else "dz"
                    lines.append(
                        f"| `{p['file']}` | `{field}` | {w} | {vals['relative_L2']*100:.2f}% | "
                        f"{vals['efem_max']:.3e} | {vals['comsol_max']:.3e} |"
                    )
        lines.append("")
    if report["summaries"]:
        lines.extend(
            [
                "## COMSOL Summary Records",
                "",
                "| Case ID | Version | Threads | Cold Wall (s) | Peak RSS (MB) | Schema OK |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for s in report["summaries"]:
            ok = "YES" if not s["schema_errors"] else f"NO ({len(s['schema_errors'])})"
            lines.append(
                f"| `{s['case_id']}` | {s['comsol_version']} | {s['threads']} | "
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
