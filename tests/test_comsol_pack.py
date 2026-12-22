"""Automated tests for benchmarks/comsol_pack/ (spec, input exporter, and COMSOL comparator)."""
from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
PACK = REPO / "benchmarks" / "comsol_pack"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cases_spec_separation_ladder():
    spec = json.loads((PACK / "cases_spec.json").read_text(encoding="utf8"))
    assert spec["schema_version"] == 1
    ids = [c["case_id"] for c in spec["cases"]]
    assert ids[:5] == [
        "C0_icp_frozen_em",
        "C0_swp_frozen_em",
        "C1_pure_ar_icp",
        "C2_single_coax_ar_swp",
        "C3_ar_o2_icp",
    ]
    # Verify C4 is explicitly non-blocking diagnostic only
    c4 = next(c for c in spec["cases"] if c["case_id"] == "C4_diagnostic_optional")
    assert c4["non_blocking"] is True
    # Verify Java templates exist for C0-C3
    for jname in (
        "C0_FrozenEM.java",
        "C1_PureArICP.java",
        "C2_SingleCoaxArSWP.java",
        "C3_ArO2ICP.java",
    ):
        assert (PACK / "comsol_java" / jname).is_file()


def test_export_inputs_sha256_manifest():
    mod = _load_module("export_pack_inputs", PACK / "export_pack_inputs.py")
    manifest = mod.export_all()
    assert manifest["source_id"] == "iaa-2023"
    assert manifest["source_license"] == "CC BY 4.0"
    files = manifest["files"]
    assert files["iaa2023_Ar_bolsig.txt"]["block_count"] == 32
    assert files["iaa2023_Ar_O2_O_bolsig.txt"]["block_count"] > 100
    for fname, info in files.items():
        p = PACK / "inputs" / fname
        assert p.is_file()
        assert mod.sha256_bytes(p.read_bytes()) == info["sha256"]


def test_compare_with_comsol_cylindrical_weights_and_schema(tmp_path):
    cmp_mod = _load_module("compare_with_comsol", PACK / "compare_with_comsol.py")

    # Cylindrical 2*pi*r weighting test: error concentrated near r=0 should be
    # weighted much less than error near r=R.
    r = np.linspace(0.0, 0.15, 61)
    ref = np.ones_like(r)
    pert_axis = ref.copy()
    pert_axis[0] = 2.0
    pert_edge = ref.copy()
    pert_edge[-1] = 2.0
    l2_axis = cmp_mod.relative_l2_diff(r, ref, r, pert_axis, cylindrical_r=True)
    l2_edge = cmp_mod.relative_l2_diff(r, ref, r, pert_edge, cylindrical_r=True)
    assert l2_axis < l2_edge * 0.1

    # End-to-end mock COMSOL comparison roundtrip
    efem_dir = tmp_path / "efem"
    comsol_dir = tmp_path / "comsol"
    efem_dir.mkdir()
    comsol_dir.mkdir()
    (efem_dir / "efem_baselines_summary.json").write_text(
        json.dumps({"schema_version": 1, "solver": {"name": "ExtraordinaryFEM"}}),
        encoding="utf8",
    )
    with (efem_dir / "C1_mock_radial.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["r_m", "ne_m3", "Te_eV"])
        for ri in r:
            w.writerow([f"{ri:.6e}", f"{1e17:.6e}", f"{2.5:.6e}"])
    with (comsol_dir / "C1_mock_radial.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["r_m", "ne_m3", "Te_eV"])
        for ri in r:
            w.writerow([f"{ri:.6e}", f"{1.05e17:.6e}", f"{2.5:.6e}"])

    (comsol_dir / "C1_pure_ar_icp_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "case_id": "C1_pure_ar_icp",
                "comsol_version": "6.4",
                "threads": 6,
                "cold_wall_s": 12.5,
                "peak_rss_mb": 1200.0,
                "scalars": {"ne_center_m3": 1.05e17},
            }
        ),
        encoding="utf8",
    )
    rep = cmp_mod.compare_directories(efem_dir, comsol_dir)
    assert rep["matched_profiles"] == 1
    assert rep["matched_summaries"] == 1
    assert rep["summaries"][0]["schema_errors"] == []
    ne_l2 = rep["profiles"][0]["fields"]["ne_m3"]["relative_L2"]
    te_l2 = rep["profiles"][0]["fields"]["Te_eV"]["relative_L2"]
    assert math.isclose(ne_l2, 0.05, rel_tol=1e-4)
    assert te_l2 == 0.0
    md = cmp_mod.render_markdown(rep)
    assert "5.00%" in md and "2πr dr" in md


def test_efem_baselines_summary_present_and_compact():
    summary_path = PACK / "efem_results" / "efem_baselines_summary.json"
    assert summary_path.is_file(), "Run benchmarks/comsol_pack/run_efem_baselines.py first"
    assert summary_path.stat().st_size < 100_000
    data = json.loads(summary_path.read_text(encoding="utf8"))
    assert data["schema_version"] == 1
    for key in ("C0_icp_frozen_em", "C0_swp_frozen_em", "C1_pure_ar_icp", "C2_single_coax_ar_swp", "C3_ar_o2_icp"):
        assert key in data["cases"]


def test_compact_single_file_comsol_bundle_under_15kb(tmp_path):
    """Verify full C0-C3 return bundle fits well within a few-to-15 KB transfer budget."""
    cmp_mod = _load_module("compare_with_comsol", PACK / "compare_with_comsol.py")
    efem_dir = PACK / "efem_results"
    comsol_dir = tmp_path / "comsol_results"
    comsol_dir.mkdir()

    def round4(arr):
        return [float(f"{v:.4g}") for v in arr]

    # Sample 11 uniform points from 13 key EFEM profiles to simulate a full C0-C3 COMSOL bundle
    selected_keys = [
        "C0_icp_radial",
        "C0_icp_axial",
        "C0_swp_sub_radial",
        "C0_swp_over_radial",
        "C1_20mT_300W_maxwell_radial",
        "C1_20mT_300W_maxwell_axial",
        "C1_20mT_300W_twoterm_radial",
        "C1_50mT_300W_twoterm_radial",
        "C2_50mT_200W_maxwell_radial",
        "C2_50mT_200W_maxwell_axial",
        "C2_50mT_200W_twoterm_radial",
        "C3_aro2_radial",
        "C3_aro2_axial",
    ]
    profiles = {}
    for key in selected_keys:
        csv_name = cmp_mod.BUNDLE_PROFILE_MAP[key]
        _, x_ref, d_ref = cmp_mod._load_csv_columns(efem_dir / csv_name)
        x11 = np.linspace(float(x_ref[0]), float(x_ref[-1]), 11)
        profiles[key] = {col: round4(np.interp(x11, x_ref, vals)) for col, vals in d_ref.items()}

    bundle = {
        "schema_version": 1,
        "meta": {
            "comsol_version": "6.4",
            "execution_mode": "java_server",
            "threads": 6,
            "linear_solver": "MUMPS",
            "notes": ["Persistent comsolmphserver; startup excluded."],
        },
        "cases": {
            cid: {"cold_wall_s": 10.0, "server_peak_rss_mb": 900.0, "scalars": {"ok": 1.0}}
            for cid in ("C0_icp_frozen_em", "C0_swp_frozen_em", "C1_pure_ar_icp", "C2_single_coax_ar_swp", "C3_ar_o2_icp")
        },
        "profiles": profiles,
    }
    bundle_path = comsol_dir / "comsol_bundle.json"
    bundle_path.write_text(json.dumps(bundle, separators=(",", ":")), encoding="utf8")
    size_bytes = bundle_path.stat().st_size
    assert size_bytes < 15_000, f"Full C0-C3 bundle too large: {size_bytes} bytes"

    rep = cmp_mod.compare_directories(efem_dir, comsol_dir)
    assert rep["bundle_bytes"] == size_bytes
    assert rep["matched_profiles"] == len(selected_keys)
    assert rep["matched_summaries"] == 5
    assert all(not s["schema_errors"] for s in rep["summaries"])
    # Self-consistency check on smooth C1 radial profile: 11-pt 4-sig-fig interpolation error < 2%
    c1_prof = next(p for p in rep["profiles"] if p["file"].startswith("C1_20mT_300W_maxwell_radial"))
    assert c1_prof["fields"]["ne_m3"]["relative_L2"] < 0.02
    assert c1_prof["fields"]["Te_eV"]["relative_L2"] < 0.01
    md = cmp_mod.render_markdown(rep)
    assert "Compact bundle size" in md and "java_server" in md


def test_round4_comsol_bundle_and_cross_validation_summary():
    """Verify COMSOL v2027 Round 4 bundle (B2, B3a, argon_gec_icp) and EFEM cross-validation."""
    bundle_path = PACK / "comsol_results" / "comsol_round4_bundle.json"
    summary_path = PACK / "efem_results" / "round4_cross_validation_summary.json"
    assert bundle_path.is_file()
    assert summary_path.is_file()
    assert bundle_path.stat().st_size < 25_000
    assert summary_path.stat().st_size < 25_000

    bundle = json.loads(bundle_path.read_text(encoding="utf8"))
    assert bundle["cases"]["B3a"]["status"] == "completed"
    assert bundle["cases"]["argon_gec_icp"]["status"] == "completed"

    summary = json.loads(summary_path.read_text(encoding="utf8"))
    # B2: Maxwellian rate quadrature agrees within 0.1%
    b2 = summary["B2_maxwellian_rates"]
    assert abs(b2["Ar_ion"]["rel_diff_pct"]) < 0.1
    assert abs(b2["Ar_meta"]["rel_diff_pct"]) < 0.1
    assert abs(b2["Ar_step"]["rel_diff_pct"]) < 0.01

    # B3a: EFEM SG-FVM operator reproduces COMSOL resolved DD+Poisson within 0.25%
    sg = summary["B3a_1d_sheath_slab"]["sg_fvm_same_pde_resolved"]
    assert sg["converged"] is True
    assert abs(sg["diff_pct"]["ne_center"]) < 0.25
    assert abs(sg["diff_pct"]["phi_center"]) < 0.1
    assert abs(sg["diff_pct"]["sheath_m"]) < 0.1
    assert sg["profile_l2_pct"]["ne_all"] < 0.25
    assert sg["profile_l2_pct"]["phi_all"] < 0.1

    # B3a: EFEM matched-Bohm preserves exact bulk ambipolar curvature and wall flux
    mb = summary["B3a_1d_sheath_slab"]["efem_matched_bohm_const_mui"]
    assert abs(mb["diff_vs_comsol_pct"]["Gamma_wall"]) < 1e-4
    assert abs(mb["diff_vs_comsol_pct"]["bulk_drop_40_to_8mm"]) < 0.1

    # argon_gec_icp: EFEM solves fast with tight power conservation and <5% phi_center diff
    a1 = summary["argon_gec_icp"]["A1_cyl_default_efem"]
    assert a1["converged"] is True
    assert a1["conservation_ok"] is True
    assert abs(a1["electron_power_rel_err"]) < 1e-6
    assert abs(a1["diff_vs_comsol_pct"]["phi_center"]) < 5.0
    assert a1["cold_wall_s"] < 5.0


