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
