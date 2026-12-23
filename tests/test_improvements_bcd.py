"""Review 2026-12-23 improvements B-D (docs/project_review_2026-12-23.md).

C. 1D slab modes (pic, rf_fluid) enforce max_nodes on the saved output mesh
   (2 * (cells + 1) nodes) uniformly in Project, agent and MCP preflight.
D. Result provenance comes from an explicit chemistry origin, with a legacy
   fallback for stored results without one.
Shared warning codes used by strict continuation and ion transport.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from extraordinaryfem import Project, becker, chemistry
from extraordinaryfem.agent import Budget, Case, _prepare, run_plan
from extraordinaryfem.geometry import check_node_budget
from extraordinaryfem.mcp_server import Server, ToolError
from extraordinaryfem.result import WARNING_CATEGORY, WARNINGS, trust_summary

REPO = Path(__file__).resolve().parent.parent
SLAB = [("pic_ar_20pa", "pic_cells", "PIC slab"), ("rf_becker_20pa", "rf_cells", "RF fluid slab")]
OVER = [128, 512]   # +1 cell over the limit (258 nodes) and the review repro (1026 nodes)


def slab(template, key, cells, max_nodes=256):
    return Project.from_template(template).set_parameters(**{key: cells, "max_nodes": max_nodes})


# ---------------------------------------------------------------- Item C

@pytest.mark.parametrize("template,key,label", SLAB)
def test_slab_exact_node_limit_passes(template, key, label):
    p = slab(template, key, 127)
    assert check_node_budget(p.model) == 256
    assert p.validate()["valid"] is True
    assert len(p.mesh().points) == 256


@pytest.mark.parametrize("cells", OVER)
@pytest.mark.parametrize("template,key,label", SLAB)
def test_slab_over_node_limit_fails_in_project(template, key, label, cells):
    p = slab(template, key, cells)
    nodes = 2 * (cells + 1)
    with pytest.raises(ValueError, match="budget") as info:
        check_node_budget(p.model)
    assert f"{label} requires {nodes} output nodes" in str(info.value)
    assert "max_nodes=256" in str(info.value)
    with pytest.raises(ValueError, match="budget"):
        p.validate()
    with pytest.raises(ValueError, match="budget"):
        p.mesh()


def test_non_slab_modes_keep_area_estimate():
    p = Project.from_template("kang_2011")
    assert check_node_budget(p.model) is None
    with pytest.raises(ValueError, match="Estimated mesh exceeds node budget"):
        p.set_parameters(max_nodes=100).validate()


@pytest.mark.parametrize("template,key,label", SLAB)
def test_agent_prepare_bounds_slab_nodes(template, key, label):
    base = Project.from_template(template).model
    spec, validation = _prepare(base, Case(changes={key: 127}), Budget(max_nodes=256))
    assert validation["valid"] is True and spec["model"]["mesh"]["max_nodes"] == 256
    with pytest.raises(ValueError, match="budget"):
        _prepare(base, Case(changes={key: 128}), Budget(max_nodes=256))


@pytest.mark.parametrize("cells", OVER)
@pytest.mark.parametrize("template,key,label", SLAB)
def test_agent_run_plan_rejects_before_any_worker(tmp_path, template, key, label, cells):
    root = tmp_path / "agent"
    plan = {"model": template, "budget": {"max_nodes": 256, "max_jobs": 1}, "cases": [{"changes": {key: cells}}]}
    with pytest.raises(ValueError, match="budget"):
        run_plan(plan, root=root)
    assert not root.exists()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("cells", OVER)
@pytest.mark.parametrize("template,key,label", SLAB)
def test_mcp_rejects_slab_over_node_limit(tmp_path, template, key, label, cells):
    # Server cap 256, model default max_nodes: the effective limit applies.
    server = Server(tmp_path, max_nodes=256)
    args = {"template": template, "parameters": {key: cells}}
    out = server.tool_validate_model(args, {}, None)
    assert out["preflight"]["within_max_nodes"] is False
    assert "budget" in out["preflight"]["message"]
    with pytest.raises(ToolError, match="max_nodes=256"):
        server.checked_project(args, 256)
    with pytest.raises(ToolError, match="max_nodes=256"):
        server.mesh_check(Project.from_template(template).set_parameters(**{key: cells}).model, 256)
    # The model's own max_nodes is enforced as an invalid model.
    out = server.tool_validate_model({"template": template, "parameters": {key: cells, "max_nodes": 256}}, {}, None)
    assert out["valid"] is False and "budget" in " ".join(out["errors"])
    assert server._jobs is None   # no worker pool was created


@pytest.mark.parametrize("template,key,label", SLAB)
def test_mcp_accepts_slab_at_node_limit(tmp_path, template, key, label):
    server = Server(tmp_path, max_nodes=256)
    args = {"template": template, "parameters": {key: 127}}
    out = server.tool_validate_model(args, {}, None)
    assert out["valid"] is True
    assert out["preflight"]["within_max_nodes"] is True and out["preflight"]["nodes"] == 256
    server.checked_project(args, 256)


def test_mcp_study_preflight_checks_each_slab_size(tmp_path):
    server = Server(tmp_path, max_nodes=256)
    # Study cases arrive bounded to the effective limit; only pic_cells differs.
    small = server.bounded(Project.from_template("pic_ar_20pa").set_parameters(pic_cells=64).model, 256)
    large = server.bounded(Project.from_template("pic_ar_20pa").set_parameters(pic_cells=512).model, 256)
    assert server.mesh_key(small) != server.mesh_key(large)
    assert server.check_cases([small], 256) == 1
    with pytest.raises(ToolError, match="budget"):
        server.check_cases([small, large], 256)


# ---------------------------------------------------------------- Item D

def source(result):
    return result.trust["provenance"]["data_source"]


def test_rf_becker_provenance_is_bundled_literature():
    r = Project.from_template("rf_becker_20pa").set_parameters(max_iterations=1).solve()
    assert r.metadata["chemistry"]["origin"] == "bundled_literature"
    assert r.metadata["chemistry"]["dataset_id"] == "becker-2017-ar"
    assert source(r) == "verified_literature"
    assert becker.metadata()["origin"] == "bundled_literature"


def test_pic_provenance_is_bundled_literature():
    r = Project.from_template("pic_ar_20pa").set_parameters(
        pic_particles=200, pic_limit=1000, pic_cycles=2, pic_average=2, pic_steps=64,
        pic_ion_stride=16, pic_phases=16, pic_cells=16).solve()
    assert r.metadata["chemistry"]["origin"] == "bundled_literature"
    assert r.metadata["chemistry"]["dataset_id"] == "phelps-1999-ar-becker"
    assert source(r) == "verified_literature"


def test_kang_builtin_chemistry_provenance():
    meta = chemistry.metadata()
    assert meta["origin"] == "bundled_literature" and meta["dataset_id"] == chemistry.BUILTIN
    assert trust_summary({}, {"chemistry": meta}, "icp")["provenance"]["data_source"] == "verified_literature"
    # Channel selections keep the base origin and identify themselves.
    key = chemistry.select(chemistry.BUILTIN, [128])
    selected = chemistry.metadata(key)
    assert selected["origin"] == "bundled_literature" and selected["dataset_id"] == key


def test_ar_o2_provenance_is_bundled_literature():
    r = Project.from_template("icp_ar_o2").set_parameters(size=.012, max_iterations=1).solve()
    chem = r.metadata["chemistry"]
    assert chem["origin"] == "bundled_literature" and chem["dataset_id"] == "iaa-2023-ar-o2"
    assert "zenodo.8192503" in chem["source"] and len(chem["sha256"]) == 64
    assert source(r) == "verified_literature"


def test_registered_lxcat_is_user_supplied(tmp_path, monkeypatch):
    monkeypatch.setenv("EFEM_HOME", str(tmp_path / "efem_home"))
    ar_file = REPO / "benchmarks" / "comsol_pack" / "inputs" / "iaa2023_Ar_bolsig.txt"
    p = Project.from_template("kang_2011").set_parameters(**{"gas.N2": 0.0})
    p.with_lxcat(ar_file, source="Local LXCat Test", license_name="CC BY 4.0", version="test-1")
    key = p.model.chemistry
    meta = chemistry.metadata(key)
    assert meta["origin"] == "user_registered" and meta["dataset_id"] == key
    stored = json.loads((chemistry.directory() / (key + ".json")).read_text(encoding="utf8"))
    assert "origin" not in stored and "dataset_id" not in stored   # on-disk JSON is unchanged
    assert trust_summary({}, {"chemistry": meta}, "icp")["provenance"]["data_source"] == "user_supplied"


def test_synthetic_fidelity_takes_precedence():
    meta = {"data_fidelity": "synthetic", "chemistry": chemistry.metadata()}
    assert trust_summary({}, meta, "icp")["provenance"]["data_source"] == "synthetic_demo"
    meta = {"data_fidelity": "hybrid_unvalidated", "collision_dataset_id": "x" * 64}
    assert trust_summary({}, meta, "icp")["provenance"]["data_source"] == "synthetic_demo"


def test_collision_dataset_and_origin_mapping():
    assert trust_summary({}, {"collision_dataset_id": "a" * 64}, "icp")["provenance"]["data_source"] == "user_supplied"
    for origin, expected in [("bundled_literature", "verified_literature"), ("user_registered", "user_supplied"),
                             ("synthetic", "synthetic_demo"), ("not_applicable", "not_applicable"),
                             ("somewhere_else", "unknown")]:
        meta = {"chemistry": {"origin": origin, "source": "https://doi.org/10.5281/zenodo.8192503"}}
        assert trust_summary({}, meta, "icp")["provenance"]["data_source"] == expected


def test_missing_discharge_chemistry_is_unknown():
    assert trust_summary({}, {}, "swp")["provenance"]["data_source"] == "unknown"


def test_non_discharge_provenance_not_applicable():
    r = Project.from_template("cavity").solve()
    t = r.summary()["trust_summary"]
    assert set(t["provenance"].keys()) == {"data_source", "validation_tier", "advisories"}
    assert t["provenance"]["data_source"] == "not_applicable"
    for mode in ("electrostatic", "conduction", "magnetic", "microwave", "edge", "cavity_tm", "cavity_te", "surface_mode"):
        assert trust_summary({}, {}, mode)["provenance"]["data_source"] == "not_applicable"


@pytest.mark.parametrize("src,mode,expected", [
    ("https://iopscience.iop.org/article/10.1088/1361-6595/aa5cce/data", "rf_fluid", "verified_literature"),
    ("https://doi.org/10.1088/0963-0252/8/3/201", "pic", "verified_literature"),
    ("https://doi.org/10.5281/zenodo.8192503", "icp", "verified_literature"),
    ("https://example.org/my-cross-sections", "icp", "user_supplied"),
    ("", "icp", "unknown"),
])
def test_legacy_metadata_without_origin(src, mode, expected):
    meta = {"chemistry": {"source": src, "sha256": "0" * 64}}
    t = trust_summary({}, meta, mode)
    assert t["provenance"]["data_source"] == expected
    assert set(t["provenance"].keys()) == {"data_source", "validation_tier", "advisories"}


# ---------------------------------------------------------------- warnings

@pytest.mark.parametrize("code", ["ion_species_omitted", "continuation_incomplete"])
def test_shared_warning_codes_registered(code):
    assert code in WARNINGS and WARNINGS[code]
    assert WARNING_CATEGORY[code] == "numerical_invalid"
    assert set(WARNING_CATEGORY) == set(WARNINGS)
