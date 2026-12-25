"""Reversible SWP sweeps use one independent, audited physical model per row."""
import csv
import json
from pathlib import Path

import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.cli import main
from extraordinaryfem.rotation import _conditions, rotation_passed


def _swp(**options):
    base = dict(size=.0075, microwave_reference="net", tolerance=.001, bias_mode="off")
    return Project.from_template("swp_50ohm").set_parameters(**(base | options))


def test_example_is_the_75_case_preset():
    p = _swp()
    implicit = _conditions(p, None)
    explicit = _conditions(p, Path(__file__).parents[1] / "examples/rotation_915.csv")
    assert len(implicit) == 75
    assert implicit == explicit
    assert len({row[0] for row in implicit}) == 75


def test_switch_once_before_solving_and_keep_settings(tmp_path, monkeypatch):
    p = _swp(cold_rates="legacy", triplet_solver="scalar", kinetic_grid="refined",
             n2_rotation="forward_only", n2_rotation_restart=False)
    before = p.model.model_dump_json()
    seen = []
    def inspect(self, **kwargs):
        assert not kwargs
        m = self.model
        assert m.kinetic_options() == dict(cold_rates="legacy", triplet_solver="scalar",
                                           n2_rotation="reversible", kinetic_grid="refined")
        assert not m.parameters.n2_rotation_restart
        assert m.parameters.tolerance == .001 and m.parameters.max_iterations == 360
        assert m.geometry == p.model.geometry and m.mesh == p.model.mesh
        seen.append((m.parameters.gas.get("N2", 0.), m.parameters.pressure, m.parameters.microwave_power))
        raise RuntimeError("unavailable test case")
    monkeypatch.setattr(Project, "solve", inspect)
    rows = []
    report = p.reversible_sweep(progress=lambda i,n,x:rows.append((i,n,x["id"])))
    assert len(set(seen)) == len(seen) == 75
    assert rows[0] == (1,75,"ar-10-50") and rows[-1] == (75,75,"mix-200-1000")
    assert p.model.model_dump_json() == before
    assert report["counts"] == dict(passed=0,failed=0,error=75)
    assert all("forward_only" not in row and not row["reversible"]["ok"] for row in report["cases"])


def test_reversible_sweep_preflight(tmp_path,monkeypatch):
    def stop(*args,**kwargs):
        pytest.fail("All input must be checked before solving")
    monkeypatch.setattr(Project,"solve",stop)
    table = tmp_path/"cases.csv"
    table.write_text("gas,pressure_Pa,power_W\nAr,20,50\nN2,nan,20\n")
    target = tmp_path/"results"
    with pytest.raises(ValueError,match="line 3"):
        _swp().reversible_sweep(table,save_dir=target)
    assert not target.exists()
    with pytest.raises(ValueError,match="SWP"):
        Project.from_template("kang_2011").reversible_sweep()
    with pytest.raises(ValueError):
        _swp(hybrid_iterations=1,electron_samples=256).reversible_sweep()
    with pytest.raises(FileExistsError):
        _swp().reversible_sweep(save_dir=tmp_path)
    assert main(["rotation-sweep","swp_50ohm","--set","n2_rotation=forward_only","-o",str(target)]) == 2


@pytest.mark.slow
def test_reversible_sweep_saved_results_and_counts(tmp_path):
    table = tmp_path/"cases.csv"
    table.write_text("original_id,gas,pressure_Pa,power_W\n=n2,N2,100,200\n",encoding="utf8")
    out = tmp_path/"report.json"
    summary = tmp_path/"summary.csv"
    fields = tmp_path/"fields"
    cmd = ["rotation-sweep","swp_50ohm","--conditions",str(table),"--progress",
           "--set","size=.0075","--set","microwave_reference=net","--set","tolerance=.001",
           "--set","bias_mode=off","-o",str(out),"--csv",str(summary),"--save-dir",str(fields)]
    assert main(cmd) == 0
    data = json.loads(out.read_text(encoding="utf8"))
    assert data["counts"] == dict(passed=1,failed=0,error=0)
    row, = data["cases"]
    assert row["status"] == "passed" and "forward_only" not in row
    r = row["reversible"]
    assert r["kinetics"]["n2_rotation"] == "reversible" and r["kinetics"]["triplet_active"]
    assert r["kinetics"]["cold_rates"] == "extended"
    saved = Result.load(fields/r["result_file"])
    assert saved.solution_id() == r["solution_id"]
    assert saved.model.parameters.n2_rotation == "reversible"
    assert saved.metadata["initialization"] != "continuation"
    with summary.open(encoding="utf-8-sig",newline="") as fp:
        line, = csv.DictReader(fp)
    assert line["original_id"] == "'=n2" and line["R_n2_rotation"] == "reversible"
    assert "F_ok" not in line and not any(k.endswith("_change_pct") for k in line)
    assert main(cmd) == 2


def test_failures_do_not_count_as_sustained(tmp_path):
    table = tmp_path/"cases.csv"
    table.write_text("gas,pressure_Pa,power_W\nN2,100,200\n")
    output = tmp_path/"report.json"
    assert main(["rotation-sweep","swp_50ohm","--conditions",str(table),
                 "--set","max_iterations=1","-o",str(output)]) == 3
    report = json.loads(output.read_text(encoding="utf8"))
    assert report["counts"] == dict(passed=0,failed=1,error=0)
    assert report["cases"][0]["reversible"]["stats"]["iterations"] == 1
    audit = dict(converged=True, balances=dict(passed=True, failed=[], residuals={}),
                 warnings=dict(numerical_invalid=[], model_applicability=[], advisory=[]))
    energy = dict(local_passed=True)
    assert rotation_passed(audit,{},energy)
    for bad in (dict(extinct=True),dict(unpowered=True)):
        assert not rotation_passed(audit,bad,energy)
    for bad in (dict(balances=dict(passed=False, failed=["energy_error"], residuals={})),dict(converged=False),
                dict(warnings=dict(numerical_invalid=["rate_range"], model_applicability=[], advisory=[]))):
        assert not rotation_passed(audit|bad,{},energy)
    assert not rotation_passed(audit,{},dict(local_passed=False))
