"""Cold-start N2 rotation controls, frozen energy diagnostics and RF recovery."""
import csv
import json

import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.api import field_metadata
from extraordinaryfem.cli import main
from extraordinaryfem.mcp_diagnostics import plasma_diagnostics
from extraordinaryfem.rotation import compare_conditions, energy_diagnostics


def swp(**options):
    defaults = dict(gas={"N2": 1.}, pressure=200., microwave_reference="net", microwave_power=50.,
                    size=.005, gap=.25, bias_mode="off", tolerance=.001)
    return Project.from_template("swp_50ohm").set_parameters(**(defaults | options))


def test_rotation_is_independent_and_explicit_overrides_survive():
    for grid in ("uniform", "refined"):
        p = swp(kinetic_grid=grid, n2_rotation="reversible")
        explicit = dict(kinetic_grid=grid, n2_rotation="reversible", cold_rates="extended", triplet_solver="coupled")
        default = explicit if grid == "uniform" else dict(explicit, cold_rates="legacy", triplet_solver="scalar")
        assert p.model.kinetic_options() == default
        assert p.model.rotation_pair()[0].kinetic_options() == dict(default, n2_rotation="forward_only")
        p.set_parameters(**explicit)
        assert p.model.native()["rotation_reversible"] == 1.
        assert bool(p.model.native()["n2_rotation_restart"]) == (grid == "uniform")
        f, r = p.model.rotation_pair()
        assert r.kinetic_options() == explicit
        assert f.kinetic_options() == dict(explicit, n2_rotation="forward_only")
        assert f.model_dump()["parameters"].get("n2_rotation", "forward_only") == "forward_only"
        assert f.model_dump() == Project(r).set_parameters(n2_rotation="forward_only").model.model_dump()
        frozen = p.model.frozen_kinetics()
        assert frozen.parameters.cold_rates == "extended"
        p.set_parameters(cold_rates="legacy", triplet_solver="scalar")
        for m in p.model.rotation_pair():
            assert m.kinetic_options()["cold_rates"] == "legacy"
            assert m.kinetic_options()["triplet_solver"] == "scalar"
    for param in (dict(energy_cells=690), dict(rate_cache="adaptive"),
                  dict(vibration_model="transport"), dict(eedf="maxwellian")):
        p = swp(n2_rotation="reversible", **param)
        assert p.model.kinetic_options()["cold_rates"] == "legacy"
    for name in ("icp_ar_o2", "icp_sih4_ar", "coax"):
        with pytest.raises(ValueError, match="Ar/N2"):
            Project.from_template(name).model.rotation_pair()


def test_threshold_is_not_a_floor_count_or_a_global_residual():
    assert energy_diagnostics({}) == {}
    s = dict(energy_local_residual=1.e-6, electron_input=50., floor_nodes=29,
             floor_absolute_W=4.e-5, energy_error=0.)
    e = energy_diagnostics(s)
    assert e["local_passed"] and not e["floor_alone_exceeds"]
    assert e["floor_fraction"] == pytest.approx(.8)
    assert e["outside_floor_W"] == pytest.approx(1.e-5)
    e = energy_diagnostics(dict(s, energy_local_residual=4.e-6, floor_nodes=0, floor_absolute_W=0.))
    assert not e["floor_alone_exceeds"] and e["outside_alone_exceeds"]
    assert not e["local_passed"]
    assert not energy_diagnostics(dict(s, electron_input=0.))
    assert not energy_diagnostics(dict(s, extinct=True))


@pytest.mark.slow
def test_cold_pocket_and_signed_maps(tmp_path):
    # Unmodified transport and geometry in both arms; the 360-step cap and
    # exact local energy tolerance must continue rejecting the forward case.
    p = swp()
    f = p.solve()
    assert not f.convergence["converged"] and f.assessment["conservation_passed"]
    assert "electron_floor_residual" in f.warnings
    assert f.electron_energy["floor_alone_exceeds"]
    assert not f.electron_energy["outside_alone_exceeds"]
    assert f.stats["floor_signed_W"] > 0 and f.stats["floor_min_update_eV"] < 0
    assert f.electron_energy["floor_fraction"] > .6
    assert f.stats["triplet_local_residual"] < p.model.parameters.tolerance
    r = swp(n2_rotation="reversible").solve()
    assert r.convergence["converged"] and r.assessment["conservation_passed"]
    assert "rotation_uniform_grid" in r.warnings
    assert not r.assessment["within_model_applicability"]
    assert r.stats["floor_nodes"] == 0 and r.stats["energy_local_residual"] < 2.e-6
    assert r.stats["gas_rotation_W"] == pytest.approx(r.stats["cost_N2_rotation_W"], abs=1.e-11)
    for res in (f, r):
        a = res.stats
        vol = np.asarray(res.mesh.kernel.volumes)
        ids = res.mesh.kernel.gas_nodes
        mask = res.nodes["Te"][ids] <= a["electron_temperature_floor_eV"] + 1.e-12
        defects = vol*res.nodes["q_energy_defect"][ids]
        rotation = vol*res.nodes["q_N2_rotation"][ids]
        assert abs(defects).sum() == pytest.approx(res.electron_energy["absolute_W"], rel=1.e-11)
        assert abs(defects[mask]).sum() == pytest.approx(a["floor_absolute_W"], abs=1.e-12)
        assert defects[mask].sum() == pytest.approx(a["floor_signed_W"], abs=1.e-12)
        assert rotation.sum() == pytest.approx(a["cost_N2_rotation_W"], rel=1.e-11)
        assert rotation[mask].sum() == pytest.approx(a["floor_rotation_W"], abs=1.e-12)
        meta = field_metadata(res.summary())
        for k in ("q_energy_defect", "q_N2_rotation"):
            assert meta[k]["domain"] == "plasma_gas" and meta[k]["unit"] == "W/m³"
            assert not meta[k]["nonnegative"] and meta[k]["preferred_scale"] == "linear"
        summary = plasma_diagnostics(a, res.metadata)
        assert summary["electron_energy"]["limit_W"] == res.electron_energy["limit_W"]
        path = tmp_path/(res.model.parameters.n2_rotation+".h5")
        res.save(path)
        restored = Result.load(path)
        assert restored.solution_id() == res.solution_id()
        assert restored.electron_energy == res.electron_energy
        assert restored.model.kinetic_options() == res.model.kinetic_options()
        assert restored.power_ledger == res.power_ledger


@pytest.mark.slow
@pytest.mark.parametrize("p,y,w", [(10.,1.,50.),(20.,.5,200.),(20.,.5,500.)])
def test_reversible_bias_stall_recovery(p, y, w):
    project = swp(n2_rotation="reversible", size=.0075, gap=.13, pressure=p,
                  gas={"N2": y} if y == 1 else {"Ar": 1-y, "N2": y}, microwave_power=w,
                  bias_mode="power", bias_power=50.)
    calls = []
    r = project.solve(progress=lambda i, stats: calls.append(i))
    s = r.stats
    assert r.convergence["converged"] and r.assessment["conservation_passed"]
    assert s["energy_local_residual"] < 2.e-6 and s["floor_nodes"] == 0.
    assert 0 < s["rotation_restart_iteration"] < s["iterations"] <= 360
    assert s["rotation_restart_depth"] == 4
    assert "rotation_restart" in r.warnings
    assert calls == sorted(set(calls)) and calls[-1] == s["iterations"]
    assert len(r.series["history_residual"]) == s["outer_iterations"]
    assert s["outer_iterations"] + s.get("final_energy_corrections", 0.) == s["iterations"]


@pytest.mark.slow
def test_restart_opt_out_and_budget():
    # Explicit settings and an insufficient remaining budget both prevent
    # the shorter-history pass. Never certify an exhausted candidate.
    base = swp(n2_rotation="reversible", size=.0075, gap=.13, pressure=10.,
               microwave_power=50., bias_mode="power", bias_power=50.)
    for changes in ({"n2_rotation_restart": False}, {"max_iterations": 80}):
        project = Project(base.model).set_parameters(**changes)
        result = project.solve()
        assert "rotation_restart_iteration" not in result.stats
        assert "rotation_restart" not in result.warnings
        assert result.stats["iterations"] <= project.model.parameters.max_iterations
        if not result.convergence["converged"]:
            assert not result.assessment["numerical_converged"]
        if not project.model.parameters.n2_rotation_restart:
            assert not result.metadata["ar_n2_kinetics"]["rotation_restart_eligible"]


@pytest.mark.slow
def test_uniform_small_residual_does_not_discard_steady_branch():
    # The native 2e-4 tolerance requires a few more steady iterations after
    # the triplet damping releases. A restart here doubles the work.
    p = Project.from_template("swp_50ohm").set_parameters(
        pressure=200., gas={"N2": 1.}, microwave_power=50., microwave_reference="net",
        n2_rotation="reversible")
    result = p.solve()
    assert result.metadata["ar_n2_kinetics"]["rotation_restart_eligible"]
    assert "rotation_restart_iteration" not in result.stats
    assert result.convergence["converged"] and result.assessment["conservation_passed"]


@pytest.mark.slow
def test_refined_steady_branch_survives_rf_plateau():
    # The finer energy grid has a different nonlinear path. The apparent
    # stall at iteration 108 would lose a valid branch on a depth-4 retry.
    project = swp(n2_rotation="reversible", kinetic_grid="refined", size=.0075, gap=.13,
                  pressure=20., gas={"N2": .5, "Ar": .5}, microwave_power=500.,
                  bias_mode="power", bias_power=50., cold_rates="extended", triplet_solver="coupled")
    r = project.solve()
    assert r.convergence["converged"] and r.assessment["conservation_passed"]
    assert not r.metadata["ar_n2_kinetics"]["rotation_restart_eligible"]
    assert "rotation_restart" not in r.warnings and "rotation_restart_iteration" not in r.stats
    assert r.stats["energy_local_residual"] < 2.e-6


def test_comparison_is_independent_and_reports_errors(monkeypatch):
    p = swp(size=.01, gap=.13, pressure=50., microwave_power=100.)
    base = p.model.model_dump_json()
    original = Project.solve
    calls = []
    def solve(self, **kw):
        assert not kw
        calls.append(self.model.parameters.n2_rotation)
        if len(calls)==1:
            raise RuntimeError("failed forward run")
        return original(self)
    monkeypatch.setattr(Project, "solve", solve)
    pair = p.compare_rotation()
    assert calls == ["forward_only", "reversible"]
    assert p.model.model_dump_json() == base
    assert pair["status"] == "recovered" and pair["changes"] == {}
    assert pair["forward_only"]["error"] == "failed forward run"
    assert pair["reversible"]["ok"]
    json.dumps(pair, allow_nan=False)


@pytest.mark.slow
def test_cli_rotation_pairs_and_preflight(tmp_path, monkeypatch):
    path = tmp_path/"inputs.csv"
    path.write_text("gas,pressure_Pa,power_W\nN2,50,100\nAr,20,\n",encoding="utf8")
    with monkeypatch.context() as ctx:
        ctx.setattr(Project,"solve",lambda *a, **kw: pytest.fail("Incomplete conditions must fail before solving"))
        with pytest.raises(ValueError,match="line 3"):
            compare_conditions(swp(), path)
        path.write_text("gas,pressure_Pa,power_W,power_W\nN2,50,100,500\n", encoding="utf8")
        with pytest.raises(ValueError, match="unique headers"):
            compare_conditions(swp(), path)
        with pytest.raises(ValueError, match="Ar/N2"):
            compare_conditions(Project.from_template("icp_ar_o2"), path)
    path.write_text("original_id,gas,pressure_Pa,power_W\nfirst,N2,50,100\n",encoding="utf-8-sig")
    out = tmp_path/"paired.json"
    args = ["rotation-compare", "swp_50ohm", "--set", "size=0.0075", "--set", "tolerance=0.001",
            "--set","microwave_reference=net","--set","bias_mode=off","--conditions",str(path),"-o",str(out)]
    table = tmp_path/"paired.csv"
    args += ["--csv", str(table)]
    assert main(args)==0
    data = json.loads(out.read_text(encoding="utf8"))
    row = data["cases"][0]
    assert data["counts"]["both"]==1 and row["id"]=="first" and row["same_final_mesh"]
    assert row["forward_only"]["kinetics"]["cold_rates"]==row["reversible"]["kinetics"]["cold_rates"]=="extended"
    assert row["forward_only"]["kinetics"]["triplet_solver"]==row["reversible"]["kinetics"]["triplet_solver"]=="coupled"
    for side in ("forward_only", "reversible"):
        q = row[side]["quantities"]
        assert q["N_over_N2"] == pytest.approx(q["N_mean"]/q["N2_mean"])
        assert sum(v for k, v in q.items() if k.endswith("_plus_fraction")) == pytest.approx(1.)
        assert "particle_error" in row[side]["stats"]
    assert abs(row["changes"]["ion_flux_mean"]["relative"]) > .1
    with table.open(encoding="utf-8-sig", newline="") as f:
        [line] = csv.DictReader(f)
    assert line["original_id"]=="first" and line["status"]=="both"
    assert line["F_n2_rotation"]=="forward_only" and line["R_n2_rotation"]=="reversible"
    assert float(line["ion_flux_mean_change_pct"]) == pytest.approx(100*row["changes"]["ion_flux_mean"]["relative"])
    assert main(args)==2 and json.loads(out.read_text(encoding="utf8"))==data
