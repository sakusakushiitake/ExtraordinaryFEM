"""Independent moment balances, ICP power planes and multi-start safety."""
import pytest
from pydantic import ValidationError

from extraordinaryfem import Project, SwarmStudy
from extraordinaryfem.power import ledger
from extraordinaryfem.studies import Optimization, Sweep, score_design, summarize_paths
from extraordinaryfem.studies import selectable


@pytest.mark.parametrize("population", ["fixed", "branching"])
def test_swarm_position_balance(population):
    result = SwarmStudy(gas={"Ar":1.}, field_td=298.7, temperature=293., duration=6.e-7,
                        frames=83, burn_frames=20, per_batch=128, batches=4, population=population,
                        sharing="opb", scattering="vahedi_surendra").solve()
    s = result["stats"]
    assert s["ions"] > 100 and s["energy_error"] < 1.e-10
    assert s["centroid_defect"] < 1.e-5 and s["work_velocity_defect"] < 1.e-5
    assert s["flux_velocity_v"] == pytest.approx(s["flux_velocity"], abs=1.e-5)
    assert s["bulk_velocity"] - s["flux_velocity"] == pytest.approx(
        s["ion_position_moment"] + s["finite_population_term"] + s["deletion_noise"], abs=1.e-5)
    if population == "branching":
        assert s["deletion_noise"] == 0
        assert s["final_population"]-s["initial_population"] == s["ions"]/4
        assert s["se_pooled_bulk_velocity"] > 0
    else:
        assert s["initial_population"] == s["final_population"] == 128
        assert s["finite_population_term"] == pytest.approx(-s["ion_position_moment"]/129)


def test_swarm_unsupported_controls():
    with pytest.raises(ValidationError):
        SwarmStudy(field_td=100., population="branching", frequency=13.56e6)
    with pytest.raises(ValidationError):
        SwarmStudy(field_td=100., gas={"N":1.}, sharing="opb")


@pytest.mark.slow
@pytest.mark.parametrize("plane,key", [("generator","generator_net_power"),("coil","coil_terminal_power"),
                                       ("absorbed","absorbed")])
def test_icp_power_planes(plane,key):
    p = Project.from_template("kang_2011").set_parameters(
        wall_conductivity=1.45e6, coil_resistance=.06, matching_resistance=.04,
        icp_power_plane=plane, nonlocal_broadening=.25)
    # A fixed pressure ramp avoids stagnation of the cold Poisson iteration.
    seed = Project(p.model).set_parameters(pressure="20 mTorr").solve()
    assert selectable(seed.assessment,seed.convergence)
    r = p.solve(initial=seed)
    assert r.convergence["converged"] and "broadening" in r.warnings
    assert r.metadata["icp_power_plane"] == plane
    s = r.stats
    assert s[key] == pytest.approx(160.,rel=1.e-11)
    assert s["generator_net_power"] == pytest.approx(s["coil_terminal_power"]+s["matching_loss"])
    assert s["coil_terminal_power"] == pytest.approx(s["field_drive_power"]+s["coil_loss"])
    assert s["wall_loss"] > 0 and s["coil_loss"] > 0
    assert s["coil_loss"] == pytest.approx(.06*s["coil_current_rms"]**2)
    assert s["matching_loss"] == pytest.approx(.04*s["coil_current_rms"]**2)
    assert abs(s["em_error"]) < 1.e-10
    em = ledger(s)["microwave_or_coil"]
    assert abs(em["relative_error"]) < 1.e-10
    assert "conductor_loss" not in em["output_W"]
    assert em["output_W"]["wall_loss"] == s["wall_loss"]


@pytest.mark.slow
def test_icp_legacy_plane():
    p = Project.from_template("kang_2011")
    seed = Project(p.model).set_parameters(pressure="20 mTorr").solve()
    r = p.solve(initial=seed)
    assert selectable(seed.assessment,seed.convergence) and selectable(r.assessment,r.convergence)
    assert r.stats["wall_loss"] == r.stats["coil_loss"] == r.stats["matching_loss"] == 0.
    assert r.stats["efficiency"] > .9999
    assert r.assessment["verification"]["branch"]=="unchecked"


@pytest.mark.slow
def test_swp_2ghz_bidirectional():
    p = Project.from_template("swp_2ghz").set_parameters(
        size=.0035, fmg=False, tolerance=.0001, sheath_tolerance=.003, max_iterations=600)
    out = p.sweep({"inner_power_fraction":[.35,.39,.425,.46,.50]}, continuation=True,
                  paths=[dict(ne_initial=8.e16),dict(ne_initial=1.2e17,reverse=True)])
    assert out["assessment"]["branch_checked"] and out["branch_checked"]
    assert out["multiple_solutions"] and out["assessment"]["multiple_solutions"]
    assert all(r["assessment"]["verification"]["branch"]!="unchecked" for r in out["cases"])
    lo, hi = out["operating_points"][0], out["operating_points"][-1]
    assert lo["distinct"] == 1 and not lo["multiple_solutions"]
    assert hi["distinct"] == 2 and hi["pairs"][0]["differences"]["stats.absorbed"] > .3
    assert out["cases"][4]["assessment"]["verification"]["branch"]=="multiple"


def test_duplicate_starts_and_optimizer_warning():
    model = Project.from_template("swp_2ghz").model
    sweep = Sweep(model=model,axes={"inner_power_fraction":[.5]},paths=[{},{}])
    opt = Optimization(model=model,bounds={"inner_power_fraction":(.49,.51)},objective="stats.absorbed")
    rows = [dict(index=i,eligible=True,parameters={"inner_power_fraction":.5},path=i,
                 start_state=[1.e17,3.],stats={"absorbed":w},assessment={"verification":{}},
                 objectives={"stats.absorbed":w},violation=0.) for i,w in enumerate((260.,441.))]
    out = summarize_paths(sweep,rows)
    assert not out["branch_checked"] and not out["multiple_solutions"]
    one = score_design(opt,rows[:1],{},0)
    assert not one["branch_checked"] and "branch_unchecked" in one["diagnostics"]
    rows[1]["start_state"] = "warm"
    both = score_design(opt,rows,{},0)
    assert both["branch_checked"] and both["multiple_solutions"]
    assert "multiple_solutions" in both["diagnostics"]
    assert both["objectives"]["stats.absorbed"] == 441.
    rows[1]["eligible"] = False
    assert not summarize_paths(sweep,rows)["branch_checked"]
