"""TM power, state persistence and the numerical-only R1 contract."""
import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.launcher import _project
from extraordinaryfem.wave_study import describe


@pytest.mark.parametrize("template", ["swp_sih4_ar", "swp_he", "swp_he_n2", "swp_he_o2", "swp_ar_o2",
                                     "swp_he_h2", "swp_ar_h2", "swp_50ohm"])
def test_launcher_prescribed_load(template):
    source = Project.from_template(template).model
    frozen = _project(source)
    p = frozen.parameters
    assert p.mode == "microwave" and p.ne_initial == 0. and p.rate_cache == "off"
    assert p.bias_mode == "off" and p.gas == source.parameters.gas
    assert source.parameters.mode == "swp" and source.parameters.ne_initial > 0.


def test_r1_driver_contract():
    project = Project.from_template("swp_sih4_ar")
    p = project.model.parameters
    assert p.mode == "swp" and p.microwave_frequency == 915e6
    assert p.h2_plus_model == "explicit" and p.chemistry_profile == "r1_physical"
    assert Project(project.model).set_parameters(**{"gas.SiH4": .2}).model.parameters.gas == {"Ar": .8, "SiH4": .2}
    for kw in (dict(bias_mode="power"), dict(wave_refinements=1), dict(energy_cells=600),
               dict(secondary_emission=.01), dict(wave_response="nonlinear"), dict(mode="icp"),
               dict(mode="microwave"), dict(gas={"SiH4": .1, "He": .9})):
        with pytest.raises(ValueError):
            Project(project.model).set_parameters(**kw)


@pytest.mark.slow
def test_silane_swp_and_restart(tmp_path):
    r = Project.from_template("swp_sih4_ar").solve()
    assert r.metadata["general_drive"] == "tm" and not r.metadata["deposition_prediction"]
    assert {"synthetic_plasma", "silane_swp"} <= set(r.warnings)
    assert r.stats["tm_fraction"] == 1. and r.stats["pseudo_inverse_dt"] == 0.
    assert r.stats["absorbed"] == pytest.approx(100., rel=1e-10)
    assert r.stats["incident"] > 100. and r.stats["reflected"] > 0.
    assert max(abs(r.stats[k]) for k in ("combined_energy_error", "element_error", "element_local_error")) < 1.e-5
    assert r.stats["H2_plus_avg"] > 0. and r.stats["SiH4_avg"] > 0.
    loaded = Result.load(r.export(tmp_path/"silane.h5"))
    assert loaded.solution_id() == r.solution_id()
    for state in (r, loaded):
        a = state.assessment
        assert a["numerical_certified"] and a["element_balance_passed"] and a["conservation_passed"], a
        assert a["research_only"] and not a["design_eligible"] and not a["recommendation_eligible"]
        assert not a["operating_point_valid"] and not a["experimentally_validated"]
        assert state.metadata["electron_collision_fidelity"] == "synthetic"
        diagnostics = describe(state)
        assert all(diagnostics["values"][k] > 0 for k in ("SiH3_flux", "H_flux", "ion_flux"))
    with pytest.raises(ValueError, match="collision manifest"):
        loaded.eedf_at(.04, .05)
    wave = loaded.wave_solution(microwave_power=r.stats["incident"], microwave_reference="incident")
    assert wave.assessment["conservation_passed"] and wave.assessment["research_only"]
    assert wave.stats["absorbed"] == pytest.approx(100., rel=1.e-8)
    assert "SiH4" not in wave.nodes
    np.testing.assert_allclose(wave.nodes["q_mw"], r.nodes["q_mw"], rtol=1.e-7, atol=1.e-6)
    assert Result.load(wave.export(tmp_path/"wave.h5")).assessment["research_only"]
    kinetic = loaded.wave_solution(wave_pressure=3., pressure_poles=4)
    assert "kinetic_pressure" in kinetic.warnings and kinetic.stats["phase_mixing_W"] > 0.
    assert not kinetic.assessment["design_eligible"]
    refined = loaded.wave_solution(wave_pressure=3., additional_levels=1, wave_pressure_levels=1)
    assert len(refined.mesh.points) > len(loaded.mesh.points)
    assert refined.model.parameters.wave_refinements == refined.model.parameters.wave_pressure_levels == 0
    assert refined.metadata["frozen_wave"]["wave_pressure_levels"] == 1
    assert not refined.assessment["recommendation_eligible"]
    assert r.model.parameters.wave_pressure == 0
    with pytest.raises(ValueError, match="same charge layout"):
        Project(r.model).set_parameters(h2_plus_model="qssa").solve(initial=loaded)
