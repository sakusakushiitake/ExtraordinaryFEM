from types import SimpleNamespace

import pytest
from extraordinaryfem import Project
from tests.support.phase1 import compare


@pytest.mark.parametrize("errors", [
    # First apparent match fails its strict check. Do not accept it.
    [.002, .03, .001],
    # The second estimate worsens. Retry at the same height, strictly.
    [.2, .3, .001],
])
def test_sheath_requires_strict_confirmation(monkeypatch, errors):
    case = Project.from_template("swp_915_ring").set_parameters(sheath_height=.01)
    visits = []

    def step(self, **kwargs):
        h = self.model.geometry.sheath_height
        width = h*(1-errors[len(visits)])
        visits.append((h, self.model.parameters.tolerance))
        return SimpleNamespace(stats=dict(sheath_width=width, iterations=1),
                               metadata={}, convergence=dict(converged=True, extinct=False),
                               mesh=SimpleNamespace(quality=dict(nodes=3)), series={})

    monkeypatch.setattr(Project, "_single", step)
    from extraordinaryfem.sheath_domain import solve
    result = solve(case)
    assert result.stats["sheath_domain_converged"]
    assert len(visits) == 3
    i = 0 if errors[0] < .004 else 1
    assert visits[i][0] == visits[i+1][0]
    assert visits[i][1] > visits[i+1][1] == visits[-1][1] == case.model.parameters.tolerance


# A self-contained reference sample with the fields the Phase 1 gate reads.
REFERENCE = dict(
    physics=dict(absorbed=480., reflected=20., ne_avg=8.e16, Te_volume_average=1.9, dc_bias=-35.,
                 ion_flux_mean=4.e19, N_flux_mean=6.e19, ion_flux_cv=.05, N_flux_cv=.07,
                 element_error=1.e-6, element_local_error=2.e-6, energy_error=-3.e-6,
                 gas_energy_error=4.e-6, particle_error=-5.e-6, residual=1.e-4),
    convergence=dict(converged=True, extinct=False), rates_sha256="ab"*32,
    tolerance=.00015, final_tolerance=.00015, bias_field_exact=1, exact_steps=[])


def test_phase1_gate_requires_all_steps_and_full_wafer():
    reference = REFERENCE
    sample = dict(reference, tolerance=.00015, final_tolerance=.00015,
                  physics=reference["physics"].copy(), bias_field_exact=1,
                  exact_steps=[{"rf_exact_at_exit": 1}, {"rf_exact_at_exit": 1}])
    assert compare(sample, reference)["passed"]
    sample["exact_steps"][0]["rf_exact_at_exit"] = 0
    assert not compare(sample, reference)["passed"]
    sample["exact_steps"][0]["rf_exact_at_exit"] = 1
    sample["physics"]["ion_flux_cv"] += .00101
    assert not compare(sample, reference)["passed"]
