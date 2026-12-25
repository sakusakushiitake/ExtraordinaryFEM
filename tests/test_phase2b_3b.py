"""General ICP acceptance checks. No cached fields or prior results."""
import numpy as np
import pytest
from pydantic import ValidationError

from extraordinaryfem import Project
from extraordinaryfem.result import Result
from extraordinaryfem.oxygen import reduced_mobility, MOBILITY_SOURCES
from extraordinaryfem.studies import variable_class
from extraordinaryfem.studies import selectable


def model(**kw):
    return Project.from_template("icp_ar_o2").set_parameters(**kw)


@pytest.fixture(scope="module")
def discharge():
    return model().solve()


def test_contract():
    p=model()
    assert p.model.parameters.gas["O2"]==.9
    assert p.model.native()["charge_mixed"]==1.
    assert variable_class("gamma_O")=="calibration"
    assert variable_class("negative_ion_temperature")=="calibration"
    assert variable_class("gas.O2")=="operating"
    for kw in (dict(mode="swp"),dict(bias_mode="voltage"),dict(gas={"N2":.9,"O2":.1}),
               dict(gamma_O=-.1),dict(negative_ion_temperature=-1)):
        with pytest.raises(ValidationError):model(**kw)
    assert "O2" not in Project.from_template("icp_300mm").model.parameters.gas


def test_mobility():
    K=reduced_mobility()
    assert K.shape==(4,3) and np.all(K>0.)
    assert K[0,0]==pytest.approx(13.88/np.sqrt(1.664*39.948/2))
    assert np.array_equal(K[2],K[3])
    assert MOBILITY_SOURCES["neutrals"]==("Ar","O","O2")


@pytest.mark.slow
def test_steady(discharge):
    r=discharge
    assert r.assessment["converged"] and r.assessment["balances"]["passed"]
    s=r.stats
    for k,limit in dict(element_error=1.e-5,element_local_error=1.e-5,charge_error=1.e-6,
                        current_error=1.e-6,species_error=1.e-5,electron_residual=1.e-5,
                        energy_local_residual=2.e-6,em_error=1.e-6,combined_energy_error=1.e-3,
                        gas_energy_error=1.e-5,neutral_residual=1.e-5,eedf_norm_error=1.e-10,
                        moment_reconstruction_error=.01).items():
        assert abs(s[k])<limit,(k,s[k])
    assert s["eta"]==s["inductive_fraction"]==1 and s["pseudo_inverse_dt"]==0
    assert s["alpha_0"]>s["alpha_s"]>=0 and s["alpha_inventory"]>0.
    assert s["wall_O2_recombined_s"]>0 and s["cost_attachment_W"]>0.
    assert s["c2_peak_bytes"]<=320*2**20 and s["witness_checks"]>0
    assert s["charge_factor_precision"]==32 and s["charge_factorizations"]>0
    assert r.wafer.uniformity()["mean"]>0 and "gas" in r.power_ledger
    assert np.all(r.nodes["O_minus"]>=0)
    assert np.allclose(r.nodes["ion_z2_density"],sum(r.nodes[k] for k in
                        ("O_minus","O_plus","O2_plus","Ar_plus")),rtol=1.e-14)
    assert abs(s["alpha_inventory"]-s["O_minus_avg"]/s["ne_avg"])<1.e-13


@pytest.mark.slow
def test_roundtrip(discharge,tmp_path):
    r=discharge
    new=Result.load(r.save(tmp_path/"oxygen.h5")).verify()
    assert new.solution_id()==r.solution_id()
    assert new.metadata["discharge_state"]=="sustained"
    assert new.summary()["assessment"]==r.assessment
    d=new.eedf_at(.05,.08)
    assert abs(d["integral"]-1.)<1.e-10
    assert d["mean_energy_ev"]==pytest.approx(1.5*d["Te_eV"],rel=1.e-6)


@pytest.mark.slow
def test_argon_endpoint():
    r=model(**{"gas.O2":0.},gas_heat=False).solve()
    assert r.convergence["converged"]
    for name in ("O_minus","O2_plus","O_plus","O","O2","O_D","O2_a"):
        assert not r.nodes[name].any()
    assert r.stats["alpha_inventory"]==0.


def test_short_budget():
    r=model(max_iterations=1).solve()
    assert not r.convergence["converged"]
    assert r.metadata["discharge_state"]=="not_converged"
    assert not selectable(r.assessment,r.convergence) and not r.stats["reconstruction_solves"]
