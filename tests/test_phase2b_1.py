"""Analytic, conservation and frozen-state verification for C1."""
import pytest
from pydantic import ValidationError

from extraordinaryfem import Project
from extraordinaryfem.chem_model import Species, Reaction
from extraordinaryfem.collision_data import parse
from extraordinaryfem.reactor import Reactor
from validation.phase2b_1 import (compiler, snapshot, zero_d, one_d, deterministic, certification,
                                 wall_model, network, gas, event, flow_case, C)


@pytest.mark.parametrize("suite",[compiler, snapshot, zero_d, one_d])
def test_reference_cases(suite):
    checks = suite()
    assert checks
    assert not {name:c for name,c in checks.items() if not c["passed"]}


@pytest.mark.slow
def test_compiler_thread_and_hash_order():
    first,second = deterministic()
    assert first==second


@pytest.mark.slow
def test_strict_retry():
    checks,stats = certification()
    assert all(c["passed"] for c in checks.values()),stats
    assert stats[0]["energy_local_residual"]!=stats[0]["energy_inner_residual"]


def test_c1_boundaries():
    with pytest.raises(ValidationError):
        Project.from_template().set_parameters(gas={"O2":1.})
    with pytest.raises(ValidationError):
        Species(id="e",charge=1)
    with pytest.raises(ValidationError):
        Species(id="N",composition={"N":1.2})
    with pytest.raises(ValidationError):
        Reaction(id="r",reactants={"A":1.2},products={"B":1},prefactor=1,source="test")
    with pytest.raises(ValueError,match="Charged"):
        flow_case("inert",mechanism=network([gas("A",charge=-1),gas("B")],[]))
    with pytest.raises(ValueError,match="backflow"):
        flow_case("constant",inlet_mass_flow=1.e-14)
    with pytest.raises(ValueError,match="pressure"):
        Reactor(mechanism=wall_model(),density={"A":C},pressure=1.,dt=1.).solve()


def test_unknown_table_no_guess():
    data="EXCITATION\nX -> X*(A3)\n1\n-----\n1 0\n2 1e-20\n-----\n"
    assert parse(data,["X"])[0].process=="unclassified"


def test_material_mask_and_capacity():
    m=wall_model()
    m.reactions[-1].materials=("wafer",)
    assert m.compile("wall").wall({"A":C})["mass"][2]==0
    assert m.compile("wafer").wall({"A":C})["mass"][2]>0
    with pytest.raises(ValueError,match="capacity"):
        m.compile().wall({"A":C},{"ads":1.5})


def test_singular_surface_rejected():
    m=wall_model()
    m.reactions.clear()
    with pytest.raises(ValueError,match="unique"):
        m.compile().wall({"A":C})


def test_unassigned_energy_is_visible():
    m=network([gas("A",formation_ev=.1),gas("B",formation_ev=0.)],
              [event("r",{"A":1},{"B":1},1.)])
    r=Reactor(mechanism=m,density={"A":C},dt=.5).solve()
    assert r.thermo_complete and r.energy_J["volume_unassigned"]>0.
    assert r.energy_J["volume_unassigned"]==pytest.approx(-r.energy_J["required_bath"])
