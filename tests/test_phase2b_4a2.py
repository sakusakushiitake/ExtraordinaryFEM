"""C4a-2: self-consistency and witness checks use synthetic R1 data."""
from pathlib import Path
import os
import tempfile
import h5py
import numpy as np
import pytest

from extraordinaryfem import Project,Result
from extraordinaryfem import silane as si
from extraordinaryfem.collision_data import CollisionDataset
from extraordinaryfem.studies import variable_class
from tests.support.r1 import r1_checks
from extraordinaryfem.studies import selectable


def case(**options):
    return Project.from_template("icp_sih4_ar").set_parameters(size=.008,**options)


@pytest.fixture(scope="module")
def solution():
    return case().solve()


def test_catalogue():
    p=case()
    assert p.model.parameters.electron_transport=="eedf"
    assert variable_class("gas.SiH4")=="operating"
    assert variable_class("film_density")=="calibration"
    with pytest.raises(ValueError):case(bias_mode="power")
    with pytest.raises(ValueError):case(gas={"N2":.3,"SiH4":.7})
    net=si.mechanism().compile()
    assert tuple(net.gas)==("e",*si.SPECIES[1:]) and net.surface==("vacant","H_ads")
    S=(np.array(net.plus)-np.array(net.minus)).T
    assert not np.any(np.array(net.A)@S)
    assert not np.any(np.array(net.B)@S)
    assert not np.any(np.array(net.z)@S+net.electrode)


@pytest.mark.slow
def test_graded_and_steady(solution):
    r=solution
    assert r.convergence["converged"] and all(r1_checks(r).values())
    assert len(set(r.mesh.material))>=4
    ids=r.mesh.kernel.gas_nodes
    assert len(ids)<len(r.mesh.points)
    assert np.ptp(np.diff(np.unique(r.mesh.points[ids,0])))>1.e-5
    assert r.mesh.points[ids,1].min()<0.
    s=r.stats
    assert s["surface_quadrature_error"]<1.e-13
    assert s["factor_reuses"]>0 and s["stokes_reuses"]>0
    assert s["mass_error"]<1.e-5 and s["flow_update"]<1.e-6
    assert s["mass_flux_closure"]<1.e-8
    assert s["charge_factor_precision"]==32
    assert set(r.surface["patch"])=={2,3,6}
    assert np.all(r.surface["ion_energy_eV"]>=r.surface["drop"])
    assert r.assessment["provenance"]["data_source"]=="synthetic_demo" and not r.assessment["provenance"]["experimentally_validated"]
    assert r.metadata["data_fidelity"]=="synthetic"
    assert r.metadata["plasma_model"]=="CoupledDriver"
    assert r.stats["Si_utilization"]>0.
    assert {"Ar","SiH4","H2"}<=set(r.metadata["active_collision_partners"])<=set(si.NEUTRALS)
    assert r.stats["promotions"]>0
    assert len(r.metadata["moment_witness_worst"]["composition"])==9


@pytest.mark.slow
def test_certificate_invalidation(solution):
    for key in ("witness_growth_error","Si_ledger_error","neutral_residual","continuity_residual"):
        s=solution.stats
        previous=s.pop(key)
        try:assert not r1_checks(solution)[key]
        finally:s[key]=previous


@pytest.mark.slow
def test_integral_and_archive(solution,tmp_path):
    r=solution
    path=r.save(tmp_path/"deposition.h5")
    loaded=Result.load(path).verify()
    assert loaded.solution_id()==r.solution_id() and loaded.convergence["converged"]
    assert loaded.metadata["wafer_deposition"]==r.metadata["wafer_deposition"]
    np.testing.assert_array_equal(r.surface["Si_atoms_m2_s"],loaded.surface["Si_atoms_m2_s"])
    with h5py.File(path,"r+") as h:
        assert set(("surface","nodes","series","cells"))<=h.keys()
        h["surface/Si_atoms_m2_s"][0]*=2.
    corrupted=Result.load(path)
    assert corrupted.metadata["r1_audit"]["passed"] is True
    assert corrupted.verify() is corrupted
    # A caller handing a passive load straight to continuation must also be protected.
    with pytest.raises(ValueError):
        Result.load(path).initial_state()
    assert corrupted.convergence["converged"] is True
    assert corrupted.metadata["r1_audit"]["passed"] is False
    assert corrupted.assessment["balances"]["passed"] is False
    assert "post_finish_check_failed" in corrupted.assessment["warnings"]["numerical_invalid"]
    assert corrupted.solution_id()!=r.solution_id()
    with pytest.raises(ValueError):corrupted.initial_state()

@pytest.mark.slow
def test_full_local_loader():
    manifest,raw=si.synthetic_dataset()
    home=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
    with tempfile.TemporaryDirectory(dir=home) as root:
        src=Path(root)/"local.txt"
        src.write_bytes(raw)
        test=CollisionDataset.model_validate(manifest.model_dump()|
             dict(origin="user_local",source="https://example.invalid/synthetic-only"))
        from extraordinaryfem.physics_db import PhysicsDB,resolve_silane
        db=PhysicsDB(Path(root)/"store")
        pin=db.register_silane(test,src,retrieved="2020-01-01",bundled_ar=True,synthetic=True,
                                classes={c.id:"synthetic" for c in test.channels})
        assert resolve_silane(pin,db=db)[1]["sha256"]==test.sha256
        assert not (db.root/"blobs").exists()


@pytest.mark.slow
def test_argon_limit():
    r=case(**{"gas.SiH4":0.}).solve()
    assert r.convergence["converged"]
    for name in ("SiH4","SiH3_plus","SiH2_plus","H3_plus","SiH3_minus"):
        assert not np.any(r.nodes[name])
    assert r.metadata["ledger"]["Si"]["fractions"] is None
    assert not r.surface["deposition_rate"].any()


def test_budget_is_not_success():
    r=case(max_iterations=1).solve()
    assert not r.convergence["converged"] and not selectable(r.assessment,r.convergence)
    assert r.stats["reconstruction_solves"]==0.
