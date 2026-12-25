"""Synthetic R1 sensitivities and numerical certification. No experimental claims."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from extraordinaryfem import Project,Result,silane as si,silane_physics as ph
from extraordinaryfem.studies import variable_class
from validation.phase2b_4c2 import ms_checks,PRECISE,MS
from tests.support.r1 import r1_checks


def project(**kw):
    return Project.from_template("icp_sih4_ar").set_parameters(**(
        dict(size=.009,chemistry_profile="r1_physical",h2_plus_model="explicit",max_iterations=640)|kw))


@pytest.fixture(scope="module")
def baseline():
    r=project().solve()
    assert r.convergence["converged"]
    return r


def certified(r):
    assert r.convergence["converged"],r.assessment
    assert all(r1_checks(r).values())
    assert r.assessment["provenance"]["data_source"]=="synthetic_demo"
    for key in ("mass_error","element_error","element_local_error","mass_flux_closure"):
        assert abs(r.stats[key])<1.e-5
    assert abs(r.stats["combined_energy_error"])<1.e-3
    assert r.stats["c2_peak_bytes"]<=320*2**20


@pytest.mark.slow
@pytest.mark.parametrize("branch",["coverage_split","all_abstraction","all_recombination"])
def test_branch(baseline,branch):
    for theta in (0.,.2,1.):
        d=ph.surface_split(.09,.26,theta,branch=branch)
        assert d["incorporation"]==.09 and d["reflection"]==.74
        assert d["abstraction"]+d["other_loss"]==pytest.approx(.17)
    r=baseline if branch=="coverage_split" else project(silyl_non_growth_branch=branch).solve()
    certified(r)
    d=r.metadata["extent_mol_s"]
    f=r.surface;w=f["area"]*f["SiH3_flux"]/6.02214076e23
    assert d["grow_SiH3"]==pytest.approx(.09*sum(w),rel=1.e-10,abs=0.)
    assert d["abstract_wall"]+2*d["pair_wall"]==pytest.approx(.17*sum(w),rel=1.e-10,abs=0.)
    if branch=="all_abstraction":assert d["pair_wall"]==0
    if branch=="all_recombination":assert d["abstract_wall"]==0
    h=r.metadata["r1_audit"]["higher_silane"]
    assert h["disilane_balance_relative"]<1.e-5 and h["electron_ionization_s"] is None
    assert h["omitted_Si2H5_s"]>0 and h["omitted_Si3H8_s"]>0
    assert r.metadata["effective_parameters"]["silyl_non_growth_branch"]==branch


def test_contract():
    for key in ("film_hydrogen_fraction","silyl_non_growth_branch","electron_heat_fraction",
                "slip_length_mfp","temperature_jump_mfp","hydrogenated_density"):
        assert variable_class(key)=="uncertainty"
    for kw in (dict(film_hydrogen_fraction=.1),dict(hydrogenated_density=2200.),
               dict(film_hydrogen_fraction=.51,hydrogenated_density=2200.),
               dict(electron_heat_fraction=1.1),dict(gas_heat=False,temperature_jump_mfp=1.)):
        with pytest.raises(ValueError):project(**kw)
    with pytest.raises(ValueError):Project.from_template("icp_sih4_ar").set_parameters(neutral_transport=MS)


@pytest.mark.slow
def test_film(baseline,tmp_path):
    r=project(film_hydrogen_fraction=.1,hydrogenated_density=2200.).solve()
    certified(r)
    f=r.surface
    assert "a_Si_H_rate" not in baseline.surface
    np.testing.assert_allclose(f["H_film_atoms_m2_s"],f["Si_atoms_m2_s"]/9.,rtol=1.e-12,atol=0.)
    np.testing.assert_allclose(f["a_Si_H_rate"],f["deposition_rate"]*(28.+1.008/9.)/28.*2329./2200.,rtol=1.e-12)
    for key in ("wafer","chamber"):
        assert r.metadata["ledger"]["H"][key]==pytest.approx(r.metadata["ledger"]["Si"][key]/9.,rel=1.e-11)
    assert r.stats["a_Si_H_A_min"]>r.stats["deposition_A_min"]
    assert Result.load(r.save(tmp_path/"film.h5")).convergence["converged"]
    f["H_film_atoms_m2_s"][0]*=2.
    assert not r1_checks(r)["film_atoms"]


def test_ms_face():
    d=ms_checks()
    assert d["relative"]<1.e-12 and d["derivative"]<1.e-6
    assert d["common"]<1.e-12 and d["mass"]<1.e-13 and d["antisymmetry"]<1.e-13
    assert d["pure"]==d["absent"]==0. and d["binary"]<1.e-13


@pytest.mark.slow
def test_ms_coupled(baseline):
    r=project(neutral_transport=MS).solve()
    certified(r)
    assert r.metadata["effective_parameters"]["internal_SG"]=="MS_with_SG_preconditioner"
    assert not np.array_equal(r.nodes["H2"],baseline.nodes["H2"])
    v=r.series
    assert max(abs(sum(v[k] for k in r.metadata["link_species"])+v["link_charged"]-v["link_mass"]))<1.e-15
    for k in si.NEUTRALS:assert min(r.nodes[k])>=0.


@pytest.mark.slow
def test_thermal_bounds_and_jump(baseline):
    hot=project(electron_heat_fraction=1.).solve()
    slip=project(slip_length_mfp=1.,temperature_jump_mfp=1.).solve()
    for r in (hot,slip):
        certified(r)
        assert r.stats["Tg_max"]>baseline.stats["Tg_max"]
    assert "electronic_to_gas_W" not in baseline.stats
    assert hot.stats["electronic_to_gas_W"]==pytest.approx(hot.stats["unassigned_energy_W"],rel=1.e-11)
    assert not hot.metadata["thermochemistry_complete"]
    assert not np.array_equal(slip.nodes["velocity_r"],baseline.nodes["velocity_r"])


@pytest.mark.slow
def test_pressure_and_transfer(baseline):
    warm=project(pressure=10.,anderson=2,r1_linear_tolerance=1.e-7).solve(initial=baseline)
    certified(warm)
    assert warm.stats["Kn_gap_max"]<baseline.stats["Kn_gap_max"]
    a,b=[project(size=.006,charge_solver=solver,**PRECISE).solve(initial=baseline) for solver in ("mixed","krylov")]
    for r in (a,b):
        certified(r)
        assert r.metadata["effective_initial"]=="continuation"
    assert a.metadata["effective_initial_hash"]==b.metadata["effective_initial_hash"]
    assert abs(a.stats["deposition_A_min"]/b.stats["deposition_A_min"]-1)<1.e-10


@pytest.mark.slow
def test_extended_field_grid(baseline):
    assert variable_class("r1_min_field_td")=="numerical"
    for key in (960,1920):
        p=project(energy_cells=key,r1_min_field_td=.05)
        assert p.model.parameters.energy_cells==key
    assert variable_class("r1_signed_potential")=="numerical"
    p=project(energy_cells=960,r1_min_field_td=.05,r1_signed_potential=True)
    assert p.model.native()["r1_signed_potential"]==1.
    r=p.solve(initial=baseline)
    certified(r)
    assert len(r.series["energy_ev"])==960
    assert r.metadata["effective_parameters"]["field_scan_Td"][0]==.05
    r.surface["drop"][0]=-1.e-12
    assert not r1_checks(r)["sheath_domain"]
    with pytest.raises(ValueError):project(energy_cells=960,h2_plus_model="qssa")


@pytest.mark.slow
def test_reproducibility(tmp_path):
    ids=[]
    for t in (1,6):
        name=tmp_path/f"ms{t}.h5"
        code=("from extraordinaryfem import Project; r=Project.from_template('icp_sih4_ar').set_parameters("
              "size=.009,chemistry_profile='r1_physical',h2_plus_model='explicit',neutral_transport='maxwell_stefan').solve(); "
              "assert r.convergence['converged']; r.save("+repr(str(name))+")")
        subprocess.run([sys.executable,"-c",code],cwd=Path(__file__).resolve().parents[1],check=True,
            env=dict(os.environ,OMP_NUM_THREADS=str(t),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(t)))
        ids.append(Result.load(name).solution_id())
    assert ids[0]==ids[1]
