import numpy as np
import pytest
from extraordinaryfem import Project,Result
from extraordinaryfem.refinement import profile_change,defaults,values,Refinement,next_mesh

def test_uniform_field_and_adaptive_metadata(tmp_path):
    p=Project.from_template("parallel_plate").set_parameters(size="10 mm")
    original=p.model.model_copy(deep=True)
    visits=[]
    r=p.solve_adaptive(levels=3,required_passes=2,store=lambda level,x:visits.append(x.mesh.digest))
    assert p.model==original and len(set(visits))==3
    assert r.convergence["mesh_converged"] and r.stats["mesh_change"]<1.e-10
    history=r.metadata["refinement"]["history"]
    assert len(history)==3 and history[2]["changes"]["stats.electric_energy"]<1.e-10
    saved=Result.load(r.export(tmp_path/"refined.h5"))
    assert saved.metadata["refinement"]==r.metadata["refinement"]

def test_grid_failure_distinct_from_algebraic_convergence():
    p=Project.from_template("coax").set_parameters(size=.008)
    r=p.solve_adaptive(levels=2,tolerance=1.e-6,metrics=["complex.s11"])
    assert r.convergence["fluid_converged"] and r.convergence["converged"]
    assert not r.convergence["mesh_converged"]
    assert r.assessment["verification"]["mesh"] == "failed"
    assert "mesh_unconverged" in r.assessment["warnings"]["numerical_invalid"]
    assert "mesh_unconverged" in r.warnings
    assert r.stats["mesh_change"]>1.e-6
    assert r.metadata["refinement"]["stop"]=="level_limit"

def test_budget_exhaustion_retains_last_result():
    p=Project.from_template("parallel_plate").set_parameters(size=.016,max_nodes=300)
    r=p.solve_adaptive(levels=3,ratio=2.)
    assert not r.convergence["mesh_converged"]
    assert r.metadata["refinement"]["stop"]=="node_limit"
    assert r.stats["electric_energy"]>0

@pytest.mark.slow
def test_mapped_transfer_and_krylov():
    p=Project.from_template()
    a=p.solve()
    assert a.stats["charge_factorizations"]<a.stats["newton_steps"]
    assert a.stats["charge_reused"]>0
    assert profile_change(a,a,"ion_flux")==0.
    keys=defaults(a)
    assert "wafer.ion_flux.cv" in keys and "profile.N_flux" in keys
    assert values(a,keys)["profile.N_flux"]==a.wafer.uniformity("N_flux")["mean"]
    opts=next_mesh(a,Refinement(model=p.model))
    assert opts["wafer_spacing"]<.001
    assert len(opts["axial_bands"])+len(opts["radial_bands"])>0
    q=Project(p.model).set_parameters(**opts)
    guess=a.initial_state(q.mesh())
    assert np.all(guess["Te"]>0) and np.all(guess["electron"]>0)
    assert len(guess["Ar_plus"])==len(q.mesh().kernel.gas_nodes)
    direct=Project(p.model).set_parameters(charge_solver="direct").solve()
    assert direct.stats["charge_factorizations"]==direct.stats["newton_steps"]
    for field in ("ne_avg","absorbed","dc_bias"):
        assert a.stats[field]==pytest.approx(direct.stats[field],rel=2.e-5)
    assert profile_change(a,direct,"ion_flux")<1.e-5

def test_bounds():
    p=Project.from_template()
    with pytest.raises(ValueError):p.set_parameters(wafer_spacing=1.e-9)
    with pytest.raises(ValueError):p.set_parameters(generator="gmsh",axial_bands=[(0,0,.0001)])
    with pytest.raises(ValueError):Project.from_template("pic_ar_20pa").solve_adaptive()
    with pytest.raises(ValueError):p.solve_adaptive(levels=2,required_passes=2)


@pytest.mark.slow
def test_reporting_both_wafer_windows():
    from extraordinaryfem import Project
    r=Project.from_template().solve()
    keys=defaults(r)
    assert "profile_full.ion_flux" in keys
    assert "wafer_full.N_flux.cv" in keys
    assert values(r,keys)["wafer_full.ion_flux.mean"]==r.wafer.uniformity(edge_exclusion=0.)["mean"]


@pytest.mark.slow
def test_mixed_factor_has_double_checked_residual():
    p=Project.from_template("swp_50ohm").set_parameters(size=.006,charge_solver="krylov")
    a=p.solve()
    assert a.convergence["converged"] and a.stats["charge_factor_precision"]==64
    b=p.set_parameters(charge_solver="mixed").solve()
    assert b.convergence["converged"]
    assert b.stats["charge_factor_precision"]==32
    assert b.stats["charge_factor_bytes"] < .56 * a.stats["charge_factor_bytes"]
    assert b.stats["charge_refined"]==b.stats["newton_steps"]
    assert profile_change(a,b,"ion_flux")<1.e-5
    assert profile_change(a,b,"N_flux")<1.e-5
    for field in ("ne_avg","absorbed","dc_bias"):
        assert b.stats[field]==pytest.approx(a.stats[field],rel=2.e-5)


@pytest.mark.slow
def test_harmonic_lift_is_bounded_and_never_final():
    p=Project.from_template("swp_300mm")
    a=p.set_parameters(rf_field_mode="exact").solve()
    b=p.set_parameters(rf_field_mode="fixed",rf_field_tolerance=.02).solve()
    assert b.convergence["converged"]
    assert a.stats["bias_field_reuse"]==0
    assert b.stats["bias_field_reuse"]>0
    assert b.stats["bias_field_solves"]<a.stats["bias_field_solves"]
    assert 0 < b.stats["bias_field_bound_max"]<=.02
    assert b.stats["bias_field_exact"]==1
    assert b.stats["bias_kirchhoff_error"]<1.e-8
    for k in ["ne_avg","dc_bias","absorbed"]:
        assert b.stats[k]==pytest.approx(a.stats[k],rel=5.e-4)
    for k in ["ion_flux","N_flux"]:
        assert profile_change(a,b,k)<5.e-4

    c=Project.from_template("swp_300mm").solve()
    assert a.convergence["converged"] and c.convergence["converged"]
    assert c.stats["bias_field_reuse"]>0
    assert 0<c.stats["bias_field_bound_max"]<=.03
    assert c.stats["bias_kirchhoff_error"]<1.e-8
    assert c.stats["bias_field_exact"]==c.stats["rf_exact_at_exit"]==1
    assert c.stats["energy_exact_at_exit"]==1
    assert c.stats["energy_early_exits"]>0
    assert 0<=c.stats["energy_early_residual_max"]<.01
    for k in ["ne_avg","dc_bias","absorbed"]:
        assert c.stats[k]==pytest.approx(a.stats[k],rel=5.e-4)
    for k in ["ion_flux","N_flux"]:
        assert profile_change(a,c,k)<5.e-4


@pytest.mark.slow
def test_explicit_zero_disables_lift():
    r=Project.from_template().set_parameters(rf_field_tolerance=0.).solve()
    assert r.convergence["converged"]
    assert r.stats["bias_field_reuse"]==r.stats["seconds_bias_lift"]==0.
