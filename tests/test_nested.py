import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.refinement import integrals


def moment(r):
    gas=r.mesh.kernel.gas_nodes
    heat=r.nodes["q_mw"][gas]*r.mesh.kernel.volumes
    return np.r_[heat.sum(),heat@r.mesh.points[gas]]


def check(coarse,fine):
    # P^T preserves the integral against any linear test function.
    np.testing.assert_allclose(moment(coarse),moment(fine),rtol=3.e-11)
    np.testing.assert_allclose(moment(coarse)[0],fine.stats["absorbed"],rtol=3.e-11)
    assert coarse.stats["wave_transfer_error"]<1e-12
    assert fine.stats["absorbed"]==pytest.approx(coarse.stats["absorbed"],rel=2.e-10)
    assert coarse.stats["wave_nodes"]==len(fine.mesh.points)
    assert fine.mesh.quality["gas_volume"]==pytest.approx(coarse.mesh.quality["gas_volume"],rel=1e-12)
    assert fine.mesh.quality["quality_min"]>.01
    for r in (coarse,fine):
        _,weight=integrals(r.mesh)
        assert r.cells["q_mw"]@weight==pytest.approx(r.stats["absorbed"],rel=3.e-11)
    tri=fine.mesh.triangles
    pairs,n=np.unique(np.sort(np.vstack([tri[:,[j,(j+1)%3]] for j in range(3)]),axis=1),axis=0,return_counts=True)
    assert n.max()==2
    boundary=set(map(tuple,np.sort(fine.mesh.boundary[:,:2],axis=1)))
    assert set(map(tuple,pairs[n==1])).issubset(boundary)


@pytest.mark.parametrize("warm",[0.,3.])
def test_nested_tm_round_trip(tmp_path,warm):
    p=Project.from_template("swp_50ohm").set_parameters(mode="microwave",size=.007,wave_pressure=warm,
         wave_refinements=3,coherent=True,phase_deg=48.,microwave_frequency="2 GHz")
    x=p.mesh()
    r,z=x.points[x.kernel.gas_nodes].T
    plasma=dict(ne=3.5e16*(1.+15*z),nu=7.e7*(1.+r))
    if warm:plasma["Te"]=2.+r
    out=p.solve(fields=plasma)
    out.export(tmp_path/"one.h5")
    coarse=Result.load(tmp_path/"one.h5")
    fine=coarse.wave_solution()
    check(coarse,fine)
    g=fine.mesh.kernel.gas_nodes
    assert fine.nodes["drude_ne"][g]==pytest.approx(3.5e16*(1.+15*fine.mesh.points[g,1]))
    assert coarse.stats["wave_levels"]==3
    assert np.diff(coarse.series["wave_level_nodes"]).min()>0
    if warm:
        assert coarse.stats["wave_modulation_max"]==pytest.approx(fine.stats["wave_modulation_max"],rel=1e-10)
    response=coarse.spectrum(["2 GHz"])
    assert response["mesh_hash"]==fine.mesh.digest
    assert response["values"]["absorbed"][0]==pytest.approx(coarse.stats["absorbed"],rel=1e-10)


def test_node_limit_reported_and_replayed():
    p=Project.from_template("coax").set_parameters(wave_refinements=3,max_nodes=800)
    r=p.solve()
    assert "wave_budget" in r.warnings and 725<=r.stats["wave_nodes"]<=800
    assert r.wave_solution().stats["reflected"]==pytest.approx(r.stats["reflected"],rel=1e-10)
    with pytest.raises(ValueError):p.mesh().kernel.wave_grid([2.,3.])
    with pytest.raises(ValueError):p.mesh().kernel.wave_grid([1.,1.4])


@pytest.mark.slow
def test_stationary_heat_and_restart(tmp_path):
    path=tmp_path/"checkpoint.npz"
    p=Project.from_template("swp_50ohm").set_parameters(size=.008,wave_refinements=2,max_iterations=360)
    r=p.solve(checkpoint=path)
    assert r.convergence["converged"]
    assert r.stats["wave_levels"]==2
    check(r,r.wave_solution())
    assert set(r.series["history_wave_nodes"])==set(r.series["wave_level_nodes"])
    s=p.solve(checkpoint=path,resume=True)
    assert s.convergence["converged"]
    assert s.series["wave_marks"]==pytest.approx(r.series["wave_marks"])
    assert s.stats["absorbed"]==pytest.approx(r.stats["absorbed"],rel=.001)
    v=s.wave_solution(additional_levels=1,wave_pressure=3.)
    assert len(v.mesh.points)>r.stats["wave_nodes"]
    assert v.stats["wave_modulation_max"]>0
    assert v.metadata["frozen_wave"]["source"]["solution_id"]==s.origin()["solution_id"]


def test_pressure_priority_reconstructs_the_same_electromagnetic_mesh(tmp_path):
    from extraordinaryfem.cli import main
    from validation.phase6_resolution import compare
    p=Project.from_template("swp_50ohm").set_parameters(
        mode="microwave",size=.007,wave_pressure=3.,coherent=True,inner_power_fraction=1.)
    r,z=p.mesh().points[p.mesh().kernel.gas_nodes].T
    plasma=dict(ne=1.e16*(1.+.9*np.cos(z*30)),nu=2.e8+2.e8*r,Te=1.5+z*5.)
    start=p.solve(fields=plasma)
    assert start.stats["pressure_coarse_fraction"]>.01
    nested=p.set_parameters(wave_refinements=1,wave_pressure_levels=1).solve(fields=plasma)
    assert nested.series["wave_level_pressure_focus"].tolist()==[1.,0.]
    fine=nested.wave_solution()
    check(nested,fine)
    assert not fine.model.parameters.wave_pressure_levels
    assert compare(start,fine)["heat_l2"]>0.
    assert nested.wave_solution(wave_pressure=0.).mesh.digest==fine.mesh.digest
    assert nested.wave_solution().mesh.digest==fine.mesh.digest
    file=tmp_path/"frozen.h5"
    main(["wave",str(start.export(tmp_path/"source.h5")),"--levels","1","--pressure-levels","1","-o",str(file)])
    replay=Result.load(file)
    assert replay.mesh.digest==fine.mesh.digest
    assert replay.metadata["frozen_wave"]["history"]["wave_level_pressure_focus"]==[1.,0.]
    assert replay.stats["absorbed"]==pytest.approx(fine.stats["absorbed"],rel=1.e-9)
    with pytest.raises(ValueError,match="wave_pressure_levels"):
        start.wave_solution(wave_pressure_levels=1)
    with pytest.raises(ValueError,match="wave_pressure_levels"):
        p.set_parameters(wave_pressure=0.)


def test_pressure_refinement_without_propagating_waves_uses_general_estimator():
    p=Project.from_template("swp_50ohm").set_parameters(mode="microwave",size=.008,wave_pressure=3.,
        wave_refinements=1,ne_initial=5.e17,collision_frequency=1.e9)
    general=p.solve()
    priority=p.set_parameters(wave_pressure_levels=1).solve()
    assert general.stats["pressure_coarse_fraction"]==0.
    assert priority.series["wave_level_pressure_focus"].tolist()==[0.,0.]
    np.testing.assert_array_equal(general.series["wave_marks"],priority.series["wave_marks"])
