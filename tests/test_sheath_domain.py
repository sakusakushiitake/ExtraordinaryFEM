from __future__ import annotations
import numpy as np
import pytest
from extraordinaryfem import Project,Result

def test_mapped_displaced_layer():
    p=Project.from_template().set_parameters(sheath_height="18 mm")
    m=p.mesh()
    assert m.quality["gas_volume"]==pytest.approx(np.pi*(.235**2*.13-.15**2*.018))
    for tag,z in ((12,.018),(2,0.)):
        nodes=np.unique(m.boundary[m.boundary[:,2]==tag,:2])
        assert len(nodes)>10
        np.testing.assert_allclose(m.points[nodes,1],z,atol=1e-10)
    assert not set(m.kernel.gas_nodes).intersection(nodes[:-1])
    with pytest.raises(ValueError):p.set_parameters(sheath_height="130 mm")
    with pytest.raises(ValueError):p.set_parameters(sheath_material=1)

@pytest.mark.slow
def test_moving_match_and_continuation(tmp_path):
    p=Project.from_template().set_parameters(sheath_model="periodic_ions",sheath_domain="mean")
    checkpoint=tmp_path/"cp.npz"
    a=p.solve(checkpoint=checkpoint)
    assert a.convergence["converged"] and a.convergence["sheath_domain_converged"]
    assert a.stats["sheath_domain_error"]<p.model.parameters.sheath_tolerance
    assert a.model.geometry.sheath_height==pytest.approx(a.stats["sheath_width"],rel=.01)
    assert p.model.geometry.sheath_height==0
    assert abs(a.stats["N_balance_error"])<.01
    assert abs(a.stats["em_error"])<.005
    assert a.wafer.uniformity("N_recombined",edge_exclusion=0.)["integral"]==pytest.approx(a.stats["N_wafer_loss_s"],rel=1.e-10)
    assert len(a.metadata["sheath_domain"]["history"])>=2
    f=tmp_path/"d.h5";a.export(f)
    b=Result.load(f)
    assert b.stats["sheath_height"]==a.stats["sheath_height"]
    assert len(b.ion_impacts(samples=32))>0
    c=p.solve(checkpoint=checkpoint,resume=True)
    assert c.convergence["converged"]
    assert c.stats["dc_bias"]==pytest.approx(a.stats["dc_bias"],rel=.015)

@pytest.mark.slow
def test_domain_limit_not_silent():
    p=Project.from_template().set_parameters(sheath_domain="maximum",sheath_iterations=2)
    r=p.solve()
    assert not r.convergence["converged"] and r.convergence["fluid_converged"]
    assert "sheath_iteration" in r.warnings


@pytest.mark.slow
def test_powered_ring_weight_and_transport(tmp_path):
    import csv
    p=Project.from_template().set_parameters(powered_ring_width="10 mm",sheath_height="12 mm",size="7 mm")
    r=p.solve()
    assert r.convergence["converged"] and abs(r.stats["N_balance_error"])<.01
    assert r.wafer["r"][-1]==r.ring["r"][0]==pytest.approx(.15)
    assert r.ring["r"][-1]==pytest.approx(.16)
    assert r.wafer["area"].sum()==pytest.approx(np.pi*.15**2)
    assert r.ring["area"].sum()==pytest.approx(np.pi*(.16**2-.15**2))
    for surface,name in [(r.wafer,"wafer"),(r.ring,"ring")]:
        assert surface.uniformity("N_recombined",0.)["integral"]==pytest.approx(r.stats["N_"+name+"_loss_s"],rel=1.e-8)
        assert surface.uniformity("ion_flux",0.)["integral"]==pytest.approx(r.stats[name+"_ions_s"],rel=1.e-8)
    assert 0.<r.stats["ring_ion_fraction"]<1.
    assert r.stats["N_powered_loss_s"]==pytest.approx(r.stats["N_ring_loss_s"]+r.stats["N_wafer_loss_s"])
    r.export(tmp_path/"r.h5")
    again=Result.load(tmp_path/"r.h5")
    assert again.ring.summary()==r.ring.summary()
    assert again.stats==r.stats
    assert len(again.ion_impacts(samples=32))>0
    again.export(tmp_path/"r.csv")
    with (tmp_path/"r.csv").open(encoding="utf-8-sig") as f:
        assert {line["surface"] for line in csv.DictReader(f)}=={"wafer","ring"}
    with pytest.raises(ValueError):p.set_parameters(powered_ring_width="50 mm")
