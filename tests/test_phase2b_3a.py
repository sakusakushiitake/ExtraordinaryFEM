"""C3b sign, charge, energy, sheath, chemistry and cache regressions."""
import math

import numpy as np
import pytest
from extraordinaryfem.chem_model import AMU
from extraordinaryfem.oxygen import (
    mechanism, collision_manifest, classify, boundary_flux, matched_wall,
    sheath_reference, OxygenSlab, continuation)
from extraordinaryfem.local_rates import AdaptiveMomentCache
from tests.support.oxygen import (walls, transport, conservation, chemical, cache_check,
                                  quasineutral)


@pytest.fixture(scope="module")
def slab():
    return OxygenSlab()


@pytest.mark.parametrize("practical,count",[(False,8),(True,11)])
def test_oxygen_balance(practical,count):
    r=conservation(practical)
    assert len(r["species"])==count and r["electrode_channels"]>0
    assert r["elements"]==r["charge"]==r["sites"]==0
    assert all(a["original_units"] and a["applicability"] and a["source"] for a in r["sources"])
    rows=collision_manifest(practical)
    assert len(rows)==117 and len({b["collision_id"] for b in rows})==117
    attach,=[b for b in rows if not b["electron_multiplicity"]]
    assert attach["final_products"]=={"O_minus":1,"O":1}
    assert all(not b["chemical_source"] for b in rows if b["collision_id"] in ("O2/44","O2/45"))
    assert not any("O3" in a["products"] for a in r["sources"])


def test_external_wall_and_secondary():
    spec=mechanism(secondary=.05)
    net=spec.compile()
    w=net.context({},Te=4.,Tg=300.,incident={"Ar_plus":10.,"e":10.5,"O":30.})
    v=dict(zip(net.gas,w["source"]))
    assert v["O"]==-6 and v["O2"]==3
    assert v["Ar"]==10 and v["e"]==-10 and w["electrode"]==[0.]
    spec.reactions[-3].electrode=1
    with pytest.raises(ValueError,match="charge"):
        spec.compile()


@pytest.mark.slow
def test_space_charge_sg_and_jacobians(slab):
    r=transport()
    assert r["antisymmetry"]<1.e-13 and r["equilibrium"]<1.e-11
    assert r["sg_jacobian"]<1.e-6 and r["manufactured"]<1.e-9
    assert chemical(slab)["maximum"]<1.e-6


def test_multispecies_wall():
    w=walls()
    assert all(s["relative"]<1.e-8 for s in w["single"])
    assert all(s["criterion_error"]<1.e-8 and s["floating_error"]<1.e-7 for s in w["multi"].values())
    v=w["multi"]["presheath"]["velocity"]
    np.testing.assert_allclose(v/v[0],[1.,1.1,1.2],rtol=1.e-13)
    assert w["suppression"]==pytest.approx(w["suppression_reference"],rel=1.e-12)
    with pytest.raises(ValueError,match="inverse"):
        matched_wall([1.],[40*AMU],ne=1.,negative=0.,Te=3.,Tminus=.05,drop=-.1)
    for kind in ("grounded","floating_conductor","dielectric","rf_electrode"):
        assert boundary_flux(kind,"resolved_transport",density=1.,mass=40*AMU,temperature=.05,resolved=4.)==4.


@pytest.mark.parametrize("sg",[False,True])
def test_independent_inertial_sheath(sg):
    a=0.
    m=39.948*AMU
    ref=quasineutral(a,3.,.15,m,1.e16)
    assert ref["edge_drop"]==pytest.approx(3*math.log(2),rel=1.e-10)
    previous=sheath_reference(alpha=a,step_debye=.1,sg=sg)
    fine=sheath_reference(alpha=a,step_debye=.05,sg=sg)
    assert fine["floating_error"]<1.e-7
    for k in ("ion_flux","sheath_drop","wall_drop"):
        assert abs(fine[k]/previous[k]-1)<.01
        assert abs(ref[k]/fine[k]-1)<.05
    assert max(fine[k] for k in ("continuity_defect","momentum_defect","poisson_defect"))<1.e-9
    for k in ("x_curvature","x_space_charge","x_quasineutral","x_bohm"):
        assert 0<fine[k]<fine["wall_position"]
    imposed=sheath_reference(sg=sg,alpha=0.,wall_drop=14.)
    assert imposed["wall_drop"]==pytest.approx(14.,rel=1.e-10)


def test_distinct_core_and_edge():
    r=sheath_reference(alpha=2.)
    assert r["alpha_0"]==2. and 0<r["alpha_s"]<.001
    assert r["alpha_inventory"]!=r["alpha_local_avg"]
    assert 0<r["x_front"]<r["x_bohm"]


def test_slab_true_steady_and_grid(slab):
    a,b=[slab.solve(cells=i) for i in (32,64)]
    assert abs(b["x_front"]-a["x_front"])/.03<.01
    for r in (a,b):
        assert r["converged"] and r["status"]=="sustained"
        assert r["alpha_0"]>1>r["alpha_s"] and r["attachment_W_m2"]>0
        assert r["current_error"]<1.e-9 and r["wall_current_error"]<1.e-7
        assert r["pseudo_inverse_dt"]==0. and r["history_inverse_dt"][0]>0
        assert r["electron_residual"]<1.e-6 and r["species_error"]<1.e-6
        assert max(r[k] for k in ("particle_error","element_error","event_source_error"))<1.e-8
        assert r["energy_local_residual"]<2.e-6 and abs(r["total_energy_error"])<1.e-5
        assert all(np.isfinite(x).all() for x in r.values() if isinstance(x,np.ndarray))
        assert all(min(r["n"+str(i)])>=0 for i in range(5))
    assert not slab.solve(limit=1)["converged"]


@pytest.mark.slow
def test_pure_argon():
    r=OxygenSlab(x=0.).solve()
    assert r["converged"] and r["attachment_W_m2"]==0.
    assert all(not np.any(r["n"+str(i)]) for i in (2,3,4))


@pytest.mark.slow
def test_continuation_and_attachment():
    with pytest.raises(ValueError,match="eta"):
        continuation([(.5,.5)])
    r=continuation([(0.,0.),(.1,0.),(.1,.35),(.25,.7),(.5,1.)])
    assert r["converged"] and r["inputs"]["eta"]==1.
    assert all(not t["converged"] and t["status"]=="continuation" for t in r["stages"][:-1])
    assert r["attachment_W_m2"]>0 and r["pseudo_inverse_dt"]==0


def test_classification():
    assert classify(0,0,0,True)=="extinct"
    assert classify(0,1.e16,1.e16,True)=="ion_ion_afterglow"
    assert classify(0,1.e16,0,True)=="electron_depleted"
    assert classify(1.e16,1.e16,0,True)=="sustained"
    assert classify(0,0,0,False)=="not_converged"
    assert classify(0,0,0,False,False)=="closure_invalid"


def test_branch_incompatibility():
    ok=((1,-1),1,2.,5.)
    for broken in [((-1,1),1,2.,5.),((1,-1,1),2,2.,5.),((1,-1),1,3.2,5.)]:
        with pytest.raises(ValueError,match="branch_conflict"):
            AdaptiveMomentCache.check_branches([ok,broken],3.,4.)


@pytest.mark.slow
def test_cache_witness():
    r=cache_check()
    assert 1<r["witnesses"]<r["cells"] and r["expansion_max"]==0.
