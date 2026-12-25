"""C4a-1 surface chemistry, conservation and diffusion fixtures. No licensed collision tables."""
import math

import numpy as np
import pytest
from extraordinaryfem.chem_model import Reaction
from extraordinaryfem.pecvd import Feed, supply_limit
from extraordinaryfem.result import assessment
from validation.phase2b_4a1 import manifests, mms, r0, sites


def test_compilation():
    for name in ("wafer","side","window"):
        s=r0().compile(name)
        S=(np.asarray(s.plus)-np.asarray(s.minus)).T
        assert not np.any(np.asarray(s.A)@S)
        assert not np.any(np.asarray(s.z)@S+s.electrode)
        assert not np.any(np.asarray(s.B)@S)
        assert s.display_names["Si_bulk"]=="Si(b)"
    with pytest.raises(ValueError):
        Reaction(id="fake",reactants={"Ar_plus":1},products={"Ar":1},event="impact_assisted",
                 incident="Ar_plus",location="surface",external_flux=True,prefactor=1.,source="synthetic")


def test_local_coverage():
    check=sites()
    assert check["error"]<1.e-11 and check["site_error"]<1.e-11
    assert check["catalyst_consumption"]==0.


def test_dead_and_exclusive():
    m=r0()
    m.reactions=[]
    s=m.compile()
    z=s.boundary({},{"H_ads":.38})
    assert z["coverage"]==pytest.approx([.62,.38])
    assert z["diagnostics"][2:4]==[1.,1.]
    m=r0()
    collect=next(r for r in m.reactions if r.id=="collect")
    m.reactions.append(collect.model_copy(update={"id":"again"}))
    with pytest.raises(ValueError,match="probabilities"):
        m.compile().boundary({},incident={"SiH3_plus":5.e12})


def test_feed_ceiling():
    # Independent molar check of the 5 sccm, 90 % SiH4 feed (rounded 28 g/mol benchmark).
    area=math.pi*.15**2
    molar=5.e-6*.9*101325./(8.31446261815324*273.15)*.028/(2329.*area)*1.e10
    assert abs(molar/341.47-1)<1.e-4
    assert supply_limit(Feed(),r0().compile("wafer"),area,2329.)==pytest.approx(molar,rel=1.e-8)


def test_thermochemistry_complete():
    assert not r0().compile().thermo_complete
    complete=r0()
    for s in complete.species:s.formation_ev=0.
    assert complete.compile().thermo_complete


def test_manifests_and_guard():
    assert all(manifests()["checks"].values())
    verdict=assessment({"converged":True},[],{},dict(data_fidelity="synthetic",experimentally_validated=True))
    assert verdict["provenance"]["data_source"]=="synthetic_demo" and not verdict["provenance"]["experimentally_validated"]


def test_mms():
    checks=mms()
    assert max(q[0] for q in checks["errors"])<1.e-10
    assert min(checks["orders"])>=1.8
