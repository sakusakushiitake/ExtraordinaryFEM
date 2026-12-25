"""C4b numerical gates. Fixtures do not supply validated silane chemistry."""
from pathlib import Path
import os
import tempfile

import numpy as np
import pytest

from extraordinaryfem import Project,Result,silane as si
from extraordinaryfem.transport_data import (r1_properties,nist_records)
from extraordinaryfem.collision_data import CollisionDataset,CollisionCatalogue,BranchMap
from extraordinaryfem.chemistry import EV,ME
from extraordinaryfem.studies import variable_class
from validation.phase2b_4b1 import face_checks,energy_checks,transport_checks,native
from tests.support.r1 import r1_checks


@pytest.mark.slow
def test_hot_loop_and_sheath(tmp_path):
    d=native(tmp_path)
    assert d["allocation_count"]==0
    assert d["chemical_jacobian_error"]<1.e-12 and d["sheath_IFT_error"]<1.e-6


def test_transport():
    data=transport_checks()
    assert max(t["binary_relative_error"] for t in data["cases"])<1.e-8
    assert data["pure_limit"]<1.e-12 and data["derivative"]<1.e-7
    assert all(abs(sum(t["maxwell_stefan"]))<1.e-18 for t in data["cases"])
    assert data["cases"][0]["D_H2_over_SiH4"]!=data["cases"][-1]["D_H2_over_SiH4"]
    assert variable_class("neutral_transport")=="uncertainty"
    assert variable_class("collision_profile")=="uncertainty"


def test_ce_rejects_extrapolation():
    a=r1_properties(si.mechanism().compile())
    with pytest.raises(ValueError):a.properties(1200.,10.,[1./9]*9)
    with pytest.raises(ValueError):a.properties(300.,10.,[.1]*9)
    with pytest.raises(ValueError):a.properties(300.,10.,[1.,-.1,.1]+[0.]*6)
    with pytest.raises(ValueError):nist_records()["H2"].cp(200.)
    with pytest.raises(ValueError):a.records[-1].heat.h(300.)


def test_face_projection():
    d=face_checks()
    assert d["common"]<1.e-12 and d["jvp"]<1.e-6
    assert max(d["mass"],d["antisymmetry"])<1.e-13


def test_thermochemical_audit():
    e=energy_checks()
    assert e["complete"]["thermochemistry_complete"]
    assert len(e["complete"]["checks"])==8
    assert not e["incomplete"]["thermochemistry_complete"]
    assert e["incomplete"]["unassigned_energy_W"] is None
    assert not e["double_count"]["thermochemistry_complete"]
    assert e["double_count"]["unassigned_energy_W"]>0.
    assert max(e["cycle"],e["ledger_difference_W"],e["conversion"],e["segment_error"])<1.e-10


def test_branch_probabilities_inside_quadrature():
    net=si.mechanism().compile()
    manifest,raw=si.synthetic_dataset(True)
    digest,rows=manifest.compile(net).verify(raw)
    cat=CollisionCatalogue(manifest,rows,net)
    c=next(c for c in manifest.channels if c.id=="SiH4/3")
    _,u,sigma=next(row for row in rows if row[0]==c.id)
    totals=[]
    for T in (2.,6.):
        F=np.exp(-cat.energy/T)
        weights=np.sqrt(2*EV/ME)*F*cat.energy*(cat.energy[1]-cat.energy[0])
        base=np.interp(cat.energy,u,sigma)
        rates=[weights@b.sigma for b in cat.blocks if b.label==c.id]
        assert sum(rates)==pytest.approx(weights@base,rel=1.e-13,abs=0.)
        totals.append(rates[0]/sum(rates))
    assert totals[0]>totals[1]
    assert len({b.sigma.tobytes() for b in cat.blocks if b.kind=="ELASTIC"})==8


def test_branch_gap_and_fold():
    def f(td):
        x=np.log(td)
        if .1<x<.25:return {"status":"closure_invalid"}
        return dict(status="ok",temperature=4.+x**3-x)
    b=BranchMap(f,np.exp(np.linspace(-1.5,1.5,81)))
    assert len(b.folds)==2 and b.invalid and len(b.arcs)==4
    assert len(b.roots(4.)["candidates"])==3


@pytest.mark.slow
@pytest.mark.parametrize("external",[False,True])
def test_distinct_full_witness(external,tmp_path):
    p=Project.from_template("icp_sih4_ar").set_parameters(size=.009,neutral_transport="chapman_enskog",
                                                          collision_profile="distinct")
    home=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
    manifest,raw=si.synthetic_dataset(True)
    with tempfile.TemporaryDirectory(dir=home) as folder:
        if external:
            src=Path(folder)/"collisions.txt"
            src.write_bytes(raw)
            user=CollisionDataset.model_validate(manifest.model_dump()|dict(
                origin="user_local",source="https://example.invalid/synthetic-only"))
            p.with_collision_dataset(user,src)
        r=p.solve()
    assert r.convergence["converged"] and all(r1_checks(r).values())
    s=r.stats
    assert s["analytic_sheath"]==1. and s["c2_peak_bytes"]<=320*2**20
    assert s["momentum_residual"]<1.e-6 and s["continuity_residual"]<1.e-6
    assert s["mass_error"]<1.e-5 and s["combined_energy_error"]<1.e-3
    history=r.metadata["witness_comparisons"]
    assert {"SiH3","H"}<=set(r.metadata["active_collision_partners"])
    assert set(history[-1]["pairs"])=={"interpolation","reduction","total"}
    for row in history[-1]["pairs"].values():
        for key,v in row.items():
            assert v<=dict(mobility=.01,diffusion=.01,conductivity=.01,major=.02,trace=.05,loss=.02,growth=.01)[key]
    assert not r.metadata["thermochemistry_complete"] and r.assessment["provenance"]["data_source"]=="synthetic_demo"
    assert r.metadata["collision_manifest_sha256"]==manifest.sha256
    assert Result.load(r.save(tmp_path/"result.h5")).solution_id()==r.solution_id()
    history[-1]["pairs"]["reduction"]["loss"]=.03
    assert not r1_checks(r)["witness_pairs"]
