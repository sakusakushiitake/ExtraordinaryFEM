"""C4a-1 prescribed-field fixtures. No licensed collision tables."""
import math
import os
import sys
import subprocess
from pathlib import Path

import numpy as np
import pytest
from extraordinaryfem.pecvd import (PECVD, PrescribedPlasma, DepositionResult, r0)
from extraordinaryfem.chem_model import Reaction
from extraordinaryfem.result import assessment
from validation.phase2b_4a1 import cases,slab,mms,sites,manifests,bad_meshes
from extraordinaryfem.studies import selectable


@pytest.fixture(scope="module")
def results():
    return {k:v.solve() for k,v in cases().items()}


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


@pytest.mark.slow
def test_material_quadrature(results):
    r=results["standard"]
    points=r.surface["points"]
    total=0.
    for k,edge in enumerate(r.mesh.boundary):
        if edge[2] not in (2,3,6):continue
        a,b=r.mesh.points[edge[:2]]
        select=points[:,1]==k
        assert select.sum()==2
        assert abs(points[select,6].sum()/(math.pi*(a[0]+b[0])*np.linalg.norm(b-a))-1)<1.e-13
        total+=np.dot(points[select,6],r.surface["Si_atoms_m2_s"][select])
    corner=np.intersect1d(*(r.projections[k]["nodes"] for k in ("side","wafer")))
    assert len(corner)==1
    rates=[r.projections[k]["deposition_rate"][r.projections[k]["nodes"]==corner[0]][0] for k in ("wafer","side")]
    assert rates[0]!=rates[1]
    assert total==pytest.approx(r.ledger["Si"]["wafer"]+r.ledger["Si"]["chamber"],rel=1.e-13)
    assert abs(r.wafer_full["area_m2"]-math.pi*.15**2)<1.e-14
    assert abs(r.wafer["area_m2"]-math.pi*.147**2)<1.e-14


@pytest.mark.slow
@pytest.mark.parametrize("key",list(cases()))
def test_conservation(results,key):
    r=results[key]
    assert r.convergence["converged"]
    assert max(r.stats[k] for k in ("momentum_residual","continuity_residual"))<1.e-6
    assert r.stats["site_error"]<1.e-11
    for e in ("Si","H","Ar","mass","charge"):
        assert r.ledger[e]["relative_error"]<1.e-8
        assert max(r.ledger[e]["interface_error"],r.ledger[e]["identity_error"])<1.e-12
    assert r.assessment["provenance"]["data_source"]=="synthetic_demo" and not r.assessment["provenance"]["experimentally_validated"]
    scale=r.raw["solver"][-1]
    n=len(r.raw["edges"])//4
    assert np.max(abs(r.raw["diffusion"].reshape(n,-1).sum(axis=1)))<scale*1.e-13
    assert np.max(abs(r.raw["mass_flux"].reshape(n,-1).sum(axis=1)-r.raw["mass_flow"][:n]))<scale*1.e-13
    assert r.nodes["Kn_gap"].min()>0 and np.isfinite(r.nodes["Kn_SiH3"]).all()


@pytest.mark.slow
def test_mass_reference(results):
    r=results["standard"]
    si=r.ledger["Si"]
    assert abs(si["nominal_limit_A_min"]/341.47-1)<1.e-4
    assert abs(si["actual_inlet"]/si["nominal"]-1)<1.e-8
    assert 0.<r.wafer_full["mean_A_min"]<=si["nominal_limit_A_min"]
    assert 0.<=si["utilization_nominal"]<=1 and si["utilization_certified"]
    assert abs(sum(si["fractions"].values())-1.)<1.e-8
    assert r.stats["outlet_kg_s"]<r.stats["inlet_kg_s"]
    assert r.metadata["carrier"]=="SiH4"
    assert results["argon_carrier"].metadata["carrier"]=="Ar"
    assert results["no_Si"].ledger["Si"]["utilization_actual"] is None
    assert results["no_Si"].wafer["cv"] is None
    assert results["transient"].ledger["Si"]["utilization_actual"] is None
    assert results["transient"].ledger["H"]["ads_storage"]!=0
    fixed=results["fixed"]
    assert fixed.ledger["Si"]["diffusive"]>0 and "feed_flux_mismatch" in fixed.warnings
    assert not selectable(fixed.assessment,fixed.convergence)


@pytest.mark.slow
def test_ion_supply(results):
    a,b,c=(results[k] for k in ("standard","balanced","external"))
    assert not a.ledger["Si"]["external_atoms_s"] and not np.any(a.raw["charged_mass_flow"])
    assert not b.ledger["Si"]["external_atoms_s"] and np.any(b.raw["charged_mass_flow"])
    assert c.ledger["Si"]["external_atoms_s"]==pytest.approx(1.e17*math.pi*.15**2,rel=1.e-13)
    assert c.ledger["Si"]["utilization_nominal"] is None and c.ledger["mass"]["electrode"]<0.
    with pytest.raises(ValueError,match="Pair"):
        PECVD(plasma=PrescribedPlasma(mode="balanced",pair={"SiH3_plus":1,"e":1})).solve()


@pytest.mark.slow
def test_heat_and_archive(results,tmp_path):
    r=results["heated"]
    assert np.ptp(r.nodes["Tg"])>0 and np.ptp(r.nodes["conductivity"])>0
    assert r.stats["gas_energy_error"]<1.e-8
    assert r.ledger["gas_heat_W"]["heater"]==pytest.approx(5.)
    assert r.ledger["gas_heat_W"]["stefan_enthalpy"]!=0.
    assert not r.metadata["thermochemistry_complete"]
    complete=r0()
    for s in complete.species:s.formation_ev=0.
    assert complete.compile().thermo_complete
    new=DepositionResult.load(r.save(tmp_path/"result.npz"))
    assert new.summary()==r.summary()
    np.testing.assert_array_equal(new.surface["coverage"],r.surface["coverage"])


def test_manifests_and_guard():
    assert all(manifests()["checks"].values())
    verdict=assessment({"converged":True},[],{},dict(data_fidelity="synthetic",experimentally_validated=True))
    assert verdict["provenance"]["data_source"]=="synthetic_demo" and not verdict["provenance"]["experimentally_validated"]


def test_mms_and_negative_meshes():
    checks=mms()
    assert max(q[0] for q in checks["errors"])<1.e-10
    assert min(checks["orders"])>=1.8
    assert all(bad_meshes())


def test_normal_limit():
    a=slab()
    assert max(a["error"],a["flow_error"])<1.e-8


@pytest.mark.slow
def test_threads():
    command=[sys.executable,"-c","from validation.phase2b_4a1 import fingerprint,cases; print(fingerprint(cases()['heated'].solve()))"]
    values=[subprocess.check_output(command,cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ,OMP_NUM_THREADS=str(nt),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(nt)))
            for nt in (1,6)]
    assert values[0]==values[1]
