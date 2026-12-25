"""R1 physical profile. All collision fixtures in these tests are synthetic."""
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from extraordinaryfem import Project, Result, silane as si, silane_physics as ph
from extraordinaryfem.collision_data import CollisionDataset
from extraordinaryfem.chem_model import Chemistry,Reaction,Species
from extraordinaryfem.reactor import Reactor,Flow1D
from extraordinaryfem.studies import variable_class
from validation.phase2b_4b2 import observations,compare_diffusion
from tests.support.r1 import r1_checks
from extraordinaryfem.studies import selectable


def model(**kw):
    return Project.from_template("icp_sih4_ar").set_parameters(size=kw.pop("size",.009),chemistry_profile="r1_physical",**kw)


def test_rate_conventions():
    assert ph.abstraction(300.,"arthur_miles")==pytest.approx(3.17e-19,rel=.003,abs=0)
    assert ph.abstraction(400.,"de_bleecker")==pytest.approx(1.23e-18,rel=.002,abs=0)
    assert ph.insertion(40.)==pytest.approx(2.e-16*(1.-1./1.128),rel=1.e-13,abs=0.)
    for k in ("chemistry_profile","silyl_loss","silyl_sticking","inlet_bc","deposition_wall","abstraction_rate"):
        assert variable_class(k)=="uncertainty"
    with pytest.raises(ValueError):model(silyl_sticking=.6)
    with pytest.raises(ValueError):Project.from_template().set_parameters(chemistry_profile="r1_physical")


def test_compile_qssa_and_balance():
    p=model().model.parameters
    src=si.mechanism()
    _,lib=si.collision_library(ph.verification_network(src),None,True,physical=True)
    net,records,j=ph.compile_physical(src,lib["products"],p,lib)
    assert "H2_plus" not in net.gas and net.reactions[j:j+2]==["qssa_H2","qssa_SiH4"]
    S=(np.array(net.plus)-net.minus).T
    assert not np.any(net.A@S) and not np.any(net.B@S) and not np.any(net.z@S+net.electrode)
    assert set(net.reactions)==set(records)
    for row in records.values():
        assert row["source"] and row["source_kind"] in ph.KINDS and row["uncertainty"]
        assert "temperature_K" in row and "pressure_Pa" in row
    n,a,b=ph.qssa_rates(np.array([1.e21,0.]),np.array([1.e20,1.e21]),np.array([2.e19,0.]))
    assert (a+b)==pytest.approx([2.e19,0.],rel=1.e-14)
    assert n[1]==0 and b[0]>0
    with pytest.raises(ValueError):ph.qssa_rates(0.,0.,10.)


def test_0d_1d():
    # Isolate the elementary H abstraction inside the frozen C1 transport oracle.
    net=Chemistry(elements={"H":1.008,"Si":28.},species=[
        Species(id=k,composition=v,diffusion=.5) for k,v in
        (("H",dict(H=1)),("SiH4",dict(H=4,Si=1)),("H2",dict(H=2)),("SiH3",dict(H=3,Si=1)))],
        reactions=[Reaction(id="abs",reactants=dict(H=1,SiH4=1),products=dict(SiH3=1,H2=1),
                            prefactor=ph.abstraction(300,"arthur_miles"),source=ph.AM)])
    r=Reactor(mechanism=net,density={"H":1.e18,"SiH4":1.e20},dt=.001).solve()
    assert max(map(abs,r.invariants.values()))<1.e-12 and r.density["H2"]>0
    t=Flow1D(mechanism=net,geometry="axial",length=.01,cells=12,area=.01,pressure=6.6661,
         inlet={"H":.01,"SiH4":.99},inlet_mass_flow=1.e-7,viscosity=2.e-5,cross_section=3.e-19,gap=.1).solve()
    assert t.residual<1.e-8 and t.fractions["SiH3"][-1]>0
    assert t.mass_flow[-1]==pytest.approx(t.mass_flow[0],rel=1.e-10,abs=0.)


def test_s_beta_and_blanc():
    for theta in (0.,.15,1.):
        d=ph.surface_split(.09,.26,theta)
        assert d["incorporation"]==.09 and sum(d.values())==pytest.approx(1.)
        assert d["abstraction"]+d["other_loss"]==pytest.approx(.17)
    with pytest.raises(ValueError):ph.surface_split(.09,.26,.5,vacancy_factor=True)
    k,data=ph.mobility(si.mechanism().compile())
    assert len(data)==45 and k[0,0]==pytest.approx(1.54e-4)
    assert data["H3_plus/SiH4"]["alpha_A3"]==4.777
    assert ph.blanc(k,[.2,0,.8]+[0]*6)==pytest.approx(1/(.2/k[:,0]+.8/k[:,2]))


@pytest.fixture(scope="module")
def physical():
    return model().solve()


@pytest.mark.slow
def test_2d_silane(physical):
    r=physical
    assert r.convergence["converged"] and all(r1_checks(r).values())
    a=r.metadata["r1_audit"]
    assert a["h2_plus_qssa"]["relative_balance"]<1.e-10 and "r1_extrapolation" in r.warnings
    assert r.metadata["formation_audit"]["chemical_storage_W"]>0
    assert all(abs(d["residual_J_mol"])<1.e-9 for d in r.metadata["formation_audit"]["qssa"].values())
    assert r.metadata["thermochemistry_complete"] is False
    assert r.metadata["data_fidelity"]=="synthetic"
    assert r.assessment["provenance"]["data_source"]=="synthetic_demo" and not r.assessment["provenance"]["experimentally_validated"]
    assert r.stats["c2_peak_bytes"]<=320*2**20
    assert r.metadata["ledger"]["Si"]["eta_actual"]==pytest.approx(r.metadata["ledger"]["Si"]["eta_nominal"])
    assert compare_diffusion(r)["relative_L2"]>0
    assert observations(r)["density_ratio"]!=observations(r)["growth_ratio"]
    np.testing.assert_allclose(r.surface["growth_9"],.09*r.surface["SiH3_flux"],rtol=1.e-12,atol=0.)
    a=r.series["port_8"]
    before=a.copy()
    try:
        a*=.1
        assert not r1_checks(r)["feed"]
    finally:a[:]=before


@pytest.mark.slow
def test_external(physical,tmp_path):
    manifest,raw=si.synthetic_dataset(True,qssa=True)
    manifest=CollisionDataset.model_validate(manifest.model_dump()|dict(
        origin="user_local",source="https://example.invalid/R1-synthetic-ci"))
    base=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
    with tempfile.TemporaryDirectory(dir=base) as d:
        source=Path(d)/"synthetic.txt";source.write_bytes(raw)
        other=model().with_collision_dataset(manifest,source).solve()
    assert other.metadata["collision_library"]["origin"]=="user_local"
    assert other.metadata["collision_manifest_sha256"]==manifest.sha256
    dest=other.save(tmp_path/"local.h5")
    assert raw[:100] not in dest.read_bytes()
    back=Result.load(dest)
    assert back.convergence["converged"] and back.solution_id()==physical.solution_id()
    assert not selectable(back.assessment,back.convergence)


@pytest.mark.slow
@pytest.mark.parametrize("fixed,wafer",[(False,True),(True,False),(True,True)])
def test_boundary_matrix(fixed,wafer):
    # Fixed inlet is a comparison experiment with an explicit reverse reservoir.
    r=model(inlet_bc="fixed_mole_fraction" if fixed else "total_species_flux",
            outlet_backflow_policy="inert_reservoir" if fixed else "reject",
            deposition_wall="wafer_only" if wafer else "wafer_and_chamber",
            size=.005).solve()
    a=r.metadata["ledger"]["Si"]
    assert a["actual"]==si.inlet_silicon(r.series)
    assert r.convergence["converged"] and 0<=a["eta_actual"]<=1
    if wafer:assert a["chamber"]==0
    if fixed:
        assert "feed_flux_mismatch" in r.warnings and a["eta_nominal"]>1
        assert not selectable(r.assessment,r.convergence) and not r.assessment["provenance"]["experimentally_validated"]
    else:assert abs(a["actual"]/a["nominal"]-1)<1.e-8


@pytest.mark.slow
def test_threads(tmp_path):
    root=Path(__file__).resolve().parents[1]
    # Separate interpreter processes, no shared cache.
    import subprocess,sys
    keys=[]
    for t in (1,6):
        path=tmp_path/f"r{t}.h5"
        code=("from extraordinaryfem import Project; "
              "r=Project.from_template('icp_sih4_ar').set_parameters(size=.009,chemistry_profile='r1_physical').solve(); "
              "assert r.convergence['converged']; r.save("+repr(str(path))+")")
        subprocess.run([sys.executable,"-c",code],cwd=root,check=True,
              env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS=str(t),PYTHONHASHSEED=str(t)))
        keys.append(Result.load(path).solution_id())
    assert keys[0]==keys[1]
