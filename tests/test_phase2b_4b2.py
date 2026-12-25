"""R1 explicit-H2+ model. All collision fixtures in these tests are synthetic."""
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
    return Project.from_template("icp_sih4_ar").set_parameters(size=kw.pop("size",.009),**kw)


def test_rate_conventions():
    assert ph.abstraction(300.,"arthur_miles")==pytest.approx(3.17e-19,rel=.003,abs=0)
    assert ph.abstraction(400.,"de_bleecker")==pytest.approx(1.23e-18,rel=.002,abs=0)
    assert ph.insertion(40.)==pytest.approx(2.e-16*(1.-1./1.128),rel=1.e-13,abs=0.)
    for k in ("silyl_loss","silyl_sticking","inlet_bc","deposition_wall","abstraction_rate"):
        assert variable_class(k)=="uncertainty"
    with pytest.raises(ValueError):model(silyl_sticking=.6)


def test_compile_explicit_h2_and_balance():
    p=model().model.parameters
    src=si.mechanism()
    _,lib=si.collision_library(src.compile())
    catalogue=lib.pop("products")
    net,records,j=ph.compile_physical(src,catalogue,p,lib)
    si.SpeciesLayout().validate(net)
    assert net.reactions[j]=="impact_H2" and net.gas.index("H2_plus")<net.gas.index("SiH3_minus")
    S=(np.array(net.plus)-net.minus).T
    assert not np.any(net.A@S) and not np.any(net.B@S) and not np.any(net.z@S+net.electrode)
    assert set(net.reactions)==set(records)
    for row in records.values():
        assert row["source"] and row["source_kind"] in ph.KINDS and row["uncertainty"]
        assert "temperature_K" in row and "pressure_Pa" in row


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
    assert len(data)==54 and k[0,0]==pytest.approx(1.54e-4)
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
    assert a["h2_plus_balance"]["relative_balance"]<1.e-5 and "r1_extrapolation" in r.warnings
    assert a["h2_plus_balance"]["intermediate_transported"] is True
    assert r.metadata["formation_audit"]["chemical_storage_W"]>0
    assert r.metadata["formation_audit"]["explicit_h2"]["ionization_storage_W"]>0
    assert r.metadata["thermochemistry_complete"] is False
    assert r.metadata["data_fidelity"]=="synthetic"
    assert r.assessment["provenance"]["data_source"]=="synthetic_demo" and not r.assessment["provenance"]["experimentally_validated"]
    assert r.stats["c2_peak_bytes"]<=320*2**20
    assert r.metadata["ledger"]["Si"]["eta_actual"]==pytest.approx(r.metadata["ledger"]["Si"]["eta_nominal"])
    assert compare_diffusion(r)["relative_L2"]>0
    assert observations(r)["density_ratio"]!=observations(r)["growth_ratio"]
    layout=si.SpeciesLayout()
    np.testing.assert_allclose(r.surface[layout.growth["SiH3"]],.09*r.surface["SiH3_flux"],rtol=1.e-12,atol=0.)
    a=r.series["port_"+str(layout.indices["SiH4"])]
    before=a.copy()
    try:
        a*=.1
        assert not r1_checks(r)["feed"]
    finally:a[:]=before


@pytest.mark.slow
def test_external():
    manifest,raw=si.synthetic_dataset()
    manifest=CollisionDataset.model_validate(manifest.model_dump()|dict(
        origin="user_local",source="https://example.invalid/R1-synthetic-ci"))
    base=Path(os.environ["LOCALAPPDATA"])/"Temp" if os.name=="nt" else Path("/tmp")
    with tempfile.TemporaryDirectory(dir=base) as d:
        source=Path(d)/"synthetic.txt";source.write_bytes(raw)
        with pytest.raises(ValueError,match="Register external H2\\+ data"):
            model().with_collision_dataset(manifest,source).solve()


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
    assert r.convergence["converged"] and 0<=a["eta_actual"]<=(1.+1.e-6 if fixed and wafer else 1.)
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
              "r=Project.from_template('icp_sih4_ar').set_parameters(size=.009).solve(); "
              "assert r.convergence['converged']; r.save("+repr(str(path))+")")
        subprocess.run([sys.executable,"-c",code],cwd=root,check=True,
              env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS=str(t),PYTHONHASHSEED=str(t)))
        keys.append(Result.load(path).solution_id())
    assert keys[0]==keys[1]
