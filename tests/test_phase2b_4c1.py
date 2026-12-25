"""Explicit H2+ and externally pinned, non-redistributed test data."""
from pathlib import Path
import tempfile
import numpy as np
import pytest
from extraordinaryfem import Project,Result,Model,silane as si,silane_physics as ph
from extraordinaryfem.collision_registry import CollisionRegistry,Pin
from extraordinaryfem.studies import variable_class,compatible
from validation.phase2b_4c1 import setup,fixture,outside,registry_run
from tests.support.r1 import r1_checks


def project(**kw):
    return setup("A1_P50").set_parameters(size=.009,**kw)


def test_contract():
    p=Project.from_template("icp_sih4_ar")
    assert p.model.parameters.h2_plus_model=="qssa"
    assert "h2_plus_model" not in p.model.parameters.model_dump()
    with pytest.raises(ValueError):p.set_parameters(h2_plus_model="explicit")
    with pytest.raises(ValueError):project(collision_dataset_id="missing")
    with pytest.raises(ValueError):project(h2_plus_rate_scale=0.)
    assert variable_class("h2_plus_model")=="uncertainty"
    assert not compatible(project().model,setup("A1_P50","qssa").model)


def test_explicit_network():
    m=si.mechanism()
    _,lib=si.collision_library(ph.verification_network(m),None,True,physical=True)
    p=project().model.parameters
    net,events,idx=ph.compile_physical(m,lib["products"],p,lib)
    layout=si.SpeciesLayout(p)
    layout.validate(net)
    assert layout.gas[5:7]==("H2_plus","SiH3_minus")
    assert net.reactions[idx]=="impact_H2" and not any(k.startswith("qssa") for k in events)
    S=(np.array(net.plus)-net.minus).T
    assert not np.any(net.A@S) and not np.any(net.B@S)
    assert not np.any(net.z@S+net.electrode)
    assert net.electrode[net.reactions.index("wall_H2_plus")]==1
    assert events["H2_transfer_H2"]["prefactor"]==ph.KH
    assert events["H2_transfer_SiH4"]["prefactor"]==ph.KS
    assert events["mutual_H2_plus"]["source_kind"]=="sensitivity_only"
    K,info=ph.mobility(net)
    assert K.shape==(6,9) and len(info)==54
    assert all(v["source"] and v["source_kind"] in ph.KINDS for v in info.values())
    cx=info["H2_plus/H2"]
    assert 0<cx["K0_cm2_Vs"]<cx["polarization_limit"]
    assert cx["k_cx_m3_s"]==pytest.approx(6.4e-16,abs=0.)
    x=np.zeros(9);x[si.NEUTRALS.index("H2")]=1.
    np.testing.assert_allclose(ph.blanc(K,x),K[:,si.NEUTRALS.index("H2")])


@pytest.fixture(scope="module")
def discharge():
    return project().solve()


@pytest.mark.slow
def test_discharge(discharge,tmp_path):
    r=discharge
    assert r.convergence["converged"] and all(r1_checks(r).values())
    assert r.stats["charge_block_size"]==8 and r.stats["full_block_size"]==9
    m=r.metadata
    assert m["effective_parameters"]["h2_plus_model"]=="explicit"
    assert m["port_species"]["port_7"]=="Ar" and m["surface_growth_species"]["growth_10"]=="SiH3"
    assert m["formation_audit"]["qssa"]=={}
    assert m["formation_audit"]["reactions"]["wall_H2_plus"]["chemical_W"]<0
    assert m["formation_audit"]["channel_balance"]<1.e-10
    assert r.stats["element_local_error"]<1.e-5 and r.stats["H2_plus_residual"]<1.e-5
    assert r.stats["H2_plus_wall_kinetic_W"]>0
    assert m["formation_audit"]["explicit_h2"]["incident_kinetic_W"]==r.stats["H2_plus_wall_kinetic_W"]
    assert m["formation_audit"]["explicit_h2"]["wall_heat_W"] is None
    f=r.surface
    assert np.all(f["H2_plus_energy_eV"]>=f["drop"])
    a=m["r1_audit"]["h2_plus_qssa"]
    assert a["intermediate_transported"] and a["relative_balance"]<1.e-5
    assert sum(a[k] for k in ("H3_s","SiH3_plus_s","mutual_s","wall_s"))==pytest.approx(a["production_s"],rel=1.e-5)
    assert f["area"]@f["H2_plus_flux"]==pytest.approx(a["wall_s"],rel=1.e-12)
    assert "H2_plus" in r.initial_state()
    assert si.inlet_silicon(r.series)==r.metadata["ledger"]["Si"]["actual"]
    b=Result.load(r.save(tmp_path/"explicit.h5"))
    assert b.convergence["converged"] and b.solution_id()==r.solution_id()


@pytest.mark.slow
def test_fast_limit(discharge):
    a=setup("A1_P50","qssa").set_parameters(size=.009).solve()
    errors=[]
    ids=a.mesh.kernel.gas_nodes
    for ratio in (1.,10.,100.):
        r=discharge if ratio==1 else project(h2_plus_rate_scale=ratio).solve()
        assert r.convergence["converged"]
        errors.append([np.linalg.norm(r.nodes[k][ids]*(ratio if k=="H2_plus" else 1.)-a.nodes[src][ids])/
                       np.linalg.norm(a.nodes[src][ids]) for k,src in (("H2_plus","H2_plus_qssa"),
                       ("H3_plus","H3_plus"),("SiH3_plus","SiH3_plus"),("ne","ne"))]+[
                       abs(r.stats["deposition_A_min"]/a.stats["deposition_A_min"]-1)])
    assert (np.diff(errors,axis=0)<0).all(),errors


def test_pinning_and_missing(monkeypatch):
    with tempfile.TemporaryDirectory(dir=outside()) as tmp:
        home=Path(tmp)
        monkeypatch.setenv("EFEM_COLLISION_REGISTRY",str(home/"db"))
        registry=CollisionRegistry()
        with pytest.raises(ValueError,match="H2/ionization"):fixture(registry,home,"missing")
        pin=fixture(registry,home,"full")
        assert registry.lookup(pin.dataset_id,pin.version)==pin
        p=project().with_registered_collisions(pin)
        assert Pin.from_model(Model.model_validate_json(p.model.model_dump_json()).parameters)==pin
        assert home.name not in p.model.model_dump_json()
        assert registry.preflight(pin,p.model).passed
        with pytest.raises(ValueError):registry.resolve(Pin("../x","1",pin.raw_sha256,pin.normalized_sha256))
        with pytest.raises(ValueError):project().with_registered_collisions(pin).set_parameters(collision_normalized_sha256="0"*64).solve()
        source=home/"full_private.txt"
        source.write_bytes(source.read_bytes()+b" ")
        with pytest.raises(ValueError,match="SHA-256"):p.solve()
        source.unlink()
        with pytest.raises(ValueError,match="unavailable|Cannot read|outside"):p.solve()


@pytest.mark.slow
def test_registry_roundtrip(tmp_path,monkeypatch):
    with tempfile.TemporaryDirectory(dir=outside()) as tmp:
        home=Path(tmp)
        monkeypatch.setenv("EFEM_COLLISION_REGISTRY",str(home/"registry"))
        data=registry_run(tmp_path,home)
        assert data["full"]["fidelity"]=="synthetic"
        assert data["hybrid"]["fidelity"]=="hybrid_unvalidated"
        assert data["hybrid"]["electron"]=="hybrid"
        assert data["hybrid"]["coverage"]["SiH3"]["momentum"]=="explicit_proxy"
        assert data["hybrid"]["coverage"]["SiH3"]["ionization"]=="missing"
        for key in ("full","hybrid"):
            assert data[key]["study_cases"]==2 and data[key]["refinement"]["converged"]
            assert data[key]["no_export"]
    r=Result.load(tmp_path/"hybrid_0.h5")
    assert r.convergence["converged"] and r.assessment["provenance"]["data_source"]=="synthetic_demo"
    assert r.metadata["data_fidelity"]=="hybrid_unvalidated"
