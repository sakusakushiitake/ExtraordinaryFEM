"""Verification of the edge Poisson, charge and trajectory operators."""
from __future__ import annotations
import json
import numpy as np
import pytest
from extraordinaryfem import _core,EdgeStudy,EdgeResult,Project
from extraordinaryfem.ions import EPS0,EV


def domain(voltage=230.,nt=1):
    r=np.linspace(0,1,30)**1.15*.21
    z=np.linspace(0,1,34)**1.3*.013
    cfg=dict(first=0,dielectric=0,phases=nt,Te=3.,frequency=13.56e6)
    data=dict(r=r,z=z,ni=np.zeros(len(z)*len(r)),ns=r*0,Ji=r*0,voltage=np.tile(voltage+0*r,nt))
    return cfg,data


def test_linear_and_uniform_ion_charge():
    cfg,d=domain()
    r,z=d["r"],d["z"]
    for ni in (0.,5.e14):
        d["ni"].fill(ni)
        result=_core.edge_field(cfg,d)
        drop=result["series"]["drop"].reshape(len(z),len(r))
        exact=230*(1.-z/z[-1])+EV*ni/(2*EPS0)*z*(z-z[-1])
        assert np.max(np.abs(drop-exact[:,None]))<1.e-9
        assert result["stats"]["poisson_defect_v"]<1.e-11


@pytest.mark.parametrize("species,mass",list(enumerate([39.948,28.0134,14.0067,56.0268,42.0201,53.9547,67.9614,79.896])))
def test_planar_energy(species,mass):
    cfg,d=domain()
    s=_core.edge_field(cfg,d)["series"]
    r0=np.linspace(0,.201,151)
    args=dict(launch=r0,r=d["r"],z=d["z"],drop=s["drop"])
    f=_core.edge_trace(cfg|dict(Ti=0,Tg=370,pressure=0,species=species,tracks=11),args)
    assert np.all(f["status"]==1)
    np.testing.assert_allclose(f["radius"],r0,atol=1.e-12)
    np.testing.assert_allclose(f["energy"],231.5,atol=1.e-9)
    expected=2*d["z"][-1]*np.sqrt(mass*1.6605390666e-27/EV)/(np.sqrt(3.)+np.sqrt(463.))
    np.testing.assert_allclose(f["time"],expected,rtol=1.e-10)
    assert np.max(f["angle"])<1.e-8
    assert len(f["lengths"])==11 and 3*sum(f["lengths"])==len(f["tracks"])


def test_constant_radial_acceleration():
    # Cartesian projection of U = V(1-z/L) + alpha r^2.
    # A positive alpha pushes the ions outward. The exact radius at
    # impact is r0 cosh(sqrt(2*alpha*q/m)*t).
    cfg,d=domain()
    r,z=d["r"],d["z"]
    alpha=2500.
    u=230*(1.-z[:,None]/z[-1])+alpha*r*r
    r0=np.linspace(.02,.08,128)
    a=_core.edge_trace(cfg|dict(Ti=0,Tg=370,pressure=0,species=0,cell_step=.1),
        dict(launch=r0,r=r,z=z,drop=u.ravel()))
    normalized_time=2*z[-1]/(np.sqrt(3)+np.sqrt(3+2*230))
    target=r0*np.cosh(np.sqrt(2*alpha)*normalized_time)
    np.testing.assert_allclose(a["radius"],target,rtol=1.e-6)
    assert np.all(a["radial_angle"]>0)
    np.testing.assert_allclose(a["energy"],231.5+alpha*(target**2-r0**2),rtol=1.e-6)


def test_charging_bdf2_gauss():
    nt=16
    cfg,d=domain(0.,nt)
    cfg.update(first=14,dielectric=5,capacitance=2.e-8)
    r,z=d["r"],d["z"]
    d["ns"].fill(1.e15)
    d["ni"].fill(1.e15)
    d["Ji"].fill(.32)
    phase=np.arange(nt)*2*np.pi/nt
    d["voltage"]=np.where(r<.08,65.+60*np.sin(phase[:,None]),20.+8*np.sin(phase[:,None])).ravel()
    raw=_core.edge_field(cfg,d)
    s=raw["series"]
    sigma=s["charge"].reshape(nt,-1)
    J=s["net_current"].reshape(nt,-1)
    recovered=(1.5*sigma-2*np.roll(sigma,1,0)+.5*np.roll(sigma,2,0))*nt*cfg["frequency"]
    np.testing.assert_allclose(recovered,J,atol=4.e-8)
    assert np.max(np.abs(J.mean(axis=0)))<4.e-8
    u=s["drop"].reshape(nt,len(z),len(r))
    # Independent balance of a surface half-cell, including radial displacement.
    i=16
    left,right=.5*(r[i]+r[i-1]),.5*(r[i]+r[i+1])
    area=.5*(right**2-left**2)
    radial=left*(u[:,0,i]-u[:,0,i-1])/(r[i]-r[i-1])+right*(u[:,0,i]-u[:,0,i+1])/(r[i+1]-r[i])
    U=u[:,0,i]
    expected=EPS0*((u[:,1,i]-U)/z[1]-.5*z[1]*radial/area)+cfg["capacitance"]*(d["voltage"].reshape(nt,-1)[:,i]-U)
    expected-=.5*z[1]*EV*1.e15*(1.-np.exp(-U/cfg["Te"]))
    np.testing.assert_allclose(sigma[:,2],expected,atol=1.e-12)
    assert raw["stats"]["poisson_defect_v"]<1.e-7


@pytest.mark.slow
def test_round_trip_guards_and_iead(tmp_path):
    r=Project.from_template("swp_50ohm").set_parameters(size=.007,powered_ring_width=.008).solve()
    kwargs=dict(ions=["Ar_plus","N2_plus"],samples=512,bins=25,phases=16,thickness="2 mm",
                axial_cells=28,radial_cells=18,guard_cells=6,backing_fraction=.4)
    y=r.edge_sheath(**kwargs)
    assert y.stats["wall_mean_residual_a_m2"]<1.e-6
    assert y.field["charge"].shape==(16,5)
    assert y.field["drop"].shape[:2]==(16,29)
    for k,a in y.collection.items():
        assert 0<a["wafer"]<1.
        assert np.isclose(sum(v for key,v in a.items() if key not in ("wafer_power_w","launched_s")),1.)
        h=y.history[k]
        count=y.profiles[k]["hits"].sum()
        assert count==np.count_nonzero(h["status"]==1)
        assert np.isclose(h["weight"][h["status"]==1].sum(),y.profiles[k]["impact_flux"]@y.profiles[k]["area"])
    e=y.iead(.1)
    assert e["effective_hits"]<=e["hits"] and np.isclose(e["probability"].sum(),1.)
    assert y.profiles["all"]["hits"].sum()==sum(y.profiles[k]["hits"].sum() for k in y.history)
    data=json.loads(y.export(tmp_path/"x.json").read_text(encoding="utf8"))
    assert data["preview"]["phase"][1]==22.5
    assert "effective_hits" in y.export(tmp_path/"x.csv").read_text("utf8")
    z=EdgeResult.load(y.export(tmp_path/"x.h5"))
    np.testing.assert_array_equal(y.field["drop"],z.field["drop"])
    np.testing.assert_array_equal(e["probability"],z.iead(.1)["probability"])
    # In the planar limit the radial gradient vanishes, including on the axis.
    x=r.edge_sheath(**(kwargs|dict(samples=0,boundary="planar")))
    assert np.max(np.ptp(x.field["drop"],axis=2))<1.e-8
    assert EdgeResult.load(x.export(tmp_path/"planar.h5")).history=={}
    with pytest.raises(ValueError):r.edge_sheath(phases=17)
    with pytest.raises(ValueError):EdgeStudy(ions=["N_plus","N_plus"])
    with pytest.raises(ValueError):EdgeStudy(density="flux",boundary="planar")


@pytest.mark.slow
def test_edge_species_coverage(tmp_path):
    r=Project.from_template("swp_50ohm").set_parameters(
        size=.007,powered_ring_width=.008,compute_device="cpu").solve()
    opts=dict(samples=128,phases=16,bins=12,axial_cells=28,radial_cells=18,guard_cells=6)
    default=r.edge_sheath(**opts)
    assert default.study.ions==["Ar_plus","N2_plus","N_plus","N4_plus","N3_plus"]
    assert not {"N4_plus","N3_plus"}.intersection(default.history)
    assert default.metadata["omitted_species"]==[]
    assert "ion_species_omitted" not in default.warnings

    # Put additional ions on the ring only to distinguish wafer and electrode rates.
    for s,scale in ((r.wafer,0.),(r.ring,.1)):
        s.data["N4_plus_flux"]=scale*s["ion_flux"]
        s.data["N4_plus_flux"][0]=0.
        s.data["ion_flux"]=s["ion_flux"]+s["N4_plus_flux"]
    y=r.edge_sheath(**opts)
    assert "N4_plus" in y.history and "ion_mix" in y.warnings
    assert y.metadata["omitted_species"]==[]
    assert EdgeResult.load(y.export(tmp_path/"cluster.h5")).metadata==y.metadata
    partial=r.edge_sheath(ions=default.study.ions[:3],**opts)
    assert "ion_species_omitted" in partial.warnings
    assert partial.metadata["omitted_species"]==["N4_plus"]
    total=sum(s["area"]@s["ion_flux"] for s in (r.wafer,r.ring))
    assert partial.metadata["omitted_flux_fraction"]==pytest.approx(
        (r.ring["area"]@r.ring["N4_plus_flux"])/total)


@pytest.mark.slow
def test_nonlinear_cylindrical_order():
    from validation.edge import manufactured
    v=[manufactured(n)["max_v"] for n in (8,16,32)]
    assert min(x/y for x,y in zip(v,v[1:]))>3.8
