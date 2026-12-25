"""Frozen-EEDF N-H chemistry and coupled site inventories without fitted outputs."""
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from extraordinaryfem import AmmoniaExposure,ElectronMixture,MixtureStudy
from extraordinaryfem.ammonia import mechanism
from extraordinaryfem.cli import main
from extraordinaryfem.mixtures import PINS,data_directory
from extraordinaryfem.chem_model import Species,Chemistry,Reaction
from extraordinaryfem.reactor import Reactor


ROOT=Path(__file__).resolve().parents[1]
EXAMPLE=ROOT/"examples/ammonia.json"
available=pytest.mark.skipif(not all((Path(data_directory())/f).is_file() for f in PINS
                                    if f.startswith(("NH3_","H2_"))),reason="External N-H collisions unavailable")


def test_ammonia_and_site_controls():
    for option in (dict(duration_s=0.),dict(steps=1),dict(sites_m2=1.e19),dict(area_per_volume=1.),
                   dict(initial_coverage={"N":.1}),dict(initial_coverage={"H":.8,"N":.3},
                       area_per_volume=1.,sites_m2=1.e18),dict(dissociation_yield=1.01)):
        with pytest.raises(ValidationError):AmmoniaExposure(**option)
    for gas in ({"He":.5,"NH3":.5},{"N2":1.},{"H2":.5,"Ar":.5}):
        with pytest.raises(ValidationError):MixtureStudy(gas=gas,mode="ammonia")
    with pytest.raises(ValidationError):MixtureStudy(gas={"NH3":1.},mode="swarm",exposure={})


def test_small_surface_increment_does_not_disappear():
    # A multispecies wall with one initially empty, rarely populated adsorbate.
    # Per-step changes smaller than 1e-12 of all sites must still accumulate.
    species=[Species(id=k,composition={k:1}) for k in ("H","N")]
    species.append(Species(id="vacant",phase="surface",occupancy={"s":1}))
    events=[]
    for name in ("H","N"):
        ads=name+"_s"
        species.append(Species(id=ads,composition={name:1},phase="surface",occupancy={"s":1}))
        events.append(Reaction(id="stick_"+name,reactants={name:1,"vacant":1},products={ads:1},
                               prefactor=1.,location="surface",incident=name,source="unit test"))
    net=Chemistry(elements={"N":14.0067,"H":1.00794},species=species,reactions=events,sites={"s":1.e19})
    out=Reactor(mechanism=net,density={"N":1.e12,"H":1.e9},dt=1.e-10,steps=10,area=1.,
                surface_mode="transient",trace_convergence=True).solve()
    assert 0.<out.coverage["H_s"]<out.coverage["N_s"]<1.e-12
    assert sum(out.coverage.values())==pytest.approx(1.)
    assert out.density["H"]+out.coverage["H_s"]*1.e19==pytest.approx(1.e9,rel=1.e-12)


@available
def test_pinned_rates_and_jacobian():
    table=ElectronMixture(gas={"Ar":.97,"NH3":.03},pressure=8.,temperature=350.,bins=1600).prepare()
    row=table.kernel.direct(1500.,retain=True)
    cfg=AmmoniaExposure(dissociation_yield=.5)
    model=mechanism(table,row,cfg)
    rx={e.id:e for e in model.reactions}
    assert rx["electron_NH3_3"].products=={"e":1,"H":1,"NH2":1}
    assert rx["electron_NH3_10"].products=={"e":1,"H2":1,"NH":1}
    assert rx["electron_NH3_3"].prefactor==.5*row["rates"]["NH3/3"]
    assert rx["electron_NH3_16"].products=={"NH2":1,"H_minus":1}
    # Trace H2 is produced even though it is absent from the feed.
    assert rx["electron_H2_20"].prefactor>0
    assert rx["transfer_35"].products=={"NH4_plus":1,"NH2":1}
    net=model.compile()
    n={"NH3_plus":2.e13,"NH3":3.e18}
    v=net.evaluate(n,300.,2.)
    i,j=net.gas.index("NH4_plus"),net.gas.index("NH3_plus")
    assert v["source"][i]==pytest.approx(2.1e-15*n["NH3_plus"]*n["NH3"])
    assert np.array(v["jacobian"]).reshape(len(net.names),-1)[i,j]==pytest.approx(2.1e-15*n["NH3"])
    assert abs(sum(a*b for a,b in zip(net.z,v["source"])))<1.e-8*abs(v["source"][i])


@pytest.mark.slow
@available
def test_ammonia_transient_cli(tmp_path):
    out=tmp_path/"exposure.json"
    assert main(["mixture",str(EXAMPLE),"-o",str(out)])==0
    r=json.loads(out.read_text(encoding="utf-8"))
    assert r["timestep_verified"] and r["converged"] and max(r["inventory_errors"].values())<1.e-8
    assert r["surface_NH3_m3"]>0 and r["NH3_change_m3"]<0.
    assert set(("NH","NH2","NH3","NH_plus","NH2_plus","NH3_plus","NH4_plus"))<=r["density_m3"].keys()
    assert all(t>=0 for t in r["density_m3"].values())
    assert r["density_m3"]["NH4_plus"]>0 and sum(r["ion_fraction"].values())==pytest.approx(1.)
    assert r["history"][0]["time_s"]==0. and r["history"][-1]["density_m3"]==r["density_m3"]
    assert r["history"][-1]["time_s"]==pytest.approx(r["exposure"]["duration_s"])
    assert not r["experimentally_validated"] and not r["recommendation_eligible"]
    assert not set(("He","O2"))&set(r["density_m3"])


@available
def test_site_formation_route_and_transport_restrictions():
    x=ElectronMixture(gas={"N2":.25,"H2":.75},pressure=8.,temperature=350.,bins=3200).prepare()
    with pytest.raises(ValueError):x.ammonia(1500.,ne=x.spec.density)
    with pytest.raises(ValueError):x.ammonia(0.,ne=1.e16)
    w=x.ammonia(1500.,5.e16,exposure=dict(steps=128,area_per_volume=25.,sites_m2=1.e19,
                                         initial_coverage={"H":.1,"NH2":.1}))
    assert w["balances_passed"] and w["surface_NH3_m3"]>0.
    assert set(w["coverage"])=={"vacant","H_ads","N_ads","NH_ads","NH2_ads"}
    assert "assumed_surface" in w["warnings"]
    assert w["density_m3"]["NH3"]>0
    no=x.ammonia(1500.,5.e16,exposure=dict(steps=32,verify_timestep=False))
    assert not no["timestep_verified"] and no["surface_NH3_m3"]==0 and not no["coverage"]
