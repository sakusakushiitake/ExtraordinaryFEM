"""No network access: optional ionization and molecular tests use local pinned files."""
from pathlib import Path
import json
import numpy as np
import pytest

from extraordinaryfem import ElectronMixture, MixtureStudy, Project
from extraordinaryfem.chemistry import EV, ME
from extraordinaryfem.cli import main
from extraordinaryfem.mixtures import PINS, _external, data_directory

data = data_directory()
requires_data = pytest.mark.skipif(not all((Path(data)/name).is_file() for name in PINS),
                                   reason="External LXCat data are not installed")


@pytest.mark.parametrize("gas", ({"He": .3, "N2": .6}, {"He":-1., "O2":2.}, {"unsupported":1.}))
def test_composition(gas):
    with pytest.raises(ValueError):
        ElectronMixture(gas=gas)


def test_missing_and_corrupt_files(tmp_path):
    s = ElectronMixture(gas={"He":1.})
    with pytest.raises(ValueError,match="Missing"):
        s.prepare(tmp_path)
    (tmp_path/"He_LXCat.txt").write_text("not the pinned file")
    with pytest.raises(ValueError,match="Unrecognized"):
        s.prepare(tmp_path)


def test_builtin_transport_and_wave(tmp_path):
    cfg = dict(gas={"Ar":.9,"O2":.1},field_td=1000.,mode="microwave",bins=1600)
    project = Project.from_template("swp_50ohm")
    before = project.model.model_dump_json()
    study = MixtureStudy(**cfg)
    r = study.run(project)
    load = r["load"]
    sigma = load["ne"]*EV**2/ME/(load["nu"]+2j*np.pi*study.frequency)
    assert sigma == pytest.approx(complex(load["sigma_real"],load["sigma_imag"]), rel=1.e-12)
    assert r["prescribed_load"] and r["experimentally_validated"] is False
    assert abs(r["power"]["em_error"]) < 1e-7
    assert project.model.model_dump_json() == before
    path = tmp_path/"case.json"
    path.write_text(json.dumps(cfg))
    target = tmp_path/"report.json"
    assert main(["mixture",str(path),"-o",str(target)])==0
    assert json.loads(target.read_text())["power"] == pytest.approx(r["power"])


@requires_data
@pytest.mark.parametrize("species",["He","H2","NH3","O2","N2"])
def test_helium_dilution(species):
    gas = {"He": .9,species:.1} if species!="He" else {"He":1.}
    mix = ElectronMixture(gas=gas,bins=1600).prepare(data)
    r = mix.swarm(2500., distribution=True)
    s = r["solution"]
    assert abs(s["normalization_error"]) < 1e-10 and abs(s["energy_error"]) < 1e-7
    assert s["temperature"]>0. and r["channels"]["He/1"]["products"]==["He_2S3"]
    assert min(s["F"])>=0 and len(s["F"])==1600
    json.dumps(r,allow_nan=False)
    w = mix.microwave(Project.from_template("swp_50ohm"),field_td=2500.,ne=5e16)
    assert 0.<w["power"]["absorbed"]<=500.
    assert abs(w["power"]["em_error"])<.005


@requires_data
def test_products_and_ortho_para():
    from extraordinaryfem.collision_data import populations
    nh = list(_external(data,"NH3"))
    assert nh[0].multiplicity == nh[16].multiplicity == 0
    assert nh[15].multiplicity == 2 and nh[15].products==("H2_plus","NH")
    assert sum(b.multiplicity==0 for b in nh)==2
    h = list(_external(data,"H2"))
    p = populations(h,300.)
    for key in ("ortho","para"):
        assert sum(x for (_,family,_),x in p.items() if family==key)==pytest.approx(1.)
    assert sum(b.kind=="ROTATION" for b in h)==4
    # The pinned file tabulates 300 K populations rounded to five places.
    j=populations(nh,300.)
    expected=[.10783,.14703,.20251,.21306,.18724,.14233]
    np.testing.assert_allclose([j["NH3","rotation",v] for v in range(6)],expected,atol=.0002)


def test_refined_swarm_grid_uses_real_bin_edges_for_the_elastic_audit():
    opts=dict(gas={"N2":1.},temperature=300.,bins=1600,energy_grid="refined")
    with pytest.raises(ValueError,match="negative elastic reconstruction"):
        ElectronMixture(**opts).prepare()
    mixture=ElectronMixture(**opts,effective_policy="raise_total").prepare()
    report=mixture.swarm(100.)
    note=report["audit"]["N2"]
    assert "N2:inconsistent_effective" in report["solution"]["flags"]
    assert note["negative_bins"]>0 and note["maximum_deficit_fraction"]>0.
    a,b=note["negative_bands_ev"][0]
    assert .78<a<.8<b<.82 and np.isclose(b-a,mixture.kernel.widths[np.searchsorted(mixture.kernel.u,a)])
    assert report["experimentally_validated"] is False


@requires_data
@pytest.mark.parametrize("gas",["NH3","H2"])
def test_refined_low_energy_pairs(gas):
    from extraordinaryfem.chemistry import KB
    from extraordinaryfem.collision_data import CollisionSet
    from extraordinaryfem.mixtures import MASS
    m=ElectronMixture(gas={gas:1.},temperature=300.,frequency=0.,bins=3200,energy_grid="refined").prepare()
    assert m.kernel.discrete_rotation and m.kernel.kernel.last_up>0
    warm=np.exp(-m.kernel.u*EV/(KB*300.))
    work=m.kernel.rotation_moments[gas]
    assert abs(work@warm)<1.e-11*(abs(work)@warm)
    # Independent full jump operator, with its entire 4 eV support
    # resolved. At 0.3 Td the upper-boundary probability is negligible.
    full=CollisionSet({gas:1.},temperature=300.,bins=2000,max_ev=4.,density=m.spec.density,
                      reversible=True,masses=MASS,blocks=m.blocks).direct(.3)
    r=m.swarm(.3,distribution=True)["solution"]
    a=np.array(r["energy_ev"])
    h=np.array(r["bin_width_ev"])
    assert len(a)==3200 and h.sum()==pytest.approx(m.spec.max_ev)
    assert np.dot(np.sqrt(a)*h,r["F"])==pytest.approx(1.,abs=1.e-11)
    assert r["rotation_N"]==pytest.approx(r["costs"][gas+"/rotation"],rel=1.e-10,abs=1.e-32)
    assert r["energy_error"]<1.e-8 and r["tail_probability"]<1.e-9
    for k in ("temperature","mobility_N","diffusion_N"):
        assert r[k]==pytest.approx(full[k],rel=.02)


@requires_data
def test_refined_rotations_of_two_molecular_species():
    m=ElectronMixture(gas={"H2":.8,"NH3":.2},temperature=300.,bins=1600,frequency=0.,
                      energy_grid="refined").prepare()
    r=m.swarm(10.)["solution"]
    assert r["rotation_N"]==pytest.approx(.8*r["costs"]["H2/rotation"]+.2*r["costs"]["NH3/rotation"],
                                         rel=1.e-10,abs=1.e-32)
    assert r["rotation_N"]==pytest.approx(m.kernel.direct(10.,channels=False)["rotation_N"],
                                         rel=1.e-10,abs=1.e-32)


@requires_data
@pytest.mark.parametrize("x", [0.,.01,.1])
def test_global_he(x):
    p = Project.from_template("swp_50ohm").set_parameters(bias_mode="off",microwave_reference="absorbed")
    report = MixtureStudy(mode="helium_balance",gas={"He":1.-x,"N2":x},bins=1600).run(p)
    assert report["converged"], report
    assert abs(report["chemistry"]["particle_error"]) < 1.e-10
    assert report["chemistry"]["He2_plus"]>0
    assert bool(report["chemistry"]["penning_fraction"]>0) is bool(x)
    assert abs(report["power_error"])<1.e-4
    assert report["experimentally_validated"] is False
