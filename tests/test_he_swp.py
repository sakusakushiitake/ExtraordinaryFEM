"""Helium SWP uses a positive dimer ion and a separate empty nitrogen limit."""
import json
import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.chemistry import KB,EV
from extraordinaryfem.mixtures import data_directory
from extraordinaryfem.studies import compatible,variable_class


@pytest.mark.parametrize("name",["swp_he","swp_he_n2","swp_he_o2","swp_ar_o2","swp_50ohm","icp_sih4_ar"])
def test_catalogue(name):
    p=Project.from_template(name)
    data=p.species_catalog()
    assert data["experimentally_validated"] is False and data["species"] and data["reactions"]
    assert all(k["driver"]==data["driver"] for k in data["species"])
    assert "E:/" not in json.dumps(data,allow_nan=False)
    by_id={v["id"]:v for v in data["species"]}
    if "He" in p.model.parameters.gas:
        assert "Ar" not in by_id and by_id["He"]["mass_amu"]==pytest.approx(4.002602)
        assert by_id["He_meta"]["impact_moments"]==["k/He/1"]
        assert "He_LXCat.txt" in data["external"]
    if name=="swp_he_n2":
        assert by_id["He2_plus"]["composition"]=={"He":2}
        assert by_id["He2_plus"]["charge"]==1 and by_id["He2_plus"]["wall_reactions"]
        for eq in data["reactions"]:
            def total(side,key):
                return sum((by_id[k]["charge"] if key=="z" else by_id[k]["composition"].get(key,0))*n
                           for k,n in side.items())
            for key in ("He","N","z"):
                assert total(eq["reactants"],key)==total(eq["products"],key)+(eq["electrode"] if key=="z" else 0)


def test_helium_contract():
    p=Project.from_template("swp_he_n2")
    assert p.model.parameters.gas=={"He":.9,"N2":.1}
    assert variable_class("he_penning")=="calibration"
    assert compatible(p.model,Project.from_template("swp_he").model)
    assert not compatible(p.model,Project.from_template("swp_he_o2").model)
    for kwargs in (dict(vibration_model="transport"),dict(negative_ion_temperature=900.),
                   dict(bias_mode="power"),dict(triplet_solver="coupled"),dict(gas={"Ar":.5,"He":.5})):
        with pytest.raises(ValueError):
            Project(p.model).set_parameters(**kwargs)
    with pytest.raises(ValueError):
        Project.from_template("swp_50ohm").set_parameters(he_penning=5.e-17)


@pytest.mark.slow
@pytest.mark.skipif(not (data_directory()/"He_LXCat.txt").is_file(),reason="No external He data")
@pytest.mark.parametrize("name",["swp_he","swp_he_n2"])
def test_charge_energy_and_mass(name,tmp_path):
    p=Project.from_template(name)
    r=p.solve()
    assert r.assessment["balances"]["passed"] and r.assessment["converged"], r.assessment
    assert not r.assessment["provenance"]["experimentally_validated"]
    assert "He2_plus" in r.nodes and "Ar" not in r.nodes and "O_minus" not in r.nodes
    n=r.nodes
    g=r.mesh.kernel.gas_nodes
    ions=["He_plus","He2_plus","N_plus","N2_plus"]
    species=ions+["He","He_meta","N","N2","N2_A","N2_B"]
    np.testing.assert_allclose((sum(n[k] for k in ions)-n["ne"])[g]*EV,
                               n["space_charge"][g],atol=1.e-16,rtol=1.e-8)
    np.testing.assert_allclose(sum(n[k][g] for k in species),p.model.parameters.pressure/(KB*n["Tg"][g]),rtol=1.e-10)
    np.testing.assert_allclose(sum(r.series[k+"_flux"] for k in ions),r.series["ion_flux"],rtol=1.e-10)
    assert np.min(n["He2_plus"][g])>0
    assert abs(r.stats["element_local_error"])<1.e-5
    assert r.stats["absorbed"]==pytest.approx(500.)
    saved=Result.load(r.export(tmp_path/"he.h5")).verify()
    assert saved.assessment==r.assessment and saved.solution_id()==r.solution_id()
    assert saved.eedf_at(.02,.04)["integral"]==pytest.approx(1.,rel=1.e-10)
    if name=="swp_he":
        assert r.stats["penning_s"]==0 and np.max(n["N2"])==0 and np.max(n["N2_plus"])==0
    else:
        assert r.stats["penning_s"]>0 and r.stats["N_avg"]>0
        weakened=p.set_parameters(he_penning=0.).solve(initial=saved)
        assert weakened.convergence["converged"] and weakened.stats["penning_s"]<r.stats["penning_s"]
        assert weakened.wave_solution().stats["absorbed"]==pytest.approx(500.)
        with pytest.raises(ValueError,match="Ar/N2"):
            r.screen_arn()
