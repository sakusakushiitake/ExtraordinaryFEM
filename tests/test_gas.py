"""Binary reservoir transport, local reaction tables and conservation."""
import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem.chemistry import KB,for_model
from extraordinaryfem.local_rates import coordinates,weights
from extraordinaryfem.field_metadata import units

@pytest.fixture(scope="module")
def mixture():
    return Project.from_template().set_parameters(gas_model="mixture",rate_model="local",
                          size=.008,tolerance=.0003,energy_cells=800).solve()

@pytest.mark.slow
def test_closed_atoms(mixture):
    r=mixture
    assert r.convergence["converged"]
    assert r.stats["element_error"]<1e-6 and r.stats["element_local_error"]<.001
    assert 0<r.stats["ground_N2_min"]<r.stats["ground_N2_max"]<.11
    assert units("N2_equivalent")=="1"
    # Independent reconstruction from constituent densities and boundary integrals.
    g=r.mesh.kernel.gas_nodes
    a=r.nodes
    nitrogen=(a["N2"]+a["N2_A"]+a["N2_B"]+a["N2_C"]+a["N2_plus"]+.5*(a["N"]+a["N_plus"]))[g]
    argon=(a["Ar"]+a["Ar_meta"]+a["Ar_plus"])[g]
    np.testing.assert_allclose(nitrogen/(nitrogen+argon),a["N2_equivalent"][g],atol=1e-8)
    total=nitrogen+argon+.5*(a["N"]+a["N_plus"])[g]
    np.testing.assert_allclose(total*a["Tg"][g]*KB,10.,rtol=1e-10)
    q=100e-6/60*101325/(KB*273.15)
    assert r.stats["Ar_outlet_s"]==pytest.approx(q*.9,rel=1.e-5)
    assert r.stats["N_atoms_outlet_s"]==pytest.approx(q*.2,rel=1.e-5)

@pytest.mark.slow
def test_no_throughput():
    r=Project.from_template().set_parameters(size=.008,gas_model="mixture",flow_sccm=0).solve()
    assert r.convergence["converged"] and r.stats["element_error"]<.0005
    assert r.stats["N_atoms_inlet_s"]==r.stats["Ar_outlet_s"]==0.
    ids=r.mesh.kernel.gas_nodes
    a=r.nodes
    count=10/(KB*a["Tg"][ids])-.5*(a["N"][ids]+a["N_plus"][ids])
    assert np.average(a["N2_equivalent"][ids],weights=count*r.mesh.kernel.volumes)==pytest.approx(.1,rel=.0005)

@pytest.mark.slow
def test_direct_distribution(mixture):
    r=mixture
    table,u,F=for_model(r.model)
    assert r.stats["rate_grid_outside"]==0
    for point in ((0.,.01),(.1,.09),(.164,.127)):
        out=r.eedf_at(*point)
        assert out["integral"]==pytest.approx(1.)
        assert out["mean_energy_ev"]==pytest.approx(out["Te_eV"]*1.5)
        node=r.sample([point],["Ar","N2","N","Te","Tg","ionization_fraction"])
        pairs=list(weights(table,coordinates(node)))
        for name in ("Ar_ion","N2_diss","N2_ion"):
            interpolated=sum(table[name][j[0]]*w[0] for j,w in pairs)
            assert interpolated==pytest.approx(out["rates_m3_s"][name],abs=1e-28,rel=.02)
    with pytest.raises(ValueError,match="plasma"):r.eedf_at(0.,.14)
    for v,stat in [("eedf","Te_volume_average"),("eedf_density","Te_electron_average")]:
        f=r.series[v]
        assert f.sum()*(u[1]-u[0])==pytest.approx(1.)
        assert (u@f)*(u[1]-u[0])==pytest.approx(1.5*r.stats[stat])

def test_rate_axis_validation():
    with pytest.raises(ValueError,match="increasing"):
        Project.from_template().set_parameters(rate_fraction_grid=[.5,.4])
    with pytest.raises(ValueError,match="512 MB"):
        # The legacy resident EEPF table must retain its allocation guard.
        # Extended tables reconstruct supported rows in test_low_te_tables.
        for_model(Project.from_template().set_parameters(rate_model="local",coulomb="ee_ei",
                                                         cold_rates="legacy",energy_cells=6000).model)

@pytest.mark.slow
def test_local_mcc(mixture):
    from extraordinaryfem.kinetics import run
    out=run(mixture,electron_samples=256,hybrid_iterations=1)
    assert out["stats"]["mc_Te"]>0 and "mc_eedf" in out["series"]
