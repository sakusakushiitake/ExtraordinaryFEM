import numpy as np
import pytest
from scipy.constants import elementary_charge as e, atomic_mass, k
from extraordinaryfem import Project
from extraordinaryfem.ions import ion_flow
from extraordinaryfem.field_metadata import units
from validation.momentum import manufactured,rectangle


@pytest.mark.parametrize("axis",[0,1])
@pytest.mark.parametrize("species",range(3))
def test_momentum_expansion(axis,species):
    coarse=manufactured(12,axis,species=species)
    fine=manufactured(48,axis,species=species)
    assert fine["converged"] and fine["residual"]<5.e-8
    assert fine["cross_velocity"]<1.e-13
    assert fine["relative_l2"]<min(.015,coarse["relative_l2"]*.27)


def test_drag_full_field():
    mesh=rectangle(np.linspace(0,.02,7),np.linspace(0,.012,31))
    E=3.e3
    p=7.
    N=p/(k*300.)
    mu=1.55e-4*101325/p*300./273.15
    a=e/(39.948*atomic_mass)
    u0=a/mu
    path=1./(5e-19*N)
    u=np.sqrt(2*(E*a)**2/(np.hypot(u0**2,2*E*a/path)+u0**2))
    fields={"potential":-E*mesh.points[:,1],"Ar_plus":1e16}
    result=ion_flow(mesh,fields,pressure=p)
    assert result["stats"]["converged"]
    np.testing.assert_allclose(result["nodes"]["Ar_plus_uz"],u,rtol=1.e-7)
    assert np.max(np.abs(result["nodes"]["Ar_plus_ur"]))<1.e-9
    with pytest.raises(ValueError):
        ion_flow(mesh,fields|{"Ar_plus":-1.},pressure=p)


@pytest.mark.slow
def test_ion_momentum_wafer():
    m=Project.from_template("swp_300mm")
    with pytest.raises(ValueError):
        m.set_parameters(transport_model="ambipolar",ion_transport="momentum")
    r=m.set_parameters(ion_transport="momentum",size=.006).solve()
    assert r.convergence["converged"]
    assert r.stats["ion_momentum_residual"]<m.model.parameters.tolerance
    assert r.stats["ion_kinetic_out_W"]>0 and r.stats["ion_advection_fraction"]>0
    assert r.metadata["bulk_ion_transport"]=="momentum"
    assert units("N_plus_ur")=="m/s"
    assert abs(r.nodes["Ar_plus_ur"]).max()>10.
    assert r.wafer.uniformity()["mean"]>0.
