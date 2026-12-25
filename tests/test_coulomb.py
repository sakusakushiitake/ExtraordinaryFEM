"""Energy-space conservation, constrained inversion and local table use."""
import numpy as np
import pytest
from extraordinaryfem import Project,_core
from extraordinaryfem.chemistry import KB,CrossSections

def test_discrete_landau_identity():
    xs=CrossSections()
    maxwell=xs.maxwell(3)[0]
    equilibrium=_core.landau_flux(maxwell,xs.du)
    assert np.max(np.abs(equilibrium))<1.e-13
    pair=.8*maxwell+.2*xs.maxwell(1.1)[0]
    flux=np.array(_core.landau_flux(pair,xs.du))
    op=-np.diff(flux)/xs.du
    assert flux[0]==flux[-1]==0
    assert abs(op.sum())<1.e-13
    assert abs(op@xs.u)<1.e-13
    assert op@np.log(pair)<-1.e-4

@pytest.mark.parametrize("freq",[0,915e6])
def test_inverse_swarm(freq):
    N=10./(KB*300)
    omega_n=2*np.pi*freq/N
    mix={"Ar":.9,"N2":.1}
    xs=CrossSections()
    T=np.array([.8,1.5,2.3,3.,4.,5.4,7.])
    sol=xs.inverse(mix,T,0.,N,omega_n)
    forward=xs.solve(mix,sol["field_td"],omega_n)
    np.testing.assert_allclose(forward["temperature"],T,rtol=1.e-7)
    np.testing.assert_allclose(forward["F"],sol["F"],rtol=1.e-7,atol=1.e-10)
    x=np.array([1.e-6,1.e-4,3.e-3])
    sol=xs.inverse(mix,T,x[:,None],N,omega_n,electron_ion=False)
    f=sol["F"]
    np.testing.assert_allclose(sol["temperature"],np.tile(T,len(x)),rtol=1.e-7)
    np.testing.assert_allclose(f@np.sqrt(xs.u)*xs.du,1.,rtol=5.e-13)
    assert f.min()>=0 and (sol["log_lambda"]>4).all()
    # At this Te, the high ionization solution approaches a Maxwellian.
    ref=xs.maxwell(2.3)[0]
    err=np.abs(f.reshape(len(x),len(T),-1)[:,2,:]-ref)@np.sqrt(xs.u)
    assert np.all(np.diff(err)<0.)

@pytest.mark.slow
def test_coulomb_discharge():
    p=Project.from_template("swp_300mm").set_parameters(coulomb="ee_ei")
    r=p.solve()
    assert r.convergence["converged"]
    assert 0<r.stats["ionization_avg"]<r.stats["ionization_max"]<.003
    g=r.mesh.kernel.gas_nodes
    np.testing.assert_allclose(r.nodes["ionization_fraction"][g],
        r.nodes["ne"][g]*(KB/p.model.parameters.pressure)*r.nodes["Tg"][g],rtol=1.e-11)
    assert np.min(r.nodes["nu_ei"][g])>0
    s=r.series
    assert np.dot(s["eedf"],s["energy_ev"])*np.diff(s["energy_ev"])[0]==pytest.approx(
        1.5*r.stats["Te_volume_average"],rel=1.e-7)
    with pytest.raises(ValueError):
        p.set_parameters(eedf="maxwellian")
