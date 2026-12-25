"""Thermodynamics, two-term energy inversion and chamber power ledgers."""
import numpy as np
import pytest
from extraordinaryfem import Project,Result,_core
from extraordinaryfem.chemistry import CrossSections,EV,KB
from extraordinaryfem.vibration import (charge_transfer,mean_energy,populations,
    temperature,vt_coefficients,transitions)
from extraordinaryfem.field_metadata import units


def test_quantum_ladder():
    temps=np.array([250.,300.,400.,1000.,2000.,5000.,10000.,30000.])
    probs=populations(temps)
    assert probs.shape==(len(temps),16)
    np.testing.assert_allclose(probs.sum(axis=1),1.,rtol=1.e-14)
    levels=transitions()[0]
    np.testing.assert_allclose(probs[:,1]/probs[:,0],np.exp(-levels[1]*EV/(KB*temps)))
    np.testing.assert_allclose(temperature(mean_energy(temps)),temps,rtol=2.e-8)
    ct,cost=charge_transfer(temps)
    assert ct[1]==pytest.approx(1.2e-17,rel=.001)
    assert cost[5]>ct[5]*mean_energy(temps[5])
    with pytest.raises(ValueError):populations(-1)


def test_vt_equilibrium():
    T=np.array([250.,400.,1500.,2500.,3500.])
    eps=vt_coefficients(T,T)
    heat=vt_coefficients(T,T*1.02)
    cold=vt_coefficients(T,T*.98)
    for e,h,c in zip(eps,heat,cold):
        assert np.all(h>0) and np.all(c<0)
        assert np.all(abs(e)<1.e-11*h)


def test_reversible_equilibrium_and_inverse():
    h=.02
    u=(np.arange(400)+.5)*h
    T=.32
    d=15
    forward=np.where((u>.3)&(u<4.),(u-.3)*1.e-20,0.)
    backward=np.zeros_like(u)
    backward[:-d]=forward[d:]*u[d:]/u[:-d]*np.exp(-d*h/T)
    mt=np.full_like(u,1.e-19)
    s=_core.Swarm(h,T*EV/KB,0.,mt,mt*1.e-4,[d*h,-d*h],[1,1],[forward,backward])
    td=[1.e-6,.5,1.,2.]
    f=np.array(s.table(td))
    equilibrium=np.exp(-u/T)
    equilibrium/=np.dot(equilibrium,np.sqrt(u))*h
    np.testing.assert_allclose(f[0],equilibrium,rtol=1.e-9)
    te=(f@u**1.5)*h/1.5
    data=np.array(s.inverse(te[1:],[0.]*3,1.e21,False))
    np.testing.assert_allclose(data[:,-3],td[1:],rtol=1.e-7)
    np.testing.assert_allclose(data[:,:-3],f[1:],atol=2.e-10)


@pytest.mark.parametrize("cells",[800,1200,2400])
def test_superelastic_energy(cells):
    tv=6500.
    xs=CrossSections(n=cells,vibrational_temperature=tv)
    t=tv*KB/EV
    r=xs.coefficients(xs.maxwell([t*.75,t,t*1.5]))
    gain=r["N2_superelastic_loss"]
    loss=r["N2_vibration_loss"]
    assert np.all(gain<0)
    assert np.all(loss>0)
    assert abs(gain[1]/loss[1]+1.)<2.e-13
    assert (loss+gain)[0]<0<(loss+gain)[2]


def test_dilute_high_field_growth_bracket():
    xs=CrossSections(tg=350.,vibrational_temperature=6000.)
    mix={"Ar":.99,"N2":.01}
    N=10./(KB*350.)
    w=2*np.pi*915.e6/N
    sol=xs.inverse(mix,[2.41,3.95,5.5],0.,N,w)
    check=xs.solve(mix,sol["field_td"],w)
    np.testing.assert_allclose(check["F"],sol["F"],atol=1.e-9)
    assert np.min(check["F"])>=0


def test_cold_epdf_flag():
    xs=CrossSections(tg=350.,vibrational_temperature=15000.)
    params=({"Ar":.9,"N2":.1},[.5,2.],1.e-4,2.e21,2.e-12)
    with pytest.raises(RuntimeError):xs.inverse(*params)
    sol=xs.inverse(*params,cold_extension=True)
    assert sol["cold_extension"].tolist()==[True,False]
    assert sol["field_td"][0]==0
    np.testing.assert_allclose(sol["temperature"],params[1],rtol=1.e-8)


@pytest.mark.slow
def test_vibration_chamber(tmp_path):
    p=Project.from_template("swp_50ohm").set_parameters(gas_model="mixture",vibration_model="transport",size=.006)
    r=p.solve()
    assert r.convergence["converged"]
    a=r.stats
    assert a["vibration_input_W"]>a["superelastic_W"]>0
    assert abs(a["vibration_error"])<.001
    assert abs(a["cost_N2_vibration_W"]-a["vibration_input_W"])<1.e-8
    assert abs(a["cost_N2_superelastic_W"]+a["superelastic_W"])<1.e-8
    assert a["vibration_wall_W"]>0 and a["vibration_chemical_W"]>0
    assert a["vibration_cold_fraction"]<=1.
    assert a["worst_power_error"]<.001 and abs(a["cost_error"])<1.e-10
    assert r.power_ledger["modeled_total"]["incoming_W"]==pytest.approx(550.,abs=.01)
    assert a["vibration_T_avg"]>a["Tg_max"]
    assert units("Tv")=="K" and units("q_vt")=="W/m³"
    assert "vibration_thermal" in r.warnings
    assert r.eedf_at(.1,.07)["Tv_K"]>0.
    assert "vibration_energy" in r.initial_state()
    path=tmp_path/"vibration.h5"
    r.export(path)
    assert Result.load(path).power_ledger==r.power_ledger


@pytest.mark.slow
@pytest.mark.parametrize("template",["swp_300mm","ccp_300mm","icp_300mm"])
def test_operating_power(template):
    r=Project.from_template(template).set_parameters(size=.006).solve()
    assert r.convergence["converged"]
    assert "vibration" not in r.power_ledger
    assert abs(r.stats["cost_error"])<1.e-10
    assert abs(r.stats["combined_energy_error"])<.01
    assert r.power_ledger["electrons"]["output_W"]["cost_Ar_ion_W"]>0
