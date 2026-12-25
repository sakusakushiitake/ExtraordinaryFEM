import numpy as np
import pytest
from extraordinaryfem.rf import period,Electrode
from extraordinaryfem.chemistry import EV,ME

def electrode(area):
    n=1.e15
    t=2.
    return Electrode(area,t,n,EV*n*area*np.sqrt(t*EV/(28*1.66054e-27)),5.e-4)

def impedance(f):
    return .2+2j*np.pi*f*1.e-8

def test_small_signal_sheath_impedance():
    a=electrode(.07)
    N=256
    r=period(a,a,impedance,rf_harmonics=3,bias_mode="voltage",bias_voltage=.001,rf_samples=N,
             stochastic_factor=0,secondary_emission=0.,sheath_model="collisionless")
    eps0=8.8541878188e-12
    omega=2*np.pi*13.56e6
    T=a.electron_temperature
    n=a.electron_density
    U=np.log(a.area*EV*n*np.sqrt(EV*T/(2*np.pi*ME))/a.ion_current)
    mach2=1.1025
    A=a.area*np.sqrt(2*eps0*EV*n*T)
    root=np.sqrt(1+2*U/mach2)
    Q=A*np.sqrt(mach2*(root-1)+np.expm1(-U))
    C=A**2*(1/root-np.exp(-U))/(2*Q*T)
    w_mid=omega*np.tan(np.pi/N)/(np.pi/N)
    Z=impedance(13.56e6)+1/(1j*omega*1.e-8)+2/(a.ion_current/T+1j*w_mid*C)
    s=r["series"]
    np.testing.assert_allclose(np.fft.rfft(s["generator_voltage"])[1]/
        np.fft.rfft(s["current"])[1],Z,rtol=3.e-6)
    assert abs(r["stats"]["dc_bias"])<1.e-8

@pytest.mark.parametrize("mode",["power","voltage"])
def test_nonlinear_fourier_balance(mode):
    r=period(electrode(.07),electrode(.35),impedance,bias_mode=mode,bias_voltage=100,
             rf_harmonics=7,rf_samples=256,rf_series_resistance="0.35 ohm",rf_series_inductance="1 nH")
    s=r["series"];v=r["stats"]
    assert v["rf_balance_error"]<1.e-3 and v["rf_charge_error"]<1.e-7
    assert v["bias_external_loss"]==pytest.approx(.35*np.mean(s["current"]**2))
    assert v["dc_bias"]==pytest.approx(np.mean(s["wafer_voltage"]))
    assert v["bias_power"]==pytest.approx(np.mean(s["generator_voltage"]*s["current"]))
    assert max(s["rf_voltage_amplitude"][1:7])/s["rf_voltage_amplitude"][0]<1.e-7
    assert v["bias_voltage_thd"]<.03
    if mode=="power":assert v["bias_power"]==pytest.approx(50.,rel=1.e-6)
    else:assert v["bias_voltage_fundamental"]==pytest.approx(100.,rel=1.e-6)
    assert sum(s["rf_harmonic_power"])==pytest.approx(v["bias_power"])
    assert v["dc_bias"]<0.

@pytest.mark.slow
def test_spatial_harmonic_absorption():
    from extraordinaryfem import Project
    r=Project.from_template().set_parameters(rf_harmonics=5).solve()
    assert r.convergence["converged"]
    m=r.mesh.kernel
    for key,watts in (("q_bias_bulk",r.stats["bias_bulk"]),
                      ("q_rf",r.stats["bias_bulk"]+r.stats["bias_stochastic"]+r.stats["bias_secondary"])):
        assert r.nodes[key][m.gas_nodes]@m.volumes==pytest.approx(watts,rel=1.e-10)
