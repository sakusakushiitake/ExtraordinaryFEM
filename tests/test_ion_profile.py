import numpy as np
import pytest
from extraordinaryfem import Project
from extraordinaryfem.chemistry import EV
from extraordinaryfem.rf import period,Electrode

def test_frozen_collisionless_charge_profile():
    T,n,A=2.5,3.e16,.07
    speed=np.sqrt(T*EV/(40*1.6605390666e-27))
    side=Electrode(A,T,n,A*n*EV*speed,1.e12)
    r=period(side,side,.1,bias_mode="off",sheath_model="periodic_ions")
    s=r["series"];stats=r["stats"]
    assert stats["rf_profile_residual"]<1.e-6
    # Constant charge Q, collisionless ions, y measured from the electrode.
    # Integrated momentum equation gives u/uB = 1+(Q-y)^2/2.
    z=s["sheath_wafer_charge_area"]/(EV*n*stats["sheath_wafer_debye"])
    v=s["sheath_wafer_speed"]
    np.testing.assert_allclose(v/speed,1.+.5*(z[-1]-z)**2,rtol=1.e-11)
    np.testing.assert_allclose(v*s["sheath_wafer_ni"],speed*n,rtol=1.e-13)
    assert stats["dc_bias"]==pytest.approx(0.,abs=1.e-9)

@pytest.mark.slow
def test_chamber_periodic_profile():
    p=Project.from_template().set_parameters(sheath_model="periodic_ions",ion_samples=512)
    r=p.solve()
    assert r.convergence["converged"]
    s=r.stats
    assert s["rf_profile_residual"]<.001
    assert s["sheath_width"]<s["sheath_wafer_extent"]<p.model.geometry.gap
    assert s["sheath_wafer_transit"]*p.model.parameters.bias_frequency>1.
    assert s["ion_mean_ev"]>0
    assert s["rf_charge_error"]<1.e-7
    assert s["rf_balance_error"]<.005
    assert np.all(np.diff(r.series["sheath_wafer_x"])>0)
