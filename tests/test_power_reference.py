import numpy as np
import pytest
from extraordinaryfem import Project


@pytest.mark.parametrize("coherent",[True,False])
@pytest.mark.parametrize("ref,target",[("net","net_power"),("absorbed","absorbed")])
def test_reference(ref,target,coherent):
    p=Project.from_template("swp_50ohm").set_parameters(
        mode="microwave",phase_deg=57,coherent=coherent,inner_power_fraction=.32)
    f=p.solve()
    r=p.set_parameters(microwave_reference=ref).solve()
    scale=500./f.stats[target]
    assert r.stats[target]==pytest.approx(500.)
    assert r.stats["incident"]==pytest.approx(500.*scale)
    assert r.series["wave_power_W"][0]==pytest.approx(500.*scale)
    assert r.stats["incident_inner"]==pytest.approx(.32*500.*scale)
    for k in ("transmitted","reflected","feed_forward","dielectric_loss","absorbed","conductor_loss"):
        assert r.stats[k]==pytest.approx(f.stats[k]*scale)
    assert abs(r.stats["em_error"])<1.e-7
    np.testing.assert_allclose(r.cells["q_mw"],f.cells["q_mw"]*scale)
    np.testing.assert_allclose(r.cells["E_rms"],f.cells["E_rms"]*np.sqrt(scale))
    np.testing.assert_allclose(r.series["outer_mode_power"],f.series["outer_mode_power"]*scale)
    np.testing.assert_allclose(r.cells["Poynting_z"],f.cells["Poynting_z"]*scale,atol=1.e-6)
    if coherent:
        np.testing.assert_allclose(r.cells["Er_re"],f.cells["Er_re"]*np.sqrt(scale),atol=1.e-9)


def test_zero_target_load():
    with pytest.raises(ValueError,match="load power"):
        Project.from_template("coax").set_parameters(microwave_reference="net").solve()
    with pytest.raises(ValueError,match="axisymmetric TM"):
        Project.from_template("icp_300mm").set_parameters(microwave_reference="net")
