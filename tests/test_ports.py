"""Modal guide, opposing port polarity and power accounting tests."""
import numpy as np
import pytest
from extraordinaryfem import Project,_core
from validation.fields import coax,circular,VACUUM

@pytest.mark.parametrize("modal",[True,False])
def test_opposed_reference_planes(modal):
    mesh=coax(18,False)
    s=mesh.kernel.field("tm",dict(power=500,frequency=915e6,modal_port=int(modal)),[VACUUM])["stats"]
    assert abs(complex(s["s21_re"],s["s21_im"])-np.exp(-2j*np.pi*.1*915e6/299792458))<.00015
    assert s["reflected"]<1e-4 and s["transmitted"]==pytest.approx(500.,abs=1e-4)
    if modal:assert s["mode_conversion"]<1.e-8

def test_nd_transmission():
    if not _core.mfem:pytest.skip("MFEM unavailable")
    s=coax(18,False).kernel.field("mfem",dict(power=500,frequency=915e6),[VACUUM])["stats"]
    assert s["reflected"]<1.e-3
    assert s["transmitted"]==pytest.approx(500.,abs=.001)
    assert abs(s["em_error"])<1.e-8

@pytest.mark.parametrize("frequency,index",[(915e6,0),(2e9,0),(2.45e9,1)])
def test_circular_tm_modes(frequency,index):
    row=circular(180,frequency,index)
    assert row["cutoff_error"]<.0001
    assert row["s21_error"]<.001
    assert row["reflected_amplitude"]<.0001
    assert row["power_error"]<1.e-8

def test_evanescent_no_power():
    q=Project.from_template("circular").solve()
    assert q.stats["propagating_inner"]==1
    assert q.stats["port_tem_inner"]==0
    assert q.stats["transmitted"]==pytest.approx(500.,rel=1e-6)
    assert np.all(q.series["inner_beta_im"][1:]<0)
    assert np.all(q.series["outer_mode_power"][1:]==0)
    with pytest.raises(ValueError,match="cutoff"):
        Project.from_template("circular").set_parameters(microwave_frequency="700 MHz").solve()

def test_independent_annulus_width():
    b=Project.from_template("swp_nested")
    b.set_parameters(mode="microwave",matching="off",feed_radii=["16.5 mm","49.5 mm"],
                     feed_width="13 mm",outer_feed_width="39 mm",ne_initial=0.)
    s=b.solve().stats
    for t in ("inner","outer"):
        assert s["port_impedance_"+t]==pytest.approx(376.7303134*np.log(2.3)/(2*np.pi),rel=1.e-6)
        assert s["cutoff_"+t]==0
    assert abs(s["em_error"])<1.e-7 and s["s_reciprocity"]<1.e-8
    with pytest.raises(ValueError,match="aperture"):
        b.set_parameters(outer_feed_width="60 mm")
