import numpy as np
import pytest

from extraordinaryfem import Project,Result
from extraordinaryfem.field_metadata import units
from validation.fields import coax,VACUUM
from validation.longitudinal import column


def test_longitudinal_limit():
    low=column(16)
    high=column(48)
    assert high["pressure_error"]<.001
    assert high["pressure_error"]<low["pressure_error"]*.22
    assert high["magnetic_error"]<.001
    assert high["linear_residual"]<1.e-9


@pytest.mark.parametrize("modal",[0,1])
def test_enriched_tem(modal):
    m=coax(24,False)
    o=m.kernel.field("tm",dict(power=500,frequency=915e6,modal_port=modal,radial_basis=1.),[VACUUM])
    s=o["stats"]
    assert s["reflected"]/500.<1.e-6
    assert abs(s["em_error"])<1.e-10
    assert s["s_reciprocity"]<1.e-10


@pytest.mark.parametrize("coherent",[False,True])
def test_drive_pressure_balance_and_spectral_replay(tmp_path,coherent):
    p=Project.from_template("swp_50ohm").set_parameters(
        mode="microwave",size=.007,wave_pressure=3.,coherent=coherent,phase_deg=85.)
    mesh=p.mesh()
    r,z=mesh.points[mesh.kernel.gas_nodes].T
    f=dict(ne=1.e16*(1.+.9*np.cos(z*30)),nu=2.e8+2.e8*r,Te=1.5+z*5.)
    out=p.solve(fields=f)
    assert "wave_pressure" in out.warnings
    assert "longitudinal_resolution" in out.warnings
    assert abs(out.stats["em_error"])<2.e-10
    assert out.stats["pressure_global_error"]<1.e-9
    assert out.stats["pressure_redistribution_W"]>0.
    assert np.all(out.cells["q_mw"]>=0.)
    assert np.any(out.nodes["wave_modulation"]>0.)
    row=out.microwave.scan(.5,coherent=coherent,phase_deg=85.,power=500.)
    assert out.stats["absorbed"]==pytest.approx(row["absorbed"],rel=2.e-9)
    saved=Result.load(out.export(tmp_path/"test.h5"))
    spectrum=saved.spectrum(["915 MHz","930 MHz"])
    assert spectrum["values"]["absorbed"][0]==pytest.approx(out.stats["absorbed"],rel=1.e-9)
    assert units("chi_rms")=="V" and units("chi_inner_re")=="V/√W"


def test_pressure_rejects_incompatible_fields():
    p=Project.from_template("swp_50ohm").set_parameters(mode="microwave",wave_pressure=1.)
    with pytest.raises(ValueError):p.solve(fields=dict(ne=[1],nu=[0],Te=[-1]))
    with pytest.raises(ValueError):p.set_parameters(mode="magnetic")
