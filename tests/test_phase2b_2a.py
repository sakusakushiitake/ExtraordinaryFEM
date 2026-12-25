"""Independent C3a transport, singularity, inverse and population tests."""
import math
import numpy as np
import pytest
from extraordinaryfem import SwarmStudy, _core
from extraordinaryfem.chemistry import angular_response, EV, EPS0, GAMMA
from extraordinaryfem.collision_data import CollisionSet
from validation.phase2b_2a import (MIXTURES, manufactured, detailed_balance, angular,
                                   inversion, extinction, reproducible, grid_scan)


def test_constant_attachment_and_signed_closure():
    t=manufactured()
    assert t["growth_relative"]<1.e-12 and t["eepf_l1"]<1.e-10
    assert t["loss"]["attachment_energy_N"]==pytest.approx(t["energy_reference_N"],rel=1.e-12,abs=0.)
    for name in ("loss","plain","cancellation"):
        r=t[name]
        assert r["closure_valid"] and r["normalization_error"]<1.e-12
        assert r["number_error"]<1.e-10 and r["energy_error"]<1.e-8 and r["row_error"]<1.e-8
    z=t["cancellation"]
    assert z["ionization_N"]>0 and abs(z["net_N"])<1.e-10*(z["ionization_N"]+z["attachment_N"])
    for name in ("negative","singular"):
        assert not t[name]["closure_valid"] and "mobility_N" not in t[name]
    assert t["negative"]["angular_negative_probability"]>.99
    assert t["singular"]["angular_zero_crossings"]>0
    assert angular_response(-2.,1.)==pytest.approx(-.4-.2j)
    with pytest.raises(ValueError,match="singular"):
        angular_response(0.,0.)


def test_direct_channel_moments_and_no_retention():
    gas=MIXTURES["Ar_O2"]
    s=CollisionSet(gas)
    a=s.direct(80.)
    b=s.direct(80.,retain=True)
    f=b.pop("F")
    assert "F" not in a and a==b and a["status"]=="ok"
    assert a["net_N"]<0 and a["subgrid_transitions"]>0
    assert a["net_N"]==pytest.approx(a["lambda"]*GAMMA,rel=1.e-9,abs=1.e-31)
    totals={0:0.,2:0.}
    for key,h,m,c,t in s.events:
        expected=GAMMA*s.du*np.dot(f,s.u*c)
        assert a["rates"][key]==pytest.approx(expected,rel=1.e-12,abs=1.e-40)
        if m!=1:totals[m]+=s.fractions[t]*expected
        if m==0:
            energy=GAMMA*s.du*np.dot(f,s.u**2*c)
            assert energy*s.fractions[t]==pytest.approx(a["attachment_energy_N"],rel=1.e-12,abs=0.)
            assert a["costs"][key]==pytest.approx(energy,rel=1.e-12,abs=0.)
    for m,key in ((0,"attachment_N"),(2,"ionization_N")):
        assert totals[m]==pytest.approx(a[key],rel=1.e-12,abs=0.)
    assert np.array_equal(f,s.kernel.table([80.])[0])


def test_reversible_and_angular_reference():
    d=detailed_balance()
    assert d["max_equilibrium_error"]<1.e-9
    assert abs(d["landau_number"])<1.e-10 and abs(d["landau_energy"])<1.e-10
    x=angular()
    assert x["ac_relative"]<1.e-12
    assert x["coupled"]["closure_valid"] and x["coupled_temperature_error"]<.001


def test_branch_selection_and_coulomb():
    r=inversion()
    assert r["unreachable"]["status"]=="unreachable_energy"
    assert r["gap"]["status"]=="closure_invalid"
    roots=r["triple"]["candidates"]
    assert r["triple"]["status"]=="multiple_solutions" and len(r["triple"]["folds"])==2
    assert [x["branch_id"] for x in roots]==[0,1,2]
    np.testing.assert_allclose([x["field_td"] for x in roots],[1/math.e,1.,math.e],rtol=1.e-8)
    for rec in r["roundtrips"]:
        assert rec["forward"]["net_N"]<0 and rec["inverse"]["status"]=="ok"
        assert max(rec["relative_td"],rec["relative_te"])<1.e-6
    off,ee,ei,extra=[v["forward"] for v in r["roundtrips"]]
    assert off["landau_steps"]==0 and ee["landau_steps"]>0 and ee["ei"]==0
    # Compare the two physical coefficients independently. Dividing a
    # rounded coefficient back by its logarithm loses one ULP.
    for item,z2 in ((ei,1.e16),(extra,3.e16)):
        expected=math.pi*(EV/(4*math.pi*EPS0))**2*item["log_lambda"]/1.e21*z2
        assert item["ei"]==expected and expected>0


@pytest.mark.slow
@pytest.mark.parametrize("key",list(MIXTURES))
def test_attachment_crossovers(key):
    r=grid_scan(key)
    assert max(r["relative_grid"],r["relative_cutoff"])<.005
    assert all(t["cancellation"]<1.e-8 for t in r["rows"])


def test_effective_policy():
    assert not CollisionSet({"O2":1.}).audit["O2"]["negative_bins"]
    with pytest.raises(ValueError,match="negative elastic"):
        CollisionSet({"NO":1.})
    no=CollisionSet({"NO":1.},effective_policy="raise_total")
    assert no.audit["NO"]["negative_bins"]>0 and no.direct(100.)["attachment_N"]>0
    assert "NO:inconsistent_effective" in no.flags


@pytest.mark.parametrize("interval,burn",[(1.e-10,0),(1.e-8,0),(1.e-8,2)])
def test_partial_and_complete_extinction(interval,burn):
    d=extinction(interval,burn)
    s=d["stats"]
    assert all(math.isfinite(v) for v in s.values())
    assert s["final_total"]==s["initial_total"]-s["attachments"]
    if interval<1.e-9:
        assert 0<s["extinctions"]<16 and s["single_particle_frames"]>0
        assert s["se_growth_m3s"]>0 and "bulk_D_l_N" not in s
        assert s["growth_m3s"]==pytest.approx(math.log(s["final_total"]/s["initial_total"])/(1.e21*20*interval),abs=0.)
    else:
        assert s["extinctions"]==16 and not s["growth_estimable"] and "growth_m3s" not in s
        if burn:assert s["burn_extinctions"]==16


@pytest.mark.slow
def test_mc_balances_and_seeds():
    for mode in ("fixed","branching"):
        r=SwarmStudy(field_td=120,gas={"O2":1.},per_batch=512,batches=8,frames=256,burn_frames=64,
                     max_ev=120.,energy_bins=4800,population=mode).solve()
        s=r["stats"]
        assert s["attachments"]>100 and s["ions"]>100
        assert s["energy_error_max"]<1.e-9 and s["centroid_defect"]/abs(s["bulk_velocity"])<1.e-10
        assert abs(s["work_velocity_defect"]/s["flux_velocity"])<1.e-10
        assert s["bulk_velocity"]-s["flux_velocity"]==pytest.approx(
            s["ion_position_moment"]+s["attachment_position_moment"]+
            s["finite_population_term"]+s["resampling_noise"],abs=1.e-5)
        assert s["total_attachment_eV"]>0 and (s["total_cloning_eV"]>0)==(mode=="fixed")
        assert abs(s["moment_growth_m3s"]-s["count_growth_m3s"])<4*math.hypot(
            s["se_moment_growth_m3s"],s["se_count_growth_m3s"])
    assert len(set(reproducible()))==1

def test_signed_moment_binding():
    s=CollisionSet({"O2":1.},bins=1200,frequency=13.56e6)
    v=s.direct(100.,retain=True)
    ion=s.multiplicity.index(2)
    death=s.multiplicity.index(0)
    rates,tr=_core.local_moments(v["F"][None,:],s.cross*s.u,s.u,s.u[1:]-s.du*.5,s.mt,
            [(1.,ion,-1)],np.array([0.]),s.omega_N,GAMMA,s.du,[(1.,death)])
    np.testing.assert_allclose(rates[0,[ion,death]],[v["ionization_N"],v["attachment_N"]],rtol=1.e-12)
    np.testing.assert_allclose(tr[0],[v["mobility_N"],v["diffusion_N"],v["mobility_ac_real_N"],
                                     v["mobility_ac_imag_N"]],rtol=1.e-10)


@pytest.mark.slow
def test_multiple_growth_crossings_and_o2_mc():
    from extraordinaryfem.collision_data import BranchMap
    curve=BranchMap(lambda td:dict(status="ok",net_N=(td-20.)*(td-55.)*1.e-21),
                    np.geomspace(10,90,15),"net_N")
    np.testing.assert_allclose([v["field_td"] for v in curve.roots()["candidates"]],[20.,55.],rtol=1.e-8)
    for td,sign in ((110.,-1),(135.,1)):
        r=SwarmStudy(field_td=td,gas={"O2":1.},per_batch=512,batches=8,frames=256,burn_frames=64,
                     max_ev=120.,energy_bins=4800).solve()
        a=r["stats"]
        assert sign*r["two_term"]["net_N"]>0 and sign*a["moment_growth_m3s"]>3*a["se_moment_growth_m3s"]


def test_no_implicit_opb_for_oxygen():
    with pytest.raises(ValueError):
        SwarmStudy(field_td=120.,gas={"O2":1.},sharing="opb")
    with pytest.raises(ValueError):
        SwarmStudy(field_td=120.,gas={"O2":1.},population="branching",frequency=1.e6)
