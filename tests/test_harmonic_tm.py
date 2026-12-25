"""Energy and field tests independent of the nonlinear stopping criterion."""
import json

import numpy as np
import pytest

from extraordinaryfem import Project, Result
from extraordinaryfem.axis_harmonics import AxisStudy
from extraordinaryfem.harmonic_tm import DrivenTM
from extraordinaryfem.refinement import integrals
from extraordinaryfem.result import units


def prescribed(gamma=3.,fraction=.65):
    return Project.from_template("swp_50ohm").set_parameters(mode="microwave",bias_mode="off",
        microwave_power=10.,coherent=True,phase_deg=33.,inner_power_fraction=fraction,
        collision_frequency=1.e9,ne_initial=2.e16,te_initial=3.,wave_pressure=gamma,
        tm_basis="radial",size=.012).solve()


@pytest.mark.parametrize("gamma,fraction",[(1.,.65),(3.,.65),(3.,0.),(3.,1.)])
def test_port_problem_and_linear_limit(gamma,fraction):
    r=prescribed(gamma,fraction)
    digest=r.solution_id()
    system=DrivenTM(r,AxisStudy(solver="maxwell"))
    s=r.stats
    linear,fields=system.solve(s["incident"],nonlinear=False,fields=True)
    for key,target in [("absorbed_W",s["absorbed"]),("outgoing_W",s["reflected"]+s["transmitted"]),
                       ("passive_loss_W",s["conductor_loss"]+s["dielectric_loss"])]:
        assert linear[key]==pytest.approx(target,rel=1.e-8,abs=1.e-11)
    assert linear["harmonic_outgoing_W"]==0.
    assert linear["charge_error"]<1.e-11 and linear["continuity_residual"]<1.e-8
    a=linear["fields"]
    np.testing.assert_allclose(a["heat_w_m3"],r.cells["q_mw"][system.mask],rtol=1.e-7,atol=1.e-8)
    # An exact linear reconstruction has zero impressed nonlinear force.
    restored=system.blocks.solve(1,s["incident"],np.zeros((2,system.n),complex),True)
    for part in ("re","im"):
        np.testing.assert_allclose(restored["nodes"]["H_"+part],r.nodes["Hphi_"+part],rtol=1.e-7,atol=1.e-10)
        for name in ("Er_","Ez_"):
            np.testing.assert_allclose(restored["cells"][name+part],r.cells[name+part],rtol=1.e-6,atol=1.e-7)
    with pytest.raises(ValueError):
        system.blocks.solve(2,1.,np.zeros((2,system.n),complex))
    with pytest.raises(ValueError):
        system.blocks.solve(1,1.,np.zeros(2))
    result=r.nonlinear_swp(solver="maxwell",field_scale=.05,fields=True)
    json.dumps(result,allow_nan=False)
    q=result["nonlinear"]
    assert not result["feedback"] and not result["frozen_tm_drive"] and result["frozen_plasma"]
    assert q["converged"] and max(q[k] for k in ("em_balance_error","power_error","continuity_residual"))<1.e-7
    assert abs(result["relative_absorption"])<.01 and q["peak_dc_fraction"]>0.
    assert q["harmonic_outgoing_W"]>0. and q["rectified_voltage_span_V"]>0.
    assert q["incident_W"]==pytest.approx(q["outgoing_W"]+q["absorbed_W"]+q["passive_loss_W"],rel=1.e-8)
    assert sum(v["drag_W"] for v in q["spectrum"])==pytest.approx(q["absorbed_W"],rel=1.e-8)
    assert all(abs(row["balance_W"])<1.e-8 for row in q["port_powers"])
    # For a weak quadratic response, a 2x amplitude gives 16x second-order power.
    double,_=system.solve(q["incident_W"]*4.)
    assert double["spectrum"][2]["outgoing_W"]/q["spectrum"][2]["outgoing_W"]==pytest.approx(16.,rel=.01)
    assert r.solution_id()==digest and not result["recommendation_eligible"]


@pytest.mark.parametrize("gamma",[1.,3.])
def test_tangent_includes_dc_and_complex_phases(gamma):
    op=DrivenTM(prescribed(gamma),AxisStudy(harmonics=2,solver="maxwell"))
    x,v,*_=op.linear(2.)
    rng=np.random.default_rng(123)
    def random(y):
        z=rng.normal(size=y.shape)+1j*rng.normal(size=y.shape)
        z[0]=z[0].real
        return z*abs(y).max()*.05
    x+=random(x);v+=random(v)
    dx,dv=random(x),random(v)
    tangent=op.tangent(x,v)(dx,dv)
    def fixed(t):
        return op._fields(0.,*op.products(x+t*dx,v+t*dv))[:2]
    step=1.e-4
    for d,a,b in zip(tangent,fixed(step),fixed(-step)):
        assert np.linalg.norm((a-b)/(2*step)-d)/np.linalg.norm(d)<1.e-6
    state,record=op.newton(2.,op.linear(2.))
    assert state is not None and record["residual"]<=op.spec.tolerance
    assert record["newton_trace"][0]["krylov"]>0


def feedback():
    return Project.from_template("swp_50ohm").set_parameters(size=.008,pressure=10.,microwave_power=500.,
        coherent=True,inner_power_fraction=1.,wave_pressure=3.,tm_basis="radial",
        wave_harmonics=3,wave_response="maxwell",max_iterations=700,compute_device="cpu")


@pytest.mark.slow
def test_maxwell_iteration_and_saved_fields(tmp_path):
    case=feedback()
    r=case.solve()
    s=r.stats
    assert r.assessment["numerical_converged"] and r.assessment["conservation_passed"],r.metadata["nonlinear_swp"]
    assert r.assessment["research_only"] and not r.assessment["design_eligible"]
    assert s["nonlinear_passes"]>=2 and len(r.series["history_residual"])==s["outer_iterations"]
    assert s["outer_iterations"]+s["final_energy_corrections"]==s["iterations"]
    assert set(r.series["history_nonlinear_pass"])==set(range(1,int(s["nonlinear_passes"])+1))
    assert r.series["history_nonlinear_pass"][-1]==s["nonlinear_passes"]
    assert abs(s["em_error"])<.001 and s["incident"]==500.
    assert s["nonlinear_harmonic_outgoing_W"]>0.
    assert s["reflected"]+s["transmitted"]==pytest.approx(sum(r.series["nonlinear_outgoing_W"]))
    assert s["nonlinear_discarded"]<=.01 and s["nonlinear_absorbed_residual"]<=.0004
    assert all(x["projection_error"]<1.e-7 for x in r.metadata["nonlinear_swp"]["history"])
    # The deposited heat is integrated against both P1 test functions and cells.
    nodes=r.mesh.kernel.gas_nodes
    assert r.nodes["q_mw"][nodes]@r.mesh.kernel.volumes==pytest.approx(s["absorbed"],rel=1.e-9)
    assert r.cells["q_mw"]@integrals(r.mesh)[1]==pytest.approx(s["absorbed"],rel=1.e-9)
    assert "Hphi_inner_re" not in r.nodes and "mw_form_absorbed" not in r.series
    assert abs(r.nodes["Hphi_h2_re"]).max()>0. and abs(r.cells["Er_h3_im"]).max()>0.
    assert units("Hphi_h2_im")=="A/m" and units("Er_h3_re")=="V/m"
    assert s["harmonic_work_error"]<1.e-5
    saved=Result.load(r.export(tmp_path/"harmonics.h5"))
    assert saved.solution_id()==r.solution_id()
    assert saved.metadata["nonlinear_swp"]["harmonic_radiation"]
    linear=saved.wave_solution()
    assert "Hphi_inner_re" in linear.nodes and not linear.assessment["design_eligible"]
    assert linear.stats["absorbed"]==pytest.approx(saved.metadata["harmonic_tm"]["linear_absorbed_W_at_input"],rel=1.e-8)
    assert "Hphi_h2_re" not in linear.nodes


def test_maxwell_input_guards():
    case=feedback()
    for options in (dict(wave_pressure=0),dict(pressure_poles=4),dict(matching="automatic"),
                    dict(microwave_reference="absorbed"),dict(inner_power_fraction=.5,coherent=False),
                    dict(wave_refinements=1),dict(tm_basis="tem"),dict(sheath_domain="mean")):
        with pytest.raises(ValueError):
            Project(case.model).set_parameters(**options)
    with pytest.raises(ValueError,match="max_nodes"):
        prescribed().nonlinear_swp(solver="maxwell",max_nodes=100)
    assert Project(case.model).set_parameters(wave_response="linear").model.parameters.wave_harmonics==3


@pytest.mark.slow
def test_same_order_newton_trace(monkeypatch):
    system=DrivenTM(prescribed(),AxisStudy(solver="maxwell",harmonics=5))
    seed=system.linear(.01)
    for incident in (.01,.04):
        seed,info=system.newton(incident,seed)
        assert seed is not None
        row=info["newton_trace"][0]
        assert np.isfinite(row["true_linear_residual"])
        trial=row["trials"][-1]
        assert trial["admissible"] and trial["min_density_ratio"]>.02
        assert trial["min_density_cell"] in system.mask and len(trial["min_density_rz"])==2
    with pytest.raises(ValueError):
        system.newton(1.,seed,gmres_maxiter=7)
    import extraordinaryfem.harmonic_tm as tm
    def stalled(operator,rhs,callback,**kw):
        callback(1.)
        return np.zeros_like(rhs),1
    monkeypatch.setattr(tm,"gmres",stalled)
    original=system.products
    for rejected,reason in [(0,"line_search"),(5,"mixed_line_search"),(10,"density_limit")]:
        def products(c,v,diagnostic):
            nonlocal rejected
            if "weight" in diagnostic and rejected:
                rejected-=1
                raise ArithmeticError("density_limit")
            return original(c,v,diagnostic=diagnostic)
        monkeypatch.setattr(system,"products",products)
        _,info=system.newton(.1,seed)
        assert info["reason"]==reason
        assert info["newton_trace"][0]["true_linear_residual"]==pytest.approx(1.)
