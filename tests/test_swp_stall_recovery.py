"""Real nonlinear stalls. Every configuration retains its physical model and budget."""
import json

import pytest

from extraordinaryfem import Project,Result
from extraordinaryfem.studies import variable_class

pytestmark = pytest.mark.slow


def chamber(pressure,power,n2=0.,bias=False,**settings):
    gas={"Ar":1.-n2,"N2":n2} if n2 else {"Ar":1.}
    return Project.from_template("swp_50ohm").set_parameters(
        pressure=pressure,microwave_power=power,microwave_reference="net",
        gas=gas,bias_mode="power" if bias else "off",bias_power=50.,
        size=.0075,tolerance=.001,**settings)


def certified(r):
    assert r.convergence["converged"] and not r.convergence["unpowered"]
    assert not r.convergence["extinct"] and r.assessment["conservation_passed"] is True
    assert not r.assessment["excluded_warnings"] and r.assessment["numerical_converged"]
    s=r.stats
    assert s["energy_local_residual"]<s["energy_local_goal"]==2.e-6
    assert s["electron_temperature_floor_eV"]==.06
    assert s["energy_exact_at_exit"] and s["transport_exact_at_exit"] and s["rf_exact_at_exit"]
    assert s["iterations"]<=r.model.parameters.max_iterations==360
    assert len(r.series["history_residual"])==s["outer_iterations"]
    assert s["iterations"]==s["outer_iterations"]+s.get("final_energy_corrections",0)


@pytest.mark.parametrize("bias,power",[(False,100),(False,200),(True,100),(True,200),(True,1000)])
def test_argon_sweep_resolves_steep_interval(bias,power):
    r=chamber(50,power,bias=bias,n2_rotation="reversible").solve()
    certified(r)
    assert r.stats["energy_knot_corrections"]>0 and r.stats["energy_knot_slopes"]>0
    assert r.stats["floor_nodes"]==0
    assert r.stats.get("cost_N2_rotation_W",0.)==0.
    assert r.metadata["ar_n2_kinetics"]["n2_rotation"]=="reversible"


def test_argon_ablation_is_real_and_keeps_rejection():
    p=chamber(50,100,swp_recovery=False)
    assert variable_class("swp_recovery")=="numerical"
    assert json.loads(p.model.model_dump_json())["parameters"]["swp_recovery"] is False
    r=p.solve()
    assert not r.convergence["converged"] and not r.assessment["numerical_converged"]
    assert r.stats["energy_inner_limit_hits"]>100
    assert r.stats["energy_local_residual"]>2.e-6
    assert "energy_knot_corrections" not in r.stats


@pytest.mark.parametrize("p",[20,200])
def test_argon_stalled_coupling_keeps_state(p):
    r=chamber(p,50).solve()
    certified(r)
    assert r.stats["coupling_relaxation_iteration"]>180
    assert r.stats["coupling_relaxation"]>r.model.parameters.relaxation
    assert not r.stats.get("coupling_restart_iteration")


@pytest.mark.parametrize("p,w,rf",[(20,500,False),(10,100,True),(20,500,True)])
def test_mixed_gas_does_not_switch_physics(p,w,rf):
    calls=[]
    r=chamber(p,w,.5,bias=rf,n2_rotation="forward_only").solve(progress=lambda i,v:calls.append(i))
    certified(r)
    assert r.model.parameters.n2_rotation==r.metadata["ar_n2_kinetics"]["n2_rotation"]=="forward_only"
    assert calls==sorted(set(calls)) and calls[-1]==r.stats["iterations"]
    assert not r.stats.get("rotation_restart_iteration")
    if rf:
        assert r.stats["coupling_restart_iteration"]==180 and "coupling_restart" in r.warnings
    else:
        assert r.stats["coupling_strict_iteration"]>270


def test_incident_repeated_stall_has_one_shared_trace_and_budget(tmp_path):
    # This case has a real incident-power load. Preserve both attempts and
    # distinguish them from the terminal run in the iteration history.
    p=Project.from_template("swp_50ohm").set_parameters(
        gas={"Ar":.5,"N2":.5},pressure=20.,microwave_power=200.,n2_rotation="reversible")
    calls=[]
    r=p.solve(progress=lambda i,v:calls.append((i,v["elapsed"])))
    certified(r)
    assert 0<r.stats["rotation_restart_iteration"]<r.stats["coupling_restart_iteration"]<r.stats["iterations"]
    assert all(y[0]>x[0] and y[1]>=x[1] for x,y in zip(calls,calls[1:]))
    assert calls[-1][0]==r.stats["iterations"]
    assert r.model.parameters.microwave_reference=="incident"
    assert r.model.parameters.n2_rotation=="reversible"
    assert {"coupling_restart","rotation_restart"}<=set(r.warnings)
    r.save(tmp_path/"stalled.h5")
    saved=Result.load(tmp_path/"stalled.h5")
    assert r.solution_id()==saved.solution_id()
    assert saved.metadata["ar_n2_kinetics"]==r.metadata["ar_n2_kinetics"]
    assert saved.stats["coupling_restart_iteration"]==r.stats["coupling_restart_iteration"]
