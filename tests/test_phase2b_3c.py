"""Oxygen certification, provenance, geometry scaling and channel audit."""
from types import SimpleNamespace
import numpy as np
import pytest

from extraordinaryfem import Project,Result,oxygen as o,refinement,studies
from extraordinaryfem.result import Wafer,FLUX_ABS
from validation.phase2b_3c import audit


def project(**kw):
    return Project.from_template("icp_ar_o2").set_parameters(**kw)


@pytest.fixture(scope="module")
def hot():
    r=project().solve()
    assert r.convergence["converged"]
    return r


@pytest.mark.slow
@pytest.mark.parametrize("key",[*o.STRICT_LIMITS,*o.CACHE_LIMITS,"worst_power_error",
                                "eta","inductive_fraction","pseudo_inverse_dt","witness_checks"])
def test_required(hot,key):
    stats=dict(hot.stats)
    stats.pop(key)
    assert not o.certification(stats,hot.nodes,True)[key]
    stats[key]=np.nan
    assert not o.certification(stats,hot.nodes,True)[key]
    if key in o.STRICT_LIMITS:
        stats[key]=-o.STRICT_LIMITS[key]
        assert not o.certification(stats,hot.nodes,True)[key]
    if key in o.CACHE_LIMITS:
        stats[key]=o.CACHE_LIMITS[key]
        assert o.certification(stats,hot.nodes,True)[key]
        stats[key]=np.nextafter(stats[key],np.inf)
        assert not o.certification(stats,hot.nodes,True)[key]


@pytest.mark.slow
def test_downgrade(hot):
    nodes=hot.nodes|{"O_minus":np.array(hot.nodes["O_minus"])}
    nodes["O_minus"][0]=-1.e-250
    r=SimpleNamespace(stats=hot.stats|dict(witness_growth_error=.02),nodes=nodes,
                      model=hot.model,metadata={},warnings=[])
    o.certify(r)
    # Failed post-finish checks are reported separately; the solver outcome is kept.
    assert r.stats["converged"]==hot.stats["converged"] and r.stats["post_finish_failed_O_minus"]==1.
    assert not r.metadata["oxygen_audit"]["passed"] and "O_minus" in r.metadata["oxygen_audit"]["failed"]
    assert r.stats["post_finish_failed_witness_growth_error"]==1.
    assert "rate_cache_accuracy" in r.warnings and "post_finish_check_failed" in r.warnings
    assert "gas_energy_error" not in o.certification(r.stats,r.nodes,False)


@pytest.mark.slow
def test_isothermal_continuation(hot,tmp_path):
    assert np.ptp(hot.nodes["Tg"][hot.mesh.kernel.gas_nodes])>1.
    cold=project(gas_heat=False,gas_temperature=350.).solve(initial=hot)
    assert cold.convergence["converged"] and np.all(cold.nodes["Tg"]==350.)
    assert cold.metadata["effective_initial"]=="continuation"
    assert cold.metadata["requested_initial"]["parent_solution_id"]==hot.solution_id()
    assert not cold.metadata["parent_discarded"]
    assert Result.load(cold.save(tmp_path/"cold.h5")).assessment["converged"]


@pytest.mark.slow
def test_moments_and_walls(hot):
    s=hot.stats
    assert s["request_peak_vertices"]<len(hot.mesh.kernel.gas_nodes)
    assert s["temporary_peak_bytes"]==1024*s["request_peak_vertices"]
    assert all(s[k]>0 for k in ("R_att_s","R_det_s","R_mutual_s"))
    for name in ("charge_factor","charge_solve","j_apply","h_factor","gcr_ortho","chem_eval","moment_interp"):
        assert s["seconds_"+name]>0
    assert s["dielectric_current_max_relative"]<1.e-9
    assert abs(sum(s[f"wall_{k}_current_A"] for k in ("wafer","window","side","inlet","exit")))<1.e-6*s["positive_current_A"]
    assert ((hot.nodes["window_drop"]>0)&(hot.nodes["ground_drop"]>0)).any()
    worst=hot.metadata["moment_witness_worst"]
    assert worst["error"]==s["witness_error"] and sum(worst["composition"].values())==pytest.approx(1.)
    assert min(worst["rz_m"][0],worst["Te"])>=0


def test_aggregate_and_signed_witness():
    values=dict(ionization_N=1.,attachment_N=1.,mobility_N=1.,diffusion_N=1.,
                mobility_ac_real_N=1.,mobility_ac_imag_N=-1.)
    values.update(dict.fromkeys(["k/Ar/31","k/O/17","k/O2/1","k/O2/52"],1.))
    o.aggregate_losses(values,{"costs":{"Ar/1":1.,"O2/45":2.,"O/1":3.,"O2/52":9.}})
    assert values["loss/O2"]==2.
    used=values|{"attachment_N":1.1,"loss/O":4.}
    rows={k:e for _,k,e,*_ in o.witness_errors(used,values,SimpleNamespace(x=(.3,.2,.5)))}
    assert rows["net_N"]==pytest.approx(.05) and rows["loss/O"]==pytest.approx(1/3)
    assert {"loss/Ar","loss/O","loss/O2","ionization_N","attachment_N"}<=rows.keys()


@pytest.mark.slow
def test_path_provenance(hot):
    a=dict(start_state="parent_a",effective_initial_hash="x",branch_independent=False,parent_discarded=True)
    b=a|dict(start_state="parent_b")
    assert not studies._different_starts(a,b)
    assert not studies._different_starts(a,b|dict(effective_initial_hash="other"))
    assert not studies._different_starts(dict(effective_initial_hash="x"),dict(effective_initial_hash="x"))
    assert studies.compatible(hot.model,project(**{"gas.O2":.1}).model)
    assert not studies.compatible(hot.model,Project.from_template("icp_300mm").model)
    keys={"stats.alpha_inventory","stats.alpha_s_max","stats.alpha_0","stats.O_avg","wafer.O_flux.mean"}
    assert keys<=set(refinement.defaults(hot)) and keys<=studies.RESPONSE.keys()
    assert hot.model.parameters.electron_transport=="eedf"
    assert project(electron_transport="einstein").model.parameters.electron_transport=="eedf"


def test_flux_floor():
    def info(size):
        return Wafer(dict(r=np.array([0.,.15]),O_minus_flux=np.array([0.,size])),0.).uniformity("O_minus_flux")
    tiny=info(1.e-190)
    assert tiny["std"]>0 and tiny["cv"] is None and tiny["underflow"]
    assert not info(1.e20)["underflow"] and info(1.e20)["cv"]>0.
    assert refinement.mesh_error(1.e-190,1.e-188,.03,FLUX_ABS)<=.03
    assert refinement.mesh_error(105.,100.,.03,FLUX_ABS)>.03


def test_sr_source_and_stoichiometry():
    assert list(audit()["channels"])==[f"O2/{i}" for i in range(44,48)]
    for mode in ("off","O2/44","O2/45"):
        net=o.mechanism(sr=mode).compile()
        assert sum(f"impact_O2_{i}" in net.reactions for i in range(44,48))==int(mode!="off")
        assert "impact_O2_43" in net.reactions
        assert not (np.asarray(net.A)@(np.asarray(net.plus)-np.asarray(net.minus)).T).any()
