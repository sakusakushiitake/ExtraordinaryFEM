"""Two-moment closure on the complete Morse ladder."""
from pathlib import Path
import os
import shutil
import subprocess

import numpy as np
import pytest

from extraordinaryfem import Project
from extraordinaryfem.chemistry import BUILTIN
from extraordinaryfem.network import ar_n2_mechanism
from extraordinaryfem.vibration import heavy_table, v4_tables
from validation import ar_n2_kinetics_benchmark as bench
from validation import benchmark_vdf_46level as ref


def test_controls():
    project = Project.from_template("kang_2011")
    for changes in ({}, {"gas": {"Ar": 1.}, "vibration_model": "transport"}):
        with pytest.raises(ValueError):
            project.set_parameters(vibration_vdf="two_moment", **changes)
    for template in ("icp_ar_o2", "icp_sih4_ar"):
        with pytest.raises(ValueError):
            Project.from_template(template).set_parameters(vibration_vdf="two_moment", vibration_model="transport")
    assert sum(a.nbytes for a in v4_tables().values()) < 540000
    assert not v4_tables().keys() & heavy_table(BUILTIN).keys()


@pytest.mark.slow
def test_checkpoint(tmp_path):
    project = Project.from_template("kang_2011").set_parameters(
        size=.006, max_iterations=3, vibration_model="transport", vibration_vdf="two_moment",
        gas_model="mixture", gas_heat=True, vv_rate_model="ssh_resonant")
    path = tmp_path / "restart.npz"
    first = project.solve(checkpoint=path)
    with np.load(path) as data:
        gas = first.mesh.kernel.gas_nodes
        np.testing.assert_array_equal(first.nodes["ev_hi"][gas], data["vibration_energy_hi"])
    resumed = project.solve(checkpoint=path, resume=True)
    assert resumed.metadata["resumed_at"] == 3
    assert np.all(resumed.nodes["ev_hi"][gas] >= 0)


def test_adaptive_tables():
    from extraordinaryfem.local_rates import plasma_provider

    project = Project.from_template("kang_2011").set_parameters(
        vibration_model="transport", rate_cache="adaptive", vibration_vdf="two_moment",
        vv_rate_model="legacy_surrogate")
    table, _, _ = plasma_provider(project.model)
    assert table["rx_vib_rate_model"].item() == 2
    assert v4_tables().keys() <= table.keys()
    seed = project.set_parameters(vibration_model="off", vv_heating=False)
    assert seed.model.parameters.vibration_vdf == "boltzmann"


def test_legacy():
    project = Project.from_template("kang_2011").set_parameters(
        size=.006, max_iterations=3, vibration_model="transport", vv_heating=True)
    explicit = Project(project.model).set_parameters(vibration_vdf="boltzmann", vv_rate_model="ssh_suppressed")
    assert project.model.model_dump_json() == explicit.model.model_dump_json()
    params = explicit.model.parameters.model_dump()
    assert params["vibration_vdf"] == "boltzmann" and params["vv_rate_model"] == "ssh_suppressed"
    a, b = project.solve(), explicit.solve()
    assert "ev_hi" not in b.nodes
    for name in a.nodes:
        assert a.nodes[name].tobytes() == b.nodes[name].tobytes()


# Exercise the production header without adding a test-only Python ABI.
@pytest.mark.slow
def test_native(tmp_path):
    root = Path(__file__).resolve().parents[1]
    compiler = root / ".tools/mingw64/bin/g++.exe"
    if not compiler.exists():
        if not shutil.which("g++"):
            pytest.skip("C++ compiler unavailable")
        compiler = Path(shutil.which("g++"))
    src = tmp_path / "probe.cpp"
    src.write_text(r"""
#include "vibration.hpp"
#include <iostream>
#include <iomanip>
int main(){
    using namespace ef;
    Fields data;
    std::string name;
    int n;
    while(std::cin>>name && name!="end"){
        std::cin>>n;
        auto& row=data[name];row.resize(n);
        for(double& x:row)std::cin>>x;
    }
    Vibrations vib(1,data,{{"vibration",1},{"two_moment_vdf",1},{"gas_temperature",300}});
    double lo,hi,T,Te,ar,n2,N;
    std::cout<<std::setprecision(17);
    while(std::cin>>lo>>hi>>T>>Te>>ar>>n2>>N){
        Vibrations::Row p;
        try {
            vib.reconstruct_v4(lo,hi,T,p,Te,N/n2);
        } catch(const std::invalid_argument&){std::cout<<"invalid\n";continue;}
        auto s=vib.v4_sources(lo,hi,T,ar,n2,N,1.,Te);
        for(double x:p)std::cout<<x<<" ";
        std::cout<<s.Q_vv<<" "<<s.S_lo_vv<<" "<<s.S_hi_vv<<" "<<s.Q_vt_lo<<" "<<s.Q_vt_hi
                 <<" "<<s.diss_rate<<" "<<s.diss_energy<<"\n";
    }
}
""")
    exe = tmp_path / "probe.exe"
    env = dict(os.environ, PATH=str(compiler.parent)+os.pathsep+os.environ["PATH"])
    subprocess.run([compiler, "-std=c++20", "-Icore", "-I.tools/eigen-3.4.0", src, "-o", exe],
                   check=True, cwd=root, env=env)
    data = heavy_table(BUILTIN, v4=True)
    payload = [f"{key} {len(a)} " + " ".join(map(str, a)) for key, a in data.items()] + ["end"]
    cases = []
    rng = np.random.default_rng(46)
    for T, Te, atoms in [(300., 1., .001), (950., 3., .03), (1800., 2.2, .01)]:
        c = ref.Case("native", 60., .5, T, Te, 1.e17, atoms)
        moments = [ref.thermal(T) @ ref.BANDS, (.14, .004), (0., 0.), (0., ref.E[-1]), (ref.E[7], 0.)]
        moments.extend(rng.dirichlet(np.ones(3), 12)[:, :2]*ref.E[[7, 45]])
        for i, (lo, hi) in enumerate(moments):
            cases.append((c, lo, hi, i == 0))
            payload.append(f"{lo} {hi} {T} {Te} {c.density-c.n2} {c.n2} {atoms*c.n2}")
    payload.append("2 9 300 2 1 1 1")
    lines = subprocess.check_output([exe], input="\n".join(payload), text=True, env=env).splitlines()
    assert lines.pop() == "invalid"
    for line, (c, lo, hi, thermal) in zip(lines, cases, strict=True):
        values = np.fromstring(line, sep=" ")
        p, rates = values[:46], values[46:]
        np.testing.assert_allclose(p, ref.reconstruct(c, lo, hi), atol=1.e-12, rtol=0)
        assert p.min() >= 0 and abs(p.sum()-1) < 1.e-14
        np.testing.assert_allclose(p @ ref.BANDS, [lo, hi], atol=1.e-13, rtol=0)
        s = ref.sources(c, lo, hi)
        expected = [s[k] for k in ("Q_VV", "VV_lo", "VV_hi", "Q_VT_lo", "Q_VT_hi")]
        np.testing.assert_allclose(rates[:5], expected, rtol=1.e-10, atol=1.e-10)
        assert abs(sum(rates[:3])) <= 5.e-16*max(abs(rates[:3]))
        if thermal:
            assert not rates[:5].any()
        vt, vv = ref.escape(c)
        loss = p[-1]*(vt + vv @ p[1:])
        np.testing.assert_allclose(rates[5:], [loss, loss*ref.E[-1]+p[-1]*(vv*p[1:]) @ np.diff(ref.E)])


@pytest.mark.slow
@pytest.mark.parametrize("case", ["50 mTorr", "60 Pa", "2 Torr", "Singh"])
def test_chamber(case):
    params = dict(size=.006, gas_heat=True, vibration_model="transport", vv_heating=True,
                  max_iterations=800, tolerance=1.e-5, n2_predissociation="iaa_full")
    if case == "Singh":
        project = bench.build_singh_2000_model(power_W=400., **params)
    else:
        fraction = .2 if case == "50 mTorr" else .5
        project = Project.from_template("kang_2011").set_parameters(
            pressure=case, gas={"Ar": 1-fraction, "N2": fraction}, relaxation=.25,
            n2_plus_closure="two_group",
            mechanism=ar_n2_mechanism(fix_n_plus=True, pooling_heat="pintassilgo_2017"), **params)
    for model in ("boltzmann", "two_moment"):
        r = project.set_parameters(vibration_vdf=model).solve()
        s = r.stats
        print(case, model, {k: s.get(k) for k in ("iterations", "vibration_T_max", "vibration_T_high_max",
              "Tg_max", "vibration_vv_W", "p14_24_avg", "vibration_error", "vibration_lo_error",
              "vibration_hi_error", "gas_energy_error")}, "VT only", s["vibration_vt_W"]-s["vibration_vv_W"])
        assert r.convergence["converged"]
        assert abs(s["vibration_vv_W"]-s["gas_vv_W"]) < 1.e-12
        for key in ("vibration_error", "gas_energy_error"):
            assert abs(s[key]) < .001
        if model == "boltzmann":
            continue
        for key in ("vibration_lo_error", "vibration_hi_error"):
            assert abs(s[key]) < .001
        nodes = r.mesh.kernel.gas_nodes
        lo, hi = (r.nodes[key][nodes] for key in ("ev_lo", "ev_hi"))
        assert min(lo.min(), hi.min()) >= 0
        assert np.max(lo/ref.E[7]+hi/ref.E[-1]) <= 1
        assert "vibration_energy_hi" in r.initial_state()
        assert abs(s["cost_N2_vibration_W"]-s["vibration_input_W"]) < 1.e-8
        assert abs(s["cost_N2_superelastic_W"]+s["superelastic_W"]) < 1.e-8
        assert s["vibration_diss_W"] >= 0
        assert 0 <= s["p14_24_avg"] <= 1
        # The conditional mean may hit E8 exactly (delta at v=8).
        for i in nodes[::max(1, len(nodes)//8)]:
            c = ref.Case("node", 60., .5, r.nodes["Tg"][i], r.nodes["Te"][i], r.nodes["ne"][i],
                         r.nodes["N"][i]/r.nodes["N2"][i])
            p = ref.reconstruct(c, r.nodes["ev_lo"][i], r.nodes["ev_hi"][i])
            assert r.nodes["p14_24"][i] == pytest.approx(p[14:25].sum(), abs=1.e-12)
