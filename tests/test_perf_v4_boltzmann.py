"""Regression checks for parallel V4 and direct Boltzmann solves."""
import os
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np
import pytest

from extraordinaryfem import Project, _core
from extraordinaryfem.chemistry import BUILTIN
from extraordinaryfem.collision_data import CollisionSet
from extraordinaryfem.vibration import heavy_table

pytestmark = pytest.mark.perf


def test_v4_sources(tmp_path):
    root = Path(__file__).resolve().parents[1]
    compiler = root / ".tools/mingw64/bin/g++.exe"
    if not compiler.exists():
        if not shutil.which("g++"):
            pytest.skip("C++ compiler unavailable")
        compiler = Path(shutil.which("g++"))
    src = tmp_path / "sources.cpp"
    src.write_text(r"""
#include "vibration.hpp"
#include <cassert>
#include <iostream>
int main(){
    using namespace ef;
    Fields data;
    std::string key;
    int size;
    while(std::cin>>key>>size){
        data[key].resize(size);
        for(double& x:data[key])std::cin>>x;
    }
    Vibrations v(1,data,{{"vibration",1},{"two_moment_vdf",1},{"gas_temperature",300}});
    for(double T:{300.,950.,1800.}){
        auto b=v.bath(T,1.e21,1.e21,1.e19,1.,2.2);
        for(auto p:{b.eq,v.reconstruct_v4(.14,.004,b),v.reconstruct_v4(.35,.18,b)}){
            auto s=v.v4_sources(p,b);
            Vibrations::Row up{};
            double heat=0.,hi=0.;
            for(int i=1;i<46;++i)for(int j=i+1;j<46;++j){
                int d=j-i;
                double flux=i*j*(b.forward[d]*(p[i]*p[j-1]-b.eq[i]*b.eq[j-1])
                                -b.reverse[d]*(p[i-1]*p[j]-b.eq[i-1]*b.eq[j]));
                up[i]-=flux;up[j]+=flux;
                heat+=flux*(d*(2.*14.324/8065.54429));
            }
            for(int i=8;i<46;++i)hi+=up[i]*(v.E46[i]-(i==8?0.:v.E46[i-1]));
            auto check=[](double x,double ref){
                assert(x==ref || std::abs(x-ref)<1.e-13*std::abs(ref));
            };
            check(s.Q_vv,heat);check(s.S_hi_vv,hi);check(s.S_lo_vv,-heat-hi);
            assert(s.S_lo_vv==-s.Q_vv-s.S_hi_vv);
            if(p==b.eq)assert(!s.Q_vv && !s.S_lo_vv && !s.S_hi_vv && !s.Q_vt_lo && !s.Q_vt_hi);
        }
    }
}
""")
    exe = tmp_path / "sources.exe"
    env = dict(os.environ, PATH=str(compiler.parent)+os.pathsep+os.environ["PATH"])
    subprocess.run([compiler, "-std=c++20", "-O2", "-Icore", "-I.tools/eigen-3.4.0", src, "-o", exe],
                   env=env, cwd=root, check=True)
    payload = "\n".join(f"{k} {len(a)} " + " ".join(map(str, a))
                        for k, a in heavy_table(BUILTIN, v4=True).items())
    subprocess.run([exe], text=True, input=payload, env=env, check=True)


@pytest.mark.parametrize("retain", [True, False])
def test_moments_batch(retain):
    gas = CollisionSet({"Ar": .7, "N2": .3}, bins=600)
    fields = [90., 60., 180., 90.]
    args = gas.density, 0., 0., retain
    kernel = gas.kernel
    for channels in (True, False):
        if channels:
            rows = kernel.moments_batch(gas.quadrature, fields, *args, False)
            refs = [kernel.moments(gas.quadrature, td, *args, False) for td in fields]
        else:
            rows = kernel.direct_batch(fields, *args)
            refs = [kernel.direct(td, *args) for td in fields]
        assert any(r.status == "ok" for r in refs)
        for row, ref in zip(rows, refs, strict=True):
            assert row.status == ref.status and row.stats.keys() == ref.stats.keys()
            for a, b in [(row.F, ref.F), (row.rates, ref.rates), (row.costs, ref.costs),
                         ([row.stats[k] for k in ref.stats], list(ref.stats.values()))]:
                assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
            assert bool(row.F) == (retain and row.status == "ok")


def test_silane_scan_order():
    from extraordinaryfem import silane

    p = Project.from_template("icp_sih4_ar").model.parameters
    net = silane.mechanism().compile()
    blocks, library = silane.collision_library(net, bins=p.energy_cells)
    catalogue = library.pop("products")
    cache = silane.SilaneCache(p, net, blocks, library["manifest_digest"], catalogue)
    args = (0, (.9, .5, 300.)), 3., 4., None
    serial, calls, topology = cache.build(*args)
    batch, batch_calls, batch_topology = cache.build(*args, slots=7)
    assert (batch_calls, batch_topology) == (calls, topology)
    assert batch.knots == serial.knots
    for i in range(len(serial.knots)):
        assert batch.row(i) == serial.row(i)


def solve(project, threads):
    old = _core.rate_threads()
    try:
        _core.set_omp_threads(threads)
        start = perf_counter()
        r = project.solve()
        elapsed = perf_counter()-start
    finally:
        _core.set_omp_threads(old)
    print(threads, elapsed, len(r.mesh.kernel.gas_nodes), {k: v for k, v in r.stats.items()
          if k in ("iterations", "seconds_neutral_vibration", "seconds_prepare_direct",
                   "Tg_max", "vibration_T_max", "vibration_T_high_max", "vibration_vv_W")
          or k.endswith("_error")})
    assert r.convergence["converged"]
    return r, elapsed


def test_kang_2T_hp_6mm():
    project = Project.from_template("kang_2011").with_ar_n2_physics(
        "high_pressure", pressure="2000 mTorr", gas={"Ar": .5, "N2": .5},
        gas_heat=True, size=.006, max_iterations=800, relaxation=.25)
    single, t1 = solve(project, 1)
    multi, tn = solve(project, 16)
    print("V4 chamber speedup", t1/tn)
    # 6edb5f6 reference, with tolerance for the changed Newton trajectory.
    baseline = dict(Tg_max=716.97956654, vibration_T_max=6286.77606486,
                    vibration_T_high_max=25372.96788942, vibration_vv_W=7.638329637)
    for key, value in baseline.items():
        assert single.stats[key] == multi.stats[key]
        assert multi.stats[key] == pytest.approx(value, rel=.001)
    for key in ("Tg", "Tv", "Tv_high", "ev_lo", "ev_hi", "q_vv"):
        assert single.nodes[key].tobytes() == multi.nodes[key].tobytes()
    assert multi.stats["vibration_newton_residual"] <= 1.e-9
    for key in ("vibration_error", "vibration_lo_error", "vibration_hi_error",
                "gas_energy_error", "energy_error", "particle_error"):
        assert abs(multi.stats[key]) < .001


def test_icp_sih4_ar_4mm():
    project = Project.from_template("icp_sih4_ar").set_parameters(size=.004)
    r, _ = solve(project, 16)
    assert r.stats["direct_solves"] == 3176
    assert r.stats["witness_growth_error"] == pytest.approx(.006801146405197953, rel=1.e-6)
    for key in ("Si_ledger_error", "energy_error", "gas_energy_error", "charge_error",
                "element_error", "mass_error", "species_error"):
        assert abs(r.stats[key]) < .001
    for group in ("growth", "mobility", "diffusion", "conductivity", "major", "loss", "trace"):
        limit = {"major": .02, "loss": .02, "trace": .05}.get(group, .01)
        assert r.stats[f"witness_{group}_error"] <= limit
