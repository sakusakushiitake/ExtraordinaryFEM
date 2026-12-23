"""Historical archive script tied to commit 354cb16~1.

Stage 0. Run with the project Python on an otherwise idle Windows host.

One blocking child per solve. No cross-process cache, threads pinned before
NumPy or the native module loads. Cold/warm timings exclude import, seed file
I/O and reporting. No prior fields are required; C4c-2 supplies only the
pressure protocol and reference hashes. Use a fresh scratch directory.
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time

import psutil

ROOT=Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0,str(ROOT))
from validation._historical import require_historical_inputs
OUT=Path(__file__).with_suffix(".json")
REFERENCE=ROOT/"validation"/"phase2b_4c2_results.json"
SCRATCH=ROOT/"runs"/"phase4"
PROTOCOL="stage0-r1-serial-v1"
BASE=dict(size=.005,max_iterations=900,chemistry_profile="r1_physical",h2_plus_model="explicit")
STRICT=dict(tolerance=1.e-9,r1_linear_tolerance=1.e-8)
B2=dict(size=.005,max_iterations=640,chemistry_profile="r1_physical",h2_plus_model="qssa",
        inlet_bc="fixed_mole_fraction",deposition_wall="wafer_only",outlet_backflow_policy="inert_reservoir")
COUNTERS=("charge_factorizations","charge_linear_calls","charge_started_with_factor","charge_retries",
          "charge_first_steps","charge_retry_steps","charge_krylov_steps","charge_repeat_factors",
          "charge_fallback_count","charge_step_resets","charge_chi_resets","charge_true_rejections",
          "charge_breakdowns","charge_double_fallbacks","factor_reuses","anderson_resets","anderson_accepted",
          "front_flips","front_reset_steps","prepare_vertices","direct_solves","interpolation_hits")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT)


def provenance():
    from extraordinaryfem import _core
    ninja=(ROOT/"build/build.ninja").read_text()
    flags=re.search(r"coupled_driver[.]cpp[.]obj:.*?\n  FLAGS = ([^\n]*)",ninja,re.S)[1]
    diff=git("diff","--no-ext-diff","--binary","HEAD","--",".",":!validation/phase4_baseline.json")
    return dict(git_head=git("rev-parse","HEAD").decode().strip(),dirty=bool(git("status","--porcelain")),
        diff_sha256=sha(diff),
        runtime_and_tests_sha256=sha(git("diff","--no-ext-diff","--binary","HEAD","--","core","extraordinaryfem","tests")),
        pyd_sha256=sha(Path(_core.__file__).read_bytes()),compiler_flags=flags,
        protocol_id=PROTOCOL,threads=_core.rate_threads(),openblas_threads=int(os.environ["OPENBLAS_NUM_THREADS"]),
        hashseed=os.environ["PYTHONHASHSEED"])


def isolation():
    # Do not compete with other Python workers. The controller and the
    # Windows venv launchers are ancestors of the one solving process.
    ours=psutil.Process()
    ancestors={p.pid for p in [ours,*ours.parents()]}
    other=[p.pid for p in psutil.process_iter(["name"])
           if p.pid not in ancestors and (p.info["name"] or "").lower() in ("python.exe","pythonw.exe")]
    if other:raise RuntimeError(f"Other Python processes active: {other}")


def diagnostic_solve(p,initial,refine):
    # Same equation residual retry, even if the strict one-sided test
    # rejected the first solution. This never certifies the parent.
    from extraordinaryfem import Result,power,silane
    from extraordinaryfem.project import record_execution
    mesh=p.mesh()
    if not refine:
        # Forensic field replay only. No mutation of Result, no relaxation of
        # its continuation guard, no exposure as a product continuation.
        from types import SimpleNamespace
        candidate=initial
        if mesh.digest!=candidate.mesh.digest:raise ValueError("Different B2 grid")
        def fields(target):
            if target.digest!=mesh.digest:raise ValueError("Incorrect diagnostic grid")
            return silane.seed(candidate.nodes,target,silane.SpeciesLayout(candidate.model.parameters))
        initial=SimpleNamespace(initial_state=fields,model=candidate.model,
                                metadata=candidate.metadata,solution_id=candidate.solution_id)
    raw,meta=silane.solve(p.model,mesh,initial,None,residual_retry=refine)
    if not refine:
        meta.update(effective_initial="uncertified_B2_field_replay",branch_independent=False)
    raw["warnings"].extend(w["code"] for w in p.validate()["warnings"])
    r=Result(p.model,mesh,raw,meta)
    power.audit(r)
    silane.certify(r)
    record_execution(r)
    r.metadata["solution_id"]=r.solution_id()
    return r


def worker(tag,params,parent,threads,refine):
    sys.path.insert(0,str(ROOT))
    from extraordinaryfem import Project,Result,silane
    from validation.phase2b_4b2 import write
    isolation()
    entry=provenance()
    assert entry['threads']==threads and entry['openblas_threads']==1
    p=Project.from_template("icp_sih4_ar").set_parameters(**params)
    initial=Result.load(SCRATCH/(parent+".h5")) if parent else None
    forensic=initial is not None and not refine and not initial.convergence["converged"]
    entry["parent_certified"]=initial.convergence["converged"] if initial else None
    entry["diagnostic_only"]=bool(forensic or refine)
    if forensic:
        failed={k for k,v in initial.metadata["certification_status"].items() if v!="passed"}
        if not (tag.startswith("B2_") and initial.metadata["stationary_residual_passed"]
                and initial.metadata["element_balance_passed"] and failed=={"strict_utilization","utilization"}):
            raise ValueError("Unusable parent: "+parent)
        entry["product_continuation"]="blocked_strict_utilization"
    entry.update(tag=tag,parameters=params,model_hash=sha(p.model.model_dump_json().encode()),
        parent=parent,parent_solution_id=initial.solution_id() if initial else None,
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
    start=time.perf_counter()
    r=diagnostic_solve(p,initial,refine) if (refine or forensic) else p.solve(initial=initial)
    seconds=time.perf_counter()-start
    peak=psutil.Process().memory_info().peak_wset/2**20
    isolation()
    m=r.metadata
    s=r.stats
    times={k:v for k,v in s.items() if k.startswith("seconds_")}
    counts={k:int(s.get(k,0)) for k in COUNTERS}
    prep={k.removeprefix("seconds_"):v for k,v in times.items()
          if k.startswith(("seconds_cache_","seconds_prepare_")) and k!="seconds_prepare_provider"}
    charge={k:times["seconds_"+k] for k in ("charge_factor","charge_solve","charge_japply",
            "charge_fallback","h_factor","h_solve","gcr_ortho","charge_other")}
    assert abs(sum(prep.values())-s["seconds_prepare"])<1.e-7
    assert abs(sum(charge.values())-s["seconds_linear"])<1.e-7
    assert min(*prep.values(),*charge.values())>=-1.e-6
    assert counts["charge_krylov_steps"]==counts["charge_first_steps"]+counts["charge_retry_steps"]
    si=m["ledger"]["Si"]
    entry.update(seconds=seconds,peak_RSS_MiB=peak,nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),
        solution_id=r.solution_id(),mesh_hash=r.mesh.digest,iterations=int(s["iterations"]),
        effective_initial=m["effective_initial"],effective_initial_hash=m["effective_initial_hash"],
        parent_discarded=m["parent_discarded"],stages=m["continuation_stages"],
        collision_manifest_sha256=m["collision_manifest_sha256"],audit_version=m["audit_version"],
        converged=r.convergence["converged"],status=m["certification_status"],warnings=r.warnings,
        assessment=r.assessment,reasons=m["blocking_reasons"],timers=times,counts=counts,
        prepare_exclusive_s=prep,linear_exclusive_s=charge,stats=s,ledger=m["ledger"],
        silicon_signed_s=sum(si[k] for k in ("wafer","chamber","exhaust","storage"))-si["actual"],
        silicon_species_signed_s={name:s["Si_species_signed_s_"+str(i)]
          for i,name in enumerate(silane.SpeciesLayout(p.model.parameters).fields) if i},
        utilization_resolution_atoms_s=m["utilization_resolution_atoms_s"])
    back=Result.load(r.save(SCRATCH/(tag+".h5")))
    assert back.solution_id()==entry["solution_id"] and back.convergence==r.convergence
    assert back.assessment==r.assessment
    assert all(back.metadata["certification_status"][k]==v for k,v in entry["status"].items())
    write(SCRATCH/(tag+".json"),entry)
    print(tag,round(seconds,3),round(peak,1),entry["iterations"],entry["converged"],
          si["eta_actual"],entry["status"]["witness_pairs"],entry["status"]["strict_utilization"],flush=True)


def cases(old):
    def run(tag,options,seed="",threads=6,refine=False):
        return (tag,options,seed,threads,refine)
    for t in (6,1):
        yield run("E1_CE_"+str(t)+"T",BASE|dict(size=.00155),threads=t)
    yield run("E2_CE_cold",BASE|dict(size=.00092))
    for mode in ("CE","MS"):
        seed="A1_"+mode
        yield run(seed,BASE|old[seed]["options"])
        yield run("E2_"+mode+"_transfer",BASE|old["E2_"+mode]["options"],seed)
    path=[]
    key="signed280.0"
    while key!="A1_CE":
        path.append(key)
        key=old[key]["seed"]
    for tag in reversed(path):
        yield run(tag,BASE|old[tag]["options"],old[tag]["seed"])
    # Original QSSA inlet comparison. Reuse the common 50 W seed and
    # independently rerun each path, including its tighter endpoint retry.
    for suffix,tol in (("",{}),("_strict",STRICT)):
        cold="B2_50"+suffix
        yield run(cold,B2|tol)
        # Keep an exhausted 640-step cold trial. Increase the iteration
        # budget only, never the tolerance, before attempting continuation.
        if suffix:
            cold="B2_50_strict_long"
            tol=tol|dict(max_iterations=1200)
            yield run(cold,B2|tol)
        mid="B2_100"+suffix
        yield run(mid,B2|tol|dict(microwave_power=100.),cold)
        for tag,parent in (("B2_old",mid),("B2_direct",cold)):
            yield run(tag+suffix,B2|tol|dict(microwave_power=350.),parent)
            if not suffix:
                yield run(tag+"_retry",B2|STRICT|dict(microwave_power=350.),tag,refine=True)


    # Separate controlled recheck: start with the same certified 50 W
    # field, retry 50 W at strict tolerances, then keep the strict settings.
    yield run("B2_seed_retry",B2|STRICT,"B2_50",refine=True)
    yield run("B2_mid_retry",B2|STRICT|dict(microwave_power=100.),"B2_seed_retry")
    for tag,parent in (("B2_from_mid","B2_mid_retry"),("B2_from_seed","B2_seed_retry")):
        yield run(tag,B2|STRICT|dict(microwave_power=350.),parent)
    for tag,parent in (("B2_old_strict_endpoint","B2_100"),("B2_direct_strict_endpoint","B2_50")):
        yield run(tag,B2|STRICT|dict(microwave_power=350.),parent)


def report(rows,old):
    blocked={k:v for k,v in rows.items() if v.get("blocked")}
    rows={k:v for k,v in rows.items() if not v.get("blocked")}
    totals={}
    for mode in ("CE","MS"):
        seed=rows["A1_"+mode]
        fine=rows["E2_"+mode+"_transfer"]
        totals[mode]=dict(seed_seconds=seed["seconds"],fine_seconds=fine["seconds"],
                          total_seconds=seed["seconds"]+fine["seconds"],
                          peak_RSS_MiB=max(seed["peak_RSS_MiB"],fine["peak_RSS_MiB"]))
    rejected=rows["signed280.0"]
    def same(k):return rows[k]["solution_id"]==old[k]["solution_id"]
    checks=dict(A1_MS=same("A1_MS"),signed260=same("signed260.0"),
        E1_threads=rows["E1_CE_1T"]["solution_id"]==rows["E1_CE_6T"]["solution_id"],
        baseline=all(row["converged"] for k,row in rows.items() if not k.startswith("B2") and k!="signed280.0"),
        rejected=not rejected["converged"] and rejected["status"]["witness_pairs"]=="not_evaluated"
            and rejected["status"]["strict_utilization"]=="passed" and "witness_unavailable" in rejected["warnings"]
            and not {"rate_cache_accuracy","silicon_budget"}.intersection(rejected["warnings"]),
        budget=all(row["stats"]["c2_peak_bytes"]<=320*2**20 for row in rows.values()),
        B2=all(not row["assessment"]["operating_point_valid"] and
            ("silicon_budget" in row["warnings"])==(row["status"]["strict_utilization"]=="failed")
            for k,row in rows.items() if k.startswith("B2")),
        binary=len({v["pyd_sha256"] for v in rows.values()})==1,
        runtime_and_tests=len({v["runtime_and_tests_sha256"] for v in rows.values()})==1)
    data=dict(protocol_id=PROTOCOL,blocked=blocked,measurement_diffs=sorted({v["diff_sha256"] for v in rows.values()}),
        replay_note="An uncertified 100 W parent blocks normal continuation. B2 field replay is restricted to a strict one-sided rejection with all other checks passing. No product guard is bypassed by Project.solve().",
        runtime_diff_scope="git diff --no-ext-diff --binary HEAD -- core extraordinaryfem tests",system=platform.platform(),cpu=platform.processor(),
        cpu_count=psutil.cpu_count(),physical_cores=psutil.cpu_count(logical=False),
        diff_scope="git diff --binary HEAD excluding only the generated phase4_baseline.json",
        method="One blocking Python subprocess per solve. solve wall time and Windows peak working set before serialization. No concurrent campaign.",
        timer_contract="prepare_exclusive_s sums to seconds_prepare including direct. linear_exclusive_s sums to seconds_linear. Failed first attempt and discarded GCR times overlap the latter.",
        reference_sha256=sha(REFERENCE.read_bytes()),transfer=totals,checks=checks,cases=rows)
    OUT.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    print(checks,sha(OUT.read_bytes()),flush=True)
    if not all(checks.values()):raise SystemExit(1)


def main():
    if sys.argv[1:2]==["worker"]:
        return worker(*json.loads(sys.argv[2]))
    require_historical_inputs(Path(__file__).name,[REFERENCE])
    isolation()
    old=json.loads(REFERENCE.read_text(encoding="utf8"))["cases"]
    SCRATCH.mkdir(exist_ok=True,parents=True)
    rows={}
    for task in cases(old):
        tag,opts,parent,threads,refine=task
        if parent and (rows[parent].get("blocked") or (not refine and not rows[parent]["converged"]
                and any(k not in ("strict_utilization","utilization") and v!="passed"
                        for k,v in rows[parent]["status"].items()))):
            if not tag.startswith("B2_"):raise ValueError("Missing verified seed: "+parent)
            rows[tag]=dict(tag=tag,blocked="required stationary initial field unavailable",parent=parent)
            continue
        path=SCRATCH/(tag+".json")
        if not path.exists() or "--resume" not in sys.argv:
            env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",PYTHONHASHSEED=str(threads))
            subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"worker",json.dumps(task)],
                           cwd=ROOT,check=True,env=env)
        row=json.loads(path.read_text(encoding="utf8"))
        assert row["parameters"]==opts and row["threads"]==threads and row["parent"]==parent
        assert not parent or row["parent_solution_id"]==rows[parent]["solution_id"]
        rows[tag]=row
    report(rows,old)


if __name__=="__main__":main()
