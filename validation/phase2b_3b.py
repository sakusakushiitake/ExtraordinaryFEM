"""Ar/O2 verification. Run from the repository root with the runtime Python.

Default: fresh E0 sweeps and cold profiles. --sweeps FILE and --profiles FILE
separate trend calculations from the serial performance measurements. The
latter always reruns E0/E1/E2 cold profiles in independent child processes.
For a split run invoke --sweeps and --checks with temporary JSON destinations.
--profiles accepts sweeps and optionally the additional trace_power() paths
(default, safeguard=True), then the checks output, in that order.
"""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import psutil
from extraordinaryfem import Project
from extraordinaryfem.oxygen import MOBILITY_SOURCES, WALL, reduced_mobility, EXCLUDED, mechanism

OUT=Path(__file__).with_name("phase2b_3b_results.json")
SIZES=dict(E0=.006,E1=.0026,E2=.00155)
P=[100,250,500,750,1000]
X=[0.,.01,.1,.3,.5,.7,.9,1.]
LIMITS=dict(element_error=1.e-5,element_local_error=1.e-5,charge_error=1.e-6,current_error=1.e-6,
            poisson_error=1.e-6,species_error=1.e-5,electron_residual=1.e-5,energy_local_residual=2.e-6,
            em_error=1.e-6,combined_energy_error=1.e-3,gas_energy_error=1.e-5,neutral_residual=1.e-5)
FIELDS=("ne","Ar_plus","O2_plus","O_plus","O_minus","potential","Te","Tg","O","O2")
MEANS=("ne_avg","Te_volume_average","Tg_avg","O_minus_avg","Ar_plus_avg","O2_plus_avg",
       "O_plus_avg","O_avg","alpha_inventory","alpha_local_avg","alpha_0")
UNITS="SI; electron temperatures in eV, power in W, fractions molar, pressure sweep in mTorr"


def save(path,data):
    path=Path(path)
    if path!=OUT and ROOT/"validation" in path.resolve().parents:
        raise ValueError("Use a temporary file outside validation for sweep exchange")
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def run(mesh="E0",parent=None,**options):
    project=Project.from_template("icp_ar_o2").set_parameters(size=SIZES[mesh],**options)
    config=project.model.parameters
    base=dict(mesh=mesh,watts=config.microwave_power,x=config.gas["O2"],
              mTorr=config.pressure/.13332,gamma=config.gamma_O,
              threads=int(os.environ["OMP_NUM_THREADS"]),solver=config.charge_solver,
              continuation=parent is not None)
    t=time.perf_counter()
    r=project.solve(initial=parent)
    elapsed=time.perf_counter()-t
    peak=psutil.Process().memory_info().peak_wset/2**20
    s=r.stats
    gates={k:k in s and abs(s[k])<limit for k,limit in LIMITS.items()}
    gates.update(steady=bool(r.convergence["converged"] and s["eta"]==1. and s["inductive_fraction"]==1.
                             and s["pseudo_inverse_dt"]==0.),
                 nonnegative=all(r.nodes[k].min()>=0 for k in FIELDS),
                 cache=s["c2_peak_bytes"]<=320*2**20,
                 norm=s.get("eedf_norm_error",1.)<1e-10,mean_energy=s.get("moment_reconstruction_error",1.)<.01)
    if not config.gas["O2"]:
        gates["pure_Ar"]=not any(np.any(r.nodes[k]) for k in ("O_minus","O_plus","O2_plus","O2","O","O2_a","O_D"))
    pos=max(("Ar_plus","O2_plus","O_plus"),key=lambda k:s[k+"_avg"])
    loc=int(np.argmax(r.nodes["q_mw"]))
    base.update(nodes=len(r.mesh.points),gas_nodes=len(r.mesh.kernel.gas_nodes),
                solution_id=r.solution_id(),total_seconds=elapsed,peak_rss_MiB=peak,
                dominant=pos,absorption_peak_rz_m=r.mesh.points[loc].tolist(),
                stages=r.metadata["continuation_stages"],warnings=r.warnings,
                wafer_flux=r.wafer.summary(0.),stats=s,assessment=r.assessment,
                state=r.metadata["discharge_state"],ledger=r.power_ledger,
                gates=gates,passed=all(gates.values()))
    print(mesh,options,base["threads"],base["nodes"],base["passed"],s["iterations"],
          f'{elapsed:.3f}s {peak:.1f}MiB alpha={s["alpha_inventory"]:.6g}',
          [k for k,v in gates.items() if not v],flush=True)
    return base,r


def sweeps(path):
    data={}
    for axis,grid in (("power",P),("oxygen",X),("pressure",[5,10,20,50,100]),("gamma",[.05,.1,.2,.4])):
        for direction in (["up","down"] if axis in ("power","oxygen") else ["cold"]):
            previous=None
            rows=data[axis+"_"+direction]=[]
            for a in (grid[::-1] if direction=="down" else grid):
                params={"power":{"microwave_power":a},"oxygen":{"gas.O2":a},
                        "pressure":{"pressure":a*.13332},"gamma":{"gamma_O":a}}[axis]
                try:
                    sample,r=run(parent=previous,**params)
                    previous=r if sample["passed"] and direction!="cold" else None
                except (RuntimeError,ValueError,MemoryError,FloatingPointError) as e:
                    print("REJECT",params,str(e),flush=True)
                    sample=dict(passed=False,error=str(e),state="closure_invalid" if "closure" in str(e) else "not_converged")
                    previous=None
                rows.append(dict(value=a,**sample))
                save(path,data)
    return data

def child(mesh,solver,folder):
    info,r=run(mesh,charge_solver=solver)
    folder=Path(folder)
    (folder/"sample.json").write_text(json.dumps(info,allow_nan=False),encoding="utf8")
    ids=r.mesh.kernel.gas_nodes
    np.savez(folder/"fields.npz",**{k:r.nodes[k][ids] for k in FIELDS},vol=r.mesh.kernel.volumes)


def profile(mesh,solver,threads):
    with tempfile.TemporaryDirectory() as directory:
        env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",
                 PYTHONHASHSEED=str(threads+13),PYTHONUTF8="1")
        cmd=[sys.executable,str(Path(__file__).resolve()),"--child",mesh,solver,directory]
        result=subprocess.run(cmd,env=env,check=True)
        info=json.loads((Path(directory)/"sample.json").read_text(encoding="utf8"))
        info["exit_code"]=result.returncode
        with np.load(Path(directory)/"fields.npz") as data:
            return info,{k:v.copy() for k,v in data.items()}


def precision(ref,target):
    w=ref["vol"]
    return {k:float(np.sqrt(w@(ref[k]-target[k])**2/(w@(ref[k]**2)))) for k in FIELDS}


def compare_grid(a,b):
    def difference(v,w):
        return abs(v-w)/abs(w) if w else (0. if not v else None)
    means={k:difference(a["stats"][k],b["stats"][k]) for k in MEANS}
    wafer={k:difference(v["mean"],b["wafer_flux"][k]["mean"]) for k,v in a["wafer_flux"].items()}
    valid=all(x["stats"].get("front_detected") for x in [a,b])
    delta=abs(a["stats"]["front_position"]-b["stats"]["front_position"])/.15 if valid else None
    return dict(relative_averages=means,relative_full_wafer=wafer,front_delta_over_gap=delta,
                targets=dict(averages=all(v is not None and v<=.02 for v in means.values()),
                             wafer=all(v is not None and v<=.03 for v in wafer.values()),
                             front=valid and delta<=.01))


def branches(data,axis):
    pairs=[]
    for a,b in zip(data[axis+"_up"],reversed(data[axis+"_down"])):
        assert a["value"]==b["value"]
        item=dict(value=a["value"],both_converged=a["passed"] and b["passed"])
        if item["both_converged"]:
            delta={}
            for k in (*MEANS,"alpha_s","alpha_s_max"):
                x,y=a["stats"][k],b["stats"][k]
                delta[k]=abs(x-y)/max(abs(x),abs(y),1e-30)
            item.update(relative_changes=delta,over_three_percent=max(delta.values())>.03,
                        temperature_restart=any(st["Tminus_K"]!=0 for q in (a,b) for st in q["stages"]),
                        unaccelerated_retry=any(st.get("unaccelerated") for q in (a,b) for st in q["stages"]))
        pairs.append(item)
    return pairs


def trends(data,direction):
    power=sorted(data["power_"+direction],key=lambda r:r["value"])
    mix=sorted(data["oxygen_"+direction],key=lambda r:r["value"])
    out={}
    if all(a["passed"] for a in power):
        values=[a["stats"]["alpha_inventory"] for a in power]
        out.update(negative_dominant_100=values[0]>1,
                   inventory_falling=all(i>j for i,j in zip(values,values[1:])),
                   electrons_dominant_1000=values[-1]<1,
                   core_at_1000=power[-1]["stats"]["alpha_0"]>1,
                   peak_under_coil_at_1000=power[-1]["absorption_peak_rz_m"][1]>.75*.15,
                   top_quarter_fraction_1000=power[-1]["stats"]["top_quarter_absorption"])
    if all(a["passed"] for a in mix):
        values=[a["stats"]["alpha_inventory"] for a in mix]
        out.update(inventory_increasing=all(i<j for i,j in zip(values,values[1:])),
                   dominant_sequence=[a["dominant"] for a in mix],
                   positive_transition_10_to_90=mix[2]["dominant"]=="O_plus" and mix[-2]["dominant"]=="O2_plus")
    return out


def trace_power(*,safeguard=False):
    """Independent warm-core branch. Continue from the hot-ion reference
    back to Tg, then follow power at fixed Tg closure. Keep the failed
    large-step attempt in the original path, including its residuals.
    """
    r=None
    path=[]
    for temp in (3481.,1600.,900.,650.,500.,400.,350.,0.):
        row,r=run(parent=r,microwave_power=250.,negative_ion_temperature=temp,max_iterations=240)
        path.append(dict(temperature_stage_K=temp,**row))
        if not row["passed"]:return path
    for w in (500,625,700,750,1000):
        opts={"anderson":0} if safeguard and w>=750 else {}
        row,r=run(parent=r,microwave_power=w,max_iterations=240,**opts)
        path.append(row)
        if not row["passed"]:break
    return path


def cross_checks():
    # Distinct physical inputs. Do not mix with the nominal mesh sequence.
    return {label:run(**options)[0] for label,options in (
        ("generator",dict(icp_power_plane="generator",coil_resistance=.3,
                          matching_resistance=.1,wall_conductivity=3.5e7)),
        ("absorbed",dict(icp_power_plane="absorbed",coil_resistance=.15)),
        ("coulomb_isothermal",dict(coulomb="ee_ei",gas_heat=False)))}


def profiles(data,trace=None,alternative=None,checks=None):
    for axis,expected in (("power",P),("oxygen",X)):
        for direct in ("up","down"):
            assert sorted(a["value"] for a in data[axis+"_"+direct])==expected
    assert len(data["pressure_cold"])==5 and len(data["gamma_cold"])==4
    report=dict(reference=WALL,level="L1 trends only, no L3 experimental certification",
                differences="Mapped axisymmetric chamber, bottom annular exhaust, IAA reduced chemistry, low-field ion estimates, no artificial diffusion. Negative ion temperature follows gas in every accepted case.",
                units=UNITS,mesh_size_m=SIZES,interface_spacing_m=.00015,
                limits=LIMITS,reference_commit="92dc668",mobility=MOBILITY_SOURCES,
                K0_cm2_Vs=reduced_mobility().tolist(),mechanism=mechanism().compile().digest,
                reference_model=Project.from_template("icp_ar_o2").model.model_dump(mode="json"),
                reactions=[r.model_dump(mode="json") for r in mechanism().reactions],
                closure=dict(positive_temperature="Tg",negative_temperature="Tg in all primary samples",
                             elemental_diffusion="common reference D at 300 K / 1 atm, T^1.75 / p",
                             gas_heat="elastic recoil and ion work only; wall surface reactions not returned to gas",
                             front="upper alpha=1 crossing on axis in m above wafer",
                             alpha_s="wall area mean",alpha_0="axis at half gap",
                             alpha_inventory="ratio of volume integrals",alpha_local_avg="volume average of local ratio"),
                exclusions=EXCLUDED,sweeps=data,
                protocol="Cold profiles in independent subprocesses. Sweep times and peaks include process history and may overlap regression tests. Continuation restarts explicitly marked. No claim of hysteresis from restarted paths.",
                trends={d:trends(data,d) for d in ("up","down")},
                branch_comparison={a:branches(data,a) for a in ("power","oxygen")})
    if trace is not None or any(not row["passed"] or any(s.get("unaccelerated") for s in row.get("stages",[]))
                                for row in data["power_up"]):
        report["diagnostic_note"]="Additional continuation paths with different numerical settings; not substitutes for the primary samples. Failed steps retained."
        report["separate_thermal_path"]=trace if trace is not None else trace_power()
        report["no_anderson_retry"]=alternative if alternative is not None else trace_power(safeguard=True)
    report["cross_checks"]=checks if checks is not None else cross_checks()
    results=report["cold_profiles"]={}
    field={}
    for m,s,t in [("E0","mixed",6),("E1","mixed",1),("E1","mixed",6),("E1","krylov",6),("E2","mixed",6)]:
        key=f"{m}_{s}_{t}"
        results[key],field[key]=profile(m,s,t)
        save(OUT,report)
    a,b,c="E1_mixed_1","E1_mixed_6","E1_krylov_6"
    deterministic=results[a]["solution_id"]==results[b]["solution_id"]
    errors=precision(field[c],field[b])
    report["E1_precision"]=dict(relative_volume_L2=errors,bitwise_1T_6T=deterministic,
                               passed=deterministic and max(errors.values())<1.e-3)
    report["E1_E2"]=compare_grid(results[b],results["E2_mixed_6"])
    report["performance_targets"]={}
    for k,t,mem in [(b,60.,650.),("E2_mixed_6",180.,1536.)]:
        row=results[k]
        report["performance_targets"][k]=dict(seconds=row["total_seconds"]<=t,rss=row["peak_rss_MiB"]<=mem)
    rows=[*results.values(),*(v for arr in data.values() for v in arr)]
    report["numerical_passes"]=sum(v["passed"] for v in rows)
    report["max_abs_primary_residuals"]={k:max(abs(r["stats"][k]) for r in rows if r["passed"])
                                         for k in LIMITS}
    report["grid_note"]="Relative changes include the negative ion flux even if exponentially suppressed. See wafer_flux in each profile for absolute fluxes."
    report["cross_check_passes"]=sum(v["passed"] for v in report["cross_checks"].values())
    report["samples"]=len(rows)
    save(OUT,report)
    print("Numerical",report["numerical_passes"],"/",len(rows),report["E1_precision"],report["E1_E2"])
    print("SHA-256",hashlib.sha256(OUT.read_bytes()).hexdigest())
    if not report["E1_precision"]["passed"] or not all(v["passed"] for v in rows+list(report["cross_checks"].values())):
        raise SystemExit(1)


if __name__=="__main__":
    if sys.argv[1:2]==["--child"]:child(*sys.argv[2:])
    elif sys.argv[1:2]==["--profiles"]:
        profiles(*(json.loads(Path(arg).read_text(encoding="utf8")) for arg in sys.argv[2:]))
    elif os.environ.get("OMP_NUM_THREADS")!="6" or os.environ.get("OPENBLAS_NUM_THREADS")!="1":
        subprocess.run([sys.executable,*sys.argv],check=True,
                       env=dict(os.environ,OMP_NUM_THREADS="6",OPENBLAS_NUM_THREADS="1"))
    elif sys.argv[1:2]==["--sweeps"]:sweeps(sys.argv[2])
    elif sys.argv[1:2]==["--checks"]:save(sys.argv[2],cross_checks())
    else:
        with tempfile.TemporaryDirectory() as directory:
            profiles(sweeps(Path(directory)/"sweeps.json"))
