"""Measured wall time and peak process RSS. Each observation runs in its own process.

Usage from workspace root: python -m validation.performance --repetitions 5
Times include discretization, factorization and solution for the specified
operator, but exclude importing Python modules and generating common inputs.
No COMSOL license or equivalent coupled OSS case is assumed.
"""
from __future__ import annotations
import argparse
import datetime
import json
import logging
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import psutil

CASES={"coax":["tm","mfem"],"poisson":["native","scikit-fem"],
       "swarm":["native","bolos"],"coupled":["swp_300mm"],"sweep":["cold","continued"],
       "fixed_load":["quadratic","resolves"],"rf_cycles":["anderson","bdf2"]}
HERE=Path(__file__).resolve().parent

def peak():
    mem=psutil.Process().memory_info()
    if hasattr(mem,"peak_wset"):return mem.peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)

def coax(kind):
    # n=47 / 32 produces <=1.3e-4 absolute error in complex s11 at 2 GHz.
    import numpy as np
    from validation.fields import coax as coaxial,VACUUM
    n=47 if kind=="tm" else 32
    m=coaxial(n)
    engine=m.kernel
    f=2.e9
    started=time.perf_counter()
    r=engine.field(kind,dict(power=500,frequency=f),[VACUUM])
    elapsed=time.perf_counter()-started
    s=r["stats"]
    error=abs(complex(s["s11_re"],s["s11_im"])+np.exp(-2j*2*np.pi*.1*f/299792458))
    return dict(seconds=elapsed,nodes=len(m.points),cells=len(m.triangles),s11_error=error,
                balance=abs(s["em_error"]),passed=bool(error<1.3e-4 and abs(s["em_error"])<1e-5))

def poisson(kind):
    import numpy as np
    from scipy.constants import epsilon_0
    from validation.fields import rectangle
    n=168;h=.05;r=.075;v=42.;rho=3.2e-7
    m=rectangle(np.linspace(0,r,n+1),np.linspace(0,h,n+1))
    z=m.points[:,1]
    phi=v*(1-z/h)+rho*z*(h-z)/(2*epsilon_0)
    if kind=="native":
        mesh=m.kernel
        t=time.perf_counter()
        out=mesh.field("scalar",dict(voltage=v),[[1,0,0,1,rho]])
        result=out["nodes"]["potential"]
    else:
        from skfem import MeshTri,ElementTriP1,Basis,BilinearForm,LinearForm,asm,solve,condense
        from skfem.helpers import dot,grad
        mesh=MeshTri(m.points.T.copy(),m.triangles.T.copy(),sort_t=False)
        @BilinearForm
        def lhs(u,v,w):
            return (2*np.pi*epsilon_0*w.x[0])*dot(grad(u),grad(v))
        @LinearForm
        def rhs(v,w):
            return (2*np.pi*rho*w.x[0])*v
        t=time.perf_counter()
        basis=Basis(mesh,ElementTriP1())
        A=asm(lhs,basis);b=asm(rhs,basis)
        x=np.zeros(len(z));x[z==0]=v
        result=solve(*condense(A,b,x=x,D=np.flatnonzero((z==0)|(z==h))))
    elapsed=time.perf_counter()-t
    err=float(np.max(abs(result-phi))/np.max(phi))
    return dict(seconds=elapsed,nodes=len(m.points),cells=len(m.triangles),
                relative_inf=err,passed=err<1.e-7)

def swarm(kind):
    import numpy as np
    from extraordinaryfem.chemistry import CrossSections
    from validation.swarm import bolos_init,bolos_run
    logging.getLogger().setLevel(logging.ERROR)
    mix={"Ar":.9,"N2":.1};fields=[30.,60.,100.,200.]
    xs=CrossSections(n=3000)
    if kind=="bolos":
        import bolos.solver
        import scipy.integrate
        t=time.perf_counter()
        model=bolos_init(xs,mix)
        setup=time.perf_counter()-t
        output=np.array([bolos_run(model,f) for f in fields])
    else:
        t=time.perf_counter()
        setup=0.
        data=xs.solve(mix,fields)
        k=data["rates"]
        output=np.column_stack([data["energy_ev"],data["mobility_N"],
                     data["diffusion_N"],.9*k["Ar_ion"]+.1*(k["N2_ion"]+k["N2_di"])])
    elapsed=time.perf_counter()-t
    return dict(seconds=elapsed,cross_sections_ready=True,points=len(fields),bins=3000,
        engine_setup_within_seconds=setup,values=output.tolist(),passed=bool(np.isfinite(output).all()))

def coupled(kind):
    from extraordinaryfem import Project
    project=Project.from_template(kind)
    started=time.perf_counter()
    r=project.solve()
    elapsed=time.perf_counter()-started
    timing={k:v for k,v in r.stats.items() if k.startswith("seconds_")}
    timing.update({k:v for k,v in r.metadata.items() if k.endswith("_seconds")})
    return dict(seconds=elapsed,breakdown=timing,iterations=r.convergence["iterations"],
                residual=r.convergence["residual"],ne_avg=r.stats["ne_avg"],absorbed=r.stats["absorbed"],
                ion_mean=r.wafer.uniformity()["mean"],nodes=len(r.mesh.points),warnings=r.warnings,
                passed=r.convergence["converged"] and abs(r.stats["energy_error"])<.01)

def sweep(kind):
    from extraordinaryfem import Project
    vals=[.48,.5,.52]
    p=Project.from_template()
    start=None
    metrics=[]
    s=time.perf_counter()
    for ratio in vals:
        p.set_parameters(inner_power_fraction=ratio,tolerance=.0002)
        r=p.solve(initial=start)
        metrics.append([r.stats["iterations"],r.stats["absorbed"],r.stats["ne_avg"],
                        r.wafer.uniformity()["mean"],r.stats["converged"]])
        if kind=="continued":
            start=r.initial_state()
    elapsed=time.perf_counter()-s
    return dict(seconds=elapsed,values=metrics,passed=all(x[-1] for x in metrics))

def fixed_load(kind):
    """Power at 257 feed settings, same linear system and quadrature in both runs."""
    import numpy as np
    from extraordinaryfem import Project
    from extraordinaryfem.microwave import MicrowaveResponse
    from extraordinaryfem.result import Result
    p=Project.from_template("swp_50ohm").set_parameters(mode="microwave",size=.004,
        ne_initial=5.3e16,collision_frequency=4.5e8,matching="off",coherent=True,microwave_frequency=2.e9)
    model=p.model
    mesh=p.mesh()
    kernel=mesh.kernel
    n=len(kernel.gas_nodes)
    fields=dict(ne=np.full(n,model.parameters.ne_initial),nu=np.full(n,model.parameters.collision_frequency))
    native=model.native()
    media=[s.numeric() for s in model.materials]
    f=np.linspace(.02,.98,257)
    phase=360.*np.sin(f*13.)
    hz=np.full_like(f,2.e9)
    names=["absorbed","reflected","dielectric_loss","conductor_loss"]
    t=time.perf_counter()
    if kind=="quadratic":
        raw=kernel.field("tm",native|{"forms_only":1.},media,fields)
        basis=MicrowaveResponse(Result(model,mesh,raw))
        t1=time.perf_counter()
        out=basis.scan(f,phase)
    else:
        t1=t
        out=kernel.tm_table(native,media,fields,hz,f,np.deg2rad(phase))
    values=np.column_stack([out[k] for k in names])
    elapsed=time.perf_counter()-t
    error=float(np.max(abs(values.sum(axis=1)-500.))/500.)
    return dict(seconds=elapsed,setup_seconds=t1-t,nodes=len(mesh.points),points=len(f),
                values=values.tolist(),passed=error<1.e-9,balance=error)

def rf_cycles(kind):
    """Compare Anderson-accelerated Poincare iteration with direct BDF2 time stepping."""
    import numpy as np
    from extraordinaryfem import Project
    from extraordinaryfem.rf_fluid import phases
    p=Project.from_template("rf_argon_1torr").set_parameters(anderson=12 if kind=="anderson" else 0,
        electron_transport="eedf",max_iterations=3000)
    started=time.perf_counter()
    result=p.solve()
    elapsed=time.perf_counter()-started
    fields=phases(result.series)
    values=np.column_stack([np.mean(fields[f],axis=0) for f in ("rf_ne","rf_ni","rf_Te")])
    s=result.stats
    return dict(seconds=elapsed,cycles=s["iterations"],residual=s["residual"],values=values.tolist(),
                energy_error=s["energy_error"],bias_power=s["bias_power"],ion_flux=s["ion_arrival_m2s"],
                passed=result.convergence["converged"] and s["worst_power_error"]<.01)

def machine_info():
    cpu=platform.processor()
    if os.name=="nt":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu=winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    from importlib.metadata import version
    from extraordinaryfem import _core
    return dict(system=platform.platform(),cpu=cpu,physical=psutil.cpu_count(False),
                logical=psutil.cpu_count(True),ram_bytes=psutil.virtual_memory().total,
                python=platform.python_version(),mfem=_core.mfem,
                packages={k:version(k) for k in ("numpy","scipy","scikit-fem","bolos")})

def benchmark(names,reps=5,threads=1,output=HERE/"performance.json"):
    env=dict(os.environ,OMP_NUM_THREADS=str(threads),OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_DYNAMIC="FALSE")
    data=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),machine=machine_info(),
              repetitions=reps,omp_threads=threads,blas_threads=1,observations={},medians={},comparison={},
              coupled_speedup=None,coupled_peak_ratio=None)
    for name in names:
        runs=data["observations"][name]={k:[] for k in CASES[name]}
        for i in range(reps):
            # Rotate order to reduce systematic cold-start bias.
            for k in CASES[name][::1 if i%2==0 else -1]:
                t=time.perf_counter()
                cmd=[sys.executable,"-m","validation.performance","--child",name,k]
                r=subprocess.run(cmd,env=env,text=True,encoding="utf8",stdout=subprocess.PIPE,check=True)
                row=json.loads(r.stdout)
                row["process_seconds"]=time.perf_counter()-t
                runs[k].append(row)
                print(name,k,i+1,round(row["seconds"],5),row["peak_rss_bytes"],row["passed"],flush=True)
        med=data["medians"][name]={k:{metric:statistics.median(row[metric] for row in series)
                for metric in ("seconds","peak_rss_bytes","process_seconds")} for k,series in runs.items()}
        if len(med)==2:
            import numpy as np
            a,b=CASES[name]
            if name=="sweep":a,b=b,a
            ok=all(s["passed"] for items in runs.values() for s in items)
            err=None
            if name in ("swarm","sweep","fixed_load","rf_cycles"):
                va=np.array([s["values"] for s in runs[a]])
                vb=np.array([s["values"] for s in runs[b]])
                if name=="sweep":va,vb=va[:,:,1:4],vb[:,:,1:4]
                err=float(np.max(np.abs(va/vb-1)))
                ok=ok and err<{"fixed_load":1.e-9,"rf_cycles":.002}.get(name,.01)
                if name in ("fixed_load","rf_cycles"):
                    for rows in runs.values():
                        for r in rows:r.pop("values")
            data["comparison"][name]=dict(engine=a,reference=b,checks=ok,max_relative_difference=err,
                scope="internal" if name in ("fixed_load","rf_cycles","sweep") else "external",
                speedup=med[b]["seconds"]/med[a]["seconds"] if ok and reps>=5 else None,
                peak_memory_ratio=med[a]["peak_rss_bytes"]/med[b]["peak_rss_bytes"] if ok and reps>=5 else None)
        output.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(data["comparison"],indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--child",nargs=2)
    p.add_argument("--cases",choices=list(CASES),nargs="+",default=list(CASES))
    p.add_argument("--repetitions",type=int,default=5)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--output",type=Path,default=HERE/"performance.json")
    args=p.parse_args()
    if args.child:
        name,kind=args.child
        if name not in CASES or kind not in CASES[name]:raise ValueError("Invalid comparison")
        r={"coax":coax,"poisson":poisson,"swarm":swarm,"coupled":coupled,"sweep":sweep,"fixed_load":fixed_load,"rf_cycles":rf_cycles}[name](kind)
        r["peak_rss_bytes"]=peak()
        print(json.dumps(r,allow_nan=False))
    else:
        benchmark(args.cases,args.repetitions,args.threads,args.output)

if __name__=="__main__":main()
