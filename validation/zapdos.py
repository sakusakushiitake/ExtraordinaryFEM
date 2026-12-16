"""Compare independently integrated RF states with the Zapdos tutorial Exodus regression.

The ZIP is read directly. No remote source is unpacked or executed. See
validation/reference/README.md for authors, revision and physical scope.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from extraordinaryfem import _core
from extraordinaryfem.rf_fluid import tabulate, phases, current_error

HERE=Path(__file__).resolve().parent
COMMIT="ee422875d102ae3c3629df3b306b1de8b9792076"
ARCHIVE="https://codeload.github.com/shannon-lab/zapdos/zip/"+COMMIT
SHA256="154f633759d635ab43536a4d8c0b9923bdc730cedfcb1bb2ea8909d8b9fe6188"
PATH=f"zapdos-{COMMIT}/tutorial/tutorial04-PressureVsTe/"
NAME="RF_Plasma_WithOut_Metastables-1Torr"
SOURCE=f"https://github.com/shannon-lab/zapdos/tree/{COMMIT}/tutorial/tutorial04-PressureVsTe"
DEFAULT=HERE.parent/".cache"/"zap-official.zip"


def prepare(archive=DEFAULT):
    """Use only t=0 as the starting state. Reject unexpected inputs."""
    archive=Path(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA256:
            raise ValueError("Zapdos archive checksum mismatch")
    tables={}
    # Reproduce the roundings used in the benchmark input and its solver.
    kb=1.38e-23
    density=133.322/(kb*300.)
    molar=3.22e22/6.022e23
    conversion=6.02e23
    with zipfile.ZipFile(archive) as z:
        def read(key):
            return io.BytesIO(z.read(PATH+key))
        energy,mob,diff=np.loadtxt(read("rate_coefficients/electron_moments.txt")).T
        tabulate(tables,"mobility",energy,mob/density,"spline")
        tabulate(tables,"diffusion",energy,diff/density,"spline")
        for name,num,cost in (("loss",1,11.56),("ionization",2,1.)):
            e,k=np.loadtxt(read(f"rate_coefficients/reaction{num}.txt")).T
            tabulate(tables,name,e,k*molar*cost,"spline")
        with netcdf_file(read("gold/"+NAME+"_out.e"),"r",mmap=False) as d:
            variables=d.variables
            v={key.tobytes().split(b"\0")[0].decode():variables[f"vals_nod_var{i+1}"][:].copy()
               for i,key in enumerate(variables["name_nod_var"][:])}
            x=variables["coordx"][:].copy()
            times=variables["time_whole"][:].copy()
    assert (times.shape,x.shape)==((201,),(91,))
    order=np.argsort(x)
    ref={"rf_ne":conversion*np.exp(v["em"][:,order]),
         "rf_ni":conversion*np.exp(v["Ar+"][:,order]),
         "rf_energy":conversion*np.exp(v["mean_en"][:,order]),
         "rf_phi":1000.*v["potential"][:,order]}
    ref["rf_Te"]=ref["rf_energy"]/ref["rf_ne"]*(2./3.)
    state=dict(z=x[order],ne=ref["rf_ne"][0],ni=ref["rf_ni"][0],
               energy_density=ref["rf_energy"][0],potential=ref["rf_phi"][0])
    omega=2*3.1415926*13.56e6
    params=dict(log_fem=1,mui=.144409938,di=.006428571,dt=1.e-9,
        bias_frequency=omega/(2*np.pi),steps=200,cycles=1,initial_angle=times[0]*omega,
        bias_voltage=100,secondary_emission=.01,secondary_ev=1.,charge=1.6e-19,
        mass=9.11e-31,permittivity=8.85e-12,ion_cost=15.7,extrapolate=1,
        newton_tolerance=1.e-11)
    return params,state,tables,ref,times

def benchmark(archive=DEFAULT,output=HERE):
    args,state,tables,ref,times=prepare(archive)
    x=state["z"]
    volume=np.diff(x)
    weights=(np.r_[0.,volume]+np.r_[volume,0.])*.5
    results=[]
    profiles=[]
    for method in ("log_fem","conservative_fem","sg"):
        start=time.perf_counter()
        run=_core.rf_fluid(args|dict(log_fem=int(method!="sg"),conservative_time=int(method=="conservative_fem")),state,tables)
        elapsed=time.perf_counter()-start
        series=run["series"]
        modeled=phases(series)
        errors={}
        for name,f in ref.items():
            delta=(modeled[name]-f[1:])**2 @ weights
            base=f[1:]**2 @ weights
            errors[name]=dict(space_time_L2=float(np.sqrt(delta.sum()/base.sum())),
                              peak_step_L2=float(np.sqrt((delta/base).max())))
        # Selected comparisons are integral summaries of the public file.
        for i,t in enumerate(times[1:]):
            row=[method,t]
            for name in ref:
                row.extend([ref[name][i+1]@weights/x[-1],modeled[name][i]@weights/x[-1]])
            profiles.append(row)
        results.append(dict(method=method,errors=errors,peak_current_imbalance=current_error(series),
                            seconds=elapsed,newton_iterations=run["stats"]["rf_newton_iterations"]))
        print(method,elapsed,errors,current_error(series),flush=True)
    report=dict(source=SOURCE,archive_sha256=SHA256,input_file=NAME+".i",
        duration_s=times[-1]-times[0],time_step_s=args["dt"],time_steps=200,nodes=len(x),
        initial_conditions="only t0 from regression file",calibration=False,
        note="1 Torr Ar after startup, excitation and direct ionization. Transient code comparison only.",
        results=results)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    (output/"zapdos.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
    with (output/"zapdos_means.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["method","time_s"]+[prefix+k for k in ref for prefix in ("reference_","modeled_")])
        w.writerows(profiles)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=DEFAULT)
    parser.add_argument("--output",type=Path,default=HERE)
    benchmark(**vars(parser.parse_args()))
