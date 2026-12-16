"""Point probes in two independent ICP experiments. No fit to measurements."""
import argparse
import csv
import json
import statistics
from pathlib import Path
import numpy as np
from extraordinaryfem import Project

BASE=Path(__file__).resolve().parent
PROBES={"kang_2011":[0.,.025],"shin_2022":[.20,.020]}
FIELDS=("Te_eV","ne_m3","N_m3","N_over_N2")

def measure(name,row,extra):
    p=Project.from_template(name)
    pressure=float(row["pressure_mTorr"])
    overrides={"pressure":f"{pressure} mTorr"}
    if name=="kang_2011":overrides["gas.N2"]=float(row["N2_percent"])/100
    else:overrides["microwave_power"]=float(row["power_W"])
    p.set_parameters(**(overrides|extra))
    item=dict(pressure_mTorr=pressure,N2_percent=100*p.model.parameters.gas["N2"],
              input_W=p.model.parameters.microwave_power,converged=False)
    for key in FIELDS:
        if row.get(key):item["observed_"+key]=float(row[key])
        if row.get("bar_"+key):item["bar_"+key]=float(row["bar_"+key])
    try:
        r=p.solve()
        item.update(converged=r.convergence["converged"],warnings="|".join(r.warnings),
               residual=r.convergence["residual"],nodes=len(r.mesh.points),seconds=r.metadata["solve_seconds"],
               absorbed_W=r.stats.get("absorbed",0.),gas_K=r.stats.get("Tg_max",0.))
        if not item["converged"]:return item
        point=r.sample([PROBES[name]],["ne","Te","N","N2","Tg"],material=0)
        if point["cell"][0]<0:raise ValueError("Probe left the gas domain")
        item["probe_K"]=float(point["Tg"][0])
        y=point["N2"][0]
        predictions=[point["Te"][0],point["ne"][0],point["N"][0],point["N"][0]/y if y else 0.]
        for k,num in zip(FIELDS,predictions):
            item["predicted_"+k]=float(num)
            if row.get(k):item["error_"+k]=float(num)/float(row[k])-1
            if row.get("bar_"+k):item["within_bar_"+k]=abs(num-float(row[k]))<=float(row["bar_"+k])
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        item.update(converged=False,error=str(exc))
    return item

def summarize(items):
    out=dict(conditions=len(items),converged=sum(x["converged"] for x in items))
    for key in FIELDS:
        diff=[abs(t["error_"+key]) for t in items if "error_"+key in t and t["converged"]]
        if diff:out[key]=dict(n=len(diff),median_relative_absolute=statistics.median(diff),
                               maximum_relative_absolute=max(diff),within_3pct=sum(x<.03 for x in diff))
        bars=[t["within_bar_"+key] for t in items if "within_bar_"+key in t]
        if bars:out[key]["within_bar"]=int(sum(bars))
    return out

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("template",choices=list(PROBES))
    ap.add_argument("--output",type=Path,default=BASE)
    ap.add_argument("--parameters",type=json.loads,default={})
    ap.add_argument("--pressure",type=int,nargs="+")
    args=ap.parse_args()
    name=args.template
    reference=BASE/"reference"/(name+".csv")
    args.output.mkdir(exist_ok=True,parents=True)
    with reference.open(encoding="utf8") as f:
        cases=list(csv.DictReader(f))
    items=[]
    for case in cases:
        if args.pressure and int(case["pressure_mTorr"]) not in args.pressure:continue
        t=measure(name,case,args.parameters)
        items.append(t)
        print(len(items),t["pressure_mTorr"],t["N2_percent"],t["converged"],
              [round(t["error_"+key],3) if "error_"+key in t else None for key in FIELDS],flush=True)
    keys=list(dict.fromkeys(k for row in items for k in row))
    with (args.output/(name+"_comparison.csv")).open("w",newline="",encoding="utf8") as f:
        writer=csv.DictWriter(f,keys)
        writer.writeheader();writer.writerows(items)
    report=dict(template=name,probe_m=PROBES[name],parameters=args.parameters,all=summarize(items))
    for p in sorted(set(t["pressure_mTorr"] for t in items)):
        report[str(int(p))+" mTorr"]=summarize([t for t in items if t["pressure_mTorr"]==p])
    print(report["all"],flush=True)
    (args.output/(name+"_summary.json")).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")
if __name__=="__main__":main()
