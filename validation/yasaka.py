"""Compare uncalibrated ion saturation current profiles to Yasaka et al., Fig. 4."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from extraordinaryfem import Project
from extraordinaryfem.chemistry import EV

HERE=Path(__file__).resolve().parent
REFLECTED={290:100,350:110,400:120,450:150}
OUTER=180

def probe(result):
    gap=result.model.geometry.gap
    row=result.line((0,gap-.055),(.15,gap-.055),["Ar_plus","Te"],31,material=0)
    # Planar collecting surface and collisionless isothermal presheath, approximate.
    return .61*EV*row["Ar_plus"]*np.sqrt(EV*row["Te"]/(39.948*1.66053906660e-27))

def metrics(j):
    return dict(mean_A_per_m2=j.mean(),half_cv=j.std()/(2*j.mean()),gradient=(j[-1]-j[0])/(j[-1]+j[0]))

def benchmark(output=HERE,*,save=False,overrides=None,net=False):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    data=np.genfromtxt(HERE/"yasaka_fig4.csv",delimiter=",",names=True)
    cases=[]
    traces=[]
    for power,reflected in REFLECTED.items():
        inner=power-reflected if net else power
        p=Project.from_template("yasaka_2013")
        p.set_parameters(microwave_power=inner+OUTER,inner_power_fraction=inner/(inner+OUTER))
        if overrides:p.set_parameters(**overrides)
        r=p.solve()
        if save:r.export(output/f"yasaka_{power}.h5")
        measurement=data[f"Jis_{power}"]
        jis=probe(r)
        def rms(x):return np.sqrt(np.mean(x*x))
        error=rms(jis-measurement)/rms(measurement)
        shape=rms(jis/jis.mean()-measurement/measurement.mean())
        cases.append(dict(incident_inner_W=power,observed_inner_reflected_W=reflected,
                model_input_W=inner+OUTER,simulation=r.convergence,warnings=r.warnings,
                power=r.power_balance,measurement=metrics(measurement),prediction=metrics(jis),
                relative_L2=error,normalized_profile_rms=shape))
        traces.extend(zip([power]*len(jis),data["r_mm"],measurement,jis))
        print(power,r.convergence,metrics(jis),error,shape,flush=True)
    (output/"yasaka.json").write_text(json.dumps(dict(source="Yasaka, Tobita and Tsuji (2013), Fig. 4",
        inner_power="net, no outer reflection assumed" if net else "incident",outer_W=OUTER,
        overrides=overrides or {},calibration=False,validated=False,cases=cases),indent=2,allow_nan=False),encoding="utf8")
    with (output/"yasaka_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["inner_W","r_mm","measured_A_m2","modeled_A_m2"])
        w.writerows(traces)
    return cases

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=HERE)
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--net",action="store_true")
    benchmark(**vars(parser.parse_args()))
