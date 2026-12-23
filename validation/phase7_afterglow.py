"""Local pure-Ar afterglow in a 6 mm tube. No fit to the measured decay.

The first data point supplies each initial value. The conditional cases
prescribe the measured Te(t). A separate cooling test uses only Te(t0).
No fields or reaction coefficients are inferred from later density data.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import jn_zeros

from extraordinaryfem import ArNRates
from extraordinaryfem.arn import AMU, TUE, _rate_fields
from extraordinaryfem.chemistry import BUILTIN, CrossSections, EV, KB, MASSES, ME

PAPER="https://doi.org/10.1088/0963-0252/24/1/015015"
PDF="https://pure.tue.nl/ws/files/3920551/688536429217817.pdf"
DIGEST="62ef9fbf29d1ae12abc46c5dd8702c5974269214fd3e80d39d995c6f999bc9a3"
REFERENCE=Path(__file__).with_name("phase7_afterglow_reference.csv")
RADIUS=.003
LAMBDA2=(jn_zeros(0,1)[0]/RADIUS)**2
# Carbone et al., table 1: independently measured steady gas temperatures.
GAS_K={5:500.,40:550.}
SCENARIOS=("atomic","dimer","recombination","cooling","wall","weighted","combined")


def digitize(source,target):
    """Marker centroids only. The four solid/dashed curves are not sampled."""
    import pymupdf
    if hashlib.sha256(source.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError("Expected the archived Eindhoven PDF")
    with pymupdf.open(source) as doc:
        page=doc[6]
        if "Figure 3." not in page.get_text():raise ValueError("Figure 3 not found")
        marks=page.get_drawings()
    # Marker shape, not line color alone, distinguishes points from the
    # legend and interpolation lines. Tick locations are PDF points.
    x0,x80=90.605,265.573
    y0,y14=385.183,247.768
    n0,n6=367.977,264.975
    rows=[]
    def point(p,key,x,y):
        t=(x-x0)*80/(x80-x0)
        if not -.01<=t<=80.01:raise ValueError("Unexpected time marker")
        v=(n0-y)*6.e19/(n0-n6) if key=="ne" else (y0-y)*1.4/(y0-y14)
        rows.append([p,key,round(min(80.,t),4),float(f"{v:.7g}")])
    for p,key,indices in ((5,"Te",[*range(36,49),50]),(40,"Te",range(52,70)),(5,"ne",range(117,145,2))):
        for i in indices:
            glyph=marks[i]
            box=glyph["rect"]
            if not 2.7<box.width<4.:raise ValueError("Unexpected marker size")
            x,y=(box.x0+box.x1)/2.,(box.y0+box.y1)/2.
            if p==40:
                vertices=[item[1] for item in glyph["items"]]
                x=min(vertices,key=lambda v:v.y).x
                y=sum(v.y for v in vertices)/len(vertices)
            point(p,key,x,y)
    # A cross and a triangle share each 40 mbar density point.
    items=marks[145]["items"]
    if len(items)!=90:raise ValueError("Unexpected density markers")
    for _,a,b in items[::5]:
        point(40,"ne",(a.x+b.x)/2.,(a.y+b.y)/2.)
    if len(rows)!=64:raise ValueError("Missing data")
    with target.open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["mbar","quantity","time_us","value"])
        writer.writerows(sorted(rows))


def measurements(path=REFERENCE):
    with path.open(encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=64:raise ValueError("Missing afterglow markers")
    return [dict(mbar=int(v["mbar"]),quantity=v["quantity"],time_us=float(v["time_us"]),
                 value=float(v["value"])) for v in rows]


def averaged(rows,key):
    groups={}
    for v in rows:
        if v["quantity"]==key:groups.setdefault(v["time_us"],[]).append(v["value"])
    t=np.array(sorted(groups))
    return t,np.array([np.mean(groups[a]) for a in t])


@lru_cache(maxsize=4)
def electron_rates(Tg,cells):
    xs=CrossSections(BUILTIN,Tg,n=cells,max_ev=120.,kinetic_grid="refined")
    te=np.geomspace(.03,2.,512)
    xs.channels["energy_elastic"]=xs.u*xs.channels["Ar_elastic"]
    rates=xs.coefficients(xs.maxwell(te))
    return te,rates["Ar_elastic"],rates["Ar_loss"],rates["Ar_ion"],rates["energy_elastic"]


def molecule(Tg,Te,density):
    r=_rate_fields({"Tg":Tg,"Te":Te},ArNRates())
    return r["ar2_assoc"]*density**2,r["ar2_dr"]


def integrate(p,rows,mode,cells=2400,max_step=.2):
    """First radial mode, weak ionization and constant gas temperature.

    Time in microseconds. Ions have the same assumed J0 radial shape.
    Density and integrated sources are normalized by the first measurement.
    """
    if mode not in SCENARIOS:
        raise ValueError("Unknown afterglow model")
    tg=GAS_K[p]
    gas=p*100./(KB*tg)
    thermal=tg*KB/EV
    tt,te=averaged(rows,"Te")
    tn,ne=averaged(rows,"ne")
    start=max(tn[0],tt[0])
    times=np.unique(np.r_[tt,tn])
    n0=ne[0]
    ar_mass=MASSES["Ar"]*AMU
    # Same drift mobilities as the pure Ar row and optional Ar2+ tracer.
    mu_a=1.55e-4*(101325./(KB*273.15))/gas
    mu_d=EV/(2*ar_mass*gas*np.sqrt(8.*KB*tg/(np.pi*2*ar_mass))*ArNRates().momentum_m2)
    assoc,dr=molecule(tg,te[0],gas)
    if mode=="atomic":assoc=0.
    part=assoc/(assoc+n0*dr+LAMBDA2*mu_d*(thermal+te[0]))
    initial=np.array([1.-part,part,te[0],0.,0.,0.,0.,0.,0.,0.,0.])
    predict=mode in ("cooling","wall","weighted","combined")
    floating=.5*np.log(ar_mass/(2*np.pi*ME))
    if predict:axis,elastic,loss,ion,weighted=electron_rates(tg,cells)
    def rhs(t,y):
        a,d=y[:2]
        n=a+d
        T=y[2] if predict else np.interp(t,tt,te)
        pair=assoc*a
        diss=dr*(T/te[0])**(-.67)*n0*n*d
        diff_a=LAMBDA2*mu_a*(thermal+T)*a
        diff_d=LAMBDA2*mu_d*(thermal+T)*d
        # Carbone et al. equation (4), alpha_CR = 1.29e-38 ne Te^-4.5.
        cr=1.29e-38*(n0*n)**2*T**(-4.5)*a if mode not in ("atomic","dimer") else 0.
        birth=dT=el=inel=walls=volume=0.
        if predict:
            # Local Maxwellian test of the same recoil and ground-state
            # inelastic terms used in Plasma::electron_loss. New electrons
            # dilute the mean energy, removed pairs carry the mean energy.
            k=np.interp(T,axis,ion)*gas
            birth=k*n
            recoil=3.*ME/ar_mass*(T-thermal)*gas*np.interp(T,axis,elastic)
            if mode in ("weighted","combined"):
                # Maxwellian detailed balance: weight elastic collisions
                # by the incident energy instead of the population mean.
                recoil=2.*ME/ar_mass*(1.-thermal/T)*gas*np.interp(T,axis,weighted)
            wall_energy=(2.+floating if mode in ("wall","combined") else 1.5)*T
            el=n*recoil
            inel=n*gas*np.interp(T,axis,loss)
            walls=wall_energy*(diff_a+diff_d)
            volume=1.5*T*(diss+cr)
            dT=-(el+inel+(wall_energy-1.5*T)*(diff_a+diff_d))/(1.5*n)-T*k
        return np.array([birth-diff_a-cr-pair,pair-diff_d-diss,dT,diff_d+diff_a,diss,cr,birth,
                         el,inel,walls,volume])*1.e-6
    sample=np.unique(np.maximum(start,times))
    sol=solve_ivp(rhs,(start,float(sample[-1])),initial,method="Radau",rtol=1.e-8,
                  atol=1.e-11,t_eval=sample,max_step=max_step)
    if not sol.success or np.any(sol.y[:3]<0.):raise ArithmeticError("Afterglow integration failed")
    a,d,T,diff,dis,cr,birth,el,inel,walls,volume=sol.y
    total=a+d
    balance=np.max(abs(total+diff+dis+cr-birth-1.))
    if not predict:T=np.interp(sample,tt,te)
    elif min(T)<axis[0] or max(T)>axis[-1]:raise ArithmeticError("Temperature outside rate grid")
    energy=float(np.max(abs(1.5*total*T+el+inel+walls+volume-1.5*te[0]))/(1.5*te[0])) if predict else None
    return dict(time_us=sample.tolist(),ne=(n0*total).tolist(),Te=T.tolist(),Ar2_plus=(n0*d).tolist(),
                diffusion_loss=diff.tolist(),dimer_loss=dis.tolist(),cr_loss=cr.tolist(),
                ionization=birth.tolist(),particle_error=float(balance),initial_molecular_fraction=part,
                gas_density_m3=gas,conversion_s=assoc,predict_temperature=predict,energy_error=energy)


def compare(rows,result,quantity):
    if quantity=="Te" and not result["predict_temperature"]:
        return None
    t,x=averaged(rows,quantity)
    y=np.interp(t,result["time_us"],result[quantity])
    # Skip the initial point. Repeated markers are averaged for statistics.
    error=abs(y[1:]/x[1:]-1.)
    return dict(count=len(t)-1,median_relative=float(np.median(error)),
                last_relative=float(y[-1]/x[-1]-1.),
                early_median_relative=float(np.median(error[t[1:]<=6.01])),
                late_median_relative=float(np.median(error[t[1:]>6.01])))


def difference(coarse,fine):
    if coarse["time_us"]!=fine["time_us"]:
        raise ValueError("Different afterglow sample times")
    return max(float(np.max(np.abs(np.array(coarse[key])/fine[key]-1.))) for key in ("ne","Te"))


def run(path,reference=REFERENCE):
    points=measurements(reference)
    results=[]
    for pressure,tg in GAS_K.items():
        rows=[v for v in points if v["mbar"]==pressure]
        for mode in SCENARIOS:
            regular=integrate(pressure,rows,mode)
            fine=integrate(pressure,rows,mode,max_step=.1)
            change=difference(regular,fine)
            if fine["predict_temperature"]:
                more=integrate(pressure,rows,mode,cells=4800,max_step=.1)
                energy_change=difference(fine,more)
                fine=more
            else:
                energy_change=None
            verified=(max(change,energy_change or 0.)<=.02 and
                      max(fine["particle_error"],fine["energy_error"] or 0.)<1.e-8)
            results.append(dict(case=mode,mbar=pressure,Tg_K=tg,**fine,time_change=change,
                           grid_change=energy_change,verified=verified,
                           density_error=compare(rows,fine,"ne"),temperature_error=compare(rows,fine,"Te")))
            print(pressure,mode,verified,change,energy_change,flush=True)
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(dict(schema="carbone-decay-v1",source=PAPER,pdf=PDF,sha256=DIGEST,
        figure="3, lower panel",rate_source=TUE,radius_m=RADIUS,carrier_Hz=2.45e9,
        pulse_Hz=1000.,duty=.5,gas="Ar",gas_temperature_source="Table 1",
        location="Thomson scattering on axis near the launcher. Exact position for figure 3 not specified.",
        density_absolute_accuracy_bound=.15,relative_uncertainty_estimate=.05,
        digitization_half_pt=dict(time_us=.5*80/174.968,Te_eV=.5*1.4/137.415,ne_m3=.5*6.e19/103.002),
        initial="First measured density and bulk electron temperature, no coefficient fitting",
        assumptions=["first cylindrical diffusion mode","common ion profile","isothermal gas",
                     "drift mobility at low field","Maxwellian electron gas in cooling tests"],
        omissions=["axial transport","4s stepwise processes and cascades","recombination heating",
                   "full discharge geometry","RF and microwave fields"],
        measurements=points,rows=results,experimentally_validated=False,recommendation_eligible=False),
        allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--digitize",type=Path)
    args=parser.parse_args()
    if args.digitize:digitize(args.digitize,args.reference)
    run(args.output,args.reference)
