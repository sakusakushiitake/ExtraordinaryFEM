"""Independent digitisation and numerical comparison to H2/NH3 electron swarm measurements.

Source: S S Baghel, L S A Marques and L L Alves, Plasma Sources Sci. Technol.
35 (2026) 085023, figures 6 and 12. https://doi.org/10.1088/1361-6595/ae918a
Only plotted measurements are read. Neither the fitted curves nor their
underlying cross sections are reconstructed from the figures.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np

from extraordinaryfem import ElectronMixture


PAPER="https://doi.org/10.1088/1361-6595/ae918a"
SHA="137198ae116e9185736b832764d72affe7442c44ea5463393cc62a67e5546fe1"
REFERENCE=Path(__file__).with_name("phase8_swarm_reference.csv")
# Plot bounds in PDF points. Each axis has a coordinate, the logarithm
# of the value at that coordinate, and the signed spacing per decade.
PANELS={
    "6a":("H2","mobility_N",257.55,0.,31.702,205.57,24.,-75.49),
    "6b":("H2","characteristic_eV",448.27,0.,37.274,213.84,-2.,-45.217),
    "6c":("H2","ionization_m2",269.25,2.,48.08/np.log10(2.),407.61,-28.,-19.1186),
    "12a":("NH3","drift_m_s",235.15,0.,39.53,206.80,0.,-21.376),
    "12b":("NH3","characteristic_eV",392.40,1.,99.50,214.50,-2.,-45.157),
    "12c":("NH3","ionization_m2",184.79,2.,90.16/np.log10(2.),406.74,-25.,-25.57),
    "12d":("NH3","attachment_m2",364.57,1.,125.66,397.61,-25.,-28.9825),
}
# Select whole marker series. Skip repeated paths, marker outlines,
# clipped symbols at the border, the legend and calculated lines.
MARKERS=(
    ("6a","Lowke 1963",985,1038,4,49),("6a","Blevin et al. 1967",1039,1048,3,10),
    ("6b","Crompton et al. 1968",15,45,1,31),("6b","Virr et al. 1970",46,69,4,12),
    ("6c","Rose 1956",397,413,1,17),("6c","Hopwood et al. 1956",415,442,4,14),
    ("12a","Nielsen and Bradbury 1937",15,28,1,14),("12a","Pack et al. 1962",29,80,4,26),
    ("12b","Bailey and Duncanson 1930",529,535,1,7),
    ("12c","Risbud and Naidu 1979",773,784,1,12),
    ("12d","Bailey and Duncanson 1930",844,848,1,5),("12d","Parr and Moruzzi 1972",849,870,4,11),
    ("12d","Risbud and Naidu 1979",871,892,3,11),
)


def digitize(file,output):
    import pymupdf
    if hashlib.sha256(file.read_bytes()).hexdigest()!=SHA:
        raise ValueError("The published PDF or its vector drawing order changed")
    with pymupdf.open(file) as doc:
        drawings={i:doc[i-1].get_drawings() for i in (10,16)}
    rows=[]
    for panel,source,first,last,n,count in MARKERS:
        _,_,x0,a,dx,y0,b,dy=PANELS[panel]
        pts=set()
        for q in drawings[10 if panel.startswith("6") else 16][first:last+1]:
            if len(q["items"])!=n:continue
            rect=q["rect"]
            if q["type"]!="f" or not (2.8<rect.width<5.2 and 2.8<rect.height<5.2):
                raise ValueError("Unexpected marker dimensions")
            pts.add(((rect.x0+rect.x1)/2.,(rect.y0+rect.y1)/2.))
        if len(pts)!=count:raise ValueError("Unexpected marker count on panel "+panel)
        for x,y in sorted(pts):
            rows.append([panel,source,f"{10**(a+(x-x0)/dx):.4g}",f"{10**(b+(y-y0)/dy):.4g}"])
    with output.open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(["panel","series","field_Td","measurement"])
        w.writerows(rows)


def observable(row,key):
    drift=row["mobility_N"]*row["field_td"]*1.e-21
    if key=="mobility_N":return row["mobility_N"]
    if key=="drift_m_s":return drift
    if key=="characteristic_eV":return row["diffusion_N"]/row["mobility_N"]
    # Only a temporal-swarm diagnostic. No SST spatial-growth solution
    # or bulk velocity is inferred from the flux coefficients.
    return row[key.replace("_m2","_N")]/drift


def compare(reference=REFERENCE,energy_grid="refined"):
    with reference.open(encoding="utf-8") as f:
        markers=list(csv.DictReader(f))
    panels=[]
    for panel,(gas,key,_,_,dx,_,_,dy) in PANELS.items():
        high=key.endswith("_m2")
        # Resolve the low-energy relaxation and the high-energy tail
        # independently. The same maximum is used in each grid pair.
        maximum=120. if high else 60.
        tables=[ElectronMixture(gas={gas:1.},pressure=100.,temperature=300.,frequency=0.,energy_grid=energy_grid,
                                 bins=bins,max_ev=maximum).prepare() for bins in (6000,12000)]
        points=[]
        for marker in markers:
            if marker["panel"]!=panel:continue
            field=float(marker["field_Td"])
            observed=float(marker["measurement"])
            entry=dict(series=marker["series"],field_Td=field,measurement=observed)
            try:
                coarse,fine=[table.swarm(field)["solution"] for table in tables]
                a,b=observable(coarse,key),observable(fine,key)
                if not (np.isfinite(a) and np.isfinite(b) and a>0 and b>0):
                    raise ValueError("Invalid transport observable")
                entry.update(prediction=b,relative=b/observed-1.,grid_change=abs(a/b-1.),
                             flags=fine["flags"],energy_error=fine["energy_error"],
                             tail=fine["tail_probability"],Te_eV=fine["temperature"])
            except (ValueError,RuntimeError,ArithmeticError) as exc:
                entry.update(error=str(exc))
            points.append(entry)
        points.sort(key=lambda x:x["field_Td"])
        valid=[x for x in points if "prediction" in x]
        stable=[x for x in valid if x["grid_change"]<=.02]
        summary=dict(panel=panel,gas=gas,quantity=key,comparison="PT_flux_to_SST_proxy" if high else "PT_flux",
            max_ev=maximum,grid_bins=[6000,12000],count=len(points),solved=len(valid),stable=len(stable),
            digitization_half_point=dict(field=float(10**(.5/dx)-1),measurement=float(10**(.5/abs(dy))-1)),
            median_abs_relative=median(abs(x["relative"]) for x in valid) if valid else None,
            stable_median_abs_relative=median(abs(x["relative"]) for x in stable) if stable else None,
            max_grid_change=max((x["grid_change"] for x in valid),default=None),points=points)
        panels.append(summary)
        print(panel,len(points),len(valid),len(stable),summary["median_abs_relative"],summary["max_grid_change"],flush=True)
    return dict(schema="phase8-swarm-v1",paper=PAPER,pdf_sha256=SHA,Tg_K=300.,frequency_Hz=0.,
                pressure_Pa=100.,energy_grid=energy_grid,panels=panels,experimentally_validated=False,recommendation_eligible=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path,help="Calculated comparison JSON")
    parser.add_argument("--digitize",type=Path,help="Regenerate the measured points with PyMuPDF")
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--energy-grid",choices=("refined","uniform"),default="refined")
    args=parser.parse_args()
    if args.digitize:
        digitize(args.digitize,args.reference)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(compare(args.reference,args.energy_grid),allow_nan=False),encoding="utf-8")
