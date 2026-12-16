"""Extract numerical experimental markers, not the fitted lines, from Kang 2011.

Optional tool for reproducing the reference CSV from the original PDF.
Dependencies for this script only: PyMuPDF.
"""
import argparse
import csv
import hashlib
from pathlib import Path

SOURCE="https://utheme.utoulouse.fr/files/original/bd778b608f38b24c1991fc98741e04eee8b53ecb.pdf"
HASH="818f7e827b0aaa7193c16d1db9d2bd950586c71c53ef1f2c01c881b84dd07b71"
DEST=Path(__file__).resolve().parent/"reference"/"kang_2011.csv"
# PDF page number, x0/x100, plotted y interval, intercept and scale in SI.
# Logarithmic density axes are anchored at the lowest and highest labelled
# decades, not at the unlabeled top of the plot.
AXES=[
    (130,174.825,455.922,123.498,331.675,"Te_eV",lambda y:5*(331.675-y)/(331.675-123.498)),
    (130,176.641,462.036,423.568,632.405,"ne_m3",lambda y:10**(16+3*(632.405-y)/(632.405-442.63))),
    (136,179.58,457.161,158.698,362.17,"N_m3",lambda y:10**(17+4*(362.17-y)/(362.17-158.698))),
    (136,171.619,455.187,470.932,675.846,"N_over_N2",lambda y:.2*(675.846-y)/(675.846-470.932))
]
PRESSURE={(0.,0.,0.):20,(1.,0.,0.):50,(0.,0.,1.):200}

def extract(filename):
    import pymupdf
    if hashlib.sha256(filename.read_bytes()).hexdigest()!=HASH:raise ValueError("Recheck axes for this PDF")
    values={}
    with pymupdf.open(filename) as doc:
        for page,x0,x1,top,bottom,key,convert in AXES:
            for path in doc[page-1].get_drawings():
                box=path["rect"]
                if path["type"]!="fs" or not 5<=box.width<=8.1 or path["color"] not in PRESSURE:continue
                p=PRESSURE[path["color"]]
                x=100*(.5*(box.x0+box.x1)-x0)/(x1-x0)
                # The triangle is centred at its centroid.
                y=box.y0+box.height*(2/3 if p==200 else .5)
                if not top<y<bottom or abs(x-round(x))>.13:continue
                if round(x) not in (0,1,2,5,10,20,30,50,70,75,100):continue
                record=values.setdefault((p,round(x)),{})
                if key in record:raise ValueError(f"Duplicate marker at {p} mTorr, {x}%")
                record[key]=float(f"{convert(y):.4g}")
    if [sum(k in d for d in values.values()) for *_,k,f in AXES]!=[29,29,25,25]:
        raise ValueError("Unexpected number of data points")
    return values

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf",type=Path)
    ap.add_argument("--output",type=Path,default=DEST)
    args=ap.parse_args()
    table=extract(args.pdf)
    with args.output.open("w",encoding="utf8",newline="") as stream:
        w=csv.DictWriter(stream,["pressure_mTorr","N2_percent",*(x[5] for x in AXES)])
        w.writeheader()
        for (p,x),data in sorted(table.items()):
            w.writerow(dict(pressure_mTorr=p,N2_percent=x,**data))
