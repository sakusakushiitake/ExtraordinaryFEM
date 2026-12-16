"""Reproduce the Shin et al. Fig. 3 central values and plotted error bars.
Requires the unaltered CC BY 4.0 PDF and PyMuPDF. No fit to solver output.
"""
from pathlib import Path
import csv
import hashlib
import argparse
HASH="531e73c4cb6b928237fdd3a045025a59d7cacac3f7508c9fe2e7eda341bc3140"

def extract(file):
    import pymupdf
    if hashlib.sha256(file.read_bytes()).hexdigest()!=HASH:raise ValueError("Unexpected source PDF")
    with pymupdf.open(file) as pdf:
        strokes=pdf[3].get_drawings()
        for i,pressure in enumerate((10,20,30)):
            for j,power in enumerate((400,600,800)):
                row={"pressure_mTorr":pressure,"power_W":power}
                for key,start,origin,low,scale in [
                    ("Te_eV",41,471.86,2.2,1.2/(471.86-346.98)),
                    ("ne_m3",143,474.696,0.,7.e15/(474.696-348.159))]:
                    at=start+17*i
                    a=strokes[at]["rect"]
                    b=strokes[at+1]["rect"]
                    y=(a.y1,a.y0,b.y0)[j]
                    top=strokes[at+6+4*j]["rect"].y0
                    bottom=strokes[at+8+4*j]["rect"].y0
                    if not top<y<bottom:raise ValueError("Recheck marker and error bar order")
                    row[key]=float(f"{low+(origin-y)*scale:.4g}")
                    row["bar_"+key]=float(f"{(bottom-top)*scale*.5:.3g}")
                yield row
if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf",type=Path)
    ap.add_argument("--output",type=Path,default=Path(__file__).parent/"reference"/"shin_2022.csv")
    opt=ap.parse_args()
    rows=list(extract(opt.pdf))
    with opt.output.open("w",newline="",encoding="utf8") as output:
        writer=csv.DictWriter(output,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
