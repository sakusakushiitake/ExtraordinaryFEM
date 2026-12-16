"""Compare the implemented Ar fits with the vector curves of Becker et al., Fig. 3.
Only summary diagnostics are stored. Supply the publisher PDF as the input file.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from extraordinaryfem import _core
from extraordinaryfem.pic import phelps_ar

PAPER="https://oa.tib.eu/renate/server/api/core/bitstreams/02797560-45dd-4d1c-bed2-f7c16706ed86/content"
SHA256="e66485a44abf488a4d6ecffd98fefef5190b852e14b82469b277df6acca6f41c"

def compare(pdf):
    import pymupdf
    if hashlib.sha256(pdf.read_bytes()).hexdigest()!=SHA256:raise ValueError("Unexpected revision of the PDF")
    with pymupdf.open(pdf) as document:
        paths=document[8].get_drawings()
    record={"url":PAPER,"sha256":SHA256,"axes":"lab energy eV, sigma m^2","figure":3}
    channels={"elastic":[240,241,242],"excitation":[243],"ionization":[244],"isotropic":[511],"backward":[510]}
    for channel,ids in channels.items():
        # Compare line and Bezier end points. Near the Ramsauer minimum
        # the dominant uncertainty is the position of the plotted line.
        points=[tuple(segment[-1]) for index in ids for segment in paths[index]["items"]]
        x,y=np.unique(points,axis=0).T
        if ids[0]<300:
            u=10**(-3+(x-84.346)*6/189.574)
            ref=1.e-20*10**((131.085-y)/35.535)
            value=phelps_ar(u)[list(channels).index(channel)]
        else:
            u=10**(-3+(x-334.345)*6/189.574)
            ref=1.e-20*10**((199.742-y)/38.441)
            values=np.array([_core.pic_ion_cross_sections(e,False) for e in u])
            value=values[:,int(channel=="backward")]
        err=abs(value/ref-1)
        entry=dict(n=len(u),min_ev=float(u.min()),max_ev=float(u.max()),
                   median_abs_relative=float(np.median(err)),max_abs_relative=float(err.max()),
                   p95_abs_relative=float(np.quantile(err,.95)),worst_eV=float(u[err.argmax()]))
        if ids[0]>=300:
            alternate=np.array([_core.pic_ion_cross_sections(e,True) for e in u])[:,int(channel=="backward")]
            entry["alternate_1994_median_abs_relative"]=float(np.median(abs(alternate/ref-1)))
        record[channel]=entry
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    args=parser.parse_args()
    record=compare(args.pdf)
    Path(__file__).with_suffix(".json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf8")
    for k,v in record.items():
        if isinstance(v,dict):print(k,v["n"],v["median_abs_relative"],v["max_abs_relative"])

if __name__=="__main__":main()
