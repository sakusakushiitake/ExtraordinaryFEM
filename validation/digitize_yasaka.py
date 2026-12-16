"""Extract Fig. 4 (r <= 150 mm) from the authors' CC BY 3.0 repository PDF.

Source: Y. Yasaka, N. Tobita, and A. Tsuji, AIP Advances 3, 122102 (2013).
https://da.lib.kobe-u.ac.jp/da/kernel/90002679/90002679.pdf
https://creativecommons.org/licenses/by/3.0/
Changes: colour masking, graph calibration, resampling, 0.1 A/m² rounding.
Usage: python -m validation.digitize_yasaka path/to/90002679.pdf (PyMuPDF).
"""
import sys
from pathlib import Path
import numpy as np

def digitize(file):
    import pymupdf
    with pymupdf.open(file) as doc:
        pix=pymupdf.Pixmap(pymupdf.csRGB,pymupdf.Pixmap(doc,doc[6].get_images()[0][0]))
        if (pix.width,pix.height,pix.n)!=(1550,966,3):
            raise ValueError("Fig. 4 image resolution differs from the calibrated version")
        rgb=np.frombuffer(pix.samples,np.uint8).reshape(966,1550,3)
    r,g,b=rgb[:255].astype(float).transpose(2,0,1)
    masks={290:(g-r>50)&(g-b>25),350:(b-r>65)&(g-r>6),400:(b-g>36)&(r-g>37)&(b-r<32),450:(r-g>90)&(g-b>-22)}
    mm=np.arange(0,151,5)
    table=[]
    for pin,mask in masks.items():
        y=[]
        for radius in mm:
            x=round(307.5+radius*(1454.0-307.5)/250.)
            row=np.where(mask[:,x-3:x+4])[0]
            y.append(np.median(row) if len(row) else np.nan)
        y=np.asarray(y)
        ok=np.isfinite(y)
        if np.count_nonzero(ok)<.7*len(mm):raise ValueError("Missing trace")
        print(pin,"W, linearly interpolated radii (mm)",mm[~ok])
        vals=(848.5-np.interp(mm,mm[ok],y[ok]))*100/(848.5-196.5)
        table.append(vals)
    np.savetxt(Path(__file__).with_name("yasaka_fig4.csv"),np.column_stack([mm,*table]),fmt=["%d"]+["%.1f"]*4,
               delimiter=",",header="r_mm,Jis_290,Jis_350,Jis_400,Jis_450",comments="")

if __name__=="__main__":
    digitize(sys.argv[1])
