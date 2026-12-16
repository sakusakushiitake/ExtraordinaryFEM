"""Check the fast-electron transit estimate independently by quadrature.

Use the time convention exp(+i omega t) and coordinate toward increasing
density. Equation (6) conjugated has denominator 1-i*z/delta. Integrate
the frequency-weighted terms separately, including their infinite tails.
"""
import json
import math
from pathlib import Path

from scipy.integrate import quad

SOURCE="https://www.jspf.or.jp/Journal/PDF_JSPF/jspf2004_02/8002SPall.pdf#page=13"


def transit(x):
    if x<=0:raise ValueError("Expected omega*tau > 0")
    # Real parts of exp(i*x*s)/(1 - i*sign(v)*s) on an infinite axis.
    # Odd terms integrate to zero about the crossing.
    def moment(k,part):
        return quad(lambda s:s**k/(1+s*s),0,math.inf,weight=part,wvar=x,
                    epsabs=1.e-12,limit=300,limlst=200)[0]
    a=moment(0,"cos")
    b=moment(1,"sin")
    return 2*(a+b),2*(a-b)


def run():
    rows=[]
    for x in (.02,.05,.1,.25,.5,1.,2.,3.,5.,8.,10.,15.):
        outward,inward=transit(x)
        answer=2*math.pi*math.exp(-x)
        rows.append(dict(omega_tau=x,lower_density_integral=outward,higher_density_integral=inward,
                         exact_lower_density=answer,error=max(abs(outward-answer),abs(inward))))
    return dict(source=SOURCE,equations=[6,7,8],normalization="velocity divided by e E0 tau / m_e at zero phase",
                rows=rows,max_absolute_error=max(r["error"] for r in rows))


if __name__=="__main__":
    report=run()
    Path(__file__).with_suffix(".json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("Maximum absolute error",report["max_absolute_error"])
    assert report["max_absolute_error"]<1.e-10
