"""Decompose saved cycle means and independently reproduce scalar CW references."""
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project, Result
from extraordinaryfem.chemistry import EV


def mean(x,y,a,b):
    # Exact annular integration of piecewise-linear nodal profiles.
    edges=np.r_[a,x[(x>a)&(x<b)],b]
    h=np.diff(edges)/2
    mid=edges[:-1]+h
    r=np.r_[mid-h/np.sqrt(3.),mid+h/np.sqrt(3.)]
    return float(np.average(np.interp(r,x,y),weights=r*np.tile(h,2)))


def profiles(r,key,reference):
    x=r.series["r"]
    g=np.asarray(r.mesh.kernel.gas_nodes)
    radius,z=r.mesh.points[g].T
    ids=g[(abs(z)<1.e-10)&(radius<=.150000001)]
    ids=ids[np.argsort(r.mesh.points[ids,0])]
    np.testing.assert_allclose(x,r.mesh.points[ids,0],atol=1.e-10)
    fields={k:r.nodes[k][ids] for k in ("ne","Te")}
    masses={"Ar_plus":39.948,"N2_plus":28.014,"N_plus":14.007}
    total=sum(r.nodes[k][ids] for k in masses)
    for ion,mass in masses.items():
        fields[ion+"_fraction"]=r.nodes[ion][ids]/total
        fields[ion+"_bohm_m_s"]=np.sqrt(EV*fields["Te"]/(mass*1.66053906660e-27))
    flux=r.series[key]
    stop=x[-1]-r.model.parameters.edge_exclusion
    average=mean(x,flux,0,stop)
    bands=[]
    for a,b in ((0.,.1),(.1,.14),(.14,.15)):
        end=min(b,stop)
        contribution=mean(x,flux,a,end)*(end**2-a**2)/stop**2
        bands.append(dict(mm=[a*1000,b*1000],flux=mean(x,flux,a,b),contribution=contribution,
                          **{k:mean(x,v,a,b) for k,v in fields.items()}))
    return dict(saved=reference,reconstructed=average,relative_error=average/reference-1,
                reporting_radius_m=stop,bands=bands)


def run():
    root=Path("runs/phase7")
    rows=[]
    for tag in ("6","45","3375"):
        folder=root/("spatial"+tag)
        data=json.loads((folder/"fine.json").read_text(encoding="utf8"))
        r=Result.load(folder/"fine.h5")
        cw=Project(r.model).set_parameters(microwave_power=data["mean_power"]).solve()
        if not all(cw.assessment[k] for k in ("numerical_converged","conservation_passed")):
            raise ValueError("Invalid CW reconstruction")
        row=dict(size_mm=1000*data["mesh_size_m"],
                 pulse=profiles(r,"pulse_avg_ion_flux",data["mean_ion_flux"]),
                 cw=profiles(cw,"ion_flux",data["continuous"]["values"]["ion_flux"]))
        if rows:
            for key in ("pulse","cw"):
                prev,cur=rows[-1][key],row[key]
                cur["change_pct"]=100*(cur["saved"]/prev["saved"]-1)
                cur["band_percentage_points"]=[100*(b["contribution"]-a["contribution"])/prev["saved"]
                                                for a,b in zip(prev["bands"],cur["bands"])]
                print(tag,key,cur["change_pct"],cur["band_percentage_points"],cur["relative_error"])
        rows.append(row)
    report=dict(rows=rows,pulse_fields="end of final cycle; flux is cycle mean",
                cw_fields="recomputed at saved mean power",fractions="density share of three ions",
                recommendation_eligible=False)
    (root/"spatial_ion_flux_diagnosis.json").write_text(json.dumps(report,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    run()
