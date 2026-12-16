"""Verification of cycle-averaged ion momentum in a prescribed plasma."""
from __future__ import annotations
import numpy as np
from scipy.constants import elementary_charge as e,atomic_mass
from validation.fields import rectangle
from extraordinaryfem.ions import ion_flow

def manufactured(n,axis=1,*,pressure=.1,acceleration=5.e3,species=0):
    # Positive linear expansion u=a*x. Divergence = a in planar and
    # 2*a in cylindrical geometry. New ions start at rest. A negligible
    # charge-exchange cross section makes drag independent of velocity.
    gas=300.
    mass=atomic_mass*(39.948,28.0134,14.0067)[species]
    ion=("Ar_plus","N2_plus","N_plus")[species]
    mobility=(1.55e-4,1.9e-4,2.1e-4)[species]*101325/pressure*gas/273.15
    nu=e/(mass*mobility)
    dim=1 if axis else 2
    lengths=[np.linspace(0,.10,n+1),np.linspace(0,.01,5)]
    mesh=rectangle(*lengths[::1 if not axis else -1])
    x=mesh.points[:,axis]
    a=acceleration
    u=a*x
    density=2.e14
    phi=-.5*mass/e*(nu+(dim+1)*a)*a*x*x
    result=ion_flow(mesh,{"potential":phi,ion:density,ion+"_source":density*a*dim},
        gas_temperature=gas,pressure=pressure,tolerance=5.e-8,
        ion_cx_cross_section=1.e-27,max_iterations=3000,momentum_relaxation=.8)
    v=result["nodes"][ion+("_uz" if axis else "_ur")]
    other=result["nodes"][ion+("_ur" if axis else "_uz")]
    mask=(x>.01)&(x<.09)
    w=np.array(mesh.kernel.volumes)[mask]
    def norm(x):return float(np.sqrt(w@np.square(x[mask])))
    return dict(n=n,axis=axis,pressure=pressure,ion=ion,
                iterations=int(result["stats"]["iterations"]),converged=bool(result["stats"]["converged"]),
                relative_l2=norm(v-u)/norm(u),cross_velocity=norm(other)/norm(u),
                residual=result["stats"]["ion_momentum_residual"])


def table():
    rows=[]
    for species in range(3):
        for axis in (0,1):
            previous=None
            for n in (12,24,48,96):
                r=manufactured(n,axis,species=species)
                if previous is not None:r["order"]=float(np.log2(previous/r["relative_l2"]))
                rows.append(r)
                previous=r["relative_l2"]
    return rows


if __name__=="__main__":
    from pathlib import Path
    import json
    rows=table()
    for row in rows:
        if row["n"]==96:print(row)
    Path(__file__).with_suffix(".json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf8")
