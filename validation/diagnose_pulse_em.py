"""Isolate the CW response to one EM refinement at fixed transport resolution."""
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Project, Result
from extraordinaryfem.pulse import _sample
from extraordinaryfem.refinement import integrals
from validation.diagnose_pulse_mesh import mean


def run():
    root=Path("runs/phase7")
    folder=root/"spatial45"
    data=json.loads((folder/"fine.json").read_text())
    original=Result.load(folder/"fine.h5")
    rows=[]
    heat=[]
    for level in (0,1):
        p=Project(original.model).set_parameters(microwave_power=data["mean_power"],wave_refinements=level)
        r=p.solve()
        assert r.mesh.digest==original.mesh.digest
        values=_sample(r)
        if not level:
            np.testing.assert_allclose(values["ion_flux"],data["continuous"]["values"]["ion_flux"],rtol=.0001)
        _,vol=integrals(r.mesh)
        energy=vol*r.cells["q_mw"]
        np.testing.assert_allclose(energy.sum(),values["absorbed"],rtol=1.e-5)
        heat.append(energy/energy.sum())
        bands=[dict(mm=[a,b],ion_flux=mean(r.series["r"],r.series["ion_flux"],a*.001,b*.001))
               for a,b in ((0,100),(100,140),(140,147),(0,147))]
        rows.append(dict(wave_refinements=level,values=values,bands=bands,warnings=r.warnings,
                         converged=r.assessment["numerical_converged"],conservation=r.assessment["conservation_passed"]))
    shift=100*(rows[1]["values"]["ion_flux"]/rows[0]["values"]["ion_flux"]-1)
    ratio=shift/-4.267
    valid=all(r["converged"] and r["conservation"] for r in rows)
    label="mixed_ambiguous" if not valid or ratio<0 else "em_dominated" if ratio>=.5 else "transport_dominated"
    report=dict(rows=rows,transport_mm=4.5,mesh=original.mesh.digest,D_Q=float(.5*abs(heat[1]-heat[0]).sum()),
                source="spatial45/fine.h5",settings=original.model.parameters.model_dump(mode="json") | dict(microwave_power=data["mean_power"]),
                shift_pct=shift,observed_shift_pct=-4.267,attribution_ratio=ratio,threshold=.5,
                conclusion=label,experimentally_validated=False,recommendation_eligible=False)
    (root/"cw_em_isolation.json").write_text(json.dumps(report,allow_nan=False,indent=2))


if __name__=="__main__":
    run()
