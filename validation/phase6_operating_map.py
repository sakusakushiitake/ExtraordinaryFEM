"""Matched 915 MHz research comparisons. No nonlinear solves."""
import json
from pathlib import Path

import numpy as np

from extraordinaryfem import Result
from extraordinaryfem.refinement import integrals

ROOT=Path("runs/phase6")


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf8"))


def carrier(r):
    x,vol=integrals(r.mesh)
    radius,z=x.mean(axis=1).T
    power=vol*r.cells["q_mw"]
    s=r.stats
    np.testing.assert_allclose(power.sum(),s["absorbed"],rtol=1.e-5)
    fraction=power/power.sum()
    return fraction,dict(absorbed_W=s["absorbed"],reflected_W=s["reflected"],
        transmitted_W=s["transmitted"],passive_loss_W=s["conductor_loss"]+s["dielectric_loss"],
        radial_W=np.histogram(radius,[0,.1,.15,np.inf],weights=power)[0].tolist(),
        axial_depth_mm=float(fraction@(130-1000*z)),carrier_coarse_fraction=s.get("pressure_coarse_fraction"))


def linear_pairs():
    for mm in (5,4):
        for name in ("swp_50ohm","continued-ring"):
            file=f"{name}-{mm}.h5"
            r=Result.load(ROOT/"maxwell"/file)
            local=r.wave_solution(wave_pressure=0.)
            assert r.mesh.digest==local.mesh.digest and r.model.parameters.wave_pressure==3
            a,left=carrier(local)
            b,right=carrier(r)
            yield dict(background=file,template="swp_915_ring" if name=="continued-ring" else name,
                       size_mm=mm,local=left,longitudinal=right,D_Q=float(.5*abs(a-b).sum()))


def frozen():
    diag=read("maxwell_diag/results.json")
    for group in ("driven","rows","first_correction","krylov_comparison"):
        records=read("maxwell/driven.json")["rows"] if group=="driven" else diag[group]
        for index,x in enumerate(records):
            row={k:x.get(k) for k in ("background","solution_id","template","size_mm","field_scale",
                "incident_W","width","gmres_maxiter","relative_absorption","harmonic_outgoing_W",
                "accepted_steps","seed_min_density_ratio","accepted_min_density_ratio",
                "rejected_min_density_ratio","min_density_observation","discarded_harmonics",
                "dense_min_density_ratio","dense_phases","absorbed_W","min_density_ratio","warnings","timeout_detail")}
            row.update(source=group,index=index,order=x.get("order",x.get("harmonics")),
                       D_Q=x.get("D_Q",x.get("redistributed")),
                       status=x.get("status",x.get("reason","converged" if x.get("converged") else "failed")),
                       time_budget_exhausted=x.get("time_budget_exhausted",False))
            ratio=row["accepted_min_density_ratio"]
            if row["background"]:
                row.update(template="swp_915_ring" if row["background"].startswith("continued-ring") else "swp_50ohm",
                           size_mm=int(Path(row["background"]).stem.split("-")[-1]))
            if group=="driven" and x.get("converged"):
                ratio=x.get("min_density_ratio")
                row["min_density_observation"]="accepted"
            row.update(R_min=ratio,headroom=None if ratio is None else ratio-.02,
                       continuation_admissible=bool(row["status"]=="converged" and
                           row["accepted_min_density_ratio"] is not None and ratio>=.1 and
                           (row["dense_min_density_ratio"] is None or row["dense_min_density_ratio"]>.02)),
                       band=None if ratio is None else ">=0.5" if ratio>=.5 else "0.2-0.5" if ratio>=.2
                       else "0.1-0.2" if ratio>=.1 else "<0.1" if ratio>.02 else "<=0.02")
            yield row


def metrics(r):
    return dict(ne=r.stats["ne_avg"],absorbed_W=r.stats["absorbed"],
                ion_flux=r.wafer.uniformity("ion_flux")["mean"],N_flux=r.wafer.uniformity("N_flux")["mean"],
                pressure_resolved=r.stats["pressure_coarse_fraction"]<=.01,
                harmonic_outgoing_W=r.stats.get("nonlinear_harmonic_outgoing_W",0.))


def coupled():
    controls={x["power"]:x.get("linear_to_nonlinear") for x in read("updated/controls.json")}
    for source in ("updated/feedback.json","continued/mesh.json"):
        rising={}
        for x in read(source):
            watts=x["power"]
            branch=x.get("branch")
            change=controls.get(watts) if branch else x.get("linear_to_nonlinear")
            actual=linear=None
            if x.get("converged") and x.get("conservation"):
                actual=dict(ne=x["ne_avg"],absorbed_W=x["absorbed"],ion_flux=x["ion_flux"],N_flux=x["N_flux"],
                            pressure_resolved=x["pressure_coarse_fraction"]<=.01,harmonic_outgoing_W=None)
                if change:
                    linear={k:actual[k]/(1+change[k]) for k in ("ne","ion_flux","N_flux")}
                    linear.update(absorbed_W=watts,pressure_resolved=None,harmonic_outgoing_W=0.)
                if branch=="up":
                    rising[watts]=linear
                if branch=="down":
                    linear=rising.get(watts)
            yield dict(source=source,power_reference="absorbed",power_W=watts,branch=branch,
                       size_mm=x.get("size_m",.005)*1000,linear=linear,coupled=actual,
                       converged=x.get("converged"),conservation=x.get("conservation"),reason=x.get("reason"),
                       warnings=x.get("warnings"))
    for path in sorted((ROOT/"maxwell").glob("tight-*.h5")):
        file=path.name.removeprefix("tight-").replace("-500.h5",".h5")
        a,b=Result.load(path.parent/file),Result.load(path)
        assert a.mesh.digest==b.mesh.digest and a.stats["incident"]==b.stats["incident"]
        yield dict(source=path.name,background=file,power_reference="incident",power_W=a.stats["incident"],
                   linear=metrics(a),coupled=metrics(b),converged=b.assessment["numerical_converged"],
                   conservation=b.assessment["conservation_passed"],warnings=b.warnings)


def run():
    report=dict(frequency_Hz=915e6,experimentally_validated=False,recommendation_eligible=False,
        definitions=dict(D_Q="Half L1 distance of normalized cell powers",
            radial_W="Centroid bins 0–100, 100–150 and beyond 150 mm",
            axial_depth_mm="Power-weighted centroid depth below z=130 mm",
            R_min="Minimum accepted correction ratio. Legacy driven rows only have final solution ratios.",
            missing="Null means unavailable or inapplicable. Failed rows retained. Bands provisional.",
            controls="Fixed absorbed-power linear values inverted from saved contrasts. Both branches share the up control. Local harmonic closure has no radiation output."),
        local_to_longitudinal=list(linear_pairs()),longitudinal_to_nonlinear_frozen=list(frozen()),
        linear_to_coupled_discharge=list(coupled()))
    (ROOT/"operating_map.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    run()
