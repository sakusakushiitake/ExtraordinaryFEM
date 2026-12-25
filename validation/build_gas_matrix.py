"""Aggregate saved evidence only. Missing gates remain unknown."""
from collections import Counter
import json
from pathlib import Path

from extraordinaryfem.physics_db import _catalog
from extraordinaryfem.silane import mechanism as silane_mechanism

ROOT=Path("runs")


def read(key):
    return json.loads((ROOT/(key+".json")).read_text(encoding="utf8"))


def evidence(key):
    rows=[]
    data=read(key)
    for i,x in enumerate(data if isinstance(data,list) else data["rows"]):
        a=x.get("assessment",{})
        measures=[(None,x)]
        if key=="phase10/argon/results":
            measures=[(method,x[method]) for method in ("anderson","restart","newton")]
        for method,y in measures:
            rows.append(dict(index=i,case=x.get("case",x.get("path")),method=method,
                converged=a.get("converged",a.get("numerical_converged",y.get("numerical_converged",y.get("converged")))),
                conservation=a.get("balances",{}).get("passed",a.get("conservation_passed",y.get("conservation"))),
                verified=y.get("verified",y.get("timestep_verified")),
                failed_balances=a.get("balances",{}).get("failed",a.get("failed_balances",y.get("failed_balances"))),warnings=y.get("warnings")))
    return dict(file=key+".json",rows=rows,total=len(rows),
                converged=sum(r["converged"] is True for r in rows) if any(r["converged"] is not None for r in rows) else None,
                conservation_passed=sum(r["conservation"] is True for r in rows) if any(r["conservation"] is not None for r in rows) else None)


def change(key,a,b,metric):
    cases={x["case"]:x.get("metrics") for x in read(key)["rows"]}
    return cases[b][metric]/cases[a][metric]


def run():
    db=_catalog()
    families=[]
    def add(name,prefixes,files,**notes):
        ids=[k for k in db if k.startswith(tuple(prefixes.split()))]
        families.append(dict(family=name,datasets=ids,evidence=[evidence(k) for k in files],
                             sensitivities=notes,experimentally_validated=False))

    arn="phase6/arn/feedback/feedback"
    add("Ar/N2, ArN family and Ar/Ar2+","iaa- ar-n2- becker- phelps- transport-",
        ["phase6/updated/feedback",arn,"phase10/argon/results"],
        ArN_ne_change_pct={x["case"]:100*x["relative"]["ne"] for x in read(arn)["rows"]
                           if x["index"]==3 and x["case"] in ("k1e-43","loss")},
        scope="2 Torr, 50% N2, assumed association without and with losses. Ar2+ decay in benchmark below.")
    add("He and He/N2","loki-ist-he he-n2- iaa- transport-",["phase8/helium-nitrogen/nitrogen"],
        scope="Includes pure helium, molecular Penning, rate, mixture, mesh and energy controls.")
    oxygen="phase8/oxygen/oxygen"
    add("Ar/O2 and He/O2","iaa- loki-ist-he ar-o2- he-o2- transport-",
        [oxygen,"phase8/helium-oxygen/oxygen"],
        Ar_O2_alpha_inventory_2400_to_4800_pct=100*(change(oxygen,"energy2400","energy4800","alpha_inventory")-1))
    hydrogen=[f"phase8/{gas}-hydrogen/hydrogen" for gas in ("argon","helium")]
    limit="phase8/h2_limit_diagnosis"
    add("Ar/H2 and He/H2","iaa- loki-ist-he loki-alves janev- ar-h2- he-h2- transport-",
        hydrogen+["phase8/rich/pressure",limit],
        H_flux_ratio_wall_01_to_002=[change(k,"base","wall","H_flux") for k in hydrogen],
        conclusion=read(limit)["conclusion"],corner=[dict(pressure_Pa=x["pressure_Pa"],stage=x["stages"][-1])
            for x in read(limit)["rows"] if x["path"]=="ladder"])
    swarm="phase8/nh3_swarm_diagnosis"
    ammonia="phase9/ammonia"
    add("NH3","loki-ist-nh3 nh3- phase8_swarm loki-alves iaa-",[ammonia],
        swarm_file=swarm+".json",thermal_rotation_median_absolute_pct=[
            dict(grid=x["grid"],**x["median_absolute_percent"]) for x in read(swarm)["runs"] if x["thermal_rotation"]],
        max_inventory_error=max(max(map(abs,x["inventory_errors"].values())) for x in read(ammonia)["rows"]),
        scope="Fixed EEDF exposure. Inventory residuals reported separately from discharge conservation.")
    silane="phase9/r1/verified/results"
    data=read(silane)["rows"]
    add("SiH4/Ar PECVD and SWP","synthetic-sih4 sih4- transport- iaa-",[silane],
        pecvd=dict(converged=None,conservation=None,deposition_prediction=False),
        swp=dict(cases=len(data),deposition_prediction=False),
        synthetic_electron_channels=db["synthetic-sih4-r1@1"].semantic_bindings,
        catalog_fixture_coefficients=[dict(id=r.id,location=r.location,prefactor=r.prefactor,
            orders=r.orders,reactants=r.reactants,source=r.source)
            for r in silane_mechanism().reactions if not r.moment],
        electron_data=Counter(x["electron_data"] for x in data),heavy_data=Counter(x["heavy_data"] for x in data),
        scope="SWP fixture only. No separate PECVD qualification or deposition prediction. Heavy and surface data include synthetic coefficients.")
    decay="phase7/experiment/decay"
    add("Carbone 2.45 GHz Ar afterglow","phase7_afterglow becker- phelps-",[decay],
        scope="Reduced decay benchmark. Prescribed Te for atomic and dimer. Combined predicts cooling.",
        errors=[dict(mbar=x["mbar"],case=x["case"],particle_error=x["particle_error"],energy_error=x["energy_error"],
                     density_median_pct=100*x["density_error"]["median_relative"],
                     temperature_median_pct=100*x["temperature_error"]["median_relative"] if x["temperature_error"] else None)
                for x in read(decay)["rows"]])
    out=dict(families=families,experimentally_validated=False,
             notes="Dataset IDs indicate related catalog entries. Null means no explicit gate recorded. Counts include controls and failed attempts.")
    (ROOT/"phase8/gas_qualification_matrix.json").write_text(json.dumps(out,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    run()
