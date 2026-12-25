"""Historical archive generator tied to commit 354cb16~1. No deleted JSON input is required.

Phase 2A. Run each section in a fresh process from the repository root.
python -m validation.phase2a {swarm,icp,branch,ramp,series,combine}
Run ramp after icp. Intermediate rows live only in build/. No fitted parameters.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time

from extraordinaryfem import Project, SwarmStudy
from extraordinaryfem.studies import selectable
from . import drift, icp

BASE = Path(__file__).resolve().parent
WORK = BASE.parent / 'build'
OUTPUT = BASE / 'phase2a_results.json'


def swarm():
    conditions = []
    def run(name, td, **changes):
        model = SwarmStudy(**(dict(field_td=td, gas={name: 1.}, temperature=293. if name == "Ar" else 296.5,
                                   frames=512, burn_frames=256, batches=16, per_batch=2048,
                                   energy_bins=9600, seed=237) | changes))
        t = time.perf_counter()
        result = model.solve()
        del result['series']
        result['elapsed_s'] = time.perf_counter()-t
        s = result['stats']
        assert s["centroid_defect"] < 1.e-4 and s["work_velocity_defect"] < 1.e-4
        print(name, td, changes, round(s["bulk_velocity"]), s["ions"], round(result["elapsed_s"], 2), flush=True)
        return result

    metrics = ('bulk_velocity','bulk_velocity_fit','bulk_velocity_late_fit','flux_velocity',
               'bulk_D_l_N','bulk_D_l_fit_N','ion_m3s','growth_m3s','ion_position_moment')
    def delta(a, b):
        return {k: a["stats"][k]-b["stats"][k] for k in metrics}

    forward = dict(scattering="vahedi_surendra")
    for name, samples in drift.SAMPLES.items():
        for td, w, k in samples:
            models = dict(base=run(name, td), sharing=run(name, td, sharing="opb"),
                          angle=run(name, td, **forward), both=run(name, td, sharing="opb", **forward))
            if name == "Ar":
                models["phelps"] = run(name, td, ar_replacements=("elastic","excitation","ionization"))
            for m in models.values():
                s = m['stats']
                m["bulk_relative"] = s["bulk_velocity"]/w-1.
                m["rate_relative"] = s["ion_m3s"]/k-1. if k else None
                m["flux_vs_two_term"] = s["flux_velocity"]/m["two_term"]["flux_velocity"]-1.
            effects = {key: delta(m, models["base"]) for key, m in models.items() if key != "base"}
            effects["interaction"] = {x: effects["both"][x]-effects["angle"][x]-effects["sharing"][x]
                                      for x in metrics}
            conditions.append(dict(gas=name, td=td, observed_bulk_mps=w, effective_m3s=k,
                                   holdout=td in (89.38,193.8,95.,137.5), models=models,
                                   changes_from_base=effects))

    base = next(c["models"]["base"] for c in conditions if c["td"]==298.7)
    sizes = [run("Ar", 298.7, per_batch=n, batches=b) for n,b in
             [(128,16),(512,16),(2048,8),(2048,32),(8192,8)]]
    # Two independent no-deletion controls. Use a matched fixed-size control for
    # each burn-in. All have identical gas, injection law and measurement window.
    comparisons = []
    for burn, roots, batches, seed in [(256,16,6,39813),(64,32,36,51451)]:
        fixed = base if burn == 256 else run("Ar",298.7,burn_frames=burn)
        ref = run("Ar",298.7,burn_frames=burn,per_batch=roots,batches=batches,seed=seed,population="branching")
        a, b = fixed["stats"], ref["stats"]
        ratio = a["bulk_velocity"]/b["pooled_bulk_velocity"]
        se = math.hypot(a["se_bulk_velocity"],ratio*b["se_pooled_bulk_velocity"])/b["pooled_bulk_velocity"]
        comparisons.append(dict(fixed=fixed, branching=ref, fixed_vs_pooled_relative=ratio-1,
                                relative_se=se, changes_from_unpooled=delta(fixed,ref)))
    return dict(sources=drift.SOURCES | dict(opb="https://doi.org/10.1063/1.1676707",
                    widths="https://ir.cwi.nl/pub/18913/18913D.pdf#page=11",
                    angle="https://doi.org/10.1016/0010-4655(94)00171-W",
                    phelps="https://doi.org/10.1088/0963-0252/8/3/201"),
                notes=["Retrospective holdouts from drift.py, no point used for parameter estimation.",
                       "All velocities in m/s. ND_L in 1/(m s), no diffusion observations in drift.py.",
                       "Ionization is direct plus dissociative only. Growth from count is a separate estimator.",
                       "The common two-term comparator uses equal sharing and isotropic scattering.",
                       "Angular test changes elastic collisions only. OPB widths are extrapolated to low energies.",
                       "Phelps replaces all three Ar groups. No alternate N2 dataset assumed.",
                       "Fixed vs pooled endpoint ratio, independent batch and delete-one-batch jackknife SE via delta method.",
                       "Sampling errors do not include model or grid uncertainty. No resampling in branching, even in burn."],
                conditions=conditions, population_sensitivity=sizes, references=comparisons)


def branch_study():
    controls = dict(size=.0035, fmg=False, tolerance=.0001, sheath_tolerance=.003, max_iterations=600)
    p = Project.from_template("swp_2ghz").set_parameters(**controls)
    axes = {"inner_power_fraction":[.35,.39,.425,.46,.50]}
    paths = [dict(ne_initial=8.e16),dict(ne_initial=1.2e17,reverse=True)]
    nodes = []
    def capture(i,r):
        nodes.append(len(r.mesh.points))
        print(i, len(r.mesh.points), r.model.parameters.inner_power_fraction,
              r.stats["absorbed"], r.convergence["converged"], r.warnings, flush=True)
    out = p.sweep(axes, paths=paths, continuation=True, store=capture)
    for r in out["cases"]:
        if "stats" in r:
            r["stats"] = {k:v for k,v in r["stats"].items() if k in
                          ("absorbed","reflected","dc_bias","ne_avg","em_error","worst_power_error")}
    # A single-start optimizer must expose the missing check even for a feasible candidate.
    opt = p.optimize({"inner_power_fraction":(.49,.51)}, budget=3)
    return dict(template="swp_2ghz",controls=controls, axes=axes, paths=paths, continuation=True,
                interpretation="Differences in stationary solutions, no claim of dynamic stability or uniqueness.",
                mesh_nodes=nodes,sweep=out, single_start_optimization={k:opt[k] for k in ("designs","diagnostics","assessment","best_design")})


def icp_case(experiment,label,params,*,ramp=False):
    from extraordinaryfem.power import ledger
    name = experiment["template"]
    row = experiment["measurements"]
    r,z = icp.PROBES[name]
    probes = [(r,z),(r+.005,z),(r,z-.005),(r,z+.005)]
    if r: probes.extend([(r-.005,z),(r-.010,z),(r+.010,z)])
    item = dict(**experiment,variant=label,settings=params,converged=False,eligible=False)
    t = time.perf_counter()
    try:
        project = Project.from_template(name).set_parameters(**params)
        seed = None
        if ramp:
            # Build a fresh sustained seed under the inlet closure. Only the
            # final solve is scored; its controls are identical to the cold run.
            seed_settings = {"pressure":"20 mTorr", "gas.N2":params["gas.N2"]}
            if name=="shin_2022":
                seed_settings["microwave_power"] = params["microwave_power"]
            item["seed"] = dict(settings=seed_settings)
            seed = Project.from_template(name).set_parameters(**seed_settings).solve()
            item["seed"].update(convergence=seed.convergence, warnings=seed.warnings)
            if not selectable(seed.assessment,seed.convergence):
                raise ValueError("Pressure ramp initialization failed")
        result = project.solve(initial=seed)
        s = result.stats
        item.update(converged=result.convergence["converged"],nodes=len(result.mesh.points),
                    warnings=result.warnings,eligible=selectable(result.assessment,result.convergence),
                    convergence=result.convergence, balance=ledger(s).get('microwave_or_coil'),
                    stats={k:s[k] for k in ("generator_net_power","coil_terminal_power","field_drive_power",
                        "coil_current_rms","absorbed","efficiency","em_error","wall_loss","coil_loss",
                        "dielectric_loss","matching_loss","volume_conductor_loss","worst_power_error",
                        "ne_avg","Tg_max","rate_grid_outside") if k in s})
        if item["converged"] and not result.convergence["extinct"]:
            sample = result.sample(probes,["ne","Te","N","N2","Tg"],material=0)
            item["samples"] = []
            for j,x in enumerate(probes):
                if sample["cell"][j]<0:raise ValueError("Probe outside gas")
                te,ne,n,n2,tg = (float(sample[k][j]) for k in ("Te","ne","N","N2","Tg"))
                item["samples"].append(dict(rz_m=x,Te_eV=te,ne_m3=ne,N_m3=n,
                                            N_over_N2=n/n2 if n2 else None,Tg_K=tg))
            item["relative"] = {k:item["samples"][0][k]/float(row[k])-1 for k in icp.FIELDS if row.get(k)}
    except (ValueError,RuntimeError,FloatingPointError) as exc:
        item.update(error=str(exc),eligible=False)
    item["elapsed_s"] = time.perf_counter()-t
    return item


def ramp_study(cases=None):
    """Retain cold failures and score retries separately, without changing the target equations."""
    if cases is None:
        cases = json.loads(target("icp").read_text(encoding="utf8"))["rows"]
    attempts = []
    for i,case in enumerate(cases):
        if case["converged"]:continue
        experiment = {k:case[k] for k in ("template","pressure_mTorr","N2_percent","source_W","measurements")}
        retry = icp_case(experiment,case["variant"],case["settings"],ramp=True)
        retry["cold_index"] = i
        attempts.append(retry)
        print(i, case["variant"], retry["eligible"], retry.get("warnings",retry.get("error")),flush=True)
    return dict(rows=attempts)


def reference_points(name):
    kang = name=="kang_2011"
    with (BASE/"reference"/(name+".csv")).open(encoding="utf8") as f:
        observations = list(csv.DictReader(f))
    for row in observations:
        pressure = int(row["pressure_mTorr"])
        frac = int(row["N2_percent"]) if kang else 100
        source = 200. if kang else float(row["power_W"])
        experiment = dict(template=name,pressure_mTorr=pressure,N2_percent=frac,source_W=source,
                          measurements={k:float(v) for k,v in row.items() if v and k not in
                                       ("pressure_mTorr","N2_percent","power_W")})
        yield experiment


def icp_study():
    rows = []
    # Vary pressure, gas and power independently. Retain the full legacy grid,
    # with a stratified physics screen from pure Ar through pure N2.
    for name in icp.PROBES:
        kang = name=="kang_2011"
        g = Project.from_template(name).model.geometry
        skin = math.sqrt(math.pi*13.56e6*4.e-7*math.pi/58.e6)
        winding = skin*2*math.pi*sum(g.rings)/(2*(g.coil_width+g.coil_height))
        for experiment in reference_points(name):
            pressure = experiment["pressure_mTorr"]
            frac = experiment["N2_percent"]
            source = experiment["source_W"]
            p = {"pressure": f"{pressure} mTorr", "gas.N2": frac/100.}
            def solve(label, power=source, **kw):
                params = p | dict(microwave_power=power) | kw
                item = icp_case(experiment,label,params)
                rows.append(item)
                print(name,pressure,frac,source,label,item["eligible"],item.get("error",item.get("warnings")),
                      round(item["elapsed_s"],2),flush=True)

            solve("legacy",160. if kang else source)
            if kang and frac not in (0,10,50,100):continue
            if kang: solve("source")
            al = dict(wall_conductivity=35.8e6)
            solve("Al",**al)
            solve("SUS",wall_conductivity=1.45e6)
            solve("Al_winding",**al,coil_resistance=winding)
            # Only the sum is identifiable. Attribute everything beyond the
            # isolated-turn estimate to series hardware for bookkeeping.
            solve("Al_series",**al,coil_resistance=winding,matching_resistance=.6-winding)
            solve("broadening",nonlocal_broadening=.25)
            local = dict(gas_heat=True, rate_model="local", coulomb="ee_ei")
            if frac:
                local.update(vibration_model="transport", vibration_grid=[100.,2400.,5500.,10500.,27000.])
            solve("local",160. if kang else source,**local)
            solve("combined",**local,**al,coil_resistance=winding,matching_resistance=.6-winding)
    return summarize_icp(rows)


def summarize_icp(rows):
    summaries = {}
    for name in icp.PROBES:
        cases = [t for t in rows if t["template"]==name]
        legacy = [t for t in cases if t["variant"]=="legacy"]
        key = lambda t: (t["pressure_mTorr"],t["N2_percent"],t["source_W"])
        baseline = {key(t):t for t in legacy if t["eligible"]}
        table = {}
        for variant in sorted({t["variant"] for t in cases}):
            group = [t for t in cases if t["variant"]==variant]
            good = [t for t in group if t["eligible"] and key(t) in baseline]
            metrics = {}
            for k in icp.FIELDS:
                common = [t for t in good if k in t["relative"]]
                if not common:continue
                def err(ts):
                    return median(abs(t["relative"][k]) for t in ts)
                metrics[k] = dict(n=len(common),median_absolute_relative=err(common),
                                  matched_legacy=err([baseline[key(t)] for t in common]),
                                  median_signed_relative=median(t["relative"][k] for t in common))
            eff = [t["stats"]["efficiency"] for t in good]
            table[variant] = dict(attempted=len(group),converged=sum(t["converged"] for t in group),
                                  eligible=sum(t["eligible"] for t in group),paired=len(good),metrics=metrics,
                                  efficiency_range=[min(eff),max(eff)] if eff else None)
        summaries[name] = table
    return dict(sources=dict(
        kang="https://utheme.utoulouse.fr/files/original/bd778b608f38b24c1991fc98741e04eee8b53ecb.pdf#page=117",
        kang_model="https://utheme.utoulouse.fr/files/original/bd778b608f38b24c1991fc98741e04eee8b53ecb.pdf#page=124",
        shin="https://www.mdpi.com/2079-6412/12/10/1372",
        series="https://pmc.ncbi.nlm.nih.gov/articles/PMC4887237/",
        aluminium="https://americanmadeprogram.org/challenges/cable/docs/rules/CABLE_Prize_Official_Rules.pdf#page=60",
        stainless="https://www-pub.iaea.org/MTCD/Publications/PDF/TCS-48_web.pdf#page=181"),
        notes=["Legacy Kang 160 W corresponds to assumed 80% absorption of 200 W. Local uses the same nominal power.",
               "Other variants take reported source W as net input. Shin source power is not a measured plasma input.",
               "Kang screen at 0,10,50,100% N2 and all pressures. Legacy all 31. Shin all 9.",
               "Point samples in model coordinates. Position offsets are sensitivity tests, not instrument uncertainties.",
               "Cu estimate Rs * 2 pi sum(r) / perimeter at 58 MS/m. No proximity effect or leads.",
               "0.6 ohm stress test from another cell. Equivalent hardware loss includes all excess over Cu estimate.",
               "Leontovich loss on enclosure. No discrete shield slots. Extra 0.25 omega is a sensitivity, not kinetic heating.",
               "Compare eligible matched pairs only. A converged numerical state does not guarantee model applicability."],
        summary=summaries, rows=rows)


def transport_comparison(report):
    # Korolov et al. Table A2 and Dahl et al. Table 2. In the latter
    # 2 D_L = w^2 tau_D, with w the measured bulk speed, not MC flux.
    argon = {50.75:3.91,89.38:3.89,131.9:3.93,193.8:4.40,298.7:4.40}
    nitrogen = {45.:6.09,75.:4.47,95.:3.96,112.5:3.45,137.5:2.65,172.5:2.10}
    report["sources"].update(Ar_diffusion=drift.SOURCES["Ar"].replace("#page=10","#page=11"),
                             N2_diffusion="https://hdl.handle.net/20.500.11850/59157#page=6")
    report["notes"].extend(["Ar Table A2 omits 30.78 Td. N2 ND_L = (observed w)^2 N tau_D / 2 (Table 2).",
                            "Negative N2 observations at 45 and 75 Td tabulated as signed differences only.",
                            "The bulk gap divided by the observed discrepancy is an accounting ratio, not an experimental causal fraction."])
    for c in report["conditions"]:
        td = c["td"]
        if c["gas"]=="Ar":
            ref = argon[td]*1.e24 if td in argon else None
        else:
            ref = .5*c["observed_bulk_mps"]**2*nitrogen[td]*1.e14
            if td in (45.,75.):
                c["effective_m3s"] = {45.:-.04e-18,75.:-.06e-18}[td]
        c["observed_ND_L"] = ref
        for m in c["models"].values():
            s = m["stats"]
            m["diffusion_relative"] = s["bulk_D_l_N"]/ref-1 if ref else None
            m["rate_delta_m3s"] = s["ion_m3s"]-c["effective_m3s"]
            m["gap_over_discrepancy"] = s["bulk_flux_gap"]/(s["bulk_velocity"]-c["observed_bulk_mps"])
            m["mean_birth_displacement_m"] = (s["ion_position_moment"]*m["measurement_s"]*m["ensemble"]/s["ions"]
                                              if s["ions"] else None)
    report["median_abs_relative"] = {}
    for name in drift.SAMPLES:
        cases = [c for c in report["conditions"] if c["gas"]==name]
        table = {}
        for model in cases[0]["models"]:
            table[model] = {}
            for metric in ("bulk_relative","diffusion_relative","rate_relative","flux_vs_two_term"):
                def aggregate(group):
                    values = [abs(c["models"][model][metric]) for c in group if c["models"][model][metric] is not None]
                    return median(values) if values else None
                table[model][metric] = dict(all=aggregate(cases),holdout=aggregate(c for c in cases if c["holdout"]))
        report["median_abs_relative"][name] = table

def target(key):
    return WORK / f'phase2a_{key}.json'



def series_study():
    """A lumped hardware loss IN PLACE OF the resolved wall losses.

    The GEC vacuum measurement included surrounding metal. This independent
    upper stress case therefore uses PEC and no added matching term.
    """
    rows = []
    for name in icp.PROBES:
        for experiment in reference_points(name):
            pressure = experiment["pressure_mTorr"]
            frac = experiment["N2_percent"]
            source = experiment["source_W"]
            p = {"pressure": f"{pressure} mTorr", "gas.N2": frac/100.}
            if frac not in (0,10,50,100):continue
            params = p | dict(microwave_power=source,wall_conductivity=0.,coil_resistance=.6)
            item = icp_case(experiment,"lumped_PEC",params)
            rows.append(item)
            print(name,pressure,frac,source,item["eligible"],round(item["elapsed_s"],2),flush=True)
    return dict(rows=rows)


def paired_icp(report):
    cold = report["icp"]["rows"]
    warm = report["ramp"]["rows"]
    assert [r["cold_index"] for r in warm] == [i for i,r in enumerate(cold) if not r["converged"]]
    recovered = list(cold)
    for r in warm:
        i = r["cold_index"]
        assert r["settings"] == cold[i]["settings"] and r["variant"] == cold[i]["variant"]
        if r["eligible"]:
            recovered[i] = r
    report["ramp"]["summary_after_retry"] = summarize_icp(recovered)["summary"]
    report["icp"]["notes"].extend([
        "GEC hardware loss includes surrounding metal. Only lumped_PEC substitutes this as a complete 0.6 ohm load.",
        "Al_series and combined add independent 0.6 ohm series stress to an explicitly resolved Al wall.",
        "Cold and continuation results are separate. Effects below use only design-eligible cold pairs.",
        "Probe sensitivity uses point samples; no uncertainty distribution for probe location is assumed."])
    report["icp"]["effects"] = {}
    for name in icp.PROBES:
        def index(label):
            return {(r["pressure_mTorr"],r["N2_percent"],r["source_W"]):r
                    for r in cold+report["series"]["rows"] if r["template"]==name and r["variant"]==label and r["eligible"]}
        source = "source" if name=="kang_2011" else "legacy"
        tests = [(source,v) for v in ("Al","SUS","broadening","lumped_PEC")]
        if source!="legacy":tests.append(("legacy",source))
        tests += [("Al","Al_winding"),("Al_winding","Al_series"),("legacy","local"),
                  ("Al_series","combined"),("legacy","combined")]
        pairs = []
        for before,after in tests:
            x,y = index(before),index(after)
            common = sorted(x.keys() & y.keys())
            metrics = {}
            for k in icp.FIELDS:
                ids = [i for i in common if k in x[i]["relative"]]
                if not ids:continue
                def errors(rows):
                    return median(abs(rows[i]["relative"][k]) for i in ids)
                metrics[k] = dict(n=len(ids),before_med_abs=errors(x),after_med_abs=errors(y),
                                  median_change_in_relative_error=median(y[i]["relative"][k]-x[i]["relative"][k] for i in ids))
            efficiencies = [y[i]["stats"]["efficiency"] for i in common]
            pairs.append(dict(before=before,after=after,common=common,metrics=metrics,
                              efficiency_range=[min(efficiencies),max(efficiencies)] if common else None))
        legacy = list(index("legacy").values())
        shifts = []
        for j,s in enumerate(legacy[0]["samples"]):
            changes = {}
            for k in ("Te_eV","ne_m3"):
                rel = [r["samples"][j][k]/r["samples"][0][k]-1 for r in legacy]
                changes[k] = dict(median=median(rel),minimum=min(rel),maximum=max(rel))
            shifts.append(dict(rz_m=s["rz_m"],relative_to_probe=changes))
        report["icp"]["effects"][name] = dict(pairs=pairs,legacy_probe_shifts=shifts)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parts = dict(swarm=swarm,icp=icp_study,branch=branch_study,ramp=ramp_study,series=series_study)
    parser.add_argument('part', choices=(*parts,'combine'))
    part = parser.parse_args().part
    if part == 'combine':
        report = {k: json.loads(target(k).read_text(encoding="utf8")) for k in parts}
        transport_comparison(report["swarm"])
        paired_icp(report)
        report["inputs_sha256"] = {str(f.relative_to(BASE).as_posix()):hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in (BASE/'drift.py',*(BASE/'reference'/f'{n}.csv' for n in icp.PROBES))}
        dest = OUTPUT
    else:
        start = time.perf_counter()
        report = parts[part]()
        report["elapsed_s"] = time.perf_counter()-start
        dest = target(part)
    dest.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == '__main__':
    main()
