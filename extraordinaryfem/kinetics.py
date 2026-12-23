"""Time-dependent electron transport in the solved axisymmetric chamber."""
from functools import lru_cache
import numpy as np
from . import chemistry,_core

@lru_cache(maxsize=4)
def collision_table(key=chemistry.BUILTIN,temperature=300.,bins=4800,maximum=240.,ar_replacements=(),forward=False):
    """Compile raw channel cross sections into a null-collision table."""
    if not 100<=bins<=50000 or not 30<=maximum<=4000:raise ValueError("Invalid MCC grid")
    xs=chemistry.CrossSections(key,tg=temperature,n=bins,max_ev=maximum,ar_replacements=ar_replacements)
    channels=[]
    for i,gas in enumerate(chemistry.TARGETS):
        if gas in xs.gases:channels.append((i,0,0.,xs.elastic[gas]))
    types={"meta":2,"A":2,"vibration":3,"rotation":4,"diss":5,"ion":6,"di":7}
    for gas,kind,label,threshold,sig in chemistry.swarm_channels(key,xs.u,temperature,ar_replacements):
        if kind in ("ELASTIC","EFFECTIVE"):continue
        channels.append((chemistry.TARGETS.index(gas),types.get(label,1),threshold,sig))
    return _core.ElectronTable(xs.du,*zip(*channels),forward)

def run(result,**changes):
    """Independent finite-time histories, initialized from the local EEDF.

    Returns additional fields and diagnostics. The initial circuit and bulk
    fields are fixed over one set of histories. No field normalization is
    applied to the electron trajectories.
    """
    if result.model.parameters.mode not in ("swp","icp","ccp") or "Te" not in result.nodes:
        raise ValueError("Electron MCC requires a non-extinct SWP, ICP or CCP discharge")
    from .config import changed
    m=changed(result.model,changes)
    p=m.parameters
    controls=m.native()
    controls["electron_samples"]=p.electron_samples or 2048
    table=collision_table(m.chemistry,p.gas_temperature,p.electron_energy_bins,p.electron_max_ev)
    rates,energies,f=chemistry.for_model(m)
    from .local_rates import DistributionBlocks
    if isinstance(f,DistributionBlocks):
        raise ValueError("Electron MCC injection requires a resident EEDF table. Reduce rate axes or energy_cells.")
    weight=np.sqrt(energies)
    if p.kinetic_grid=="refined":
        from .kinetic_grid import widths_from_centres
        weight*=widths_from_centres(energies)
    cdf=np.cumsum(f*weight,axis=1)
    cdf/=cdf[:,[-1]]
    def subset(arr,names):
        return {k:v for k,v in arr.items() if k in names or k.startswith(("Er_","Ez_","Hphi_","Aphi_","Br_","Bz_"))}
    node=subset(result.nodes,("Ar","N","N2","Ar_plus","N2_plus","N_plus","ne","Te","Tg","potential","nu_m","vibration_energy"))
    if p.hybrid_iterations:
        from .local_rates import weights,coordinates
        interpolation=list(weights(rates,coordinates(result.nodes)))
        def rate(name):
            return sum(factor*rates[name][idx] for idx,factor in interpolation)
        node["ref_loss"]=sum(node[gas]*rate(gas+"_loss") for gas in chemistry.TARGETS if gas+"_loss" in rates)
        for name in ("Ar_ion","N2_ion","N_ion","N2_di","Ar_meta","N2_A","N2_diss"):
            if name in rates:node["ref_"+name]=rate(name)
    kernel=result.mesh.kernel
    bias=("bias_Er_re","bias_Er_im","bias_Ez_re","bias_Ez_im")
    cells=subset(result.cells,bias)
    waves=result
    marks=result.series.get("wave_marks")
    if marks is not None or p.electron_wave_refinements:
        # Projecting E before a trajectory removes short-wavelength heating.
        waves=result.wave_solution(additional_levels=p.electron_wave_refinements)
        marks=waves.series.get("transport_wave_marks",np.array([]))
        node,cells=kernel.wave_prolong(marks,{k:v for k,v in node.items() if not k.startswith("Hphi_")},
                                       {k:v for k,v in cells.items() if k in bias})
        node.update(subset(waves.nodes,()))
        cells.update(subset(waves.cells,()))
    projection=None
    if p.electron_field=="edge":
        if p.mode!="swp":raise ValueError("Edge recovery requires SWP fields")
        projection=waves.recover_electric()
        cells.update(projection["cells"])
    series={k:result.series[k] for k in ("ground_drop","wafer_drop","rf_cos","rf_sin") if k in result.series}
    if p.mode=="swp":
        series["wave_power_W"]=np.asarray([waves.stats["incident"]])
    series.update({k:rates[k] for k in ("ionization_grid","tg_grid","fraction_grid","dissociation_grid","vibration_energy_grid") if k in rates})
    out=_core.electron_mc(waves.mesh.kernel,controls,node,cells,series,table,rates["temperature"],energies,cdf)
    if projection is not None:
        out["stats"].update(projection["stats"])
        for name in ("inner","outer"):
            if projection["stats"]["edge_correction_"+name]>.1:
                out["warnings"].append("mcc_recovery")
                break
    if marks is not None:
        out["nodes"],out["cells"]=kernel.wave_restrict_tracks(marks,out["nodes"],out["cells"])
        out["stats"]["seconds_mc_wave"]=waves.metadata["solve_seconds"]
        out["stats"]["mc_wave_absorbed_W"]=waves.stats["absorbed"]
        out["stats"]["mc_wave_levels"]=p.electron_wave_refinements+result.stats.get("wave_levels",0.)
        if "wave_budget" in waves.warnings:out["warnings"].append("wave_budget")
    return out

def merge(result,out):
    result.nodes.update(out["nodes"]);result.cells.update(out["cells"])
    result.stats.update(out["stats"]);result.series.update(out["series"])
    result.warnings=list(dict.fromkeys([*result.warnings,*out["warnings"],"mcc_frozen"]))
    p=result.model.parameters
    if p.mode in ("swp","icp") and result.stats.get("absorbed",0)>0:
        reference=result.stats.get("mc_wave_absorbed_W",result.stats["absorbed"])
        delta=result.stats["mc_rf_work_W"]/max(reference,1.e-30)-1
        result.stats["mc_power_difference"]=delta
        if abs(delta)>.2:result.warnings.append("mcc_power")
        if abs(result.stats.get("mc_dc_error_W",0.))>.01*result.stats["absorbed"]:
            result.warnings.append("mcc_dc_step")
        result.stats["mc_window_difference"]=result.stats["mc_window_mw_W"]/max(reference,1.e-30)-1
    result.metadata["electron_mcc"]=dict(dimension="2D3V",scheme="Boris + null collisions",
        seed=p.random_seed,excitation="DC bulk and harmonic TM/TE fields, periodic wall energy barriers",
        max_ev=p.electron_max_ev,bins=p.electron_energy_bins,filter_m=p.electron_smoothing,
        sharing="equal energy, isotropic",field=p.electron_field,experimental_validation=False)

def hybrid(base,resolve):
    """Interleave the fluid solve with trajectory estimates of inelastic rates.

    Mover and fluid share identical angular frequency, pressure and cross
    sections. A damped, bounded ratio to the local rate on the same paths
    corrects the tabulation while retaining its temperature derivative.
    The RF constitutive law itself stays local. The initial fluid
    checkpoint remains valid even if the statistical stage is cancelled.
    """
    p=base.model.parameters
    kernel=base.mesh.kernel
    g=np.asarray(kernel.gas_nodes)
    v=np.asarray(kernel.volumes)
    original=base
    current=base
    before={}
    history=[]
    flags=[]
    ok=False
    total_seconds=0.
    iterations=0
    for outer in range(p.hybrid_iterations+1):
        if "Te" not in current.nodes or not current.convergence["converged"]:
            break
        out=run(current)
        total_seconds+=out["stats"]["seconds_electron_mcc"]
        if set(out["warnings"])&{"mcc_truncation","mcc_empty"}:
            merge(current,out)
            flags.append("hybrid_invalid")
            break
        ne=current.nodes["ne"][g]
        updates={}
        worst=0.
        limited=0.
        for key,ref in list(out["nodes"].items()):
            if not key.startswith("ref_"):continue
            del out["nodes"][key]
            name=key[4:]
            expected=ref[g]
            target=out["nodes"]["mc_"+name][g]
            if expected.max()<=0:continue
            # Reference is the conditional average on the same tracks as
            # target. A small prior suppresses noise below the resolved tail.
            prior=expected.max()*1.e-5
            ratio=(target+prior)/(expected+prior)
            bounded=np.clip(ratio,1/p.hybrid_limit,p.hybrid_limit)
            old=before.get("kin_"+name,np.ones_like(target))
            goal=1+p.hybrid_weight*(bounded-1.)
            weight=v*ne*expected
            if name!="loss":weight=weight*current.nodes[name.split("_")[0]][g]
            scale=float(weight.sum())
            if scale<=0:continue
            error=float(weight@np.abs((goal-old)/old)/scale)
            worst=max(worst,error)
            limited=max(limited,float(weight@(bounded!=ratio)/scale))
            updates["kin_"+name]=old+p.hybrid_damping*(goal-old)
        history.append(dict(iteration=outer,residual=worst,clipped=limited,ne_avg=current.stats["ne_avg"],
              ionization_s=current.stats["production_s"],mc_ionization_s=out["stats"]["mc_ionizations_s"],
              absorbed=current.stats.get("absorbed",0),electron_temperature=out["stats"]["mc_Te"]))
        if limited>.01:flags.append("hybrid_clipped")
        ok=(outer>0 and worst<p.hybrid_tolerance and not {"mcc_sparse","mcc_noise"}.intersection(out["warnings"]))
        if ok or outer==p.hybrid_iterations or "kin_loss" not in updates:
            merge(current,out)
            break
        before=updates
        init=current.initial_state()|updates
        current=resolve(init,outer+1)
        iterations=outer+1
    if not ok:flags.append("hybrid_iteration")
    current.stats.update(hybrid_iterations=iterations,hybrid_converged=int(ok),
                         hybrid_error=history[-1]["residual"] if history else 1.,
                         seconds_mcc_total=total_seconds)
    for k,f in before.items():
        a=np.zeros(len(current.mesh.points));a[g]=f
        current.nodes[k]=a
    current.metadata["hybrid"]=dict(scheme="paired path rates, bounded Picard",
        baseline_ne=original.stats["ne_avg"],history=history,fully_kinetic=False,
        checkpoint="base fluid solution",conductivity="local")
    current.warnings=list(dict.fromkeys(current.warnings+flags))
    return current

