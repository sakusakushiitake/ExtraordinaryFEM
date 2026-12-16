"""Fully implicit planar RF fluid study and phase-dependent diagnostics."""
from __future__ import annotations

import numpy as np


def tabulate(tables,name,energy,values,method="pchip"):
    """Pack a local cubic in increasing powers of energy. Energies are in eV."""
    from scipy.interpolate import CubicSpline, PchipInterpolator
    if method=="spline":
        coeff=CubicSpline(energy,values,bc_type="natural").c
    elif method=="pchip":
        coeff=PchipInterpolator(energy,values).c
    else:
        raise ValueError("Unknown RF interpolation method")
    tables[name+"_energy"]=np.asarray(energy,dtype=float)
    tables[name+"_coefficients"]=np.ascontiguousarray(coeff[::-1].T).ravel()


def phases(series):
    """View the final time history as (time, axial point) arrays."""
    n=len(series["rf_z"])
    profiles={key:np.asarray(series[key]).reshape(-1,n)
             for key in ("rf_ne","rf_ni","rf_phi","rf_energy")}
    profiles.update({key:np.asarray(series[key]).reshape(-1,n-1)
             for key in ("rf_E","rf_iz","rf_heating","rf_ion_heating")})
    if "rf_vi" in series:profiles["rf_vi"]=np.asarray(series["rf_vi"]).reshape(-1,n)
    profiles["rf_Te"]=profiles["rf_energy"]/profiles["rf_ne"]*(2./3.)
    return profiles


def current_error(series):
    """Maximum imbalance between the electrode currents, normalized by peak."""
    left=np.asarray(series["rf_J_left"])
    right=np.asarray(series["rf_J_right"])
    return float(abs(left-right).max()/max(abs(left).max(),abs(right).max(),1.e-24))

def grid(model):
    """Normal coordinate, powered plane at z=0. Refine both sheaths."""
    p=model.parameters
    x=np.linspace(0.,1.,p.rf_cells+1)
    return model.geometry.gap*(x-p.rf_stretch*np.sin(2*np.pi*x)/(2*np.pi))


def initial(model,previous=None):
    p=model.parameters
    z=grid(model)
    if previous is None:
        seed=p.ne_initial*(np.ones_like(z) if p.rf_seed=="uniform" else .025+.975*np.sin(np.pi*z/z[-1]))
        return dict(z=z,ne=seed,ni=seed,energy_density=seed*(1.5*p.te_initial),
                    potential=p.voltage*(1.-z/z[-1]))
    if previous.model.parameters.mode!="rf_fluid":
        raise ValueError("RF initialization requires a phase-resolved result")
    base=phases(previous.series)
    state={"z":z,**{key:np.interp(z,previous.series["rf_z"],base[field][-1]) for key,field in (
        ("ne","rf_ne"),("ni","rf_ni"),("energy_density","rf_energy"),("potential","rf_phi"))}}
    if "rf_vi" in base:state["ion_velocity"]=np.interp(z,previous.series["rf_z"],base["rf_vi"][-1])
    return state


def coefficients(model,rates):
    from .chemistry import ME,KB,EV
    p=model.parameters
    if p.rf_electron_model!="project":
        from .becker import tables
        return tables(p.pressure,p.rf_electron_model)
    ng=p.pressure/(KB*p.gas_temperature)
    kT=KB*p.gas_temperature/EV
    tables={}
    mu=rates["mobility_N"]/ng
    diffusion=rates["diffusion_N"]/ng if p.electron_transport=="eedf" else mu*rates["temperature"]
    loss=rates["Ar_loss"]+(3*ME/(39.948*1.66053906660e-27))*rates["Ar_mt"]*(rates["temperature"]-kT)
    for key,array in (("mobility",mu),("diffusion",diffusion),
                      ("ionization",rates["Ar_ion"]*ng),("loss",loss*ng)):
        tabulate(tables,key,1.5*rates["temperature"],array)
    return tables


def config(model):
    p=model.parameters
    area=np.pi*model.geometry.wafer_radius**2
    # Reference values at 1 Torr, 300 K. Ion mobility and diffusion both
    # scale as inverse gas density, with constant effective ion temperature.
    scale=(133.322/p.pressure)*(p.gas_temperature/300.)
    from .becker import frost_mobility
    mu=(frost_mobility(p.pressure,p.gas_temperature) if p.rf_drag=="frost" else p.rf_ion_mobility*scale)
    return dict(log_fem=int(p.rf_discretization=="fem"),conservative_time=1,
                time_order=p.rf_order,steps=p.rf_samples,dt=1./(p.rf_samples*p.bias_frequency),
                cycles=p.max_iterations,cycle_mixing=p.anderson,periodic_tolerance=p.tolerance,
                balance_tolerance=.001,newton_tolerance=1.e-10,
                bias_voltage=p.bias_voltage,bias_frequency=p.bias_frequency,offset_voltage=p.voltage,
                target_W_m2=p.bias_power/area if p.bias_mode=="power" else 0.,
                capacitance_per_area=p.blocking_capacitance/area if p.rf_blocking else 0.,
                secondary_emission=p.secondary_emission,secondary_ev=p.rf_secondary_energy,
                ground_emission=p.rf_ground_emission if p.rf_ground_emission is not None else p.secondary_emission,
                ion_inertia=int(p.ion_transport=="momentum"),ion_frost=int(p.rf_drag=="frost"),
                pressure=p.pressure,gas_temperature=p.gas_temperature,
                becker_wall=int(p.rf_wall=="drift_thermal"),
                moment_type={"project":0,"dda53":1,"ddan":2}[p.rf_electron_model],
                target_A_m2=p.rf_current_density if p.bias_mode=="current" else 0.,
                background_pairs=p.rf_background_pairs,birth_ev=p.rf_background_energy,
                step_refinement=p.rf_step_refinement,max_newton=p.rf_max_newton,
                energy_floor=p.rf_energy_floor,closure_density=p.rf_closure_density,
                closure_energy=p.rf_closure_energy,absolute_current_tolerance=p.rf_absolute_tolerance,
                mui=mu,di=p.rf_ion_diffusion*scale)


def solve(model,state,rates,progress=None):
    from . import _core
    from .chemistry import EV
    p=model.parameters
    z=grid(model)
    tables=coefficients(model,rates)
    state=state or initial(model)
    if not np.array_equal(state["z"],z):raise ValueError("RF initialization grid mismatch")
    out=_core.rf_fluid(config(model),state,tables,progress)
    s=out["series"]
    a=out["stats"]
    warning=out["warnings"]
    area=np.pi*model.geometry.wafer_radius**2
    xx=phases(s)
    for name,key in (("ne","rf_ne"),("Ar_plus","rf_ni"),("potential","rf_phi"),
                     ("Te","rf_Te"),("electron_energy_density","rf_energy")):
        out["nodes"][name]=np.tile(xx[key].mean(axis=0),2)
    if "rf_vi" in xx:
        out["nodes"]["Ar_plus_uz"]=np.tile((xx["rf_vi"]*xx["rf_ni"]).mean(0)/xx["rf_ni"].mean(0),2)
    out["nodes"]["space_charge"]=EV*(out["nodes"]["Ar_plus"]-out["nodes"]["ne"])
    for name,key in (("Ez","rf_E"),("ionization","rf_iz"),("q_electron","rf_heating"),("q_ion","rf_ion_heating")):
        out["cells"][name]=np.tile(xx[key].mean(axis=0),2)
    out["cells"]["E_rms"]=np.tile(np.sqrt(np.mean(xx["rf_E"]**2,axis=0)),2)
    def mean(name):return float(np.mean(s["rf_"+name]))
    def rel(lhs,rhs):return (lhs-rhs)/max(abs(lhs),abs(rhs),1.e-30)
    J=s["rf_J_left"]
    t=s["rf_time"]
    harmonic=np.exp(-2j*np.pi*p.bias_frequency*t)
    v1=2*np.mean(harmonic*s["rf_voltage"])
    i1=2*area*np.mean(harmonic*J)
    Z=v1/i1 if abs(i1)>1.e-24 else 0j
    a.update(bias_power=a["rf_W_m2"]*area,bias_voltage=abs(v1),bias_current=abs(i1),
             rf_impedance_re=Z.real,rf_impedance_im=Z.imag,
             bias_to_electrons=mean("e_power")*area,bias_to_ions=mean("i_power")*area,
             electron_volume_loss=mean("loss")*area,
             electron_wall_loss=area*(mean("Gw_left")+mean("Gw_right")),
             rf_current_error=current_error(s),ion_arrival_m2s=mean("Gi_left"),
             electrode_dc_A=mean("J_left")*area,ne_max=float(out["nodes"]["ne"].max()),
             rf_electron_balance=rel(mean("production"),mean("Ge_left")+mean("Ge_right")),
             rf_min_energy=float(min(s["rf_min_energy"])),rf_max_energy=float(max(s["rf_max_energy"])))
    a["energy_error"]=rel(a["bias_to_electrons"],a["electron_volume_loss"]+a["electron_wall_loss"])
    a["rf_balance_error"]=rel(a["bias_power"],a["bias_to_electrons"]+a["bias_to_ions"])
    a["worst_power_error"]=max(abs(a[k]) for k in ("energy_error","rf_balance_error"))
    s["iteration"]=s["cycle_iterations"]
    s["residual"]=s["cycle_residual"]
    for attr in ("residual","ne_avg","rf_W_m2","dc_bias","rf_amplitude","rf_ion_balance"):
        s["history_"+attr]=s["cycle_"+attr]
    s["phase_deg"]=np.arange(1,p.rf_samples+1)*(360./p.rf_samples)
    warning.append("rf_planar")
    if p.rf_background_pairs:warning.append("rf_background")
    if p.rf_closure_density or p.rf_energy_floor or p.rf_absolute_tolerance:
        warning.append("rf_regularization")
    if a["rf_refinements"]:warning.append("rf_time_refined")
    if p.rf_electron_model!="project":warning.append("rf_becker")
    lo,hi=tables["mobility_energy"][[0,-1]]
    if a["rf_min_energy"]<lo or a["rf_max_energy"]>hi:warning.append("rf_eedf_clipped")
    if not a["converged"]:warning.append("rf_periodic")
    if a["worst_power_error"]>.01 or max(a["rf_current_error"],abs(a["rf_electron_balance"]),a["rf_ion_balance"])>.01:
        warning.append("rf_conservation")
    return out

