"""Microwave envelope controls; all W values refer to the chosen power plane."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from extraordinaryfem import Project, PulseStepError, Result


CASES = {
    "constant": dict(frequency=1e3,duty=1.,power_on=500.,cycles=1,steps_per_cycle=4),
    "slow": dict(frequency=1e3,duty=.5,power_on=500.,cycles=12,steps_per_cycle=16,
                 edge_refinements=5),
    "shallow": dict(frequency=1e5,duty=.5,power_on=500.,power_off=400.,cycles=24,steps_per_cycle=8),
    "fast": dict(frequency=1e5,duty=.5,power_on=500.,cycles=6,steps_per_cycle=32),
    "ramps": dict(frequency=2.e4,duty=.4,power_on=500.,power_off=50.,rise_s=2e-6,fall_s=2e-6,
                  cycles=4,steps_per_cycle=20),
    "unbiased": dict(frequency=1e5,duty=.5,power_on=500.,cycles=4,steps_per_cycle=8),
    "vibrational": dict(frequency=1e5,duty=.5,power_on=500.,cycles=2,steps_per_cycle=8),
    "nonlinear": dict(frequency=1e5,duty=.5,power_on=50.,power_off=35.,cycles=1,steps_per_cycle=4),
}


def make_project(name):
    p = Project.from_template("swp_50ohm").set_parameters(size=.008,inner_power_fraction=1.,
        tm_basis="radial", compute_device="cpu", max_iterations=400)
    if name=="unbiased":
        p.set_parameters(bias_mode="off")
    if name=="vibrational":
        p.set_parameters(vibration_model="transport", cold_rates="extended", triplet_solver="coupled")
    if name=="nonlinear":
        p.set_parameters(size=.005,pressure=100.,microwave_reference="absorbed",
                         wave_pressure=3.,wave_response="nonlinear",wave_harmonics=5)
    return p


def report(r):
    data = r.metadata["pulse"]
    s = r.series
    initial = data["initial"]
    time = s["pulse_time_s"]
    dt = s["pulse_dt_s"]
    power = s["pulse_power_W"]
    stored = dt@s["pulse_electron_storage_W"]
    difference = s["pulse_electron_energy_J"][-1]-initial["electron_energy_J"]
    ledger = float(abs(stored-difference)/max(1.e-20,abs(difference),abs(stored),initial["electron_energy_J"]))
    if ledger > 1e-8 or np.any(dt<=0) or not np.allclose(np.diff(np.r_[0., time]),dt,rtol=1.e-9,atol=1.e-20):
        raise ValueError("Physical-time inventory check failed")
    if abs(float(power@dt/time[-1])-data["average_setpoint_W"]) > 1e-8:
        raise ValueError("Pulse power mismatch")
    return dict(cycles=len(data["cycles"]),steps=data["steps"],periodic=data["periodic"],
                attempted=data.get("total_attempts",data["attempts"]),retries=len(data["retries"]),
                grid=data["timestep_verified"],grid_change=data.get("time_grid_change",{}),
                mean_power=data["average_setpoint_W"],mean_absorbed_W=r.stats["pulse_mean_absorbed_W"],
                mean_ne=r.stats["pulse_mean_ne"],residual_ne=data["residual_ne_m3"],
                mean_ion_flux=r.stats["pulse_mean_ion_flux"],initial_ne=initial["ne"],
                electron_storage_error=ledger,cycle_error=r.stats["pulse_cycle_error"],
                warnings=r.warnings,continuous=data.get("continuous",{}),
                peak_energy_error=float(np.max(abs(s["pulse_energy_error"]))),
                peak_particle_error=float(np.max(abs(s["pulse_particle_error"]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",type=Path)
    parser.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    args = parser.parse_args()
    args.path.mkdir(exist_ok=True,parents=True)
    for name in args.cases:
        p = make_project(name)
        settings = CASES[name] | dict(verify_timestep=True,stop_when_periodic=True,compare_cw=True)
        row = dict(case=name,settings=settings,experimentally_validated=False,recommendation_eligible=False)
        try:
            r = p.solve_pulsed(**settings, progress=lambda n,v:print(name,n,v["time_s"],flush=True) if n%64==0 else None)
            archive = r.export(args.path/f"{name}.h5")
            check = Result.load(archive)
            if check.solution_id() != r.solution_id():
                raise ValueError("Pulse HDF5 roundtrip mismatch")
            row.update(report(check))
        except (RuntimeError,ArithmeticError,ValueError) as e:
            row.update(error=str(e))
            if isinstance(e,PulseStepError):
                row.update(reached_s=e.time_s)
        (args.path/f"{name}.json").write_text(json.dumps(row,allow_nan=False),encoding="utf-8")
        print(name,row.get("error"),row.get("grid"),row.get("periodic"),flush=True)


if __name__=="__main__":
    main()
