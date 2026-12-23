"""Local, pinned collision benchmarks. External cross-section files are not redistributed."""
from pathlib import Path
import argparse
import json

from extraordinaryfem import ElectronMixture, Project


def run(directory, output, incident=None):
    project = Project.from_template("swp_50ohm").set_parameters(
        bias_mode="off",microwave_reference="incident",microwave_power=500.)
    gases = [{"He":1.}, {"N2":1.}, {"H2":1.}, {"O2":1.}, {"NH3":1.},
             *[{"He":.9, gas:.1} for gas in ("N2","H2","O2","NH3")],
             {"Ar":.9,"H2":.1}, {"Ar":.9,"O2":.1}, {"He":.5,"Ar":.4,"N2":.1}]
    data = dict(schema="phase8-mixtures-v1", reference="incident", frequency_Hz=915e6,
                pressure_Pa=30.,temperature_K=400.,field_Td=2500., ne_m3=5e16,swarm=[],global_He=[],
                experimentally_validated=False, recommendation_eligible=False, sources={})
    output.parent.mkdir(exist_ok=True,parents=True)
    for gas in gases:
        for bins in (1600,3200):
            row = dict(gas=gas,bins=bins)
            try:
                mix = ElectronMixture(gas=gas,bins=bins).prepare(directory)
                s = mix.swarm(data["field_Td"])["solution"]
                data["sources"].update(mix.sources)
                wave = mix.microwave(project,field_td=data["field_Td"],ne=data["ne_m3"])
                row.update({k:s[k] for k in ("flags","normalization_error","energy_error","temperature",
                    "ionization_N","attachment_N","conductivity_per_electron_real","conductivity_per_electron_imag",
                    "tail_probability")},power=wave["power"],wave_warnings=wave["warnings"])
            except (ValueError,RuntimeError,ArithmeticError) as exc:
                row.update(error=str(exc))
            print(gas,bins,row.get("temperature"),row.get("error"),flush=True)
            data["swarm"].append(row)
        output.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
    if incident:
        incident.parent.mkdir(exist_ok=True,parents=True)
        branches = []
        for x in (0.,.01,.1,.5):
            gas = {"He":1.-x,"N2":x}
            mixture = ElectronMixture(gas=gas,bins=3200).prepare(directory)
            for seed in (5.e16,1.e15,1.e16,2.e17,8.e17):
                try:
                    branch = mixture.helium_balance(project,initial_ne=seed)
                    branch.pop("sources")
                except (ValueError,RuntimeError,ArithmeticError) as exc:
                    branch = dict(N2=x,initial_ne=seed,error=str(exc),converged=False)
                branches.append(branch)
                print("incident",x,seed,branch["converged"],branch.get("ne_m3"),flush=True)
            incident.write_text(json.dumps(branches,allow_nan=False),encoding="utf-8")
    project.set_parameters(microwave_reference="absorbed")
    for x in (0.,.01,.1,.5):
        gas = {"He":1.-x,"N2":x}
        for bins,k in ((1600,6.8e-17),(3200,6.8e-17),(3200,5.e-17)):
            mixture = ElectronMixture(gas=gas,bins=bins).prepare(directory)
            try:
                balance = mixture.helium_balance(project,penning_m3_s=k)
                balance.pop("sources")
            except (ValueError,RuntimeError,ArithmeticError) as exc:
                balance = dict(gas=gas,bins=bins,error=str(exc),converged=False)
            data["global_He"].append(balance)
            print(x,bins,k,balance.get("converged"),balance.get("ne_m3"),flush=True)
        output.write_text(json.dumps(data,allow_nan=False),encoding="utf-8")
    if any("error" in row for row in data["swarm"]):
        raise SystemExit("Some prescribed loads failed")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--incident",type=Path,help="Save the incident-power multi-start comparison separately")
    args = parser.parse_args()
    if args.incident and args.incident.resolve()==args.output.resolve():
        parser.error("Use separate paths for incident and absorbed power")
    run(args.directory,args.output,args.incident)
