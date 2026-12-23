"""GUI parameter transitions (gui/src/controlTransitions.ts) against the Python schema.

The TypeScript module is compiled alone with the bundled tsc and executed with
node. Every produced project must pass Model.model_validate, and each reset
rule of the physics panel is checked field by field. The R1 defaults are read
from gui/src/controlWidgets.tsx, the single source the GUI uses.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from extraordinaryfem import Project
from extraordinaryfem.config import Model

ROOT = Path(__file__).resolve().parents[1]
TSC = ROOT / "gui" / "node_modules" / "typescript" / "bin" / "tsc"
SOURCE = ROOT / "gui" / "src" / "controlTransitions.ts"
WIDGETS = ROOT / "gui" / "src" / "controlWidgets.tsx"

TEMPLATES = ("swp_300mm", "icp_300mm", "icp_ar_o2", "icp_sih4_ar", "kang_2011", "ccp_300mm", "dc_glow",
             "cavity", "parallel_plate")
MODES = ("swp", "icp", "ccp", "dc_glow", "microwave", "edge", "electrostatic", "conduction", "magnetic")
COUPLED = ("swp", "icp", "ccp")
AR_N2 = ("swp_300mm", "icp_300mm", "kang_2011", "ccp_300mm", "dc_glow", "cavity", "parallel_plate")
# Backend rules the mode selector does not repair; Model rejects these projects.
NO_RF_SOURCE = ("kang_2011", "dc_glow", "cavity", "parallel_plate")   # ccp needs an active RF source
REJECTED = {**{(t, "ccp"): "CCP requires an active RF source" for t in NO_RF_SOURCE},
            ("cavity", "dc_glow"): "positive electron seed"}

# Runs a list of scenarios: each starts from a parameter set and applies steps
# through the compiled module; returns every intermediate parameter set.
RUNNER = r"""
const fs=require("fs")
const t=require(process.argv[2])
const widgets=fs.readFileSync(process.argv[3],"utf8")
function literal(name){
  const m=widgets.match(new RegExp("export const "+name+"[^=]*=(\\{[\\s\\S]*?\\})\\r?\\n"))
  if(!m)throw new Error("Cannot read "+name+" from controlWidgets.tsx")
  return Function("return ("+m[1]+")")()
}
const defaults=literal("R1_DEFAULTS"),physicalOnly=literal("R1_PHYSICAL_ONLY")
const scenarios=JSON.parse(fs.readFileSync(0,"utf8"))
const out={defaults,physicalOnly,results:{}}
for(const [id,s] of Object.entries(scenarios)){
  let p=s.start
  const states=[]
  for(const step of s.steps){
    if(step.op==="update")p=t.applyParameterUpdate(p,step.v)
    else if(step.op==="mode")p=t.applyModeChange(p,step.mode)
    else if(step.op==="chemistry")p=t.applyChemistryProfile(p,step.profile,defaults,physicalOnly)
    else throw new Error("Unknown step "+step.op)
    states.push(p)
  }
  out.results[id]=states
}
process.stdout.write(JSON.stringify(out))
"""


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")
    if not TSC.is_file():
        pytest.skip("gui/node_modules/typescript is not installed")
    out = tmp_path_factory.mktemp("control_transitions")
    subprocess.run([node, str(TSC), str(SOURCE), "--module", "commonjs", "--target", "es2020", "--strict",
                    "--outDir", str(out)], check=True, capture_output=True, text=True, timeout=300)
    module = out / "controlTransitions.js"
    assert module.is_file()
    script = out / "run.js"
    script.write_text(RUNNER, encoding="utf8")

    def run(scenarios):
        done = subprocess.run([node, str(script), str(module), str(WIDGETS)], input=json.dumps(scenarios),
                              capture_output=True, text=True, timeout=300, check=False)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)
    return run


@pytest.fixture(scope="module")
def bases():
    return {t: Project.from_template(t).model.model_dump(mode="json") for t in TEMPLATES}


def model(base, params):
    return Model.model_validate(base | {"parameters": params})


def mix(gas, ar):
    """controlWidgets.mixGas: keeps the partner gas, rounds like toFixed(8)."""
    partner = "SiH4" if "SiH4" in gas else "O2" if "O2" in gas else "N2" if "N2" in gas else \
        next((k for k in gas if k != "Ar"), "N2")
    return {"Ar": ar, partner: round(1 - ar, 8)}


def test_r1_defaults_come_from_control_widgets(runner):
    out = runner({})
    assert out["defaults"]["chemistry_profile"] == "reference"
    assert out["defaults"]["neutral_transport"] == "common"
    assert out["physicalOnly"]["energy_cells"] == 480 and out["physicalOnly"]["collision_dataset_id"] is None


def test_mode_changes_across_templates(runner, bases):
    scenarios = {f"{t}|{m}": {"start": bases[t]["parameters"], "steps": [{"op": "mode", "mode": m}]}
                 for t in TEMPLATES for m in MODES}
    results = runner(scenarios)["results"]
    accepted = 0
    for key, (p,) in results.items():
        t, m = key.split("|")
        start = bases[t]["parameters"]
        assert p["mode"] == m
        if m not in ("swp", "microwave"):
            assert (p["microwave_reference"], p["wave_pressure"], p["pressure_poles"], p["wave_refinements"]) == \
                ("incident", 0, 0, 0)
        if m == "edge":
            assert (p["matching"], p["wall_conductivity"], p["ne_initial"], p["inner_power_fraction"]) == ("off", 0, 0, 1)
        elif m in COUPLED:
            assert p["ne_initial"] == (start["ne_initial"] or 1e17)
        if m not in COUPLED:
            assert (p["rate_model"], p["gas_model"], p["vibration_model"], p["ion_transport"], p["coulomb"]) == \
                ("inlet", "reservoir", "off", "drift_diffusion", "off")
        else:
            for k in ("rate_model", "gas_model", "vibration_model", "ion_transport", "coulomb"):
                assert p[k] == start[k]
        expected_valid = t in AR_N2 and (t, m) not in REJECTED or t in ("icp_ar_o2", "icp_sih4_ar") and m == "icp"
        if expected_valid:
            model(bases[t], p)
            accepted += 1
        else:
            # O2 / SiH4 chemistry requires ICP; the remaining pairs violate a backend rule.
            message = REJECTED.get((t, m)) or ("O2 requires" if t == "icp_ar_o2" else "R1 requires")
            with pytest.raises(ValidationError, match=message):
                model(bases[t], p)
    assert accepted == 60


def test_partner_gas_mixes(runner, bases):
    scenarios = {}
    for t, ar in (("icp_300mm", .6), ("icp_300mm", 1.), ("icp_ar_o2", .3), ("icp_sih4_ar", .2), ("dc_glow", .7)):
        start = dict(bases[t]["parameters"])
        if "N2" in start["gas"]:
            start = start | {"vibration_model": "transport"}
        scenarios[f"{t}|{ar}"] = {"start": start, "steps": [{"op": "update", "v": {"gas": mix(start["gas"], ar)}}]}
    results = runner(scenarios)["results"]
    for key, (p,) in results.items():
        t, ar = key.split("|")
        assert p["gas"] == mix(bases[t]["parameters"]["gas"], float(ar))
        # Vibrational transport needs N2 in the feed; otherwise the setting is kept.
        kept = scenarios[key]["start"]["vibration_model"]
        assert p["vibration_model"] == (kept if p["gas"].get("N2", 0) > 0 else "off")
    assert results["icp_300mm|0.6"][0]["vibration_model"] == "transport"
    assert results["dc_glow|0.7"][0]["gas"] == {"Ar": .7, "N2": .3}   # pure Ar: partner defaults to N2
    for key, (p,) in results.items():
        model(bases[key.split("|")[0]], p)
    assert results["icp_300mm|1.0"][0]["gas"] == {"Ar": 1.0, "N2": 0}
    assert results["icp_ar_o2|0.3"][0]["gas"] == {"Ar": .3, "O2": .7}
    assert results["icp_sih4_ar|0.2"][0]["gas"] == {"Ar": .2, "SiH4": .8}


def test_rotation_settings_survive_active_edits_and_clear_when_incompatible(runner):
    base = Project.from_template("swp_50ohm").model.model_dump(mode="json")
    start = base["parameters"] | dict(n2_rotation="reversible", kinetic_grid="refined",
        triplet_solver="coupled", cold_rates="extended", n2_rotation_restart=False)
    data = runner({name: {"start": start, "steps": [change]} for name, change in {
        "heat": {"op": "update", "v": {"gas_heat": False}},
        "pure": {"op": "update", "v": {"gas": {"Ar": 1.}}},
        "mode": {"op": "mode", "mode": "electrostatic"},
        "hybrid": {"op": "update", "v": {"electron_samples": 256, "hybrid_iterations": 1}},
    }.items()})["results"]
    assert data["heat"][0] == start | {"gas_heat": False, "electron_heat_fraction": 0, "temperature_jump_mfp": 0}
    for key in ("pure", "mode", "hybrid"):
        p = data[key][0]
        assert p["n2_rotation"] == "forward_only" and p["kinetic_grid"] == "uniform"
        assert p["triplet_solver"] == p["cold_rates"] == "auto"
        assert p["n2_rotation_restart"] is True
        model(base, p)


def test_gas_heat_off_clears_heat_settings(runner, bases):
    start = bases["icp_sih4_ar"]["parameters"]
    out = runner({"r1": {"start": start, "steps": [
        {"op": "chemistry", "profile": "r1_physical"},
        {"op": "update", "v": {"electron_heat_fraction": .5}},
        {"op": "update", "v": {"temperature_jump_mfp": 1.}},
        {"op": "update", "v": {"gas_heat": False}},
        {"op": "update", "v": {"gas_heat": True}}]}})["results"]["r1"]
    heated, off, on = out[2], out[3], out[4]
    assert (heated["electron_heat_fraction"], heated["temperature_jump_mfp"], heated["gas_heat"]) == (.5, 1., True)
    model(bases["icp_sih4_ar"], heated)
    assert (off["gas_heat"], off["electron_heat_fraction"], off["temperature_jump_mfp"]) == (False, 0, 0)
    model(bases["icp_sih4_ar"], off)
    # Turning it on again does not restore the cleared values.
    assert (on["gas_heat"], on["electron_heat_fraction"], on["temperature_jump_mfp"]) == (True, 0, 0)
    model(bases["icp_sih4_ar"], on)


def test_transport_eedf_and_vibration_rules(runner, bases):
    base = bases["kang_2011"]
    start = base["parameters"]
    out = runner({
        "transport": {"start": start, "steps": [
            {"op": "update", "v": {"ion_transport": "momentum"}},
            {"op": "update", "v": {"transport_model": "ambipolar"}},
            {"op": "update", "v": {"transport_model": "poisson"}}]},
        "eedf": {"start": start, "steps": [
            {"op": "update", "v": {"coulomb": "ee_ei"}},
            {"op": "update", "v": {"eedf": "maxwellian"}},
            {"op": "update", "v": {"eedf": "two_term"}}]},
        "vibration": {"start": start | {"hybrid_iterations": 3}, "steps": [
            {"op": "update", "v": {"vibration_model": "transport"}},
            {"op": "update", "v": {"gas": mix(start["gas"], 1.)}}]},
        "vibration_mode": {"start": start, "steps": [
            {"op": "update", "v": {"vibration_model": "transport"}},
            {"op": "mode", "mode": "electrostatic"}]},
    })["results"]
    momentum, ambipolar, poisson = out["transport"]
    assert momentum["ion_transport"] == "momentum"
    assert (ambipolar["transport_model"], ambipolar["ion_transport"]) == ("ambipolar", "drift_diffusion")
    assert (poisson["transport_model"], poisson["ion_transport"]) == ("poisson", "drift_diffusion")
    coulomb, maxwellian, two_term = out["eedf"]
    assert coulomb["coulomb"] == "ee_ei"
    assert (maxwellian["eedf"], maxwellian["coulomb"]) == ("maxwellian", "off")
    assert (two_term["eedf"], two_term["coulomb"]) == ("two_term", "off")
    transport, pure_ar = out["vibration"]
    assert (transport["vibration_model"], transport["hybrid_iterations"]) == ("transport", 0)
    assert pure_ar["vibration_model"] == "off" and pure_ar["gas"] == {"Ar": 1., "N2": 0}
    on, electrostatic = out["vibration_mode"]
    assert on["vibration_model"] == "transport"
    assert electrostatic["vibration_model"] == "off" and electrostatic["mode"] == "electrostatic"
    for states in out.values():
        for p in states:
            model(base, p)


def test_chemistry_profile_switch(runner, bases):
    base = bases["icp_sih4_ar"]
    start = base["parameters"]
    out = runner({
        "roundtrip": {"start": start, "steps": [
            {"op": "chemistry", "profile": "r1_physical"},
            {"op": "update", "v": {"neutral_transport": "maxwell_stefan", "silyl_sticking": .2, "silyl_loss": .3,
                                   "film_hydrogen_fraction": .1, "hydrogenated_density": 2200.,
                                   "h2_plus_model": "explicit", "energy_cells": 960}},
            {"op": "chemistry", "profile": "reference"}]},
        "common": {"start": start, "steps": [
            {"op": "chemistry", "profile": "r1_physical"},
            {"op": "update", "v": {"neutral_transport": "common"}},
            {"op": "chemistry", "profile": "reference"}]},
    })
    physical_only = out["physicalOnly"]
    physical, tuned, reference = out["results"]["roundtrip"]
    assert (physical["chemistry_profile"], physical["neutral_transport"], physical["collision_profile"],
            physical["binary_diffusion"]) == ("r1_physical", "chapman_enskog", "distinct", 2e-5)
    model(base, physical)
    assert tuned["neutral_transport"] == "maxwell_stefan"
    model(base, tuned)
    # Leaving r1_physical: reference silyl / abstraction values, r1_physical-only
    # settings reset and Maxwell–Stefan downgraded to Chapman–Enskog.
    assert reference["chemistry_profile"] == "reference"
    assert reference["neutral_transport"] == "chapman_enskog"
    assert (reference["abstraction_rate"], reference["silyl_sticking"], reference["silyl_loss"],
            reference["h2_plus_model"]) == ("arthur_miles", .09, .26, "qssa")
    for k, v in physical_only.items():
        assert reference[k] == v, k
    assert reference["collision_profile"] == "distinct"   # not reset by the switch
    model(base, reference)
    # Other neutral transport choices are kept.
    assert out["results"]["common"][2]["neutral_transport"] == "common"
    model(base, out["results"]["common"][2])
