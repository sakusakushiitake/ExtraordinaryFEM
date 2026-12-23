"""Signed control-volume power budgets for the coupled RF and microwave models.

Rows have distinct control volumes and must not be added to one another.
The outer row terminates at the modeled sinks (inelastic state changes,
matched sheaths, thermal boundaries). It does not predict their subsequent
conversion to radiation, internal energy or heat at a solid surface.
"""
from __future__ import annotations

import math


def ledger(s):
    """Use measured fluxes, including signed work on both sides of the sheaths."""
    if "cost_error" not in s:return {}
    def q(k):return float(s.get(k,0.))
    def row(enter,leave):
        # Released stored energy is an input during afterglow. Avoid
        # normalizing a finite release on a zero external drive.
        for key in list(leave):
            if key.endswith("_storage_W") and leave[key]<0.:
                enter[key]=-leave.pop(key)
        available=math.fsum(enter.values())
        used=math.fsum(leave.values())
        error=available-used
        return dict(input_W=enter,output_W=leave,incoming_W=available,outgoing_W=used,
                    residual_W=error,relative_error=error/max(abs(available),abs(used),1.e-9))
    def group(*keys):return {k:q(k) for k in keys if k in s}

    costs={k:v for k,v in s.items() if k.startswith("cost_") and k.endswith("_W")}
    em=group("incident")
    outside=group("reflected","transmitted","conductor_loss","dielectric_loss")
    if "generator_net_power" in s:
        outside=group("reflected","transmitted","dielectric_loss","volume_conductor_loss",
                      "wall_loss","coil_loss","matching_loss")
    delivered=group("bias_power")
    network=group("bias_bulk","bias_external_loss","bias_stochastic")
    barrier=group("sheath_wafer_work_W","sheath_ground_work_W")
    direct=group("absorbed","bias_to_electrons","electron_pressure_work")
    losses=costs|group("electron_wall_loss","electron_storage_W")
    vibr=group("vibration_vt_W","vibration_chemical_W","vibration_wall_W","vibration_exhaust_W","vibration_diss_W","vibration_storage_W")
    thermal=group("gas_walls_W","gas_exhaust_W","gas_storage_W")
    rows={}
    if em:rows["microwave_or_coil"]=row(em,outside|group("absorbed"))
    rows["bias"]=row(delivered,network|barrier)
    rows["electrons"]=row(direct,losses.copy())
    if vibr:
        rows["vibration"]=row(group("vibration_input_W","vibration_inlet_W"),
                              vibr|group("superelastic_W"))
    if thermal:
        inlet=group("cost_elastic_W","reaction_heat_W","ion_pressure_work","electronic_to_gas_W")
        if vibr:inlet.update(group("vibration_vt_W"))
        if "gas_rotation_W" in s:inlet.update(group("gas_rotation_W"))
        elif vibr:inlet.update(group("cost_N2_rotation_W"))
        rows["gas"]=row(inlet,thermal|group("ion_kinetic_out_W"))

    # Cancel internal transfers. Treat defined chemical heat as a
    # withdrawal from the aggregate internal-state energy, without
    # claiming to track every electronic level or the solid products.
    destinations=outside|group("bias_external_loss","electric_storage_W")|losses
    destinations.update(barrier)
    destinations.update(group("sheath_current_work_W"))
    destinations["secondary_recovery_W"]=-q("bias_secondary")
    feeds=em|delivered
    if vibr:
        feeds.update(group("vibration_inlet_W"))
        destinations.pop("cost_N2_vibration_W",None)
        destinations.pop("cost_N2_superelastic_W",None)
        destinations.update(vibr)
    if thermal:
        destinations.update(thermal|group("ion_kinetic_out_W"))
        destinations.pop("cost_elastic_W",None)
        destinations["chemical_to_gas_W"]=-q("reaction_heat_W")
        if "electronic_to_gas_W" in s:destinations["electronic_heat_transfer_W"]=-s["electronic_to_gas_W"]
        if vibr:
            destinations.pop("vibration_vt_W",None)
        if "gas_rotation_W" in s:
            # Cancel only the actual heat source. Any discrepancy with the
            # electron cost must survive in the combined control volume.
            destinations["rotation_mismatch_W"]=destinations.pop("cost_N2_rotation_W",0.)-q("gas_rotation_W")
        elif vibr:
            destinations.pop("cost_N2_rotation_W",None)
    else:
        destinations.update(group("ion_pressure_work"))
    rows["modeled_total"]=row(feeds,destinations)
    return rows


def audit(result):
    """Augment a fresh result with signed errors and an auditable power ledger."""
    s=result.stats
    if result.model.parameters.mode not in ("swp","icp","ccp") or "cost_error" not in s:return
    rows=ledger(s)
    s["combined_energy_error"]=rows["modeled_total"]["relative_error"]
    s["combined_energy_residual_W"]=rows["modeled_total"]["residual_W"]
    # Normalize any near-zero-input residuals on a 1 W floor for alerts
    # (e.g. two floating sheaths with zero drive).
    s["worst_power_error"]=max(abs(t["residual_W"])/max(1.,abs(t["incoming_W"]),
                                      abs(t["outgoing_W"])) for t in rows.values())
    if s["worst_power_error"]>.01:result.warnings.append("power_ledger")
