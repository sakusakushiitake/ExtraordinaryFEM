"""Periodic two-electrode sheath and network calculations without a chamber mesh."""
from __future__ import annotations

from dataclasses import dataclass,astuple
import numpy as np
from . import _core
from .config import Model,changed

@dataclass(frozen=True)
class Electrode:
    area:float
    electron_temperature:float
    electron_density:float
    ion_current:float
    ion_mean_free_path:float

def period(wafer:Electrode,ground:Electrode,bulk_impedance,**parameters):
    """Find a steady RF period. Supply Z of the bulk only, in ohms.

    bulk_impedance can be a complex constant, a sequence from the fundamental
    to harmonic H, or a function of frequency in Hz. Use SI except electron
    temperature (eV). The series R, L and blocking capacitor are separate.
    The reference phase is the fundamental of the current.
    """
    if not callable(bulk_impedance) and np.ndim(bulk_impedance)==1:
        parameters.setdefault("rf_harmonics",len(bulk_impedance))
    parameters.setdefault("rf_harmonics",1)
    model=changed(Model.template(),parameters)
    p=model.parameters
    if p.mode not in ("ccp","icp","swp"):raise ValueError("RF model requires SWP, ICP or CCP")
    H=p.rf_harmonics
    if callable(bulk_impedance):
        z=np.array([bulk_impedance(p.bias_frequency*h) for h in range(1,H+1)],complex)
    else:z=np.broadcast_to(np.asarray(bulk_impedance,complex),(H,))
    if z.shape!=(H,) or not np.isfinite(z).all() or np.any(z.real<0):
        raise ValueError("Supply a finite passive impedance for each harmonic")
    out=_core.rf_circuit(model.native(),astuple(wafer),astuple(ground),z)
    return {k:out[k] for k in ("series","stats","warnings")}
