"""Shared harmonic study settings, Fourier transforms and iteration diagnostics."""
from typing import Literal

import numpy as np
from pydantic import Field

from .primitives import Strict


class AxisStudy(Strict):
    solver: Literal["electrostatic","maxwell"] = "electrostatic"
    field_scale: float = Field(default=1., gt=0., le=5.)
    harmonics: int = Field(default=3, ge=1, le=7)
    tolerance: float = Field(default=1.e-7, ge=1.e-10, le=.001)
    max_iterations: int = Field(default=80, ge=3, le=400)
    max_nodes: int = Field(default=20000, ge=100, le=120000)


def _samples(z, count):
    """Fourier coefficients in peak-amplitude convention."""
    padded = z.copy()
    padded[1:] *= .5
    return np.fft.irfft(padded, n=count, axis=0, norm="forward")


def _coefficients(y):
    z = np.fft.rfft(y, axis=0, norm="forward")
    z[1:] *= 2.
    return z


def heating_diagnostics(result):
    """Contrast applied heat with the TM carrier on the *same* plasma.

    The resolution mask uses the carrier wavelength only. It does not
    certify the shorter longitudinal wavelengths at higher harmonics.
    """
    from .refinement import integrals
    cells=result.cells
    vol=integrals(result.mesh)[1]
    base=vol*cells["q_tm_carrier"]
    power=vol*cells["q_mw"]
    coarse=cells["longitudinal_step"]>np.pi/5
    total=power.sum()
    if total<=0 or not np.isclose(total,base.sum(),atol=0.,rtol=1.e-8):
        raise ArithmeticError("Nonlinear and TM heating integrals must agree")
    return dict(nonlinear_coarse_fraction=float(power[coarse].sum()/total),
                nonlinear_heat_shift=float(.5*abs(power-base).sum()/total))


def collect_history(data,r,outer):
    """Final energy-only corrections consume budget but have no full residual row."""
    n=len(r.series.get("history_residual",()))
    data.setdefault("final_energy_corrections",[]).append(int(r.stats.get("final_energy_corrections",0)))
    for k,v in r.series.items():
        if k.startswith("history_") and len(v)==n:
            data.setdefault(k,[]).append(v)
    data.setdefault("history_nonlinear_pass",[]).append(np.full(n,float(outer)))


def join_history(data,r,total):
    r.stats["final_energy_corrections"]=sum(data.pop("final_energy_corrections"))
    rows=sum(map(len,data["history_nonlinear_pass"]))
    r.stats["outer_iterations"]=rows
    if rows+r.stats["final_energy_corrections"]>total:
        raise ArithmeticError("Inconsistent nonlinear iteration budget")
    for k,parts in data.items():
        if sum(map(len,parts))==rows:
            r.series[k]=np.concatenate(parts)
        else:
            r.series.pop(k,None)
