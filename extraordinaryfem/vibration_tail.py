"""Constrained local high-level kinetics for diagnosing V4 tail sensitivity.

Levels 1..7 and both transported energies are held fixed. Solve the shape
of v=8..45, with a ground-state reservoir. This is not a second source
in the chamber balance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import Field

from . import _core
from .config import Strict
from .chemistry import BUILTIN, KB, EV
from .vibration import electron_jumps, heavy_table, v4_tables, _vv_rate

K = KB/EV
E = v4_tables()["rx_vib_E46"]
V = np.arange(46)
BANDS = np.column_stack((E*(V<8), E*(V>=8)))


class TailStudy(Strict):
    node: int | None = Field(default=None, ge=0)
    radius_m: float = Field(default=.05, gt=0., le=10.)


@dataclass(frozen=True)
class Bath:
    Tg: float
    Te: float
    ne: float
    ar: float
    n2: float
    atoms: float
    radius: float = .05
    gamma: float = .01
    vt_molecules: float = 1.
    vt_atoms: float = 1.
    cascade: bool = False
    law: str = "ssh_suppressed"
    chemistry: str = BUILTIN

    def __post_init__(self):
        values = (self.Tg,self.Te,self.ne,self.ar,self.n2,self.atoms,self.radius,
                  self.gamma,self.vt_molecules,self.vt_atoms)
        if (not np.isfinite(values).all() or min(values)<0. or min(self.Tg,self.Te,self.n2,self.radius)<=0.
                or self.gamma>1.):
            raise ValueError("Invalid vibrational bath")

    def original(self, lo, hi):
        data = heavy_table(self.chemistry,v4=True,vv_rate_model=self.law)
        return np.asarray(_core.v4_population(data, float(lo), float(hi), self.Tg, self.Te,
                                              self.atoms/self.n2))

    def _rates(self):
        t = np.cbrt(self.Tg)
        i = np.arange(1,47)
        mol = self.vt_molecules*(self.ar+self.n2)*3.e-10*i*np.exp(-400/t+886/t**2+1.94*(i-1)/t)
        atom = np.zeros_like(mol)
        for start, a, b, c, d, e, f in ((7,2.212e4,1.426,-3.210e4,.8147,2.521e5,1.044),
                                        (9,9.240e4,1.635,-1.823e4,.6984,9.893e3,.4376)):
            j = i[i>=start]
            atom[start-1:] += (self.vt_atoms*self.atoms*1.e-16*a/self.Tg**b
                               *np.exp(c/(self.Tg**d*j)+e/(self.Tg**f*j*j)))
        gap = 9.75-E[-1]
        vt = (mol[-1]+atom[-1])*np.exp(-gap/(K*self.Tg))
        vv = self.n2*_vv_rate(self.Tg,V[1:],46,self.law)/(1+(V[1:]==45))
        vv *= np.exp(np.minimum(np.diff(E)-gap, 0.)/(K*self.Tg))
        return mol, atom, vt, vv

    def linear(self):
        rates = np.zeros((46,46))
        for jump, i, _, up, down in electron_jumps(self.chemistry, np.array([self.Te])):
            rates[i,i+jump] = self.ne*up[0]
            rates[i+jump,i] = self.ne*down[0]
        mol, atom, vt, vv = self._rates()
        for jump in range(1,6):
            i = V[jump:]
            down = atom[i-1]+(mol[i-1] if jump==1 else 0.)
            rates[i,i-jump] += down
            rates[i-jump,i] += down*np.exp((E[i-jump]-E[i])/(K*self.Tg))
        # An effective cylinder, not a second chamber wall condition.
        rates[V[1:], V[:-1] if self.cascade else 0] += (
            self.gamma*np.sqrt(8*KB*self.Tg/(np.pi*4.652e-26))/(2*self.radius))
        rates[-1,0] += vt
        return rates,vv

    def escape(self,p):
        _,_,vt,vv = self._rates()
        return float(self.n2*p[-1]*(vt+vv@p[1:]))

    def exchanges(self):
        i,j = np.triu_indices(45,1)
        d = np.diff(E)[i]-np.diff(E)[j]
        forward = self.n2*_vv_rate(self.Tg,i+1,j+1,self.law)/(1+(j==i+1))
        return i,j,forward,forward*np.exp(-d/(K*self.Tg))


def conditional_tail(bath, lo, hi, *, iterations=200, tolerance=1.e-8):
    p0 = bath.original(lo, hi)
    if hi == 0.:
        return p0,0
    p = p0.copy()
    base,vv = bath.linear()
    i,j,k,r = bath.exchanges()
    v = V[1:]
    for iteration in range(1,iterations+1):
        transition = base.copy()
        # Freeze one partner. Include both changes of level in each V-V
        # event, retaining the identical-pair symmetry factor in k and r.
        for src,dest,partner,coeff in ((i+1,i,j,k),(j,j+1,i+1,k),
                                       (i,i+1,j+1,r),(j+1,j,i,r)):
            np.add.at(transition, (src,dest), coeff*p[partner])
        transition[45,0] += vv@p[1:]
        transition[v,v-1] += vv*p[45]
        transition[V,V] = -transition.sum(axis=1)
        upper = np.linalg.solve(-transition[8:,8:].T, p[:8]@transition[:8,8:])
        if np.any(upper<0.) or not np.isfinite(upper).all() or upper@E[8:]<=0.:
            raise ArithmeticError("Unrealizable high levels")
        upper *= hi/(upper@E[8:])
        ground = 1.-p0[1:8].sum()-upper.sum()
        if ground<0.:
            raise ArithmeticError("Moments incompatible with fixed lower populations")
        error = np.max(abs(upper-p[8:])/np.maximum(upper,1.e-80))
        p[8:] = .5*(p[8:]+upper)
        p[0] = .5*(p[0]+ground)
        if error<=tolerance:
            if (np.max(abs(p@BANDS-[lo,hi]))>1e-10 or
                    abs(p.sum()-1.)>1e-12 or min(p)<0.):
                raise ArithmeticError("Moment or normalization error")
            return p,iteration
    raise ArithmeticError("Conditional iteration limit")


def diagnose(result,node=None,*,radius_m=.05):
    data = result.nodes
    p = result.model.parameters
    if (not result.assessment["numerical_converged"] or not result.assessment["conservation_passed"]
            or not {"ev_lo","ev_hi","vibration_diss_rate"} <= data.keys()):
        raise ValueError("Expected a converged, balanced V4 result")
    gas = np.asarray(result.mesh.kernel.gas_nodes)
    if node is None:
        node = int(gas[np.argmax(data["vibration_diss_rate"][gas])])
    if not isinstance(node,int) or node not in gas:
        raise ValueError("Select a gas node")
    bath = Bath(*(float(data[k][node]) for k in ("Tg","Te","ne","Ar","N2","N")),
                radius=radius_m,gamma=p.vibration_wall,vt_molecules=p.vt_molecules,vt_atoms=p.vt_atoms,
                law=p.vv_rate_model,chemistry=result.model.chemistry)
    lo,hi = (float(data[k][node]) for k in ("ev_lo","ev_hi"))
    original = bath.original(lo,hi)
    tail,iterations = conditional_tail(bath,lo,hi)
    return dict(node=node,rz_m=result.mesh.points[node].tolist(), radius_m=radius_m,
                lo_ev=lo, hi_ev=hi, iterations=iterations, level_energy_ev=E.tolist(),
                v4=original.tolist(), conditional=tail.tolist(),
                v4_diss_m3_s=bath.escape(original), conditional_diss_m3_s=bath.escape(tail),
                local_only=True, maxwellian_weights=True, experimentally_validated=False,
                recommendation_eligible=False)
