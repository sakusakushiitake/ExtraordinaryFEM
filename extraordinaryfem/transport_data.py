"""Low-pressure neutral transport and reference-state energy bookkeeping.

Molecular weights in g/mol, diameters in Å, LJ epsilon/k in K. Enthalpies
and heats of reaction below use J/mol, not the C1 internal-energy field.
"""
from dataclasses import dataclass
import math

import numpy as np
from . import _core
from .chem_model import AMU

R=8.31446261815324
F=96485.33212331002
T0=298.15
NIST="https://webbook.nist.gov/cgi/cbook.cgi?Mask=1&ID=C"
LJ="https://pure.tue.nl/ws/portalfiles/portal/46905427/559181-1.pdf#page=50"
LJ2="https://lab.semi.ac.cn/download/0.6392847636959262.pdf#page=5"
NASA="https://github.com/Cantera/cantera/blob/main/data/nasa_gas.yaml"
WMS="https://idaes-pse.readthedocs.io/en/2.6.0/explanations/components/property_package/general/transport_properties/thermal_conductivity_wms.html"


@dataclass(frozen=True)
class ThermoRecord:
    name:str
    phase:str
    source:str
    model:str
    coefficients:tuple
    temperature:tuple
    formation:float | None
    basis:str="enthalpy_J_mol"
    reference:str="elements_298.15K_1bar"

    def __post_init__(self):
        if self.phase not in ("gas","surface","solid") or not self.source.strip() or not self.reference:
            raise ValueError("Missing phase or reference")
        if self.basis not in ("enthalpy_J_mol","internal_eV_particle"):
            raise ValueError("Unknown thermochemical basis")
        if self.formation is not None and not math.isfinite(self.formation):raise ValueError("Invalid formation")
        if len(self.temperature)!=2 or not 0<self.temperature[0]<self.temperature[1]:
            raise ValueError("Temperature range required")
        if not all(map(math.isfinite,self.coefficients)):raise ValueError("Invalid polynomial")
        if self.model not in ("shomate","nasa7","poly"):raise ValueError("Invalid Cp convention")
        if (self.model=="nasa7" and len(self.coefficients)!=7 or self.model=="shomate" and len(self.coefficients)!=5
                or self.model=="poly" and not 1<=len(self.coefficients)<=5):raise ValueError("Wrong Cp coefficients")

    def normalized(self):
        """Convert one polynomial segment to the native six-term basis."""
        if self.model=="shomate":return (*self.coefficients,0.)
        a=list(self.coefficients[:5])+[0.]*5
        scale=R if self.model=="nasa7" else 1.
        return tuple(a[i]*scale*1000**i for i in range(4))+(0.,a[4]*scale*1.e12)

    def cp(self,T):
        if not self.temperature[0]<=T<=self.temperature[1]:raise ValueError("Cp extrapolation")
        a,b,c,d,e,f=self.normalized()
        t=T/1000.
        return a+b*t+c*t**2+d*t**3+e/t**2+f*t**4

    def sensible(self,T,origin=T0):
        self.cp(T);self.cp(origin)
        a,b,c,d,e,f=self.normalized()
        def H(t):return 1000*(a*t+b*t*t/2+c*t**3/3+d*t**4/4-e/t+f*t**5/5)
        return H(T/1000.)-H(origin/1000.)

    def h(self,T):
        if self.formation is None:raise ValueError("Missing formation energy: "+self.name)
        h0=self.formation
        if self.basis=="internal_eV_particle":
            # Only valid in a common species energy gauge. Do not convert
            # elemental-reference delta_f U without elemental corrections.
            h0=h0*F+(R*T0 if self.phase=="gas" else 0.)
        return h0+self.sensible(T)


@dataclass(frozen=True)
class PiecewiseHeat:
    segments:tuple

    def __post_init__(self):
        if not self.segments:raise ValueError("No heat segments")
        for a,b in zip(self.segments,self.segments[1:]):
            if a.name!=b.name or a.temperature[1]!=b.temperature[0]:raise ValueError("Discontinuous range")

    def cp(self,T):
        for a in self.segments:
            if a.temperature[0]<=T<=a.temperature[1]:return a.cp(T)
        raise ValueError("Cp extrapolation")

    def h(self,T):
        self.cp(T);self.cp(T0)
        lo,hi=sorted((T,T0))
        h0=next(a.h(T0) for a in self.segments if a.temperature[0]<=T0<=a.temperature[1])
        return h0+(1 if T>=T0 else -1)*math.fsum(
            a.sensible(min(hi,y),max(lo,x)) for a in self.segments
            for x,y in [a.temperature] if min(hi,y)>max(lo,x))


@dataclass(frozen=True)
class TransportSpecies:
    M:float
    sigma:float
    epsilon:float
    heat:ThermoRecord
    source:str

    def row(self):
        if not self.source or not all(math.isfinite(x) and x>0 for x in (self.M,self.sigma,self.epsilon)):
            raise ValueError("Missing LJ data")
        return (self.M,self.sigma,self.epsilon,*self.heat.temperature,*self.heat.normalized())


@dataclass(frozen=True)
class BinaryTransport:
    a:TransportSpecies
    b:TransportSpecies

    def diffusion(self,T,P):
        # Scalar independent implementation of CE/Neufeld, pressure in Pa.
        a,b=self.a,self.b
        t=T/math.sqrt(a.epsilon*b.epsilon)
        omega=1.06036/t**.15610+.193/math.exp(.47635*t)+1.03587/math.exp(1.52996*t)+1.76474/math.exp(3.89411*t)
        return .001858*T**1.5*math.sqrt(1/a.M+1/b.M)/((P/101325)*((a.sigma+b.sigma)/2)**2*omega)*1.e-4


class MixtureTransport:
    def __init__(self,records):
        self.records=tuple(records)
        self.table=np.array([s.row() for s in self.records]).ravel()

    def properties(self,T,P,x):
        return _core.mixture_properties(self.table,T,P,x)

    def maxwell_stefan(self,T,P,x,gradient):
        """Dense isothermal/isobaric reference with zero mass-average velocity."""
        x=np.asarray(x,float);grad=np.asarray(gradient,float)
        if min(x)<=0 or abs(sum(x)-1)>1.e-12 or abs(sum(grad))>1.e-12:raise ValueError("Interior composition required")
        M=np.array([r.M for r in self.records])
        matrix=np.zeros((len(x),len(x)))
        for i,a in enumerate(self.records):
            for j,b in enumerate(self.records):
                if i!=j:matrix[i,j]=-x[i]*x[j]/BinaryTransport(a,b).diffusion(T,P)
        matrix-=np.diag(matrix.sum(axis=1))
        matrix[-1]=x*M
        rhs=-grad.copy();rhs[-1]=0.
        velocity=np.linalg.solve(matrix,rhs)
        return x*M*velocity*P/(1000*R*T)


def nist_records():
    # NIST WebBook/JANAF gas heat capacities, low-T intervals only.
    def rec(k,id,upper,h,*coef):
        return ThermoRecord(k,"gas",NIST+id,"shomate",coef,(298.,upper),h)
    return {a.name:a for a in (
        rec("Ar","7440371",6000.,0.,20.786,2.825911e-7,-1.464191e-7,1.092131e-8,-3.661371e-8),
        rec("H","12385136",6000.,217999.4,20.78603,4.850638e-10,-1.582916e-10,1.525102e-11,3.196347e-11),
        rec("H2","1333740",1000.,0.,33.066178,-11.363417,11.432816,-2.772874,-.158558),
        rec("SiH4","7803625",1300.,34309.05,6.060189,139.9632,-77.88474,16.24095,.135509),
        rec("SiH","13774942",1400.,376662.5,23.55128,13.41432,-2.700940,-.515586,.249938))}


def r1_properties(net):
    # Explicit R1 research profile. No automatic lookup or missing-data substitution.
    params={"Ar":(3.542,93.3,LJ),"H2":(2.827,59.7,LJ),"H":(2.27,37.,LJ2),
            "SiH":(3.662,95.8,LJ),"SiH2":(3.803,133.1,LJ),"SiH3":(3.943,170.3,LJ),
            "SiH4":(4.084,207.6,LJ),"Si2H6":(4.828,301.3,LJ2),
            "Ar_meta":(3.542,93.3,"Explicit Ar ground-state LJ proxy: "+LJ)}
    heat=nist_records()
    # TPIS79 NASA7 (temperature in K). These two records only supply Cp.
    for name,c in (("SiH2",(5.3107853,-.014469945,5.1427146e-5,-5.4733474e-8,1.9288286e-11,28213.394,-2.82241862)),
                   ("SiH3",(3.0506807,.0033103283,1.1093997e-5,-1.448349e-8,5.1880354e-12,24051.424,7.29482068))):
        heat[name]=ThermoRecord(name,"gas",NASA,"nasa7",c,(T0,1000.),None)
    # Not evaluated heats of formation. Deliberately incomplete and reported.
    for name,cp in (("Ar_meta",2.5*R),("Si2H6",4.*R)):
        heat[name]=ThermoRecord(name,"gas","rigid ideal-gas Cp approximation","poly",(cp,),(T0,1000.),None)
    table=[]
    for k,name in enumerate(net.gas):
        if net.z[k]:continue
        sigma,eps,source=params[name]
        table.append(TransportSpecies(net.masses[k]/AMU,sigma,eps,heat[name],source))
    return MixtureTransport(table)


@dataclass(frozen=True)
class EnergyPartition:
    # J/mol reaction; signed, electron and electrode work are inputs.
    electron:float
    electrode:float
    gas:float
    wall:float
    radiation:float
    source:str


class ThermochemistryAudit:
    def __init__(self,records,partitions):
        self.records=records
        self.partitions=partitions

    def evaluate(self,network,T,rates_mol_s):
        """Compare formation-inclusive and sensible ledgers at the same T.
        Include the electrode explicitly. Unknown records have no numeric heat.
        """
        if set(rates_mol_s)!=set(network.reactions) or any(not math.isfinite(v) or v<0 for v in rates_mol_s.values()):
            raise ValueError("An explicit nonnegative extent is required for every reaction")
        h=self.records
        active=[j for j,k in enumerate(network.reactions) if rates_mol_s.get(k,0.)!=0.]
        names={k for j in active for i,k in enumerate(network.names) if network.plus[j][i]!=network.minus[j][i]}
        missing=sorted(k for k in names if k not in h or h[k].formation is None)
        def expected(k):
            return "gas" if k in network.gas else "surface" if k in network.surface else "solid"
        checks=dict(states=not missing and all(h[k].phase==expected(k) and h[k].name==k for k in names),
                    reference=len({h[k].reference for k in names if k in h})==1,
                    cycles=True,electron_once=True,wall_electrode=True,temperature=True,
                    assigned=True,ledger=True)
        rows={}
        for j in active:
            name=network.reactions[j];event=self.partitions.get(name)
            if event is None or not event.source or not all(math.isfinite(v) for v in
                    (event.electron,event.electrode,event.gas,event.wall,event.radiation)):
                checks["assigned"]=False
                continue
            if missing:continue
            S=np.array(network.plus[j])-network.minus[j]
            try:
                H=math.fsum(d*h[k].h(T) for d,k in zip(S,network.names) if d)
                ref=math.fsum(d*h[k].h(T0) for d,k in zip(S,network.names) if d)
                sensible=math.fsum(d*h[k].sensible(T) for d,k in zip(S,network.names) if d)
            except ValueError:
                checks["temperature"]=False
                continue
            dnu=sum(S[:len(network.gas)])
            U=H-dnu*R*T
            released=event.electron+event.electrode-event.wall-event.radiation
            imbalance=released-ref-event.gas
            power=rates_mol_s[name]
            rows[name]=dict(delta_h=float(H),delta_u=float(U),formation=ref,unassigned_W=power*imbalance,
                            total_W=power*(released-H),sensible_W=power*(event.gas-sensible))
            scale=max(abs(H),abs(event.gas),1.)
            checks["cycles"] &= abs(H-ref-sensible)<1.e-10*scale
            checks["electron_once"] &= not event.electron or abs(imbalance)<1.e-10*scale
            checks["wall_electrode"] &= (not network.electrode[j] or event.electrode!=0.) and abs(imbalance)<1.e-10*scale
            checks["ledger"] &= abs(rows[name]["total_W"]-rows[name]["sensible_W"])<1.e-10*max(1.,abs(power)*scale)
        if missing or len(rows)!=len(active):
            for k in ("cycles","electron_once","wall_electrode","assigned","ledger"):checks[k]=False
        return dict(thermochemistry_complete=bool(active and all(checks.values())),checks={k:bool(v) for k,v in checks.items()},
                    missing=missing,events=rows,unassigned_energy_W=None if len(rows)!=len(active) else
                    math.fsum(abs(row["unassigned_W"]) for row in rows.values()))
