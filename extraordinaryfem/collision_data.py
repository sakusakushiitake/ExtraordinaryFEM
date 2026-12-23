"""BOLSIG+ block reader. Block indices refer to the unfiltered target in DIGEST.
TOTAL and non-transport sections are not collision channels. An unregistered
file must supply its own physical assignments, never guessed from free text.
"""
from dataclasses import dataclass
from pathlib import Path
import gzip
import hashlib
import math
import re

import numpy as np

from .chemistry import DIGEST, HEADER, KB, EV

# Half-open target-local ranges, pinned to the uncompressed file hash.
MAP = {
    "Ar": [(0,1,"elastic"),(1,8,"electronic"),(8,10,"metastable"),(10,31,"electronic"),(31,32,"ionization")],
    "N": [(0,1,"elastic"),(1,11,"electronic"),(11,12,"ionization")],
    "N2": [(0,1,"effective"),(1,2,"ionization"),(2,17,"vibration"),(17,18,"dissociation"),
           (18,19,"electronic"),(19,20,"C"),(20,23,"electronic"),(23,24,"B"),(24,27,"electronic"),
           (27,28,"A"),(28,37,"electronic"),(37,109,"molecular_rotation")],
    "O": [(0,1,"elastic"),(1,4,"atomic_fine_structure"),(4,17,"electronic"),(17,18,"ionization")],
    "O2": [(0,1,"effective"),(1,2,"ionization"),(2,43,"vibration"),(43,44,"vibrational_dissociation"),(44,51,"electronic"),
           (51,52,"complementary_electronic"),(52,53,"dissociative_attachment"),(53,67,"molecular_rotation")],
    "NO": [(0,1,"effective"),(1,2,"ionization"),(2,12,"vibration"),(12,13,"vibration"),
           (13,56,"vibration"),(56,74,"electronic"),(74,75,"complementary_electronic"),
           (75,76,"dissociative_attachment"),(76,102,"molecular_rotation")],
}
ATTACHMENT = {("O2",52):("O_minus","O"), ("NO",75):("N","O_minus")}

# Schmalzried (2023), Table 11.6 and Eq. 11.65. Unfiltered N2 indices
# in DIGEST -> (event yield, incident-energy gate in eV or native).
N2_PREDISSOCIATION_MODES = ("legacy", "core4", "iaa_full")


def n2_predissociation_table(mode):
    if mode not in N2_PREDISSOCIATION_MODES:
        raise ValueError(f"Unknown N2 predissociation mode: {mode}")
    table = {17: (1., None)}  # residual N2*(N + N)
    if mode != "legacy":
        table.update({
            18: (.96, None),  # b 1Pi_u
            22: (.88, None),  # b' 1Sigma_u+
            24: (1., None),   # c3 1Pi_u
            26: (1., None),   # o3 1Pi_u
        })
    if mode == "iaa_full":
        table.update({
            20: (.12, 9.7537),    # a 1Pi_g
            19: (.0039, 12.14),   # C 3Pi_u
            21: (.15, None),      # c'4 1Sigma_u+
            33: (1., None),       # G 3Pi_u
            34: (1., None),       # F 3Pi_u
        })
    return table


# Phase 2A/2B rate-only product moments (design 2026-12-22 §6, §8). Unfiltered
# target-local indices in DIGEST -> (moment name, threshold in eV). Parent
# collisions already carry their energy cost in <gas>_loss; these moments
# have no _loss suffix and never enter the EEDF operator.
EXCITED_STATE_MOMENTS = {
    "two_state": {("Ar",1):("Ar_res4",11.62),     # Ar(4s)[3/2]1, 1s4, 3P1
                  ("Ar",2):("Ar_res2",11.83)},    # Ar(4s')[1/2]1, 1s2, 1P1
    "state_resolved": {("N",1):("N_2D",2.38),     # N(2p3 2D)
                       ("N",2):("N_2P",3.58),     # N(2p3 2P)
                       ("N2",30):("N2_ap",8.398)},  # N2(a' 1Sigma_u-)
}


def excited_state_moments(*modes):
    out = {}
    for mode in modes:
        if mode in ("off", None):continue
        if mode not in EXCITED_STATE_MOMENTS:raise ValueError(f"Unknown excited-state model: {mode}")
        out.update(EXCITED_STATE_MOMENTS[mode])
    return out


@dataclass(frozen=True)
class Block:
    target: str
    index: int
    kind: str
    process: str
    label: str
    threshold: float
    energy: np.ndarray
    sigma: np.ndarray
    multiplicity: int
    products: tuple[str,...]
    # (target, manifold, level), energy in eV, statistical weight
    levels: tuple = ()
    integrate_attachment: bool = False

    def attachment(self, coefficient):
        from .chem_model import Reaction
        if self.multiplicity or not self.products:
            raise ValueError("No registered electron attachment products")
        return Reaction(id=f"{self.target}_{self.index}", reactants={"e":1,self.target:1},
                        products={s:self.products.count(s) for s in sorted(set(self.products))},
                        prefactor=coefficient, source=f"{DIGEST}/{self.target}/{self.index}")

    def require_boltzmann(self, *, signed=False):
        if signed and self.process!="unclassified":return
        if self.multiplicity == 0 or self.target not in ("Ar","N","N2"):
            raise ValueError("Unsupported Boltzmann target or electron attachment (C3)")


def parse(text, targets, assignments=None):
    """Read transport blocks. Assignments map (target,index) to a physical class."""
    chunks = re.split(r"(?m)^\s*-{5,}[ \t]*\r?$",text)
    result = []
    counts = dict.fromkeys(targets,0)
    for header, body in zip(chunks[::2],chunks[1::2]):
        matches = list(HEADER.finditer(header))
        if not matches:continue
        if len(matches)!=1:raise ValueError("Incomplete collision block")
        match = matches[0]
        lines = header[match.end():].strip().splitlines()
        label = lines[0].strip()
        target = re.split(r"\s|->|<->",label)[0]
        if target not in counts:continue
        i = counts[target]
        counts[target] += 1
        kind = match[1]
        process = (assignments or {}).get((target,i),"unclassified")
        levels = ()
        if kind=="ROTATION":
            lo,hi = (tuple(map(float,line.split()[:2])) for line in lines[1:3])
            if process=="atomic_fine_structure":
                a,b = {1:(2,1),2:(2,0),3:(1,0)}[i]
            else:
                transition = re.fullmatch(r".*\(J=(\d+)-(\d+)\)",label)
                if not transition:raise ValueError(f"Missing level IDs: {label}")
                a,b = map(int,transition.groups())
            levels = (((target,process,a),*lo),((target,process,b),*hi))
            threshold = hi[0]-lo[0]
        elif kind in ("ELASTIC","EFFECTIVE"):
            threshold = 0.
        elif kind=="ATTACHMENT":
            # The O2 mass ratio in line 2 is not an eV threshold.
            eth = re.search(r"\bEth=([+\d.eE-]+)\s*eV",header)
            threshold = float(eth[1]) if eth else 0.
        else:
            threshold = float(lines[1].split()[0])
        raw = np.array([line.split() for line in body.replace("D","E").splitlines() if line.strip()],float)
        if (raw.ndim!=2 or len(raw)<2 or raw.shape[1]!=2 or not np.isfinite(raw).all()
                or raw.min()<0 or not np.all(np.diff(raw[:,0])>0) or not math.isfinite(threshold)):
            raise ValueError(f"Invalid cross sections for {target}/{i}")
        raw.setflags(write=False)
        products = ATTACHMENT.get((target,i),()) if process=="dissociative_attachment" else ()
        result.append(Block(target,i,kind,process,label,threshold,raw[:,0],raw[:,1],
                            {"IONIZATION":2,"ATTACHMENT":0}.get(kind,1),products,levels))
    if not result:raise ValueError("No requested transport blocks")
    return tuple(result)


def legacy_label(process):
    alias = {"metastable":"meta","molecular_rotation":"rotation","rotation":"rotation",
             "ionization":"ion","vibration":"vibration","dissociation":"diss","A":"A","B":"B","C":"C"}
    return alias.get(process,"exc")


def legacy_labels(channels, omitted):
    """Preserve the old ABI names and original indices across duplicate exclusions."""
    ids = dict.fromkeys(MAP,0)
    for index,c in enumerate(channels):
        i = ids[c.gas]
        ids[c.gas] += 1
        if index not in omitted:
            name = next(kind for a,b,kind in MAP[c.gas] if a<=i<b)
            yield legacy_label(name)


def builtin(targets=tuple(MAP)):
    raw = gzip.decompress(Path(__file__).with_name("data").joinpath("iaa-2023.txt.gz").read_bytes())
    if hashlib.sha256(raw).hexdigest()!=DIGEST:raise ValueError("Cross-section digest mismatch")
    table = {(s,i):kind for s in targets for a,b,kind in MAP[s] for i in range(a,b)}
    blocks = parse(raw.decode("utf-8-sig"),targets,table)
    if set(table)!={(b.target,b.index) for b in blocks}:raise ValueError("Block count mismatch")
    return blocks


def populations(blocks, temperature):
    if not math.isfinite(temperature) or temperature<=0:raise ValueError("Positive temperature required")
    levels = {}
    for b in blocks:
        for key,energy,g in b.levels:
            if not (math.isfinite(energy) and math.isfinite(g) and g>0):raise ValueError("Invalid level")
            if levels.setdefault(key,(energy,g))!=(energy,g):
                raise ValueError(f"Conflicting level {key}")
    out = {}
    for group in sorted({k[:2] for k in levels}):
        keys = sorted(k for k in levels if k[:2]==group)
        low = min(levels[k][0] for k in keys)
        w = {k:levels[k][1]*math.exp(-(levels[k][0]-low)*EV/(KB*temperature)) for k in keys}
        z = math.fsum(w.values())
        out.update({k:v/z for k,v in w.items()})
    return out


# The new homogeneous path deliberately does not extend the target list of
# the Ar/N2 fluid, PIC or flight solvers. Molar masses below are in u.
MASS_U = {"Ar":39.948,"N2":28.0134,"N":14.0067,"O2":31.9988,"O":15.9994,"NO":30.0061}


def _bands(mask,du,boundaries=None):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    if boundaries is not None:return boundaries[edges].reshape(-1,2).tolist()
    return [[float(i*du),float(j*du)] for i,j in edges.reshape(-1,2)]


def attachment_average(u,du,threshold,cross_section):
    """Average E sigma over the part of each energy bin above threshold.

    The native removal frequency uses E_i sigma_i, so divide the integral
    by E_i times the full bin width, including the inactive part.
    """
    right=u+.5*du
    left=np.minimum(right,np.maximum(u-.5*du,threshold))
    mid=(left+right)*.5
    span=(right-left)*.5
    delta=span/np.sqrt(3.)
    a,b=mid-delta,mid+delta
    return span*(a*cross_section(a)+b*cross_section(b))/(du*u)


class CollisionSet:
    """Uniform temporal swarm, input field in RMS Td. Processes use eV and m².

    EFFECTIVE is interpreted as inclusive of all tabulated inelastic events.
    Negative inferred elastic data reject the solve by default. A separate
    sensitivity policy raises the momentum total to the inelastic sum.
    """
    def __init__(self,gas,temperature=300.,bins=4800,max_ev=120.,*,frequency=0.,density=1.e21,
                 reversible=False,effective_policy="reject",blocks=None,masses=None,include_zero=False,
                  vibration_temperature=None,thermal_rotation=(),energy_grid="uniform",rotation_cutoff=2.,
                  target_policies=None):
        from . import _core
        if (not 16<=bins<=12000 or not math.isfinite(temperature+max_ev+frequency+density)
                or min(temperature,max_ev,density)<=0 or frequency<0):
            raise ValueError("Invalid gas or energy grid")
        if rotation_cutoff!=2. and not 0<=rotation_cutoff<=max_ev:raise ValueError("Invalid rotational cutoff")
        if effective_policy not in ("reject","raise_total","audit") or any(
                v not in ("reject","raise_total") for v in (target_policies or {}).values()):
            raise ValueError("Unknown EFFECTIVE policy")
        if not all(math.isfinite(x) and x>=0 for x in gas.values()) or abs(math.fsum(gas.values())-1)>1.e-10:
            raise ValueError("Invalid gas fractions")
        self.targets = sorted(k for k,x in gas.items() if x>0 or include_zero)
        self.fractions = [gas[k] for k in self.targets]
        masses = masses if masses is not None else MASS_U
        self.mass = [masses[k]*1.6605390666e-27 for k in self.targets]
        self.density,self.temperature = density,temperature
        self.du = max_ev/bins
        if energy_grid not in ("uniform","refined"):
            raise ValueError("Unknown swarm energy grid")
        self.refined=energy_grid=="refined"
        if self.refined:
            from .kinetic_grid import swarm_edges
            if vibration_temperature is not None:
                raise ValueError("Use the molecular vibration solver for a refined vibrational ladder")
            self.edges=swarm_edges(bins,max_ev)
            self.widths=np.diff(self.edges)
            self.u=u=.5*(self.edges[1:]+self.edges[:-1])
        else:
            self.u=u=(np.arange(bins)+.5)*self.du
            self.widths=np.full(bins,self.du)
        self.omega_N = 2*math.pi*frequency/density
        data = builtin(self.targets) if blocks is None else blocks
        weights = populations(data,temperature)
        self.audit = {}
        self.events = []
        self.flags = []
        self.mt = np.zeros(bins)
        self.recoil = np.zeros(bins)
        self.mcc = []
        self.rotation_moments={}
        rotation=np.zeros(bins-1)
        pairs=[]
        self.kernel = None
        for target,(name,x) in enumerate(zip(self.targets,self.fractions)):
            rows = [b for b in data if b.target==name]
            if name in thermal_rotation:
                from .kinetic_grid import thermal_rotation_weights, rotation_moment, low_rotation_pairs
                rotational=[b for b in rows if b.kind=="ROTATION"]
                if not rotational or not reversible:
                    raise ValueError("Thermal rotation requires reversible level data")
                limit=0.
                if self.refined and name in ("H2","NH3"):
                    # Large changes in energy compared with kT invalidate
                    # pure drift-diffusion in the cold part of the EEDF.
                    # Use a shared face as the boundary to avoid a double
                    # count or an uncovered interval in the quadrature.
                    limit=self.edges[np.searchsorted(self.edges,rotation_cutoff)]
                    rows_low,work=low_rotation_pairs(rotational,weights,u,self.widths,limit,temperature)
                    pairs.extend((i,j,x*down,x*up) for i,j,down,up in rows_low)
                rot=thermal_rotation_weights(rotational,weights,u,max_ev,temperature,minimum=limit)
                rotation+=x*rot
                self.rotation_moments[name]=rotation_moment(u,rot,temperature)
                if limit:self.rotation_moments[name]+=work
            elastic = [b for b in rows if b.kind in ("EFFECTIVE","ELASTIC")]
            if len(elastic)!=1:raise ValueError(f"Expected one momentum channel for {name}")
            mt = np.interp(u,elastic[0].energy,elastic[0].sigma)
            included = elastic[0].kind=="EFFECTIVE"
            down,up = np.zeros(bins),np.zeros(bins)
            attachment = np.zeros(bins)
            small = []
            ladder = name=="N2" and vibration_temperature is not None
            original = np.zeros(bins) if ladder else None
            for b in rows:
                if b is elastic[0]:continue
                if b.process=="unclassified":raise ValueError("Unclassified collision")
                if b.integrate_attachment:
                    if b.multiplicity!=0:
                        raise ValueError("Only electron-removal events allow a partially active bin")
                    sig=attachment_average(u,self.widths,b.threshold,
                        lambda x:np.interp(x,b.energy,b.sigma,left=0.,right=0.))
                else:
                    sig = np.interp(u,b.energy,b.sigma,left=0.,right=0.)
                    sig[u<b.threshold]=0.
                if b.levels:sig*=weights[b.levels[0][0]]
                down+=sig
                if ladder and b.process=="vibration":
                    original+=sig
                    continue
                if b.multiplicity==0:attachment+=sig
                key=f"{name}/{b.index}"
                on_face=b.kind=="ROTATION" and name in thermal_rotation
                if 0<b.threshold<self.widths[0]:small.append(b.index)
                # The threshold has already been integrated for removal
                # events. A second centre test would drop a partial bin.
                threshold=0. if b.integrate_attachment else b.threshold
                if not on_face:self.events.append((key,threshold,b.multiplicity,sig,target))
                if reversible and b.levels:
                    if self.refined:
                        if not on_face:
                            raise ValueError("Use thermal rotational exchange on a refined swarm grid")
                        # The energy transfer is already integrated on faces.
                        # For the angular term evaluate the continuous inverse
                        # cross section on the actual energy centres.
                        shifted=u+b.threshold
                        up+=(weights[b.levels[0][0]]*np.exp(-b.threshold*EV/(KB*temperature))*
                             shifted/u*np.interp(shifted,b.energy,b.sigma,left=0.,right=0.))
                        continue
                    # Detailed balance for the specified initial-state population.
                    # Transpose the actual energy redistribution, including
                    # sub-bin jumps. A zero-bin jump contributes no energy.
                    dest = np.maximum(0.,np.arange(bins)-b.threshold/self.du)
                    lo = np.floor(dest).astype(int)
                    for d in sorted(set((np.arange(bins)-lo).tolist()+[int(b.threshold/self.du)])):
                        if d<=0 or d>=bins:continue
                        transfer = np.maximum(0.,1.-np.abs(dest[d:]-np.arange(bins-d)))
                        rev = np.zeros(bins)
                        rev[:-d] = transfer*sig[d:]*u[d:]/u[:-d]*math.exp(-d*self.du*EV/(KB*temperature))
                        if rev.any():
                            up+=rev
                            if not on_face:self.events.append((f"{key}/reverse/{d}",-d*self.du,1,rev,target))
            if ladder:
                from .vibration import pairs
                # Keep the original elastic reconstruction. Replace the
                # ground-state ladder by discrete detailed-balance pairs.
                up-=original
                for j,(_,_,label,h,sig) in enumerate(pairs("iaa-2023",u,self.du,vibration_temperature)):
                    up+=sig
                    self.events.append((f"N2/{label}/{j}",h,1,sig,target))
            raw = mt-down if included else mt
            negative = raw<0
            policy=(target_policies or {}).get(name,effective_policy)
            self.audit[name] = dict(kind=elastic[0].kind,source_sha256=DIGEST if blocks is None else None,
                attachment_inclusion_basis=("inclusive inelastic model; O2 header names elastic plus inelastic"
                    if name=="O2" else "inclusive inelastic model assumed" if included else "explicit ELASTIC"),
                negative_without_attachment_bins=int(np.count_nonzero(raw+attachment<0)),
                nonzero_below_threshold={str(b.index):int(np.count_nonzero((b.energy<b.threshold)&(b.sigma>0)))
                    for b in rows if b.kind=="ATTACHMENT"},
                attachment_included=included and bool(attachment.any()),policy=policy,
                blocks=len(rows),negative_bins=int(negative.sum()),
                negative_bands_ev=_bands(negative,self.du,self.edges if self.refined else None),
                minimum_elastic_m2=float(raw.min()),minimum_without_attachment_m2=float((raw+attachment).min()),
                maximum_deficit_fraction=float(np.max(np.divide(-raw,mt,out=np.zeros(bins),where=mt>0),initial=0.)),
                subgrid_blocks=small,reverse_max_m2=float(up.max()))
            if small:self.flags.append(f"{name}:subgrid")
            if negative.any():
                self.flags.append(f"{name}:inconsistent_effective")
                if policy=="reject":
                    lo,hi=self.audit[name]["negative_bands_ev"][0]
                    raise ValueError(f"{name}: negative elastic reconstruction in {lo:g}–{hi:g} eV; inspect audit")
                if policy=="raise_total":raw=raw.copy();raw[negative]=0.
            self.mt+=x*(raw+down+up)
            self.recoil+=x*raw*9.1093837139e-31/self.mass[target]
            self.mcc.append((target,0,0.,raw))
        if effective_policy=="audit":return
        self.mcc.extend((t,{0:8,1:1,2:6}[m],h,s) for _,h,m,s,t in self.events)
        self.channels = [k for k,*_ in self.events]
        self.thresholds = [h for _,h,*_ in self.events]
        self.multiplicity = [m for _,_,m,*_ in self.events]
        self.cross = np.array([s for _,_,_,s,_ in self.events])
        self.quadrature = _core.MomentChannels(self.cross,self.thresholds,self.multiplicity)
        mixed = [self.fractions[t]*s for _,_,_,s,t in self.events]
        self.discrete_rotation=bool(pairs)
        thermal=()
        if self.refined or self.rotation_moments:
            thermal=(self.edges if self.refined else [],rotation if self.rotation_moments else [],pairs)
        self.kernel = _core.Swarm(self.du,temperature,self.omega_N,self.mt,self.recoil,
                                   self.thresholds,self.multiplicity,mixed,*thermal)

    def table(self):
        if self.refined:
            raise ValueError("The trajectory sampler requires a uniform energy grid")
        if self.rotation_moments:
            raise ValueError("Energy-face rotational exchange has no trajectory sampler")
        from . import _core
        if self.kernel is None:raise ValueError("Audit only")
        return _core.GasTable(self.du,self.mass,self.fractions,*zip(*self.mcc))

    def direct(self,td,*,electron_density=0.,ion_z2_density=None,coulomb="off",
               retain=False,channels=True,coupled=False):
        if self.kernel is None:raise ValueError("Audit only")
        if coulomb not in ("off","ee","ee_ei"):raise ValueError("Unknown Coulomb model")
        if ion_z2_density is not None and coulomb!="ee_ei":raise ValueError("Ion density requires ee_ei")
        ne = 0. if coulomb=="off" else electron_density
        nz2 = (ne if ion_z2_density is None else ion_z2_density) if coulomb=="ee_ei" else 0.
        if coulomb!="off" and not ne>0:raise ValueError("Coulomb screening requires electron density")
        need_f=retain or bool(self.rotation_moments)
        rec = (self.kernel.moments(self.quadrature,td,self.density,ne,nz2,need_f,coupled) if channels
                else self.kernel.direct(td,self.density,ne,nz2,retain or self.discrete_rotation,coupled=coupled))
        out = dict(status=rec.status,field_td=float(td),branch_id=None,flags=self.flags.copy(),
                   electron_density=ne,ion_z2_density=nz2,**rec.stats)
        if channels and rec.rates:
            out["rates"]=dict(zip(self.channels,rec.rates))
            out["costs"]=dict(zip(self.channels,rec.costs))
        if self.rotation_moments and len(rec.F) and ("costs" in out or self.discrete_rotation):
            from .chemistry import GAMMA
            work={name:float(GAMMA*(weights@np.asarray(rec.F))) for name,weights in self.rotation_moments.items()}
            if "costs" in out:
                out["costs"].update({name+"/rotation":v for name,v in work.items()})
            if self.discrete_rotation:
                # Native physical_loss_N already includes the discrete pairs.
                # Only its rotational subtotal needs the full moment.
                out["rotation_N"]=sum(x*work.get(k,0.) for k,x in zip(self.targets,self.fractions))
        if retain:out["F"]=np.asarray(rec.F)
        return out

    def response_curve(self, fields, *, quantity="temperature", **state):
        """Trace the specified finite field interval, without a cold extension.
        Failed forward samples separate branches. No root may bridge a gap.
        """
        if quantity not in ("temperature","net_N"):raise ValueError("Unknown observable")
        return BranchMap(lambda td:self.direct(td,channels=False,**state),fields,quantity)

    def inverse(self, temperature, fields, *, branch_id=None, **state):
        curve=self.response_curve(fields,**state)
        report=curve.roots(temperature,branch_id)
        for i,r in enumerate(report["candidates"]):
            record=self.direct(r["field_td"],**state)
            record["branch_id"]=r["branch_id"]
            report["candidates"][i]=record
        return report


class BranchMap:
    """Log-field continuation. Bracketed extrema are refined in log space.
    Resolution is bounded by the supplied field sampling; use a second,
    finer scan when counting roots. A tangent root belongs to both arcs.
    """
    def __init__(self,forward,fields,quantity="temperature"):
        fields=np.asarray(fields,float)
        if (fields.ndim!=1 or len(fields)<2 or np.any(~np.isfinite(fields))
                or fields[0]<=0 or np.any(np.diff(fields)<=0)):
            raise ValueError("Specify strictly increasing positive fields in Td")
        self.forward=forward
        self.quantity=quantity
        self.invalid=[]
        self.arcs=[]
        self.folds=[]
        run=[]
        for td in fields:
            point=self._value(math.log(td))
            if point is None:
                self._split(run)
                run=[]
            else:run.append(point)
        self._split(run)

    def _value(self,xi):
        td=math.exp(xi)
        r=self.forward(td)
        if r["status"]!="ok" or not math.isfinite(r.get(self.quantity,math.nan)):
            self.invalid.append(dict(field_td=td,reason=r["status"]))
            return None
        return xi,r[self.quantity]

    def _extremum(self,a,b,sign):
        for _ in range(52):
            p=self._value((2*a+b)/3)
            q=self._value((a+2*b)/3)
            if p is None or q is None:return None
            if sign*p[1]<sign*q[1]:a=p[0]
            else:b=q[0]
        return self._value((a+b)/2)

    def _split(self,run):
        if len(run)<2:return
        arc=[run[0]]
        for a,b,c in zip(run,run[1:],run[2:]):
            dl,dr=b[1]-a[1],c[1]-b[1]
            if dl*dr<0:
                fold=self._extremum(a[0],c[0],1 if dl>0 else -1)
                if fold is None:
                    if len(arc)>1:self.arcs.append(arc)
                    arc=[]
                    continue
                self.folds.append(dict(field_td=math.exp(fold[0]),value=fold[1]))
                self.arcs.append(arc+[fold])
                arc=[fold]
            else:arc.append(b)
        if arc:self.arcs.append(arc+[run[-1]])

    def roots(self,target=0.,branch_id=None):
        if not math.isfinite(target):raise ValueError("Nonfinite inverse target")
        found=[]
        for idx,arc in enumerate(self.arcs):
            if branch_id is not None and branch_id!=idx:continue
            for (a,fa),(b,fb) in zip(arc,arc[1:]):
                fa-=target;fb-=target
                if fa*fb>0:continue
                if fa==fb==0.:
                    self.invalid.append(dict(field_td=math.exp(a),reason="flat inverse interval"))
                    continue
                if fa==0:b=a
                if fb==0:a=b
                valid=True
                while b-a>1.e-10:
                    p=self._value(.5*(a+b))
                    if p is None:
                        valid=False
                        break
                    x,y=p
                    if (y-target)*fa>0:a=x
                    else:b=x
                if valid:
                    td=math.exp(.5*(a+b))
                    if found and math.isclose(found[-1]["field_td"],td,rel_tol=1.e-9):continue
                    found.append(dict(field_td=td,branch_id=idx))
        status=("multiple_solutions" if len(found)>1 else "ok" if found else
                "closure_invalid" if self.invalid else "unreachable_energy" if self.quantity=="temperature" else "no_crossing")
        return dict(status=status,candidates=found,folds=self.folds,invalid_samples=self.invalid.copy(),
                    complete=not self.invalid,branches=len(self.arcs))

# C4 manifest boundary. Numerical data belong to the caller and are never
# exported by the registration object, committed, or fetched by the solver.
from typing import Literal
from pydantic import Field, model_validator
from .config import Strict


class ProductBranch(Strict):
    products: dict[str,int]  # including outgoing electrons
    probability: list[float]

    @model_validator(mode="after")
    def valid(self):
        if not self.products or any(v<=0 for v in self.products.values()):
            raise ValueError("Missing products")
        if not self.probability or any(not 0<=v<=1 for v in self.probability):
            raise ValueError("Invalid branching fraction")
        return self


class CollisionChannel(Strict):
    id: str=Field(min_length=1)
    target: str=Field(min_length=1)
    block: int=Field(ge=0)
    kind: Literal["ELASTIC","EFFECTIVE","EXCITATION","IONIZATION","ATTACHMENT","ROTATION"]
    threshold_ev: float=Field(ge=0)
    units: Literal["eV,m2","eV,cm2"]="eV,m2"
    inclusion: Literal["exclusive","inclusive","total","partial"]="exclusive"
    energy_ev: list[float]=Field(default_factory=list)
    branches: list[ProductBranch]=Field(default_factory=list)
    energy_partition: str=Field(min_length=1)
    source: str=Field(min_length=1)

    @model_validator(mode="after")
    def valid(self):
        if self.kind=="EFFECTIVE" and self.inclusion!="inclusive":
            raise ValueError("Declare the EFFECTIVE inclusion policy")
        if self.kind=="IONIZATION" and self.inclusion not in ("total","partial"):
            raise ValueError("Declare total or partial ionization")
        if self.kind in ("IONIZATION","ATTACHMENT") and not self.branches:
            raise ValueError("Unassigned electron-changing channel")
        if self.branches:
            if not self.energy_ev or self.energy_ev[0]<self.threshold_ev or any(
                    b<=a for a,b in zip(self.energy_ev,self.energy_ev[1:])):
                raise ValueError("Invalid branching energy grid")
            for b in self.branches:
                if len(b.probability)!=len(self.energy_ev):raise ValueError("Missing branching data")
                if b.products.get("e",0)!={"IONIZATION":2,"ATTACHMENT":0}.get(self.kind,1):
                    raise ValueError("Electron multiplicity mismatch")
            for row in zip(*(b.probability for b in self.branches)):
                if abs(math.fsum(row)-1.)>1.e-12:raise ValueError("Branches must sum to one at every knot")
        return self


class CollisionDataset(Strict):
    dataset_id: str=Field(min_length=1)
    version: str=Field(min_length=1)
    source: str=Field(min_length=1)
    doi: str | None=None
    license: str=Field(min_length=1)
    origin: Literal["synthetic_ci","user_local","open_verified"]
    sha256: str=Field(pattern="^[0-9a-f]{64}$")
    channels: list[CollisionChannel]=Field(min_length=1,max_length=4096)
    parser_version: Literal["c4-1"]="c4-1"

    @model_validator(mode="after")
    def valid(self):
        if self.origin!="synthetic_ci" and not (self.doi or self.source.startswith("https://")):
            raise ValueError("Supply DOI or source URL")
        if len(set(c.id for c in self.channels))!=len(self.channels) or len(
                set((c.target,c.block) for c in self.channels))!=len(self.channels):
            raise ValueError("Repeated channel or block")
        for target in set(c.target for c in self.channels):
            ion=[c for c in self.channels if c.target==target and c.kind=="IONIZATION"]
            if any(c.inclusion=="total" for c in ion) and len(ion)>1:
                raise ValueError("Total and partial ionization overlap")
        return self

    @property
    def data_fidelity(self):
        return "synthetic" if self.origin=="synthetic_ci" else "unvalidated"

    def compile(self,network):
        # Require an explicit connection to the conserved species catalogue.
        for channel in self.channels:
            for branch in channel.branches:
                for row in network.A+[network.z]:
                    total=sum(row[network.gas.index(k)]*v for k,v in branch.products.items())
                    if total!=row[network.gas.index(channel.target)]+row[network.gas.index("e")]:
                        raise ValueError("Nonconservative electron collision branch")
        return self

    def verify(self,raw,*,with_levels=False):
        import json
        if hashlib.sha256(raw).hexdigest()!=self.sha256:raise ValueError("SHA-256 mismatch")
        targets=sorted({c.target for c in self.channels})
        rows=parse(raw.decode("utf-8-sig"),targets)
        manifest={(c.target,c.block):c for c in self.channels}
        if len(rows)!=len(manifest):raise ValueError("Incomplete block manifest")
        checked=[]
        for b in rows:
            c=manifest.get((b.target,b.index))
            if not c or b.kind!=c.kind or not math.isclose(c.threshold_ev,b.threshold,abs_tol=1.e-10):
                raise ValueError("Collision block metadata mismatch")
            if len(c.energy_ev)>1 and (c.energy_ev[0]>max(b.energy[0],b.threshold) or c.energy_ev[-1]<b.energy[-1]):
                raise ValueError("Incomplete branching support")
            sigma=b.sigma*(1.e-4 if c.units=="eV,cm2" else 1.)
            sigma.setflags(write=False)
            checked.append((c.id,b.energy,sigma,b.levels) if with_levels else (c.id,b.energy,sigma))
        digest=hashlib.sha256(json.dumps(self.model_dump(mode="json"),sort_keys=True,
                                         separators=(",",":"),allow_nan=False).encode())
        for _,x,y,*_ in checked:
            digest.update(x.astype("<f8").tobytes())
            digest.update(y.astype("<f8").tobytes())
        return digest.hexdigest(),tuple(checked)

    def register_local(self,path,network,*,with_levels=False):
        if self.origin!="user_local":raise ValueError("Only user_local accepts an external file")
        p=Path(path).resolve(strict=True)
        if p.is_relative_to(Path(__file__).resolve().parents[1]) or not p.is_file():
            raise ValueError("Use a regular file outside the repository")
        with p.open("rb") as f:raw=f.read(32*1024*1024+1)
        if len(raw)>32*1024*1024:raise ValueError("Collision file exceeds registration limit")
        return self.compile(network).verify(raw,with_levels=with_levels)


def synthetic_ci():
    """Dimensioned analytic test curves only. No empirical SiH4 dataset.
    Inelastic shape sigma=1e-20*t/(1+t)^2, t=(E-Eth)/Eth above Eth.
    """
    channels=[]
    parts=[]
    for i,(kind,eth) in enumerate((("ELASTIC",0.),("IONIZATION",12.))):
        x=np.linspace(0.,120.,121)
        t=np.maximum(x-eth,0.)/(eth or 1.)
        y=1.e-20*t/(1+t)**2 if i else 1.e-20/(1+x/100.)
        block="\n".join(f"{u:.12g} {v:.12g}" for u,v in zip(x,y))
        parts.append(f"{kind}\nSiH4\n{eth}\n-----\n{block}\n-----\n")
        channels.append(CollisionChannel(id=f"synthetic_{i}",target="SiH4",block=i,kind=kind,
             threshold_ev=eth,source="analytic fixture",energy_partition="equal" if i else "elastic",
             inclusion="total" if i else "exclusive",energy_ev=[12.,120.] if i else [],
             branches=[ProductBranch(products=dict(e=2,SiH3_plus=1,H=1),probability=[1.,1.])] if i else []))
    raw="".join(parts).encode()
    return CollisionDataset(dataset_id="synthetic_ci",version="1",source="analytic fixture",
        license="project test fixture",origin="synthetic_ci",sha256=hashlib.sha256(raw).hexdigest(),
        channels=channels),raw

class CollisionCatalogue:
    """Ordered, conservative channel mapping on a fixed EEDF quadrature.

    A branch is split *before* integration. Each branch retains the parent
    threshold and the same energy redistribution law as its siblings.
    """
    def __init__(self,manifest,rows,network,*,bins=480,max_ev=120.):
        manifest.compile(network)
        self.energy=(np.arange(bins)+.5)*(max_ev/bins)
        self.blocks=[]
        self.products={}
        self.parents={}
        manifest_by_id={c.id:c for c in manifest.channels}
        for name,u,y,*level in rows:
            c=manifest_by_id[name]
            if c.target not in network.gas or network.z[network.gas.index(c.target)]:
                raise ValueError("Unsupported electron target")
            if c.kind=="IONIZATION" and c.energy_partition!="equal":
                raise ValueError("Unsupported ionization partition")
            if c.kind=="ATTACHMENT" and c.energy_partition!="kinetic":
                raise ValueError("Attachment removes the kinetic energy")
            if c.kind in ("ELASTIC","EFFECTIVE") and c.branches:raise ValueError("Elastic products")
            if c.kind=="ROTATION" and not (level and level[0]):raise ValueError("Missing rotation levels")
            sigmas=self.split(c,u,y,self.energy)
            for j,sigma in enumerate(sigmas):
                key=f"{c.target}/{c.block}"+(f"/b{j}" if len(sigmas)>1 else "")
                if key in self.parents:raise ValueError("Duplicate collision key")
                self.parents[key]=c.id
                if c.branches:self.products[key]=c.branches[j].products
                idx=key.split("/",1)[1]
                # Block.index is also used for stable target-local keys.
                block=Block(c.target,c.block if len(sigmas)==1 else idx,c.kind,c.kind.lower(),c.id,
                            c.threshold_ev,u if len(sigmas)==1 else self.energy,
                            y if len(sigmas)==1 else sigma,{"IONIZATION":2,"ATTACHMENT":0}.get(c.kind,1),
                            (),level[0] if level else ())
                self.blocks.append(block)
        for name in dict.fromkeys(b.target for b in self.blocks):
            if sum(b.kind in ("ELASTIC","EFFECTIVE") and b.target==name for b in self.blocks)!=1:
                raise ValueError(f"Missing or repeated momentum curve: {name}")

    @staticmethod
    def split(channel,u,sigma,energy):
        total=np.interp(energy,u,sigma,left=0.,right=0.)
        total[energy<channel.threshold_ev]=0.
        if not channel.branches:return (total,)
        rows=tuple(total*np.interp(energy,channel.energy_ev,b.probability) for b in channel.branches)
        if not np.allclose(sum(rows),total,rtol=2.e-12,atol=0.):raise ValueError("Incomplete branch sum")
        return rows
