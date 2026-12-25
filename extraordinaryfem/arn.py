"""Candidate Ar-N species in a frozen Ar/N2 discharge.

Zero-dimensional chemistry and one-way axisymmetric tracer transport.
All rates are SI. Missing formation data are explicit, never fitted to a
target current. See docs/phase6.md for the reaction inventory and limits.
"""
from __future__ import annotations

import math
from typing import Annotated
import numpy as np
from pydantic import Field
from scipy.linalg import expm
from scipy.sparse import bmat, coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.special import exprel

from .chem_model import Chemistry, Reaction, Species
from .chemistry import EV, KB, MASSES
from .config import ArNIonRates, Strict

from .primitives import AMU
TUE = "https://research.tue.nl/files/3804264/759549.pdf#page=120"
EXCIMER = "https://ntrs.nasa.gov/api/citations/19800011200/downloads/19800011200.pdf#page=10"
ARGON_LIGHT = "https://doi.org/10.1088/1748-0221/3/02/P02001"
NITROGEN_LIGHT = "https://doi.org/10.1088/0741-3335/58/7/075006"
FLESCH = "https://doi.org/10.1063/1.457934"
QMS = "https://doi.org/10.1140/epjd/s10053-022-00539-8"
TRACERS = ("ArN", "ArN_star", "ArN_plus", "ArN2_plus", "Ar2_plus", "Ar2_star", "N2_plus_B")
POSITIVE = ("ArN_plus", "ArN2_plus", "Ar2_plus")
BACKGROUND = ("Ar", "N", "N2", "Ar_meta", "Ar_plus", "N2_plus", "ne")
# Number of Ar and N nuclei, ionic charge, respectively.
ATOMS = {"Ar": (1,0,0), "N": (0,1,0), "N2": (0,2,0), "Ar_meta": (1,0,0),
         "Ar_plus": (1,0,1), "N2_plus": (0,2,1), "ArN": (1,1,0), "ArN_star": (1,1,0),
         "ArN_plus": (1,1,1), "ArN2_plus": (1,2,1), "Ar2_plus": (2,0,1), "Ar2_star": (2,0,0),
         "N2_plus_B": (0,2,1)}
Nonnegative = Annotated[float, Field(ge=0, le=1.e30)]
TwoBody = Annotated[float, Field(ge=0, le=1.e-8)]
ThreeBody = Annotated[float, Field(ge=0, le=1.e-32)]


class ArNRates(ArNIonRates):
    """Optional scenario parameters. None denotes an unsupported rate."""
    arn_assoc_m6_s: ThreeBody | None = None
    arn_exc_assoc_m6_s: ThreeBody | None = None
    arn_radiation_s: Nonnegative | None = None
    arn_quench_m3_s: TwoBody | None = None
    arn_break_m3_s: TwoBody | None = None
    arn_ionize_m3_s: TwoBody | None = None
    n2_b_exc_m3_s: TwoBody | None = None
    n2_b_quench_m3_s: TwoBody = 2.1e-16
    ar2_exc_quench_m3_s: TwoBody | None = None
    neutral_sticking: float = Field(default=1., gt=0., le=1.)


class ArNState(Strict):
    """Uniform prescribed bath, number densities in m^-3, Te in eV, Tg in K."""
    Ar: Nonnegative
    N: Nonnegative
    N2: Nonnegative
    Ar_meta: Nonnegative
    Ar_plus: Nonnegative
    N2_plus: Nonnegative
    ne: float = Field(gt=0, le=1.e30)
    Te: float = Field(gt=0., le=1000.)
    Tg: float = Field(ge=1., le=1.e5)
    radius_m: float = Field(gt=0., le=10.)
    gap_m: float = Field(gt=0., le=10.)

    def solve(self, rates=None, *, time_s=None):
        """Steady or transient zero-dimensional tracer densities, initially zero."""
        rates = ArNRates.model_validate(rates or {})
        if time_s is not None and (not math.isfinite(time_s) or not 0 <= time_s <= 1.e3):
            raise ValueError("Invalid tracer time")
        bath = {k: np.array([v]) for k, v in self.model_dump().items()}
        a, source, events = _chemistry(bath, rates)
        matrix = -a[:, :, 0]
        for i, name in enumerate(TRACERS):
            _, speed = _transport(bath, rates, name)
            matrix[i, i] += speed[0]*(2./self.radius_m+2./self.gap_m)
        b = source[:, 0]
        if time_s is None:
            y = np.linalg.solve(matrix, b)
        else:
            block = np.zeros((len(b)+1, len(b)+1))
            block[:-1, :-1] = -matrix
            # Scale the affine forcing to avoid ill-conditioning the propagator.
            scale = max(float(b.max()), 1.)
            block[:-1, -1] = b/scale
            y = expm(time_s*block)[:-1, -1]*scale
        _check(y)
        answer = dict(density_m3=_densities(y, rates), time_s=time_s, model="frozen_0d",
                      electron_dr_m3_s=float(_dr(y[:, None], events)[0]), rates=rates.model_dump(),
                      experimentally_validated=False)
        if time_s is None:
            answer["residual"] = float(np.linalg.norm(matrix@y-b)/max(np.linalg.norm(b), 1.e-30))
        return answer


def _check(y):
    if not np.isfinite(y).all() or (y < 0.).any():
        raise ValueError("Invalid tracer density; check the supplied rates")


def _densities(y, rates):
    # A zero resulting solely from missing data must not look like evidence of absence.
    available = _active(rates)
    return {name: float(v) if name in available else None for name, v in zip(TRACERS, y)}


def _active(r):
    names = {"Ar2_plus", "Ar2_star"}
    if r.arn_exc_assoc_m6_s is not None:
        names.add("ArN_star")
    if r.arn_assoc_m6_s is not None or ("ArN_star" in names and r.arn_radiation_s):
        names.add("ArN")
    if r.arn2_assoc_m6_s is not None:
        names.add("ArN2_plus")
    if (r.arn_plus_cross_section_m2 is not None or r.arn_plus_ct_m3_s is not None
            or ("ArN" in names and r.arn_ionize_m3_s) or ("ArN2_plus" in names and r.arn2_to_arn_s)):
        names.add("ArN_plus")
    if "ArN_plus" in names and r.arn_to_arn2_m6_s:
        names.add("ArN2_plus")
    if r.n2_b_exc_m3_s is not None:
        names.add("N2_plus_B")
    return names


def ion_metadata(rates, *, dimer=False):
    """Scope and assumptions used by the optional coupled ion equations."""
    inputs=rates.model_dump()
    if dimer:
        return dict(model="argon-dimer-v1",rates={k:inputs[k] for k in ("ar2_assoc_scale","momentum_m2")},
            ions=["Ar2_plus"],evaluated=["Ar2_plus"],wall_products={"Ar2_plus":{"Ar":2}},
            sources=dict(argon_dimer=TUE),omitted=["three-body electron-ion recombination",
            "thermal partition of reaction products","in-sheath breakup"])
    used=_active(ArNRates(**inputs))
    return dict(model="arn-ions-v1",rates=inputs,ions=list(POSITIVE),
                evaluated=[k for k in POSITIVE if k in used],
                omitted_coefficients=[k for k,v in inputs.items() if v is None],
                sources=dict(argon_dimer=TUE,hot_window=FLESCH),
                bulk_transport="Thermal momentum-transfer area and field-limited mobility",
                wall_products=dict(ArN_plus={"Ar":1,"N":1},ArN2_plus={"Ar":1,"N2":1},Ar2_plus={"Ar":2}),
                omitted=["heavy reaction enthalpies","ArN and ArN* kinetics","in-sheath breakup"],
                experimentally_validated=False)


def _rate_fields(b, r):
    tg = b["Tg"]
    # Maxwell relative-energy integral for a user-specified *constant*
    # cross section over the reported 8.2--41.2 eV observation window.
    mu = AMU*MASSES["Ar"]*MASSES["N2"]/(MASSES["Ar"]+MASSES["N2"])
    a, z = 8.2*EV/(KB*tg), 41.2*EV/(KB*tg)
    window = np.sqrt(8.*KB*tg/(np.pi*mu))*((1.+a)*np.exp(-a)-(1.+z)*np.exp(-z))
    return dict(ar2_assoc=r.ar2_assoc_scale*2.5e-43*300./tg,
                ar2_dr=8.5e-13*(b["Te"]*EV/(300.*KB))**(-.67)*(tg/300.)**(-.58),
                ar2_exc=1.7e-44, ar2_light=1./3.14e-6, n2_light=1./62e-9,
                hot_arn=(r.arn_plus_cross_section_m2 or 0.)*window)


# Event id, reactants, products, rate key, third-body flag, provenance.
# The uncertain entries are independently switchable sensitivity hypotheses.
REACTIONS = (
    ("ar2_assoc", "Ar_plus Ar Ar", "Ar2_plus Ar", "ar2_assoc", False, TUE),
    ("ar2_dr", "Ar2_plus e", "Ar_meta Ar", "ar2_dr", False, TUE),
    ("ar2_exc", "Ar_meta Ar Ar", "Ar2_star Ar", "ar2_exc", False, EXCIMER),
    ("ar2_light", "Ar2_star", "Ar Ar", "ar2_light", False, ARGON_LIGHT),
    ("ar2_quench", "Ar2_star N2", "Ar Ar N2", "ar2_exc_quench_m3_s", False, None),
    ("arn_assoc", "Ar N", "ArN", "arn_assoc_m6_s", True, None),
    ("arn_exc", "Ar_meta N", "ArN_star", "arn_exc_assoc_m6_s", True, None),
    ("arn_light", "ArN_star", "ArN", "arn_radiation_s", False, None),
    ("arn_quench", "ArN_star", "Ar N", "arn_quench_m3_s", True, None),
    ("arn_break", "ArN", "Ar N", "arn_break_m3_s", True, None),
    ("arn_ion", "ArN e", "ArN_plus e e", "arn_ionize_m3_s", False, None),
    ("hot_arn", "Ar_plus N2", "ArN_plus N", "hot_arn", False, FLESCH+" (window only)"),
    ("arn_ct", "N2_plus Ar", "ArN_plus N", "arn_plus_ct_m3_s", False, None),
    ("arn2_assoc", "N2_plus Ar", "ArN2_plus", "arn2_assoc_m6_s", True, None),
    ("arn2_break", "ArN2_plus", "N2_plus Ar", "arn2_break_m3_s", True, None),
    ("arn2_to_arn", "ArN2_plus", "ArN_plus N", "arn2_to_arn_s", False, None),
    ("arn_to_arn2", "ArN_plus N", "ArN2_plus", "arn_to_arn2_m6_s", True, None),
    ("arn_dr", "ArN_plus e", "Ar N", "arn_plus_dr_m3_s", False, None),
    ("arn2_dr", "ArN2_plus e", "Ar N2", "arn2_plus_dr_m3_s", False, None),
    ("n2_b", "N2_plus e", "N2_plus_B e", "n2_b_exc_m3_s", False, None),
    ("n2_light", "N2_plus_B", "N2_plus", "n2_light", False, NITROGEN_LIGHT),
    ("n2_quench", "N2_plus_B N2", "N2_plus N2", "n2_b_quench_m3_s", False, NITROGEN_LIGHT),
)


def chemistry(state, rates):
    """Compile the same events at fixed temperatures for an independent native audit."""
    from collections import Counter
    fields = _rate_fields(state.model_dump(), rates)
    species = [Species(id="e", charge=-1)]
    for name, (ar, n, charge) in ATOMS.items():
        species.append(Species(id=name, composition={k:v for k,v in (("Ar",ar),("N",n)) if v},
                               charge=charge))
    reactions = []
    for key, lhs, rhs, k, third, ref in REACTIONS:
        value = fields.get(k, getattr(rates, k, None))
        reactions.append(Reaction(id=key, reactants=dict(Counter(lhs.split())),
                                  products=dict(Counter(rhs.split())), prefactor=float(value or 0.),
                                  source=ref or "sensitivity only: "+k,
                                  third_body={"Ar":1., "N2":1.} if third else {}))
    return Chemistry(elements={"Ar": MASSES["Ar"], "N": MASSES["N"]}, species=species, reactions=reactions)


def _chemistry(b, rates):
    fields = _rate_fields(b, rates)
    n = len(b["ne"])
    m = len(TRACERS)
    a = np.zeros((m, m, n))
    source = np.zeros((m, n))
    events = {}
    for key, lhs, rhs, k, third, _ in REACTIONS:
        value = fields.get(k, getattr(rates, k, None))
        rate = np.broadcast_to(value if value is not None else 0., (n,)).copy()
        if third:
            rate *= b["Ar"]+b["N2"]
        parent = None
        for name in lhs.split():
            if name in TRACERS:
                if parent is not None:
                    raise ValueError("Nonlinear tracer event")
                parent = TRACERS.index(name)
            else:
                rate *= b["ne" if name == "e" else name]
        events[key] = rate
        for sign, names in ((-1., lhs), (1., rhs)):
            for name in names.split():
                if name in TRACERS:
                    i = TRACERS.index(name)
                    if parent is None:
                        source[i] += sign*rate
                    else:
                        a[i, parent] += sign*rate
    return a, source, events


def _dr(y, events):
    return sum(y[TRACERS.index(name)]*events[key] for name, key in (
        ("ArN_plus", "arn_dr"), ("ArN2_plus", "arn2_dr"), ("Ar2_plus", "ar2_dr")))


def _transport(b, r, name):
    ar, n, charge = ATOMS[name]
    mass = AMU*(ar*MASSES["Ar"]+n*MASSES["N"])
    thermal = np.sqrt(8.*KB*b["Tg"]/(np.pi*mass))
    collision = (b["Ar"]+b["N2"]+b["N"])*thermal*r.momentum_m2
    if np.any(collision <= 0.):
        raise ValueError("The tracer bath must contain neutral gas")
    diffusion = KB*b["Tg"]/(mass*collision)
    speed = np.sqrt(EV*b["Te"]/mass) if charge else .25*thermal*r.neutral_sticking
    return diffusion, speed


def _mesh(mesh):
    """Positive cotangent links and cylindrical boundary weights as in core/transport.cpp."""
    from .refinement import integrals
    from .resonance import gradients
    nodes = mesh.kernel.gas_nodes
    index = np.full(len(mesh.points), -1, int)
    index[nodes] = np.arange(len(nodes))
    size = len(nodes)
    mask = mesh.material == 0
    tri = index[mesh.triangles[mask]]
    points, volumes = integrals(mesh)
    grad = gradients(points[mask])
    weights = -(grad*np.roll(grad, -1, axis=1)).sum(axis=2)*volumes[mask, None]
    links = np.sort(np.stack((tri, np.roll(tri, -1, axis=1)), axis=2), axis=2)
    graph = coo_matrix((weights.ravel(), (links[:,:,0].ravel(), links[:,:,1].ravel())), shape=(size, size))
    graph.sum_duplicates()
    positive = graph.data > 0.
    wall, wafer = np.zeros(size), np.zeros(size)
    edges = mesh.boundary
    keep = ~np.isin(edges[:,2], (1,13)) & (index[edges[:,:2]] >= 0).all(axis=1)
    edges = edges[keep]
    pts = mesh.points[edges[:,:2]]
    length = np.linalg.norm(pts[:,1]-pts[:,0], axis=1)
    target = np.isin(edges[:,2], (2,12))
    for j in range(2):
        area = np.pi/3.*length*(pts[:,:,0].sum(axis=1)+pts[:,j,0])
        dest = index[edges[:,j]]
        np.add.at(wall, dest, area)
        np.add.at(wafer, dest[target], area[target])
    return graph.row[positive], graph.col[positive], graph.data[positive], wall, wafer


def _operator(b, rates, species, mesh):
    i, j, weights, wall, wafer = mesh
    d, speed = _transport(b, rates, species)
    link = weights*2.*d[i]*d[j]/(d[i]+d[j])
    if ATOMS[species][-1]:
        drift = (b["potential"][i]-b["potential"][j])*2.*EV/(KB*(b["Tg"][i]+b["Tg"][j]))
        forward = link/exprel(-drift)
        reverse = link/exprel(drift)
    else:
        forward = reverse = link
    rows = np.r_[i, j, i, j]
    cols = np.r_[i, j, j, i]
    mat = coo_matrix((np.r_[forward, reverse, -reverse, -forward], (rows, cols)),
                     shape=(len(d), len(d))).tocsc()+diags(wall*speed)
    return mat, speed*wafer


def screen(result, rates=None, *, fields=False):
    """Linear tracer transport on the actual gas mesh; no feedback to the parent solution."""
    rates = ArNRates.model_validate(rates or {})
    p = result.model.parameters
    if p.arn_ions is not None or p.cluster_ions=="ar2":
        raise ValueError("Use the parent Ar/N2 discharge to avoid counting the same candidate ions twice")
    if p.mode not in ("swp", "icp", "ccp") or set(p.gas)-{"Ar", "N2"}:
        raise ValueError("Expected a sustained Ar/N2 discharge")
    if (not result.assessment["converged"] or not result.assessment["balances"]["passed"]
            or result.convergence.get("extinct") or result.convergence.get("unpowered")):
        raise ValueError("A sustained, converged and balanced discharge is required")
    nodes = result.mesh.kernel.gas_nodes
    vol = np.asarray(result.mesh.kernel.volumes)
    names = (*BACKGROUND, "Te", "Tg", "potential")
    if not set(names) <= result.nodes.keys():
        raise ValueError("Missing fields for tracer transport")
    bath = {name: result.nodes[name][nodes] for name in names}
    if any(np.any(v < 0.) or not np.isfinite(v).all() for k,v in bath.items() if k != "potential"):
        raise ValueError("Invalid tracer bath")
    if min(bath["Te"].min(), bath["Tg"].min()) <= 0.:
        raise ValueError("Transport requires positive temperatures")
    a, source, events = _chemistry(bath, rates)
    mesh = _mesh(result.mesh)
    operators, surfaces = zip(*(_operator(bath, rates, name, mesh) for name in TRACERS))
    # Solve each connected component. Only the two mixed ions interconvert;
    # excited and ground-state ArN feed the ions in that order.
    m = len(TRACERS)
    # Additional RHS columns measure slopes with respect to candidate
    # formation rates. Scale columns to avoid enormous intermediate units.
    n2, ar, atom = bath["N2"], bath["Ar"], bath["N"]
    collider = ar+n2
    probes = {
        "arn_assoc_m6_s": (0, ar*atom*collider, 1.e-43),
        "arn_exc_assoc_m6_s": (1, bath["Ar_meta"]*atom*collider, 1.e-43),
        "arn_plus_ct_m3_s": (2, bath["N2_plus"]*ar, 1.e-17),
        "arn2_assoc_m6_s": (3, bath["N2_plus"]*ar*collider, 1.e-43),
        "n2_b_exc_m3_s": (6, bath["N2_plus"]*bath["ne"], 1.e-15),
    }
    candidates = np.zeros((m, len(vol), 1+len(probes)))
    candidates[:,:,0] = source
    for col, (i, rate, scale) in enumerate(probes.values(), 1):
        candidates[i,:,col] = rate*scale
    responses = np.zeros_like(candidates)
    residuals = {}
    for group in ((1,), (0,), (2,3), (4,), (5,), (6,)):
        rhs = np.concatenate([vol[:,None]*(candidates[i]+np.einsum("ij,ijk->jk",a[i],responses))
                              for i in group])
        blocks = [[operators[i]-diags(vol*a[i,i]) if i==j else -diags(vol*a[i,j])
                   for j in group] for i in group]
        mat = bmat(blocks, format="csc")
        solution = splu(mat).solve(rhs)
        _check(solution)
        responses[list(group)] = solution.reshape(len(group), len(vol), -1)
    y = responses[:,:,0]
    for i in range(m):
        gain = vol*(source[i]+(a[i]*y).sum(axis=0))
        out = operators[i]@y[i]
        residuals[TRACERS[i]] = float(np.abs(out-gain).sum()/max(float((vol*source[i]).sum()),
                                      float((vol*(-a[i,i])*y[i]).sum()), float(np.abs(gain).sum()), 1.e-30))
    total = float(result.series["area"]@result.series["ion_flux"])
    electron_loss = float(result.stats["recombination_s"]+result.stats["wall_ions_s"])
    if min(total, electron_loss) <= 0.:
        raise ValueError("Zero wall current or electron loss")
    active = _active(rates)
    flux = {k: float(surfaces[i]@y[i]) if k in active else None for i,k in enumerate(TRACERS)}
    fractions = {k: (flux[k]/total if flux[k] is not None else None) for k in POSITIVE}
    electron_ratio = float(vol@_dr(y, events))/electron_loss
    ion_ratio = sum(v or 0. for v in fractions.values())
    loading = float(vol@sum(y[TRACERS.index(k)] for k in POSITIVE)/(vol@bath["ne"]))
    missing = [k for k in TRACERS if k not in active]
    neutral_rate = float(result.series["area"]@result.series["N_flux"])
    neutral_ratio = (sum(flux[k] or 0. for k in ("ArN","ArN_star"))/neutral_rate
                     if neutral_rate > 0. and active.intersection(("ArN","ArN_star")) else None)
    # Local and integrated effects are kept distinct. No inferred formation
    # or destruction data; each slope is conditional on the selected sinks.
    thresholds = {}
    for col, (key, (_, _, scale)) in enumerate(probes.items(), 1):
        response = responses[:,:,col]
        shift = float(sum(surfaces[k]@response[k] for k in (2,3))/total)
        dr = float(vol@_dr(response, events))/electron_loss
        atoms = float(sum(surfaces[k]@response[k] for k in (0,1)))
        thresholds[key] = dict(ion_wafer=.05*scale/shift if shift>0 else None,
            electron_dr=.05*scale/dr if dr>0 else None,
            N_wafer=.05*scale*neutral_rate/atoms if atoms>0 and neutral_rate>0 else None,
            N2_plus_B_inventory=(.05*scale*float(vol@bath["N2_plus"])/float(vol@response[6])
                                 if vol@response[6]>0 else None))
    critical = thresholds["arn2_assoc_m6_s"]["ion_wafer"]
    excited_ratio = float(vol@y[6]/(vol@bath["N2_plus"])) if vol@bath["N2_plus"]>0 and "N2_plus_B" in active else None
    report = dict(schema="arn-screen-v1", source=result.origin(), source_warnings=result.warnings,
                  frozen_background=True, experimentally_validated=False,
                  rates=rates.model_dump(), unknown_formation=missing,
                  volume_mean_m3=_densities(y@vol/vol.sum(), rates), wafer_rate_s=flux,
                  wafer_ion_ratio=fractions, electron_dr_ratio=electron_ratio, added_ion_ratio=ion_ratio,
                  charge_inventory_ratio=loading, critical_arn2_association_m6_s=critical,
                  threshold_5pct=thresholds, neutral_wafer_ratio=neutral_ratio,
                  N2_plus_B_inventory_ratio=excited_ratio,
                  sources=dict(argon_ions=TUE, excimer=EXCIMER, triplet_lifetime=ARGON_LIGHT,
                               nitrogen_emission=NITROGEN_LIGHT, collision_window=FLESCH, identification=QMS),
                  residuals=residuals, transport_verified=max(residuals.values()) < 1.e-7,
                  feedback_required=max(ion_ratio, electron_ratio, loading, neutral_ratio or 0.,
                                        excited_ratio or 0.) >= .05)
    if fields:
        report["gas_nodes"] = np.asarray(nodes).tolist()
        report["density_m3"] = {k:y[i].tolist() for i,k in enumerate(TRACERS) if k in active}
    return report


def cluster_inventory(mechanism,p):
    """Append the native ion topology, including temperature-dependent rate labels."""
    from collections import Counter
    if p.cluster_ions=="off":
        return {}
    if p.cluster_ions=="ar2":
        # Pure Ar: only the dimer ion and its two native channels (core/plasma.cpp).
        # No nitrogen species or reactions; the rates are evaluated at Tg=300 K, Te=1 eV
        # for this audit only. The discharge uses the local Tg and Te.
        extra=ion_metadata(ArNIonRates(),dimer=True)
        mechanism.species.append(Species(id="Ar2_plus",charge=1,composition={"Ar":2}))
        mechanism.reactions.append(Reaction(id="return_Ar2_plus",reactants={"Ar2_plus":1},products={"Ar":2},
            prefactor=1.,location="surface",incident="Ar2_plus",external_flux=True,electrode=1,
            source="Native Bohm wall neutralization",original_units="events per incident ion"))
        mechanism.reactions.append(Reaction(id="ar2_assoc",reactants={"Ar_plus":1,"Ar":2},
            products={"Ar2_plus":1,"Ar":1},applicability="native:2.5e-43 (300 K/Tg)",prefactor=2.5e-43,
            temperature="gas",original_units="m⁶/s",source=TUE))
        mechanism.reactions.append(Reaction(id="ar2_dr",reactants={"Ar2_plus":1,"e":1},
            products={"Ar_meta":1,"Ar":1},applicability="native:8.5e-13 (kB·300 K/Te)^0.67 (300 K/Tg)^0.58",
            prefactor=float(_rate_fields({"Te":1.,"Tg":300.},ArNIonRates())["ar2_dr"]),
            temperature="electron",original_units="m³/s",source=TUE))
        return dict(arn_ions=extra)
    state={"N4_plus":{"N":4}}
    returns={"N4_plus":{"N2":2}}
    if p.cluster_ions=="n3_n4":
        state["N3_plus"]={"N":3}
        returns["N3_plus"]={"N2":1,"N":1}
    extra={}
    if p.arn_ions is not None:
        extra=ion_metadata(p.arn_ions)
        returns.update(extra["wall_products"])
        for k in POSITIVE:
            ar,n,_=ATOMS[k]
            state[k]={key:value for key,value in (("Ar",ar),("N",n)) if value}
    for ion,composition in state.items():
        mechanism.species.append(Species(id=ion,charge=1,composition=composition))
        mechanism.reactions.append(Reaction(id="return_"+ion,reactants={ion:1},products=returns[ion],
            prefactor=1.,location="surface",incident=ion,external_flux=True,electrode=1,
            source="Native Bohm wall neutralization",original_units="events per incident ion"))

    # This independent compiler pass checks topology and stoichiometry.
    # Dynamic rates are evaluated only at a declared reference point for
    # this audit. The discharge itself always uses the local Tg and Te.
    reference={"cluster_N4_form":6.8e-41,"cluster_N4_dr":2.e-12*math.sqrt(.025852),
        "cluster_N3_form":9.e-42*math.exp(400./300.),"cluster_N3_dr":2.e-13*math.sqrt(.025852),
        "cluster_N4_break":2.1e-22*math.exp(300./121.) if p.n4_breakup_law=="guerra_c51" else 8.67e-23*math.exp(3.)}
    def add(key,left,right,rate,source,third=None):
        dynamic=isinstance(rate,str)
        order=len(left.split())+bool(third)
        mechanism.reactions.append(Reaction(id=key,reactants=dict(Counter(left.split())),
            products=dict(Counter(right.split())),third_body=third or {},
            applicability="native:"+rate if dynamic else None,
            prefactor=reference[key] if dynamic else rate,
            temperature="electron" if "e" in left.split() else "gas",
            original_units={1:"s⁻¹",2:"m³/s",3:"m⁶/s"}[order],source=source))

    where="core/plasma.cpp · cluster_rates"
    bath={"Ar":p.n4_ar_efficiency,"N2":1.}
    add("cluster_N4_form","N2_plus N2","N4_plus","6.8e-41 (300 K/Tg)^1.64",where,bath)
    add("cluster_N4_break","N4_plus","N2_plus N2",p.n4_breakup_law,where,bath)
    add("cluster_N4_transfer","N4_plus N","N2 N2 N_plus",1.e-17,where)
    add("cluster_N4_dr","N4_plus e","N2 N2","2e-12 (0.025852 eV/Te)^0.5",where)
    if "N3_plus" in state:
        add("cluster_N3_exchange","N2_A N2_plus","N N3_plus",5.5e-17,where)
        add("cluster_N3_reverse","N N3_plus","N2_A N2_plus",6.6e-17,where)
        add("cluster_N3_form","N2_plus N","N3_plus","9e-42 exp(400 K/Tg)",where,bath)
        add("cluster_N3_dr","N3_plus e","N2 N","2e-13 (0.025852 eV/Te)^0.5",where)
    if any(s.id=="N2_ap" for s in mechanism.species):
        for name,lhs,k in (("C41","N2_A N2_ap",1.e-17),("C42","N2_ap N2_ap",5.e-17)):
            add("cluster_"+name+"_N4",lhs,"N4_plus e",p.n4_b4*k,where)
            add("cluster_"+name+"_N2",lhs,"N2_plus N2 e",(1.-p.n4_b4)*k,where)
    if not extra:
        return {}
    reference.update({"candidate_"+k:float(v) for k,v in _rate_fields({"Te":1.,"Tg":300.},p.arn_ions).items()})
    coefficients=extra["rates"]|dict(
        ar2_assoc=f"{2.5e-43*p.arn_ions.ar2_assoc_scale:g} (300 K/Tg)",
        ar2_dr="8.5e-13 (kB·300 K/Te)^0.67 (300 K/Tg)^0.58")
    if p.arn_ions.arn_plus_cross_section_m2 is not None:
        coefficients["hot_arn"]=f"〈vσ〉 8.2–41.2 eV, σ={p.arn_ions.arn_plus_cross_section_m2:g} m²"
    for key,lhs,rhs,k,third,ref in REACTIONS:
        if coefficients.get(k) is not None:
            add("candidate_"+key,lhs,rhs,coefficients[k],ref or "Sensitivity only · "+k,
                {"Ar":1.,"N2":1.} if third else None)
    return dict(arn_ions=extra)
