"""C3b oxygen verification helpers, extracted from the retired ``validation/phase2b_3a.py``.

The 1D reference and matched tests use a uniform pair source for the sheath
comparison. Plasma chemistry is separately verified with prescribed reservoirs.
"""
from dataclasses import replace
import math
from time import perf_counter

import numpy as np

from extraordinaryfem import _core
from extraordinaryfem.chem_model import AMU
from extraordinaryfem.chemistry import EV
from extraordinaryfem.oxygen import matched_wall, mechanism


def transport():
    anti = equilibrium = fd = manufactured = 0.
    for z in (-2, -1, 1, 2):
        def face(a, b, dv):
            return np.asarray(_core.charged_face(z, a, b, 1.7, dv, .3, .3, 2.))
        for dv in (-.6, -.03, 0., .1, .6):
            a, b = 1.4, .9
            x = face(a, b, dv)
            anti = max(anti, abs(x[0]+face(b, a, -dv)[0]))
            equilibrium = max(equilibrium, abs(face(a, a*math.exp(z*dv/.3), dv)[0]))
            for j in range(3):
                y = np.array([a, b, dv])
                h = 1.e-5
                d = np.eye(3)[j]*h
                diff = (face(*(y+d))[0]-face(*(y-d))[0])/(2*h)
                fd = max(fd, abs(x[j+1]-diff)/max(1., abs(diff)))
        # Constant species in a quadratic potential. With unit permittivity
        # in elementary-charge units, -phi''=0.5. The manufactured volume
        # source for a constant species is z*mu*n*0.5.
        h = 1/32
        phi = -.25*(np.arange(33)*h)**2
        flux = np.array([_core.charged_face(z, 1., 1., 1/h, dv, .3, .3, 2.)[0] for dv in -np.diff(phi)])
        manufactured = max(manufactured, np.max(abs(np.diff(flux)/h-z)), np.max(abs(-np.diff(phi, 2)/h**2-.5)))
    return dict(antisymmetry=float(anti), equilibrium=float(equilibrium), sg_jacobian=float(fd),
                manufactured=float(manufactured))


def conservation(practical):
    spec = mechanism(practical, secondary=.05)
    m = spec.compile()
    S = np.array(m.plus, dtype=np.int64)-np.asarray(m.minus, dtype=np.int64)
    A = np.array(m.A, dtype=np.int64)
    E = S@m.z+m.electrode

    def zero(a):
        return int(np.max(np.abs(a), initial=0))
    return dict(species=m.gas, reactions=len(m.reactions), elements=zero(S@A.T), charge=zero(E),
                sites=zero(S@np.asarray(m.B, dtype=np.int64).reshape((-1, len(m.names))).T),
                electrode_channels=sum(v != 0 for v in m.electrode),
                sources=[r.model_dump(mode="json") for r in spec.reactions], digest=m.digest)


def chemical(slab):
    m = slab.network
    s = slab.state
    value = slab.view.evaluate(s)
    deriv = slab.view.derivative(s)
    keys = [k for k in value if k.startswith("k/")]
    gas = {"e": 1.e16, "O_minus": 2.e16, "Ar_plus": 1.e16, "O2_plus": 1.5e16, "O_plus": .5e16,
           "Ar": 3.e20, "O2": 3.e20, "O": 3.e19, "O2_a": 1.e18, "Ar_meta": 1.e16, "O_D": 1.e15}

    def evaluate(x, value, deriv, T):
        return m.context(x, Te=T, Tg=300., moments={k: value[k] for k in keys},
                         derivatives={k: deriv[k] for k in keys})
    base = evaluate(gas, value, deriv, s.Te)
    J = np.array(base["jacobian"]).reshape(len(gas), -1)
    errors = {}
    for i, k in enumerate(m.gas):
        h = gas[k]*1.e-4
        plus, minus = [np.array(evaluate(gas | {k: gas[k]+sign*h}, value, deriv, s.Te)["source"])
                       for sign in (1, -1)]
        slope = (plus-minus)/(2*h)
        errors[k] = float(max(abs(slope-J[:, i]))/max(1., max(abs(J[:, i]))))
    h = 1.e-6*s.Te

    def source(t):
        return np.array(evaluate(gas, slab.view.evaluate(replace(s, Te=t)), deriv, t)["source"])
    a = (source(s.Te+h)-source(s.Te-h))/(2*h)
    errors["Te"] = float(max(abs(a-base["dTe"]))/max(abs(a)))
    return dict(errors=errors, maximum=max(errors.values()), z2=base["ion_z2_density"][0])


def quasineutral(alpha, Te, Tminus, mass, ne):
    # The zero-Debye-length solution of (x^2 u^2)'=2 x^2 psi'
    # gives x^2=P*integral(P dpsi), P=ne+nminus. First sonic point.
    tau = Tminus/Te

    def sonic(y):
        e = math.exp(-y)
        m = alpha*math.exp(-y/tau)
        I = (1-e)+tau*(alpha-m)  # noqa: E741
        return I/(e+m)-(e+m)/(e+m/tau)
    a = 0.
    for b in np.linspace(.0005, 2., 4000):
        if sonic(b) > 0:
            break
        a = b
    else:
        raise ValueError("No quasineutral sonic point")
    for _ in range(60):
        mid = (a+b)*.5
        if sonic(mid) > 0:
            b = mid
        else:
            a = mid
    e = ne*math.exp(-b)
    m = ne*alpha*math.exp(-b/tau)
    wall = matched_wall([e+m], [mass], ne=e, negative=m, Te=Te, Tminus=Tminus, reflection=1.)
    return dict(edge_drop=b*Te, alpha_s=m/e, sheath_drop=wall["drop"], velocity=wall["velocity"][0],
                ion_flux=wall["positive"], wall_drop=b*Te+wall["drop"],
                current_error=abs(wall["current"])/(EV*wall["positive"]))


def walls():
    masses = np.array([39.948, 31.9988, 15.9994])*AMU
    n = 1.e16
    T, Tm = 3., .15
    errors = []
    for alpha in (0., .01, 1., 5.):
        r = matched_wall([(1+alpha)*n], masses[:1], ne=n, negative=n*alpha, Te=T, Tminus=Tm)
        target = math.sqrt(EV*T/masses[0]*(1+alpha)/(1+alpha*T/Tm))
        errors.append(dict(alpha_s=alpha, calculated=r["velocity"][0], reference=target,
                           relative=abs(r["velocity"][0]/target-1.)))
    densities = n*np.array([.65, .5, .15])
    modes = {}
    for key, ratios in (("individual", ()), ("presheath", [1., 1.1, 1.2])):
        y = matched_wall(densities, masses, ne=n, negative=.3*n, Te=T, Tminus=Tm, ratios=ratios)
        y["criterion_error"] = abs(float(EV*sum(densities/(masses*y["velocity"]**2))/(n/T+.3*n/Tm)-1))
        y["floating_error"] = abs(y["current"])/(EV*y["positive"])
        modes[key] = y
    y = matched_wall([1.3*n], masses[:1], ne=n, negative=.3*n, Te=T, Tminus=Tm, drop=.3, reflection=.25)
    ratio = y["negative"]/(.3*n*math.sqrt(EV*Tm/(2*math.pi*15.9994*AMU)))
    return dict(single=errors, multi=modes, negative_flux=y["negative"], suppression=ratio,
                suppression_reference=.75*math.exp(-.3/Tm))


def cache_check():
    from validation import phase2b_2b as previous
    c, s = previous.settings(previous.CASES_C2[0])
    # Distinct near-front states in the same simplex and interval.
    states = [replace(s, Te=s.Te+i*1.e-8) for i in range(32)]
    c.prepare(states)
    c.witness.clear()
    t = perf_counter()
    for x in states:
        c.direct(replace(x, Te=x.Te*(1+.375*.012)))
    baseline = perf_counter()-t
    before = c.stats["witness_checks"]
    t = perf_counter()
    v = c.prepare(states, front=[c.state_key(states[-1])])
    elapsed = perf_counter()-t
    checks = c.stats["witness_checks"]-before
    keys = ["mobility_N", "diffusion_N", "attachment_N", "ionization_N"]
    expanded = v.native.expand([x.point() for x in states], [x.Te for x in states],
                               [v.keys.index(k) for k in keys], 0)
    scalar = [[f(x)[k] for f in (v.evaluate, v.derivative) for k in keys] for x in states]
    return dict(cells=len(states), witnesses=checks, seconds_per_state_policy=baseline,
                seconds_region_policy=elapsed, speedup=baseline/elapsed,
                expansion_max=float(np.max(abs(np.asarray(expanded)-scalar))),
                diagnostic=c.stats)
