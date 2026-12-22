"""Offline N2(X) fixed-bath screening, open dissociation sink, no pooling or transport.

E(v)-E(0) = hc v [omega_e - omega_e*x_e (v+1)], benchmark constants in
cm^-1 (cf. Pintassilgo & Guerra 2017 R3 Morse mismatch). No refit to IAA:
max error 1.20 meV through 15. E45 = 9.483 eV, below the ~9.75 eV limit.
Reset dissociated molecules at zero. The quadratic extrapolation is not a dissociation fit.

Guerra et al. 2004 p.7 Fig.3 solid: microwave 433 MHz, 50 Td, Tv ~6200 K,
440 Pa, R=19 mm, Tg=1000 K, ne=3e16/m3, [N]/N ~1%. Open circles are
15 ms afterglow. Dashed: DC 20 mA, 115 Td, Tv=4800 K, 0.5 Torr, 7.5 mm,
340 K, [N]/N=0.0059. Filled v18 marker belongs to another DC experiment.
Te isn't specified there. Maxwellian Te and DC ne are screening assumptions.
Use [N]/N as approximate [N]/[N2]. No digitized rate tables are implied.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extraordinaryfem import vibration as vib

KB, EV = vib.KB, vib.EV
K = KB / EV
v = np.arange(46)
E = v * (2358.57 - 14.324 * (v + 1)) / 8065.54429
IAA, XS = vib.transitions("iaa-2023")
TORR = 133.322368
OUTPUT = Path(__file__).with_name("vdf_46level_summary.json")


@dataclass(frozen=True)
class Case:
    name: str
    Pa: float
    x: float  # N2 fraction among molecules + Ar
    Tg: float
    Te: float  # eV
    ne: float  # m^-3
    atoms: float = .01  # N/N2
    R: float = .05  # effective radius
    gamma: float = .01  # EFEM config vibration_wall
    cascade: bool = False
    atom_scale: float = 1.  # .2 reproduces the old afterglow reduction

    @property
    def density(self):
        return self.Pa / (KB * self.Tg * (1 + self.x * self.atoms))

    @property
    def n2(self):
        return self.x * self.density


def vv_rate(T, i, j, model="A"):
    """Forward m3/s before symmetry. B is Phase 3A verbatim.

    A: approximate SSH oscillator law hand-fit to the Billing & Fisher
    scaling curves in Pintassilgo & Guerra (2017) Fig.1, i=1 solid.
    FIGURE-READ peaks ~2.5e-14 and ~9e-14 cm3/s near j=7-8 at 300
    and 600 K. At j~35 about 1e-16 and 1e-15 cm3/s respectively.
    Smooth exponential F(gamma) with rounded resonant core (width six
    Morse spacing defects), inverse cube-root temperature dependence
    fitted to the two tails. Extrapolate times i*j for other donors.
    Both normalization and mismatch differ from B. C removes only F.
    """
    return vib._vv_rate(T, i, j, {"A": "ssh_suppressed", "B": "legacy_surrogate",
                                 "C": "ssh_resonant"}[model])


def exchanges(T, levels, model):
    i, j = np.triu_indices(len(levels) - 1, 1)
    gaps = np.diff(levels)
    d = gaps[i] - gaps[j]
    d[abs(d) <= 4 * np.spacing(levels[-1])] = 0
    k = vv_rate(T, i + 1, j + 1, model) / (1 + (j == i + 1))
    return i, j, d, k, k * np.exp(-d / (K * T))


def heat(c, p, levels=E, model="A"):
    """Signed mW/cm3, each event counted once, for arbitrary p."""
    i, j, d, k, r = exchanges(c.Tg, levels, model)
    net = k * p[i+1] * p[j] - r * p[i] * p[j+1]
    return 1e-3 * EV * c.n2**2 * (net @ d)


@lru_cache(None)
def electrons(Te):
    """Maxwellian m3/s. Fridman-type empirical multiquantum extension:
    use EFEM pairs' 1/(1+0.15v) and translate each 0->jump threshold.
    Integrate on a refined source grid with zero outside the data.
    """
    rates = np.zeros((46, 46))
    for jump, ch in enumerate(XS, 1):
        u = np.unique(np.r_[ch.energy, np.arange(ch.energy[0], ch.energy[-1], .005)])
        sigma = ch.interpolate(u)
        i = v[:-jump]
        d = E[i+jump] - E[i]
        energy = u + d[:, None] - ch.threshold
        integral = np.trapezoid(sigma * energy * np.exp(-energy / Te), u, axis=1)
        up = np.sqrt(8 * EV / (np.pi * 9.1093837e-31 * Te**3)) * integral / (1 + .15*i)
        rates[i, i+jump] = up
        rates[i+jump, i] = up * np.exp(d / Te)
    return rates


def vt_down(T, i):
    """m3/s. Retain Richards molecular extrapolation (Billing matrix unavailable).
    Guerra 2004 Eq.14 form, existing EFEM coefficients, equal jumps 1..5, without the fivefold
    afterglow attenuation. Pintassilgo 2017 Fig.2 is single jump only.
    """
    t = np.cbrt(T)
    mol = 3e-10 * np.exp(-400/t + 886/t**2) * i * np.exp(1.94*(i-1)/t)
    atom = (i >= 7)*1e-16*2.212e4/T**1.426*np.exp(
        -3.210e4/(T**.8147*i) + 2.521e5/(T**1.044*i*i))
    atom += (i >= 9)*1e-16*9.240e4/T**1.635*np.exp(
        -1.823e4/(T**.6984*i) + 9.893e3/(T**.4376*i*i))
    return mol, atom


def linear(c):
    """Bound transitions, Ar efficiency unity, long cylinder A/V=2/R."""
    T = c.Tg
    rates = c.ne * electrons(c.Te)
    i = v[1:]
    mol, atom = vt_down(T, i)
    for jump in range(1, 6):
        h = v[jump:]
        l = h - jump
        down = atom[h-1] * c.atom_scale * c.atoms * c.n2
        if jump == 1:
            down += mol * c.density
        rates[h, l] += down
        rates[l, h] += down * np.exp((E[l]-E[h]) / (K*T))
    rates[i, i-1 if c.cascade else 0] += c.gamma * np.sqrt(8*KB*T/(np.pi*4.652e-26)) / (2*c.R)
    return rates - np.diag(rates.sum(axis=1))


def escape(c, model="A"):
    """One-way final step to D0, rates per molecule in /s.
    Charge all energy removed here to dissociation separately from bound heat.
    """
    gap = 9.75 - E[-1]
    mol, atom = vt_down(c.Tg, 46)
    vt = (mol*c.density + atom*c.atom_scale*c.atoms*c.n2)*np.exp(-gap/(K*c.Tg))
    vv = c.n2*vv_rate(c.Tg, v[1:], 46, model)/(1+(v[1:] == 45))
    vv *= np.exp(np.minimum(np.diff(E)-gap, 0)/(K*c.Tg))
    return vt, vv


def escape_jacobian(p, vv):
    # Donor drops one level, acceptor resets from 45 to zero.
    d = np.zeros((45, 46))
    d[v[:-1], v[1:]] = vv*p[-1]
    d[:, -1] += vv*p[1:]
    J = np.diff(d, axis=0, prepend=0., append=0.)
    J[0] += d.sum(axis=0)
    J[-1] -= d.sum(axis=0)
    return J


def solve(c, model="A", initial=None, open_top=True):
    """Damped Newton, pseudo-transient continuation on the simplex.

    Each exchange transports probability down bond i and up bond j.
    Differentiate both reactants (including identical ones). Replace
    ground-state equation by normalization. Require local flux balance
    even in the tail, not just a small change in mean energy.
    """
    L = linear(c)
    vt, vv = escape(c, model)
    if open_top:
        L[-1, [0, -1]] += [vt, -vt]
    i, j, _, k, r = exchanges(c.Tg, E, model)
    k *= c.n2
    r *= c.n2
    p = np.exp(-E/(K*c.Tg)) if initial is None else np.array(initial, float)
    p /= p.sum()
    damping = 1e3
    for _ in range(180):
        # Jacobian of downward currents through the 45 bonds.
        D = np.zeros((45, 46))
        for col, val in ((i+1, k*p[j]), (j, k*p[i+1]),
                         (i, -r*p[j+1]), (j+1, -r*p[i])):
            np.add.at(D, (i, col), val)
            np.add.at(D, (j, col), -val)
        J = np.diff(D, axis=0, prepend=0., append=0.)
        if open_top:
            J += escape_jacobian(p, vv)
        f = (L.T + .5*J) @ p  # quadratic Euler identity
        J += L.T
        if np.all(abs(f[1:]) < 1e-13 * (abs(J[1:]) @ p) + 1e-80):
            return p
        J -= damping * np.eye(46)
        J[0] = 1
        f[0] = 0
        step = np.linalg.solve(J, -f)
        trial = p + step
        if trial.min() < -1e-12:
            damping = max(1e-6, damping * 4)
            continue
        p = np.maximum(trial, 0)
        p /= p.sum()
        damping *= .4
    raise RuntimeError((c.name, model, damping, p[:4]))


# Tune missing MW Maxwellian Te and DC density to approximate Tv01.
MW = Case("Guerra_MW", 440, 1, 1000, .73, 3e16, .01, .019, 4.5e-4, True)
DC = Case("Guerra_DC", .5*TORR, 1, 340, 3., 2.7e15, .0059, .0075, 4.5e-4, True)
WAVE = Case("Wave3", 2*TORR, .5, 793, .66, 1.817e16, .0005997)


def cases():
    yield MW
    yield DC
    yield Case("Singh100", .03*TORR, 1, 440, 2.2, 1.5e16, .012)
    yield Case("Singh400", .03*TORR, 1, 720, 2.9, 5e16, .016)
    yield Case("Kang", .05*TORR, .2, 540, 3.6, 1e17)
    for x in (.5, .1):
        yield Case("Kimura", .06*TORR, x, 540, 3.6, 1e17)
    # Named mTorr points are below 10 Pa. Add a literal pressure scan.
    for pressure in (10, 30, 60):
        yield Case("scan", pressure, .5, 540, 3.6, 1e17)
    for x in (.9, .5):
        yield Case("500mT", .5*TORR, x, 650, 1., 1e17)
    yield WAVE
    for x, T, Te, ne in product((.5, .9), (650, 800, 900), (.7, 1.), (1e17, 1e18)):
        yield Case("2T", 2*TORR, x, T, Te, ne)
    yield Case("3T", 3*TORR, .5, 900, 1., 1e17)


# V4. The two transported quantities are eV per molecule. A positive
# population vector is realizable iff lo/E7 + hi/E45 <= 1.
BANDS = np.column_stack((E*(v < 8), E*(v >= 8)))


def thermal(T):
    p = np.exp(-E/(K*T))
    return p/p.sum()


# Compact C++ layout. Increasing conditional means, followed by normalized
# row vectors. Linear interpolation preserves both mass and mean exactly.
# Include inverted branches and endpoint deltas for the entire simplex.
def manifold(levels, penalty=0):
    beta = np.r_[np.geomspace(150, .01, 360), 0, -np.geomspace(.01, 150, 128)]
    z = -beta[:, None]*levels - penalty
    p = np.exp(z-z.max(axis=1)[:, None])
    p /= p.sum(axis=1)[:, None]
    p = np.vstack((np.eye(len(levels))[0], p, np.eye(len(levels))[-1]))
    means = p @ levels
    # Drop saturated rows whose means differ only by roundoff.
    keep = np.r_[True, (means[1:-1] > levels[0]+1e-11)
                 & (means[1:-1] < levels[-1]-1e-11), True]
    return means[keep], p[keep]


LOW = manifold(E[:8])
# Weak N quenching allows low-level Treanor curvature to survive.
# Reference curvature hc*omega_ex_e/kTg near 1000 K.
TREANOR = manifold(E[:8], -.021*v[:8]*(v[:8]-1))
HIGH = manifold(E[8:])
# Soft rollover above the plateau to represent rapid multiquantum VT.
TAIL = manifold(E[8:], .012*np.maximum(v[8:]-20, 0)**2)
FULL = manifold(E)
H_AXIS = FULL[1][:, 8:] @ E[8:]


def interpolate(table, mean, anchor=None):
    axis, p = table
    i = np.searchsorted(axis, mean)
    if i == 0 or i == len(axis):
        return p[0 if i == 0 else -1]
    left, right = axis[i-1], axis[i]
    lrow, rrow = p[i-1], p[i]
    # Insert the exact local thermal row in the enclosing interval.
    if anchor is not None and left < anchor[0] < right:
        if mean <= anchor[0]:
            right, rrow = anchor
        else:
            left, lrow = anchor
    x = (mean-left)/(right-left)
    return (1-x)*lrow + x*rrow


def conditional(table, mean, eq, levels):
    if eq.sum() == 0:
        return interpolate(table, mean)
    row = eq/eq.sum()
    return interpolate(table, mean, (row @ levels, row))


def reconstruct(c, lo, hi):
    """Empirical shapes for fixed baths. Only the moment constraints are exact.

    Start with the full thermal distribution carrying the specified high
    energy. A deficit in low energy relative to this reference indicates
    a broad plateau. Hot electrons also deplete v=1 relative to v=0.
    Coefficients are screening estimates from this scan, not independent
    validation. No state-to-state solve or nonlinear inversion in assembly.
    """
    if min(lo, hi) < 0 or lo/E[7]+hi/E[-1] > 1+1e-14:
        raise ValueError("Unrealizable vibrational energies")
    eq = thermal(c.Tg)
    if np.allclose([lo, hi], eq @ BANDS, atol=0, rtol=2e-14):
        return eq
    ref = interpolate((H_AXIS, FULL[1]), hi, (eq @ BANDS[:, 1], eq))
    a = ref[:8].sum()
    mu = hi/ref[8:].sum() if hi else E[8]
    deficit = (ref[:8] @ E[:8]-lo)/max(a, 1e-12)
    drive = (hi-(eq @ BANDS)[1])**2
    drive /= drive + .01**2
    hot = np.clip((c.Te-1)/1.2, 0, 1)
    excess = max(deficit, 0)
    mu += drive*(3*deficit-.20*hot)
    # Reserve enough low mass even for a limiting delta at v=7.
    mu = np.clip(mu, max(E[8], hi/max(1-lo/E[7], 1e-15)), E[-1])
    f = hi/mu
    taper = drive/(1+(excess/.22)**4)
    h = (1-taper)*conditional(HIGH, mu, eq[8:], E[8:]) + taper*interpolate(TAIL, mu)
    ground = drive*(.47*excess/(1+2*excess)
                    + hot*.10*np.exp(-.9*(c.Te-2.2))/(1+(excess/.15)**2))
    excited = max(lo/E[7], (1-f)*(1-ground))
    mean = lo/max(excited, 1e-30)
    mix = drive/(1+(c.atoms/.002)**2)
    low = excited*((1-mix)*conditional(LOW, mean, eq[:8], E[:8])
                   + mix*interpolate(TREANOR, mean))
    low[0] += max(1-f-excited, 0)
    return np.r_[low, f*h]


def sources(c, lo, hi):
    """Bound VV and VT, eV/molecule/s. Positive Q heats the gas.

    Native layout: cache k/(i+1)/(j+1) and r/(i+1)/(j+1) by j-i
    for the Morse ladder, applying the identical-pair factor once.
    Accumulate 45 bond currents. Multiply Q by n2*EV for W/m3.
    To include wall/electron kinetics add p @ (L-L_vt) @ BANDS.
    Open sink adds .5*escape_jacobian(p,vv) @ p projected onto
    BANDS and -vt*p[45]*E45 to the high component only (VT escape).

    J_cut is signed energy entering high levels through bond 7->8.
    Escape, electrons and wall are external terms, outside thermal balance.
    """
    p = reconstruct(c, lo, hi)
    eq = thermal(c.Tg)
    # Subtract the identically zero thermal current before summing.
    i, j, d, k, r = exchanges(c.Tg, E, "A")
    current = c.n2*(k*(p[i+1]*p[j]-eq[i+1]*eq[j])
                    - r*(p[i]*p[j+1]-eq[i]*eq[j+1]))
    up = np.bincount(j, current, minlength=45)-np.bincount(i, current, minlength=45)
    q = current @ d
    dh = up @ np.diff(BANDS[:, 1])
    vt = -(p-eq) @ linear(replace(c, ne=0, gamma=0)) @ BANDS
    return dict(Q_VV=q, J_cut=up[7]*E[8], VV_lo=-q-dh, VV_hi=dh,
                Q_VT_lo=vt[0], Q_VT_hi=vt[1])


def limited_step(state, change):
    """Local assembly guard for a proposed energy increment in eV/N2.

    Apply the returned common multiplier to *all* paired source increments
    (including translational heat). Transport needs the same realizability
    check on shared face fluxes. Never clip individual energy reservoirs.
    """
    cap = E[[7, 45]]
    x = np.asarray(state)/cap
    dx = np.asarray(change)/cap
    mass = np.r_[x, 1-x.sum()]
    delta = np.r_[dx, -dx.sum()]
    losing = delta < 0
    scale = np.clip(np.min(-mass[losing]/delta[losing], initial=1.), 0., 1.)
    # Stay inside the limiting face despite division/multiplication roundoff.
    if scale < 1:
        scale *= 1-8*np.finfo(float).eps
    return np.asarray(state)+scale*np.asarray(change), scale


def metrics(c, p, levels=E):
    return np.array([heat(c, p, levels), levels[1]/K/np.log(p[0]/p[1]),
                     p[4:7].sum(), p[14:25].sum()])


def compare(c):
    p = solve(c)
    lo, hi = p @ BANDS
    tv = vib.temperature(lo+hi)
    q = vib.populations(tv)
    target = metrics(c, p)
    pred = metrics(c, reconstruct(c, lo, hi))
    row = dict(name=c.name, Pa=c.Pa, x=c.x, Tg=c.Tg, Te=c.Te, ne=c.ne,
               atoms=c.atoms, moments=[lo, hi], V3=list(target),
               V2=list(metrics(c, q, IAA)), V4=list(pred),
               Q_V3_BC=[heat(c, solve(c, model), model=model) for model in ("B", "C")])
    if c in (MW, DC):
        row["p_samples"] = list(p[[0, 1, 8, 15, 20, 30, 40, 45]])
    return row


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(value) for k, value in x.items()}
    if isinstance(x, list):
        return [rounded(value) for value in x]
    return float(f"{x:.5g}") if isinstance(x, (float, np.floating)) else x


def summary():
    rows = [compare(c) for c in cases()]
    errors = {m: np.abs([np.array(r[m])/r["V3"]-1 for r in rows]) for m in ("V2", "V4")}
    for r, e2, e4 in zip(rows, errors["V2"], errors["V4"]):
        r["gain_pp"] = list(100*(e2-e4))
    old = replace(MW, Te=.8, atom_scale=.2)
    ablation = [solve(old, open_top=False), solve(old), solve(replace(MW, Te=.8)), solve(MW)]
    return rounded(dict(
        MW_steps=["closed .2 .80", "open .2 .80", "open 1 .80", "open 1 .73"],
        MW_samples=[list(p[[0, 1, 8, 15, 20, 30, 40, 45]]) for p in ablation],
        Fig3="MW approximate p8=.01 p20=.001 p30=.00001. Steps: boundary, atomic multiplier, Te eV.",
        Q_V3_BC="separate legacy, resonant solves in mW/cm3",
        schema="vdf46-v2", units="Pa, K, Te eV, ne m^-3, x=N2/(Ar+N2), atoms=N/N2",
        columns=["Q_VV_mW_cm3", "T01_K", "p_4_6", "p_14_24"],
        convention="V3 open 46, V2 IAA16 at V3 total energy, V4 reconstruction at V3 moments (lo,hi eV). V2/V3/V4 suppressed. gain_pp = 100*(abs(V2/V3-1)-abs(V4/V3-1)).",
        assumptions="Screening inputs. In-sample shape estimates. R=.05 m, gamma=.01 reset except Guerra Pyrex cascade. MW Te and DC ne calibrated to T01. Samples v=0,1,8,15,20,30,40,45.",
        MAPE={m:list(e.mean(axis=0)*100) for m,e in errors.items()}, rows=rows))


if __name__ == "__main__":
    data = summary()
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("},{", "},\n{").encode()
    if len(raw) >= 35000:
        raise ValueError(len(raw))
    OUTPUT.write_bytes(raw)
    print(len(raw), data["MAPE"])
