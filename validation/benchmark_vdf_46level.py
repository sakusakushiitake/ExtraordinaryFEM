"""Offline N2(X) fixed-bath screening, no pooling, dissociation or transport.

E(v)-E(0) = hc v [omega_e - omega_e*x_e (v+1)], benchmark constants in
cm^-1 (cf. Pintassilgo & Guerra 2017 R3 Morse mismatch). No refit to IAA:
max error 1.20 meV through 15. E45 = 9.483 eV, below the ~9.75 eV limit.
Close the ladder at 45. The quadratic extrapolation is not a dissociation fit.

Guerra et al. 2004 p.7 Fig.3 solid: microwave 433 MHz, 50 Td, Tv ~6200 K,
440 Pa, R=19 mm, Tg=1000 K, ne=3e16/m3, [N]/N ~1%. Open circles are
15 ms afterglow. Dashed: DC 20 mA, 115 Td, Tv=4800 K, 0.5 Torr, 7.5 mm,
340 K, [N]/N=0.0059. Filled v18 marker belongs to another DC experiment.
Te isn't specified there. Maxwellian Te and DC ne are screening assumptions.
Use [N]/N as approximate [N]/[N2]. No digitized rate tables are implied.
"""
from dataclasses import dataclass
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
    if model == "B":
        return vib._vv_rate(T, i, j)
    resonant = 8e-21 * (T / 300)**1.5 * i * j
    if model == "C":
        return resonant
    if model != "A":
        raise ValueError(model)
    gamma = .28 * (np.hypot(j - i, 6.) - 6.) * np.cbrt(300 / T)
    return resonant * np.exp(-gamma)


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


def linear(c):
    """Row generator. Richards and Guerra 2019 Eq.24 as in vt_coefficients,
    Ar efficiency unity, extrapolated to 45. Reset to zero or Pyrex cascade
    (Guerra 2004), uniform gas impingement, long cylinder A/V=2/R.
    """
    T = c.Tg
    t = np.cbrt(T)
    rates = c.ne * electrons(c.Te)
    i = v[1:]
    mol = 3e-10 * np.exp(-400/t + 886/t**2) * i * np.exp(1.94*(i-1)/t)
    atom = .2e-16 * 2.212e4/T**1.426 * np.exp(
        -3.210e4/(T**.8147*i) + 2.521e5/(T**1.044*i*i))
    atom[i < 7] = 0
    atom += (i >= 9) * .2e-16 * 9.240e4/T**1.635 * np.exp(
        -1.823e4/(T**.6984*i) + 9.893e3/(T**.4376*i*i))
    for jump in range(1, 6):
        h = v[jump:]
        l = h - jump
        down = atom[h-1] * c.atoms * c.n2
        if jump == 1:
            down += mol * c.density
        rates[h, l] += down
        rates[l, h] += down * np.exp((E[l]-E[h]) / (K*T))
    rates[i, i-1 if c.cascade else 0] += c.gamma * np.sqrt(8*KB*T/(np.pi*4.652e-26)) / (2*c.R)
    return rates - np.diag(rates.sum(axis=1))


def solve(c, model="A", initial=None):
    """Damped Newton, pseudo-transient continuation on the simplex.

    Each exchange transports probability down bond i and up bond j.
    Differentiate both reactants (including identical ones). Replace
    ground-state equation by normalization. Require local flux balance
    even in the tail, not just a small change in mean energy.
    """
    L = linear(c)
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
MW = Case("Guerra_MW", 440, 1, 1000, .8, 3e16, .01, .019, 4.5e-4, True)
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


def compare(c):
    p = solve(c)
    b = solve(c, "B")
    unsuppressed = solve(c, "C")
    tv = vib.temperature(p @ E)
    q = vib.populations(tv)
    t01 = E[1] / K / np.log(p[0]/p[1])
    # Ideal Treanor log p = const - v E1/kT01 + hc omega_ex_e v(v-1)/kTg.
    # Stationary point of that extrapolation, distinct from a real minimum.
    star = .5 + E[1]*c.Tg/(2*14.324/8065.54429*t01)
    minima = np.where((p[1:-1] < p[:-2]) & (p[1:-1] < p[2:]))[0] + 1
    a3, b2 = heat(c, p), heat(c, q, IAA, "B")
    row = dict(name=c.name, Pa=c.Pa, x=c.x, Tg=c.Tg, Te=c.Te, ne=c.ne,
               atoms=c.atoms, Tv_eff=tv, Tv_01=t01, treanor_vstar=star,
               minimum=int(minima[0]) if minima.size else None,
               Q_VV_V3_mW=a3, Q_VV_V3_surrogate_mW=heat(c, b, E, "B"),
               Q_B_on_A=heat(c, p, E, "B"), Q_VV_V2_surrogate_mW=b2,
               Q_C=heat(c, unsuppressed, E, "C"), C_p15=unsuppressed[15],
               Q_VV_V2_suppressed_mW=heat(c, q, IAA), Q_ratio=a3/b2,
               p_15_ratio=p[15]/q[15], A_p15=p[15], B_p15=b[15], B_p45=b[45], A_p45=p[45])
    errors = [abs(b2/a3-1)]
    for label, band in (("p_vge4", slice(4, None)), ("p_4_6", slice(4, 7)),
                        ("p_14_24", slice(14, 25))):
        row[label] = p[band].sum()
        ratio = row[label] / q[band].sum()
        row[label+"_ratio"] = ratio
        errors.append(abs(1/ratio-1))
    row["trigger"] = bool(max(errors) > .1)
    if c in (MW, DC):
        row["p_samples"] = list(p[[0, 1, 8, 15, 20, 30, 40, 45]])
        row["Tv_high"] = (E[24]-E[15])/K/np.log(p[15]/p[24])
    return row


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(value) for k, value in x.items()}
    if isinstance(x, list):
        return [rounded(value) for value in x]
    return float(f"{x:.5g}") if isinstance(x, (float, np.floating)) else x


def summary():
    rows = [compare(c) for c in cases()]
    groups = {"10-60Pa": ["scan"], "2-3Torr": ["2T", "3T", "Wave3"],
              "30-60mTorr": ["Singh100", "Singh400", "Kang", "Kimura"]}
    counts = {}
    for group, labels in groups.items():
        subset = [r for r in rows if r["name"] in labels]
        counts[group] = dict(n=len(subset), triggered=sum(r["trigger"] for r in subset),
                             Q_same_A=sum(int(abs(r["Q_VV_V2_suppressed_mW"] /
                                                  r["Q_VV_V3_mW"] - 1) > .1) for r in subset))
        for key in ("Q", "p_vge4", "p_4_6", "p_14_24"):
            counts[group][key] = sum(int(abs(1/r[key+"_ratio"]-1) > .1) for r in subset)
    verdict = {g: count["triggered"] > 0 for g, count in counts.items()}
    return rounded(dict(
        schema="vdf46-v1", units="Q in mW/cm3, T in K except Te eV, ne m^-3, x=N2/(Ar+N2), atoms=N/N2",
        convention="A=Fig1 approximation B=Phase3A C=A without mismatch. V3 A/B/C separately solved. Both V2 at mean energy of A. Q_B_on_A holds p fixed. Ratios A/V2 (Q uses B V2). Bands inclusive, V2 zero above 15. treanor_vstar ideal, minimum observed.",
        assumptions="Screening inputs, not experimental fits. Default N/N2=.01, R_eff=.05 m, gamma=.01 reset. Guerra Pyrex cascade, MW Te and DC ne calibrated to Tv01. Closed upper boundary may trap population.",
        Guerra="Fig3 samples v=0,1,8,15,20,30,40,45. FIGURE-READ MW solid ~1e-2 at 8, ~1e-3 at 20, ~1e-5 at 30. Open afterglow points ~1e-2 near 8. DC dashed ~1e-3 at 35. Model overpopulates high tail. Filled marker different discharge.",
        Wave3="ar_n2_wave3_validation.json 2T_50N2_vv1: rounded 793 K peak, mean 712.3 K, Tv 6972 K. 19.27 W spatial total cannot be equated to uniform local heating.",
        gate="Any abs(V2/V3-1)>0.1 for Q or three bands, any case in group. Q_same_A separately counts heating errors holding rates fixed.",
        phase4=verdict, exceedances=counts, rows=rows))


if __name__ == "__main__":
    data = summary()
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("},{", "},\n{").encode()
    if len(raw) >= 30000:
        raise ValueError(len(raw))
    OUTPUT.write_bytes(raw)
    print(len(raw), data["phase4"])
