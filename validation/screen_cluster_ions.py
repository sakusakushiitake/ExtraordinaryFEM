"""Phase 3B reduced N3+/N4+ cluster-ion screening (design 2026-12-22 Sec. 7 -> Phase 4 gate).

Usage::

    python validation/screen_cluster_ions.py            # 2D solves + 0D sweep -> JSON
    python validation/screen_cluster_ions.py --no-2d    # 0D only (uses built-in 2 Torr reference)

Two layers, both post-processing only (EFEM transport is untouched):

1. A 0D reaction-budget model compiled with ``extraordinaryfem.chem_model``
   (``Chemistry``/``Species``/``Reaction``), so element (Ar, N) and charge
   conservation of every screening reaction is enforced by the native
   compiler. Backgrounds (Ar, N2, N, N2(A), N2(a'), Ar+, N+, ne, Te, Tg) are
   frozen; N3+ and N4+ are solved at steady state from the native source and
   Jacobian, which are exact because every cluster event is first order in
   N3+ or N4+. EFEM's 3-ion solver carries all molecular-N charge as N2+, so
   the EFEM N2+ density is treated as the lumped charge
   n(N2+) + n(N3+) + n(N4+) and partitioned (charge conserving, ne frozen).
2. Post-solve 2D field screening: converged Wave 3 full-stack EFEM solves are
   screened node by node with the same 0D model and volume-integrated. The
   cluster wall-loss frequency is anchored to the 2D solve
   (wall_ions_s / ion inventory) and mass-scaled with a Bohm/diffusion
   interpolation; the purely analytic frequency is kept as a bracket.

Closed forms (used for vectorised brackets and checked against the native
evaluation to round-off; M = n_N2 + xi_Ar n_Ar)::

    n3 = n2 (k23 nA + k52 nN M) / (k24 nN + a3 ne + nu3)
    n4 = (k3 n2 nN2 M + b4 (k41 nA na' + k42 na'^2) [+ k22 nA^2]) / (kb M + a4 ne + nu4 + k28 nN)

Nothing is fitted. Rate constants were checked against the reference PDFs
(Thorsteinsson & Gudmundsson 2009 Tables 2/5, Boehringer & Arnold 1982,
Guerra et al. 2004 Table 5); see RATES and the JSON ``rates`` block.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
import time
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from extraordinaryfem.chem_model import Chemistry, Reaction, Species  # noqa: E402

HERE = ROOT/"validation"
OUT = HERE/"cluster_ion_screening_summary.json"
SCRATCH = ROOT/"runs"/"cluster_screen"
SCHEMA = "arn2-cluster-screen-v1"
MAX_BYTES = 38000

KB = 1.380649e-23
QE = 1.602176634e-19
AMU = 1.66053906660e-27
K_PER_EV = QE/KB                 # 11604.518 K/eV
TE300_EV = 300./K_PER_EV         # 300 K expressed in eV (reference for (300/Te)^0.5 laws)
MASS = {"Ar_plus": 39.948, "N_plus": 14.0067, "N2_plus": 28.0134, "N3_plus": 42.0201, "N4_plus": 56.0268}
BOHM_N3 = math.sqrt(28./42.)     # Bohm wall-flux factor for N3+ relative to N2+ (design Sec. 7)
SINGH_TABLE2_N3_N2 = (0.05, 0.08)
THRESHOLDS = (0.05, 0.10)
J1_2405 = 0.5191                 # J1(2.405)
SIGMA_ION = 1.0e-18              # m^2, ion-neutral momentum transfer (assumed, all ions)

# --------------------------------------------------------------------------- rates (SI)
RATES = {
    "k23": (5.5e-17, "m3/s", "N2(A)+N2+ -> N+N3+", "Thorsteinsson2009 Table 2 R23 (task label R28); Bowers 1974"),
    "k24": (6.6e-17, "m3/s", "N+N3+ -> N2(A)+N2+", "Thorsteinsson2009 Table 2 R24"),
    "k52": (9.0e-42, "m6/s*exp(400/Tg)", "N2+N+N2+ -> N2+N3+", "Thorsteinsson2009 Table 5 R52"),
    "alpha3": (2.0e-13, "m3/s*(300/TeK)^0.5", "e+N3+ -> N2+N", "Thorsteinsson2009 R19 = 3.22e-14 Te[eV]^-0.5"),
    "alpha4": (2.0e-12, "m3/s*(300/TeK)^0.5", "e+N4+ -> 2N2", "Guerra2004 C50; Thorsteinsson R20 = 3.20e-13 Te[eV]^-0.5"),
    "alpha2": (4.8e-13, "m3/s*(300/TeK)^0.5", "e+N2+ -> 2N", "Guerra2004 C49 (EFEM native 1e-13*(0.5/Te)^0.5 is 8% lower)"),
    "k41": (1.0e-17, "m3/s", "N2(A)+N2(a') -> N4+ +e (b4) | N2+ +N2+e (1-b4)", "Guerra2004 C41 (b4=0.5 there)"),
    "k42": (5.0e-17, "m3/s", "2N2(a') -> N4+ +e (b4) | N2+ +N2+e (1-b4)", "Guerra2004 C42"),
    "k28": (1.0e-17, "m3/s", "N+N4+ -> 2N2+N+", "Thorsteinsson2009 Table 2 R28"),
    "k22": (1.0e-19, "m3/s", "2N2(A) -> N4+ +e (upper limit, worst case only)", "Thorsteinsson2009 Table 2 R22"),
}
R = {k: v[0] for k, v in RATES.items()}

K3_LAWS = {
    "bohringer_T1.64": "6.8e-41(300/T)^1.64 m6/s; Boehringer1982 measured 45-400 K (= Guerra C52); continued above 400 K",
    "headley_T3.8_matched400": "Boehringer below 400 K; k(400)(400/T)^3.8 above",
    "cap400": "Boehringer below 400 K; constant k(400) above",
    "headley_original": "4.5e-41(300/T)^3.8 m6/s; Headley et al. as quoted by Boehringer1982 p.5535, measured 365-530 K",
    "guthrie_R51": "1.7e-41(300/T)^2.1 m6/s; Thorsteinsson2009 Table 5 R51 (Guthrie 1991), extra reference",
}
BREAKUP_LAWS = {
    "guerra_C51": "2.1e-22 exp(Tg/121) m3/s; Guerra2004 C51 (Gordiets 1995 model fit, no measured range stated)",
    "thorsteinsson_R29": "8.67e-23 (300/Tg)^-6.45 exp(900/Tg) m3/s; Thorsteinsson2009 R29 (Gordiets 1995/Tatarova 2005)",
}
XI_AR = (0.0, 0.1, 0.3, 1.0)
B4 = (0.5, 0.9, 1.0)
WALL_MODELS = ("anchored_2d", "analytic")


@dataclass(frozen=True)
class Knobs:
    k3_law: str = "bohringer_T1.64"
    xi_ar: float = 0.3          # unknown Ar third-body efficiency (also applied to breakup, detailed balance)
    b4: float = 0.5             # N4+ branching of C41/C42 (Guerra 2004 used 0.5)
    breakup: str = "guerra_C51"
    r22: bool = False           # Thorsteinsson R22 upper-limit channel

    def __post_init__(self):
        if self.k3_law not in K3_LAWS or self.breakup not in BREAKUP_LAWS:
            raise ValueError(f"unknown law in {self}")
        if not (0. <= self.b4 <= 1.) or self.xi_ar < 0:
            raise ValueError(f"invalid knob values {self}")


NOMINAL = Knobs()
FACTORIAL = [Knobs(k, x, b, br, True) for k, x, b, br in product(K3_LAWS, XI_AR, B4, BREAKUP_LAWS)]


def k3n(Tg, law="bohringer_T1.64"):
    """Three-body N2+ + N2 + M -> N4+ + M coefficient (m6/s)."""
    T = np.asarray(Tg, float)
    boh = 6.8e-41*(300./T)**1.64
    k400 = 6.8e-41*(300./400.)**1.64
    if law == "bohringer_T1.64":
        return boh
    if law == "headley_T3.8_matched400":
        return np.where(T <= 400., boh, k400*(400./T)**3.8)
    if law == "cap400":
        return np.where(T <= 400., boh, k400)
    if law == "headley_original":
        return 4.5e-41*(300./T)**3.8
    if law == "guthrie_R51":
        return 1.7e-41*(300./T)**2.1
    raise ValueError(law)


def k3n_params(Tg, law):
    """(prefactor, exponent, reference K) reproducing k3n exactly in the native rate law."""
    if law == "bohringer_T1.64" or (law in ("headley_T3.8_matched400", "cap400") and Tg <= 400.):
        return 6.8e-41, -1.64, 300.
    k400 = 6.8e-41*(300./400.)**1.64
    return {"headley_T3.8_matched400": (k400, -3.8, 400.), "cap400": (k400, 0., 300.),
            "headley_original": (4.5e-41, -3.8, 300.), "guthrie_R51": (1.7e-41, -2.1, 300.)}[law]


def k_breakup(Tg, law="guerra_C51"):
    """Collisional N4+ + M -> N2+ + N2 + M breakup coefficient (m3/s)."""
    T = np.asarray(Tg, float)
    if law == "guerra_C51":
        return 2.1e-22*np.exp(T/121.)
    if law == "thorsteinsson_R29":
        return 8.67e-23*(300./T)**-6.45*np.exp(900./T)
    raise ValueError(law)


def breakup_params(Tg, law):
    """(prefactor, exponent, reference, activation eV). exp(+T/121) is not Arrhenius-representable,
    so C51 is frozen at the local Tg; R29 is native: (T/300)^6.45 exp(-(-900 K)/T)."""
    if law == "guerra_C51":
        return float(k_breakup(Tg, law)), 0., 300., 0.
    return 8.67e-23, 6.45, 300., -900./K_PER_EV


def alpha(Te_eV, a300):
    return a300*np.sqrt(TE300_EV/np.asarray(Te_eV, float))


def wall_frequency(mass_amu, *, R, L, n_gas, Tg, Te):
    """Ion wall-loss frequency (1/s) of a finite cylinder: low-pressure Bohm loss with Godyak h-factors,
    2 uB (R^2 hL + R L hR)/(R^2 L) (Thorsteinsson R61-R64 form), in series with ambipolar diffusion
    Da/Lambda^2 (1/nu = 1/nu_Bohm + 1/nu_diff). Same sigma for every ion -> nu ~ m^-1/2 in both limits."""
    m = np.asarray(mass_amu, float)*AMU
    n_gas, Tg, Te = (np.asarray(x, float) for x in (n_gas, Tg, Te))
    lam = 1./(n_gas*SIGMA_ION)
    uB = np.sqrt(QE*Te/m)
    hL = .86/np.sqrt(3.+L/(2.*lam))
    hR = .80/np.sqrt(4.+R/lam)
    bohm = 2.*uB*(R*R*hL+R*L*hR)/(R*R*L)
    vth = np.sqrt(8.*KB*Tg/(math.pi*m))
    Di = KB*Tg*lam/(m*vth)
    Da = Di*(1.+Te*K_PER_EV/Tg)
    diff = Da*((2.405/R)**2+(math.pi/L)**2)
    return 1./(1./bohm+1./diff)


# --------------------------------------------------------------------------- chem_model network
BACKGROUND = ("Ar", "N2", "N", "N2_A", "N2_ap", "Ar_plus", "N_plus")
STATE_KEYS = BACKGROUND+("N2_plus", "ne", "Te", "Tg")


def species():
    n = lambda k: {"N": k}
    return [Species(id="e", charge=-1),
            Species(id="Ar", composition={"Ar": 1}), Species(id="N", composition=n(1)),
            Species(id="N2", composition=n(2)), Species(id="N2_A", composition=n(2), display_name="N2(A)"),
            Species(id="N2_ap", composition=n(2), display_name="N2(a')"),
            Species(id="Ar_plus", composition={"Ar": 1}, charge=1), Species(id="N_plus", composition=n(1), charge=1),
            Species(id="N2_plus", composition=n(2), charge=1), Species(id="N3_plus", composition=n(3), charge=1),
            Species(id="N4_plus", composition=n(4), charge=1)]


def build_chemistry(Tg, knobs=NOMINAL, nu3=0., nu4=0.):
    """Screening network at gas temperature Tg (K). nu3/nu4 are wall-loss frequencies (1/s)."""
    M = {"N2": 1.}|({"Ar": float(knobs.xi_ar)} if knobs.xi_ar else {})
    e_law = dict(temperature="electron", exponent=-.5, reference=TE300_EV)
    k3, n3, t3 = k3n_params(float(Tg), knobs.k3_law)
    kb, nb, tb, eb = breakup_params(float(Tg), knobs.breakup)

    def rx(id, lhs, rhs, k, src, **kw):
        return Reaction(id=id, reactants=lhs, products=rhs, prefactor=float(k), source=src, **kw)

    reactions = [
        rx("N3_form_R23", {"N2_A": 1, "N2_plus": 1}, {"N": 1, "N3_plus": 1}, R["k23"], RATES["k23"][3]),
        rx("N3_rev_R24", {"N": 1, "N3_plus": 1}, {"N2_A": 1, "N2_plus": 1}, R["k24"], RATES["k24"][3]),
        rx("N3_form_R52", {"N2_plus": 1, "N": 1}, {"N3_plus": 1}, R["k52"], RATES["k52"][3],
           third_body=M, activation_ev=-400./K_PER_EV),
        rx("N3_dr", {"N3_plus": 1, "e": 1}, {"N2": 1, "N": 1}, R["alpha3"], RATES["alpha3"][3], **e_law),
        rx("N3_wall", {"N3_plus": 1, "e": 1}, {"N2": 1, "N": 1}, nu3, "Bohm/diffusion wall loss proxy",
           orders={"N3_plus": 1}),
        rx("N4_assoc", {"N2_plus": 1, "N2": 1}, {"N4_plus": 1}, k3, K3_LAWS[knobs.k3_law],
           third_body=M, exponent=n3, reference=t3),
        rx("N4_breakup", {"N4_plus": 1}, {"N2_plus": 1, "N2": 1}, kb, BREAKUP_LAWS[knobs.breakup],
           third_body=M, exponent=nb, reference=tb, activation_ev=eb),
        rx("AI_C41_N4", {"N2_A": 1, "N2_ap": 1}, {"N4_plus": 1, "e": 1}, knobs.b4*R["k41"], RATES["k41"][3]),
        rx("AI_C41_N2p", {"N2_A": 1, "N2_ap": 1}, {"N2_plus": 1, "N2": 1, "e": 1}, (1-knobs.b4)*R["k41"],
           RATES["k41"][3]),
        rx("AI_C42_N4", {"N2_ap": 2}, {"N4_plus": 1, "e": 1}, knobs.b4*R["k42"], RATES["k42"][3]),
        rx("AI_C42_N2p", {"N2_ap": 2}, {"N2_plus": 1, "N2": 1, "e": 1}, (1-knobs.b4)*R["k42"], RATES["k42"][3]),
        rx("AI_R22_N4", {"N2_A": 2}, {"N4_plus": 1, "e": 1}, R["k22"] if knobs.r22 else 0., RATES["k22"][3]),
        rx("N4_N_R28", {"N": 1, "N4_plus": 1}, {"N2": 2, "N_plus": 1}, R["k28"], RATES["k28"][3]),
        rx("N4_dr", {"N4_plus": 1, "e": 1}, {"N2": 2}, R["alpha4"], RATES["alpha4"][3], **e_law),
        rx("N4_wall", {"N4_plus": 1, "e": 1}, {"N2": 2}, nu4, "Bohm/diffusion wall loss proxy",
           orders={"N4_plus": 1}),
        rx("N2p_dr_C49", {"N2_plus": 1, "e": 1}, {"N": 2}, R["alpha2"], RATES["alpha2"][3], **e_law),
    ]
    return Chemistry(elements={"Ar": 39.948, "N": 14.0067}, species=species(), reactions=reactions)


def solve_native(state, knobs=NOMINAL, nu3=0., nu4=0., partition=True, compiled=None):
    """Steady-state N3+/N4+ from the compiled chem_model network (scalar state dict)."""
    chem = compiled or build_chemistry(state["Tg"], knobs, nu3, nu4).compile()
    gas = chem.gas
    n = len(gas)
    i3, i4 = gas.index("N3_plus"), gas.index("N4_plus")
    base = {k: max(float(state[k]), 0.) for k in BACKGROUND}|{"e": max(float(state["ne"]), 0.)}

    def linear(n2):
        out = chem.evaluate(base|{"N2_plus": n2}, Tg=float(state["Tg"]), Te=float(state["Te"]))
        J, s = out["jacobian"], out["source"]
        A = np.array([[J[i3*n+i3], J[i3*n+i4]], [J[i4*n+i3], J[i4*n+i4]]])
        return np.linalg.solve(A, -np.array([s[i3], s[i4]]))

    L = max(float(state["N2_plus"]), 0.)
    x0 = linear(0.)
    g = (linear(L)-x0)/L if L > 0 else np.zeros(2)
    n2 = max((L-x0.sum())/(1.+g.sum()), 0.) if partition else L
    x = x0+g*n2
    if partition:
        # Associative ionization alone exceeding the lumped charge: frozen-ne limit, all charge as N4+.
        x[1] = min(x[1], L)
    rates = chem.evaluate(base|{"N2_plus": n2, "N3_plus": x[0], "N4_plus": x[1]},
                          Tg=float(state["Tg"]), Te=float(state["Te"]))
    src = dict(zip(gas, rates["source"]))
    return dict(N2_plus=n2, N3_plus=float(x[0]), N4_plus=float(x[1]), residual=(src["N3_plus"], src["N4_plus"]),
                rates=dict(zip(chem.reactions, rates["rates"])))


def solve_analytic(state, knobs=NOMINAL, nu3=0., nu4=0., partition=True):
    """Vectorised closed form of solve_native (arrays or scalars)."""
    g = {k: np.maximum(np.asarray(state[k], float), 0.) for k in STATE_KEYS}
    Tg, Te, ne, N, N2, nA, na = g["Tg"], g["Te"], g["ne"], g["N"], g["N2"], g["N2_A"], g["N2_ap"]
    M = N2+knobs.xi_ar*g["Ar"]
    a3 = (R["k23"]*nA+R["k52"]*np.exp(400./Tg)*N*M)/(R["k24"]*N+alpha(Te, R["alpha3"])*ne+nu3)
    l4 = k_breakup(Tg, knobs.breakup)*M+alpha(Te, R["alpha4"])*ne+nu4+R["k28"]*N
    a4 = k3n(Tg, knobs.k3_law)*N2*M/l4
    c4 = (knobs.b4*(R["k41"]*nA*na+R["k42"]*na*na)+(R["k22"]*nA*nA if knobs.r22 else 0.))/l4
    L = g["N2_plus"]
    if not partition:
        return L, a3*L, c4+a4*L
    n2 = np.maximum((L-c4)/(1.+a3+a4), 0.)
    # If associative ionization alone exceeds the lumped molecular charge (frozen ne), cap N4+ at it.
    return n2, a3*n2, np.minimum(c4+a4*n2, L)


def ai_rate(state, knobs=NOMINAL):
    """Total N2(A)/N2(a') associative ionization (all branches), events/m3/s."""
    nA, na = (np.maximum(np.asarray(state[k], float), 0.) for k in ("N2_A", "N2_ap"))
    return R["k41"]*nA*na+R["k42"]*na*na+(R["k22"]*nA*nA if knobs.r22 else 0.)


# --------------------------------------------------------------------------- metrics
def metrics(state, n2, n3, n4, *, R_ion, weights=1., knobs=NOMINAL):
    """Phase 4 trigger metrics. Integrals are weighted sums (volumes for 2D fields, 1 for 0D).
    R_ion is the baseline (3-ion EFEM) ionization rate in the same units (events/s or events/m3/s);
    associative ionization absent from EFEM is added to it: R_ion_total = R_ion + AI."""
    I = lambda x: float(np.sum(weights*np.asarray(x, float)))
    R_ai = I(ai_rate(state, knobs))
    R_ion = R_ion+R_ai
    ne = np.maximum(np.asarray(state["ne"], float), 0.)
    Te = np.asarray(state["Te"], float)
    L = np.maximum(np.asarray(state["N2_plus"], float), 0.)
    a2 = alpha(Te, R["alpha2"])
    Ine, In2, In3, In4, IL = I(ne), I(n2), I(n3), I(n4), I(L)
    IAr, IN = I(np.maximum(state["Ar_plus"], 0.)), I(np.maximum(state["N_plus"], 0.))
    rs3 = I(ne*(alpha(Te, R["alpha3"])-a2)*n3)/R_ion
    rs4 = I(ne*(alpha(Te, R["alpha4"])-a2)*n4)/R_ion
    sm = {k: math.sqrt(v) for k, v in MASS.items()}
    mass_base = IAr*sm["Ar_plus"]+IN*sm["N_plus"]+IL*sm["N2_plus"]
    num_new = IAr/sm["Ar_plus"]+IN/sm["N_plus"]+In2/sm["N2_plus"]+In3/sm["N3_plus"]+In4/sm["N4_plus"]
    fs3 = In3*(sm["N3_plus"]-sm["N2_plus"])/mass_base if mass_base > 0 else 0.
    fs4 = In4*(sm["N4_plus"]-sm["N2_plus"])/mass_base if mass_base > 0 else 0.
    ratio = In3/In2 if In2 > 0 else None
    return dict(
        n3_ne=In3/Ine, n4_ne=In4/Ine, n3_n2=ratio, n3_n2_flux=ratio*BOHM_N3 if ratio is not None else None,
        n4_n2=In4/In2 if In2 > 0 else None,
        rs3=rs3, rs4=rs4, recomb_sink_shift=rs3+rs4, fs3=fs3, fs4=fs4, wafer_flux_shift=fs3+fs4,
        cluster_flux_frac=(In3/sm["N3_plus"]+In4/sm["N4_plus"])/num_new if num_new > 0 else 0.,
        ai_ion_frac=R_ai/R_ion if math.isfinite(R_ion) else None, n2_depleted=bool(In2 <= 0 < IL))


def trigger_scores(m):
    """Per-ion trigger score = max(|n_i/ne|, |recomb shift_i|, |mass-weighted wafer flux shift_i|)."""
    return dict(N3=max(abs(m["n3_ne"]), abs(m["rs3"]), abs(m["fs3"])),
                N4=max(abs(m["n4_ne"]), abs(m["rs4"]), abs(m["fs4"])))


def decide(nominal, worst, thresholds=THRESHOLDS):
    """Go/No-Go rule: trigger if nominal >= upper threshold, or nominal >= lower AND worst-case >= upper."""
    lo, hi = thresholds
    flags = {f"nominal_gt_{int(lo*100)}pct": nominal > lo, f"nominal_gt_{int(hi*100)}pct": nominal > hi,
             f"worst_gt_{int(lo*100)}pct": worst > lo, f"worst_gt_{int(hi*100)}pct": worst > hi}
    trigger = bool(nominal > hi or (nominal > lo and worst > hi))
    status = "GO" if trigger else ("WATCH" if worst > lo else "NO-GO")
    return trigger, status, flags


def ion_rate_0d(state, nu_ions):
    """Baseline (3-ion, lumped N2+) total ionization = total ion loss at steady state, events/m3/s."""
    ne = float(state["ne"])
    return (sum(float(state[k])*nu_ions[k] for k in ("Ar_plus", "N_plus", "N2_plus"))
            + float(alpha(state["Te"], R["alpha2"]))*float(state["N2_plus"])*ne)


# --------------------------------------------------------------------------- formatting helpers
def sig(x, n=3):
    if x is None or isinstance(x, (bool, str)):
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if not math.isfinite(x):
        return None
    return 0.0 if x == 0 else float(f"{x:.{n}g}")


def tree(obj, n=3):
    if isinstance(obj, dict):
        return {k: tree(v, n) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [tree(v, n) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    return sig(obj, n)


KEEP = ("n3_ne", "n4_ne", "n3_n2", "n3_n2_flux", "n4_n2", "recomb_sink_shift", "wafer_flux_shift",
        "cluster_flux_frac", "ai_ion_frac")


K3_SHORT = dict(zip(K3_LAWS, "abcde"))
KB_SHORT = {"guerra_C51": "C51", "thorsteinsson_R29": "R29"}
LEGEND = dict(
    k3=K3_SHORT, kb=KB_SHORT,
    oat_n4_ne="volume N4+/ne, anchored wall, one knob varied from nominal: k3=[a..e], xi=XI_AR, b4=[0]+B4, "
              "kb=[C51,R29], r22=on; wall_analytic=[N3+/ne, N4+/ne, N3+/N2+] with the analytic wall frequency",
    worst="per ion: score, n_i/ne, recomb shift_i, wafer flux shift_i, 'wall/agg/k3/xi/b4/kb'")


def compact(m, keys=KEEP, score=True):
    return {k: m[k] for k in keys}|({"score": trigger_scores(m)} if score else {})


# --------------------------------------------------------------------------- 2D EFEM cases
def full_stack():
    from extraordinaryfem.network import ar_n2_mechanism
    return dict(size=.006, vibration_model="transport", n2_predissociation="iaa_full",
                n2_plus_closure="two_group", vib_ct_v4_rate=1.0e-16, ar_resonance_model="two_state",
                n_excited_model="state_resolved", vv_heating=True, gas_heat=True,
                mechanism=ar_n2_mechanism(fix_n_plus=True, ar_resonance=True, n_excited=True))


HP = dict(max_iterations=800, relaxation=.25)
CASES = (
    [dict(regime="4_8Pa", group="singh_2000", label=f"singh_30mT_N2_{w}Wabs", builder="singh",
          params=dict(pressure_mTorr=30., gas={"N2": 1.}, power_W=float(w), wall_n_recombination=.20))
     for w in (100, 200, 400)]
    + [dict(regime="4_8Pa", group="kang_2011", label=f"kang_50mT_{n}N2", template="kang_2011",
            params={"pressure": "50 mTorr", "gas": {"Ar": 1-n/100, "N2": n/100}, "wall_n_recombination": .10})
       for n in (5, 20, 50)]
    + [dict(regime="4_8Pa", group="kimura_prx", label=f"kimura_60mT_Ar{a}_200W", template="kang_2011",
            params={"pressure": "60 mTorr", "gas": {"Ar": a/100, "N2": 1-a/100}, "microwave_power": 200.,
                    "wall_n_recombination": .05})
       for a in (50, 70, 90)]
    + [dict(regime="10_60Pa", group="scan_10_60Pa", label="scan_10Pa_50N2", template="kang_2011",
            params={"pressure": "75 mTorr", "gas": {"Ar": .5, "N2": .5}}),
       dict(regime="10_60Pa", group="scan_10_60Pa", label="scan_30Pa_50N2", template="kang_2011",
            params={"pressure": "225 mTorr", "gas": {"Ar": .5, "N2": .5}}|HP),
       dict(regime="10_60Pa", group="scan_10_60Pa", label="scan_60Pa_50N2", template="kang_2011",
            params={"pressure": "450 mTorr", "gas": {"Ar": .5, "N2": .5}}|HP),
       dict(regime="10_60Pa", group="scan_10_60Pa", label="scan_60Pa_90N2", template="kang_2011",
            params={"pressure": "450 mTorr", "gas": {"Ar": .1, "N2": .9}}|HP)]
    + [dict(regime="bridge_67Pa", group="hp_500mT", label=f"500mT_Ar{a}", template="kang_2011",
            params={"pressure": "500 mTorr", "gas": {"Ar": a/100, "N2": 1-a/100}}|HP) for a in (10, 50, 90)]
    + [dict(regime="2_3Torr", group="hp_2T", label="2000mT_N2_50", template="kang_2011",
            params={"pressure": "2000 mTorr", "gas": {"Ar": .5, "N2": .5}}|HP),
       dict(regime="2_3Torr", group="hp_3T", label="3000mT_N2_50", template="kang_2011", seed="2000mT_N2_50",
            params={"pressure": "3000 mTorr", "gas": {"Ar": .5, "N2": .5}}|HP,
            retry=dict(max_iterations=2500, relaxation=.15))]
)
PROBES = {"singh": None, "kang_2011": (0.0, 0.025)}


def make_project(case, extra=None):
    from extraordinaryfem import Project
    from validation import ar_n2_kinetics_benchmark as bench
    params = full_stack()|case["params"]|(extra or {})
    if case.get("builder") == "singh":
        return bench.build_singh_2000_model(**params)
    return Project.from_template(case["template"]).set_parameters(**params)


def probe_point(case):
    from validation import ar_n2_kinetics_benchmark as bench
    return bench.SINGH_PROBE if case.get("builder") == "singh" else PROBES["kang_2011"]


def solve_case(case, solved):
    t0 = time.perf_counter()
    info = dict(attempts=[])
    r = None
    try:
        r = make_project(case).solve()
        info["attempts"].append(dict(converged=bool(r.convergence["converged"]),
                                     iterations=int(r.convergence["iterations"])))
        if not r.convergence["converged"] and case.get("retry"):
            seed = solved.get(case.get("seed"))
            p = make_project(case, case["retry"])
            r2 = p.solve(initial=seed) if seed is not None else p.solve()
            info["attempts"].append(dict(converged=bool(r2.convergence["converged"]),
                                         iterations=int(r2.convergence["iterations"]),
                                         seeded=seed is not None)|case["retry"])
            r = r2
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        info["error"] = str(exc)[:200]
    info["seconds"] = time.perf_counter()-t0
    return r, info


def field_state(r):
    nodes = r.mesh.kernel.gas_nodes
    vol = np.asarray(r.mesh.kernel.volumes, float)
    st = {k: np.asarray(r.nodes[k], float)[nodes] for k in BACKGROUND+("N2_plus", "Te", "Tg")}
    st["ne"] = np.asarray(r.nodes["ne"], float)[nodes]
    pts = np.asarray(r.mesh.points, float)[nodes]
    return st, vol, pts


def wall_setup(r, st, vol):
    """2D-anchored and analytic cluster wall-loss frequencies."""
    g = r.model.geometry
    Rr, Lz = float(g.radius), float(g.gap)
    V = vol.sum()
    ngas = float(vol@(st["Ar"]+st["N2"]+st["N"])/V)
    Tg = float(vol@st["Tg"]/V)
    Te = float(vol@(st["ne"]*st["Te"])/max(vol@st["ne"], 1e-300))
    model = {k: float(wall_frequency(MASS[k], R=Rr, L=Lz, n_gas=ngas, Tg=Tg, Te=Te)) for k in MASS}
    inv = {k: float(vol@np.maximum(st[k], 0.)) for k in ("Ar_plus", "N_plus", "N2_plus")}
    nu_eff = float(r.stats["wall_ions_s"])/sum(inv.values())
    mean_model = sum(inv[k]*model[k] for k in inv)/sum(inv.values())
    anchor = nu_eff/mean_model
    return dict(R=Rr, L=Lz, ngas=ngas, Tg=Tg, Te=Te, nu_eff_2d=nu_eff, anchor=anchor, model=model,
                nu={"anchored_2d": (anchor*model["N3_plus"], anchor*model["N4_plus"]),
                    "analytic": (model["N3_plus"], model["N4_plus"])})


def screen_field(case, r, info):
    st, vol, pts = field_state(r)
    s = r.stats
    wall = wall_setup(r, st, vol)
    R_ion = float(s["production_s"])
    g = r.model.geometry
    zmin = pts[:, 1].min()
    wafer_r = float(getattr(g, "wafer_radius", g.radius) or g.radius)
    wmask = (pts[:, 1] <= zmin+.1*float(g.gap)) & (pts[:, 0] <= wafer_r)
    aggs = {"volume": np.ones(len(vol), bool), "wafer": wmask}

    def agg_metrics(knobs, wall_model, n=None):
        nu3, nu4 = wall["nu"][wall_model]
        n2, n3, n4 = n if n is not None else solve_analytic(st, knobs, nu3, nu4)
        out = {}
        for name, mask in aggs.items():
            w = vol*mask
            # The recombination sink is a global budget: only the volume integral is scored for it
            # (wafer plane: densities and flux composition only, R_ion -> inf).
            out[name] = metrics(st, n2, n3, n4, R_ion=R_ion if name == "volume" else math.inf,
                                weights=w, knobs=knobs)
        return out

    # Nominal: native chem_model at every gas node, cross-checked against the closed form.
    nu3, nu4 = wall["nu"]["anchored_2d"]
    native = np.zeros((3, len(vol)))
    for i in range(len(vol)):
        x = solve_native({k: st[k][i] for k in STATE_KEYS}, NOMINAL, nu3, nu4)
        native[:, i] = x["N2_plus"], x["N3_plus"], x["N4_plus"]
    closed = np.array(solve_analytic(st, NOMINAL, nu3, nu4))
    scale = np.maximum(np.abs(native), 1e-30*np.max(st["ne"]))
    chem_dev = float(np.max(np.abs(native-closed)[:, st["ne"] > 0]/scale[:, st["ne"] > 0]))
    nominal = agg_metrics(NOMINAL, "anchored_2d", tuple(native))

    # Worst case: full factorial (k3 law x xi_Ar x b4 x breakup, R22 on) x wall model x aggregation.
    worst = {"N3": (-1., None), "N4": (-1., None)}
    for knobs, wm in product(FACTORIAL, WALL_MODELS):
        res = agg_metrics(knobs, wm)
        for name, m in res.items():
            sc = trigger_scores(m)
            for ion in worst:
                if sc[ion] > worst[ion][0]:
                    worst[ion] = (sc[ion], dict(knobs=asdict(knobs), wall=wm, agg=name, m=m))
    # Re-solve the N4 worst combination natively at all nodes (consistency check).
    wk = Knobs(**worst["N4"][1]["knobs"])
    w3, w4 = wall["nu"][worst["N4"][1]["wall"]]
    nat = [solve_native({k: st[k][i] for k in STATE_KEYS}, wk, w3, w4, compiled=None)["N4_plus"]
           for i in range(0, len(vol), max(1, len(vol)//40))]
    clo = solve_analytic(st, wk, w3, w4)[2][::max(1, len(vol)//40)]
    chem_dev = max(chem_dev, float(np.max(np.abs(np.array(nat)-clo)/np.maximum(np.abs(clo), 1e-30))))

    # One-at-a-time sensitivity of N4+/ne and N3+/ne (volume, anchored wall) from nominal.
    def n4(**kw):
        return agg_metrics(replace(NOMINAL, **kw), "anchored_2d")["volume"]["n4_ne"]

    ana = agg_metrics(NOMINAL, "analytic")["volume"]
    oat = dict(k3=[n4(k3_law=x) for x in K3_LAWS], xi=[n4(xi_ar=x) for x in XI_AR],
               b4=[n4(b4=x) for x in (0.,)+B4], kb=[n4(breakup=x) for x in BREAKUP_LAWS], r22=n4(r22=True),
               wall_analytic=[ana["n3_ne"], ana["n4_ne"], ana["n3_n2"]])

    # 0D chem_model at the probe point (Singh comparison is at the probe).
    point = probe_point(case)
    names = list(BACKGROUND+("N2_plus", "Te", "Tg", "ne"))
    smp = r.sample([point], names, material=0)
    pstate = {k: float(smp[k][0]) for k in names}
    px = solve_native(pstate, NOMINAL, nu3, nu4)
    pstate_m = metrics(pstate, px["N2_plus"], px["N3_plus"], px["N4_plus"],
                       R_ion=ion_rate_0d(pstate, {k: wall["anchor"]*wall["model"][k] for k in MASS}))
    V = vol.sum()
    rec = dict(
        label=case["label"], regime=case["regime"], group=case["group"],
        controls=tree({k: v for k, v in case["params"].items() if k not in HP}),
        converged=bool(r.convergence["converged"]), iterations=int(r.convergence["iterations"]),
        **({"attempts": info["attempts"]} if len(info["attempts"]) > 1 else {}), seconds=sig(info["seconds"]),
        state=tree(dict(probe_m=list(point), Te=pstate["Te"], ne=pstate["ne"], Tg=pstate["Tg"],
                        Tg_max=s["Tg_max"], ne_avg=float(vol@st["ne"]/V),
                        N2A_N2=float(vol@st["N2_A"]/(vol@st["N2"])),
                        N2ap_N2A=float(vol@st["N2_ap"]/max(vol@st["N2_A"], 1e-300)),
                        N_N2=float(vol@st["N"]/(vol@st["N2"])),
                        N2p_ne=float(vol@st["N2_plus"]/(vol@st["ne"])),
                        vol_frac_Tg_gt_400K=float(vol@(st["Tg"] > 400.)/V),
                        vol_frac_Tg_gt_530K=float(vol@(st["Tg"] > 530.)/V))),
        wall=tree(dict(nu_eff_2d=wall["nu_eff_2d"], anchor=wall["anchor"], nu_N2p_model=wall["model"]["N2_plus"],
                       nu3=wall["nu"]["anchored_2d"][0], nu4=wall["nu"]["anchored_2d"][1])),
        nominal=tree(dict(volume=compact(nominal["volume"]),
                          wafer=compact(nominal["wafer"], ("n3_ne", "n4_ne", "n3_n2_flux", "wafer_flux_shift")),
                          probe_0d=compact(pstate_m, ("n3_ne", "n4_ne", "n3_n2_flux"), False))),
        worst={ion: tree([v[0], v[1]["m"]["n3_ne" if ion == "N3" else "n4_ne"],
                          v[1]["m"]["rs3" if ion == "N3" else "rs4"], v[1]["m"]["fs3" if ion == "N3" else "fs4"]])
               + ["/".join([v[1]["wall"], v[1]["agg"], K3_SHORT[v[1]["knobs"]["k3_law"]], str(v[1]["knobs"]["xi_ar"]),
                            str(v[1]["knobs"]["b4"]), KB_SHORT[v[1]["knobs"]["breakup"]]])]
               for ion, v in worst.items()},
        oat_n4_ne=tree(oat, 2), chem_model_max_rel_dev=sig(chem_dev, 2))
    if case["group"] == "singh_2000":
        lo, hi = SINGH_TABLE2_N3_N2
        vals = {k: rec["nominal"][k]["n3_n2_flux"] for k in ("probe_0d", "volume", "wafer")}
        rec["singh_table2"] = dict(target_n3_n2=[lo, hi], flux_proxy=vals,
                                   flux_proxy_analytic_wall=sig(rec["oat_n4_ne"]["wall_analytic"][2]*BOHM_N3),
                                   in_band={k: bool(lo <= v <= hi) for k, v in vals.items()})
    return rec, dict(state=st, vol=vol, wall=wall)


def unconverged_record(case, r, info):
    rec = dict(label=case["label"], regime=case["regime"], group=case["group"],
               controls=tree({k: v for k, v in case["params"].items() if k not in HP}),
               converged=False, attempts=info["attempts"], seconds=sig(info["seconds"]),
               used_for_trigger=False, error=info.get("error"))
    if r is not None:
        st, vol, _ = field_state(r)
        V = vol.sum()
        rec["residual"] = sig(r.convergence["residual"])
        rec["state_unconverged"] = tree(dict(ne_avg=float(vol@st["ne"]/V), Te_avg=float(vol@st["Te"]/V),
                                             Tg_max=r.stats["Tg_max"]))
        # Informational only (excluded from triggers): nominal screening of the unconverged iterate.
        try:
            wall = wall_setup(r, st, vol)
            n = solve_analytic(st, NOMINAL, *wall["nu"]["anchored_2d"])
            m = metrics(st, *n, R_ion=float(r.stats["production_s"]), weights=vol)
            rec["informational_nominal_volume"] = tree(dict(n3_ne=m["n3_ne"], n4_ne=m["n4_ne"],
                                                            note="unconverged iterate; excluded from triggers"))
        except (ValueError, KeyError, ZeroDivisionError, FloatingPointError):
            pass
    return rec


# --------------------------------------------------------------------------- 0D 2-3 Torr sweep
SWEEP_AXES = dict(p_mTorr=(2000., 3000.), Tg=(600., 900., 1200.), Te=(0.7, 1.0, 1.5), ne=(1e17, 1e18),
                  x_Ar=(0.1, 0.5, 0.9))
# Fallback reference (only used with --no-2d): Wave 3 2 Torr 50% N2 full-stack volume averages.
DEFAULT_REF = dict(ne=1.0e16, N2A_N2=2.9e-4, N2ap_N2A=6.0e-3, N_N2=3.8e-4, N2A_N2_max=6e-4, N2ap_N2A_max=1.2e-2,
                   ion_frac={0.1: (0.91, 0.085, 0.005), 0.5: (0.55, 0.45, 0.0), 0.9: (0.09, 0.74, 0.17)},
                   anchor=1.0, source="built-in fallback")


def sweep_reference(screened):
    """N2(A), N2(a'), N and ion composition references from the converged 2 Torr / 500 mTorr 2D fields."""
    ref = dict(DEFAULT_REF)
    hp = screened.get("2000mT_N2_50")
    if hp is None:
        return ref
    st, vol, wall = hp["state"], hp["vol"], hp["wall"]
    mask = st["ne"] >= .1*st["ne"].max()
    ref.update(ne=float(vol@st["ne"]/vol.sum()), N2A_N2=float(vol@st["N2_A"]/(vol@st["N2"])),
               N2ap_N2A=float(vol@st["N2_ap"]/(vol@st["N2_A"])), N_N2=float(vol@st["N"]/(vol@st["N2"])),
               N2A_N2_max=float(np.max((st["N2_A"]/st["N2"])[mask])),
               N2ap_N2A_max=float(np.max((st["N2_ap"]/np.maximum(st["N2_A"], 1e-300))[mask])),
               anchor=wall["anchor"], source="2000mT_N2_50 2D field (volume avg; max over ne>0.1 ne_max)")
    fr = {}
    for x, label in ((0.1, "500mT_Ar10"), (0.5, "2000mT_N2_50"), (0.9, "500mT_Ar90")):
        c = screened.get(label)
        if c is None:
            fr[x] = DEFAULT_REF["ion_frac"][x]
            continue
        s2, v2 = c["state"], c["vol"]
        tot = float(v2@(s2["N2_plus"]+s2["Ar_plus"]+s2["N_plus"]))
        fr[x] = tuple(float(v2@s2[k])/tot for k in ("N2_plus", "Ar_plus", "N_plus"))
    ref["ion_frac"] = fr
    return ref


def sweep_state(p, Tg, Te, ne, xar, ref, worst=False):
    n = p*0.133322368/(KB*Tg)
    s = math.sqrt(ne/ref["ne"])
    n2 = (1-xar)*n
    xA = (ref["N2A_N2_max"] if worst else ref["N2A_N2"])*s
    # N2(A) pooling-limited (~sqrt(ne)); N2(a') quench-limited by N2 (~ne); N ~ ne (wall-loss limited).
    nA = min(xA, .05)*n2
    rap = (ref["N2ap_N2A_max"] if worst else ref["N2ap_N2A"])*s
    fN2, fAr, fN = ref["ion_frac"][xar]
    if worst:
        fN2, fAr = fN2+fAr, 0.
    return dict(Ar=xar*n, N2=n2, N=min(ref["N_N2"]*s*s, .2)*n2, N2_A=nA, N2_ap=rap*nA,
                Ar_plus=fAr*ne, N_plus=fN*ne, N2_plus=fN2*ne, ne=ne, Te=Te, Tg=Tg)


def run_sweep(ref, geometry=(0.1, 0.05)):
    Rr, Lz = geometry
    keys = list(SWEEP_AXES)
    grid = list(product(*SWEEP_AXES.values()))
    out = {k: [] for k in ("n3_ne_nom", "n4_ne_nom", "rs_nom", "fs_nom", "n4_ne_worst", "n3_ne_worst",
                           "score4_worst", "score3_worst", "ai_frac_nom")}
    worst_where = {"N3": (-1, None), "N4": (-1, None)}
    nom_scores = []
    dev = 0.
    for pt in grid:
        p, Tg, Te, ne, xar = pt
        res = {}
        for tag in ("nom", "worst"):
            st = sweep_state(p, Tg, Te, ne, xar, ref, worst=tag == "worst")
            ngas = st["Ar"]+st["N2"]+st["N"]
            model = {k: float(wall_frequency(MASS[k], R=Rr, L=Lz, n_gas=ngas, Tg=Tg, Te=Te)) for k in MASS}
            walls = {"anchored_2d": {k: ref["anchor"]*v for k, v in model.items()}, "analytic": model}
            R_ion = ion_rate_0d(st, walls["anchored_2d"])
            if tag == "nom":
                w = walls["anchored_2d"]
                x = solve_native(st, NOMINAL, w["N3_plus"], w["N4_plus"])
                n2, n3, n4 = solve_analytic(st, NOMINAL, w["N3_plus"], w["N4_plus"])
                dev = max(dev, abs(float(n4)-x["N4_plus"])/max(x["N4_plus"], 1e-30),
                          abs(float(n3)-x["N3_plus"])/max(x["N3_plus"], 1e-30))
                res["nom"] = metrics(st, x["N2_plus"], x["N3_plus"], x["N4_plus"], R_ion=R_ion)
                continue
            best = {"N3": (-1., None), "N4": (-1., None)}
            for knobs, wm in product(FACTORIAL, WALL_MODELS):
                w = walls[wm]
                m = metrics(st, *solve_analytic(st, knobs, w["N3_plus"], w["N4_plus"]), R_ion=R_ion, knobs=knobs)
                sc = trigger_scores(m)
                for ion in best:
                    if sc[ion] > best[ion][0]:
                        best[ion] = (sc[ion], m, knobs, wm)
            # Native confirmation of the N4 worst point.
            knobs, wm = best["N4"][2], best["N4"][3]
            x = solve_native(st, knobs, walls[wm]["N3_plus"], walls[wm]["N4_plus"])
            dev = max(dev, abs(x["N4_plus"]/ne-best["N4"][1]["n4_ne"])/max(best["N4"][1]["n4_ne"], 1e-30))
            res["worst"] = best
        m, b = res["nom"], res["worst"]
        nom_scores.append(trigger_scores(m))
        out["n3_ne_nom"].append(m["n3_ne"])
        out["n4_ne_nom"].append(m["n4_ne"])
        out["rs_nom"].append(m["recomb_sink_shift"])
        out["fs_nom"].append(m["wafer_flux_shift"])
        out["ai_frac_nom"].append(m["ai_ion_frac"])
        out["n4_ne_worst"].append(b["N4"][1]["n4_ne"])
        out["n3_ne_worst"].append(b["N3"][1]["n3_ne"])
        out["score4_worst"].append(b["N4"][0])
        out["score3_worst"].append(b["N3"][0])
        for ion in worst_where:
            if b[ion][0] > worst_where[ion][0]:
                worst_where[ion] = (b[ion][0], dict(zip(keys, pt))|dict(knobs=asdict(b[ion][2]), wall=b[ion][3]))
    return dict(axes=SWEEP_AXES, order=keys, grid=grid, arrays=out, worst_where=worst_where, chem_dev=dev,
                nominal_scores=nom_scores)


def sweep_summary(sw, ref):
    a = sw["arrays"]
    grid = sw["grid"]

    def marginal(key, axis):
        i = sw["order"].index(axis)
        return {str(v): [sig(min(a[key][j] for j, g in enumerate(grid) if g[i] == v)),
                         sig(max(a[key][j] for j, g in enumerate(grid) if g[i] == v))]
                for v in SWEEP_AXES[axis]}

    return dict(
        axes={k: list(v) for k, v in SWEEP_AXES.items()}, order=sw["order"],
        reference=tree({k: v for k, v in ref.items() if k != "ion_frac"}|
                       {"ion_frac_N2p_Arp_Np": {str(k): list(v) for k, v in ref["ion_frac"].items()}}),
        scaling=("n_gas=p/(kB Tg); N2(A)/N2 = ref*sqrt(ne/ne_ref) (pooling-limited), N2(a')/N2(A) = ref*sqrt(ne/ne_ref) "
                 "(a' quench-limited by N2 ~ ne), N/N2 = ref*(ne/ne_ref); ion composition from 2D fields at the same "
                 "Ar fraction; worst: max-node ratios and all Ar+ -> N2+; geometry R=0.10 m, L=0.05 m (kang_2011)."),
        n4_ne_nominal=[sig(x, 2) for x in a["n4_ne_nom"]], n4_ne_worst=[sig(x, 2) for x in a["n4_ne_worst"]],
        range=dict(n4_ne_nominal=[sig(min(a["n4_ne_nom"])), sig(max(a["n4_ne_nom"]))],
                   n4_ne_worst=[sig(min(a["n4_ne_worst"])), sig(max(a["n4_ne_worst"]))],
                   n3_ne_nominal=[sig(min(a["n3_ne_nom"])), sig(max(a["n3_ne_nom"]))],
                   n3_ne_worst=[sig(min(a["n3_ne_worst"])), sig(max(a["n3_ne_worst"]))],
                   recomb_sink_shift_nominal=[sig(min(a["rs_nom"])), sig(max(a["rs_nom"]))],
                   wafer_flux_shift_nominal=[sig(min(a["fs_nom"])), sig(max(a["fs_nom"]))],
                   ai_ion_frac_nominal=[sig(min(a["ai_frac_nom"])), sig(max(a["ai_frac_nom"]))]),
        n4_ne_nominal_by={ax: marginal("n4_ne_nom", ax) for ax in ("Tg", "Te", "ne", "x_Ar")},
        n4_ne_worst_by={ax: marginal("n4_ne_worst", ax) for ax in ("Tg", "ne")},
        frac_points_nominal_score4_gt={str(t): sig(np.mean([s["N4"] > t for s in sw["nominal_scores"]]))
                                       for t in THRESHOLDS},
        worst_where=tree({k: dict(score=v[0])|v[1] for k, v in sw["worst_where"].items()}),
        chem_model_max_rel_dev=sig(sw["chem_dev"], 2))


# --------------------------------------------------------------------------- documentation tables
def law_tables():
    T = (300., 400., 530., 600., 900., 1200.)
    k3 = {law: [sig(float(k3n(t, law))) for t in T] for law in K3_LAWS}
    kb = {law: [sig(float(k_breakup(t, law))) for t in T] for law in BREAKUP_LAWS}
    keq = [sig(float(k3n(t)/k_breakup(t))) for t in T]
    return dict(Tg=list(T), k3_m6s=k3, kb_m3s=kb, Keq_bohringer_over_C51_m3=keq,
                kb_R29_over_C51=[sig(float(k_breakup(t, "thorsteinsson_R29")/k_breakup(t))) for t in T],
                extrapolation=dict(
                    bohringer_measured_K=[45, 400], headley_measured_K=[365, 530],
                    breakup="no measured range stated in Guerra2004 C51 or Thorsteinsson2009 R29 (model fits); "
                            "flagged as extrapolated wherever Tg > 400 K (upper end of the measured forward rate)",
                    flag_Tg_gt_400K=[t > 400 for t in T]))


def provenance():
    from extraordinaryfem import _core
    pyd = Path(_core.__file__)
    return dict(core_sha256=hashlib.sha256(pyd.read_bytes()).hexdigest()[:16], python=sys.version.split()[0])


# --------------------------------------------------------------------------- triggers
def regime_triggers(records, sweep=None):
    out = {}
    for regime in ("4_8Pa", "10_60Pa", "bridge_67Pa", "2_3Torr"):
        recs = [r for r in records if r["regime"] == regime and r.get("converged")]
        for ion in ("N3", "N4"):
            nom = [max(r["nominal"]["volume"]["score"][ion], r["nominal"]["wafer"]["score"][ion]) for r in recs]
            wst = [r["worst"][ion][0] for r in recs]
            src = [r["label"] for r in recs]
            if regime == "2_3Torr" and sweep is not None:
                key = "score3_worst" if ion == "N3" else "score4_worst"
                nom_sw = [s[ion] for s in sweep["nominal_scores"]]
                # Sweep nominal score: median over the representative grid (the 2D solve is the anchor);
                # worst: max over grid and brackets.
                nom.append(float(np.median(nom_sw)))
                wst.append(max(sweep["arrays"][key]))
                src.append("0D_sweep")
            if not nom:
                out[f"{ion}_{regime}"] = dict(nominal=None, worst=None, trigger=None, status="NO-DATA")
                continue
            n, w = max(nom), max(wst)
            trig, status, flags = decide(n, w)
            out[f"{ion}_{regime}"] = dict(nominal=sig(n), worst=sig(w), trigger=trig, status=status,
                                          flags=flags, n_sources=len(src))
    return out


def headline(records, sweep_sum):
    """Key numbers for the report."""
    singh = [r for r in records if r["group"] == "singh_2000" and r.get("converged")]
    hp = {r["label"]: r for r in records if r["regime"] in ("10_60Pa", "2_3Torr", "bridge_67Pa")}
    out = dict(
        singh_n3_n2_flux_probe_anchored=[r["singh_table2"]["flux_proxy"]["probe_0d"] for r in singh],
        singh_n3_n2_flux_volume_analytic_wall=[r["singh_table2"]["flux_proxy_analytic_wall"] for r in singh],
        singh_power_Wabs=[r["controls"]["power_W"] for r in singh], singh_table2=list(SINGH_TABLE2_N3_N2),
        sweep_n4_ne_nominal=sweep_sum["range"]["n4_ne_nominal"], sweep_n4_ne_worst=sweep_sum["range"]["n4_ne_worst"])
    for label, r in hp.items():
        if r.get("converged"):
            out[f"{label}_n4_ne"] = [r["nominal"]["volume"]["n4_ne"], r["worst"]["N4"][1]]
        else:
            out[f"{label}_n4_ne"] = "not converged"
    return out


def recommendation(trig, records, sweep_sum):
    lo8 = trig["N3_4_8Pa"]
    lo = trig["N3_10_60Pa"]
    hi4 = trig["N4_2_3Torr"]
    singh = [r for r in records if r["group"] == "singh_2000" and r.get("converged")]
    flux = [r["singh_table2"]["flux_proxy"]["probe_0d"] for r in singh]
    parts = []
    parts.append(f"4-8 Pa: N3+ {lo8['status']} (nominal {lo8['nominal']}, worst {lo8['worst']}); "
                 f"N4+ {trig['N4_4_8Pa']['status']} (nominal {trig['N4_4_8Pa']['nominal']}, worst {trig['N4_4_8Pa']['worst']}).")
    parts.append(f"10-60 Pa: N3+ {lo['status']} (nominal {lo['nominal']}, worst {lo['worst']}); "
                 f"N4+ {trig['N4_10_60Pa']['status']} (nominal {trig['N4_10_60Pa']['nominal']}, worst {trig['N4_10_60Pa']['worst']}).")
    if flux:
        parts.append(f"Singh N3+/N2+ Bohm flux proxy at probe {min(flux):.3g}-{max(flux):.3g} vs Table II 0.05-0.08.")
    parts.append(f"2-3 Torr: N4+ {hi4['status']} (nominal {hi4['nominal']}, worst {hi4['worst']}; "
                 f"sweep N4+/ne {sweep_sum['range']['n4_ne_nominal']} nominal, "
                 f"{sweep_sum['range']['n4_ne_worst']} worst); N3+ {trig['N3_2_3Torr']['status']}.")
    go = any(t["trigger"] for k, t in trig.items() if "bridge" not in k and t["trigger"] is not None)
    parts.append("Phase 4 verdict: GO - expand native C++ ion transport to general positive-ion lists "
                 "(N4+ mandatory for 2-3 Torr)." if go else
                 "Phase 4 verdict: NO-GO - 3-ion closure within tolerance.")
    return " ".join(parts)


# --------------------------------------------------------------------------- JSON
def write_json(path, data):
    text = json.dumps(data, separators=(",", ":"), allow_nan=False)
    # One top-level key / case per line for readable diffs while staying compact.
    head = {k: v for k, v in data.items() if k != "cases"}
    lines = ["{"+json.dumps("cases")+":["]
    for i, c in enumerate(data["cases"]):
        lines.append(json.dumps(c, separators=(",", ":"), allow_nan=False)+("," if i < len(data["cases"])-1 else ""))
    lines.append("],")
    items = list(head.items())
    for i, (k, v) in enumerate(items):
        lines.append(json.dumps(k)+":"+json.dumps(v, separators=(",", ":"), allow_nan=False)
                     + ("," if i < len(items)-1 else ""))
    lines.append("}")
    text = "\n".join(lines)+"\n"
    assert json.loads(text) == json.loads(json.dumps(data, allow_nan=False))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf8"))  # LF only, so the on-disk size equals the counted size
    return len(text.encode("utf8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-2d", action="store_true", help="skip EFEM solves (0D sweep with fallback reference)")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    records, screened, solved = [], {}, {}
    if not args.no_2d:
        for case in CASES:
            r, info = solve_case(case, solved)
            ok = r is not None and bool(r.convergence["converged"])
            if ok:
                solved[case["label"]] = r
                rec, raw = screen_field(case, r, info)
                screened[case["label"]] = raw
                nv = rec["nominal"]["volume"]
                print(f"{case['label']:<24} conv=True it={rec['iterations']:<4} {info['seconds']:6.1f}s "
                      f"N3/N2={nv['n3_n2']} flux={nv['n3_n2_flux']} N3/ne={nv['n3_ne']} N4/ne={nv['n4_ne']} "
                      f"worstN4={rec['worst']['N4'][0]} dev={rec['chem_model_max_rel_dev']}", flush=True)
            else:
                rec = unconverged_record(case, r, info)
                print(f"{case['label']:<24} conv=False attempts={info['attempts']} {info.get('error', '')}", flush=True)
            records.append(rec)
    ref = sweep_reference(screened)
    sw = run_sweep(ref)
    sweep_sum = sweep_summary(sw, ref)
    print(f"0D sweep: {len(sw['grid'])} points, N4/ne nominal {sweep_sum['range']['n4_ne_nominal']} "
          f"worst {sweep_sum['range']['n4_ne_worst']} dev={sweep_sum['chem_model_max_rel_dev']}", flush=True)
    trig = regime_triggers(records, sw)
    rec_text = recommendation(trig, records, sweep_sum)
    data = dict(
        schema=SCHEMA, design="docs/ar_n2_kinetics_design_2026-12-22.md Sec. 7/8 Phase 3B",
        notes=("Post-processing screen; EFEM transport unchanged. EFEM N2+ = lumped molecular-N charge, partitioned "
               "into N2+/N3+/N4+ at fixed ne. Scores: max(n_i/ne, |recomb shift_i|, |mass-weighted Bohm wafer flux "
               "shift_i|). Nominal knobs: Boehringer T^-1.64, xi_Ar=0.3, b4=0.5, C51, R22 off, 2D-anchored wall. "
               "Worst: full factorial k3 law x xi_Ar x b4 x breakup with R22 on, both wall models, volume and wafer "
               "plane. Regimes: 4-8 Pa (30/50/60 mTorr), 10-60 Pa (75/225/450 mTorr), bridge 66.7 Pa (500 mTorr), "
               "and 2-3 Torr (2000/3000 mTorr + 0D sweep)."),
        provenance=provenance(),
        rates={k: dict(k=v[0], units=v[1], reaction=v[2], source=v[3]) for k, v in RATES.items()},
        k3_laws=K3_LAWS, breakup_laws=BREAKUP_LAWS, legend=LEGEND, law_tables=law_tables(),
        knobs=dict(nominal=asdict(NOMINAL), xi_ar=list(XI_AR), b4=list(B4), wall_models=list(WALL_MODELS),
                   factorial_size=len(FACTORIAL)*len(WALL_MODELS)),
        wall_model=("nu = 1/(1/nu_Bohm + 1/nu_diff); nu_Bohm = 2 uB (R^2 hL + R L hR)/(R^2 L), Godyak hL, hR; "
                    "nu_diff = Da((2.405/R)^2+(pi/L)^2), Da = Di(1+Te/Tg), sigma_i = 1e-18 m^2; anchored_2d scales "
                    "it so the inventory-weighted 3-ion mean equals wall_ions_s / ion inventory of the 2D solve."),
        trigger_rule=("trigger = nominal > 10% or (nominal > 5% and worst > 10%); status WATCH if only worst > 5%. "
                      "2-3 Torr nominal = max(2D cases, median of 0D sweep); worst = max(2D, sweep)."),
        sweep_2_3Torr=sweep_sum,
        triggers=trig,
        trigger_N3_4_8Pa=trig["N3_4_8Pa"]["trigger"], trigger_N4_4_8Pa=trig["N4_4_8Pa"]["trigger"],
        trigger_N3_10_60Pa=trig["N3_10_60Pa"]["trigger"], trigger_N4_10_60Pa=trig["N4_10_60Pa"]["trigger"],
        trigger_N3_2_3Torr=trig["N3_2_3Torr"]["trigger"], trigger_N4_2_3Torr=trig["N4_2_3Torr"]["trigger"],
        recommendation=rec_text, headline=headline(records, sweep_sum),
        cases=records)
    size = write_json(args.out, data)
    if size >= MAX_BYTES:
        raise SystemExit(f"{args.out} is {size} bytes (limit {MAX_BYTES})")
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    print(rec_text)
    print(f"wrote {args.out} ({size} bytes) in {time.perf_counter()-t0:.1f}s", flush=True)
    return data


if __name__ == "__main__":
    main()
