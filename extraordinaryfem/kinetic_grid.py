"""Finite-volume electron energy grid and thermal N2 rotational exchange."""
from functools import lru_cache
import numpy as np

from .chemistry import EV, KB, load


def grid(n, maximum, refined=False, low=.01, split=1.):
    h = maximum/n
    if not refined:
        return (np.arange(n)+.5)*h, np.full(n, h)
    # Join at a coarse face, retaining the upper cutoff and the high-energy cells.
    stop = min(n, max(1, round(split/h)))
    count = max(stop, round(stop*h/low))
    # A coarse 0.1 eV grid immediately above 1 eV biases the hot rotational
    # moment. Resolve the remaining low rotational spectrum up to 6 eV.
    end = min(n, max(stop, round(6./h)))
    middle = max(end-stop, round((end-stop)*h/.03))
    edges = np.r_[np.linspace(0., stop*h, count+1),
                  np.linspace(stop*h, end*h, middle+1)[1:], np.arange(end+1, n+1)*h]
    return (edges[:-1]+edges[1:])*.5, np.diff(edges)


def widths_from_centres(u):
    """Recover widths of contiguous midpoint cells with lower edge zero."""
    sign = np.ones(len(u))
    sign[1::2] = -1.
    edges = 2*sign*np.cumsum(u*sign)
    return np.diff(np.r_[0., edges])


def _partition(c, u, upper):
    # Integrate u*sigma(u) times length of overlap of [u-gap,u] with
    # adjacent-centre intervals. Extend the two end intervals to the cutoff.
    gap = c.threshold
    a, b = max(c.energy[0], gap), min(c.energy[-1], upper)
    if a >= b:
        return np.zeros(len(u)-1)
    knots = np.unique(np.clip(np.r_[a, b, c.energy, u[1:-1], u[1:-1]+gap], a, b))
    mid = (knots[1:]+knots[:-1])*.5
    half = np.diff(knots)*.5
    # The integrand is piecewise cubic. Two-point Gauss is exact on each span.
    x = (mid[:, None]+half[:, None]*np.array([-1., 1.])/np.sqrt(3.)).ravel()
    val = half.repeat(2)*x*c.interpolate(x)
    idx = np.searchsorted(u[1:-1], x-gap)
    end = np.searchsorted(u[1:-1], x)
    lower = x-gap
    out = np.zeros(len(u)-1)
    while len(idx):
        high = np.where(idx == end, x, u[idx+1])
        out += np.bincount(idx, weights=(high-lower)*val, minlength=len(out))
        more = idx < end
        idx, end, lower, x, val = idx[more]+1, end[more], high[more], x[more], val[more]
    return out


@lru_cache(maxsize=12)
def _integrals(key, centres, upper):
    channels = [c for c in load(key) if c.gas == "N2" and c.level >= 0]
    if not channels or any(c.threshold <= 0 for c in channels):
        raise ValueError("Reversible N2 rotation requires resolved rotational channels")
    u = np.array(centres)
    return channels, np.stack([_partition(c, u, upper) for c in channels])


def rotation_weights(key, u, upper, tg):
    channels, integrals = _integrals(key, tuple(u), upper)
    g = KB*tg/EV
    p = {c.level: c.degeneracy*np.exp(-c.start_ev/g) for c in channels}
    factors = np.array([p[c.level]*(-np.expm1(-c.threshold/g)) for c in channels])/sum(p.values())
    return np.sum(integrals*factors[:, None], axis=0)


def rotation_moment(u, weights, tg):
    """Linear weights on F for sum_i d_i Phi_i. No mixture factor or gamma."""
    x = np.diff(u)/(KB*tg/EV)
    right = weights/(-np.expm1(-x))
    return np.r_[0., right]-np.r_[right*np.exp(-x), 0.]
