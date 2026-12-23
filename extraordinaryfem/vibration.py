"""Approximate N2(X) vibrational thermodynamics for the two-term closure.

The single-temperature model and EEDF tables use Boltzmann populations.
The opt-in two-moment closure reconstructs the Morse ladder from two
band energies. Neither model imposes equilibrium with the gas or electrons.
Ground-state v=0->n cross sections are data. Excited-state rates are
estimated, as described in docs/model.md.
"""
from __future__ import annotations

from functools import lru_cache
import re
import numpy as np
from .chemistry import BUILTIN,EV,KB,load


@lru_cache(maxsize=8)
def transitions(key=BUILTIN):
    indexed={}
    for channel in load(key):
        if channel.gas=="N2" and (match:=re.search(r"\(v=0-(\d+)\)",channel.label)):
            n=int(match[1])
            if n in indexed:raise ValueError(f"Multiple 0->{n} cross sections")
            indexed[n]=channel
    if len(indexed)<2 or set(indexed)!=set(range(1,len(indexed)+1)):
        raise ValueError("Need consecutive v=0->n data including n=1 and n=2")
    levels=np.array([0.]+[indexed[i].threshold for i in sorted(indexed)])
    if not np.all(np.diff(levels)>0) or len(levels)>61:
        raise ValueError("Invalid N2(X) vibrational ladder")
    levels.setflags(write=False)
    return levels,tuple(indexed[i] for i in sorted(indexed))


def populations(temperature, key=BUILTIN):
    """Normalized vibrational populations at temperatures in kelvin."""
    energy=transitions(key)[0]
    T=np.asarray(temperature,dtype=float)
    if np.any(~np.isfinite(T)) or np.any(T<=0):raise ValueError("Invalid vibrational temperature")
    ratios=np.exp(-energy/(T[...,None]*(KB/EV)))
    return ratios/ratios.sum(axis=-1,keepdims=True)


def mean_energy(temperature,key=BUILTIN):
    """Mean energy above v=0, eV per ground electronic-state molecule."""
    return populations(temperature,key)@transitions(key)[0]


def temperature(energy,key=BUILTIN):
    """Invert the truncated partition function, in kelvin."""
    values=np.asarray(energy,dtype=float)
    if np.any(values<0) or np.any(values>=np.mean(transitions(key)[0])):
        raise ValueError("Energy outside the positive-temperature vibrational ladder")
    lo=np.zeros_like(values)
    hi=np.full_like(values,1.e10)
    for i in range(54):
        mid=.5*(lo+hi)
        low=mean_energy(mid,key)<values
        lo=np.where(low,mid,lo)
        hi=np.where(low,hi,mid)
    return .5*(lo+hi)


def pairs(key,energy,du,tv):
    """Make energy-bin jumps and their discrete detailed-balance reverses.

    The lowering transitions are deposited on adjacent final energies.
    Reverse jumps use the same pairs. At F(u) proportional to exp(-u/kTv)
    each forward/reverse pair cancels, also on a coarse energy grid.
    """
    levels,xs=transitions(key)
    weights=populations(tv,key)
    jumps={}
    for jump,ch in enumerate(xs,1):
        for v in range(len(levels)-jump):
            if weights[v]<1.e-15:break
            delta=levels[v+jump]-levels[v]
            # Shift the energy axis with the threshold. Use an approximate
            # rate scaling, not additional experimental cross-section data.
            strength=ch.interpolate(energy+ch.threshold-delta)*weights[v]/(1+.15*v)
            cells=delta/du
            j=int(np.floor(cells))
            for d,weight in ((j,1+j-cells),(j+1,cells-j)):
                if d==0 or weight<1.e-13 or d>=len(energy):continue
                part=strength*weight
                part[:d]=0.
                if d==j and d+1<len(part):
                    # Near the lowest cell there may be no (j+1)-jump.
                    part[d]=strength[d]
                jumps[d]=jumps.get(d,0.)+part
    for d,down in sorted(jumps.items()):
        if not np.any(down):continue
        delta=d*du
        reverse=np.zeros_like(down)
        reverse[:-d]=down[d:]*energy[d:]/energy[:-d]*np.exp(-delta*EV/(KB*tv))
        yield ("N2","EXCITATION","vibration",delta,down)
        yield ("N2","SUPERELASTIC","superelastic",-delta,reverse)

def refined_pairs(key, energy, widths, tv):
    """Return sparse (high cell, low cell, down XS, up XS) pairs in m².

    Interpolate the final energy between centres. Derive the reverse for
    each *discrete* pair, including its integration-volume ratio.
    """
    levels, channels = transitions(key)
    p = populations(tv, key)
    n = len(energy)
    bins, values = [], []
    for jump, ch in enumerate(channels, 1):
        for v in range(len(levels)-jump):
            if p[v] < 1.e-15:
                break
            delta = levels[v+jump]-levels[v]
            a = ch.interpolate(energy+ch.threshold-delta)*p[v]/(1+.15*v)
            high = np.flatnonzero(a)
            target = np.maximum(energy[0], energy[high]-delta)
            j = np.searchsorted(energy, target).clip(1, n-1)
            t = (target-energy[j-1])/(energy[j]-energy[j-1])
            for low, weight in ((j-1, 1-t), (j, t)):
                keep = (weight > 1.e-13) & (low < high)
                bins.append((n*high+low)[keep])
                values.append((weight*a[high])[keep])
    indices, group = np.unique(np.concatenate(bins), return_inverse=True)
    high, low = np.divmod(indices, n)
    down = np.bincount(group, weights=np.concatenate(values))
    gap = energy[high]-energy[low]
    reverse = down*(energy[high]*widths[high])/(energy[low]*widths[low])*np.exp(-gap*EV/(KB*tv))
    return high, low, down, reverse


def extend_cold(xs,swarm,te,x,density,ei,output,*,zero_anchor=False):
    """Approximate EEPF when superelastic heating precludes a local solution.

    Start at the nearest warmer solvable energy in the same mixture, scale
    the energy axis, then exponentially tilt to recover the specified first
    moment on the discrete grid. No heating field is invented. The native
    solver checks the zero-field state before marking a cold target.
    """
    for ratio in np.unique(x[output[:,-1]<0]):
        ids=np.flatnonzero((x==ratio)&(output[:,-1]<0))
        good=np.flatnonzero((x==ratio)&(output[:,-1]>0)&(te>max(te[ids])))
        low=max(te[ids])
        if zero_anchor or xs.refined or xs.rot is not None or xs.vibrational_temperature is None:
            # The inverse solver has already verified the zero-field
            # branch for this ionization. No further near-singular
            # inversions at the thermal boundary are required.
            anchor=output[ids[0],:-3].copy()
            high=float(anchor@(xs.u**1.5*xs.widths))/1.5
            low=high
        elif len(good):
            index=good[te[good].argmin()]
            high=te[index]
            anchor=output[index,:-3]
        else:
            high=max(2.,max(te[ids])+1.)
            anchor=np.asarray(swarm.inverse([float(high)],[float(ratio)],density,ei))[0,:-3]
        for _ in range(10):
            if high-low<1.e-3:break
            mid=.5*(low+high)
            attempt=np.asarray(swarm.inverse_grid([float(mid)],[float(ratio)],density,ei))[0]
            if attempt[-1]>0:
                high=mid
                anchor=attempt[:-3]
            else:low=mid
        u=xs.u
        w=np.sqrt(u)*xs.widths
        for j in ids:
            target=1.5*te[j]
            source=np.interp(u*(high/te[j]),u,anchor,right=0.)
            F=source/(w@source)
            for _ in range(12):
                err=(w*F)@u-target
                if abs(err)<1.e-11:break
                spread=(w*F)@((u-target)**2)
                if spread<=0:raise ValueError("Increase energy resolution for cold extrapolation")
                F*=np.exp(np.clip(-err/spread*(u-target),-350,350))
                F/=w@F
            if abs((w*F)@u-target)>1.e-8 or not np.isfinite(F).all():
                raise ValueError("Cold EEPF first moment could not be recovered")
            output[j,:-3]=F

def vt_coefficients(temperature,vibrational_temperature,key=BUILTIN):
    """Net V–T loss to translation in eV m³/s per collider, with detailed balance.

    Returns (N2 or Ar, atomic nitrogen). For atoms see Guerra et al. (2019)
    eq. 24 and table 3, both arrangements, jumps up to five levels. For
    molecular partners see Richards et al. appendix, first fit. These are
    approximate closures for the truncated, thermal vibrational populations.
    """
    T,Tv=np.broadcast_arrays(temperature,vibrational_temperature)
    if np.any(T<100) or np.any(T>6000):raise ValueError("Gas temperature out of tabulation range")
    levels=transitions(key)[0]
    p=populations(Tv,key)
    k10=3.e-10*np.exp(-400./np.cbrt(T)+886./np.cbrt(T)**2)
    molec=np.zeros_like(T,dtype=float)
    atoms=np.zeros_like(molec)
    def net(v,w):
        d=levels[v]-levels[w]
        return d*(p[...,v]-p[...,w]*np.exp(-d*EV/(KB*T)))
    for v in range(1,len(levels)):
        molec+=k10*v*np.exp(1.94*(v-1)/np.cbrt(T))*net(v,v-1)
        if v<7:continue
        factor=.2e-16*2.212e4/T**1.426*np.exp(-3.210e4/(T**.8147*v)+2.521e5/(T**1.044*v*v))
        if v>=9:
            factor+=.2e-16*9.240e4/T**1.635*np.exp(-1.823e4/(T**.6984*v)+9.893e3/(T**.4376*v*v))
        for jump in range(1,6):atoms+=factor*net(v,v-jump)
    return molec,atoms


def _vv_rate(T,v,w,model="ssh_suppressed"):
    """Forward m³/s. Rounded SSH mismatch fit to Pintassilgo 2017 Fig. 1."""
    if model=="legacy_surrogate":
        return v*w*2.5e-20*(T/300.)**1.5
    rate=8.e-21*(T/300.)**1.5*v*w
    if model=="ssh_resonant":return rate
    if model!="ssh_suppressed":raise ValueError(model)
    return rate*np.exp(-.28*(np.hypot(w-v,6.)-6.)*np.cbrt(300./T))


def vv_kernel(T,Tv,key=BUILTIN,levels=None,vv_rate_model="ssh_suppressed"):
    """V–V heat coefficient divided by 1/T - 1/Tv, eV K m³/s.

    Detailed-balance pair sum (Guerra et al. 2004, Eq. 31) reduced to
    a single Boltzmann Tv. This cannot capture a Treanor plateau.
    """
    T,Tv=np.asarray(T,float),np.asarray(Tv,float)
    if not (np.all(T>0) and np.all(Tv>0)):raise ValueError("Expected positive temperatures")
    energy=transitions(key)[0] if levels is None else np.asarray(levels,float)
    spacing=np.diff(energy)
    p=np.exp(-energy/(Tv[...,None]*(KB/EV)))
    p/=p.sum(axis=-1,keepdims=True)
    theta=1./T-1./Tv
    phi=np.zeros_like(theta)
    # Subtracting spacings of a floating-point harmonic ladder leaves ulps.
    tol=4*np.spacing(energy[-1])
    for v in range(1,len(energy)):
        for w in range(v+1,len(energy)):
            delta=spacing[v-1]-spacing[w-1]
            if abs(delta)<=tol:continue
            scale=delta*EV/KB
            x=-scale*theta
            ratio=np.divide(-np.expm1(x),theta,where=abs(x)>=1.e-8,
                            out=np.asarray(scale*(1.+.5*x+x*x/6.)))
            symmetry=1./(1+(w==v+1))
            phi+=symmetry*_vv_rate(T,v,w,vv_rate_model)*delta*p[...,v]*p[...,w-1]*ratio
    return phi


def vv_coefficient(T,Tv,key=BUILTIN,levels=None,vv_rate_model="ssh_suppressed"):
    """Net vibrational loss to translation per N2 collider, eV m³/s."""
    phi=vv_kernel(T,Tv,key,levels,vv_rate_model)
    return (1./np.asarray(T,float)-1./np.asarray(Tv,float))*phi


def charge_transfer(temperature,key=BUILTIN,v4_rate=1.2e-17):
    """Thermal Ar+ + N2 rate and energy-weighted loss, m³/s and eV m³/s.

    Viggiano & Morris (1993), v=0..3. No measured fit is extrapolated
    to v>=4. The legacy ground-state default can be varied for sensitivity.
    """
    levels=transitions(key)[0]
    rate=np.full_like(levels,1.2e-17)
    rate[1]=3.e-16
    rate[2:4]=7.6e-16
    rate[4:]=v4_rate
    w=populations(temperature,key)
    return w@rate,w@(rate*levels)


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


@lru_cache(maxsize=1)
def v4_tables():
    """Compact normalized conditional rows with endpoint deltas and inverted branches."""
    v = np.arange(46)
    E = v * (2358.57 - 14.324 * (v + 1)) / 8065.54429
    tables = {"rx_vib_E46": E}
    for name, (axis, rows) in dict(
        LOW=manifold(E[:8]),
        TREANOR=manifold(E[:8], -.021*v[:8]*(v[:8]-1)),
        HIGH=manifold(E[8:]),
        TAIL=manifold(E[8:], .012*np.maximum(v[8:]-20, 0)**2),
        FULL=manifold(E),
    ).items():
        if name == "FULL":
            axis = rows[:, 8:] @ E[8:]
        tables["rx_vib_"+name+"_axis"] = axis
        tables["rx_vib_"+name] = rows.ravel()
    return tables


@lru_cache(maxsize=4)
def pumping_tables(key=BUILTIN):
    """46-level energy-weighted e-V rates in eV m³/s, indexed by initial v.

    Use the shifted 0->j cross sections and 1/(1+.15v) approximation
    of the independent 46-level benchmark. The Maxwellian integral of
    sigma(u)*(u-threshold+gap)*exp(-(u-threshold+gap)/Te) factors into
    two moments per jump. Apply detailed balance before exponentiation.
    These weights partition the actual EEDF's up/down powers.
    """
    E = v4_tables()["rx_vib_E46"]
    high = np.where(np.arange(46) >= 8, E, 0.)
    T = np.geomspace(.025, 100., 321)
    rows = {name: np.zeros((len(T), 46)) for name in
            ("up_total", "up_high", "down_total", "down_high")}
    for jump, i, gap, up, down in electron_jumps(key, T):
        for name, delta in (("total", gap), ("high", high[i+jump]-high[i])):
            rows["up_"+name][:, :46-jump] += up*delta
            rows["down_"+name][:, jump:] += down*delta
    tables = {}
    for name, array in rows.items():
        if not np.all(np.isfinite(array) & (array >= 0)):
            raise ValueError("Invalid V4 pumping coefficients")
        tables["rx_vib_"+name+"_axis"] = T
        tables["rx_vib_"+name] = array.ravel()
    return tables


def electron_jumps(key, T):
    """Maxwellian level-to-level rates for a vector of electron temperatures in eV."""
    E = v4_tables()["rx_vib_E46"]
    prefactor = np.sqrt(8*EV/(np.pi*9.1093837e-31*T**3))
    for jump, ch in enumerate(transitions(key)[1][:45], 1):
        # Registered tables may extend far beyond the low-energy
        # resonance. Bound the regular grid and retain original knots.
        knots = ch.energy[ch.energy >= ch.threshold]
        if len(knots) < 2:
            raise ValueError("Insufficient N2 excitation data above threshold")
        u = np.unique(np.r_[knots, np.arange(knots[0], min(knots[-1], 60.), .005)])
        x = u-ch.threshold
        sigma = ch.interpolate(u)
        a, b = np.empty_like(T), np.empty_like(T)
        for start in range(0, len(T), 32):
            chunk = slice(start, start+32)
            weight = np.exp(-x[None, :]/T[chunk, None])*sigma
            a[chunk] = np.trapezoid(weight, u, axis=1)*prefactor[chunk]
            b[chunk] = np.trapezoid(weight*x, u, axis=1)*prefactor[chunk]
        i = np.arange(46-jump)
        gap = E[i+jump]-E[i]
        down = (b[:, None]+a[:, None]*gap)/(1+.15*i)
        up = down*np.exp(-gap/T[:, None])
        yield jump, i, gap, up, down


@lru_cache(maxsize=4)
def heavy_table(key,v4_rate=1.2e-17,vv_heating=False,vv_rate_model="ssh_suppressed",v4=False,
                pumping="low"):
    T=np.geomspace(100,6000,97)
    Tv=np.r_[40.,np.geomspace(100.,100000.,241)]
    km,ka=vt_coefficients(T[:,None],Tv[None,:],key)
    ct,ctv=charge_transfer(Tv,key,v4_rate)
    levels=transitions(key)[0]
    p=populations(Tv,key)
    table=dict(rx_vib_T=T,rx_vib_Tv=Tv,rx_vib_E=mean_energy(Tv,key),rx_vib_p0=p[:,0],
        rx_vib_pmax=p[:,-1],rx_vib_km=km.ravel(),rx_vib_ka=ka.ravel(),
        rx_vib_p1=p[:,1],rx_vib_p46=p[:,4:7].sum(axis=1),
        rx_vib_e46=(p[:,4:7]*levels[4:7]).sum(axis=1),rx_vib_E1=np.array([levels[1]],dtype=float),
        # Adaptive providers share a default table across CT calibrations.
        rx_vib_v4=np.array([v4_rate]),rx_vib_tail=p[:,4:].sum(axis=1),
        rx_vib_tail_energy=(p[:,4:]*levels[4:]).sum(axis=1),
        rx_vib_ct=ct,rx_vib_ctv=ctv)
    if v4:
        table.update(v4_tables())
        if pumping=="state_resolved":
            table.update(pumping_tables(key))
        table["rx_vib_rate_model"]=np.array([float(("ssh_suppressed","ssh_resonant","legacy_surrogate").index(vv_rate_model))])
    elif vv_heating:table["rx_vib_phi_vv"]=vv_kernel(T[:,None],Tv[None,:],key,vv_rate_model=vv_rate_model).ravel()
    return table
