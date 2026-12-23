#pragma once
#include "fields.hpp"

namespace ef {
// Share the complex-conductivity convention and pressure response between
// the multicomponent plasma and the open reacting-gas driver. Store the
// two equivalent Drude moments required for fixed-load reconstruction.
template<class States>
Output discharge_tm(Wave& wave,const Values& p,const Media& media,const CVec& sigma,
                    const States& state,int temp,double scale){
    const auto& m=wave.m;
    const int n=int(state.size());
    const double omega=2*pi*p.at("frequency");
    Vec nu(n),mass(n),density(n),temperature(n);
    for(int i=0;i<n;++i){
        double ne=state[i][1]*scale;
        C impedance=(ne*q*q/me)/sigma[i];
        nu[i]=impedance.real();
        mass[i]=impedance.imag()/omega;
        require(nu[i]>0 && mass[i]>0 && std::isfinite(nu[i]+mass[i]),"Invalid AC transport moments");
        double factor=get(p,"pressure_poles")?mass[i]:1.;
        density[i]=ne/factor;
        temperature[i]=state[i][temp]/factor;
    }
    if(wave.thermal())wave.pressure(density,temperature,get(p,"wave_pressure"));
    auto out=wave.tm(p,media,sigma,true);
    if(wave.thermal()){
        Vec mod(m.n);
        auto& chi=out.nodes.at(wave.poles?"density_potential_rms":"chi_rms");
        double gamma=wave.poles?1.:get(p,"wave_pressure");
        for(int i=0;i<n;++i)mod[m.node[i]]=chi[m.node[i]]/(gamma*state[i][temp]);
        out.stats["wave_modulation_max"]=*std::max_element(mod.begin(),mod.end());
        if(out.stats["wave_modulation_max"]>.2)out.warnings.push_back("wave_nonlinear");
        out.nodes["wave_modulation"]=std::move(mod);
    }
    out.nodes["nu_ac"]=m.extend(nu);
    out.nodes["ac_inertia"]=m.extend(mass);
    out.stats["critical_density"]=eps0*me*sq(omega/q);
    return out;
}
} // namespace ef
