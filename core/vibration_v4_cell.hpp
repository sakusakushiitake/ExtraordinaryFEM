#pragma once
#include "vibration.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <cmath>

namespace ef {

// Frozen inputs shared by the residual and its finite-difference evaluations.
struct V4Cell {
    Vibrations::Bath bath;
    double count,surface,outlet,up,down,other,injection;
    Eigen::Vector2d feed;
    double ar_plus,n2_plus,n_plus,hot,cex_rate;
};

struct V4Rates {
    Vibrations::Sources s;
    Eigen::Vector2d chemical,net;
    double pump_hi=0.;
};

// A 7 -> 8 event moves the whole E8 into the upper band and removes
// E7 from the lower band. Its high-band share can therefore exceed one.
inline double v4_high_share(const Vibrations::Row& p,double T,
                            const Vibrations::Table& total,const Vibrations::Table& high){
    Vibrations::Row a,b;
    total.lookup(a,T);high.lookup(b,T);
    double all=0.,hi=0.;
    for(int j=0;j<46;++j){all+=p[j]*a[j];hi+=p[j]*b[j];}
    return all>0.?hi/all:0.;
}

inline V4Rates evaluate_v4_cell_rates(const Vibrations& vib,const V4Cell& c,
                                      const Eigen::Vector2d& z,double ev_lo_ref,
                                      bool cex,bool two_group,double r26_rate,
                                      double k_ch_eff,double k_hc,Vibrations::Row* population=nullptr){
    using Pair=Eigen::Vector2d;
    auto p=vib.reconstruct_v4(z[0],z[1],c.bath);
    if(population)*population=p;
    // The constant charge-exchange coefficient is a rate, distinct from its enable flag.
    auto a=vib.moments_fast(p,cex?c.cex_rate:0.);
    V4Rates r;
    r.s=vib.v4_sources(p,c.bath);
    const auto& s=r.s;
    r.chemical=c.other*z+c.ar_plus*Pair(a.cx_energy-a.cx_hi,a.cx_hi);
    r.chemical[0]+=r26_rate*a.e46*c.n_plus-c.injection;
    if(two_group)r.chemical[0]+=c.n2_plus*vib.e1*((1-c.hot)*(1-a.p0)*k_ch_eff-c.hot*a.p0*k_hc);
    // EEDF rates are frozen with the electron equation. Include
    // superelastic removal in the implicit low-band diagonal.
    double down=c.down*z[0]/std::max(ev_lo_ref,1.e-30);
    r.net=Pair(c.up-down+s.S_lo_vv-s.Q_vt_lo-s.diss_lo,
               s.S_hi_vv-s.Q_vt_hi-(s.diss_energy-s.diss_lo))-r.chemical;
    if(vib.resolved_pump){
        r.pump_hi=c.up*v4_high_share(p,c.bath.Te,vib.up_total,vib.up_high)
                 -down*v4_high_share(p,c.bath.Te,vib.down_total,vib.down_high);
        r.net[0]-=r.pump_hi;
        r.net[1]+=r.pump_hi;
    }
    return r;
}

struct V4Budget {
    using Pair=Eigen::Vector2d;
    Pair scale=Pair::Ones(),balance=Pair::Zero();
    double input=0.,recover=0.,react=0.,cool=0.,vv=0.,wall=0.,out=0.,total=0.,diss=0.;

    // Accumulate serially in node order, including the physical N2 density in Q_vv.
    void add(const V4Cell& c,const V4Rates& r,const Pair& x_i,double sink_i,double n2_i,double vol_i){
        const auto& s=r.s;
        double count=c.count;
        Pair loss=sink_i*x_i;
        balance+=count*r.net+c.feed-loss;
        scale+=loss+c.feed+count*(r.chemical.cwiseAbs()+Pair(c.up+c.down+std::abs(s.S_lo_vv)+std::abs(s.Q_vt_lo),
                                                           std::abs(s.S_hi_vv)+std::abs(s.Q_vt_hi)));
        input+=count*c.up;recover+=count*c.down;react+=count*r.chemical.sum();
        cool+=count*(s.Q_vt_lo+s.Q_vt_hi);vv+=q*n2_i*s.Q_vv*vol_i;
        diss+=n2_i*vol_i*s.diss_energy;
        total+=count*x_i.sum();wall+=c.surface*x_i.sum();out+=c.outlet*x_i.sum();
    }
};

} // namespace ef
