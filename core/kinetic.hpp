#pragma once
#include "fields.hpp"
#include <cstdint>

namespace ef::kinetic {
// A separate SplitMix64 stream per history makes tallies reproducible
// for any OpenMP scheduling. The open uniform avoids log(0).
struct Random {
    uint64_t state;
    explicit Random(uint64_t seed):state(seed){}
    uint64_t bits(){
        uint64_t z=(state+=UINT64_C(0x9e3779b97f4a7c15));
        z=(z^(z>>30))*UINT64_C(0xbf58476d1ce4e5b9);
        z=(z^(z>>27))*UINT64_C(0x94d049bb133111eb);
        return z^(z>>31);
    }
    double uniform(){return ((bits()>>12)+.5)*0x1p-52;}
    double exponential(){return -std::log(uniform());}
    double normal(){return std::sqrt(2*exponential())*std::cos(2*pi*uniform());}
    void gaussian2(double& a,double& b){
        double r=std::sqrt(2*exponential()),theta=2*pi*uniform();
        a=r*std::cos(theta);b=r*std::sin(theta);
    }
};
struct V3 {
    double x=0,y=0,z=0;
    V3 operator+(const V3 &b) const{return {x+b.x,y+b.y,z+b.z};}
    V3 operator-(const V3 &b) const{return {x-b.x,y-b.y,z-b.z};}
    V3 operator*(double v) const{return {x*v,y*v,z*v};}
    double norm2()const{return x*x+y*y+z*z;}
    double norm()const{return std::sqrt(norm2());}
};
inline V3 random_unit(Random& rng){
    double z=2*rng.uniform()-1,r=std::sqrt(1-z*z),theta=2*pi*rng.uniform();
    return {r*std::cos(theta),r*std::sin(theta),z};
}
// Truncated Lorentzian approximation to Opal, Peterson & Beaty (1971),
// doi:10.1063/1.1676707. Widths from https://ir.cwi.nl/pub/18913/18913D.pdf
// (Ar 10 eV, N2 13 eV). U samples the less energetic electron.
inline double opb_secondary(double available,double width,double u){
    return width*std::tan(u*std::atan(.5*available/width));
}
// Vahedi & Surendra (1995), doi:10.1016/0010-4655(94)00171-W.
// E in eV; the same bin centre must be used in both the rate and the CDF.
inline double vs_cosine(double e,double u){
    return e>0.?std::clamp(1.-2.*std::expm1(u*std::log1p(e))/e,-1.,1.):1.-2.*u;
}
inline double vs_transfer(double e){
    // Integral of 1-cos(chi) over U in [0,1].
    return e<1.e-4 ? 1.-e/6.+e*e/12. : 2.*(1./std::log1p(e)-1./e);
}
inline V3 forward_elastic(V3 v,V3 gas,double target,double e,Random& rng){
    V3 g=v-gas;
    double speed=g.norm();
    if(speed==0.)return v;
    V3 axis=g*(1./speed);
    V3 a=std::abs(axis.z)<.9 ? V3{-axis.y,axis.x,0} : V3{0,-axis.z,axis.y};
    a=a*(1./a.norm());
    V3 b{axis.y*a.z-axis.z*a.y,axis.z*a.x-axis.x*a.z,axis.x*a.y-axis.y*a.x};
    double mu=vs_cosine(e,rng.uniform()),phi=2*pi*rng.uniform();
    V3 dir=axis*mu+(a*std::cos(phi)+b*std::sin(phi))*std::sqrt(1.-mu*mu);
    return v+(dir*speed-g)*(target/(target+me));
}
inline V3 thermal_velocity(Random& rng,double stdv){
    V3 v;rng.gaussian2(v.x,v.y);v.z=rng.normal();return v*stdv;
}
inline V3 elastic(const V3& v,const V3& gas,double projectile,double target,Random& rng){
    // Scatter the relative velocity uniformly in the centre-of-mass frame.
    double f=target/(projectile+target);
    return v+(random_unit(rng)*(v-gas).norm()-(v-gas))*f;
}
struct IonGas {
    double density=0,temperature=0,target_mass=0,mass=0,iso=0,exchange=0,stdv=0;
    bool argon=false;
    double iso_rate=0;
    IonGas(double n,double T,double M,double m,double scattering,double cx,bool ar):
        density(n),temperature(T),target_mass(M),mass(m),iso(scattering),exchange(cx),
        stdv(std::sqrt(kb*T/M)),argon(ar),iso_rate(21.6e-20*std::sqrt(4*q/M)){}
    // Ar+ on Ar, Phelps revised fit. COM energy = M*g^2/(4e).
    // For other targets use independently specified constant cross sections.
    double bound(double speed)const{
        double g=speed+7*stdv;
        return density*(argon ? iso_rate+5.3e-19*g : (iso+exchange)*g);
    }
    int candidate(V3& v,double rate,Random& rng)const{
        V3 background=thermal_velocity(rng,stdv);
        double g=(v-background).norm(),elastic_rate=g*iso,cx_rate=g*exchange;
        if(argon){
            double en=std::max(1e-14,target_mass*g*g/(4*q));
            elastic_rate=iso_rate;
            cx_rate=g*52e-20/(std::pow(en,.08)*(1+.08/en)*std::pow(1+.001*en,.3));
        }
        double x=rate*rng.uniform();
        if(x<density*cx_rate){v=background;return 2;}
        if(x<density*(cx_rate+elastic_rate)){
            v=elastic(v,background,mass,target_mass,rng);return 1;
        }
        return 0;
    }
};
Output edge_field(const Values&,const Fields&);
Fields edge_trace(const Values&,const Fields&);
Fields ion_trace(const Values&,const Fields&);
} // namespace ef::kinetic
