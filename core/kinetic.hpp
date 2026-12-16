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
