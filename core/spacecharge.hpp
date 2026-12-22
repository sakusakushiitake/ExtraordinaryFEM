#pragma once
#include "transport.hpp"

namespace ef {
using Triple=std::array<Vec,3>;
struct BulkState {
    Vec potential,electrons;
    Triple ions;
};
// Reactions are linearized at frozen electron density and energy.
// Sources are rates per volume before division by density. Losses are s^-1.
// loss[j] for j=0,2 adds charge to species 1. transfer_1j reverses it.
struct Continuity {
    Triple source,loss,chemical;
    Vec electron_mu,electron_diffusion,temperature,gas_temperature,neutral;
    Vec transfer_10,transfer_12;
    Continuity(int n):electron_mu(n),electron_diffusion(n),transfer_10(n),transfer_12(n){
        for(auto*a:{&source,&loss,&chemical})for(auto&v:*a)v.resize(n);
    }
};
struct ChargeSolve {
    const Gas& g;
    const Values& params;
    struct Impl;
    std::unique_ptr<Impl> solver;
    Vec flux_e,flux_plus;
    Triple individual;
    const Vec& kinetic_divergence()const;
    explicit ChargeSolve(const Gas&,const Values&);
    ~ChargeSolve();
    void restore(StageCache&,Values&);
    void save(StageCache&);
    void project(Vec& phi,const Vec& electrons,const Triple& ions,const Continuity&,Values&,bool final=false);
    BulkState solve(const BulkState&,const Continuity&,Values&,int steps);
    void fields(Output&,const BulkState&,const Continuity&);
};
constexpr std::array<double,3> masses={39.948*amu,28.0134*amu,14.0067*amu};
inline double floating_ratio(double Te,double ne,double bohm,double emission){
    return std::log(std::max(1.,ne*std::sqrt(q*Te/(2*pi*me))/((1.+emission)*bohm)));
}
constexpr std::array<double,3> mu_ref={1.55e-4,1.9e-4,2.1e-4};
constexpr double nstp=101325./(kb*273.15);

// Numerically stable derivative at zero and both drift limits.
inline double bernoulli_derivative(double x,double B){
    if(std::abs(x)<1.e-3)return -.5+x*(1./6.-x*x/180.);
    if(x< -80)return -1;
    return B*((1.-B)/x-1.);
}
struct EdgeTransport {
    double to,from,derivative;
    double value(double left,double right)const{return to*left-from*right;}
};
// Integral positive from i to j. dV=V_i-V_j. 'theta' is D/mu in volts.
// Return partial derivatives with respect to both densities and dV.
inline EdgeTransport sg(double ni,double nj,double scaling,double z,double dV,
                        double T_i,double T_j,double mu,double dlogmu){
    double theta=.5*(T_i+T_j),x=std::log(T_j/T_i)-z*dV/theta;
    double D=scaling*mu*theta;
    double B=bernoulli(x),a=D*B,b=D*bernoulli(-x);
    double df=scaling*mu*z*(nj-bernoulli_derivative(x,B)*(ni-nj));
    return {a,b,df+dlogmu*(a*ni-b*nj)};
}
inline std::pair<double,double> ion_mobility(double weak,double mass,double mfp,double dV,double length){
    // nu_eff^2=nu_0^2+(v/lambda)^2. Low-field reduced mobility tends
    // to a charge-exchange-limited sqrt(E) drift at high electric fields.
    double a=weak*weak*mass/(q*mfp*length);
    double h=std::hypot(.5,a*dV);
    return {weak/std::sqrt(.5+h),-.5*a*a*dV/(h*(.5+h))};
}
}
