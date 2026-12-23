#pragma once
#include "transport.hpp"
#include "positive_ions.hpp"

namespace ef {
// Positive-ion densities or face fluxes, one vector per ion. Slots 0..2 are
// always Ar+, N2+, N+; slots 3..4 are N4+, N3+. The sensitivity
// extension adds ArN+, ArN2+ and Ar2+ on the five-ion background.
using IonVecs=std::vector<Vec>;
inline IonVecs ion_vecs(int ions,size_t n=0){return IonVecs(ions,Vec(n));}
struct BulkState {
    Vec potential,electrons;
    IonVecs ions;
};
// Directed ion-to-ion conversion: freq[i] (1/s) per 'from' ion at node i.
struct TransferEdge {
    int from,to;
    Vec freq;
};
// Reactions are linearized at frozen electron density and energy.
// Sources are rates per volume before division by density. Losses are s^-1.
// Three ions (legacy): loss[j] for j=0,2 adds charge to species 1 and
// transfer_1j reverses it. More ions: loss[j] is a pure local sink of ion j
// (recombination) and every ion-to-ion conversion is one TransferEdge.
struct Continuity {
    IonVecs source,loss,chemical;
    // Backward Euler charge storage. Empty for the stationary equations.
    Vec previous_charge;
    double inv_step=0.;
    Vec electron_mu,electron_diffusion,temperature,gas_temperature,neutral;
    Vec transfer_10,transfer_12;
    std::vector<TransferEdge> transfers;
    explicit Continuity(int n,int ions=3):source(ions,Vec(n)),loss(ions,Vec(n)),chemical(ions,Vec(n)),
        electron_mu(n),electron_diffusion(n),transfer_10(n),transfer_12(n){}
    int ions()const{return (int)source.size();}
};
// Per-ion transport data. Reduced mobility mu_ref in m^2/(V s) at STP.
struct IonMeta {
    double mass,mu_ref,transport_area=0.;
    double reduced(double Tg)const{
        return transport_area>0.?mu_ref*std::sqrt(300./Tg):mu_ref;
    }
};
constexpr std::array<double,3> masses={ion_mass_amu[0]*amu,ion_mass_amu[1]*amu,ion_mass_amu[2]*amu};
constexpr std::array<double,3> mu_ref={1.55e-4,1.9e-4,2.1e-4};
constexpr double nstp=101325./(kb*273.15);
// Ar+, N2+, N+ plus optional N4+ (pure-N2 measured reduced mobility,
// McKnight/Varney Phys. Rev. 139 A352) and N3+.
inline std::vector<IonMeta> ion_metadata(int ions,double mu_n4=2.34e-4,double mu_n3=1.90e-4){
    std::vector<IonMeta> meta{{masses[0],mu_ref[0]},{masses[1],mu_ref[1]},{masses[2],mu_ref[2]}};
    if(ions>3)meta.push_back({ion_mass_amu[3]*amu,mu_n4});
    if(ions>4)meta.push_back({ion_mass_amu[4]*amu,mu_n3});
    meta.resize(ions);
    return meta;
}
inline std::vector<IonMeta> ion_metadata(const Values& p){
    int cluster=(int)get(p,"cluster_ions");
    require(cluster>=0 && cluster<=2,"Unknown cluster ion model");
    auto meta=ion_metadata(3+cluster,get(p,"mu_ref_n4",2.34e-4),get(p,"mu_ref_n3",1.90e-4));
    if(get(p,"arn_ions")){
        require(cluster==2,"Ar-N sensitivity requires the full cluster background");
        double area=get(p,"arn_momentum_m2");
        require(area>0. && std::isfinite(area),"Missing candidate-ion momentum transfer area");
        for(int s=5;s<max_ions;++s){
            double m=ion_mass_amu[s]*amu;
            double thermal=std::sqrt(8.*kb*300./(pi*m));
            meta.push_back({m,q/(m*nstp*thermal*area),area});
        }
    }
    return meta;
}
struct ChargeSolve {
    const Gas& g;
    const Values& params;
    struct Impl;
    std::unique_ptr<Impl> solver;
    const int ions;
    Vec flux_e,flux_plus;
    IonVecs individual;
    const Vec& kinetic_divergence()const;
    explicit ChargeSolve(const Gas&,const Values&);
    ~ChargeSolve();
    void restore(StageCache&,Values&);
    void save(StageCache&);
    void project(Vec& phi,const Vec& electrons,const IonVecs& ions,const Continuity&,Values&,bool final=false);
    BulkState solve(const BulkState&,const Continuity&,Values&,int steps);
    void fields(Output&,const BulkState&,const Continuity&);
};
inline double floating_ratio(double Te,double ne,double bohm,double emission){
    return std::log(std::max(1.,ne*std::sqrt(q*Te/(2*pi*me))/((1.+emission)*bohm)));
}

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
