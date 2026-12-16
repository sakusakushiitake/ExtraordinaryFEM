#pragma once
#include "charged_transport.hpp"
#include "moment_cache.hpp"

namespace ef::charged {
enum class BoundaryKind {grounded,floating_conductor,dielectric,rf_electrode};
enum class IncidentLaw {neutral_thermal,positive_ion_bohm,negative_ion_barrier,resolved_transport,electron_barrier};

struct Boundary {
    BoundaryKind kind;
    double potential,reflection,emission;
    // Positive normal points out of the plasma. Transport fluxes are already
    // incident rates. For repelled particles use only nonnegative barriers.
    static double incident(IncidentLaw law,double density,double mass,double theta,
                           double drop,double supplied=0.,double reflection=0.){
        require(drop>=0 && density>=0 && mass>0 && theta>0 && reflection>=0 && reflection<=1,
                "inverse sheath or invalid wall input");
        if(law==IncidentLaw::resolved_transport || law==IncidentLaw::positive_ion_bohm){
            require(supplied>=0,"Negative incident flux");
            return supplied;
        }
        double barrier=law==IncidentLaw::neutral_thermal?1.:std::exp(-drop/theta);
        return (1-reflection)*density*std::sqrt(q*theta/(2*pi*mass))*barrier;
    }
    double current(double ion,double electron,double negative)const{
        return q*((1.+emission)*ion-negative-electron);
    }
    // Temperatures in eV. alpha is always the instantaneous edge ratio.
    static Vec bohm(const Vec& mass,const Vec& z,const Vec& density,double ne,
                    double Te,double negative_susceptibility,const Vec& ratio={}){
        require(mass.size()==z.size() && z.size()==density.size() &&
            (ratio.empty() || ratio.size()==z.size()) && ne>0 && Te>0 && negative_susceptibility>=0,
            "Invalid sheath populations");
        Vec u(mass.size());
        double sum=0.;
        for(size_t i=0;i<u.size();++i){
            require(density[i]>=0 && mass[i]>0 && z[i]>0,"Invalid positive ion");
            u[i]=ratio.empty()?std::sqrt(q*Te*z[i]/mass[i]):ratio[i];
            require(u[i]>0,"Nonpositive presheath speed");
            sum+=sq(z[i])*density[i]/(mass[i]*sq(u[i]));
        }
        double scale=std::sqrt(q*sum/(ne/Te+negative_susceptibility));
        for(auto& speed:u)speed*=scale;
        return u;
    }
    // Electron-repelling root connected to the high-barrier branch. With
    // colder negative ions the current has at most one minimum.
    double drop(double ion,double ne,double negative,double Te,double Tminus,double mass)const{
        if(kind!=BoundaryKind::floating_conductor){
            require(potential>=0,"inverse sheath unsupported");
            return potential;
        }
        if(!(ion>0 && ne>0 && negative>=0 && Te>=Tminus && Tminus>0 &&
                emission>=0 && reflection>=0 && reflection<=1 && mass>0))throw std::invalid_argument("Invalid floating wall");
        double e=ne*std::sqrt(q*Te/(2*pi*me));
        double b=(1-reflection)*negative*std::sqrt(q*Tminus/(2*pi*mass));
        if(!(current(ion,e,b)<=0.))throw std::invalid_argument("inverse sheath unsupported");
        double lo=0.,hi=Te;
        while(current(ion,e*std::exp(-hi/Te),b*std::exp(-hi/Tminus))<0.)hi*=2;
        for(int i=0;i<72;++i){
            double v=std::midpoint(lo,hi);
            if(current(ion,e*std::exp(-v/Te),b*std::exp(-v/Tminus))>0)hi=v;
            else lo=v;
        }
        return std::midpoint(lo,hi);
    }
};

// Single negative ion, singly charged positives; R1 Bohm velocities and
// differential of the floating-current constraint (columns phi,e,i...,m,T).
template<class V,class M>
V matched_flux(const V& x,double tm,BoundaryKind kind,const Vec& mass,double emission,
               double& drop,M* derivative){
    constexpr int T=V::RowsAtCompileTime-1,neg=T-1;
    double t=x[T],a=x[1]/t+x[neg]/tm,P=0.,sum=0.,pos=0.;
    V f=V::Zero();
    if(!(x[1]>0 && t>0 && tm>0 && x[neg]>=0))throw std::domain_error("Invalid wall population");
    for(int j=2;j<neg;++j){
        f[j]=std::sqrt(q*t/mass[j-1]);P+=x[j];
        sum+=x[j]/(mass[j-1]*sq(f[j]));
    }
    double factor=std::sqrt(q*sum/a);
    V u=f;
    for(int j=2;j<neg;++j){u[j]*=factor;f[j]=u[j]*x[j];pos+=f[j];}
    bool floating=kind==BoundaryKind::dielectric;
    Boundary b{BoundaryKind::floating_conductor,0.,0.,emission};
    drop=floating?b.drop(pos,x[1],x[neg],t,tm,mass[neg-1]):x[0];
    if(drop<0 || !(P>0.))throw std::domain_error("Inverse sheath unsupported");
    double en=std::sqrt(q*tm/(2*pi*mass[neg-1])),ee=std::sqrt(q*t/(2*pi*me));
    f[neg]=x[neg]*en*std::exp(-drop/tm);
    double incident=x[1]*ee*std::exp(-drop/t);
    f[1]=incident-emission*pos;
    f[T]=f[1]*(2*t+drop)+2*t*emission*pos;
    if(derivative){
        auto& J=*derivative;J.setZero();
        for(int k=0;k<=T;++k){
            double dt=k==T;
            double da=(k==1)/t+(k==neg)/tm-x[1]*dt/sq(t);
            double dlog=.5*((k>=2 && k<neg)/P-da/a),dp=0.;
            for(int j=2;j<neg;++j){J(j,k)=f[j]*dlog+(k==j?u[j]:0.);dp+=J(j,k);}
            double de=(k==1?incident/x[1]:0.)+dt*incident*(.5/t+drop/sq(t));
            double dn=k==neg?en*std::exp(-drop/tm):0.;
            double dd=floating?(de+dn-(1.+emission)*dp)/(incident/t+f[neg]/tm):double(k==0);
            J(neg,k)=dn-f[neg]*dd/tm;
            J(1,k)=de-incident*dd/t-emission*dp;
            J(T,k)=J(1,k)*(2*t+drop)+f[1]*(2*dt+dd)+2*emission*(t*dp+dt*pos);
        }
    }
    return f;
}
Fields sheath_reference(const Values&);
Fields matched(const chem::Network&,const moment::FrozenRateView&,const Values&,const Fields&);
} // namespace ef::charged
